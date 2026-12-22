// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int32Type, UInt64Type};
use arrow_array::{FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field, Schema};
use futures::stream::BoxStream;
use lance::Dataset;
use lance::dataset::WriteParams;
use lance::dataset::builder::DatasetBuilder;
use lance::index::DatasetIndexExt;
use lance::index::vector::VectorIndexParams;
use lance::session::Session;
use lance_core::ROW_ID;
use lance_core::utils::tempfile::TempStrDir;
use lance_derive::async_trait;
use lance_index::IndexType;
use lance_index::vector::DIST_COL;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_io::object_store::ObjectStoreParams;
use lance_io::storage::{
    BackendWrapper, CopyOptions, Error as OSError, GetOptions, GetResult, ListResult,
    MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as OSResult,
    StorageBackend,
};
use lance_linalg::distance::DistanceType;
use rstest::rstest;
use uuid::Uuid;

const INDEX_NAME: &str = "vec_idx";
const QUERY_INDEX_COL: &str = "query_index";
const DIM: usize = 32;
const PARTITIONS_PER_SEGMENT: usize = 2;
const ROWS_PER_SEGMENT: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IndexFileKind {
    Index,
    Auxiliary,
}

fn parse_index_file(location: &Path) -> Option<(Uuid, IndexFileKind)> {
    let mut parts = location.as_ref().split('/');
    while let Some(part) = parts.next() {
        if part == "_indices" {
            let uuid = parts.next()?.parse::<Uuid>().ok()?;
            let kind = match parts.next()? {
                "index.idx" => IndexFileKind::Index,
                "auxiliary.idx" => IndexFileKind::Auxiliary,
                _ => return None,
            };
            return Some((uuid, kind));
        }
    }
    None
}

struct InFlightGuard {
    in_flight: Arc<AtomicUsize>,
    active_segments: Arc<Mutex<HashMap<Uuid, usize>>>,
    uuid: Uuid,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        let mut active = self.active_segments.lock().unwrap();
        if let Some(count) = active.get_mut(&self.uuid) {
            *count -= 1;
            if *count == 0 {
                active.remove(&self.uuid);
            }
        }
    }
}

/// Tracks peak non-HEAD GET concurrency across index files and peak distinct
/// segment UUIDs in flight. Optionally holds `index.idx` reads until
/// `hold_until_segments` distinct segments overlap (with a bounded timeout)
/// and can inject per-segment open failures with fixed delays.
#[derive(Debug)]
struct VectorOpenProbe {
    in_flight: Arc<AtomicUsize>,
    peak_requests: Arc<AtomicUsize>,
    active_segments: Arc<Mutex<HashMap<Uuid, usize>>>,
    peak_distinct_segments: Arc<AtomicUsize>,
    index_open_gets: Arc<AtomicUsize>,
    segment_events: Arc<Mutex<Vec<Uuid>>>,
    hold_until_segments: usize,
    fail_delays: Arc<Mutex<HashMap<Uuid, Duration>>>,
}

impl VectorOpenProbe {
    fn new(hold_until_segments: usize) -> Self {
        Self {
            in_flight: Arc::new(AtomicUsize::new(0)),
            peak_requests: Arc::new(AtomicUsize::new(0)),
            active_segments: Arc::new(Mutex::new(HashMap::new())),
            peak_distinct_segments: Arc::new(AtomicUsize::new(0)),
            index_open_gets: Arc::new(AtomicUsize::new(0)),
            segment_events: Arc::new(Mutex::new(Vec::new())),
            hold_until_segments,
            fail_delays: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn with_fail_delays(mut self, delays: impl IntoIterator<Item = (Uuid, Duration)>) -> Self {
        self.fail_delays = Arc::new(Mutex::new(delays.into_iter().collect()));
        self
    }

    fn peak_requests(&self) -> usize {
        self.peak_requests.load(Ordering::SeqCst)
    }

    fn peak_distinct_segments(&self) -> usize {
        self.peak_distinct_segments.load(Ordering::SeqCst)
    }

    fn index_open_gets(&self) -> usize {
        self.index_open_gets.load(Ordering::SeqCst)
    }

    fn reset_open_gets(&self) {
        self.index_open_gets.store(0, Ordering::SeqCst);
    }

    fn segment_events(&self) -> Vec<Uuid> {
        self.segment_events.lock().unwrap().clone()
    }
}

impl BackendWrapper for VectorOpenProbe {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(VectorOpenProbeStore {
            inner: original,
            in_flight: self.in_flight.clone(),
            peak_requests: self.peak_requests.clone(),
            active_segments: self.active_segments.clone(),
            peak_distinct_segments: self.peak_distinct_segments.clone(),
            index_open_gets: self.index_open_gets.clone(),
            segment_events: self.segment_events.clone(),
            hold_until_segments: self.hold_until_segments,
            fail_delays: self.fail_delays.clone(),
        })
    }
}

#[derive(Debug)]
struct VectorOpenProbeStore {
    inner: Arc<dyn StorageBackend>,
    in_flight: Arc<AtomicUsize>,
    peak_requests: Arc<AtomicUsize>,
    active_segments: Arc<Mutex<HashMap<Uuid, usize>>>,
    peak_distinct_segments: Arc<AtomicUsize>,
    index_open_gets: Arc<AtomicUsize>,
    segment_events: Arc<Mutex<Vec<Uuid>>>,
    hold_until_segments: usize,
    fail_delays: Arc<Mutex<HashMap<Uuid, Duration>>>,
}

impl fmt::Display for VectorOpenProbeStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "VectorOpenProbeStore")
    }
}

#[async_trait]
impl StorageBackend for VectorOpenProbeStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
        if options.head {
            return self.inner.get_opts(location, options).await;
        }
        let Some((uuid, kind)) = parse_index_file(location) else {
            return self.inner.get_opts(location, options).await;
        };
        let fail_delay = self.fail_delays.lock().unwrap().get(&uuid).copied();
        if let Some(delay) = fail_delay {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            return Err(OSError::Generic {
                store: "VectorOpenProbe",
                source: format!("injected open failure for segment {uuid}").into(),
            });
        }
        self.index_open_gets.fetch_add(1, Ordering::SeqCst);
        self.segment_events.lock().unwrap().push(uuid);
        let in_flight = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_requests.fetch_max(in_flight, Ordering::SeqCst);
        let distinct = {
            let mut active = self.active_segments.lock().unwrap();
            *active.entry(uuid).or_insert(0) += 1;
            active.len()
        };
        self.peak_distinct_segments
            .fetch_max(distinct, Ordering::SeqCst);
        let _guard = InFlightGuard {
            in_flight: self.in_flight.clone(),
            active_segments: self.active_segments.clone(),
            uuid,
        };
        if kind == IndexFileKind::Index && self.hold_until_segments > 1 {
            let _ = tokio::time::timeout(Duration::from_millis(300), async {
                while self.peak_distinct_segments.load(Ordering::SeqCst) < self.hold_until_segments
                {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await;
        }
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> OSResult<Vec<bytes::Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<Path>>,
    ) -> BoxStream<'static, OSResult<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> OSResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> OSResult<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> OSResult<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

fn make_vector_batch(start_row: usize, num_rows: usize, dim: usize) -> RecordBatch {
    let mut values = Vec::with_capacity(num_rows * dim);
    for row in 0..num_rows {
        let global = start_row + row;
        for d in 0..dim {
            let val = ((global * 31 + d * 17) % 97) as f32 / 97.0;
            values.push(val);
        }
    }
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));
    let vectors = FixedSizeListArray::try_new(
        item_field.clone(),
        dim as i32,
        Arc::new(Float32Array::from(values)),
        None,
    )
    .unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(item_field, dim as i32),
        true,
    )]));
    RecordBatch::try_new(schema, vec![Arc::new(vectors)]).unwrap()
}

fn make_queries(query_count: usize, dim: usize) -> FixedSizeListArray {
    let mut values = Vec::with_capacity(query_count * dim);
    for q in 0..query_count {
        for d in 0..dim {
            let val = ((q * 43 + d * 13 + 7) % 89) as f32 / 89.0;
            values.push(val);
        }
    }
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));
    FixedSizeListArray::try_new(
        item_field,
        dim as i32,
        Arc::new(Float32Array::from(values)),
        None,
    )
    .unwrap()
}

fn index_params(kind: &str) -> VectorIndexParams {
    match kind {
        "ivf_rq" => VectorIndexParams::ivf_rq(PARTITIONS_PER_SEGMENT, 1, DistanceType::L2),
        "ivf_sq" => VectorIndexParams::with_ivf_sq_params(
            DistanceType::L2,
            IvfBuildParams::new(PARTITIONS_PER_SEGMENT),
            SQBuildParams::default(),
        ),
        "ivf_pq" => VectorIndexParams::ivf_pq(PARTITIONS_PER_SEGMENT, 4, 4, DistanceType::L2, 2),
        other => panic!("unexpected index kind: {other}"),
    }
}

async fn write_segmented_dataset(
    uri: &str,
    params: &VectorIndexParams,
    num_segments: usize,
) -> (Dataset, Vec<Uuid>) {
    let first = make_vector_batch(0, ROWS_PER_SEGMENT, DIM);
    let schema = first.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(first)], schema.clone()),
        uri,
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    for seg in 1..num_segments {
        let batch = make_vector_batch(seg * ROWS_PER_SEGMENT, ROWS_PER_SEGMENT, DIM);
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema.clone()), None)
            .await
            .unwrap();
    }
    let mut segments = Vec::with_capacity(num_segments);
    for frag_id in 0..num_segments {
        let segment = dataset
            .create_index_builder(&["vector"], IndexType::Vector, params)
            .name(INDEX_NAME.to_string())
            .fragments(vec![frag_id as u32])
            .execute_uncommitted()
            .await
            .unwrap();
        segments.push(segment);
    }
    dataset
        .commit_existing_index_segments(INDEX_NAME, "vector", segments)
        .await
        .unwrap();
    let uuids = dataset
        .load_indices_by_name(INDEX_NAME)
        .await
        .unwrap()
        .into_iter()
        .map(|meta| meta.uuid)
        .collect::<Vec<_>>();
    assert_eq!(uuids.len(), num_segments);
    (dataset, uuids)
}

async fn open_cold_dataset(uri: &str, cap: usize, probe: Arc<VectorOpenProbe>) -> Dataset {
    DatasetBuilder::from_uri(uri)
        .with_session(Arc::new(Session::default()))
        .with_store_params(ObjectStoreParams {
            io_parallelism: Some(cap),
            backend_wrappers: vec![probe],
            ..Default::default()
        })
        .load()
        .await
        .unwrap()
}

fn extract_result_signature(batch: &RecordBatch) -> Vec<(i32, u64, u32)> {
    let qidx = batch[QUERY_INDEX_COL].as_primitive::<Int32Type>().values();
    let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().values();
    let dists = batch[DIST_COL].as_primitive::<Float32Type>().values();
    let mut rows = (0..batch.num_rows())
        .map(|i| (qidx[i], row_ids[i], dists[i].to_bits()))
        .collect::<Vec<_>>();
    rows.sort_unstable_by_key(|&(q, row_id, dist_bits)| (q, dist_bits, row_id));
    rows
}

fn parse_usize_metric(line: &str, name: &str) -> usize {
    let needle = format!("{name}=");
    let mut search_start = 0;
    while let Some(offset) = line[search_start..].find(&needle) {
        let abs = search_start + offset;
        let boundary_ok = abs == 0
            || matches!(
                line.as_bytes()[abs - 1],
                b' ' | b',' | b'{' | b'[' | b'(' | b'\t'
            );
        if boundary_ok {
            let digits = line[abs + needle.len()..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect::<String>();
            if !digits.is_empty() {
                return digits.parse::<usize>().unwrap();
            }
        }
        search_start = abs + needle.len();
    }
    panic!("metric `{name}` not found in line: {line}");
}

async fn run_batch_scan(
    dataset: &Dataset,
    queries: &FixedSizeListArray,
    quantized_refine: Option<u32>,
    analyze: bool,
) -> (Option<String>, RecordBatch) {
    let mut scan = dataset.scan();
    scan.nearest("vector", queries, 5)
        .unwrap()
        .nprobes(2)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();
    if let Some(factor) = quantized_refine {
        scan.quantized_refine(factor);
    }
    let analyzed = if analyze {
        Some(scan.analyze_plan().await.unwrap())
    } else {
        None
    };
    let batch = scan.try_into_batch().await.unwrap();
    (analyzed, batch)
}

#[rstest]
#[case::ivf_rq_cap_1("ivf_rq", 1)]
#[case::ivf_rq_cap_2("ivf_rq", 2)]
#[case::ivf_rq_cap_4("ivf_rq", 4)]
#[case::ivf_sq_cap_4("ivf_sq", 4)]
#[tokio::test]
async fn test_quantized_batch_opens_segments_concurrently_within_primary_cap(
    #[case] kind: &str,
    #[case] cap: usize,
) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let params = index_params(kind);
    let (_source, _uuids) = write_segmented_dataset(uri, &params, 8).await;
    let queries = make_queries(4, DIM);

    let probe = Arc::new(VectorOpenProbe::new(if cap >= 2 { 2 } else { 1 }));
    let dataset = open_cold_dataset(uri, cap, probe.clone()).await;
    let (analyzed, actual_batch) = run_batch_scan(&dataset, &queries, Some(4), true).await;
    let analyzed = analyzed.unwrap();

    assert!(analyzed.contains("ANNIvfBatch"), "{analyzed}");
    assert!(analyzed.contains("quantized_refine_factor=4"), "{analyzed}");
    assert!(
        probe.peak_requests() <= cap,
        "peak_requests={} exceeded cap={cap}",
        probe.peak_requests()
    );
    if cap == 1 {
        assert_eq!(probe.peak_distinct_segments(), 1);
        assert!(actual_batch.num_rows() > 0);
    } else {
        let baseline_probe = Arc::new(VectorOpenProbe::new(1));
        let baseline_ds = open_cold_dataset(uri, 1, baseline_probe).await;
        let (_baseline_plan, baseline_batch) =
            run_batch_scan(&baseline_ds, &queries, Some(4), false).await;
        let expected = extract_result_signature(&baseline_batch);
        assert!(
            probe.peak_distinct_segments() >= 2 && probe.peak_distinct_segments() <= cap,
            "peak_distinct_segments={} out of 2..={cap}",
            probe.peak_distinct_segments()
        );
        assert_eq!(extract_result_signature(&actual_batch), expected);
    }
}

#[tokio::test]
async fn test_quantized_batch_respects_registered_remote_base_cap() {
    let base_uri = format!("shared-memory://batch-vector-base-{}/table", Uuid::new_v4());
    let params = index_params("ivf_rq");
    let (mut source, _uuids) = write_segmented_dataset(&base_uri, &params, 6).await;
    let clone_dir = TempStrDir::default();
    source
        .shallow_clone(clone_dir.as_str(), source.version_id(), None)
        .await
        .unwrap();

    let queries = make_queries(4, DIM);

    let baseline_probe = Arc::new(VectorOpenProbe::new(1));
    let baseline_ds = DatasetBuilder::from_uri(clone_dir.as_str())
        .with_session(Arc::new(Session::default()))
        .with_store_params(ObjectStoreParams {
            io_parallelism: Some(1),
            ..Default::default()
        })
        .with_base_store_params(
            &base_uri,
            ObjectStoreParams {
                io_parallelism: Some(1),
                backend_wrappers: vec![baseline_probe],
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    let (_baseline_plan, baseline_batch) =
        run_batch_scan(&baseline_ds, &queries, Some(4), false).await;
    let expected = extract_result_signature(&baseline_batch);

    let base_probe = Arc::new(VectorOpenProbe::new(2));
    let dataset = DatasetBuilder::from_uri(clone_dir.as_str())
        .with_session(Arc::new(Session::default()))
        .with_store_params(ObjectStoreParams {
            io_parallelism: Some(8),
            ..Default::default()
        })
        .with_base_store_params(
            &base_uri,
            ObjectStoreParams {
                io_parallelism: Some(2),
                backend_wrappers: vec![base_probe.clone()],
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    let (analyzed, actual_batch) = run_batch_scan(&dataset, &queries, Some(4), true).await;
    let analyzed = analyzed.unwrap();

    assert!(analyzed.contains("ANNIvfBatch"), "{analyzed}");
    assert!(analyzed.contains("quantized_refine_factor=4"), "{analyzed}");
    assert!(
        base_probe.peak_requests() <= 2,
        "remote base peak_requests={} exceeded cap=2",
        base_probe.peak_requests()
    );
    assert_eq!(
        base_probe.peak_distinct_segments(),
        2,
        "remote base peak_distinct_segments={} expected 2",
        base_probe.peak_distinct_segments()
    );
    assert_eq!(extract_result_signature(&actual_batch), expected);
}

#[tokio::test]
async fn test_quantized_batch_first_error_order_is_deterministic() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let params = index_params("ivf_rq");
    let (_source, uuids) = write_segmented_dataset(uri, &params, 4).await;
    let seg0 = uuids[0];
    let seg2 = uuids[2];

    let probe = Arc::new(VectorOpenProbe::new(1).with_fail_delays([
        (seg0, Duration::from_millis(40)),
        (seg2, Duration::from_millis(0)),
    ]));
    let dataset = open_cold_dataset(uri, 4, probe).await;
    let queries = make_queries(2, DIM);

    let mut scan = dataset.scan();
    scan.nearest("vector", &queries, 5)
        .unwrap()
        .nprobes(2)
        .quantized_refine(4);
    let err = scan.try_into_batch().await.unwrap_err();
    let message = err.to_string();
    assert!(
        message.contains(&seg0.to_string()),
        "expected segment 0 ({seg0}) error first, got: {message}"
    );
    assert!(
        !message.contains(&seg2.to_string()),
        "unexpected segment 2 ({seg2}) error before segment 0: {message}"
    );
}

#[tokio::test]
async fn test_quantized_batch_open_io_stats_and_ownership_checks() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let params = index_params("ivf_rq");
    let (_source, uuids) = write_segmented_dataset(uri, &params, 6).await;
    let queries = make_queries(4, DIM);

    let run_cold = |cap: usize| {
        let queries = queries.clone();
        async move {
            let probe = Arc::new(VectorOpenProbe::new(1));
            let dataset = open_cold_dataset(uri, cap, probe).await;
            let mut scan = dataset.scan();
            scan.nearest("vector", &queries, 5)
                .unwrap()
                .nprobes(2)
                .quantized_refine(4)
                .with_row_id()
                .project(&[ROW_ID])
                .unwrap();
            scan.analyze_plan().await.unwrap()
        }
    };

    let plan_cap_1 = run_cold(1).await;
    let plan_cap_4 = run_cold(4).await;
    let line_1 = plan_cap_1
        .lines()
        .find(|line| line.contains("ANNIvfBatch"))
        .unwrap();
    let line_4 = plan_cap_4
        .lines()
        .find(|line| line.contains("ANNIvfBatch"))
        .unwrap();

    let ownership_1 = parse_usize_metric(line_1, "quantized_segment_ownership_checks");
    let ownership_4 = parse_usize_metric(line_4, "quantized_segment_ownership_checks");
    assert_eq!(ownership_1, uuids.len());
    assert_eq!(ownership_4, uuids.len());

    let requests_1 = parse_usize_metric(line_1, "requests");
    let requests_4 = parse_usize_metric(line_4, "requests");
    let bytes_1 = parse_usize_metric(line_1, "bytes_read");
    let bytes_4 = parse_usize_metric(line_4, "bytes_read");
    assert!(requests_1 > 0, "{line_1}");
    assert!(bytes_1 > 0, "{line_1}");
    assert_eq!(requests_4, requests_1, "cap1={line_1}\ncap4={line_4}");
    assert_eq!(bytes_4, bytes_1, "cap1={line_1}\ncap4={line_4}");
}

#[tokio::test]
async fn test_quantized_batch_warm_live_handle_reuse() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let params = index_params("ivf_rq");
    let (_source, _uuids) = write_segmented_dataset(uri, &params, 4).await;
    let queries = make_queries(2, DIM);

    let probe = Arc::new(VectorOpenProbe::new(1));
    let dataset = open_cold_dataset(uri, 4, probe.clone()).await;
    let (_plan1, _batch1) = run_batch_scan(&dataset, &queries, Some(4), false).await;
    assert!(probe.index_open_gets() > 0);

    probe.reset_open_gets();
    let (_plan2, _batch2) = run_batch_scan(&dataset, &queries, Some(4), false).await;
    assert_eq!(
        probe.index_open_gets(),
        0,
        "warm query on cached dataset should reuse live vector index handles"
    );

    let no_cache_probe = Arc::new(VectorOpenProbe::new(1));
    let no_cache_ds = DatasetBuilder::from_uri(uri)
        .with_index_cache_size_bytes(0)
        .with_store_params(ObjectStoreParams {
            io_parallelism: Some(4),
            backend_wrappers: vec![no_cache_probe.clone()],
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let (_plan3, _batch3) = run_batch_scan(&no_cache_ds, &queries, Some(4), false).await;
    assert!(no_cache_probe.index_open_gets() > 0);

    no_cache_probe.reset_open_gets();
    let (_plan4, _batch4) = run_batch_scan(&no_cache_ds, &queries, Some(4), false).await;
    assert!(
        no_cache_probe.index_open_gets() > 0,
        "no-cache dataset must reopen index files on each query"
    );
}

#[tokio::test]
async fn test_ann_ivf_batch_opens_segments_concurrently() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let params = index_params("ivf_pq");
    let (_source, _uuids) = write_segmented_dataset(uri, &params, 8).await;
    let queries = make_queries(4, DIM);

    let baseline_probe = Arc::new(VectorOpenProbe::new(1));
    let baseline_ds = open_cold_dataset(uri, 1, baseline_probe.clone()).await;
    let (baseline_plan, baseline_batch) = run_batch_scan(&baseline_ds, &queries, None, true).await;
    let baseline_plan = baseline_plan.unwrap();
    assert!(baseline_plan.contains("ANNIvfBatch"), "{baseline_plan}");
    assert!(
        !baseline_plan.contains("quantized_refine_factor"),
        "{baseline_plan}"
    );
    assert_eq!(baseline_probe.peak_distinct_segments(), 1);
    assert!(baseline_probe.peak_requests() <= 1);
    let expected = extract_result_signature(&baseline_batch);

    let probe = Arc::new(VectorOpenProbe::new(2));
    let dataset = open_cold_dataset(uri, 4, probe.clone()).await;
    let (analyzed, actual_batch) = run_batch_scan(&dataset, &queries, None, true).await;
    let analyzed = analyzed.unwrap();
    assert!(analyzed.contains("ANNIvfBatch"), "{analyzed}");
    assert!(!analyzed.contains("quantized_refine_factor"), "{analyzed}");
    assert!(
        probe.peak_requests() <= 4,
        "peak_requests={} exceeded cap=4",
        probe.peak_requests()
    );
    assert!(
        (2..=4).contains(&probe.peak_distinct_segments()),
        "peak_distinct_segments={} out of 2..=4",
        probe.peak_distinct_segments()
    );
    assert_eq!(extract_result_signature(&actual_batch), expected);
}

#[tokio::test]
async fn test_ann_ivf_batch_searches_in_bounded_windows() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let params = index_params("ivf_pq");
    let (source, uuids) = write_segmented_dataset(uri, &params, 6).await;
    drop(source);
    let queries = make_queries(2, DIM);

    let mut stats_by_cap = Vec::new();
    for cap in [1usize, 2usize] {
        let probe = Arc::new(VectorOpenProbe::new(if cap >= 2 { 2 } else { 1 }));
        let dataset = DatasetBuilder::from_uri(uri)
            .with_index_cache_size_bytes(0)
            .with_metadata_cache_size_bytes(0)
            .with_store_params(ObjectStoreParams {
                io_parallelism: Some(cap),
                backend_wrappers: vec![probe.clone()],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        let mut scan = dataset.scan();
        scan.nearest("vector", &queries, 5)
            .unwrap()
            .nprobes(2)
            .with_row_id()
            .project(&[ROW_ID])
            .unwrap();
        let plan = scan.analyze_plan().await.unwrap();
        let line = plan
            .lines()
            .find(|line| line.contains("ANNIvfBatch"))
            .unwrap();
        assert_eq!(probe.peak_distinct_segments(), cap);
        assert!(
            probe.peak_requests() <= cap,
            "cap={cap} peak_requests={} exceeded cap",
            probe.peak_requests()
        );
        // Inspect window monotonicity on the single `analyze_plan` execution
        // before `try_into_batch` runs a second cold scan.
        let window_indices = probe
            .segment_events()
            .into_iter()
            .map(|uuid| uuids.iter().position(|expected| expected == &uuid).unwrap() / cap)
            .collect::<Vec<_>>();
        assert!(!window_indices.is_empty());
        assert!(
            window_indices.windows(2).all(|w| w[0] <= w[1]),
            "cap={cap} segment reads crossed window boundaries: {window_indices:?}"
        );
        stats_by_cap.push((
            parse_usize_metric(line, "requests"),
            parse_usize_metric(line, "bytes_read"),
        ));
        let batch = scan.try_into_batch().await.unwrap();
        assert_eq!(batch.num_rows(), 10);
    }
    assert!(stats_by_cap[0].0 > 0 && stats_by_cap[0].1 > 0);
    assert_eq!(stats_by_cap[0], stats_by_cap[1]);
}
