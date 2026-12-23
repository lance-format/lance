// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow_array::{RecordBatch, RecordBatchIterator, record_batch};
use arrow_schema::ArrowError;
use futures::stream::BoxStream;
use lance::dataset::WriteParams;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::scanner::{HitRelation, MetadataRequest, TotalHits, TrackTotalHits};
use lance::index::DatasetIndexExt;
use lance::{Dataset, Result};
use lance_core::utils::tempfile::TempStrDir;
use lance_derive::async_trait;
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::InvertedIndexParams;
use lance_index::scalar::inverted::query::{FtsQuery, MatchQuery};
use lance_io::object_store::ObjectStoreParams;
use lance_io::storage::{
    BackendWrapper, CopyOptions, Error as StorageError, GetOptions, GetResult, ListResult,
    MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as OSResult,
    StorageBackend,
};

const SEGMENTS: usize = 8;
const ROWS_PER_SEGMENT: usize = 20;
const HITS_PER_SEGMENT: usize = 5;

fn segment_uuid_from_path(path: &str) -> Option<&str> {
    let (_, rest) = path.split_once("_indices/")?;
    let uuid = rest.split('/').next()?;
    (!uuid.is_empty()).then_some(uuid)
}

#[derive(Debug, Default)]
struct ProbeState {
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
    peak_distinct_segments: AtomicUsize,
    active_segments: Mutex<HashMap<String, usize>>,
    opened_order: Mutex<Vec<String>>,
    opened_set: Mutex<BTreeSet<String>>,
    faults: Mutex<HashMap<String, Duration>>,
}

#[derive(Debug)]
struct FtsReadProbe {
    state: Arc<ProbeState>,
    hold_until_segments: usize,
    track_deletions: bool,
}

impl FtsReadProbe {
    fn new(hold_until_segments: usize, track_deletions: bool) -> Self {
        Self {
            state: Arc::new(ProbeState::default()),
            hold_until_segments,
            track_deletions,
        }
    }

    fn with_faults(self, faults: HashMap<String, Duration>) -> Self {
        *self.state.faults.lock().unwrap() = faults;
        self
    }

    fn peak_in_flight(&self) -> usize {
        self.state.peak_in_flight.load(Ordering::SeqCst)
    }

    fn peak_distinct_segments(&self) -> usize {
        self.state.peak_distinct_segments.load(Ordering::SeqCst)
    }

    fn opened_order(&self) -> Vec<String> {
        self.state.opened_order.lock().unwrap().clone()
    }

    fn opened_count(&self) -> usize {
        self.state.opened_set.lock().unwrap().len()
    }
}

impl BackendWrapper for FtsReadProbe {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(FtsReadProbeStore {
            inner: original,
            state: self.state.clone(),
            hold_until_segments: self.hold_until_segments,
            track_deletions: self.track_deletions,
        })
    }
}

#[derive(Debug)]
struct FtsReadProbeStore {
    inner: Arc<dyn StorageBackend>,
    state: Arc<ProbeState>,
    hold_until_segments: usize,
    track_deletions: bool,
}

impl fmt::Display for FtsReadProbeStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FtsReadProbeStore")
    }
}

#[async_trait]
impl StorageBackend for FtsReadProbeStore {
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
        let path = location.as_ref();
        let seg_uuid = segment_uuid_from_path(path).map(str::to_owned);
        let is_deletion = path.contains("_deletions/");
        if seg_uuid.is_none() && !(self.track_deletions && is_deletion) {
            return self.inner.get_opts(location, options).await;
        }

        if let Some(uuid) = &seg_uuid {
            {
                let mut opened_set = self.state.opened_set.lock().unwrap();
                if opened_set.insert(uuid.clone()) {
                    self.state.opened_order.lock().unwrap().push(uuid.clone());
                }
            }

            let fault_delay = self.state.faults.lock().unwrap().get(uuid).copied();
            if let Some(delay) = fault_delay {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                return Err(StorageError::NotFound {
                    path: location.to_string(),
                    source: Box::new(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("injected failure for {uuid}"),
                    )),
                });
            }
        }

        let in_flight = self.state.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.state
            .peak_in_flight
            .fetch_max(in_flight, Ordering::SeqCst);

        if let Some(uuid) = &seg_uuid {
            let distinct = {
                let mut active = self.state.active_segments.lock().unwrap();
                *active.entry(uuid.clone()).or_insert(0) += 1;
                active.len()
            };
            self.state
                .peak_distinct_segments
                .fetch_max(distinct, Ordering::SeqCst);
        }

        if seg_uuid.is_some() && self.hold_until_segments > 1 {
            // Serial runs never hit `hold_until_segments` and exit via timeout.
            let _ = tokio::time::timeout(Duration::from_millis(150), async {
                while self.state.peak_distinct_segments.load(Ordering::SeqCst)
                    < self.hold_until_segments
                {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await;
        }

        let result = self.inner.get_opts(location, options).await;

        if let Some(uuid) = &seg_uuid {
            let mut active = self.state.active_segments.lock().unwrap();
            if let Some(count) = active.get_mut(uuid) {
                *count -= 1;
                if *count == 0 {
                    active.remove(uuid);
                }
            }
        }
        self.state.in_flight.fetch_sub(1, Ordering::SeqCst);
        result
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

fn make_segment_batch(
    seg: usize,
) -> RecordBatchIterator<std::vec::IntoIter<std::result::Result<RecordBatch, ArrowError>>> {
    let ids: Vec<i32> = (0..ROWS_PER_SEGMENT)
        .map(|i| (seg * ROWS_PER_SEGMENT + i) as i32)
        .collect();
    let texts: Vec<String> = (0..ROWS_PER_SEGMENT)
        .map(|i| {
            if i < HITS_PER_SEGMENT {
                format!("seg_{seg}_row_{i} needle filler")
            } else {
                format!("seg_{seg}_row_{i} haystack filler")
            }
        })
        .collect();
    let batch = record_batch!(("id", Int32, ids), ("text", Utf8, texts)).unwrap();
    let schema = batch.schema();
    RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema)
}

async fn write_segmented_fts_dataset(uri: &str, with_deletions: bool) -> Dataset {
    let params = WriteParams {
        enable_stable_row_ids: false,
        ..Default::default()
    };
    let mut ds = Dataset::write(make_segment_batch(0), uri, Some(params.clone()))
        .await
        .unwrap();
    let fts_params = InvertedIndexParams::default().lower_case(true).stem(false);
    ds.create_index(&["text"], IndexType::Inverted, None, &fts_params, false)
        .await
        .unwrap();
    for seg in 1..SEGMENTS {
        ds.append(make_segment_batch(seg), Some(params.clone()))
            .await
            .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    if with_deletions {
        ds.delete(&format!("id % {ROWS_PER_SEGMENT} < 2"))
            .await
            .unwrap();
    }
    assert_eq!(ds.load_indices().await.unwrap().len(), SEGMENTS);
    ds
}

async fn open_cold_with_probe(
    uri: &str,
    io_parallelism: usize,
    probe: Arc<FtsReadProbe>,
) -> Dataset {
    let params = ObjectStoreParams {
        io_parallelism: Some(io_parallelism),
        backend_wrappers: vec![probe],
        ..Default::default()
    };
    DatasetBuilder::from_uri(uri)
        .with_index_cache_size_bytes(0)
        .with_store_params(params)
        .load()
        .await
        .unwrap()
}

async fn run_total_hits(
    ds: &Dataset,
    limit: Option<i64>,
    filter: Option<&str>,
    mode: TrackTotalHits,
) -> Result<TotalHits> {
    let query: FtsQuery = MatchQuery::new("needle".into())
        .with_column(Some("text".into()))
        .into();
    let mut scan = ds.scan();
    scan.full_text_search(FullTextSearchQuery::new_query(query))?;
    if let Some(expr) = filter {
        scan.filter(expr)?.prefilter(true);
    }
    if let Some(limit) = limit {
        scan.limit(Some(limit), None)?;
    }
    let metadata = scan
        .try_into_stream_with_metadata(MetadataRequest::new().track_total_hits(mode))
        .await
        .map_err(|e| lance::Error::internal(e.to_string()))?
        .finish()
        .await?;
    Ok(metadata.total_hits.expect("total_hits requested"))
}

#[tokio::test]
async fn test_fts_total_hits_exact_counts_segments_concurrently_within_primary_cap() {
    let dir = TempStrDir::default();
    let _ds = write_segmented_fts_dataset(dir.as_str(), false).await;
    let expected = ((SEGMENTS * HITS_PER_SEGMENT) as u64, HitRelation::Exact);

    for cap in [1usize, 2, 4] {
        let probe = Arc::new(FtsReadProbe::new(cap, false));
        let ds = open_cold_with_probe(dir.as_str(), cap, probe.clone()).await;
        let hits = run_total_hits(&ds, Some(0), None, TrackTotalHits::Exact)
            .await
            .unwrap();
        assert_eq!((hits.value, hits.relation), expected, "cap={cap}");
        assert!(
            probe.peak_in_flight() <= cap,
            "cap={cap} exceeded primary io_parallelism: {}",
            probe.peak_in_flight()
        );
        match cap {
            1 => assert_eq!(probe.peak_distinct_segments(), 1),
            2 => assert_eq!(probe.peak_distinct_segments(), 2),
            4 => assert!((2..=4).contains(&probe.peak_distinct_segments())),
            _ => unreachable!(),
        }
    }
}

#[tokio::test]
async fn test_fts_total_hits_with_deletions_respects_primary_cap_without_nested_fanout() {
    let dir = TempStrDir::default();
    let _ds = write_segmented_fts_dataset(dir.as_str(), true).await;
    let expected = (
        (SEGMENTS * (HITS_PER_SEGMENT - 2)) as u64,
        HitRelation::Exact,
    );

    let probe = Arc::new(FtsReadProbe::new(2, true));
    let ds = open_cold_with_probe(dir.as_str(), 2, probe.clone()).await;
    let hits = run_total_hits(&ds, Some(0), None, TrackTotalHits::Exact)
        .await
        .unwrap();
    assert_eq!((hits.value, hits.relation), expected);
    assert_eq!(probe.peak_in_flight(), 2);
    assert_eq!(probe.peak_distinct_segments(), 2);
}

#[tokio::test]
async fn test_fts_total_hits_respects_tighter_remote_base_cap() {
    let source_dir = TempStrDir::default();
    let clone_dir = TempStrDir::default();
    let mut source = write_segmented_fts_dataset(source_dir.as_str(), false).await;
    let cloned = source
        .shallow_clone(clone_dir.as_str(), source.version_id(), None)
        .await
        .unwrap();
    let base_path = cloned
        .manifest()
        .base_paths
        .values()
        .next()
        .expect("shallow clone registers source base")
        .path
        .clone();
    drop(cloned);
    drop(source);

    let base_probe = Arc::new(FtsReadProbe::new(2, false));
    let primary_params = ObjectStoreParams {
        io_parallelism: Some(8),
        ..Default::default()
    };
    let base_params = ObjectStoreParams {
        io_parallelism: Some(2),
        backend_wrappers: vec![base_probe.clone()],
        ..Default::default()
    };
    let ds = DatasetBuilder::from_uri(clone_dir.as_str())
        .with_index_cache_size_bytes(0)
        .with_store_params(primary_params)
        .with_base_store_params(&base_path, base_params)
        .load()
        .await
        .unwrap();

    let hits = run_total_hits(&ds, Some(0), None, TrackTotalHits::Exact)
        .await
        .unwrap();
    assert_eq!(
        (hits.value, hits.relation),
        ((SEGMENTS * HITS_PER_SEGMENT) as u64, HitRelation::Exact)
    );
    assert!(
        base_probe.peak_in_flight() <= 2,
        "remote base exceeded io_parallelism=2: {}",
        base_probe.peak_in_flight()
    );
    assert_eq!(
        base_probe.peak_distinct_segments(),
        2,
        "expected concurrent segment opens capped at 2"
    );
}

#[tokio::test]
async fn test_fts_total_hits_upto_cap_early_stop_and_certification_parity() {
    let dir = TempStrDir::default();
    let _ds = write_segmented_fts_dataset(dir.as_str(), false).await;

    // Spans 3 segments (5 hits each); wave_size = cap = 2 stops after wave 1 (<= 4 segments).
    let probe = Arc::new(FtsReadProbe::new(2, false));
    let ds = open_cold_with_probe(dir.as_str(), 2, probe.clone()).await;
    let hits = run_total_hits(
        &ds,
        Some(0),
        None,
        TrackTotalHits::UpTo(NonZeroU64::new(15).unwrap()),
    )
    .await
    .unwrap();
    assert_eq!(
        (hits.value, hits.relation),
        (15, HitRelation::GreaterThanOrEqual)
    );
    assert!(
        probe.opened_count() < SEGMENTS,
        "UpTo(15) should stop before opening all {SEGMENTS} segments, opened {}",
        probe.opened_count()
    );

    // Met within wave 0 (<= 2 segments).
    let probe = Arc::new(FtsReadProbe::new(2, false));
    let ds = open_cold_with_probe(dir.as_str(), 2, probe.clone()).await;
    let hits = run_total_hits(
        &ds,
        Some(0),
        None,
        TrackTotalHits::UpTo(NonZeroU64::new(3).unwrap()),
    )
    .await
    .unwrap();
    assert_eq!(
        (hits.value, hits.relation),
        (3, HitRelation::GreaterThanOrEqual)
    );
    assert!(
        probe.opened_count() <= 2,
        "UpTo(3) should stop in wave 0, opened {}",
        probe.opened_count()
    );

    // Above total hits across all 8 segments.
    let probe = Arc::new(FtsReadProbe::new(2, false));
    let ds = open_cold_with_probe(dir.as_str(), 2, probe.clone()).await;
    let hits = run_total_hits(
        &ds,
        Some(0),
        None,
        TrackTotalHits::UpTo(NonZeroU64::new(100).unwrap()),
    )
    .await
    .unwrap();
    assert_eq!(
        (hits.value, hits.relation),
        ((SEGMENTS * HITS_PER_SEGMENT) as u64, HitRelation::Exact)
    );
    assert_eq!(probe.opened_count(), SEGMENTS);
}

#[tokio::test]
async fn test_fts_total_hits_error_ordering_and_residual_fallback_parity() {
    let dir = TempStrDir::default();
    let mut ds = write_segmented_fts_dataset(dir.as_str(), false).await;

    // Discover the exact segment traversal order under cap = 1.
    let order_probe = Arc::new(FtsReadProbe::new(1, false));
    let cold_ds = open_cold_with_probe(dir.as_str(), 1, order_probe.clone()).await;
    let _ = run_total_hits(&cold_ds, Some(0), None, TrackTotalHits::Exact)
        .await
        .unwrap();
    let ordered_uuids = order_probe.opened_order();
    assert_eq!(ordered_uuids.len(), SEGMENTS);
    let first_uuid = ordered_uuids[0].clone();
    let third_uuid = ordered_uuids[2].clone();

    // Fail segment 0 after 40 ms and segment 2 immediately; segment 0's error must win.
    let faults = HashMap::from([
        (first_uuid.clone(), Duration::from_millis(40)),
        (third_uuid.clone(), Duration::ZERO),
    ]);
    let fault_probe = Arc::new(FtsReadProbe::new(1, false).with_faults(faults));
    let fault_ds = open_cold_with_probe(dir.as_str(), 4, fault_probe).await;
    let err = run_total_hits(&fault_ds, Some(0), None, TrackTotalHits::Exact)
        .await
        .expect_err("expected injected segment open failure");
    let err_msg = err.to_string();
    assert!(
        err_msg.contains(&first_uuid),
        "expected earliest segment error ({first_uuid}), got: {err_msg}"
    );
    assert!(
        !err_msg.contains(&third_uuid),
        "later segment error ({third_uuid}) should not win: {err_msg}"
    );

    // Append an unindexed residual fragment and verify exact + prefiltered parity.
    ds.append(
        make_segment_batch(SEGMENTS),
        Some(WriteParams {
            enable_stable_row_ids: false,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    drop(ds);

    let expected_unfiltered = (
        ((SEGMENTS + 1) * HITS_PER_SEGMENT) as u64,
        HitRelation::Exact,
    );
    let expected_filtered = (((SEGMENTS + 1) * 3) as u64, HitRelation::Exact);
    let mut results = Vec::new();
    for cap in [1usize, 4] {
        let probe = Arc::new(FtsReadProbe::new(1, false));
        let ds = open_cold_with_probe(dir.as_str(), cap, probe).await;
        let unfiltered = run_total_hits(&ds, Some(0), None, TrackTotalHits::Exact)
            .await
            .unwrap();
        let filtered = run_total_hits(&ds, Some(0), Some("id % 2 == 0"), TrackTotalHits::Exact)
            .await
            .unwrap();
        assert_eq!(
            (unfiltered.value, unfiltered.relation),
            expected_unfiltered,
            "cap={cap}"
        );
        assert_eq!(
            (filtered.value, filtered.relation),
            expected_filtered,
            "cap={cap}"
        );
        results.push((unfiltered, filtered));
    }
    assert_eq!(results[0], results[1]);
}
