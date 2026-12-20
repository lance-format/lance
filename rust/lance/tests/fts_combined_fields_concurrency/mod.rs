// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::Notify;

use arrow_array::types::{Float32Type, Int32Type};
use arrow_array::{RecordBatchIterator, cast::AsArray, record_batch};
use bytes::Bytes;
use futures::stream::BoxStream;
use lance::dataset::builder::DatasetBuilder;
use lance::index::DatasetIndexExt;
use lance::{Dataset, Result};
use lance_core::cache::LanceCache;
use lance_core::utils::tempfile::TempStrDir;
use lance_derive::async_trait;
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::document_tokenizer::DocType;
use lance_index::scalar::inverted::query::{CombinedFieldsQuery, FtsQuery, Tokens};
use lance_index::scalar::inverted::{
    CombinedCorpusStats, CombinedFieldColumn, CombinedFieldsBM25Scorer, InvertedIndex,
    InvertedIndexParams, SCORE_COL, build_combined_bm25_scorer,
};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_io::object_store::{
    ObjectStore as LanceObjectStore, ObjectStoreParams, ObjectStoreRegistry, WrappingObjectStore,
};
use lance_select::RowAddrTreeMap;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as OSResult,
};

struct InFlightGuard {
    in_flight: Arc<Mutex<HashMap<String, usize>>>,
    path: String,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let mut active = self.in_flight.lock().unwrap();
        if let Some(count) = active.get_mut(&self.path) {
            *count -= 1;
            if *count == 0 {
                active.remove(&self.path);
            }
        }
    }
}

/// Records peak in-flight reads for selected FTS file suffixes and optionally
/// injects deterministic per-path delays and errors. Never holds a mutex guard
/// across `.await`.
const OVERLAP_FAILURE_TIMEOUT: Duration = Duration::from_secs(15);
const CAP_PROBE_TIMEOUT: Duration = Duration::from_millis(300);

#[derive(Debug)]
struct FtsReadGate {
    target: usize,
    reached: Notify,
    reached_peak: AtomicUsize,
    failed: AtomicBool,
}

impl FtsReadGate {
    fn new(target: usize) -> Option<Arc<Self>> {
        (target > 1).then(|| {
            Arc::new(Self {
                target,
                reached: Notify::new(),
                reached_peak: AtomicUsize::new(0),
                failed: AtomicBool::new(false),
            })
        })
    }

    fn observe(&self, current: usize) {
        self.reached_peak.fetch_max(current, Ordering::SeqCst);
        if current >= self.target {
            self.reached.notify_waiters();
        }
    }
}

#[derive(Debug)]
struct FtsReadProbe {
    suffixes: &'static [&'static str],
    enabled: Arc<AtomicBool>,
    in_flight: Arc<Mutex<HashMap<String, usize>>>,
    peak: Arc<AtomicUsize>,
    gate: Arc<Mutex<Option<Arc<FtsReadGate>>>>,
    count_requests: bool,
    faults: Arc<HashMap<String, (Duration, &'static str)>>,
}

impl FtsReadProbe {
    fn new(suffixes: &'static [&'static str], hold_until: usize) -> Self {
        Self {
            suffixes,
            enabled: Arc::new(AtomicBool::new(true)),
            in_flight: Arc::new(Mutex::new(HashMap::new())),
            peak: Arc::new(AtomicUsize::new(0)),
            gate: Arc::new(Mutex::new(FtsReadGate::new(hold_until))),
            count_requests: false,
            faults: Arc::new(HashMap::new()),
        }
    }

    fn disabled(suffixes: &'static [&'static str]) -> Self {
        let probe = Self::new(suffixes, 0);
        probe.enabled.store(false, Ordering::SeqCst);
        probe
    }

    fn with_request_count(mut self) -> Self {
        self.count_requests = true;
        self
    }

    fn with_faults(mut self, faults: HashMap<String, (Duration, &'static str)>) -> Self {
        self.faults = Arc::new(faults);
        self
    }

    fn reset_and_enable(&self, hold_until: usize) {
        self.in_flight.lock().unwrap().clear();
        self.peak.store(0, Ordering::SeqCst);
        *self.gate.lock().unwrap() = FtsReadGate::new(hold_until);
        self.enabled.store(true, Ordering::SeqCst);
    }

    fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }
}

impl WrappingObjectStore for FtsReadProbe {
    fn wrap(&self, _store_prefix: &str, original: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
        Arc::new(FtsReadProbeStore {
            inner: original,
            suffixes: self.suffixes,
            enabled: self.enabled.clone(),
            in_flight: self.in_flight.clone(),
            peak: self.peak.clone(),
            gate: self.gate.clone(),
            count_requests: self.count_requests,
            faults: self.faults.clone(),
        })
    }

    fn wrap_paginated(
        &self,
        _store_prefix: &str,
        _original: Arc<dyn object_store::list::PaginatedListStore>,
    ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
        None
    }
}

#[derive(Debug)]
struct FtsReadProbeStore {
    inner: Arc<dyn ObjectStore>,
    suffixes: &'static [&'static str],
    enabled: Arc<AtomicBool>,
    in_flight: Arc<Mutex<HashMap<String, usize>>>,
    peak: Arc<AtomicUsize>,
    gate: Arc<Mutex<Option<Arc<FtsReadGate>>>>,
    count_requests: bool,
    faults: Arc<HashMap<String, (Duration, &'static str)>>,
}

impl fmt::Display for FtsReadProbeStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FtsReadProbeStore")
    }
}

impl FtsReadProbeStore {
    async fn before_read(&self, location: &Path) -> OSResult<Option<InFlightGuard>> {
        let path = location.as_ref();
        if let Some((delay, message)) = self
            .faults
            .iter()
            .find(|(needle, _)| path.contains(needle.as_str()))
            .map(|(_, fault)| *fault)
        {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            return Err(object_store::Error::Generic {
                store: "FtsReadProbeStore",
                source: message.into(),
            });
        }
        if !self.enabled.load(Ordering::SeqCst)
            || !self.suffixes.iter().any(|suffix| path.ends_with(suffix))
        {
            return Ok(None);
        }
        let path_owned = path.to_string();
        let current = {
            let mut active = self.in_flight.lock().unwrap();
            *active.entry(path_owned.clone()).or_insert(0) += 1;
            if self.count_requests {
                active.values().sum()
            } else {
                active.len()
            }
        };
        let guard = InFlightGuard {
            in_flight: self.in_flight.clone(),
            path: path_owned,
        };
        self.peak.fetch_max(current, Ordering::SeqCst);
        let gate = self.gate.lock().unwrap().clone();
        if let Some(gate) = gate {
            gate.observe(current);
            let deadline = if gate.target > 2 {
                CAP_PROBE_TIMEOUT
            } else {
                OVERLAP_FAILURE_TIMEOUT
            };
            loop {
                let notified = gate.reached.notified();
                if gate.reached_peak.load(Ordering::SeqCst) >= gate.target {
                    break;
                }
                if gate.failed.load(Ordering::SeqCst) {
                    return Err(object_store::Error::Generic {
                        store: "FtsReadProbeStore",
                        source: "expected FTS reads to reach the concurrency target".into(),
                    });
                }
                if tokio::time::timeout(deadline, notified).await.is_err() {
                    if gate.target <= 2 {
                        gate.failed.store(true, Ordering::SeqCst);
                        gate.reached.notify_waiters();
                        return Err(object_store::Error::Generic {
                            store: "FtsReadProbeStore",
                            source: "expected FTS reads to reach the concurrency target".into(),
                        });
                    }
                    break;
                }
            }
        }
        Ok(Some(guard))
    }
}

#[async_trait]
impl ObjectStore for FtsReadProbeStore {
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
        let _guard = if options.head {
            None
        } else {
            self.before_read(location).await?
        };
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
        let _guard = self.before_read(location).await?;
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

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> OSResult<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

fn make_four_column_batch(seg: i32, rows_per_seg: i32) -> arrow_array::RecordBatch {
    let ids: Vec<i32> = (0..rows_per_seg).map(|i| seg * rows_per_seg + i).collect();
    let make_col = |prefix: &str| -> Vec<String> {
        (0..rows_per_seg)
            .map(|i| {
                let mut text = format!("{prefix} seg{seg}_row{i} common");
                if i % 2 == 0 {
                    text.push_str(" alpha");
                }
                if i % 3 == 0 {
                    text.push_str(" beta");
                }
                text
            })
            .collect()
    };
    record_batch!(
        ("id", Int32, ids),
        ("title", Utf8, make_col("title")),
        ("subtitle", Utf8, make_col("subtitle")),
        ("summary", Utf8, make_col("summary")),
        ("body", Utf8, make_col("body"))
    )
    .unwrap()
}

async fn write_four_column_dataset(uri: &str, columns: &[&str], segments: i32) -> Dataset {
    let first = make_four_column_batch(0, 32);
    let schema = first.schema();
    let mut ds = Dataset::write(RecordBatchIterator::new([Ok(first)], schema), uri, None)
        .await
        .unwrap();
    let params = InvertedIndexParams::default().lower_case(true).stem(false);
    for col in columns {
        ds.create_index(
            &[*col],
            IndexType::Inverted,
            Some(format!("{col}_idx")),
            &params,
            false,
        )
        .await
        .unwrap();
    }
    for seg in 1..segments {
        let batch = make_four_column_batch(seg, 32);
        let schema = batch.schema();
        ds.append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    ds
}

async fn run_combined_scores(
    ds: &Dataset,
    columns: &[&str],
    terms: &str,
) -> Result<HashMap<i32, u32>> {
    let query = CombinedFieldsQuery::try_new(
        terms.to_string(),
        columns.iter().map(|c| (*c).to_string()).collect(),
    )?;
    let mut scan = ds.scan();
    scan.full_text_search(FullTextSearchQuery::new_query(FtsQuery::CombinedFields(
        query,
    )))?
    .project(&["id", SCORE_COL])?;
    let batch = scan.try_into_batch().await?;
    let ids = batch["id"].as_primitive::<Int32Type>();
    let scores = batch[SCORE_COL].as_primitive::<Float32Type>();
    Ok((0..batch.num_rows())
        .map(|i| (ids.value(i), scores.value(i).to_bits()))
        .collect())
}

async fn load_cold_columns(
    uri: &str,
    column_names: &[&str],
    store_params_for_col: impl Fn(usize) -> ObjectStoreParams,
    stale_rows: Option<Arc<RowAddrTreeMap>>,
) -> Vec<CombinedFieldColumn> {
    let ds = Dataset::open(uri).await.unwrap();
    let mut columns = Vec::with_capacity(column_names.len());
    for (slot, col) in column_names.iter().enumerate() {
        let mut params = store_params_for_col(slot);
        // Keep the initial tail read to 64 bytes (> 40-byte footer) so small
        // fixture `invert.lance` files do not satisfy later stats reads from the
        // open-time `observed_tail` buffer without issuing an object-store GET.
        params.block_size.get_or_insert(64);
        let (store, root) = LanceObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            uri,
            &params,
        )
        .await
        .unwrap();
        let metas = ds
            .load_indices_by_name(&format!("{col}_idx"))
            .await
            .unwrap();
        assert!(!metas.is_empty());
        let mut indices = Vec::with_capacity(metas.len());
        let indices_root = root.join("_indices");
        for meta in metas {
            let index_dir = indices_root.clone().join(meta.uuid.to_string());
            let index_store = Arc::new(LanceIndexStore::new(
                store.clone(),
                index_dir,
                Arc::new(LanceCache::no_cache()),
            ));
            let index = InvertedIndex::load(index_store, None, &LanceCache::no_cache())
                .in_domain_of_version(meta.index_version as u32)
                .await
                .unwrap();
            indices.push(index);
        }
        columns.push(CombinedFieldColumn {
            column: (*col).to_string(),
            weight: 1.0,
            indices,
            stale_rows: stale_rows.clone(),
        });
    }
    columns
}

fn scorer_snapshot(scorer: &CombinedFieldsBM25Scorer) -> (usize, u32, Vec<(String, usize)>) {
    let mut freqs: Vec<(String, usize)> = scorer
        .doc_freq()
        .iter()
        .map(|(k, v)| (k.clone(), *v))
        .collect();
    freqs.sort();
    (scorer.doc_count(), scorer.avg_doc_length().to_bits(), freqs)
}

#[tokio::test]
async fn combined_fields_opens_columns_and_loads_bm25_stats_concurrently() {
    let cols = ["title", "subtitle", "summary", "body"];

    // Part A: 1 segment per column across 4 columns ensures per-column open
    // parallelism cannot be masked by intra-column segment parallelism.
    let single_seg_dir = TempStrDir::default();
    let _ds = write_four_column_dataset(single_seg_dir.as_str(), &cols, 1).await;

    let open_probe = Arc::new(FtsReadProbe::new(&["metadata.lance"], 2));
    let ds_parallel = DatasetBuilder::from_uri(single_seg_dir.as_str())
        .with_index_cache_size_bytes(0)
        .with_store_params(ObjectStoreParams {
            object_store_wrapper: Some(open_probe.clone()),
            io_parallelism: Some(4),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let parallel_scores = run_combined_scores(&ds_parallel, &cols, "alpha beta")
        .await
        .unwrap();
    let open_peak = open_probe.peak();
    assert!(
        (2..=4).contains(&open_peak),
        "expected concurrent column open peak in 2..=4, got {open_peak}"
    );

    let ds_serial = DatasetBuilder::from_uri(single_seg_dir.as_str())
        .with_index_cache_size_bytes(0)
        .with_store_params(ObjectStoreParams {
            io_parallelism: Some(1),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let serial_scores = run_combined_scores(&ds_serial, &cols, "alpha beta")
        .await
        .unwrap();
    assert_eq!(parallel_scores, serial_scores);

    // Part B: 4 columns x 2 segments isolates flattened C x S stats I/O.
    let multi_seg_dir = TempStrDir::default();
    let _ds = write_four_column_dataset(multi_seg_dir.as_str(), &cols, 2).await;
    let tokens = Tokens::new(vec!["alpha".to_string(), "beta".to_string()], DocType::Text);

    let stats_probe = Arc::new(FtsReadProbe::disabled(&["invert.lance"]));
    let parallel_cols = load_cold_columns(
        multi_seg_dir.as_str(),
        &cols,
        |_| ObjectStoreParams {
            object_store_wrapper: Some(stats_probe.clone()),
            io_parallelism: Some(4),
            ..Default::default()
        },
        None,
    )
    .await;
    stats_probe.reset_and_enable(2);
    let parallel_scorer = build_combined_bm25_scorer(
        &parallel_cols,
        &tokens,
        CombinedCorpusStats::IndexOnly,
        None,
    )
    .await
    .unwrap();
    let stats_peak = stats_probe.peak();
    assert!(
        (2..=4).contains(&stats_peak),
        "expected concurrent stats read peak in 2..=4, got {stats_peak}"
    );

    let serial_cols = load_cold_columns(
        multi_seg_dir.as_str(),
        &cols,
        |_| ObjectStoreParams {
            io_parallelism: Some(1),
            ..Default::default()
        },
        None,
    )
    .await;
    let serial_scorer =
        build_combined_bm25_scorer(&serial_cols, &tokens, CombinedCorpusStats::IndexOnly, None)
            .await
            .unwrap();
    assert_eq!(
        scorer_snapshot(&parallel_scorer),
        scorer_snapshot(&serial_scorer)
    );
}

#[tokio::test]
async fn combined_fields_honors_tightest_remote_base_io_parallelism() {
    let cols = ["title", "subtitle", "summary", "body"];
    let source_dir = TempStrDir::default();
    let target_dir = TempStrDir::default();
    let mut source = write_four_column_dataset(source_dir.as_str(), &cols, 3).await;
    source
        .shallow_clone(target_dir.as_str(), source.version_id(), None)
        .await
        .unwrap();
    drop(source);

    let cloned_meta = Dataset::open(target_dir.as_str()).await.unwrap();
    assert!(
        cloned_meta
            .load_indices()
            .await
            .unwrap()
            .iter()
            .all(|meta| meta.base_id.is_some())
    );
    let base_uri = cloned_meta
        .manifest
        .base_paths
        .values()
        .next()
        .unwrap()
        .path
        .clone();
    drop(cloned_meta);

    let base_open_probe = Arc::new(FtsReadProbe::new(&["metadata.lance"], 3));
    let ds = DatasetBuilder::from_uri(target_dir.as_str())
        .with_index_cache_size_bytes(0)
        .with_store_params(ObjectStoreParams {
            io_parallelism: Some(8),
            ..Default::default()
        })
        .with_base_store_params(
            &base_uri,
            ObjectStoreParams {
                object_store_wrapper: Some(base_open_probe.clone()),
                io_parallelism: Some(2),
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    let _scores = run_combined_scores(&ds, &cols, "alpha beta").await.unwrap();
    let open_peak = base_open_probe.peak();
    assert_eq!(
        open_peak, 2,
        "expected tightest base open concurrency to stay at 2, got {open_peak}"
    );

    // Mixed backing stores on scorer build: 3 columns with parallelism 8 and
    // 1 column with parallelism 2 must cap the entire flattened stats wave at 2.
    let stats_probe = Arc::new(FtsReadProbe::disabled(&["invert.lance"]));
    let mixed_cols = load_cold_columns(
        source_dir.as_str(),
        &cols,
        |slot| ObjectStoreParams {
            object_store_wrapper: Some(stats_probe.clone()),
            io_parallelism: Some(if slot == 3 { 2 } else { 8 }),
            ..Default::default()
        },
        None,
    )
    .await;
    let tokens = Tokens::new(vec!["alpha".to_string(), "beta".to_string()], DocType::Text);
    stats_probe.reset_and_enable(3);
    let _scorer =
        build_combined_bm25_scorer(&mixed_cols, &tokens, CombinedCorpusStats::IndexOnly, None)
            .await
            .unwrap();
    let stats_peak = stats_probe.peak();
    assert_eq!(
        stats_peak, 2,
        "expected tightest store stats concurrency to stay at 2, got {stats_peak}"
    );
}

#[tokio::test]
async fn combined_fields_stale_overlay_stats_overlap_within_cap() {
    let cols = ["title", "subtitle"];
    let dir = TempStrDir::default();
    let _ds = write_four_column_dataset(dir.as_str(), &cols, 2).await;
    let tokens = Tokens::new(vec!["alpha".to_string(), "beta".to_string()], DocType::Text);
    let stale_rows = Arc::new(RowAddrTreeMap::from_iter([0u64, 1u64 << 32]));

    // Single-segment overlap check: 1 column x 1 segment isolates concurrent
    // base/stale posting reads from `part_0_invert.lance`.
    let overlap_probe = Arc::new(FtsReadProbe::disabled(&["invert.lance"]).with_request_count());
    let overlap_cols = load_cold_columns(
        dir.as_str(),
        &cols[..1],
        |_| ObjectStoreParams {
            object_store_wrapper: Some(overlap_probe.clone()),
            io_parallelism: Some(2),
            ..Default::default()
        },
        Some(stale_rows.clone()),
    )
    .await;
    let single_seg_col = vec![CombinedFieldColumn {
        column: overlap_cols[0].column.clone(),
        weight: overlap_cols[0].weight,
        indices: vec![Arc::clone(&overlap_cols[0].indices[0])],
        stale_rows: overlap_cols[0].stale_rows.clone(),
    }];
    overlap_probe.reset_and_enable(2);
    let _overlap_scorer = build_combined_bm25_scorer(
        &single_seg_col,
        &tokens,
        CombinedCorpusStats::IndexOnly,
        None,
    )
    .await
    .unwrap();
    let overlap_peak = overlap_probe.peak();
    assert_eq!(
        overlap_peak, 2,
        "expected single-segment base/stale stats overlap peak to equal 2, got {overlap_peak}"
    );

    // Multi-segment cap check: the gate holds the first two paths while a
    // third distinct admission is attempted, and the exact peak catches leaks.
    let probe = Arc::new(FtsReadProbe::disabled(&["docs.lance", "invert.lance"]));
    let parallel_cols = load_cold_columns(
        dir.as_str(),
        &cols,
        |_| ObjectStoreParams {
            object_store_wrapper: Some(probe.clone()),
            io_parallelism: Some(2),
            ..Default::default()
        },
        Some(stale_rows.clone()),
    )
    .await;
    probe.reset_and_enable(3);
    let parallel_scorer = build_combined_bm25_scorer(
        &parallel_cols,
        &tokens,
        CombinedCorpusStats::IndexOnly,
        None,
    )
    .await
    .unwrap();
    let peak = probe.peak();
    assert_eq!(
        peak, 2,
        "expected stale overlay stats concurrency to equal cap 2, got {peak}"
    );

    let serial_cols = load_cold_columns(
        dir.as_str(),
        &cols,
        |_| ObjectStoreParams {
            io_parallelism: Some(1),
            ..Default::default()
        },
        Some(stale_rows),
    )
    .await;
    let serial_scorer =
        build_combined_bm25_scorer(&serial_cols, &tokens, CombinedCorpusStats::IndexOnly, None)
            .await
            .unwrap();
    assert_eq!(
        scorer_snapshot(&parallel_scorer),
        scorer_snapshot(&serial_scorer)
    );
}

#[tokio::test]
async fn combined_fields_preserves_deterministic_error_order() {
    // Case A: tokenizer mismatch must report col1 vs col0 regardless of completion order.
    let mismatch_dir = TempStrDir::default();
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2]),
        ("col0", Utf8, ["alpha beta", "gamma", "delta"]),
        ("col1", Utf8, ["alpha beta", "gamma", "delta"]),
        ("col2", Utf8, ["alpha beta", "gamma", "delta"])
    )
    .unwrap();
    let schema = batch.schema();
    let mut mismatch_ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        mismatch_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    for (col, tokenizer) in [
        ("col0", "simple"),
        ("col1", "whitespace"),
        ("col2", "ngram"),
    ] {
        let params = InvertedIndexParams::default().base_tokenizer(tokenizer.to_string());
        mismatch_ds
            .create_index(&[col], IndexType::Inverted, None, &params, false)
            .await
            .unwrap();
    }
    let err = run_combined_scores(&mismatch_ds, &["col0", "col1", "col2"], "alpha")
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("column 'col1' differs from column 'col0'"),
        "unexpected tokenizer mismatch error: {err}"
    );

    // Case B: delayed error on col0 must win over immediate error on col2.
    let fault_dir = TempStrDir::default();
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2]),
        ("col0", Utf8, ["alpha beta", "gamma", "delta"]),
        ("col1", Utf8, ["alpha beta", "gamma", "delta"]),
        ("col2", Utf8, ["alpha beta", "gamma", "delta"])
    )
    .unwrap();
    let schema = batch.schema();
    let mut fault_ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        fault_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let params = InvertedIndexParams::default().base_tokenizer("simple".to_string());
    for col in ["col0", "col1", "col2"] {
        fault_ds
            .create_index(
                &[col],
                IndexType::Inverted,
                Some(format!("{col}_idx")),
                &params,
                false,
            )
            .await
            .unwrap();
    }
    let col0_uuid = fault_ds.load_indices_by_name("col0_idx").await.unwrap()[0]
        .uuid
        .to_string();
    let col2_uuid = fault_ds.load_indices_by_name("col2_idx").await.unwrap()[0]
        .uuid
        .to_string();
    let faults = HashMap::from([
        (
            format!("{col0_uuid}/metadata.lance"),
            (Duration::from_millis(40), "injected-col0-error"),
        ),
        (
            format!("{col2_uuid}/metadata.lance"),
            (Duration::ZERO, "injected-col2-error"),
        ),
    ]);
    let probe = Arc::new(FtsReadProbe::disabled(&[]).with_faults(faults));
    let fault_reader = DatasetBuilder::from_uri(fault_dir.as_str())
        .with_index_cache_size_bytes(0)
        .with_store_params(ObjectStoreParams {
            object_store_wrapper: Some(probe),
            io_parallelism: Some(4),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let err = run_combined_scores(&fault_reader, &["col0", "col1", "col2"], "alpha")
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("injected-col0-error"),
        "expected col0 error to win deterministically, got: {err}"
    );
    assert!(
        !err.contains("injected-col2-error"),
        "unexpected col2 error surfaced ahead of col0: {err}"
    );
}
