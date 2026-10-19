// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Planned reads of the partitions an IVF search probes (WaRP).
//!
//! By default a search loads each probed partition with its own read, so the
//! I/O scheduler only coalesces ranges within one partition and an object
//! store sees at least one request per uncached partition. With a request
//! planner, a search that scores every partition in its range first loads all
//! of the uncached ones with one read, whose byte ranges the WaRP planner
//! ([`lance_core::utils::request_planner`]) groups into range reads. The probe
//! set, and so the results, do not change.
//!
//! The planner is chosen when an index opens: `LANCE_IVF_REQUEST_PLANNER` set
//! to `warp` or `off` decides for the process, and otherwise the session
//! does (`Session::with_ivf_request_planner`).

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::{Arc, LazyLock};

use arrow_array::{ArrayRef, UInt32Array};
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryStreamExt};
use lance_core::utils::request_planner::{RequestPlanner, RequestPlannerConfig, RequestTimeModel};
use lance_core::utils::tracing::{IO_TYPE_LOAD_VECTOR_PART, TRACE_IO_EVENTS};
use lance_core::{Error, Result};
use lance_index::metrics::{IndexTimer, IndexTiming, MetricsCollector};
use lance_index::vector::Query;
use lance_index::vector::flat::index::FlatIndex;
use lance_index::vector::quantizer::{Quantization, QuantizationType};
use lance_index::vector::storage::{QueryScratchPool, RabitRawQueryContext};
use lance_index::vector::v3::subindex::IvfSubIndex;
use tracing::info;

use super::partition_search::{BatchPartition, PartitionSearchSource, PreparedPartition};
use super::{IVFIndex, IVFPartitionKey, PartitionEntry, PqPartitionData, PqPartitionKey};
use crate::index::PreFilter;

/// `warp` plans the partition reads of IVF searches with WaRP, `off` reads
/// each partition on its own; unset leaves it to the session. Read once per
/// process; an invalid value fails every IVF index open.
pub const REQUEST_PLANNER_ENV: &str = "LANCE_IVF_REQUEST_PLANNER";
/// `P`, the reads of one search expected to run concurrently; defaults to
/// the object store's I/O parallelism.
pub const REQUEST_PLANNER_PARALLELISM_ENV: &str = "LANCE_IVF_REQUEST_PLANNER_PARALLELISM";
/// `K_max`, the most reads one planned request may use; unbounded by default.
pub const REQUEST_PLANNER_MAX_REQUESTS_ENV: &str = "LANCE_IVF_REQUEST_PLANNER_MAX_REQUESTS";
/// `ε`, the planner's approximation tolerance; 0.05 by default.
pub const REQUEST_PLANNER_EPSILON_ENV: &str = "LANCE_IVF_REQUEST_PLANNER_EPSILON";
/// The request-time surrogate as `overhead_ms:ms_per_mib` pieces (see
/// [`RequestTimeModel::parse`]); the paper's same-region S3 fit by default.
pub const REQUEST_PLANNER_REQUEST_TIME_ENV: &str = "LANCE_IVF_REQUEST_PLANNER_REQUEST_TIME";

/// What [`REQUEST_PLANNER_ENV`] and its parameters declare.
#[derive(Debug, Clone, PartialEq)]
enum PlannerSetting {
    /// Unset: the session decides.
    Session,
    Off,
    /// The configured parameters; `None` takes the default.
    Warp {
        parallelism: Option<f64>,
        max_requests: Option<NonZeroUsize>,
        epsilon: Option<f64>,
        request_time: Option<RequestTimeModel>,
    },
}

static PLANNER_SETTING: LazyLock<std::result::Result<PlannerSetting, String>> =
    LazyLock::new(|| {
        planner_setting_from(|name| std::env::var(name).ok()).map_err(|err| err.to_string())
    });

fn planner_setting_from(lookup: impl Fn(&str) -> Option<String>) -> Result<PlannerSetting> {
    let Some(value) = lookup(REQUEST_PLANNER_ENV) else {
        return Ok(PlannerSetting::Session);
    };
    match value.trim() {
        "" => return Ok(PlannerSetting::Session),
        "off" => return Ok(PlannerSetting::Off),
        "warp" => {}
        _ => {
            return Err(Error::invalid_input(format!(
                "{REQUEST_PLANNER_ENV}={value:?} is invalid, expected off or warp"
            )));
        }
    }
    let parse_number = |name: &str| {
        lookup(name)
            .map(|value| {
                value
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| Error::invalid_input(format!("{name}={value:?} is not a number")))
            })
            .transpose()
    };
    let max_requests = lookup(REQUEST_PLANNER_MAX_REQUESTS_ENV)
        .map(|value| {
            value.trim().parse::<NonZeroUsize>().map_err(|_| {
                Error::invalid_input(format!(
                    "{REQUEST_PLANNER_MAX_REQUESTS_ENV}={value:?} is not a positive integer"
                ))
            })
        })
        .transpose()?;
    let request_time = lookup(REQUEST_PLANNER_REQUEST_TIME_ENV)
        .map(|value| RequestTimeModel::parse(&value))
        .transpose()?;
    Ok(PlannerSetting::Warp {
        parallelism: parse_number(REQUEST_PLANNER_PARALLELISM_ENV)?,
        max_requests,
        epsilon: parse_number(REQUEST_PLANNER_EPSILON_ENV)?,
        request_time,
    })
}

/// The planner of an index opened on a store with `io_parallelism` by a
/// session that declares `session`, `None` to read each partition on its
/// own.
pub(super) fn request_planner_at_open(
    io_parallelism: usize,
    session: Option<&RequestPlannerConfig>,
) -> Result<Option<Arc<RequestPlanner>>> {
    let setting = PLANNER_SETTING.clone().map_err(Error::invalid_input)?;
    request_planner_for(&setting, io_parallelism, session)
}

fn request_planner_for(
    setting: &PlannerSetting,
    io_parallelism: usize,
    session: Option<&RequestPlannerConfig>,
) -> Result<Option<Arc<RequestPlanner>>> {
    let config = match setting {
        PlannerSetting::Session => session.cloned(),
        PlannerSetting::Off => None,
        PlannerSetting::Warp {
            parallelism,
            max_requests,
            epsilon,
            request_time,
        } => {
            let defaults = RequestPlannerConfig::default();
            Some(RequestPlannerConfig {
                // The paper's default `P` is the I/O concurrency limit shared
                // evenly by concurrent queries; one query gets all of it.
                parallelism: parallelism.unwrap_or(io_parallelism.max(1) as f64),
                max_requests: *max_requests,
                epsilon: epsilon.unwrap_or(defaults.epsilon),
                request_time: request_time.clone().unwrap_or(defaults.request_time),
            })
        }
    };
    config
        .map(|config| RequestPlanner::try_new(config).map(Arc::new))
        .transpose()
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> IVFIndex<S, Q> {
    /// Whether searches preload their partitions through the request planner:
    /// a planner is set, and partitions load through the plain path (IVF_RQ
    /// reads planes and code-only entries of its own; non-flat sub-indices on
    /// remapped storage load per partition so dropped rows can realign their
    /// graph positions).
    pub(super) fn preloads_partitions(&self) -> bool {
        let is_flat = S::name() == <FlatIndex as IvfSubIndex>::name();
        self.request_planner.is_some()
            && (is_flat || !self.storage.is_remapped())
            && Q::quantization_type() != QuantizationType::Rabit
            && !self.storage.resident_columns_enabled()
    }

    /// The partition entries of `partition_ids` a search will read, from the
    /// cache or, for two or more uncached ones, from one planned read that
    /// also adds them to the cache. A lone uncached partition is left to the
    /// search's own load. Entries are recorded in `metrics` as the search's
    /// loads would be.
    pub(super) async fn preload_partitions(
        &self,
        partition_ids: impl IntoIterator<Item = usize>,
        metrics: &dyn MetricsCollector,
    ) -> Result<HashMap<usize, Arc<PartitionEntry<S, Q>>>> {
        let mut entries = HashMap::new();
        let Some(planner) = self.request_planner.clone() else {
            return Ok(entries);
        };
        let mut seen = HashSet::new();
        let mut uncached = Vec::new();
        for partition_id in partition_ids {
            // An out-of-range id fails in the search's own load.
            if partition_id >= self.ivf.num_partitions() || !seen.insert(partition_id) {
                continue;
            }
            let entry = if Q::quantization_type() == QuantizationType::Product {
                match self
                    .index_cache
                    .get_with_key(&PqPartitionKey::<S>::new(partition_id))
                    .await
                {
                    Some(data) => self.attach_pq_partition(&data).ok(),
                    None => None,
                }
            } else {
                self.index_cache
                    .get_with_key(&IVFPartitionKey::<S, Q>::new(partition_id))
                    .await
            };
            match entry {
                Some(entry) => {
                    metrics.record_index_cache_hit();
                    entries.insert(partition_id, entry);
                }
                None => uncached.push(partition_id),
            }
        }
        if uncached.len() < 2 {
            return Ok(entries);
        }

        let _load_timer = IndexTimer::new(metrics, IndexTiming::PartitionLoad);
        let io_stats = metrics.io_stats();
        let (storages, sub_indices) = if S::try_load_empty().is_some() {
            let storages = self
                .storage
                .load_partitions(&uncached, planner, io_stats.clone())
                .await?;
            (storages, None)
        } else {
            let concurrency = self.io_parallelism.clamp(1, uncached.len());
            let load_storages = self
                .storage
                .load_partitions(&uncached, planner, io_stats.clone());
            let load_sub_indices = futures::stream::iter(uncached.iter().copied())
                .map(|partition_id| self.load_sub_index(partition_id, io_stats.clone()))
                .buffered(concurrency)
                .try_collect::<Vec<_>>();
            let (storages, sub_indices) = futures::try_join!(load_storages, load_sub_indices)?;
            (storages, Some(sub_indices))
        };
        let mut sub_indices = sub_indices.map(IntoIterator::into_iter);
        for (partition_id, storage) in uncached.into_iter().zip(storages) {
            metrics.record_index_cache_miss();
            info!(target: TRACE_IO_EVENTS, r#type=IO_TYPE_LOAD_VECTOR_PART, index_type="ivf", part_id=partition_id);
            metrics.record_part_load();
            let index = match sub_indices.as_mut() {
                Some(iter) => iter
                    .next()
                    .expect("sub-index loader returned one entry per uncached partition"),
                // A flat sub-index holds no rows, so this reads nothing.
                None => S::try_load_empty().expect("checked non-empty above"),
            };
            let entry = PartitionEntry::new(index, storage);
            let entry = if Q::quantization_type() == QuantizationType::Product {
                let data = PqPartitionData::from_entry(entry)?;
                let entry = self.attach_pq_partition(&data)?;
                self.index_cache
                    .insert_with_key(&PqPartitionKey::<S>::new(partition_id), Arc::new(data))
                    .await;
                entry
            } else {
                let entry = Arc::new(entry);
                self.index_cache
                    .insert_with_key(&IVFPartitionKey::<S, Q>::new(partition_id), entry.clone())
                    .await;
                entry
            };
            entries.insert(partition_id, entry);
        }
        Ok(entries)
    }
}

/// An index whose search preloaded some partitions: it prepares those from
/// their entries, held here so cache eviction cannot drop them before the
/// search scores them, and any other partition as the index does.
pub(super) struct PreloadedPartitions<S: IvfSubIndex + 'static, Q: Quantization + 'static> {
    index: Arc<IVFIndex<S, Q>>,
    entries: HashMap<usize, Arc<PartitionEntry<S, Q>>>,
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> PreloadedPartitions<S, Q> {
    pub(super) fn new(
        index: Arc<IVFIndex<S, Q>>,
        entries: HashMap<usize, Arc<PartitionEntry<S, Q>>>,
    ) -> Self {
        Self { index, entries }
    }
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> PartitionSearchSource
    for PreloadedPartitions<S, Q>
{
    fn prepare_scored_partition(
        self: Arc<Self>,
        partition_id: usize,
        query: Arc<Query>,
        dist_q_c: f32,
        pre_filter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        raw_query_context: Option<Arc<RabitRawQueryContext>>,
        wait_for_prefilter: bool,
    ) -> BoxFuture<'static, Result<Box<dyn PreparedPartition>>> {
        let Some(entry) = self.entries.get(&partition_id).cloned() else {
            return self.index.clone().prepare_scored_partition(
                partition_id,
                query,
                dist_q_c,
                pre_filter,
                metrics,
                raw_query_context,
                wait_for_prefilter,
            );
        };
        async move {
            let prepared = self
                .index
                .prepare_partition(
                    partition_id,
                    query,
                    dist_q_c,
                    pre_filter,
                    metrics.as_ref(),
                    raw_query_context,
                    wait_for_prefilter,
                    std::future::ready(Ok(entry)),
                )
                .await?;
            Ok(Box::new(prepared) as Box<dyn PreparedPartition>)
        }
        .boxed()
    }

    fn load_batch_partition(
        self: Arc<Self>,
        partition_id: usize,
        pre_filter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
    ) -> BoxFuture<'static, Result<Box<dyn BatchPartition>>> {
        self.index
            .clone()
            .load_batch_partition(partition_id, pre_filter, metrics)
    }

    fn validate_partition_ids(&self, partitions: &UInt32Array, range: Range<usize>) -> Result<()> {
        self.index.validate_partition_ids(partitions, range)
    }

    fn raw_query_context(&self, query: &ArrayRef) -> Result<Option<Arc<RabitRawQueryContext>>> {
        self.index.raw_query_context(query)
    }

    fn scratch_pool(&self) -> Arc<QueryScratchPool> {
        self.index.scratch_pool()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use arrow_array::{FixedSizeListArray, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use futures::stream::BoxStream;
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::prefilter::{NoFilter, PreFilter};
    use lance_index::vector::hnsw::builder::HnswBuildParams;
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::vector::pq::PQBuildParams;
    use lance_index::vector::sq::builder::SQBuildParams;
    use lance_index::vector::{DEFAULT_QUERY_PARALLELISM, VectorIndex};
    use lance_io::storage::StorageParams;
    use lance_io::storage::{
        BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload,
        ObjectMeta, PaginatedListOptions, PaginatedListResult, Path as OSPath, PutMultipartOptions,
        PutOptions, PutPayload, PutResult, RenameOptions, Result as OSResult, StorageBackend,
    };
    use lance_linalg::distance::MetricType;
    use rstest::rstest;
    use tempfile::tempdir;

    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::{Dataset, WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::index::loading::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;
    use crate::index::vector::ivf::v2::{IvfHnswSqIndex, IvfPq};
    use crate::session::Session;

    fn lookup<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        |name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.to_string())
        }
    }

    #[rstest]
    #[case::unset(&[], Some(PlannerSetting::Session))]
    #[case::empty(&[(REQUEST_PLANNER_ENV, " ")], Some(PlannerSetting::Session))]
    #[case::off(&[(REQUEST_PLANNER_ENV, "off")], Some(PlannerSetting::Off))]
    #[case::warp_defaults(
        &[(REQUEST_PLANNER_ENV, "warp")],
        Some(PlannerSetting::Warp {
            parallelism: None,
            max_requests: None,
            epsilon: None,
            request_time: None,
        })
    )]
    #[case::warp_configured(
        &[
            (REQUEST_PLANNER_ENV, "warp"),
            (REQUEST_PLANNER_PARALLELISM_ENV, "16"),
            (REQUEST_PLANNER_MAX_REQUESTS_ENV, "32"),
            (REQUEST_PLANNER_EPSILON_ENV, "0.01"),
            (REQUEST_PLANNER_REQUEST_TIME_ENV, "25:3"),
        ],
        Some(PlannerSetting::Warp {
            parallelism: Some(16.0),
            max_requests: NonZeroUsize::new(32),
            epsilon: Some(0.01),
            request_time: Some(RequestTimeModel::parse("25:3").unwrap()),
        })
    )]
    #[case::bad_mode(&[(REQUEST_PLANNER_ENV, "on")], None)]
    #[case::bad_budget(&[(REQUEST_PLANNER_ENV, "warp"), (REQUEST_PLANNER_MAX_REQUESTS_ENV, "0")], None)]
    #[case::bad_parallelism(&[(REQUEST_PLANNER_ENV, "warp"), (REQUEST_PLANNER_PARALLELISM_ENV, "x")], None)]
    fn test_planner_setting(
        #[case] vars: &[(&str, &str)],
        #[case] expected: Option<PlannerSetting>,
    ) {
        let parsed = planner_setting_from(lookup(vars));
        match expected {
            Some(expected) => assert_eq!(parsed.unwrap(), expected),
            None => {
                let err = parsed.unwrap_err();
                assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
                assert!(
                    err.to_string().contains("LANCE_IVF_REQUEST_PLANNER"),
                    "{err}"
                );
            }
        }
    }

    #[test]
    fn test_request_planner_resolution() {
        let session = RequestPlannerConfig {
            parallelism: 8.0,
            ..Default::default()
        };
        // Unset defers to the session, whichever it declares.
        assert!(
            request_planner_for(&PlannerSetting::Session, 64, None)
                .unwrap()
                .is_none()
        );
        let planner = request_planner_for(&PlannerSetting::Session, 64, Some(&session))
            .unwrap()
            .unwrap();
        assert_eq!(planner.config(), &session);
        // `off` overrides the session.
        assert!(
            request_planner_for(&PlannerSetting::Off, 64, Some(&session))
                .unwrap()
                .is_none()
        );
        // `warp` overrides it too, with `P` defaulting to the store's I/O
        // parallelism.
        let warp = PlannerSetting::Warp {
            parallelism: None,
            max_requests: None,
            epsilon: None,
            request_time: None,
        };
        let planner = request_planner_for(&warp, 64, Some(&session))
            .unwrap()
            .unwrap();
        assert_eq!(planner.config().parallelism, 64.0);
        assert_eq!(planner.config().request_time, RequestTimeModel::default());
        // Invalid parameters fail the open.
        let invalid = PlannerSetting::Warp {
            parallelism: Some(0.5),
            max_requests: None,
            epsilon: None,
            request_time: None,
        };
        let err = request_planner_for(&invalid, 64, None).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    }

    #[derive(Default)]
    struct CountingMetrics {
        hits: AtomicUsize,
        misses: AtomicUsize,
        part_loads: AtomicUsize,
    }

    impl CountingMetrics {
        fn reset(&self) {
            self.hits.store(0, Ordering::SeqCst);
            self.misses.store(0, Ordering::SeqCst);
            self.part_loads.store(0, Ordering::SeqCst);
        }

        fn hits(&self) -> usize {
            self.hits.load(Ordering::SeqCst)
        }

        fn misses(&self) -> usize {
            self.misses.load(Ordering::SeqCst)
        }

        fn part_loads(&self) -> usize {
            self.part_loads.load(Ordering::SeqCst)
        }
    }

    impl MetricsCollector for CountingMetrics {
        fn record_part_load(&self) {
            self.part_loads.fetch_add(1, Ordering::SeqCst);
        }

        fn record_parts_loaded(&self, num_parts: usize) {
            self.part_loads.fetch_add(num_parts, Ordering::SeqCst);
        }

        fn record_index_loads(&self, _num_indexes: usize) {}

        fn record_comparisons(&self, _num_comparisons: usize) {}

        fn record_index_cache_hits(&self, num_hits: usize) {
            self.hits.fetch_add(num_hits, Ordering::SeqCst);
        }

        fn record_index_cache_misses(&self, num_misses: usize) {
            self.misses.fetch_add(num_misses, Ordering::SeqCst);
        }
    }

    #[derive(Debug, Default)]
    struct DelayedStoreStats {
        idx_in_flight: AtomicUsize,
        peak_idx_in_flight: AtomicUsize,
        reads: AtomicUsize,
    }

    impl DelayedStoreStats {
        fn reset(&self) {
            self.idx_in_flight.store(0, Ordering::SeqCst);
            self.peak_idx_in_flight.store(0, Ordering::SeqCst);
            self.reads.store(0, Ordering::SeqCst);
        }

        fn enter(&self, is_idx_file: bool) -> InFlightGuard<'_> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            if is_idx_file {
                let idx_cur = self.idx_in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                self.peak_idx_in_flight.fetch_max(idx_cur, Ordering::SeqCst);
            }
            InFlightGuard {
                stats: self,
                is_idx_file,
            }
        }
    }

    struct InFlightGuard<'a> {
        stats: &'a DelayedStoreStats,
        is_idx_file: bool,
    }

    impl Drop for InFlightGuard<'_> {
        fn drop(&mut self) {
            if self.is_idx_file {
                self.stats.idx_in_flight.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }

    #[derive(Debug)]
    struct DelayedStorageBackend {
        inner: Arc<dyn StorageBackend>,
        delay: Duration,
        stats: Arc<DelayedStoreStats>,
    }

    impl std::fmt::Display for DelayedStorageBackend {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "DelayedStorageBackend({})", self.inner)
        }
    }

    #[derive(Debug)]
    struct DelayedStoreWrapper {
        delay: Duration,
        stats: Arc<DelayedStoreStats>,
    }

    impl BackendWrapper for DelayedStoreWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            Arc::new(DelayedStorageBackend {
                inner: original,
                delay: self.delay,
                stats: self.stats.clone(),
            })
        }
    }

    #[lance_derive::async_trait]
    impl StorageBackend for DelayedStorageBackend {
        async fn put_opts(
            &self,
            location: &OSPath,
            payload: PutPayload,
            opts: PutOptions,
        ) -> OSResult<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &OSPath,
            opts: PutMultipartOptions,
        ) -> OSResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(&self, location: &OSPath, options: GetOptions) -> OSResult<GetResult> {
            if options.head || self.delay.is_zero() {
                return self.inner.get_opts(location, options).await;
            }
            let is_idx = location.as_ref().ends_with("index.idx");
            let _guard = self.stats.enter(is_idx);
            tokio::time::sleep(self.delay).await;
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &OSPath,
            ranges: &[Range<u64>],
        ) -> OSResult<Vec<Bytes>> {
            if self.delay.is_zero() {
                return self.inner.get_ranges(location, ranges).await;
            }
            let is_idx = location.as_ref().ends_with("index.idx");
            let _guard = self.stats.enter(is_idx);
            tokio::time::sleep(self.delay).await;
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, OSResult<OSPath>>,
        ) -> BoxStream<'static, OSResult<OSPath>> {
            self.inner.delete_stream(locations)
        }

        fn list(&self, prefix: Option<&OSPath>) -> BoxStream<'static, OSResult<ObjectMeta>> {
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&OSPath>,
            offset: &OSPath,
        ) -> BoxStream<'static, OSResult<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> OSResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, options).await
        }

        async fn list_with_delimiter(&self, prefix: Option<&OSPath>) -> OSResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &OSPath,
            to: &OSPath,
            options: CopyOptions,
        ) -> OSResult<()> {
            self.inner.copy_opts(from, to, options).await
        }

        async fn rename_opts(
            &self,
            from: &OSPath,
            to: &OSPath,
            options: RenameOptions,
        ) -> OSResult<()> {
            self.inner.rename_opts(from, to, options).await
        }
    }

    async fn create_vector_dataset(uri: &str, num_rows: usize, dim: i32) -> Dataset {
        let mut values = Vec::with_capacity(num_rows * dim as usize);
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for _ in 0..(num_rows * dim as usize) {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = ((state >> 33) as f32) / (u32::MAX as f32);
            values.push(v);
        }
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            true,
        )]));
        let flat = Arc::new(arrow_array::Float32Array::from(values));
        let vec_arr = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim,
                flat,
                None,
            )
            .unwrap(),
        );
        let batch = RecordBatch::try_new(schema.clone(), vec![vec_arr]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    fn test_query(dim: usize) -> Query {
        let q = vec![0.5_f32; dim];
        Query {
            column: "vector".to_string(),
            key: Arc::new(arrow_array::Float32Array::from(q)),
            k: 10,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 8,
            maximum_nprobes: Some(8),
            search_effort: 0.5,
            ef: Some(64),
            refine_factor: None,
            metric_type: Some(MetricType::L2),
            use_index: true,
            query_parallelism: DEFAULT_QUERY_PARALLELISM,
            dist_q_c: 0.0,
            approx_mode: Default::default(),
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
            adaptive_stop: None,
        }
    }

    #[tokio::test]
    async fn test_preload_partitions_hnsw_concurrent_and_search_parity() {
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let num_partitions = 8;
        let dim = 16;
        let mut dataset = create_vector_dataset(uri, 512, dim).await;
        let params = VectorIndexParams::with_ivf_hnsw_sq_params(
            MetricType::L2,
            IvfBuildParams::new(num_partitions),
            HnswBuildParams::default(),
            SQBuildParams::default(),
        );
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        let stats = Arc::new(DelayedStoreStats::default());
        let wrapper = Arc::new(DelayedStoreWrapper {
            delay: Duration::from_millis(15),
            stats: stats.clone(),
        });
        let session = Arc::new(
            Session::default().with_ivf_request_planner(Some(RequestPlannerConfig::default())),
        );
        let delayed_ds = DatasetBuilder::from_uri(uri)
            .with_store_params(StorageParams {
                backend_wrappers: vec![wrapper],
                ..Default::default()
            })
            .with_session(session)
            .load()
            .await
            .unwrap();

        let indices = delayed_ds.load_indices().await.unwrap();
        let vindex = delayed_ds
            .open_vector_index("vector", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let hnsw = vindex
            .as_any()
            .downcast_ref::<IvfHnswSqIndex>()
            .expect("IVF_HNSW_SQ should open as IvfHnswSqIndex");
        assert!(hnsw.request_planner.is_some());
        assert!(hnsw.preloads_partitions());

        // Edge case: uncached.len() < 2 returns empty without loading.
        let metrics = CountingMetrics::default();
        stats.reset();
        let single = hnsw.preload_partitions([0], &metrics).await.unwrap();
        assert!(single.is_empty());
        assert_eq!(metrics.misses(), 0);
        assert_eq!(metrics.part_loads(), 0);
        assert_eq!(stats.reads.load(Ordering::SeqCst), 0);

        // Edge case: duplicate + out-of-range ids leaving < 2 unique valid ids.
        let dedup_single = hnsw
            .preload_partitions([0, 0, num_partitions, num_partitions + 99], &metrics)
            .await
            .unwrap();
        assert!(dedup_single.is_empty());
        assert_eq!(metrics.misses(), 0);
        assert_eq!(stats.reads.load(Ordering::SeqCst), 0);

        // Main case: cold preload of all partitions with duplicates and out-of-range ids mixed in.
        metrics.reset();
        stats.reset();
        let mut request_ids: Vec<usize> = (0..num_partitions).collect();
        request_ids.push(0);
        request_ids.push(3);
        request_ids.push(num_partitions + 5);
        let entries = hnsw
            .preload_partitions(request_ids, &metrics)
            .await
            .unwrap();
        assert_eq!(entries.len(), num_partitions);
        assert_eq!(metrics.hits(), 0);
        assert_eq!(metrics.misses(), num_partitions);
        assert_eq!(metrics.part_loads(), num_partitions);
        let bound = hnsw.io_parallelism.clamp(1, num_partitions);
        let peak_idx = stats.peak_idx_in_flight.load(Ordering::SeqCst);
        assert!(bound > 1, "expected io_parallelism > 1, got bound={bound}");
        assert!(
            peak_idx > 1,
            "expected concurrent sub-index reads, got peak_idx_in_flight={peak_idx} (bound={bound})"
        );
        assert!(
            peak_idx <= bound,
            "peak_idx_in_flight={peak_idx} exceeded bound={bound}"
        );

        // Warm case: all partitions hit cache with zero reads.
        metrics.reset();
        stats.reset();
        let warm = hnsw
            .preload_partitions(0..num_partitions, &metrics)
            .await
            .unwrap();
        assert_eq!(warm.len(), num_partitions);
        assert_eq!(metrics.hits(), num_partitions);
        assert_eq!(metrics.misses(), 0);
        assert_eq!(metrics.part_loads(), 0);
        assert_eq!(stats.reads.load(Ordering::SeqCst), 0);

        // Search parity: preloaded entries vs non-preloaded search bit-for-bit across all partitions.
        let query = test_query(dim as usize);
        let pre_filter: Arc<dyn PreFilter> = Arc::new(NoFilter);
        let baseline_ds = DatasetBuilder::from_uri(uri)
            .with_session(Arc::new(Session::default().with_ivf_request_planner(None)))
            .load()
            .await
            .unwrap();
        let baseline_vindex = baseline_ds
            .open_vector_index("vector", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let baseline_hnsw = baseline_vindex
            .as_any()
            .downcast_ref::<IvfHnswSqIndex>()
            .unwrap();
        for pid in 0..num_partitions {
            let baseline_res = baseline_hnsw
                .search_in_partition(pid, &query, pre_filter.clone(), &NoOpMetricsCollector)
                .await
                .unwrap();
            let preloaded_res = hnsw
                .search_in_partition(pid, &query, pre_filter.clone(), &NoOpMetricsCollector)
                .await
                .unwrap();
            assert_eq!(preloaded_res, baseline_res);
        }

        // Partially-cached case: open with a fresh cache, preload [0, 3], then
        // preload [0, 1, 2, 3] -> 2 hits + 2 misses.
        let partial_session = Arc::new(
            Session::default().with_ivf_request_planner(Some(RequestPlannerConfig::default())),
        );
        let partial_ds = DatasetBuilder::from_uri(uri)
            .with_session(partial_session)
            .load()
            .await
            .unwrap();
        let partial_vindex = partial_ds
            .open_vector_index("vector", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let partial_hnsw = partial_vindex
            .as_any()
            .downcast_ref::<IvfHnswSqIndex>()
            .unwrap();
        let seed = partial_hnsw
            .preload_partitions([0, 3], &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(seed.len(), 2);
        metrics.reset();
        let partial = partial_hnsw
            .preload_partitions([0, 1, 2, 3], &metrics)
            .await
            .unwrap();
        assert_eq!(partial.len(), 4);
        assert_eq!(metrics.hits(), 2);
        assert_eq!(metrics.misses(), 2);
        assert_eq!(metrics.part_loads(), 2);
    }

    #[tokio::test]
    async fn test_preload_partitions_flat_fast_path() {
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let num_partitions = 4;
        let dim = 16;
        let mut dataset = create_vector_dataset(uri, 512, dim).await;
        let params = VectorIndexParams::with_ivf_pq_params(
            MetricType::L2,
            IvfBuildParams::new(num_partitions),
            PQBuildParams::default(),
        );
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        let session = Arc::new(
            Session::default().with_ivf_request_planner(Some(RequestPlannerConfig::default())),
        );
        let ds = DatasetBuilder::from_uri(uri)
            .with_session(session)
            .load()
            .await
            .unwrap();
        let indices = ds.load_indices().await.unwrap();
        let vindex = ds
            .open_vector_index("vector", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let pq = vindex
            .as_any()
            .downcast_ref::<IvfPq>()
            .expect("IVF_PQ should open as IvfPq");
        assert!(pq.preloads_partitions());

        let actual_partitions = pq.ivf.num_partitions();
        assert!(actual_partitions >= 2, "expected at least 2 PQ partitions");

        let metrics = CountingMetrics::default();
        assert!(
            pq.preload_partitions([0], &metrics)
                .await
                .unwrap()
                .is_empty()
        );
        let mut request_ids: Vec<usize> = (0..actual_partitions).collect();
        request_ids.push(0);
        request_ids.push(actual_partitions + 1);
        let entries = pq.preload_partitions(request_ids, &metrics).await.unwrap();
        assert_eq!(entries.len(), actual_partitions);
        assert_eq!(metrics.hits(), 0);
        assert_eq!(metrics.misses(), actual_partitions);
        assert_eq!(metrics.part_loads(), actual_partitions);

        // Warm re-call hits cache.
        metrics.reset();
        let warm = pq
            .preload_partitions(0..actual_partitions, &metrics)
            .await
            .unwrap();
        assert_eq!(warm.len(), actual_partitions);
        assert_eq!(metrics.hits(), actual_partitions);
        assert_eq!(metrics.misses(), 0);
        assert_eq!(metrics.part_loads(), 0);
    }
}
