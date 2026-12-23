// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Make assertions about IO operations to an [ObjectStore].
//!
//! When testing code that performs IO, you will often want to make assertions
//! about the number of reads and writes performed, the amount of data read or
//! written, and the number of disjoint periods where at least one IO is in-flight.
//!
//! This modules provides [`IOTracker`] which can be used to wrap any object store.
use std::fmt::{Display, Formatter};
use std::ops::Range;
#[cfg(feature = "test-util")]
use std::sync::atomic::AtomicU16;
#[cfg(not(feature = "test-util"))]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(feature = "metrics")]
use std::time::Instant;

use bytes::Bytes;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::stream::BoxStream;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as OSResult,
    UploadPart,
};

use crate::object_store::WrappingObjectStore;
#[cfg(feature = "metrics")]
use crate::object_store::metrics::{InFlightGuard, record_outcome};
use object_store::list::PaginatedListStore;

#[cfg(not(feature = "test-util"))]
const NUM_COUNTER_SHARDS: usize = 16;

#[cfg(not(feature = "test-util"))]
#[derive(Debug, Default)]
struct RawIoCounters {
    read_iops: u64,
    read_bytes: u64,
    write_iops: u64,
    written_bytes: u64,
}

#[cfg(not(feature = "test-util"))]
#[repr(align(64))]
#[derive(Debug, Default)]
struct CounterShard {
    counters: Mutex<RawIoCounters>,
}

#[cfg(not(feature = "test-util"))]
fn counter_shard_index() -> usize {
    static NEXT_SHARD: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static SHARD_IDX: usize = NEXT_SHARD.fetch_add(1, Ordering::Relaxed) % NUM_COUNTER_SHARDS;
    }
    SHARD_IDX.with(|idx| *idx)
}

#[cfg(not(feature = "test-util"))]
#[derive(Debug)]
struct ShardedIoCounters {
    shards: [CounterShard; NUM_COUNTER_SHARDS],
}

#[cfg(not(feature = "test-util"))]
impl Default for ShardedIoCounters {
    fn default() -> Self {
        Self {
            shards: std::array::from_fn(|_| CounterShard::default()),
        }
    }
}

#[cfg(not(feature = "test-util"))]
impl ShardedIoCounters {
    fn record_read(&self, num_bytes: u64) {
        let mut counters = self.shards[counter_shard_index()].counters.lock().unwrap();
        counters.read_iops += 1;
        counters.read_bytes += num_bytes;
    }

    fn record_write(&self, num_bytes: u64) {
        let mut counters = self.shards[counter_shard_index()].counters.lock().unwrap();
        counters.write_iops += 1;
        counters.written_bytes += num_bytes;
    }

    fn snapshot(&self) -> IoStats {
        // Lock shards in ascending index order so snapshots are deadlock-free
        // and never tear an operation's IOPS and byte counts across windows.
        let guards = self.shards.each_ref().map(|s| s.counters.lock().unwrap());
        let mut total = IoStats::default();
        for g in &guards {
            total.read_iops += g.read_iops;
            total.read_bytes += g.read_bytes;
            total.write_iops += g.write_iops;
            total.written_bytes += g.written_bytes;
        }
        total
    }

    fn take_incremental(&self) -> IoStats {
        let mut guards = self.shards.each_ref().map(|s| s.counters.lock().unwrap());
        let mut total = IoStats::default();
        for g in &mut guards {
            let shard = std::mem::take(&mut **g);
            total.read_iops += shard.read_iops;
            total.read_bytes += shard.read_bytes;
            total.write_iops += shard.write_iops;
            total.written_bytes += shard.written_bytes;
        }
        total
    }
}

#[derive(Debug, Clone)]
enum StatsSink {
    #[cfg(not(feature = "test-util"))]
    Sharded(Arc<ShardedIoCounters>),
    Mutex(Arc<Mutex<IoStats>>),
}

impl StatsSink {
    fn record_read(
        &self,
        method: &'static str,
        path: &Path,
        num_bytes: u64,
        range: Option<Range<u64>>,
    ) {
        match self {
            #[cfg(not(feature = "test-util"))]
            Self::Sharded(counters) => {
                let _ = (method, path, range);
                counters.record_read(num_bytes);
            }
            Self::Mutex(stats) => {
                let mut stats = stats.lock().unwrap();
                stats.read_iops += 1;
                stats.read_bytes += num_bytes;
                #[cfg(feature = "test-util")]
                stats.requests.push(IoRequestRecord {
                    method,
                    path: path.clone(),
                    range,
                });
                #[cfg(not(feature = "test-util"))]
                let _ = (method, path, range);
            }
        }
    }

    fn record_storage_read(
        &self,
        method: &'static str,
        path: &crate::storage::Path,
        num_bytes: u64,
        range: Option<Range<u64>>,
    ) {
        let path = Path::parse(path.as_ref()).unwrap_or_else(|_| Path::from(path.as_ref()));
        self.record_read(method, &path, num_bytes, range);
    }

    fn record_write(&self, method: &'static str, path: &Path, num_bytes: u64) {
        match self {
            #[cfg(not(feature = "test-util"))]
            Self::Sharded(counters) => {
                let _ = (method, path);
                counters.record_write(num_bytes);
            }
            Self::Mutex(stats) => {
                let mut stats = stats.lock().unwrap();
                stats.write_iops += 1;
                stats.written_bytes += num_bytes;
                #[cfg(feature = "test-util")]
                stats.requests.push(IoRequestRecord {
                    method,
                    path: path.clone(),
                    range: None,
                });
                #[cfg(not(feature = "test-util"))]
                let _ = (method, path);
            }
        }
    }

    fn record_storage_write(
        &self,
        method: &'static str,
        path: &crate::storage::Path,
        num_bytes: u64,
    ) {
        let path = Path::parse(path.as_ref()).unwrap_or_else(|_| Path::from(path.as_ref()));
        self.record_write(method, &path, num_bytes);
    }
}

#[derive(Debug, Default, Clone)]
pub struct IOTracker {
    #[cfg(feature = "test-util")]
    stats: Arc<Mutex<IoStats>>,
    #[cfg(not(feature = "test-util"))]
    counters: Arc<ShardedIoCounters>,
    /// The `base` label for the object store metrics published by IO that
    /// bypasses the `object_store` layer (see [`Self::begin_io`]). `None` when
    /// the IO cannot be attributed to a store, in which case no metrics are
    /// published.
    #[cfg(feature = "metrics")]
    metrics_base: Option<Arc<str>>,
}

impl IOTracker {
    /// Identity shared by clones, valid while the counters are alive.
    ///
    /// ```
    /// let tracker = lance_io::utils::tracking_store::IOTracker::default();
    /// assert_eq!(tracker.counter_id(), tracker.clone().counter_id());
    /// ```
    pub fn counter_id(&self) -> usize {
        #[cfg(feature = "test-util")]
        let counters = &self.stats;
        #[cfg(not(feature = "test-util"))]
        let counters = &self.counters;
        Arc::as_ptr(counters).addr()
    }

    /// Get IO statistics and reset the counters (incremental pattern).
    ///
    /// This returns the accumulated statistics since the last call and resets
    /// the internal counters to zero.
    pub fn incremental_stats(&self) -> IoStats {
        #[cfg(feature = "test-util")]
        {
            std::mem::take(&mut *self.stats.lock().unwrap())
        }
        #[cfg(not(feature = "test-util"))]
        {
            self.counters.take_incremental()
        }
    }

    /// Get a snapshot of current IO statistics without resetting counters.
    ///
    /// This returns a clone of the current statistics without modifying the
    /// internal state. Use this when you need to check stats without resetting.
    pub fn stats(&self) -> IoStats {
        #[cfg(feature = "test-util")]
        {
            self.stats.lock().unwrap().clone()
        }
        #[cfg(not(feature = "test-util"))]
        {
            self.counters.snapshot()
        }
    }

    /// Record a read operation for tracking without cloning the path when
    /// per-request recording is disabled.
    pub(crate) fn record_read_ref(
        &self,
        #[allow(unused_variables)] method: &'static str,
        #[allow(unused_variables)] path: &Path,
        num_bytes: u64,
        #[allow(unused_variables)] range: Option<Range<u64>>,
    ) {
        #[cfg(feature = "test-util")]
        {
            let mut stats = self.stats.lock().unwrap();
            stats.read_iops += 1;
            stats.read_bytes += num_bytes;
            stats.requests.push(IoRequestRecord {
                method,
                path: path.clone(),
                range,
            });
        }
        #[cfg(not(feature = "test-util"))]
        {
            self.counters.record_read(num_bytes);
        }
    }

    /// Record a read operation for tracking.
    ///
    /// This is used by readers that bypass the ObjectStore layer (like LocalObjectReader)
    /// to ensure their IO operations are still tracked.
    pub fn record_read(
        &self,
        method: &'static str,
        path: Path,
        num_bytes: u64,
        range: Option<Range<u64>>,
    ) {
        self.record_read_ref(method, &path, num_bytes, range);
    }

    /// Record a write operation for tracking.
    ///
    /// This is used by writers that bypass the ObjectStore layer (like LocalWriter)
    /// to ensure their IO operations are still tracked.
    pub fn record_write(
        &self,
        #[allow(unused_variables)] method: &'static str,
        #[allow(unused_variables)] path: Path,
        num_bytes: u64,
    ) {
        #[cfg(feature = "test-util")]
        {
            let mut stats = self.stats.lock().unwrap();
            stats.write_iops += 1;
            stats.written_bytes += num_bytes;
            stats.requests.push(IoRequestRecord {
                method,
                path,
                range: None,
            });
        }
        #[cfg(not(feature = "test-util"))]
        {
            self.counters.record_write(num_bytes);
        }
    }

    /// Label the metrics published through [`Self::begin_io`] with the prefix of
    /// the store this tracker belongs to, so IO that bypasses the `object_store`
    /// layer carries the same `base` label as the store's metered operations.
    ///
    /// Only `meter_store` should call this, so that labelling the tracker and
    /// wrapping the store stay inseparable — see the rationale there.
    #[cfg(feature = "metrics")]
    pub(crate) fn set_metrics_base(&mut self, base: &str) {
        self.metrics_base = Some(base.into());
    }

    /// The `base` this store's metrics are labelled with, if it is metered.
    #[cfg(feature = "metrics")]
    pub(crate) fn metrics_base(&self) -> Option<&str> {
        self.metrics_base.as_deref()
    }

    /// Begin an operation that talks to storage without going through the
    /// `object_store` layer, and so is invisible to the `MeteredObjectStore`
    /// wrapper: the optimized local reads and writes go straight to the
    /// filesystem. `operation` must be one of the labels that wrapper uses
    /// (`get`, `put`, `head`, ...) so this IO aggregates with the rest.
    ///
    /// The returned guard keeps the in-flight gauge raised until it is dropped.
    #[cfg(feature = "metrics")]
    pub fn begin_io(&self, operation: &'static str) -> IoMetricsGuard {
        IoMetricsGuard {
            state: self.metrics_base.as_ref().map(|base| IoMetricsState {
                _in_flight: InFlightGuard::new(base, operation),
                base: base.clone(),
                operation,
                start: Instant::now(),
            }),
        }
    }

    /// Without the `metrics` feature there is nothing to publish.
    #[cfg(not(feature = "metrics"))]
    pub fn begin_io(&self, _operation: &'static str) -> IoMetricsGuard {
        IoMetricsGuard {}
    }
}

/// Publishes the object store metrics for a single operation that bypassed the
/// `object_store` layer (see [`IOTracker::begin_io`]).
///
/// The operation is only counted by [`Self::record`]; one dropped before that —
/// a cancelled read, an abandoned write — counts as neither a success nor a
/// failure, and only lowers the in-flight gauge.
#[must_use = "the operation is not recorded until `record` is called"]
pub struct IoMetricsGuard {
    #[cfg(feature = "metrics")]
    state: Option<IoMetricsState>,
}

#[cfg(feature = "metrics")]
struct IoMetricsState {
    base: Arc<str>,
    operation: &'static str,
    start: Instant,
    /// Lowers the in-flight gauge when the guard is dropped.
    _in_flight: InFlightGuard,
}

impl IoMetricsGuard {
    /// Record the operation's count and latency, along with `num_bytes`
    /// transferred if `result` is `Ok` or an error if it is not.
    pub fn record<T, E>(self, result: &std::result::Result<T, E>, num_bytes: u64) {
        #[cfg(feature = "metrics")]
        if let Some(state) = self.state {
            record_outcome(
                &state.base,
                state.operation,
                state.start,
                num_bytes,
                result.is_err(),
            );
        }
        #[cfg(not(feature = "metrics"))]
        let _ = (result, num_bytes);
    }
}

impl WrappingObjectStore for IOTracker {
    fn wrap(&self, _store_prefix: &str, target: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
        #[cfg(feature = "test-util")]
        {
            Arc::new(IoTrackingStore::new(target, self.stats.clone()))
        }
        #[cfg(not(feature = "test-util"))]
        {
            Arc::new(IoTrackingStore {
                target,
                stats: StatsSink::Sharded(self.counters.clone()),
            })
        }
    }

    // A pushed-down listing records itself against the store's tracker, so it is already
    // counted without passing through here.
    fn wrap_paginated(
        &self,
        _store_prefix: &str,
        original: Arc<dyn PaginatedListStore>,
    ) -> Option<Arc<dyn PaginatedListStore>> {
        Some(original)
    }
}

impl crate::storage::BackendWrapper for IOTracker {
    fn wrap(
        &self,
        _store_prefix: &str,
        target: Arc<dyn crate::storage::StorageBackend>,
    ) -> Arc<dyn crate::storage::StorageBackend> {
        #[cfg(feature = "test-util")]
        {
            Arc::new(IoTrackingBackend::new(target, self.stats.clone()))
        }
        #[cfg(not(feature = "test-util"))]
        {
            Arc::new(IoTrackingBackend {
                target,
                stats: StatsSink::Sharded(self.counters.clone()),
            })
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct IoStats {
    pub read_iops: u64,
    pub read_bytes: u64,
    pub write_iops: u64,
    pub written_bytes: u64,
    // This is only really meaningful in tests where there isn't any concurrent IO.
    #[cfg(feature = "test-util")]
    /// Number of disjoint periods where at least one IO is in-flight.
    pub num_stages: u64,
    #[cfg(feature = "test-util")]
    pub requests: Vec<IoRequestRecord>,
}

impl std::ops::AddAssign for IoStats {
    fn add_assign(&mut self, other: Self) {
        self.read_iops += other.read_iops;
        self.read_bytes += other.read_bytes;
        self.write_iops += other.write_iops;
        self.written_bytes += other.written_bytes;
        #[cfg(feature = "test-util")]
        {
            self.num_stages += other.num_stages;
            self.requests.extend(other.requests);
        }
    }
}

/// Assertions on IO statistics.
/// assert_io_eq!(io_stats, read_iops, 1);
/// assert_io_eq!(io_stats, write_iops, 0, "should be no writes");
/// assert_io_eq!(io_stats, num_hops, 1, "should be just {}", "one hop");
#[cfg(feature = "test-util")]
#[macro_export]
macro_rules! assert_io_eq {
    ($io_stats:expr, $field:ident, $expected:expr) => {
        assert_eq!(
            $io_stats.$field, $expected,
            "Expected {} to be {}, got {}. Requests: {:#?}",
            stringify!($field),
            $expected,
            $io_stats.$field,
            $io_stats.requests
        );
    };
    ($io_stats:expr, $field:ident, $expected:expr, $($arg:tt)+) => {
        assert_eq!(
            $io_stats.$field, $expected,
            "Expected {} to be {}, got {}. Requests: {:#?} {}",
            stringify!($field),
            $expected,
            $io_stats.$field,
            $io_stats.requests,
            format_args!($($arg)+)
        );
    };
}

#[cfg(feature = "test-util")]
#[macro_export]
macro_rules! assert_io_gt {
    ($io_stats:expr, $field:ident, $expected:expr) => {
        assert!(
            $io_stats.$field > $expected,
            "Expected {} to be > {}, got {}. Requests: {:#?}",
            stringify!($field),
            $expected,
            $io_stats.$field,
            $io_stats.requests
        );
    };
    ($io_stats:expr, $field:ident, $expected:expr, $($arg:tt)+) => {
        assert!(
            $io_stats.$field > $expected,
            "Expected {} to be > {}, got {}. Requests: {:#?} {}",
            stringify!($field),
            $expected,
            $io_stats.$field,
            $io_stats.requests,
            format_args!($($arg)+)
        );
    };
}

#[cfg(feature = "test-util")]
#[macro_export]
macro_rules! assert_io_lt {
    ($io_stats:expr, $field:ident, $expected:expr) => {
        assert!(
            $io_stats.$field < $expected,
            "Expected {} to be < {}, got {}. Requests: {:#?}",
            stringify!($field),
            $expected,
            $io_stats.$field,
            $io_stats.requests
        );
    };
    ($io_stats:expr, $field:ident, $expected:expr, $($arg:tt)+) => {
        assert!(
            $io_stats.$field < $expected,
            "Expected {} to be < {}, got {}. Requests: {:#?} {}",
            stringify!($field),
            $expected,
            $io_stats.$field,
            $io_stats.requests,
            format_args!($($arg)+)
        );
    };
}

// These request records only exist for test-only diagnostics.
#[cfg(feature = "test-util")]
#[derive(Clone)]
pub struct IoRequestRecord {
    pub method: &'static str,
    pub path: Path,
    pub range: Option<Range<u64>>,
}

#[cfg(feature = "test-util")]
impl std::fmt::Debug for IoRequestRecord {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        // For example: "put /path/to/file range: 0-100"
        write!(
            f,
            "IORequest(method={}, path=\"{}\"",
            self.method, self.path
        )?;
        if let Some(range) = &self.range {
            write!(f, ", range={:?}", range)?;
        }
        write!(f, ")")?;
        Ok(())
    }
}

impl Display for IoStats {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#?}", self)
    }
}

#[derive(Debug)]
pub struct IoTrackingStore {
    target: Arc<dyn ObjectStore>,
    stats: StatsSink,
    #[cfg(feature = "test-util")]
    active_requests: Arc<AtomicU16>,
}

impl Display for IoTrackingStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#?}", self)
    }
}

impl IoTrackingStore {
    pub fn new(target: Arc<dyn ObjectStore>, stats: Arc<Mutex<IoStats>>) -> Self {
        Self {
            target,
            stats: StatsSink::Mutex(stats),
            #[cfg(feature = "test-util")]
            active_requests: Arc::new(AtomicU16::new(0)),
        }
    }

    fn record_read(
        &self,
        method: &'static str,
        path: &Path,
        num_bytes: u64,
        range: Option<Range<u64>>,
    ) {
        self.stats.record_read(method, path, num_bytes, range);
    }

    fn record_write(&self, method: &'static str, path: &Path, num_bytes: u64) {
        self.stats.record_write(method, path, num_bytes);
    }

    #[cfg(feature = "test-util")]
    fn stage_guard(&self) -> StageGuard {
        let StatsSink::Mutex(stats) = &self.stats;
        StageGuard::new(self.active_requests.clone(), stats.clone())
    }

    #[cfg(not(feature = "test-util"))]
    fn stage_guard(&self) -> StageGuard {
        StageGuard
    }
}

#[lance_derive::async_trait]
#[deny(clippy::missing_trait_methods)]
impl ObjectStore for IoTrackingStore {
    async fn put_opts(
        &self,
        location: &Path,
        bytes: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        let _guard = self.stage_guard();
        self.record_write("put_opts", location, bytes.content_length() as u64);
        self.target.put_opts(location, bytes, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        let _guard = self.stage_guard();
        let target = self.target.put_multipart_opts(location, opts).await?;
        Ok(Box::new(IoTrackingMultipartUpload {
            target,
            stats: self.stats.clone(),
            #[cfg(feature = "test-util")]
            path: location.to_owned(),
            #[cfg(feature = "test-util")]
            _guard,
        }))
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
        let _guard = self.stage_guard();
        let is_head = options.head;
        let result = self.target.get_opts(location, options).await;
        if let Ok(result) = &result {
            let num_bytes = if is_head {
                0
            } else {
                result.range.end - result.range.start
            };
            self.record_read(
                if is_head { "head" } else { "get_opts" },
                location,
                num_bytes,
                (!is_head).then(|| result.range.clone()),
            );
        }
        result
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
        let _guard = self.stage_guard();
        let result = self.target.get_ranges(location, ranges).await;
        if let Ok(result) = &result {
            self.record_read(
                "get_ranges",
                location,
                result.iter().map(|b| b.len() as u64).sum(),
                None,
            );
        }
        result
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<Path>>,
    ) -> BoxStream<'static, OSResult<Path>> {
        let stats = self.stats.clone();
        let tracked = locations
            .map_ok(move |path| {
                stats.record_write("delete", &path, 0);
                path
            })
            .boxed();
        self.target.delete_stream(tracked)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        let _guard = self.stage_guard();
        let default_path = Path::default();
        self.record_read("list", prefix.unwrap_or(&default_path), 0, None);
        self.target.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, OSResult<ObjectMeta>> {
        let _guard = self.stage_guard();
        let default_path = Path::default();
        self.record_read("list_with_offset", prefix.unwrap_or(&default_path), 0, None);
        self.target.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
        let _guard = self.stage_guard();
        let default_path = Path::default();
        self.record_read(
            "list_with_delimiter",
            prefix.unwrap_or(&default_path),
            0,
            None,
        );
        self.target.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> OSResult<()> {
        let _guard = self.stage_guard();
        self.record_write("copy", from, 0);
        self.target.copy_opts(from, to, opts).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, opts: RenameOptions) -> OSResult<()> {
        let _guard = self.stage_guard();
        self.record_write("rename", from, 0);
        self.target.rename_opts(from, to, opts).await
    }
}

#[derive(Debug)]
struct IoTrackingMultipartUpload {
    target: Box<dyn MultipartUpload>,
    #[cfg(feature = "test-util")]
    path: Path,
    stats: StatsSink,
    #[cfg(feature = "test-util")]
    _guard: StageGuard,
}

#[lance_derive::async_trait]
impl MultipartUpload for IoTrackingMultipartUpload {
    async fn abort(&mut self) -> OSResult<()> {
        self.target.abort().await
    }

    async fn complete(&mut self) -> OSResult<PutResult> {
        self.target.complete().await
    }

    fn put_part(&mut self, payload: PutPayload) -> UploadPart {
        #[cfg(feature = "test-util")]
        self.stats
            .record_write("put_part", &self.path, payload.content_length() as u64);
        #[cfg(not(feature = "test-util"))]
        self.stats.record_write(
            "put_part",
            &Path::default(),
            payload.content_length() as u64,
        );
        self.target.put_part(payload)
    }
}

#[derive(Debug)]
pub struct IoTrackingBackend {
    target: Arc<dyn crate::storage::StorageBackend>,
    stats: StatsSink,
    #[cfg(feature = "test-util")]
    active_requests: Arc<AtomicU16>,
}

impl Display for IoTrackingBackend {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#?}", self)
    }
}

impl IoTrackingBackend {
    pub fn new(
        target: Arc<dyn crate::storage::StorageBackend>,
        stats: Arc<Mutex<IoStats>>,
    ) -> Self {
        Self {
            target,
            stats: StatsSink::Mutex(stats),
            #[cfg(feature = "test-util")]
            active_requests: Arc::new(AtomicU16::new(0)),
        }
    }

    #[cfg(feature = "test-util")]
    fn stage_guard(&self) -> StageGuard {
        let StatsSink::Mutex(stats) = &self.stats;
        StageGuard::new(self.active_requests.clone(), stats.clone())
    }

    #[cfg(not(feature = "test-util"))]
    fn stage_guard(&self) -> StageGuard {
        StageGuard
    }
}

#[lance_derive::async_trait]
#[deny(clippy::missing_trait_methods)]
impl crate::storage::StorageBackend for IoTrackingBackend {
    async fn put_opts(
        &self,
        location: &crate::storage::Path,
        bytes: crate::storage::PutPayload,
        opts: crate::storage::PutOptions,
    ) -> crate::storage::Result<crate::storage::PutResult> {
        let _guard = self.stage_guard();
        self.stats
            .record_storage_write("put_opts", location, bytes.content_length() as u64);
        self.target.put_opts(location, bytes, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &crate::storage::Path,
        opts: crate::storage::PutMultipartOptions,
    ) -> crate::storage::Result<Box<dyn crate::storage::MultipartUpload>> {
        let _guard = self.stage_guard();
        let target = self.target.put_multipart_opts(location, opts).await?;
        Ok(Box::new(IoTrackingBackendMultipartUpload {
            target,
            stats: self.stats.clone(),
            #[cfg(feature = "test-util")]
            path: location.to_owned(),
            #[cfg(feature = "test-util")]
            _guard,
        }))
    }

    async fn get_opts(
        &self,
        location: &crate::storage::Path,
        options: crate::storage::GetOptions,
    ) -> crate::storage::Result<crate::storage::GetResult> {
        let _guard = self.stage_guard();
        let is_head = options.head;
        let result = self.target.get_opts(location, options).await;
        if let Ok(result) = &result {
            let num_bytes = if is_head {
                0
            } else {
                result.range.end - result.range.start
            };
            self.stats.record_storage_read(
                if is_head { "head" } else { "get_opts" },
                location,
                num_bytes,
                (!is_head).then(|| result.range.clone()),
            );
        }
        result
    }

    async fn get_ranges(
        &self,
        location: &crate::storage::Path,
        ranges: &[Range<u64>],
    ) -> crate::storage::Result<Vec<Bytes>> {
        let _guard = self.stage_guard();
        let result = self.target.get_ranges(location, ranges).await;
        if let Ok(result) = &result {
            self.stats.record_storage_read(
                "get_ranges",
                location,
                result.iter().map(|b| b.len() as u64).sum(),
                None,
            );
        }
        result
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, crate::storage::Result<crate::storage::Path>>,
    ) -> BoxStream<'static, crate::storage::Result<crate::storage::Path>> {
        let stats = self.stats.clone();
        let tracked = locations
            .map_ok(move |path| {
                stats.record_storage_write("delete", &path, 0);
                path
            })
            .boxed();
        self.target.delete_stream(tracked)
    }

    fn list(
        &self,
        prefix: Option<&crate::storage::Path>,
    ) -> BoxStream<'static, crate::storage::Result<crate::storage::ObjectMeta>> {
        let _guard = self.stage_guard();
        let default_path = crate::storage::Path::default();
        self.stats
            .record_storage_read("list", prefix.unwrap_or(&default_path), 0, None);
        self.target.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&crate::storage::Path>,
        offset: &crate::storage::Path,
    ) -> BoxStream<'static, crate::storage::Result<crate::storage::ObjectMeta>> {
        let _guard = self.stage_guard();
        let default_path = crate::storage::Path::default();
        self.stats.record_storage_read(
            "list_with_offset",
            prefix.unwrap_or(&default_path),
            0,
            None,
        );
        self.target.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&crate::storage::Path>,
    ) -> crate::storage::Result<crate::storage::ListResult> {
        let _guard = self.stage_guard();
        let default_path = crate::storage::Path::default();
        self.stats.record_storage_read(
            "list_with_delimiter",
            prefix.unwrap_or(&default_path),
            0,
            None,
        );
        self.target.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: crate::storage::PaginatedListOptions,
    ) -> crate::storage::Result<crate::storage::PaginatedListResult> {
        let _guard = self.stage_guard();
        let path = prefix
            .and_then(|p| crate::storage::Path::parse(p).ok())
            .unwrap_or_default();
        self.stats
            .record_storage_read("list_paginated", &path, 0, None);
        self.target.list_paginated(prefix, options).await
    }

    async fn copy_opts(
        &self,
        from: &crate::storage::Path,
        to: &crate::storage::Path,
        opts: crate::storage::CopyOptions,
    ) -> crate::storage::Result<()> {
        let _guard = self.stage_guard();
        self.stats.record_storage_write("copy", from, 0);
        self.target.copy_opts(from, to, opts).await
    }

    async fn rename_opts(
        &self,
        from: &crate::storage::Path,
        to: &crate::storage::Path,
        opts: crate::storage::RenameOptions,
    ) -> crate::storage::Result<()> {
        let _guard = self.stage_guard();
        self.stats.record_storage_write("rename", from, 0);
        self.target.rename_opts(from, to, opts).await
    }
}

#[derive(Debug)]
struct IoTrackingBackendMultipartUpload {
    target: Box<dyn crate::storage::MultipartUpload>,
    #[cfg(feature = "test-util")]
    path: crate::storage::Path,
    stats: StatsSink,
    #[cfg(feature = "test-util")]
    _guard: StageGuard,
}

#[lance_derive::async_trait]
impl crate::storage::MultipartUpload for IoTrackingBackendMultipartUpload {
    async fn abort(&mut self) -> crate::storage::Result<()> {
        self.target.abort().await
    }

    async fn complete(&mut self) -> crate::storage::Result<crate::storage::PutResult> {
        self.target.complete().await
    }

    fn put_part(&mut self, payload: crate::storage::PutPayload) -> crate::storage::UploadPart {
        #[cfg(feature = "test-util")]
        self.stats
            .record_storage_write("put_part", &self.path, payload.content_length() as u64);
        #[cfg(not(feature = "test-util"))]
        self.stats.record_storage_write(
            "put_part",
            &crate::storage::Path::default(),
            payload.content_length() as u64,
        );
        self.target.put_part(payload)
    }
}

#[cfg(feature = "test-util")]
#[derive(Debug)]
struct StageGuard {
    active_requests: Arc<AtomicU16>,
    stats: Arc<Mutex<IoStats>>,
}

#[cfg(not(feature = "test-util"))]
struct StageGuard;

#[cfg(feature = "test-util")]
impl StageGuard {
    fn new(active_requests: Arc<AtomicU16>, stats: Arc<Mutex<IoStats>>) -> Self {
        active_requests.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Self {
            active_requests,
            stats,
        }
    }
}

#[cfg(feature = "test-util")]
impl Drop for StageGuard {
    fn drop(&mut self) {
        if self
            .active_requests
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst)
            == 1
        {
            let mut stats = self.stats.lock().unwrap();
            stats.num_stages += 1;
        }
    }
}

#[cfg(all(test, feature = "test-util"))]
mod tests {
    use std::sync::{Arc, Mutex};

    use object_store::ObjectStore as _;
    use object_store::memory::InMemory;
    use object_store::path::Path;

    use super::{IoStats, IoTrackingStore};

    #[tokio::test]
    async fn test_list_with_offset_records_stage() {
        let stats = Arc::new(Mutex::new(IoStats::default()));
        let store = IoTrackingStore::new(Arc::new(InMemory::new()), stats.clone());

        let stream = store.list_with_offset(None, &Path::from("offset"));
        drop(stream);

        assert_eq!(stats.lock().unwrap().num_stages, 1);
    }
}

#[cfg(all(test, not(feature = "test-util")))]
mod sharded_counter_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use object_store::path::Path;

    use super::IOTracker;

    #[test]
    fn test_concurrent_incremental_stats_never_tears_iops_and_bytes() {
        const READ_BYTES: u64 = 4096;
        const WRITE_BYTES: u64 = 1024;
        const THREADS: usize = 4;
        const OPS_PER_THREAD: u64 = 10_000;

        let tracker = Arc::new(IOTracker::default());
        let done = Arc::new(AtomicBool::new(false));
        let path = Path::from("concurrent");

        let mut total_read_iops = 0u64;
        let mut total_read_bytes = 0u64;
        let mut total_write_iops = 0u64;
        let mut total_written_bytes = 0u64;

        std::thread::scope(|s| {
            let sampler_tracker = tracker.clone();
            let sampler_done = done.clone();
            let sampler = s.spawn(move || {
                let mut r_iops = 0u64;
                let mut r_bytes = 0u64;
                let mut w_iops = 0u64;
                let mut w_bytes = 0u64;
                while !sampler_done.load(Ordering::Acquire) {
                    let snap = sampler_tracker.stats();
                    assert_eq!(snap.read_bytes, snap.read_iops * READ_BYTES);
                    assert_eq!(snap.written_bytes, snap.write_iops * WRITE_BYTES);

                    let inc = sampler_tracker.incremental_stats();
                    assert_eq!(
                        inc.read_bytes,
                        inc.read_iops * READ_BYTES,
                        "incremental_stats tore read_iops ({}) and read_bytes ({})",
                        inc.read_iops,
                        inc.read_bytes
                    );
                    assert_eq!(
                        inc.written_bytes,
                        inc.write_iops * WRITE_BYTES,
                        "incremental_stats tore write_iops ({}) and written_bytes ({})",
                        inc.write_iops,
                        inc.written_bytes
                    );
                    r_iops += inc.read_iops;
                    r_bytes += inc.read_bytes;
                    w_iops += inc.write_iops;
                    w_bytes += inc.written_bytes;
                }
                (r_iops, r_bytes, w_iops, w_bytes)
            });

            let mut workers = Vec::with_capacity(THREADS);
            for _ in 0..THREADS {
                let t = tracker.clone();
                let p = path.clone();
                workers.push(s.spawn(move || {
                    for _ in 0..OPS_PER_THREAD {
                        t.record_read_ref("get_range", &p, READ_BYTES, None);
                        t.record_write("put", p.clone(), WRITE_BYTES);
                    }
                }));
            }
            for w in workers {
                w.join().unwrap();
            }
            done.store(true, Ordering::Release);
            let (r_iops, r_bytes, w_iops, w_bytes) = sampler.join().unwrap();
            total_read_iops += r_iops;
            total_read_bytes += r_bytes;
            total_write_iops += w_iops;
            total_written_bytes += w_bytes;
        });

        let rem = tracker.incremental_stats();
        assert_eq!(rem.read_bytes, rem.read_iops * READ_BYTES);
        assert_eq!(rem.written_bytes, rem.write_iops * WRITE_BYTES);
        total_read_iops += rem.read_iops;
        total_read_bytes += rem.read_bytes;
        total_write_iops += rem.write_iops;
        total_written_bytes += rem.written_bytes;

        let expected_ops = THREADS as u64 * OPS_PER_THREAD;
        assert_eq!(total_read_iops, expected_ops);
        assert_eq!(total_read_bytes, expected_ops * READ_BYTES);
        assert_eq!(total_write_iops, expected_ops);
        assert_eq!(total_written_bytes, expected_ops * WRITE_BYTES);
    }

    #[tokio::test]
    async fn test_io_tracking_backend_counts_rw_and_paginated_list() {
        use crate::storage::BackendWrapper;

        let tracker = IOTracker::default();
        let backend = crate::storage::backend::object_store::from_object_store(Arc::new(
            object_store::memory::InMemory::new(),
        ));
        let wrapped = BackendWrapper::wrap(&tracker, "memory", backend);
        let path = crate::storage::Path::from("tracked/file.bin");

        wrapped
            .put(&path, crate::storage::PutPayload::from_static(b"12345"))
            .await
            .unwrap();
        let bytes = wrapped.get(&path).await.unwrap().bytes().await.unwrap();
        assert_eq!(bytes.as_ref(), b"12345");
        let _ = wrapped
            .list_paginated(
                Some("tracked"),
                crate::storage::PaginatedListOptions::default(),
            )
            .await;

        let stats = tracker.stats();
        assert_eq!(stats.write_iops, 1);
        assert_eq!(stats.written_bytes, 5);
        assert_eq!(stats.read_iops, 2);
        assert_eq!(stats.read_bytes, 5);
    }
}
