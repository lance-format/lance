// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Make assertions about IO operations to an [Storage](crate::storage::Storage).
//!
//! When testing code that performs IO, you will often want to make assertions
//! about the number of reads and writes performed, the amount of data read or
//! written, and the number of disjoint periods where at least one IO is in-flight.
//!
//! This module provides [`IOTracker`] which can be used to wrap any [`StorageBackend`].
use std::fmt::{Display, Formatter};
use std::ops::Range;
#[cfg(feature = "test-util")]
use std::sync::atomic::AtomicU16;
#[cfg(not(feature = "test-util"))]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(feature = "metrics")]
use std::time::Instant;

#[cfg(feature = "metrics")]
use crate::storage::metrics::{InFlightGuard, record_outcome};
use crate::storage::{
    BackendWrapper, Metadata, Path, ReadOptions, ReadResponse, Result as StorageResult,
    StatOptions, StorageBackend, StorageWriter, WriteCondition, WritePayload,
};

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
}

#[derive(Debug, Default, Clone)]
pub struct IOTracker {
    #[cfg(feature = "test-util")]
    stats: Arc<Mutex<IoStats>>,
    #[cfg(not(feature = "test-util"))]
    counters: Arc<ShardedIoCounters>,
    /// The `base` label for the object store metrics published by IO that
    /// bypasses the `StorageBackend` layer (see [`Self::begin_io`]). `None` when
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
    /// This is used by readers that bypass the StorageBackend layer (like LocalObjectReader)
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
    /// This is used by writers that bypass the StorageBackend layer (like LocalWriter)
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
    /// the store this tracker belongs to, so IO that bypasses the backend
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
    /// `StorageBackend` layer, and so is invisible to the `MeteredBackend`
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
/// `StorageBackend` layer (see [`IOTracker::begin_io`]).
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

impl BackendWrapper for IOTracker {
    fn wrap(
        &self,
        _store_prefix: &str,
        target: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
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
pub struct IoTrackingBackend {
    target: Arc<dyn StorageBackend>,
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
    pub fn new(target: Arc<dyn StorageBackend>, stats: Arc<Mutex<IoStats>>) -> Self {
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
impl StorageBackend for IoTrackingBackend {
    fn capabilities(&self) -> crate::storage::Capabilities {
        self.target.capabilities()
    }
    async fn write(
        &self,
        location: &Path,
        bytes: WritePayload,
        opts: WriteCondition,
    ) -> StorageResult<Option<String>> {
        let _guard = self.stage_guard();
        self.stats
            .record_write("put_opts", location, bytes.content_length() as u64);
        self.target.write(location, bytes, opts).await
    }
    async fn writer(
        &self,
        location: &Path,
        opts: WriteCondition,
    ) -> StorageResult<Box<dyn StorageWriter>> {
        let _guard = self.stage_guard();
        let target = self.target.writer(location, opts).await?;
        Ok(Box::new(IoTrackingBackendMultipartUpload {
            target,
            stats: self.stats.clone(),
            #[cfg(feature = "test-util")]
            path: location.to_owned(),
            #[cfg(feature = "test-util")]
            _guard,
        }))
    }
    async fn stat(&self, location: &Path, options: StatOptions) -> StorageResult<Metadata> {
        let _guard = self.stage_guard();
        let result = self.target.stat(location, options).await?;
        self.stats.record_read("head", location, 0, None);
        Ok(result)
    }
    async fn read(&self, location: &Path, options: ReadOptions) -> StorageResult<ReadResponse> {
        let _guard = self.stage_guard();
        let result = self.target.read(location, options).await?;
        self.stats.record_read(
            "get_opts",
            location,
            result.range.end - result.range.start,
            Some(result.range.clone()),
        );
        Ok(result)
    }
    async fn delete(
        &self,
        targets: &[crate::storage::DeleteTarget],
    ) -> crate::storage::Result<crate::storage::DeleteReport> {
        for target in targets {
            let (crate::storage::DeleteTarget::Object(path)
            | crate::storage::DeleteTarget::DirectoryMarker(path)) = target;
            self.stats.record_write("delete", path, 0);
        }
        self.target.delete(targets).await
    }
    fn list(
        &self,
        req: crate::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, crate::storage::Result<crate::storage::ListPage>> {
        let _guard = self.stage_guard();
        let path = req
            .prefix
            .as_deref()
            .and_then(|p| Path::parse(p).ok())
            .unwrap_or_default();
        let op = if req.limit.is_some() || req.page_token.is_some() {
            "list_paginated"
        } else if req.mode == crate::storage::ListMode::Children {
            "list_with_delimiter"
        } else if req.offset.is_some() {
            "list_with_offset"
        } else {
            "list"
        };
        self.stats.record_read(op, &path, 0, None);
        self.target.list(req)
    }
    async fn copy(&self, from: &Path, to: &Path, opts: WriteCondition) -> StorageResult<()> {
        let _guard = self.stage_guard();
        self.stats.record_write("copy", from, 0);
        self.target.copy(from, to, opts).await
    }
    async fn rename(&self, from: &Path, to: &Path, opts: WriteCondition) -> StorageResult<()> {
        let _guard = self.stage_guard();
        self.stats.record_write("rename", from, 0);
        self.target.rename(from, to, opts).await
    }
}

#[derive(Debug)]
struct IoTrackingBackendMultipartUpload {
    target: Box<dyn StorageWriter>,
    #[cfg(feature = "test-util")]
    path: Path,
    stats: StatsSink,
    #[cfg(feature = "test-util")]
    _guard: StageGuard,
}

#[lance_derive::async_trait]
impl crate::storage::StorageWriter for IoTrackingBackendMultipartUpload {
    async fn write(&mut self, payload: bytes::Bytes) -> crate::storage::Result<()> {
        #[cfg(feature = "test-util")]
        self.stats
            .record_write("put_part", &self.path, payload.len() as u64);
        #[cfg(not(feature = "test-util"))]
        self.stats
            .record_write("put_part", &Path::default(), payload.len() as u64);
        self.target.write(payload).await
    }
    async fn finish(self: Box<Self>) -> crate::storage::Result<Option<String>> {
        self.target.finish().await
    }
    async fn abort(self: Box<Self>) -> crate::storage::Result<()> {
        self.target.abort().await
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

    use object_store::memory::InMemory;

    use super::{IoStats, IoTrackingBackend};
    use crate::storage::StorageBackend;

    #[tokio::test]
    async fn test_list_with_offset_records_stage() {
        let stats = Arc::new(Mutex::new(IoStats::default()));
        let store = IoTrackingBackend::new(
            crate::storage::backend::object_store::from_object_store(Arc::new(InMemory::new())),
            stats.clone(),
        );

        let stream = store.list(crate::storage::ListRequest {
            prefix: None,
            offset: Some("offset".into()),
            ..Default::default()
        });
        drop(stream);

        assert_eq!(stats.lock().unwrap().num_stages, 1);
    }
}

#[cfg(all(test, not(feature = "test-util")))]
mod sharded_counter_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use futures::TryStreamExt;

    use super::IOTracker;
    use crate::storage::{
        BackendWrapper, ListRequest, Path, ReadOptions, WriteCondition, WritePayload,
    };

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
    async fn test_io_tracking_backend_counts_rw_and_unsupported_pagination() {
        let tracker = IOTracker::default();
        let backend = crate::storage::backend::object_store::from_object_store(Arc::new(
            object_store::memory::InMemory::new(),
        ));
        let wrapped = BackendWrapper::wrap(&tracker, "memory", backend);
        let path = Path::from("tracked/file.bin");

        wrapped
            .write(
                &path,
                WritePayload::from_static(b"12345"),
                WriteCondition::Overwrite,
            )
            .await
            .unwrap();
        let response = wrapped.read(&path, ReadOptions::default()).await.unwrap();
        assert_eq!(response.bytes().await.unwrap().as_ref(), b"12345");
        let err = wrapped
            .list(ListRequest {
                prefix: Some("tracked".into()),
                limit: std::num::NonZeroU64::new(1),
                ..Default::default()
            })
            .try_next()
            .await
            .unwrap_err();
        assert!(matches!(err, crate::storage::Error::NotSupported { .. }));
        assert!(err.to_string().contains("pagination"), "{err}");

        let stats = tracker.stats();
        assert_eq!(stats.write_iops, 1);
        assert_eq!(stats.written_bytes, 5);
        assert_eq!(stats.read_iops, 2);
        assert_eq!(stats.read_bytes, 5);
    }
}
