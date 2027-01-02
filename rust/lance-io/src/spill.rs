// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reclaimable scratch storage.
//!
//! A [`SpillStore`] hands out scratch space for temporary state that is too
//! large to keep in memory and is read back later in the same process (for
//! example, posting lists or shuffle runs accumulated while building an index).
//! The backing storage is reclaimed automatically when the handle is dropped.
//!
//! [`SpillStore::new_spill`] returns a [`Writer`] paired with a [`Spill`]
//! handle: the writer is the byte sink (feed it to `FileWriter::try_new`, or
//! write to it directly); the [`Spill`] reads the bytes back (via
//! [`crate::scheduler::ScanScheduler::open_reader`] for a v2 `FileReader`) and
//! owns the file's lifetime.
//!
//! # Lifecycle
//!
//! - **Write-once.** The only way to obtain a writer is `new_spill`, and each
//!   call allocates a fresh unit of storage, so a single spill cannot be
//!   written twice — there is no second-writer path to guard against.
//! - **Write-before-read.** [`Spill::reader`] fails until the writer has been
//!   shut down, so partially written bytes are never read back.
//! - **RAII.** The last writer, spill, reader, or read operation reclaims the
//!   file and its disk quota. The temp directory is a cleanup backstop.
//!
//! # Disk cap
//!
//! [`LocalSpillStore::with_cap`] enforces a shared byte budget with typed
//! [`lance_core::Error::DiskCapExceeded`] errors. Writes reserve before accepting
//! bytes and roll back unaccepted bytes. Accepted bytes remain charged until
//! deletion succeeds, including when a writer is aborted. Failed deletions are
//! retried on the next spill allocation and on directory cleanup for ordinary
//! spills. Resource-owned spills have a process-wide retry worker.

use std::fs::File;
use std::future::Future;
use std::io::{self, Write};
use std::ops::Range;
#[cfg(all(unix, not(all(target_os = "linux", target_pointer_width = "64"))))]
use std::os::unix::fs::FileExt;
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use crate::storage::{Path, Result as StorageResult};
use bytes::Bytes;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use bytes::BytesMut;
use futures::{StreamExt, future::BoxFuture};
use lance_core::deepsize::{Context as DeepSizeContext, DeepSizeOf};
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_derive::async_trait;
use tokio::io::AsyncWrite;

use lance_core::{Error, Result};

use crate::local_cleanup::{LocalArtifact, LocalCleanupWorker, remove_owned_file};
use crate::object_writer::WriteResult;
use crate::traits::{ByteStream, Reader, Writer, buffer_length, checked_usize, range_length};

/// Largest spill read served inline with `RWF_NOWAIT`, matching
/// `scheduler::MAX_SYNC_IOP_BYTES`. Larger reads go through `spawn_blocking`
/// so they do not hold a Tokio worker for a multi-megabyte copy and so
/// concurrent chunk reads such as `read_range_in_chunks_u64` with
/// `buffered(io_parallelism)` keep copying large manifest chunks in parallel.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
const MAX_INLINE_NOWAIT_BYTES: usize = 512 * 1024;

#[cfg(feature = "metrics")]
struct AggregateUsage {
    charged_bytes: u64,
    live_files: u64,
}

// Keep accounting even without a recorder. Serialize changes with publication
// so an older snapshot cannot overwrite a newer gauge value.
#[cfg(feature = "metrics")]
static AGGREGATE_USAGE: Mutex<AggregateUsage> = Mutex::new(AggregateUsage {
    charged_bytes: 0,
    live_files: 0,
});

#[cfg(feature = "metrics")]
impl AggregateUsage {
    fn publish(&self) {
        metrics::gauge!("lance_spill_charged_bytes").set(self.charged_bytes as f64);
        metrics::gauge!("lance_spill_live_files").set(self.live_files as f64);
    }
}

/// Describe scratch metrics to the installed recorder, including their units.
///
/// Exporters should call this after installing their recorder. Series have no
/// operation or dataset labels; per-operation details belong in [`SpillUsage`].
/// Also publishes current aggregate storage usage, including spills that predate
/// recorder installation.
#[cfg(feature = "metrics")]
pub fn describe_metrics() {
    metrics::describe_histogram!(
        "lance_spill_io_duration_seconds",
        metrics::Unit::Seconds,
        "Scratch local I/O duration, excluding blocking-pool queue wait."
    );
    for (name, description) in [
        (
            "lance_spill_accepted_bytes_total",
            "Scratch bytes accepted, including buffered writes.",
        ),
        (
            "lance_spill_write_bytes_total",
            "Scratch bytes successfully written by local I/O.",
        ),
        (
            "lance_spill_read_bytes_total",
            "Scratch bytes read, including repeated consumption.",
        ),
    ] {
        metrics::describe_counter!(name, metrics::Unit::Bytes, description);
    }
    for (name, description) in [
        (
            "lance_spill_files_created_total",
            "Scratch paths allocated.",
        ),
        (
            "lance_spill_quota_failures_total",
            "Scratch write quota rejections.",
        ),
        (
            "lance_spill_cleanup_failures_total",
            "Scratch cleanup failures, including retries.",
        ),
    ] {
        metrics::describe_counter!(name, metrics::Unit::Count, description);
    }
    metrics::describe_gauge!(
        "lance_spill_charged_bytes",
        metrics::Unit::Bytes,
        "Accepted scratch bytes retained until successful deletion."
    );
    metrics::describe_gauge!(
        "lance_spill_live_files",
        metrics::Unit::Count,
        "Scratch paths not yet reclaimed."
    );
    AGGREGATE_USAGE
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .publish();
}

/// Cumulative scratch traffic and retained storage for one store or explicit scope.
///
/// A snapshot is observational, not atomic across fields. Accepted bytes include
/// buffered writes; transferred bytes count successful local I/O. Repeated reads
/// count again. These exclude DataFusion operator and replay spills.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpillUsage {
    /// Bytes accepted by the writer, including writes later aborted or failed.
    pub accepted_bytes: u64,
    /// Bytes successfully written by local I/O tasks.
    pub bytes_written: u64,
    /// Bytes returned by successful local reads, including repeated reads.
    pub bytes_read: u64,
    /// Cumulative local write I/O time, excluding blocking-pool queue wait.
    pub write_duration: Duration,
    /// Cumulative local read I/O time, excluding blocking-pool queue wait.
    pub read_duration: Duration,
    /// Accepted bytes retained until deletion succeeds, even without a disk cap.
    pub charged_bytes: u64,
    /// Maximum simultaneous accepted bytes retained in this scope.
    pub peak_charged_bytes: u64,
    /// Scratch paths allocated and not yet successfully reclaimed.
    pub live_files: u64,
    /// Total scratch paths allocated in this scope.
    pub files_created: u64,
    /// Write reservations rejected by the shared disk quota.
    pub quota_failures: u64,
    /// Failed file/directory deletion attempts, including retries.
    pub cleanup_failures: u64,
}

/// Operation-owned scratch accounting. Handles can outlive the operation report.
#[derive(Debug, Default)]
pub struct SpillMetrics {
    accepted_bytes: AtomicU64,
    bytes_written: AtomicU64,
    bytes_read: AtomicU64,
    write_time_ns: AtomicU64,
    read_time_ns: AtomicU64,
    charged_bytes: AtomicU64,
    peak_charged_bytes: AtomicU64,
    live_files: AtomicU64,
    files_created: AtomicU64,
    quota_failures: AtomicU64,
    cleanup_failures: AtomicU64,
    pending_cleanup_files: AtomicU64,
    parent: Option<Arc<Self>>,
}

impl SpillMetrics {
    fn with_parent(parent: Arc<Self>) -> Self {
        Self {
            parent: Some(parent),
            ..Self::default()
        }
    }

    /// Files whose deletion failed and whose quota is still retained.
    pub fn pending_cleanup_files(&self) -> u64 {
        self.pending_cleanup_files.load(Ordering::Relaxed)
    }

    fn allocated_local(&self) {
        self.live_files.fetch_add(1, Ordering::Relaxed);
        self.files_created.fetch_add(1, Ordering::Relaxed);
        if let Some(parent) = &self.parent {
            parent.allocated_local();
        }
    }

    fn allocated(&self) {
        self.allocated_local();
        #[cfg(feature = "metrics")]
        {
            metrics::counter!("lance_spill_files_created_total").increment(1);
            let mut aggregate = AGGREGATE_USAGE
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            aggregate.live_files += 1;
            aggregate.publish();
        }
    }
    /// Read cumulative traffic and current retained storage; a fresh scope reports zero.
    pub fn snapshot(&self) -> SpillUsage {
        SpillUsage {
            accepted_bytes: self.accepted_bytes.load(Ordering::Relaxed),
            bytes_written: self.bytes_written.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            write_duration: Duration::from_nanos(self.write_time_ns.load(Ordering::Relaxed)),
            read_duration: Duration::from_nanos(self.read_time_ns.load(Ordering::Relaxed)),
            charged_bytes: self.charged_bytes.load(Ordering::Relaxed),
            peak_charged_bytes: self.peak_charged_bytes.load(Ordering::Relaxed),
            live_files: self.live_files.load(Ordering::Relaxed),
            files_created: self.files_created.load(Ordering::Relaxed),
            quota_failures: self.quota_failures.load(Ordering::Relaxed),
            cleanup_failures: self.cleanup_failures.load(Ordering::Relaxed),
        }
    }

    fn accept_local(&self, bytes: u64) {
        self.accepted_bytes.fetch_add(bytes, Ordering::Relaxed);
        let current = self.charged_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak_charged_bytes
            .fetch_max(current, Ordering::Relaxed);
        if let Some(parent) = &self.parent {
            parent.accept_local(bytes);
        }
    }

    fn accept(&self, bytes: u64) {
        self.accept_local(bytes);
        #[cfg(feature = "metrics")]
        {
            metrics::counter!("lance_spill_accepted_bytes_total").increment(bytes);
            let mut aggregate = AGGREGATE_USAGE
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            aggregate.charged_bytes += bytes;
            aggregate.publish();
        }
    }

    fn reclaimed_local(&self, bytes: u64) {
        self.charged_bytes.fetch_sub(bytes, Ordering::Relaxed);
        self.live_files.fetch_sub(1, Ordering::Relaxed);
        if let Some(parent) = &self.parent {
            parent.reclaimed_local(bytes);
        }
    }

    fn reclaimed(&self, bytes: u64) {
        self.reclaimed_local(bytes);
        #[cfg(feature = "metrics")]
        {
            let mut aggregate = AGGREGATE_USAGE
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            aggregate.charged_bytes -= bytes;
            aggregate.live_files -= 1;
            aggregate.publish();
        }
    }

    fn cleanup_failed_local(&self) {
        self.cleanup_failures.fetch_add(1, Ordering::Relaxed);
        if let Some(parent) = &self.parent {
            parent.cleanup_failed_local();
        }
    }

    fn cleanup_failed(&self) {
        self.cleanup_failed_local();
        #[cfg(feature = "metrics")]
        metrics::counter!("lance_spill_cleanup_failures_total").increment(1);
    }

    fn record_quota_failure_local(&self) {
        self.quota_failures.fetch_add(1, Ordering::Relaxed);
        if let Some(parent) = &self.parent {
            parent.record_quota_failure_local();
        }
    }

    fn record_quota_failure(&self) {
        self.record_quota_failure_local();
        #[cfg(feature = "metrics")]
        metrics::counter!("lance_spill_quota_failures_total").increment(1);
    }

    fn record_write_time_local(&self, nanos: u64) {
        self.write_time_ns.fetch_add(nanos, Ordering::Relaxed);
        if let Some(parent) = &self.parent {
            parent.record_write_time_local(nanos);
        }
    }

    fn record_bytes_written_local(&self, bytes: u64) {
        self.bytes_written.fetch_add(bytes, Ordering::Relaxed);
        if let Some(parent) = &self.parent {
            parent.record_bytes_written_local(bytes);
        }
    }

    fn record_read_time_local(&self, nanos: u64) {
        self.read_time_ns.fetch_add(nanos, Ordering::Relaxed);
        if let Some(parent) = &self.parent {
            parent.record_read_time_local(nanos);
        }
    }

    fn record_bytes_read_local(&self, bytes: u64) {
        self.bytes_read.fetch_add(bytes, Ordering::Relaxed);
        if let Some(parent) = &self.parent {
            parent.record_bytes_read_local(bytes);
        }
    }

    fn inc_pending_cleanup_local(&self) {
        self.pending_cleanup_files.fetch_add(1, Ordering::Relaxed);
        if let Some(parent) = &self.parent {
            parent.inc_pending_cleanup_local();
        }
    }

    fn dec_pending_cleanup_local(&self) {
        self.pending_cleanup_files.fetch_sub(1, Ordering::Relaxed);
        if let Some(parent) = &self.parent {
            parent.dec_pending_cleanup_local();
        }
    }
}

/// A factory for scratch storage.
///
/// The trait is object-safe and `Send + Sync` so it can be held behind an
/// `Arc<dyn SpillStore>` (e.g. inside a `Session`). Implementations need not be
/// backed by local files (e.g. in-memory buffers, remote object stores).
#[async_trait]
pub trait SpillStore: Send + Sync + 'static {
    /// Allocate a unit of scratch storage.
    ///
    /// Returns the byte sink to write it with and a [`Spill`] handle to read it
    /// back. For a capped store, writes that would exceed the cap fail with
    /// [`lance_core::Error::DiskCapExceeded`]. The storage is reclaimed when the
    /// last backing owner is dropped.
    async fn new_spill(&self) -> Result<(Box<dyn Writer>, Box<dyn Spill>)>;

    /// Whether this scope uses the given operation's allocation and job owner.
    #[doc(hidden)]
    fn uses_resources(&self, _resources: &Arc<dyn SpillResources>) -> bool {
        false
    }

    /// Create an operation scope that charges native scratch buffers and file
    /// ownership to the caller. Backends must opt in to bounded spilling.
    #[doc(hidden)]
    fn scope_with_resources(
        &self,
        _cap_bytes: Option<u64>,
        _resources: Arc<dyn SpillResources>,
    ) -> Result<(Arc<dyn SpillStore>, Arc<SpillMetrics>)> {
        Err(Error::not_supported(
            "bounded index build requires a resource-aware spill store",
        ))
    }
}

/// Accounting supplied by the operation owning a native spill scope.
#[doc(hidden)]
pub trait SpillResources: std::fmt::Debug + Send + Sync {
    /// Refuse new work once the owning invocation has closed.
    fn check_open(&self, stage: &str) -> Result<()>;

    /// Reserve allocation capacity before creating a buffer or file owner.
    fn reserve(&self, stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>>;

    /// Reserve dispatch control before buffering a write.
    fn prepare_io(&self, stage: &'static str) -> Result<Box<dyn PreparedSpillIo>>;

    /// Admit a blocking job. The native worker holds the token until it exits.
    fn start_io(&self, stage: &'static str) -> Result<Box<dyn Send + Sync>> {
        self.prepare_io(stage)?.start()
    }
}

/// Prepaid dispatch bookkeeping. Preparing a write does not start a job or
/// prevent the invocation from draining its dispatched work.
#[doc(hidden)]
pub trait PreparedSpillIo: Send + Sync {
    fn start(self: Box<Self>) -> Result<Box<dyn Send + Sync>>;
}

/// The readable half of a spill, and the owner of its backing storage.
///
/// Storage is reclaimed after it and all writers/readers have been dropped.
/// The trait is object-safe so it can be returned as `Box<dyn Spill>` from [`SpillStore::new_spill`].
#[async_trait]
pub trait Spill: Send + Sync {
    /// Open a reader over the spilled bytes.
    ///
    /// Fails until the paired writer has been shut down, since the bytes are not
    /// complete before then.
    async fn reader(&self) -> Result<Box<dyn Reader>>;
}

/// A shared, cloneable byte budget.
///
/// Cloning produces another handle to the *same* underlying counter, so a quota
/// shared across many writers enforces a single combined cap.
#[derive(Debug, Clone)]
struct DiskQuota {
    cap_bytes: u64,
    used: Arc<AtomicU64>,
    parent: Option<Arc<Self>>,
}

impl DiskQuota {
    fn new(cap_bytes: u64) -> Self {
        Self {
            cap_bytes,
            used: Arc::new(AtomicU64::new(0)),
            parent: None,
        }
    }

    /// Try to reserve `n` bytes, failing with [`Error::DiskCapExceeded`] if the
    /// reservation would push total usage past the cap.
    fn try_reserve(&self, n: u64) -> Result<()> {
        self.used
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(n).filter(|next| *next <= self.cap_bytes)
            })
            .map(|_| ())
            .map_err(|used| Error::disk_cap_exceeded(self.cap_bytes, used))?;
        if let Some(parent) = &self.parent
            && let Err(error) = parent.try_reserve(n)
        {
            self.used.fetch_sub(n, Ordering::Relaxed);
            return Err(error);
        }
        Ok(())
    }

    /// Release `n` previously reserved bytes back to the budget.
    fn release(&self, n: u64) {
        let previous = self.used.fetch_sub(n, Ordering::Relaxed);
        debug_assert!(
            previous >= n,
            "spill quota released more bytes than reserved"
        );
        if let Some(parent) = &self.parent {
            parent.release(n);
        }
    }
}

/// The byte sink handed out by [`SpillStore::new_spill`].
///
/// It optionally reserves a [`DiskQuota`] as bytes are written (keeping cap
/// enforcement inside the spill store rather than in [`Storage`], and
/// working for any backend the store opens), and flips a shared `finished` flag
/// on shutdown so the paired [`Spill`] knows the bytes are complete.
struct SpillWriter {
    inner: Box<dyn Writer>,
    backing: Arc<SpillBacking>,
}

impl AsyncWrite for SpillWriter {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        if this.backing.finished.load(Ordering::Relaxed) {
            return Poll::Ready(Err(io::Error::other(
                "spill write requested after shutdown",
            )));
        }
        if !buf.is_empty()
            && let Some(resources) = &this.backing.resources
        {
            resources
                .check_open("write spill")
                .map_err(io::Error::other)?;
        }
        // Reserve up-front for the bytes we intend to write, then release the
        // remainder the inner writer did not accept so the reservation tracks
        // bytes actually buffered (and, for a write-once file, the file size).
        if let Some(quota) = &this.backing.quota
            && let Err(e) = quota.try_reserve(buf.len() as u64)
        {
            this.backing.metrics.record_quota_failure();
            return Poll::Ready(Err(io::Error::other(e)));
        }
        let poll = Pin::new(this.inner.as_mut()).poll_write(cx, buf);
        match &poll {
            Poll::Ready(Ok(n)) => {
                if let Some(quota) = &this.backing.quota {
                    quota.release((buf.len() - *n) as u64);
                }
                this.backing
                    .accepted
                    .fetch_add(*n as u64, Ordering::Relaxed);
                this.backing.metrics.accept(*n as u64);
            }
            _ => {
                if let Some(quota) = &this.backing.quota {
                    quota.release(buf.len() as u64);
                }
            }
        }
        poll
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(self.get_mut().inner.as_mut()).poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        let poll = Pin::new(this.inner.as_mut()).poll_shutdown(cx);
        if matches!(poll, Poll::Ready(Ok(()))) {
            // Mirrors `Writer::shutdown` so the flag is set whichever shutdown
            // surface the consumer drives (`AsyncWrite` vs the `Writer` trait).
            this.backing.finished.store(true, Ordering::Relaxed);
        }
        poll
    }
}

#[async_trait]
impl Writer for SpillWriter {
    async fn tell(&mut self) -> Result<usize> {
        self.inner.tell().await
    }

    async fn shutdown(&mut self) -> Result<WriteResult> {
        let result = self.inner.shutdown().await?;
        // Signal the paired `Spill` that the bytes are now complete. `Relaxed`
        // is sufficient: this only flags that shutdown happened; the file
        // contents are synchronized through the filesystem, not this flag.
        self.backing.finished.store(true, Ordering::Relaxed);
        Ok(result)
    }

    fn needs_batch_flush(&self) -> bool {
        self.inner.needs_batch_flush()
    }
}

/// A [`SpillStore`] that writes temporary files to a local temp directory.
///
/// By default there is no disk cap. Use [`LocalSpillStore::with_cap`] to
/// configure one shared across every handle this store produces.
///
/// By default the scratch directory is in the OS temp directory. Use
/// [`LocalSpillStore::with_parent_dir`] to choose another one.
///
/// The scratch directory is created on the first [`SpillStore::new_spill`]
/// call, not at construction, so opening a dataset does not require a writable
/// temp directory. Cleanup of the scratch directory and any remaining files is
/// attempted after the store and all backing owners are dropped.
pub struct LocalSpillStore {
    /// Created on first spill. Backstop cleanup is attempted on the last drop.
    temp_dir: Arc<Mutex<Option<Arc<SpillDirectory>>>>,
    file_counter: Arc<AtomicU64>,
    /// Byte budget shared across every handle, enforced while writing.
    quota: Option<DiskQuota>,
    /// Directory the scratch directory is created in; `None` is the OS temp
    /// directory.
    parent_dir: Option<PathBuf>,
    metrics: Arc<SpillMetrics>,
    resources: Option<SpillScope>,
}

#[derive(Clone)]
struct SpillScope {
    resources: Arc<dyn SpillResources>,
    owners: Vec<Arc<dyn SpillResources>>,
    cleanup: Arc<LocalCleanupWorker>,
}

impl SpillScope {
    fn new(resources: Arc<dyn SpillResources>, cleanup: Arc<LocalCleanupWorker>) -> Self {
        Self {
            owners: vec![Arc::clone(&resources)],
            resources,
            cleanup,
        }
    }

    fn nested(&self, child: Arc<dyn SpillResources>) -> Self {
        if self.uses_resources(&child) {
            return self.clone();
        }
        let mut owners = self.owners.clone();
        owners.push(Arc::clone(&child));
        Self {
            resources: Arc::new(NestedSpillResources {
                parent: Arc::clone(&self.resources),
                child,
            }),
            owners,
            cleanup: Arc::clone(&self.cleanup),
        }
    }

    fn uses_resources(&self, resources: &Arc<dyn SpillResources>) -> bool {
        self.owners
            .iter()
            .any(|owner| Arc::ptr_eq(owner, resources))
    }
}

struct NestedPreparedSpillIo {
    parent: Box<dyn PreparedSpillIo>,
    child: Box<dyn PreparedSpillIo>,
}

impl PreparedSpillIo for NestedPreparedSpillIo {
    fn start(self: Box<Self>) -> Result<Box<dyn Send + Sync>> {
        let parent_job = self.parent.start()?;
        let child_job = self.child.start()?;
        Ok(Box::new((parent_job, child_job)))
    }
}

#[derive(Debug)]
struct NestedSpillResources {
    parent: Arc<dyn SpillResources>,
    child: Arc<dyn SpillResources>,
}

impl SpillResources for NestedSpillResources {
    fn check_open(&self, stage: &str) -> Result<()> {
        self.parent.check_open(stage)?;
        self.child.check_open(stage)
    }

    fn reserve(&self, stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>> {
        let parent_owner = self.parent.reserve(stage, bytes)?;
        let child_owner = self.child.reserve(stage, bytes)?;
        Ok(Box::new((parent_owner, child_owner)))
    }

    fn prepare_io(&self, stage: &'static str) -> Result<Box<dyn PreparedSpillIo>> {
        let parent = self.parent.prepare_io(stage)?;
        let child = self.child.prepare_io(stage)?;
        Ok(Box::new(NestedPreparedSpillIo { parent, child }))
    }

    fn start_io(&self, stage: &'static str) -> Result<Box<dyn Send + Sync>> {
        let parent_job = self.parent.start_io(stage)?;
        let child_job = self.child.start_io(stage)?;
        Ok(Box::new((parent_job, child_job)))
    }
}

/// Create `path` without creating its parents. On Unix, request mode `0o700`,
/// subject to the process umask. Existing directory permissions are unchanged.
fn create_private_dir(path: &std::path::Path) -> io::Result<()> {
    #[cfg(unix)]
    let created = std::fs::DirBuilder::new().mode(0o700).create(path);
    #[cfg(not(unix))]
    let created = std::fs::create_dir(path);
    match created {
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists && path.is_dir() => Ok(()),
        created => created,
    }
}

/// Create a unique scratch directory in `parent_dir` (or the OS temp directory).
/// Retry scratch-directory creation with a fresh name on `PermissionDenied`.
fn create_temp_dir(parent_dir: Option<&std::path::Path>) -> Result<tempfile::TempDir> {
    const ATTEMPTS: u32 = 5;
    let with_context = |err: io::Error| {
        let Some(parent_dir) = parent_dir else {
            return err;
        };
        io::Error::new(
            err.kind(),
            format!(
                "failed to create spill directory in {}: {err}",
                parent_dir.display()
            ),
        )
    };
    // object_store rejects `..` segments in spill file paths.
    let resolved_parent_dir = match parent_dir {
        Some(dir) => Some(
            create_private_dir(dir)
                .and_then(|()| std::fs::canonicalize(dir))
                .map_err(with_context)?,
        ),
        // `TMPDIR` is set by the user and may hold them too.
        None => {
            let dir = std::env::temp_dir();
            match Path::from_absolute_path(&dir) {
                Ok(_) => None,
                Err(_) => std::fs::canonicalize(dir).ok(),
            }
        }
    };
    #[cfg(unix)]
    let builder = tempfile::Builder::new()
        .permissions(std::fs::Permissions::from_mode(0o700))
        .clone();
    #[cfg(not(unix))]
    let builder = tempfile::Builder::new();
    let mut attempt = 0;
    loop {
        let created = match &resolved_parent_dir {
            Some(dir) => builder.tempdir_in(dir),
            None => builder.tempdir(),
        };
        match created {
            Ok(dir) => return Ok(dir),
            Err(err) if err.kind() == io::ErrorKind::PermissionDenied && attempt + 1 < ATTEMPTS => {
                attempt += 1;
                std::thread::sleep(Duration::from_millis(10 * attempt as u64));
            }
            Err(err) => return Err(with_context(err).into()),
        }
    }
}

impl LocalSpillStore {
    /// Allocate an independent accounting scope sharing this store's directory and quota.
    ///
    /// Give the returned store to one operation, then retain [`Self::metrics`] to
    /// observe delayed cleanup. Concurrent scopes never use snapshot subtraction.
    /// The parent store's metrics cover only spills allocated directly through it.
    ///
    /// ```
    /// # use lance_io::spill::LocalSpillStore;
    /// # fn example() -> lance_core::Result<()> {
    /// let shared = LocalSpillStore::with_cap(1024)?;
    /// let operation = shared.scope();
    /// assert_eq!(operation.metrics().snapshot().charged_bytes, 0);
    /// # Ok(())
    /// # }
    /// ```
    pub fn scope(&self) -> Self {
        Self {
            temp_dir: self.temp_dir.clone(),
            file_counter: self.file_counter.clone(),
            quota: self.quota.clone(),
            parent_dir: self.parent_dir.clone(),
            metrics: Arc::new(SpillMetrics::default()),
            resources: self.resources.clone(),
        }
    }

    /// Retain the accounting handle independently of store and file lifetimes.
    pub fn metrics(&self) -> Arc<SpillMetrics> {
        self.metrics.clone()
    }

    /// Create a store with no disk cap.
    ///
    /// Construction does not touch the filesystem; the scratch directory is
    /// created on the first [`SpillStore::new_spill`] call.
    pub fn new() -> Result<Self> {
        Ok(Self::default())
    }

    /// Create a store that returns [`lance_core::Error::DiskCapExceeded`] once
    /// total bytes written across all live handles would exceed `cap_bytes`.
    pub fn with_cap(cap_bytes: u64) -> Result<Self> {
        Ok(Self {
            quota: Some(DiskQuota::new(cap_bytes)),
            ..Self::default()
        })
    }

    /// Choose `parent_dir` instead of the OS temp directory for scratch storage.
    ///
    /// Call this before the first [`SpillStore::new_spill`]; an existing scratch
    /// directory is not moved. Spilling creates `parent_dir` if it is missing,
    /// but requires its immediate parent to exist. For a volume, use
    /// `mount_point.join("lance")` so spilling fails when the mount-point
    /// directory is absent. This does not check whether a volume is mounted.
    /// On Unix, newly created directories request mode `0o700`, subject to the
    /// process umask; existing parent permissions are unchanged. Scratch
    /// directory cleanup is attempted after the store and all backing owners
    /// are dropped, and leaves `parent_dir` in place.
    ///
    /// ```
    /// # use lance_io::spill::LocalSpillStore;
    /// # fn build(spill_volume: &std::path::Path) -> lance_core::Result<LocalSpillStore> {
    /// let store = LocalSpillStore::with_cap(1 << 30)?.with_parent_dir(spill_volume.join("lance"));
    /// # Ok(store)
    /// # }
    /// ```
    pub fn with_parent_dir(self, parent_dir: impl Into<PathBuf>) -> Self {
        Self {
            parent_dir: Some(parent_dir.into()),
            ..self
        }
    }

    fn ensure_temp_dir(&self) -> Result<Arc<SpillDirectory>> {
        // Serialize initialization and pending cleanup without holding the lock
        // across an `.await`.
        let mut slot = self.temp_dir.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(dir) = slot.as_ref() {
            dir.retry_cleanup();
            return Ok(dir.clone());
        }
        let directory = create_temp_dir(self.parent_dir.as_deref())?;
        let dir = Arc::new(SpillDirectory {
            path: directory.path().to_owned(),
            directory: Some(directory),
            pending: Mutex::new(Vec::new()),
        });
        *slot = Some(dir.clone());
        Ok(dir)
    }
}

impl Default for LocalSpillStore {
    fn default() -> Self {
        Self {
            temp_dir: Arc::new(Mutex::new(None)),
            file_counter: Arc::new(AtomicU64::new(0)),
            quota: None,
            parent_dir: None,
            metrics: Arc::new(SpillMetrics::default()),
            resources: None,
        }
    }
}

impl LocalSpillStore {
    async fn new_spill_inner(&self) -> Result<(Box<dyn Writer>, LocalSpill)> {
        let checkout = self
            .resources
            .as_ref()
            .map(|scope| {
                let path_bytes = self.parent_dir.as_ref().map_or_else(
                    || std::env::temp_dir().as_os_str().len(),
                    |path| path.as_os_str().len(),
                );
                let bytes = path_bytes
                    .checked_mul(8)
                    .and_then(|bytes| bytes.checked_add(8192))
                    .ok_or_else(|| Error::invalid_input("spill backing allowance overflow"))?;
                let owner = scope.resources.reserve("spill file and cleanup", bytes)?;
                let job = scope.resources.start_io("create spill")?;
                Ok::<_, Error>((
                    SpillCleanupOwner {
                        worker: scope.cleanup.clone(),
                        reservation: owner,
                    },
                    job,
                ))
            })
            .transpose()?;
        let (cleanup_owner, job) = match checkout {
            Some((owner, job)) => (Some(owner), Some(job)),
            None => (None, None),
        };
        let state = Self {
            temp_dir: self.temp_dir.clone(),
            file_counter: self.file_counter.clone(),
            quota: self.quota.clone(),
            parent_dir: self.parent_dir.clone(),
            metrics: self.metrics.clone(),
            resources: self.resources.clone(),
        };
        let (inner, backing, os_path) = tokio::task::spawn_blocking(move || {
            let _job = job;
            let temp_dir = state.ensure_temp_dir()?;
            let idx = state
                .file_counter
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                    value.checked_add(1)
                })
                .map_err(|_| Error::invalid_input("spill file counter overflow"))?;
            let fs_path = temp_dir.path().join(format!("spill_{idx:06}.bin"));
            let os_path = Path::from_absolute_path(&fs_path)?;
            let backing = Arc::new(SpillBacking {
                fs_path,
                quota: state.quota,
                accepted: AtomicU64::new(0),
                finished: AtomicBool::new(false),
                directory: temp_dir,
                metrics: state.metrics.clone(),
                resources: state.resources.map(|scope| scope.resources),
                cleanup_owner,
            });
            state.metrics.allocated();
            // Recreate the scratch directory and its immediate parent after
            // external cleanup, requiring higher ancestors to still exist.
            let directory_path = backing.directory.path();
            let create_directory = directory_path
                .parent()
                .into_iter()
                .chain([directory_path])
                .try_for_each(create_private_dir);
            create_directory.map_err(|err| {
                io::Error::new(
                    err.kind(),
                    format!(
                        "failed to create spill directory {} for spill {}: {err}",
                        directory_path.display(),
                        backing.fs_path.display(),
                    ),
                )
            })?;
            let file = File::create(&backing.fs_path).map_err(|err| {
                io::Error::new(
                    err.kind(),
                    format!(
                        "failed to create spill file {}: {err}",
                        backing.fs_path.display(),
                    ),
                )
            })?;
            let inner = LocalSpillWriter::new(
                file,
                backing.clone(),
                backing.resources.clone(),
                Some(backing.metrics.clone()),
            );
            Ok::<_, Error>((inner, backing, os_path))
        })
        .await??;
        let writer = Box::new(SpillWriter {
            inner: Box::new(inner),
            backing: backing.clone(),
        });
        Ok((writer, LocalSpill { os_path, backing }))
    }
}

#[async_trait]
impl SpillStore for LocalSpillStore {
    fn uses_resources(&self, resources: &Arc<dyn SpillResources>) -> bool {
        self.resources
            .as_ref()
            .is_some_and(|scope| scope.uses_resources(resources))
    }

    async fn new_spill(&self) -> Result<(Box<dyn Writer>, Box<dyn Spill>)> {
        let (writer, spill) = self.new_spill_inner().await?;
        Ok((writer, Box::new(spill)))
    }

    fn scope_with_resources(
        &self,
        cap_bytes: Option<u64>,
        resources: Arc<dyn SpillResources>,
    ) -> Result<(Arc<dyn SpillStore>, Arc<SpillMetrics>)> {
        if cap_bytes == Some(0) {
            return Err(Error::invalid_input("spill cap_bytes=0 must be positive"));
        }
        let metrics = Arc::new(SpillMetrics::with_parent(self.metrics.clone()));
        let quota = match cap_bytes {
            Some(cap) => Some(DiskQuota {
                parent: self.quota.clone().map(Arc::new),
                ..DiskQuota::new(cap)
            }),
            None => self.quota.clone(),
        };
        let resources = match &self.resources {
            Some(parent) => parent.nested(resources),
            None => SpillScope::new(resources, LocalCleanupWorker::get()?),
        };
        let scope = Self {
            temp_dir: self.temp_dir.clone(),
            file_counter: self.file_counter.clone(),
            quota,
            parent_dir: self.parent_dir.clone(),
            metrics: metrics.clone(),
            resources: Some(resources),
        };
        Ok((Arc::new(scope), metrics))
    }
}

struct SpillWriteFile {
    file: File,
    _owner: Arc<dyn Send + Sync>,
    metrics: Option<Arc<SpillMetrics>>,
}

/// Buffer capacity for [`LocalSpillWriter`] to coalesce small writes into
/// fewer `spawn_blocking` `write(2)` syscalls, matching
/// `object_writer::LOCAL_WRITER_BUFFER_CAPACITY`.
const LOCAL_SPILL_BUFFER_CAPACITY: usize = 256 * 1024;

/// One outstanding local write, with backing ownership inside the blocking
/// task. Tokio's file writer cannot attach our quota to its detached I/O task.
///
/// Small writes accumulate in `buffer` while at most one `pending` blocking
/// write runs, so the next buffer can be filled concurrently with local I/O.
/// Dropping the writer without shutting down discards any undispatched
/// `buffer` without starting I/O for a file the spilled handle will unlink;
/// an in-flight `pending` task keeps the backing charged until it finishes.
pub(crate) struct LocalSpillWriter {
    resources: Option<Arc<dyn SpillResources>>,
    file: Arc<SpillWriteFile>,
    /// Foreground buffer, grown lazily up to [`LOCAL_SPILL_BUFFER_CAPACITY`]
    /// so empty or tiny spills do not allocate the full capacity. Bytes here
    /// are accepted but not yet written.
    buffer: SpillWriteBuffer,
    /// Empty allocation from a completed background write, reused by the next
    /// foreground buffer. Only capacities up to [`LOCAL_SPILL_BUFFER_CAPACITY`]
    /// are retained so a large pass-through write cannot pin memory.
    spare_buffer: SpillWriteBuffer,
    /// At most one in-flight local write. `None` means local I/O is idle.
    /// The task returns its `Vec` so its allocation can be recycled.
    pending: Option<tokio::task::JoinHandle<io::Result<SpillWriteBuffer>>>,
    /// Bytes accepted into `buffer` or dispatched to `pending`.
    position: usize,
    prepared_write: Option<Box<dyn PreparedSpillIo>>,
}

#[derive(Default)]
struct SpillWriteBuffer {
    bytes: Vec<u8>,
    _capacity_owner: Option<Box<dyn Send + Sync>>,
}

// Dispatch is prepaid on the foreground buffer before it accepts any bytes.
impl LocalSpillWriter {
    pub(crate) fn new(
        file: File,
        owner: Arc<dyn Send + Sync>,
        resources: Option<Arc<dyn SpillResources>>,
        metrics: Option<Arc<SpillMetrics>>,
    ) -> Self {
        Self {
            resources,
            file: Arc::new(SpillWriteFile {
                file,
                _owner: owner,
                metrics,
            }),
            buffer: SpillWriteBuffer::default(),
            spare_buffer: SpillWriteBuffer::default(),
            pending: None,
            position: 0,
            prepared_write: None,
        }
    }

    pub(crate) fn position(&self) -> usize {
        self.position
    }

    /// Take the file after shutdown has joined all outstanding writes.
    pub(crate) fn into_file(self) -> Result<File> {
        Arc::try_unwrap(self.file)
            .map(|writer| writer.file)
            .map_err(|_| Error::internal("native write still owns file during close"))
    }

    fn spawn_write(&mut self, buffer: SpillWriteBuffer, job: Option<Box<dyn Send + Sync>>) {
        debug_assert!(
            self.pending.is_none(),
            "spill writer already has an in-flight local write"
        );
        debug_assert!(
            !buffer.bytes.is_empty(),
            "spill writer must not dispatch an empty write"
        );
        let file = self.file.clone();
        self.pending = Some(tokio::task::spawn_blocking(move || {
            let (_job, file, buffer) = (job, file, buffer);
            let bytes = &buffer.bytes;
            let mut handle = &file.file;
            let start = Instant::now();
            let result = handle.write_all(bytes);
            let elapsed = start.elapsed();
            if let Some(metrics) = &file.metrics {
                metrics.record_write_time_local(elapsed.as_nanos() as u64);
                #[cfg(feature = "metrics")]
                metrics::histogram!("lance_spill_io_duration_seconds", "operation" => "write")
                    .record(elapsed.as_secs_f64());
                if result.is_ok() {
                    metrics.record_bytes_written_local(bytes.len() as u64);
                    #[cfg(feature = "metrics")]
                    metrics::counter!("lance_spill_write_bytes_total")
                        .increment(bytes.len() as u64);
                }
            }
            result?;
            Ok(buffer)
        }));
    }

    /// Poll the in-flight write and recycle its buffer when it finishes.
    fn poll_reap_pending(&mut self, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let Some(task) = self.pending.as_mut() else {
            return Poll::Ready(Ok(()));
        };
        let result = match Pin::new(task).poll(cx) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(result) => result,
        };
        // Clear before unwrapping so an error does not leave a completed
        // handle behind for a later call to poll again.
        self.pending = None;
        let mut buffer = result.map_err(io::Error::other)??;
        if buffer.bytes.capacity() <= LOCAL_SPILL_BUFFER_CAPACITY
            && buffer.bytes.capacity() > self.spare_buffer.bytes.capacity()
        {
            buffer.bytes.clear();
            self.spare_buffer = buffer;
        }
        Poll::Ready(Ok(()))
    }

    /// Hand the non-empty foreground buffer to a background write, keeping the
    /// spare allocation for the foreground.
    fn dispatch_buffer(&mut self) -> io::Result<()> {
        debug_assert!(
            !self.buffer.bytes.is_empty(),
            "spill writer must not dispatch an empty buffer"
        );
        debug_assert!(
            self.pending.is_none(),
            "spill writer must wait for the previous write before dispatching"
        );
        let job = if self.resources.is_some() {
            let permit = self.prepared_write.take().ok_or_else(|| {
                io::Error::other("bounded spill write requires a dispatch reservation")
            })?;
            Some(permit.start().map_err(io::Error::other)?)
        } else {
            None
        };
        let buffer = std::mem::replace(&mut self.buffer, std::mem::take(&mut self.spare_buffer));
        self.spawn_write(buffer, job);
        Ok(())
    }

    fn bounded_buffer_space(
        &mut self,
        resources: &dyn SpillResources,
        input_len: usize,
    ) -> Result<usize> {
        let (write_stage, buffer_stage) = if self.file.metrics.is_some() {
            ("write spill", "spill write buffer")
        } else {
            ("write staged file", "staged file write buffer")
        };
        if self.prepared_write.is_none() {
            self.prepared_write = Some(resources.prepare_io(write_stage)?);
        }
        let filled = self.buffer.bytes.len();
        let capacity = self.buffer.bytes.capacity();
        let available = capacity - filled;
        let needed = input_len.min(LOCAL_SPILL_BUFFER_CAPACITY - filled);
        if needed <= available {
            return Ok(needed);
        }

        // Grow under a new reservation while retaining the old Vec and its
        // charge. If the rounded size is unaffordable, try the exact size;
        // an empty buffer can also accept a smaller prefix.
        let required = filled + needed;
        let mut target = required
            .next_power_of_two()
            .min(LOCAL_SPILL_BUFFER_CAPACITY);
        loop {
            match resources.reserve(buffer_stage, target) {
                Ok(owner) => {
                    let mut bytes = Vec::new();
                    bytes.try_reserve_exact(target).map_err(|error| {
                        Error::execution(format!(
                            "allocate {buffer_stage} of {target} bytes: {error}"
                        ))
                    })?;
                    bytes.extend_from_slice(&self.buffer.bytes);
                    self.buffer = SpillWriteBuffer {
                        bytes,
                        _capacity_owner: Some(owner),
                    };
                    return Ok((target - filled).min(needed));
                }
                Err(error) => {
                    // A spare can be discarded without losing accepted bytes.
                    if self.spare_buffer.bytes.capacity() != 0 {
                        self.spare_buffer = SpillWriteBuffer::default();
                    } else if target > required {
                        target = required;
                    } else if filled != 0 || available != 0 {
                        return Ok(available);
                    } else if target > 1 {
                        self.buffer = SpillWriteBuffer::default();
                        target /= 2;
                    } else {
                        return Err(error);
                    }
                }
            }
        }
    }
}

impl AsyncWrite for LocalSpillWriter {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        // Surface a completed background write's error and reclaim its buffer
        // without waiting on an unfinished one, preserving overlap.
        if this.pending.as_ref().is_some_and(|task| task.is_finished()) {
            match this.poll_reap_pending(cx) {
                Poll::Ready(result) => result?,
                Poll::Pending => {}
            }
        }
        if buf.is_empty() {
            return Poll::Ready(Ok(0));
        }
        let resources = this.resources.clone();
        loop {
            if this.buffer.bytes.len() == LOCAL_SPILL_BUFFER_CAPACITY {
                std::task::ready!(this.poll_reap_pending(cx))?;
                this.dispatch_buffer()?;
            }
            if this.buffer.bytes.is_empty() {
                if let Some(resources) = &resources {
                    if this.file.metrics.is_some() && buf.len() > LOCAL_SPILL_BUFFER_CAPACITY {
                        if this.prepared_write.is_none() {
                            match resources.prepare_io("write spill") {
                                Ok(permit) => this.prepared_write = Some(permit),
                                Err(_) if this.pending.is_some() => {
                                    std::task::ready!(this.poll_reap_pending(cx))?;
                                    continue;
                                }
                                Err(error) => return Poll::Ready(Err(io::Error::other(error))),
                            }
                        }
                        if let Ok(owner) = resources.reserve("spill write buffer", buf.len()) {
                            std::task::ready!(this.poll_reap_pending(cx))?;
                            let position =
                                this.position.checked_add(buf.len()).ok_or_else(|| {
                                    io::Error::other("spill writer position overflow")
                                })?;
                            let mut bytes = Vec::new();
                            bytes.try_reserve_exact(buf.len()).map_err(|error| {
                                io::Error::other(Error::execution(format!(
                                    "allocate spill write buffer of {} bytes: {error}",
                                    buf.len()
                                )))
                            })?;
                            let permit = this.prepared_write.take().ok_or_else(|| {
                                io::Error::other(
                                    "bounded spill write requires a dispatch reservation",
                                )
                            })?;
                            let job = Some(permit.start().map_err(io::Error::other)?);
                            bytes.extend_from_slice(buf);
                            let buffer = SpillWriteBuffer {
                                bytes,
                                _capacity_owner: Some(owner),
                            };
                            this.spawn_write(buffer, job);
                            this.position = position;
                            return Poll::Ready(Ok(buf.len()));
                        }
                    }
                } else if buf.len() >= LOCAL_SPILL_BUFFER_CAPACITY {
                    std::task::ready!(this.poll_reap_pending(cx))?;
                    let position = this
                        .position
                        .checked_add(buf.len())
                        .ok_or_else(|| io::Error::other("spill writer position overflow"))?;
                    let buffer = if buf.len() <= this.spare_buffer.bytes.capacity() {
                        let mut buffer = std::mem::take(&mut this.spare_buffer);
                        buffer.bytes.extend_from_slice(buf);
                        buffer
                    } else {
                        SpillWriteBuffer {
                            bytes: buf.to_vec(),
                            _capacity_owner: None,
                        }
                    };
                    this.spawn_write(buffer, None);
                    this.position = position;
                    return Poll::Ready(Ok(buf.len()));
                }
            }

            if this.buffer.bytes.is_empty()
                && this.spare_buffer.bytes.capacity() > this.buffer.bytes.capacity()
            {
                std::mem::swap(&mut this.buffer, &mut this.spare_buffer);
            }
            let filled = this.buffer.bytes.len();
            let n = if let Some(resources) = &resources {
                match this.bounded_buffer_space(resources.as_ref(), buf.len()) {
                    Ok(0) => {
                        std::task::ready!(this.poll_reap_pending(cx))?;
                        this.dispatch_buffer()?;
                        continue;
                    }
                    Ok(n) => n,
                    Err(_) if filled == 0 && this.pending.is_some() => {
                        std::task::ready!(this.poll_reap_pending(cx))?;
                        continue;
                    }
                    Err(error) => return Poll::Ready(Err(io::Error::other(error))),
                }
            } else {
                let n = (LOCAL_SPILL_BUFFER_CAPACITY - filled).min(buf.len());
                let required = filled + n;
                if required > this.buffer.bytes.capacity() {
                    let target = required
                        .next_power_of_two()
                        .min(LOCAL_SPILL_BUFFER_CAPACITY);
                    this.buffer.bytes.reserve_exact(target - filled);
                }
                n
            };
            let position = this
                .position
                .checked_add(n)
                .ok_or_else(|| io::Error::other("spill writer position overflow"))?;
            this.buffer.bytes.extend_from_slice(&buf[..n]);
            if this.buffer.bytes.len() == LOCAL_SPILL_BUFFER_CAPACITY
                && this.pending.is_none()
                && let Err(error) = this.dispatch_buffer()
            {
                this.buffer.bytes.truncate(filled);
                return Poll::Ready(Err(error));
            }
            this.position = position;
            return Poll::Ready(Ok(n));
        }
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        std::task::ready!(self.poll_reap_pending(cx))?;
        if !self.buffer.bytes.is_empty() {
            self.dispatch_buffer()?;
            // Register the waker on the new task before returning, and keep
            // the handle if this future is cancelled so a retry only awaits
            // the same write without duplicating it.
            std::task::ready!(self.poll_reap_pending(cx))?;
        }
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        std::task::ready!(self.as_mut().poll_flush(cx))?;
        if self.resources.is_some() {
            self.buffer = SpillWriteBuffer::default();
            self.spare_buffer = SpillWriteBuffer::default();
            self.prepared_write = None;
        }
        Poll::Ready(Ok(()))
    }
}

#[async_trait]
impl Writer for LocalSpillWriter {
    async fn tell(&mut self) -> Result<usize> {
        Ok(self.position)
    }

    async fn shutdown(&mut self) -> Result<WriteResult> {
        tokio::io::AsyncWriteExt::shutdown(self).await?;
        Ok(WriteResult {
            size: self.position,
            e_tag: None,
        })
    }

    fn needs_batch_flush(&self) -> bool {
        false
    }
}

struct PendingCleanup {
    path: PathBuf,
    quota: Option<DiskQuota>,
    bytes: u64,
    metrics: Arc<SpillMetrics>,
    pending: bool,
}

struct ScopedSpillCleanup {
    file: PendingCleanup,
    // Keep directory teardown from racing the worker for the same file.
    _directory: Arc<SpillDirectory>,
    _owner: Box<dyn Send + Sync>,
}

impl LocalArtifact for ScopedSpillCleanup {
    fn path(&self) -> &std::path::Path {
        &self.file.path
    }

    fn cleanup_failed(&self, error: &io::Error) {
        self.file.cleanup_failed(error);
    }

    fn reclaimed(self: Box<Self>) {
        self.file.reclaimed();
    }
}

impl PendingCleanup {
    fn try_cleanup(&self) -> bool {
        if let Err(error) = remove_owned_file(&self.path) {
            self.cleanup_failed(&error);
            return false;
        }
        self.reclaimed();
        true
    }

    fn cleanup_failed(&self, error: &io::Error) {
        self.metrics.cleanup_failed();
        tracing::warn!(path = %self.path.display(), %error, "spill cleanup failed; retaining disk quota");
    }

    fn reclaimed(&self) {
        if let Some(quota) = &self.quota {
            quota.release(self.bytes);
        }
        self.metrics.reclaimed(self.bytes);
        if self.pending {
            self.metrics.dec_pending_cleanup_local();
        }
    }
}

struct SpillDirectory {
    path: PathBuf,
    directory: Option<tempfile::TempDir>,
    pending: Mutex<Vec<PendingCleanup>>,
}

impl SpillDirectory {
    fn path(&self) -> &std::path::Path {
        &self.path
    }

    fn retry_cleanup(&self) {
        self.pending
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .retain(|cleanup| !cleanup.try_cleanup());
    }
}

impl Drop for SpillDirectory {
    fn drop(&mut self) {
        if let Some(directory) = self.directory.take() {
            let path = directory.path().to_owned();
            match directory.close() {
                Ok(()) => {
                    for cleanup in self
                        .pending
                        .get_mut()
                        .unwrap_or_else(|err| err.into_inner())
                        .drain(..)
                    {
                        cleanup.reclaimed();
                    }
                }
                Err(err) => {
                    let pending = self
                        .pending
                        .get_mut()
                        .unwrap_or_else(|err| err.into_inner());
                    for cleanup in pending.drain(..) {
                        cleanup.metrics.cleanup_failed();
                    }
                    tracing::warn!(path = %path.display(), error = %err, "spill directory cleanup failed")
                }
            }
        }
    }
}

struct SpillBacking {
    fs_path: PathBuf,
    quota: Option<DiskQuota>,
    accepted: AtomicU64,
    finished: AtomicBool,
    directory: Arc<SpillDirectory>,
    metrics: Arc<SpillMetrics>,
    resources: Option<Arc<dyn SpillResources>>,
    cleanup_owner: Option<SpillCleanupOwner>,
}

impl std::fmt::Debug for SpillBacking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpillBacking")
            .field("path", &self.fs_path)
            .finish_non_exhaustive()
    }
}

struct SpillCleanupOwner {
    worker: Arc<LocalCleanupWorker>,
    reservation: Box<dyn Send + Sync>,
}

impl Drop for SpillBacking {
    fn drop(&mut self) {
        let mut cleanup = PendingCleanup {
            path: self.fs_path.clone(),
            quota: self.quota.clone(),
            bytes: self.accepted.load(Ordering::Relaxed),
            metrics: self.metrics.clone(),
            pending: false,
        };
        if !cleanup.try_cleanup() {
            cleanup.pending = true;
            self.metrics.inc_pending_cleanup_local();
            if let Some(owner) = self.cleanup_owner.take() {
                owner.worker.retry(Box::new(ScopedSpillCleanup {
                    file: cleanup,
                    _directory: self.directory.clone(),
                    _owner: owner.reservation,
                }));
            } else {
                self.directory
                    .pending
                    .lock()
                    .unwrap_or_else(|err| err.into_inner())
                    .push(cleanup);
            }
        }
    }
}

struct LocalSpill {
    os_path: Path,
    backing: Arc<SpillBacking>,
}

impl LocalSpill {
    async fn open_spill_reader(
        &self,
        #[allow(unused_variables)] disable_nowait: bool,
    ) -> Result<SpillReader> {
        if !self.backing.finished.load(Ordering::Relaxed) {
            return Err(Error::invalid_input(
                "spill reader requested before the writer was shut down",
            ));
        }
        let job = self
            .backing
            .resources
            .as_ref()
            .map(|resources| resources.start_io("open spill"))
            .transpose()?;
        let backing = self.backing.clone();
        let path = self.os_path.clone();
        // The blocking task owns the backing even if opening is cancelled.
        tokio::task::spawn_blocking(move || {
            let _job = job;
            let file = File::open(&backing.fs_path)?;
            let size = file.metadata()?.len();
            Ok::<_, Error>(SpillReader {
                file: Arc::new(SpillReadFile {
                    file: Arc::new(file),
                    _backing: backing,
                    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
                    nowait_unsupported: AtomicBool::new(disable_nowait),
                }),
                path,
                size,
            })
        })
        .await?
    }
}

#[async_trait]
impl Spill for LocalSpill {
    async fn reader(&self) -> Result<Box<dyn Reader>> {
        self.open_spill_reader(false)
            .await
            .map(|reader| Box::new(reader) as Box<dyn Reader>)
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
const _: () = assert!(std::mem::size_of::<libc::off_t>() == 8);

/// Fills `buf` with `len` bytes read from `file` at `offset` without exposing
/// uninitialized memory as a slice. The buffer length is only extended after
/// every byte has been written by `pread`.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn read_exact_at_uninit(
    file: &File,
    offset: u64,
    len: usize,
    buf: &mut BytesMut,
) -> io::Result<()> {
    debug_assert!(buf.is_empty() && buf.capacity() >= len);
    if len == 0 {
        return Ok(());
    }
    let mut filled = 0usize;
    while filled < len {
        let position = offset
            .checked_add(filled as u64)
            .and_then(|position| libc::off_t::try_from(position).ok())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "spill read offset overflow")
            })?;
        let remaining = len - filled;
        let dst = buf.spare_capacity_mut()[filled..len]
            .as_mut_ptr()
            .cast::<libc::c_void>();
        // SAFETY: `file` stays open for the call, `dst` points into the
        // buffer's spare capacity for at least `remaining` bytes, and the
        // buffer length stays 0 until the whole range is initialized.
        let read = unsafe { libc::pread(file.as_raw_fd(), dst, remaining, position) };
        if read < 0 {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(error);
        }
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "failed to fill whole buffer: read {filled} of {len} bytes at offset {offset}"
                ),
            ));
        }
        filled += read as usize;
    }
    debug_assert_eq!(filled, len);
    // SAFETY: `filled == len`, and every byte in `0..len` was initialized by
    // `pread` into the buffer's spare capacity.
    unsafe { buf.set_len(len) };
    Ok(())
}

#[derive(Debug)]
struct SpillReadFile {
    // Close the OS file before releasing its backing (required on Windows).
    file: Arc<File>,
    _backing: Arc<SpillBacking>,
    /// Set once the kernel or filesystem rejects `RWF_NOWAIT`, so later reads
    /// skip the probe and go straight to the blocking path.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    nowait_unsupported: AtomicBool,
}

struct ReservedSpillRead {
    bytes: Bytes,
    _reservation: Box<dyn Send + Sync>,
}

impl AsRef<[u8]> for ReservedSpillRead {
    fn as_ref(&self) -> &[u8] {
        self.bytes.as_ref()
    }
}

fn retain_read_reservation(bytes: Bytes, reservation: Option<Box<dyn Send + Sync>>) -> Bytes {
    match reservation {
        Some(reservation) => Bytes::from_owner(ReservedSpillRead {
            bytes,
            _reservation: reservation,
        }),
        None => bytes,
    }
}

impl SpillReadFile {
    fn reserve_read(&self, len: usize) -> StorageResult<Option<Box<dyn Send + Sync>>> {
        self._backing
            .resources
            .as_ref()
            .map(|resources| {
                // Bytes retains a separate owner even after the read future
                // completes and a caller keeps only a slice.
                let bytes = len
                    .checked_add(256)
                    .ok_or_else(|| Error::invalid_input("spill read allowance overflow"))?;
                resources.reserve("spill read buffer", bytes)
            })
            .transpose()
            .map_err(Into::into)
    }

    fn record_read_time(&self, elapsed: Duration) {
        self._backing
            .metrics
            .record_read_time_local(elapsed.as_nanos() as u64);
        #[cfg(feature = "metrics")]
        metrics::histogram!("lance_spill_io_duration_seconds", "operation" => "read")
            .record(elapsed.as_secs_f64());
    }

    fn record_read_bytes(&self, len: usize) {
        // Failed reads never get here, so this counts transferred bytes only.
        self._backing.metrics.record_bytes_read_local(len as u64);
        #[cfg(feature = "metrics")]
        metrics::counter!("lance_spill_read_bytes_total").increment(len as u64);
    }

    fn read_range(
        self: Arc<Self>,
        range: Range<u64>,
        #[allow(unused_variables)] probe_cache: bool,
    ) -> BoxFuture<'static, StorageResult<Bytes>> {
        Box::pin(async move {
            let len = buffer_length(&range)?;
            let reservation = self.reserve_read(len)?;
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            if probe_cache && len <= MAX_INLINE_NOWAIT_BYTES {
                let start = Instant::now();
                if let Some(bytes) = crate::local::read_cached(
                    &self.file,
                    range.start,
                    len,
                    &self.nowait_unsupported,
                ) {
                    self.record_read_time(start.elapsed());
                    self.record_read_bytes(bytes.len());
                    return Ok(retain_read_reservation(bytes, reservation));
                }
            }
            let job = self
                ._backing
                .resources
                .as_ref()
                .map(|resources| resources.start_io("read spill"))
                .transpose()?;
            crate::local::join_local_io(tokio::task::spawn_blocking(move || {
                let (_job, input, reservation) = (job, self, reservation);
                // Keep both the file and quota in the blocking closure, whose
                // lifetime can exceed the future awaiting its result.
                #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
                {
                    let mut buf = BytesMut::with_capacity(len);
                    let start = Instant::now();
                    let result = read_exact_at_uninit(&input.file, range.start, len, &mut buf);
                    let elapsed = start.elapsed();
                    input.record_read_time(elapsed);
                    result?;
                    input.record_read_bytes(len);
                    Ok(retain_read_reservation(buf.freeze(), reservation))
                }
                #[cfg(all(unix, not(all(target_os = "linux", target_pointer_width = "64"))))]
                {
                    let mut bytes = vec![0; len];
                    let start = Instant::now();
                    let result = input.file.read_exact_at(&mut bytes, range.start);
                    let elapsed = start.elapsed();
                    input.record_read_time(elapsed);
                    result?;
                    input.record_read_bytes(len);
                    Ok(retain_read_reservation(Bytes::from(bytes), reservation))
                }
                #[cfg(windows)]
                {
                    let mut bytes = vec![0; len];
                    let start = Instant::now();
                    let result =
                        crate::local::read_exact_at(input.file.clone(), &mut bytes, range.start);
                    let elapsed = start.elapsed();
                    input.record_read_time(elapsed);
                    result?;
                    input.record_read_bytes(len);
                    Ok(retain_read_reservation(Bytes::from(bytes), reservation))
                }
            }))
            .await
        })
    }

    fn stream(self: Arc<Self>, range: Range<u64>, chunk_size: usize) -> ByteStream {
        futures::stream::try_unfold((self, range), move |(file, range)| async move {
            if range.is_empty() {
                return Ok(None);
            }
            let end = range.start.saturating_add(chunk_size as u64).min(range.end);
            let bytes = file.clone().read_range(range.start..end, true).await?;
            Ok(Some((bytes, (file, end..range.end))))
        })
        .boxed()
    }
}

#[derive(Debug)]
struct SpillReader {
    file: Arc<SpillReadFile>,
    path: Path,
    size: u64,
}

impl DeepSizeOf for SpillReader {
    fn deep_size_of_children(&self, context: &mut DeepSizeContext) -> usize {
        // File and quota ownership do not include the file's on-disk contents.
        self.path.as_ref().deep_size_of_children(context)
    }
}

impl Reader for SpillReader {
    fn path(&self) -> &Path {
        &self.path
    }

    fn block_size(&self) -> usize {
        4 * 1024
    }

    fn io_parallelism(&self) -> usize {
        crate::storage::DEFAULT_LOCAL_IO_PARALLELISM
    }

    fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
        Box::pin(async move { checked_usize(self.size) })
    }

    fn size_u64(&self) -> BoxFuture<'_, StorageResult<u64>> {
        Box::pin(async move { Ok(self.size) })
    }

    fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
        self.get_range_u64(range.start as u64..range.end as u64)
    }

    fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, StorageResult<Bytes>> {
        self.file.clone().read_range(range, true)
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn try_get_range_sync(&self, range: Range<u64>) -> Option<StorageResult<Bytes>> {
        let len = match buffer_length(&range) {
            Ok(len) => len,
            Err(err) => return Some(Err(err)),
        };
        if len > MAX_INLINE_NOWAIT_BYTES {
            return None;
        }
        let reservation = match self.file.reserve_read(len) {
            Ok(reservation) => reservation,
            Err(error) => return Some(Err(error)),
        };
        let start = Instant::now();
        let bytes = crate::local::read_cached(
            &self.file.file,
            range.start,
            len,
            &self.file.nowait_unsupported,
        )?;
        self.file.record_read_time(start.elapsed());
        self.file.record_read_bytes(bytes.len());
        Some(Ok(retain_read_reservation(bytes, reservation)))
    }

    fn get_range_after_sync_miss_u64(
        &self,
        range: Range<u64>,
    ) -> BoxFuture<'static, StorageResult<Bytes>> {
        self.file.clone().read_range(range, false)
    }

    fn get_range_with_stats_after_sync_miss_u64(
        &self,
        range: Range<u64>,
        _stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, StorageResult<Bytes>> {
        self.file.clone().read_range(range, false)
    }

    fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
        self.get_range_u64(0..self.size)
    }

    fn get_stream(&self) -> BoxFuture<'_, StorageResult<ByteStream>> {
        self.get_range_stream_u64(0..self.size)
    }

    fn get_range_stream(&self, range: Range<usize>) -> BoxFuture<'_, StorageResult<ByteStream>> {
        self.get_range_stream_u64(range.start as u64..range.end as u64)
    }

    fn get_range_stream_u64(&self, range: Range<u64>) -> BoxFuture<'_, StorageResult<ByteStream>> {
        Box::pin(async move {
            range_length(&range)?;
            Ok(self
                .file
                .clone()
                .stream(range, self.block_size().max(8 * 1024)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    use crate::scheduler::{ScanScheduler, SchedulerConfig, SubmittedRequest};
    use crate::storage::Storage;
    #[cfg(feature = "metrics")]
    use metrics_util::debugging::{DebugValue, DebuggingRecorder};
    use rstest::rstest;
    use tokio::io::AsyncWriteExt;

    #[cfg(feature = "metrics")]
    #[rstest]
    #[case::on_reclaim(false)]
    #[case::on_describe(true)]
    #[test]
    fn test_late_recorder_spill_gauges(#[case] describe: bool) {
        // Isolate process-wide accounting and recorder installation from other tests.
        if std::env::var_os("LANCE_LATE_SPILL_RECORDER_CHILD").is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env("LANCE_LATE_SPILL_RECORDER_CHILD", "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let first = LocalSpillStore::new().unwrap();
                let second = LocalSpillStore::with_cap(16).unwrap();
                let (writer, first_spill) = first.new_spill().await.unwrap();
                finish_writer(writer, b"hello").await.unwrap();
                let (writer, second_spill) = second.new_spill().await.unwrap();
                finish_writer(writer, b"abc").await.unwrap();

                let recorder = DebuggingRecorder::new();
                let snapshotter = recorder.snapshotter();
                assert!(metrics::set_global_recorder(recorder).is_ok());
                let assert_gauges = |bytes: u64, files: u64| {
                    let recorded = snapshotter.snapshot().into_vec();
                    for (name, expected) in [
                        ("lance_spill_charged_bytes", bytes),
                        ("lance_spill_live_files", files),
                    ] {
                        let value = recorded.iter().find_map(|(key, _, _, value)| {
                            if key.key().name() != name {
                                return None;
                            }
                            assert!(key.key().labels().next().is_none());
                            match value {
                                DebugValue::Gauge(value) => Some(value.0),
                                _ => None,
                            }
                        });
                        assert_eq!(value, Some(expected as f64), "{name}");
                    }
                };
                if describe {
                    describe_metrics();
                    assert_gauges(8, 2);
                }
                drop(first_spill);
                assert_eq!(first.metrics().snapshot().charged_bytes, 0);
                assert_gauges(3, 1);

                let scoped = second.scope();
                let (writer, scoped_spill) = scoped.new_spill().await.unwrap();
                finish_writer(writer, b"another").await.unwrap();
                assert_eq!(second.metrics().snapshot().charged_bytes, 3);
                assert_eq!(scoped.metrics().snapshot().charged_bytes, 7);
                assert_gauges(10, 2);
                drop(second_spill);
                assert_gauges(7, 1);
                drop(scoped_spill);
                assert_eq!(scoped.metrics().snapshot().charged_bytes, 0);
                assert_eq!(scoped.metrics().snapshot().live_files, 0);
                assert_gauges(0, 0);
            });
    }

    #[rstest]
    #[case::uncapped(None)]
    #[case::capped(Some(100))]
    #[tokio::test]
    async fn test_scoped_spill_usage(
        #[case] cap: Option<u64>,
        #[values(false, true)] has_parent_dir: bool,
    ) {
        let parent_dir = tempfile::tempdir().unwrap();
        let store = match cap {
            Some(cap) => LocalSpillStore::with_cap(cap).unwrap(),
            None => LocalSpillStore::new().unwrap(),
        };
        let store = if has_parent_dir {
            store.with_parent_dir(parent_dir.path())
        } else {
            store
        };
        let first = store.scope();
        let second = store.scope();
        let metrics = first.metrics();
        assert_eq!(metrics.snapshot(), SpillUsage::default());
        let (writer, spill) = first.new_spill().await.unwrap();
        let directory = first.ensure_temp_dir().unwrap();
        if has_parent_dir {
            assert_eq!(
                directory.path().parent(),
                Some(parent_dir.path().canonicalize().unwrap().as_path())
            );
        }
        finish_writer(writer, b"hello").await.unwrap();
        let (other_writer, other_spill) = second.new_spill().await.unwrap();
        assert!(Arc::ptr_eq(&directory, &second.ensure_temp_dir().unwrap()));
        finish_writer(other_writer, b"other operation")
            .await
            .unwrap();
        let reader = spill.reader().await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"hello");
        assert_eq!(reader.get_range_u64(1..4).await.unwrap().as_ref(), b"ell");
        let usage = metrics.snapshot();
        assert_eq!(usage.accepted_bytes, 5);
        assert_eq!(usage.bytes_written, 5);
        assert_eq!(usage.bytes_read, 8);
        assert_eq!(usage.charged_bytes, 5);
        assert_eq!(usage.peak_charged_bytes, 5);
        assert_eq!(usage.files_created, 1);
        assert_eq!(usage.live_files, 1);
        assert_eq!(second.metrics().snapshot().bytes_written, 15);
        assert_eq!(store.metrics().snapshot(), SpillUsage::default());
        drop(first);
        drop(spill);
        assert_eq!(metrics.snapshot().charged_bytes, 5);
        drop(reader);
        assert_eq!(metrics.snapshot().charged_bytes, 0);
        assert_eq!(metrics.snapshot().live_files, 0);
        assert_eq!(metrics.snapshot().bytes_written, 5);
        drop(other_spill);
        assert_eq!(second.metrics().snapshot().charged_bytes, 0);
    }

    /// Write `data` to a fresh writer and shut it down.
    async fn finish_writer(mut writer: Box<dyn Writer>, data: &[u8]) -> Result<()> {
        writer.write_all(data).await?;
        Writer::shutdown(writer.as_mut()).await?;
        Ok(())
    }

    #[test]
    fn test_disk_quota_reserve_release() {
        let quota = DiskQuota::new(100);
        quota.try_reserve(60).unwrap();
        assert!(quota.try_reserve(60).is_err());
        quota.release(60);
        quota.try_reserve(60).unwrap();
        // Reserving exactly up to the cap succeeds; one byte past it fails.
        quota.try_reserve(40).unwrap();
        assert!(quota.try_reserve(1).is_err());
    }

    #[tokio::test]
    async fn test_write_then_read() {
        let store = LocalSpillStore::new().unwrap();
        let (writer, spill) = store.new_spill().await.unwrap();

        let data = b"hello spill world";
        finish_writer(writer, data).await.unwrap();

        let reader = spill.reader().await.unwrap();
        let read_back = reader.get_all().await.unwrap();
        assert_eq!(read_back.as_ref(), data);
    }

    #[rstest]
    #[case::uncapped(false)]
    #[case::capped(true)]
    #[tokio::test]
    async fn test_reader_requires_finished_writer(#[case] is_capped: bool) {
        let store = if is_capped {
            LocalSpillStore::with_cap(100).unwrap()
        } else {
            LocalSpillStore::new().unwrap()
        };
        let (mut writer, spill) = store.new_spill().await.unwrap();
        writer.write_all(b"partial").await.unwrap();

        // Reading before the writer is shut down is rejected.
        let Err(err) = spill.reader().await else {
            panic!("reader before shutdown should be rejected");
        };
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );

        // After shutdown the reader sees the bytes.
        Writer::shutdown(writer.as_mut()).await.unwrap();
        let err = writer.write_all(b"suffix").await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert_eq!(err.to_string(), "spill write requested after shutdown");
        assert_eq!(writer.tell().await.unwrap(), 7);
        if let Some(quota) = &store.quota {
            assert_eq!(quota.used.load(Ordering::Relaxed), 7);
        }

        let reader = spill.reader().await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"partial");
    }

    #[rstest]
    #[case::uncapped(false)]
    #[case::capped(true)]
    #[tokio::test]
    async fn test_reader_ready_after_async_shutdown(#[case] is_capped: bool) {
        // Shutting down through the `AsyncWrite` surface (not the `Writer`
        // trait) must also mark the spill readable — covers poll_shutdown's
        // flag set, the path the `Writer::shutdown` tests don't reach.
        let store = if is_capped {
            LocalSpillStore::with_cap(100).unwrap()
        } else {
            LocalSpillStore::new().unwrap()
        };
        let (mut writer, spill) = store.new_spill().await.unwrap();
        writer.write_all(b"async").await.unwrap();
        AsyncWriteExt::shutdown(&mut writer).await.unwrap();
        let err = writer.write_all(b"suffix").await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert_eq!(err.to_string(), "spill write requested after shutdown");
        assert_eq!(writer.tell().await.unwrap(), 5);
        if let Some(quota) = &store.quota {
            assert_eq!(quota.used.load(Ordering::Relaxed), 5);
        }

        let reader = spill.reader().await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"async");
    }

    #[tokio::test]
    async fn test_empty_spill() {
        // A spill written with no bytes round-trips empty, and the capped path
        // handles the zero-byte reserve/stat without error.
        let store = LocalSpillStore::with_cap(100).unwrap();
        let (writer, spill) = store.new_spill().await.unwrap();
        finish_writer(writer, b"").await.unwrap();

        let reader = spill.reader().await.unwrap();
        assert!(reader.get_all().await.unwrap().is_empty());
    }

    #[test]
    fn test_new_does_not_create_temp_dir() {
        // Session construction must not touch the filesystem; Windows CI panics
        // when thousands of tests each eagerly create a `%TEMP%` subdirectory.
        let store = LocalSpillStore::new().unwrap();
        assert!(
            store.temp_dir.lock().unwrap().is_none(),
            "temp directory should be created lazily on first spill"
        );
        assert!(
            LocalSpillStore::default()
                .temp_dir
                .lock()
                .unwrap()
                .is_none(),
            "Default should also defer temp directory creation"
        );
    }

    #[test]
    fn test_cancelled_first_spill_initializes_in_blocking_job() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        let root = tempfile::tempdir().unwrap();
        let parent = root.path().join("spill-parent");
        let store = LocalSpillStore::with_cap(8)
            .unwrap()
            .with_parent_dir(&parent);
        let scope = store.scope();
        runtime.block_on(async {
            let (release, wait) = std::sync::mpsc::channel();
            let (started, ready) = tokio::sync::oneshot::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                let _ = wait.recv();
            });
            ready.await.unwrap();

            let mut create = scope.new_spill();
            assert!(futures::poll!(&mut create).is_pending());
            drop(create);
            assert!(!parent.exists(), "filesystem work ran on the async caller");
            release.send(()).unwrap();
            blocker.await.unwrap();

            let (writer, spill) = store.new_spill().await.unwrap();
            let directory = store.ensure_temp_dir().unwrap().path().to_owned();
            assert_eq!(scope.ensure_temp_dir().unwrap().path(), directory);
            assert_eq!(scope.metrics().snapshot().live_files, 0);
            assert_eq!(scope.metrics().snapshot().files_created, 1);
            assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 1);
            finish_writer(writer, b"retained").await.unwrap();
            let reader = spill.reader().await.unwrap();
            assert_eq!(reader.get_all().await.unwrap().as_ref(), b"retained");
            drop((reader, spill, scope, store));
            assert!(!directory.exists());
            assert!(parent.is_dir());
        });
    }

    #[tokio::test]
    async fn test_raii_cleanup() {
        let store = LocalSpillStore::new().unwrap();
        let (writer, spill) = store.new_spill().await.unwrap();
        finish_writer(writer, b"some bytes").await.unwrap();

        // The first spill gets a deterministic name under the store's temp dir.
        let path = store
            .temp_dir
            .lock()
            .unwrap()
            .as_ref()
            .expect("new_spill creates the temp dir")
            .path()
            .join("spill_000000.bin");
        assert!(path.exists());
        drop(spill);
        assert!(!path.exists(), "spill file should be deleted on drop");
    }

    #[rstest]
    #[case::uncapped(false, false)]
    #[case::capped(true, false)]
    #[case::parent_removed(false, true)]
    #[tokio::test]
    async fn test_new_spill_recreates_missing_directory(
        #[case] is_capped: bool,
        #[case] is_parent_removed: bool,
    ) {
        let root = tempfile::tempdir().unwrap();
        let parent_dir = root.path().join("lance");
        let store = if is_capped {
            LocalSpillStore::with_cap(100).unwrap()
        } else {
            LocalSpillStore::new().unwrap()
        };
        let store = if is_parent_removed {
            store.with_parent_dir(&parent_dir)
        } else {
            store
        };
        let (writer, spill) = store.new_spill().await.unwrap();
        finish_writer(writer, b"initial").await.unwrap();
        drop(spill);
        let directory = store.ensure_temp_dir().unwrap().path().to_owned();
        let removed = if is_parent_removed {
            &parent_dir
        } else {
            &directory
        };
        std::fs::remove_dir_all(removed).unwrap();
        assert!(!directory.exists());

        let (writer, spill) = store.new_spill().await.unwrap();
        assert_eq!(store.ensure_temp_dir().unwrap().path(), directory);
        assert!(directory.is_dir());
        #[cfg(unix)]
        assert_eq!(
            std::fs::metadata(&directory).unwrap().permissions().mode() & 0o777,
            0o700
        );
        #[cfg(unix)]
        if is_parent_removed {
            assert_eq!(
                std::fs::metadata(&parent_dir).unwrap().permissions().mode() & 0o777,
                0o700
            );
        }
        finish_writer(writer, b"recovered").await.unwrap();
        let reader = spill.reader().await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"recovered");
        let path = directory.join("spill_000001.bin");
        assert!(path.exists());
        drop(reader);
        drop(spill);
        assert!(!path.exists());
        if let Some(quota) = &store.quota {
            assert_eq!(quota.used.load(Ordering::Relaxed), 0);
        }
    }

    #[rstest]
    #[case::directory_creation(true, "failed to create spill directory")]
    #[case::file_creation(false, "failed to create spill file")]
    #[tokio::test]
    async fn test_new_spill_error_includes_path(
        #[case] is_directory_obstructed: bool,
        #[case] operation: &str,
    ) {
        let store = LocalSpillStore::with_cap(100).unwrap();
        let directory = store.ensure_temp_dir().unwrap().path().to_owned();
        let path = directory.join("spill_000000.bin");
        if is_directory_obstructed {
            std::fs::remove_dir(&directory).unwrap();
            std::fs::write(&directory, b"obstruction").unwrap();
        } else {
            std::fs::create_dir(&path).unwrap();
        }

        let Err(err) = store.new_spill().await else {
            panic!("spill allocation should fail for an obstructed path");
        };
        assert!(matches!(err, Error::IO { .. }), "expected IO, got {err:?}");
        let message = err.to_string();
        assert!(message.contains(operation), "{message}");
        assert!(message.contains(path.to_str().unwrap()), "{message}");
        assert_eq!(
            store.quota.as_ref().unwrap().used.load(Ordering::Relaxed),
            0
        );
        if is_directory_obstructed {
            assert!(message.contains(directory.to_str().unwrap()), "{message}");
            std::fs::remove_file(&directory).unwrap();
        } else {
            std::fs::remove_dir(&path).unwrap();
        }
    }

    #[tokio::test]
    async fn test_cap_exceeded() {
        let store = LocalSpillStore::with_cap(100).unwrap();
        let (writer, _spill) = store.new_spill().await.unwrap();
        let err = finish_writer(writer, &[0u8; 101]).await.unwrap_err();
        assert!(
            matches!(err, Error::DiskCapExceeded { cap_bytes: 100, .. }),
            "expected DiskCapExceeded, got {err:?}"
        );
    }

    #[tokio::test]
    async fn test_cap_shared_across_files() {
        let store = LocalSpillStore::with_cap(100).unwrap();
        let (writer_a, _spill_a) = store.new_spill().await.unwrap();
        let (writer_b, _spill_b) = store.new_spill().await.unwrap();

        finish_writer(writer_a, &[0u8; 60]).await.unwrap();
        // 60 already reserved by `a`; writing 60 more would reach 120 > 100.
        let err = finish_writer(writer_b, &[0u8; 60]).await.unwrap_err();
        assert!(
            matches!(err, Error::DiskCapExceeded { cap_bytes: 100, .. }),
            "expected DiskCapExceeded, got {err:?}"
        );
    }

    #[rstest]
    #[case::created(false)]
    #[case::existing(true)]
    #[tokio::test]
    async fn test_parent_dir_lifecycle(#[case] is_existing: bool) {
        let root = tempfile::tempdir().unwrap();
        let volume = root.path().join("volume");
        std::fs::create_dir(&volume).unwrap();
        // object_store rejects `..`, so the store must resolve it.
        let parent_dir = volume.join("..").join("lance");
        if is_existing {
            std::fs::create_dir(&parent_dir).unwrap();
            #[cfg(unix)]
            std::fs::set_permissions(&parent_dir, std::fs::Permissions::from_mode(0o750)).unwrap();
        }
        let store = LocalSpillStore::new().unwrap().with_parent_dir(&parent_dir);
        assert_eq!(
            parent_dir.exists(),
            is_existing,
            "the parent directory is created lazily"
        );

        let (writer, spill) = store.new_spill().await.unwrap();
        finish_writer(writer, &[7u8; 60]).await.unwrap();
        let directory = store.ensure_temp_dir().unwrap().path().to_owned();
        let parent_dir = std::fs::canonicalize(&parent_dir).unwrap();
        assert_eq!(directory.parent(), Some(parent_dir.as_path()));
        #[cfg(unix)]
        {
            let mode = |dir: &std::path::Path| {
                std::fs::metadata(dir).unwrap().permissions().mode() & 0o777
            };
            assert_eq!(mode(&directory), 0o700);
            assert_eq!(mode(&parent_dir), if is_existing { 0o750 } else { 0o700 });
        }

        let reader = spill.reader().await.unwrap();
        drop((spill, store));
        assert!(directory.is_dir(), "the reader keeps the directory alive");
        assert_eq!(reader.get_all().await.unwrap().as_ref(), &[7u8; 60]);

        drop(reader);
        assert!(
            !directory.exists(),
            "the last owner removes the scratch directory"
        );
        assert!(parent_dir.is_dir(), "cleanup keeps the parent directory");
    }

    #[rstest]
    #[case::first_spill(false)]
    #[case::after_cleanup(true)]
    #[tokio::test]
    async fn test_missing_parent_ancestor_error_includes_path(#[case] has_spilled: bool) {
        let root = tempfile::tempdir().unwrap();
        let volume = root.path().join("volume");
        let parent_dir = volume.join("lance");
        let store = LocalSpillStore::new().unwrap().with_parent_dir(&parent_dir);
        let failed_path = if has_spilled {
            std::fs::create_dir(&volume).unwrap();
            let (writer, spill) = store.new_spill().await.unwrap();
            finish_writer(writer, b"initial").await.unwrap();
            drop(spill);
            let directory = store.ensure_temp_dir().unwrap().path().to_owned();
            std::fs::remove_dir_all(&volume).unwrap();
            directory
        } else {
            parent_dir
        };

        let Err(err) = store.new_spill().await else {
            panic!("spill allocation should fail when a parent ancestor is missing");
        };
        assert!(matches!(err, Error::IO { .. }), "expected IO, got {err:?}");
        let message = err.to_string();
        assert!(
            message.contains("failed to create spill directory"),
            "{message}"
        );
        assert!(message.contains(failed_path.to_str().unwrap()), "{message}");
        assert!(!volume.exists(), "missing ancestors are not created");
    }

    #[tokio::test]
    async fn test_cap_freed_on_drop() {
        let store = LocalSpillStore::with_cap(100).unwrap();

        {
            let (writer, spill) = store.new_spill().await.unwrap();
            finish_writer(writer, &[0u8; 80]).await.unwrap();
            // `spill` drops at the end of this block, releasing its 80 bytes.
            drop(spill);
        }

        let (writer, _spill) = store.new_spill().await.unwrap();
        // Succeeds because the cap is no longer under pressure.
        finish_writer(writer, &[0u8; 80]).await.unwrap();
    }

    #[rstest]
    #[case::writer_first(true)]
    #[case::handle_first(false)]
    #[tokio::test]
    async fn test_aborted_writer_reclaims_quota(#[case] writer_first: bool) {
        let store = LocalSpillStore::with_cap(100).unwrap();
        let quota = store.quota.as_ref().unwrap();
        let (mut writer, spill) = store.new_spill().await.unwrap();
        writer.write_all(&[0; 80]).await.unwrap();
        writer.flush().await.unwrap();
        let error = writer.write_all(&[0; 21]).await.unwrap_err();
        assert!(matches!(
            Error::from(error),
            Error::DiskCapExceeded { cap_bytes: 100, .. }
        ));
        assert_eq!(quota.used.load(Ordering::Relaxed), 80);
        let usage = store.metrics().snapshot();
        assert_eq!(usage.accepted_bytes, 80);
        assert_eq!(usage.bytes_written, 80);
        assert_eq!(usage.charged_bytes, 80);
        assert_eq!(usage.peak_charged_bytes, 80);
        assert_eq!(usage.live_files, 1);
        assert_eq!(usage.quota_failures, 1);
        if writer_first {
            drop(writer);
            assert_eq!(quota.used.load(Ordering::Relaxed), 80);
            drop(spill);
        } else {
            drop(spill);
            assert_eq!(quota.used.load(Ordering::Relaxed), 80);
            // The spill handle cannot delete a file while its writer is alive.
            writer.write_all(&[0; 20]).await.unwrap();
            writer.flush().await.unwrap();
            drop(writer);
        }
        assert_eq!(quota.used.load(Ordering::Relaxed), 0);
        let usage = store.metrics().snapshot();
        assert_eq!(usage.charged_bytes, 0);
        assert_eq!(usage.live_files, 0);
        assert_eq!(usage.accepted_bytes, if writer_first { 80 } else { 100 });
        assert_eq!(usage.bytes_written, usage.accepted_bytes);
        assert_eq!(usage.peak_charged_bytes, usage.accepted_bytes);
        let (writer, spill) = store.new_spill().await.unwrap();
        finish_writer(writer, &[0; 100]).await.unwrap();
        drop(spill);
        assert_eq!(quota.used.load(Ordering::Relaxed), 0);
    }

    #[rstest]
    #[case::range_future(0)]
    #[case::stream(1)]
    #[case::range_stream(2)]
    #[tokio::test]
    async fn test_read_owners_retain_backing(#[case] kind: usize) {
        let store = LocalSpillStore::with_cap(100).unwrap();
        let quota = store.quota.as_ref().unwrap();
        let (writer, spill) = store.new_spill().await.unwrap();
        finish_writer(writer, b"retained").await.unwrap();
        let reader = spill.reader().await.unwrap();
        drop(spill);
        assert_eq!(quota.used.load(Ordering::Relaxed), 8);
        let mut stream = match kind {
            0 => futures::stream::once(reader.get_range_u64(0..8)).boxed(),
            1 => reader.get_stream().await.unwrap(),
            _ => reader.get_range_stream_u64(0..8).await.unwrap(),
        };
        drop(reader);
        assert_eq!(quota.used.load(Ordering::Relaxed), 8);
        assert_eq!(stream.next().await.unwrap().unwrap().as_ref(), b"retained");
        drop(stream);
        assert_eq!(quota.used.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn test_cancelled_read_reclaims_backing() {
        let store = LocalSpillStore::with_cap(100).unwrap();
        let (writer, spill) = store.new_spill().await.unwrap();
        finish_writer(writer, &[0; 100]).await.unwrap();
        let reader = spill.reader().await.unwrap();
        let read = reader.get_range_u64(0..100);
        drop(reader);
        drop(spill);
        assert_eq!(
            store.quota.as_ref().unwrap().used.load(Ordering::Relaxed),
            100
        );
        drop(read);
        assert_eq!(
            store.quota.as_ref().unwrap().used.load(Ordering::Relaxed),
            0
        );
        let (writer, _spill) = store.new_spill().await.unwrap();
        finish_writer(writer, &[0; 100]).await.unwrap();
    }

    #[rstest]
    #[case::range(false)]
    #[case::stream(true)]
    fn test_cancelled_queued_read_keeps_quota_until_io_finishes(#[case] is_stream: bool) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let store = LocalSpillStore::with_cap(100).unwrap();
            let (writer, spill) = store.new_spill_inner().await.unwrap();
            finish_writer(writer, &[0; 100]).await.unwrap();
            // Disable the RWF_NOWAIT probe so this freshly written, page-cache
            // hot file deterministically queues on the blocked worker.
            let reader: Box<dyn Reader> = Box::new(spill.open_spill_reader(true).await.unwrap());
            let (release, wait) = std::sync::mpsc::channel();
            let (started, ready) = tokio::sync::oneshot::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                wait.recv().unwrap();
            });
            ready.await.unwrap();
            let mut stream = if is_stream {
                reader.get_range_stream_u64(0..100).await.unwrap()
            } else {
                futures::stream::once(reader.get_range_u64(0..100)).boxed()
            };
            let mut read = stream.next();
            // Polling queues the read behind the blocker, so cancellation is
            // deterministic and cannot race an already completed disk read.
            assert!(futures::poll!(&mut read).is_pending());
            drop(read);
            drop(stream);
            drop(reader);
            drop(spill);
            let quota = store.quota.as_ref().unwrap();
            assert_eq!(quota.used.load(Ordering::Relaxed), 100);
            assert_eq!(store.metrics().snapshot().charged_bytes, 100);
            assert_eq!(store.metrics().snapshot().bytes_read, 0);
            release.send(()).unwrap();
            blocker.await.unwrap();
            // The single blocking worker drains the read and its cleanup before
            // this job runs. Cleanup restores quota before updating metrics.
            tokio::task::spawn_blocking(|| {}).await.unwrap();
            assert_eq!(quota.used.load(Ordering::Relaxed), 0);
            assert_eq!(store.metrics().snapshot().bytes_read, 100);
            assert_eq!(store.metrics().snapshot().charged_bytes, 0);
            let (writer, _spill) = store.new_spill().await.unwrap();
            finish_writer(writer, &[0; 100]).await.unwrap();
        });
    }

    #[test]
    fn test_aborted_running_write_keeps_quota_until_io_finishes() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let store = LocalSpillStore::with_cap(100).unwrap();
            let (mut writer, spill) = store.new_spill().await.unwrap();
            let (release, wait) = std::sync::mpsc::channel();
            let (started, ready) = tokio::sync::oneshot::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                wait.recv().unwrap();
            });
            ready.await.unwrap();
            writer.write_all(&[0; 100]).await.unwrap();
            // Push the buffered write into the blocked worker before aborting
            // so the test exercises an in-flight local I/O task.
            let mut flush = Box::pin(writer.flush());
            assert!(matches!(futures::poll!(flush.as_mut()), Poll::Pending));
            drop(flush);
            drop(writer);
            drop(spill);
            let quota = store.quota.as_ref().unwrap();
            assert_eq!(quota.used.load(Ordering::Relaxed), 100);
            let pending = store.metrics().snapshot();
            assert_eq!(pending.accepted_bytes, 100);
            assert_eq!(pending.charged_bytes, 100);
            assert_eq!(pending.peak_charged_bytes, 100);
            assert_eq!(pending.bytes_written, 0);
            assert_eq!(pending.live_files, 1);
            release.send(()).unwrap();
            blocker.await.unwrap();
            // Wait for the queued write and its cleanup on the single worker.
            tokio::task::spawn_blocking(|| {}).await.unwrap();
            assert_eq!(quota.used.load(Ordering::Relaxed), 0);
            let reclaimed = store.metrics().snapshot();
            assert_eq!(reclaimed.charged_bytes, 0);
            assert_eq!(reclaimed.live_files, 0);
            assert_eq!(reclaimed.bytes_written, 100);
            let (writer, _spill) = store.new_spill().await.unwrap();
            finish_writer(writer, &[0; 100]).await.unwrap();
        });
    }

    #[test]
    fn test_failed_cleanup_retains_quota_until_retry() {
        let store = LocalSpillStore::with_cap(100).unwrap();
        let directory = store.ensure_temp_dir().unwrap();
        let path = directory.path().join("failed-cleanup");
        // A directory reliably fails remove_file even when tests run as root.
        std::fs::create_dir(&path).unwrap();
        let quota = store.quota.as_ref().unwrap();
        quota.try_reserve(100).unwrap();
        store.metrics.allocated();
        store.metrics.accept(100);
        drop(SpillBacking {
            fs_path: path.clone(),
            quota: Some(quota.clone()),
            accepted: AtomicU64::new(100),
            finished: AtomicBool::new(false),
            directory: directory.clone(),
            metrics: store.metrics.clone(),
            resources: None,
            cleanup_owner: None,
        });
        assert_eq!(quota.used.load(Ordering::Relaxed), 100);
        assert_eq!(store.metrics.snapshot().charged_bytes, 100);
        assert_eq!(store.metrics.snapshot().cleanup_failures, 1);
        assert_eq!(directory.pending.lock().unwrap().len(), 1);
        std::fs::remove_dir(&path).unwrap();
        store.ensure_temp_dir().unwrap();
        assert_eq!(quota.used.load(Ordering::Relaxed), 0);
        assert_eq!(store.metrics.snapshot().charged_bytes, 0);
        assert_eq!(store.metrics.snapshot().live_files, 0);
        assert!(directory.pending.lock().unwrap().is_empty());
        quota.try_reserve(100).unwrap();
        quota.release(100);
    }

    #[test]
    fn test_disk_quota_overflow() {
        let quota = DiskQuota::new(u64::MAX);
        quota.try_reserve(u64::MAX).unwrap();
        let error = quota.try_reserve(1).unwrap_err();
        assert!(matches!(error, Error::DiskCapExceeded { .. }));
        assert_eq!(quota.used.load(Ordering::Relaxed), u64::MAX);
        quota.release(u64::MAX);
    }

    #[tokio::test]
    async fn test_custom_implementation() {
        // A custom store can satisfy the traits without a local file.
        struct MemStore;
        struct MemSpill;

        #[async_trait]
        impl Spill for MemSpill {
            async fn reader(&self) -> Result<Box<dyn Reader>> {
                Storage::memory()
                    .open(&Path::from("/mem"))
                    .await
                    .map_err(Into::into)
            }
        }

        #[async_trait]
        impl SpillStore for MemStore {
            async fn new_spill(&self) -> Result<(Box<dyn Writer>, Box<dyn Spill>)> {
                let writer = Storage::memory().create(&Path::from("/mem")).await?;
                Ok((writer, Box::new(MemSpill)))
            }
        }

        let store = MemStore;
        // Exercise the factory + trait objects; the in-memory store is a fresh
        // instance per call so we don't round-trip data here.
        let (_writer, _spill) = store.new_spill().await.unwrap();
    }

    /// A [`Writer`] whose `poll_write` accepts a fixed number of bytes per call,
    /// or fails, so we can drive the [`SpillWriter`] release arms that the local
    /// backend (which accepts every write in full) never hits.
    struct ControlledWriter {
        outcome: Poll<io::Result<usize>>,
    }

    impl AsyncWrite for ControlledWriter {
        fn poll_write(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<io::Result<usize>> {
            match &self.outcome {
                Poll::Ready(Ok(n)) => Poll::Ready(Ok((*n).min(buf.len()))),
                Poll::Ready(Err(e)) => Poll::Ready(Err(io::Error::new(e.kind(), e.to_string()))),
                Poll::Pending => Poll::Pending,
            }
        }
        fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
        fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    #[async_trait]
    impl Writer for ControlledWriter {
        async fn tell(&mut self) -> Result<usize> {
            Ok(0)
        }
        async fn shutdown(&mut self) -> Result<WriteResult> {
            Ok(WriteResult::default())
        }
    }

    #[rstest]
    #[case::partial(Poll::Ready(Ok(10)), 10)]
    #[case::error(Poll::Ready(Err(io::Error::other("boom"))), 0)]
    #[case::pending(Poll::Pending, 0)]
    #[tokio::test]
    async fn test_spill_writer_releases_unaccepted_bytes(
        #[case] outcome: Poll<io::Result<usize>>,
        #[case] accepted: u64,
    ) {
        let store = LocalSpillStore::with_cap(100).unwrap();
        let quota = store.quota.as_ref().unwrap().clone();
        store.metrics.allocated();
        let backing = Arc::new(SpillBacking {
            fs_path: store.ensure_temp_dir().unwrap().path().join("controlled"),
            quota: Some(quota.clone()),
            accepted: AtomicU64::new(0),
            finished: AtomicBool::new(false),
            directory: store.ensure_temp_dir().unwrap(),
            metrics: store.metrics.clone(),
            resources: None,
            cleanup_owner: None,
        });
        let mut writer = SpillWriter {
            inner: Box::new(ControlledWriter { outcome }),
            backing,
        };
        let buffer = [0; 40];
        let _result = futures::poll!(std::pin::pin!(writer.write(&buffer)));
        assert_eq!(quota.used.load(Ordering::Relaxed), accepted);
        assert_eq!(store.metrics.snapshot().accepted_bytes, accepted);
        assert_eq!(store.metrics.snapshot().charged_bytes, accepted);
        drop(writer);
        assert_eq!(quota.used.load(Ordering::Relaxed), 0);
        assert_eq!(store.metrics.snapshot().charged_bytes, 0);
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    fn test_hot_cache_sync_reads_bypass_blocking_pool() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let store = LocalSpillStore::new().unwrap();
            let (writer, spill) = store.new_spill_inner().await.unwrap();
            let data: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
            finish_writer(writer, &data).await.unwrap();
            let reader = Arc::new(spill.open_spill_reader(false).await.unwrap());

            // Warm the probe state and confirm RWF_NOWAIT is usable here.
            let probe = match reader.try_get_range_sync(0..16) {
                Some(Ok(bytes)) => bytes,
                Some(Err(err)) => panic!("warm page-cache read failed: {err}"),
                None => {
                    assert!(
                        reader.file.nowait_unsupported.load(Ordering::Relaxed),
                        "a cache-path miss must only happen when RWF_NOWAIT is unsupported"
                    );
                    return;
                }
            };
            assert_eq!(probe.as_ref(), &data[..16]);
            // A read extending past EOF is a cache-path miss, not a partial hit.
            let past_eof_start = data.len() as u64 - 50;
            assert!(
                reader
                    .try_get_range_sync(past_eof_start..past_eof_start + 100)
                    .is_none()
            );

            let before = store.metrics().snapshot();
            let (release, wait) = std::sync::mpsc::channel();
            let (started, ready) = tokio::sync::oneshot::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                wait.recv().unwrap();
            });
            ready.await.unwrap();

            let result = tokio::time::timeout(Duration::from_secs(5), async {
                let sync = reader.try_get_range_sync(100..220).unwrap().unwrap();
                assert_eq!(sync.as_ref(), &data[100..220]);
                assert!(
                    reader
                        .try_get_range_sync(10..10)
                        .unwrap()
                        .unwrap()
                        .is_empty()
                );

                let range = reader.get_range_u64(1000..1500).await.unwrap();
                assert_eq!(range.as_ref(), &data[1000..1500]);
                assert!(reader.get_range_u64(50..50).await.unwrap().is_empty());

                let all = reader.get_all().await.unwrap();
                assert_eq!(all.as_ref(), data.as_slice());

                let mut stream = reader.get_stream().await.unwrap();
                let mut streamed = Vec::new();
                while let Some(chunk) = stream.next().await {
                    streamed.extend_from_slice(chunk.unwrap().as_ref());
                }
                assert_eq!(streamed, data);

                let scheduler = ScanScheduler::new(
                    Arc::new(Storage::memory()),
                    SchedulerConfig::default_for_testing(),
                );
                let dyn_reader: Arc<dyn Reader> = reader.clone();
                let file = scheduler.open_reader(dyn_reader);
                match file.submit_request_or_sync(vec![10..110], 0) {
                    SubmittedRequest::Ready(Ok(bufs), reservation) => {
                        assert_eq!(bufs.len(), 1);
                        assert_eq!(bufs[0].as_ref(), &data[10..110]);
                        drop(reservation);
                    }
                    SubmittedRequest::Ready(Err(err), _) => {
                        panic!("synchronous scheduler read failed: {err}")
                    }
                    SubmittedRequest::Pending(_) => {
                        panic!("scheduler read unexpectedly fell back to async I/O")
                    }
                }
            })
            .await;

            release.send(()).unwrap();
            blocker.await.unwrap();
            result.expect("sync fast path must not wait for the blocking pool");

            let after = store.metrics().snapshot();
            let expected_bytes = 120 + 500 + data.len() as u64 + data.len() as u64 + 100;
            assert_eq!(after.bytes_read - before.bytes_read, expected_bytes);
            assert!(after.read_duration > before.read_duration);
        });
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    fn test_reads_above_inline_nowait_limit_use_blocking_pool() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let store = LocalSpillStore::new().unwrap();
            let (writer, spill) = store.new_spill_inner().await.unwrap();
            let len = MAX_INLINE_NOWAIT_BYTES + 1;
            let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            finish_writer(writer, &data).await.unwrap();
            let reader = Arc::new(spill.open_spill_reader(false).await.unwrap());

            // A range exactly at the cap is still eligible for the inline probe.
            let cap = MAX_INLINE_NOWAIT_BYTES;
            match reader.try_get_range_sync(0..cap as u64) {
                Some(Ok(at_cap)) => assert_eq!(at_cap.as_ref(), &data[..cap]),
                Some(Err(err)) => panic!("range at the inline cap failed: {err}"),
                None => assert!(
                    reader.file.nowait_unsupported.load(Ordering::Relaxed),
                    "a cache-path miss must only happen when RWF_NOWAIT is unsupported"
                ),
            }

            let before = store.metrics().snapshot();
            assert!(reader.try_get_range_sync(0..len as u64).is_none());
            let after_miss = store.metrics().snapshot();
            assert_eq!(after_miss.bytes_read, before.bytes_read);
            assert_eq!(after_miss.read_duration, before.read_duration);

            let (release, wait) = std::sync::mpsc::channel();
            let (started, ready) = tokio::sync::oneshot::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                wait.recv().unwrap();
            });
            ready.await.unwrap();

            let mut read = reader.get_range_u64(0..len as u64);
            let first_poll = futures::poll!(read.as_mut());
            release.send(()).unwrap();
            blocker.await.unwrap();
            assert!(
                first_poll.is_pending(),
                "reads above the inline cap must be dispatched to the blocking pool"
            );

            let bytes = tokio::time::timeout(Duration::from_secs(5), read)
                .await
                .expect("blocking fallback should complete after the blocker releases")
                .unwrap();
            assert_eq!(bytes.as_ref(), data.as_slice());
            let after = store.metrics().snapshot();
            assert_eq!(after.bytes_read - after_miss.bytes_read, len as u64);
            assert!(after.read_duration > after_miss.read_duration);
        });
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[tokio::test]
    async fn test_spill_fallback_metrics_and_edges() {
        let store = LocalSpillStore::new().unwrap();
        let (writer, spill) = store.new_spill_inner().await.unwrap();
        let data: Vec<u8> = (0..100u32).map(|i| (i % 251) as u8).collect();
        finish_writer(writer, &data).await.unwrap();
        // Deterministically force the blocking fallback even though the file
        // was just written and is page-cache hot.
        let reader: Box<dyn Reader> = Box::new(spill.open_spill_reader(true).await.unwrap());

        assert!(reader.try_get_range_sync(0..100).is_none());
        let reversed_start = 10u64;
        let reversed_end = 5u64;
        let Err(err) = reader
            .try_get_range_sync(reversed_start..reversed_end)
            .unwrap()
        else {
            panic!("reversed range must fail");
        };
        let crate::storage::Error::Generic {
            store: store_name, ..
        } = err
        else {
            panic!("expected a reader error, got {err:?}");
        };
        assert_eq!(store_name, "Reader");

        let before = store.metrics().snapshot();
        let bytes = reader.get_range_after_sync_miss_u64(10..60).await.unwrap();
        assert_eq!(bytes.as_ref(), &data[10..60]);
        let mid = store.metrics().snapshot();
        assert_eq!(mid.bytes_read - before.bytes_read, 50);
        assert!(mid.read_duration > before.read_duration);

        let err = reader
            .get_range_after_sync_miss_u64(50..150)
            .await
            .unwrap_err();
        let crate::storage::Error::Generic {
            store: store_name,
            source,
        } = err
        else {
            panic!("expected a local filesystem error, got {err:?}");
        };
        assert_eq!(store_name, "LocalFileSystem");
        assert_eq!(
            source.downcast_ref::<std::io::Error>().unwrap().kind(),
            std::io::ErrorKind::UnexpectedEof
        );
        let after_err = store.metrics().snapshot();
        assert_eq!(after_err.bytes_read, mid.bytes_read);
        assert!(after_err.read_duration > mid.read_duration);

        let empty = reader.get_range_after_sync_miss_u64(10..10).await.unwrap();
        assert!(empty.is_empty());
        let after_empty = store.metrics().snapshot();
        assert_eq!(after_empty.bytes_read, mid.bytes_read);
        assert!(after_empty.read_duration > after_err.read_duration);

        assert!(
            reader
                .get_range_after_sync_miss_u64(reversed_start..reversed_end)
                .await
                .is_err()
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_spill_reader_offset_past_2gib() {
        use std::io::{Seek, SeekFrom, Write};

        let store = LocalSpillStore::new().unwrap();
        let (writer, spill) = store.new_spill_inner().await.unwrap();
        finish_writer(writer, b"").await.unwrap();

        let offset = (1u64 << 31) + 16;
        {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .open(&spill.backing.fs_path)
                .unwrap();
            file.seek(SeekFrom::Start(offset)).unwrap();
            match Write::write_all(&mut file, b"data") {
                Ok(()) => {}
                Err(err)
                    if matches!(
                        err.kind(),
                        std::io::ErrorKind::StorageFull | std::io::ErrorKind::FileTooLarge
                    ) =>
                {
                    return;
                }
                Err(err) => panic!("failed to write sparse spill data: {err}"),
            }
            file.flush().unwrap();
        }

        let reader = spill.reader().await.unwrap();
        assert_eq!(reader.size_u64().await.unwrap(), offset + 4);
        assert_eq!(
            reader
                .get_range_u64(offset..offset + 4)
                .await
                .unwrap()
                .as_ref(),
            b"data"
        );
        assert_eq!(
            reader
                .get_range_after_sync_miss_u64(offset..offset + 4)
                .await
                .unwrap()
                .as_ref(),
            b"data"
        );
    }

    fn manual_local_spill(store: &LocalSpillStore, name: &str) -> (LocalSpillWriter, LocalSpill) {
        let directory = store.ensure_temp_dir().unwrap();
        let fs_path = directory.path().join(name);
        let os_path = Path::from_absolute_path(&fs_path).unwrap();
        let backing = Arc::new(SpillBacking {
            fs_path,
            quota: store.quota.clone(),
            accepted: AtomicU64::new(0),
            finished: AtomicBool::new(false),
            directory,
            metrics: store.metrics.clone(),
            resources: None,
            cleanup_owner: None,
        });
        store.metrics.allocated();
        let file = std::fs::File::create(&backing.fs_path).unwrap();
        let writer = LocalSpillWriter::new(
            file,
            backing.clone(),
            backing.resources.clone(),
            Some(backing.metrics.clone()),
        );
        (writer, LocalSpill { os_path, backing })
    }

    #[tokio::test]
    async fn test_spill_writer_lazy_buffer_growth() {
        let store = LocalSpillStore::new().unwrap();
        let (mut writer, spill) = manual_local_spill(&store, "lazy.bin");
        let path = spill.backing.fs_path.clone();

        writer.write_all(b"hello").await.unwrap();
        assert_eq!(writer.position, 5);
        assert_eq!(writer.buffer.bytes.len(), 5);
        assert!(writer.buffer.bytes.capacity() < LOCAL_SPILL_BUFFER_CAPACITY);
        assert_eq!(writer.spare_buffer.bytes.capacity(), 0);
        assert!(writer.pending.is_none());

        Writer::shutdown(&mut writer).await.unwrap();
        assert!(writer.buffer.bytes.is_empty());
        assert!(writer.pending.is_none());
        assert!(writer.spare_buffer.bytes.capacity() < LOCAL_SPILL_BUFFER_CAPACITY);
        assert_eq!(std::fs::read(&path).unwrap(), b"hello");

        drop(writer);
        drop(spill);
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn test_spill_writer_full_buffer_dispatches_automatically() {
        let store = LocalSpillStore::new().unwrap();
        let (mut writer, spill) = manual_local_spill(&store, "full.bin");
        let path = spill.backing.fs_path.clone();
        let data = vec![0x33u8; LOCAL_SPILL_BUFFER_CAPACITY];

        for chunk in data.chunks(64 * 1024) {
            writer.write_all(chunk).await.unwrap();
        }
        assert_eq!(writer.position, LOCAL_SPILL_BUFFER_CAPACITY);
        assert!(
            writer.buffer.bytes.is_empty(),
            "a full foreground buffer should hand off to pending"
        );
        assert!(
            writer.pending.is_some(),
            "a full foreground buffer should dispatch immediately"
        );

        Writer::shutdown(&mut writer).await.unwrap();
        assert!(writer.pending.is_none());
        assert!(writer.spare_buffer.bytes.capacity() <= LOCAL_SPILL_BUFFER_CAPACITY);
        assert_eq!(std::fs::read(&path).unwrap(), data);

        drop(writer);
        drop(spill);
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn test_spill_writer_partial_write_across_buffer_boundary() {
        let store = LocalSpillStore::new().unwrap();
        let (mut writer, spill) = manual_local_spill(&store, "partial.bin");
        let path = spill.backing.fs_path.clone();
        let prefix = vec![0x11u8; 200 * 1024];
        let suffix: Vec<u8> = (0..100 * 1024).map(|i| (i % 251) as u8).collect();

        writer.write_all(&prefix).await.unwrap();
        assert_eq!(writer.buffer.bytes.len(), prefix.len());
        assert!(writer.pending.is_none());

        let space = LOCAL_SPILL_BUFFER_CAPACITY - prefix.len();
        let first = writer.write(&suffix).await.unwrap();
        assert_eq!(first, space);
        assert_eq!(writer.position, LOCAL_SPILL_BUFFER_CAPACITY);
        assert!(writer.buffer.bytes.is_empty());
        assert!(writer.pending.is_some());

        writer.write_all(&suffix[first..]).await.unwrap();
        assert_eq!(writer.position, prefix.len() + suffix.len());
        Writer::shutdown(&mut writer).await.unwrap();

        let mut expected = prefix;
        expected.extend_from_slice(&suffix);
        assert_eq!(std::fs::read(&path).unwrap(), expected);

        drop(writer);
        drop(spill);
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn test_spill_writer_large_passthrough_drops_oversized_spare() {
        let store = LocalSpillStore::new().unwrap();
        let (mut writer, spill) = manual_local_spill(&store, "large.bin");
        let path = spill.backing.fs_path.clone();
        let data = vec![0x44u8; 1024 * 1024];

        writer.write_all(&data).await.unwrap();
        assert_eq!(writer.position, data.len());
        assert!(writer.buffer.bytes.is_empty());
        assert!(writer.pending.is_some());

        Writer::shutdown(&mut writer).await.unwrap();
        assert!(writer.pending.is_none());
        assert_eq!(writer.spare_buffer.bytes.capacity(), 0);
        assert!(writer.spare_buffer.bytes.capacity() <= LOCAL_SPILL_BUFFER_CAPACITY);
        assert_eq!(std::fs::read(&path).unwrap(), data);

        drop(writer);
        drop(spill);
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn test_spill_writer_direct_passthrough_reuses_spare() {
        let store = LocalSpillStore::new().unwrap();
        let (mut writer, spill) = manual_local_spill(&store, "reuse.bin");
        let path = spill.backing.fs_path.clone();
        let first = vec![0x55u8; LOCAL_SPILL_BUFFER_CAPACITY];
        let second = vec![0x66u8; LOCAL_SPILL_BUFFER_CAPACITY];

        writer.write_all(&first).await.unwrap();
        Writer::shutdown(&mut writer).await.unwrap();
        assert_eq!(
            writer.spare_buffer.bytes.capacity(),
            LOCAL_SPILL_BUFFER_CAPACITY
        );
        assert!(writer.spare_buffer.bytes.is_empty());
        let spare_ptr = writer.spare_buffer.bytes.as_ptr();

        writer.write_all(&second).await.unwrap();
        assert_eq!(writer.position, 2 * LOCAL_SPILL_BUFFER_CAPACITY);
        assert!(writer.buffer.bytes.is_empty());
        assert!(writer.pending.is_some());
        Writer::shutdown(&mut writer).await.unwrap();
        assert_eq!(writer.spare_buffer.bytes.as_ptr(), spare_ptr);
        assert_eq!(
            writer.spare_buffer.bytes.capacity(),
            LOCAL_SPILL_BUFFER_CAPACITY
        );

        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes.len(), 2 * LOCAL_SPILL_BUFFER_CAPACITY);
        assert!(
            bytes[..LOCAL_SPILL_BUFFER_CAPACITY]
                .iter()
                .all(|&b| b == 0x55)
        );
        assert!(
            bytes[LOCAL_SPILL_BUFFER_CAPACITY..]
                .iter()
                .all(|&b| b == 0x66)
        );

        drop(writer);
        drop(spill);
        assert!(!path.exists());
    }

    #[test]
    fn test_aborted_buffered_write_discards_buffer_and_releases_quota() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let store = LocalSpillStore::with_cap(100 * 1024).unwrap();
            let quota = store.quota.as_ref().unwrap();
            let (mut writer, spill) = store.new_spill_inner().await.unwrap();
            let spill_path = spill.backing.fs_path.clone();
            let (release, wait) = std::sync::mpsc::channel();
            let (started, ready) = tokio::sync::oneshot::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                wait.recv().unwrap();
            });
            ready.await.unwrap();

            for _ in 0..100 {
                writer.write_all(&[0u8; 1024]).await.unwrap();
            }
            assert_eq!(writer.tell().await.unwrap(), 100 * 1024);
            let usage = store.metrics().snapshot();
            assert_eq!(usage.accepted_bytes, 100 * 1024);
            assert_eq!(usage.bytes_written, 0);
            assert_eq!(usage.charged_bytes, 100 * 1024);
            assert_eq!(usage.live_files, 1);
            assert_eq!(quota.used.load(Ordering::Relaxed), 100 * 1024);
            assert!(spill_path.exists());

            drop(writer);
            drop(spill);
            assert!(
                !spill_path.exists(),
                "aborted buffered bytes must be discarded without starting I/O"
            );
            assert_eq!(quota.used.load(Ordering::Relaxed), 0);
            let usage = store.metrics().snapshot();
            assert_eq!(usage.accepted_bytes, 100 * 1024);
            assert_eq!(usage.bytes_written, 0);
            assert_eq!(usage.charged_bytes, 0);
            assert_eq!(usage.live_files, 0);

            release.send(()).unwrap();
            blocker.await.unwrap();
        });
    }

    #[test]
    fn test_spill_writer_ping_pong_overlap_and_backpressure() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let total = 512 * 1024 + 1;
            let store = LocalSpillStore::with_cap(total as u64).unwrap();
            let (mut writer, spill) = store.new_spill().await.unwrap();
            assert!(!writer.needs_batch_flush());
            let (release, wait) = std::sync::mpsc::channel();
            let (started, ready) = tokio::sync::oneshot::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                wait.recv().unwrap();
            });
            ready.await.unwrap();

            let first = vec![0x11u8; 64 * 1024];
            for _ in 0..4 {
                writer.write_all(&first).await.unwrap();
            }
            let second = vec![0x22u8; 64 * 1024];
            for _ in 0..4 {
                writer.write_all(&second).await.unwrap();
            }
            let usage = store.metrics().snapshot();
            assert_eq!(usage.accepted_bytes, 512 * 1024);
            assert_eq!(usage.bytes_written, 0);

            let tail_byte = [0xABu8];
            let mut tail = std::pin::pin!(writer.write_all(&tail_byte));
            assert!(matches!(futures::poll!(tail.as_mut()), Poll::Pending));
            assert_eq!(store.metrics().snapshot().accepted_bytes, 512 * 1024);

            release.send(()).unwrap();
            blocker.await.unwrap();
            tail.await.unwrap();
            Writer::shutdown(writer.as_mut()).await.unwrap();

            let reader = spill.reader().await.unwrap();
            let data = reader.get_all().await.unwrap();
            assert_eq!(data.len(), total);
            assert!(data[..256 * 1024].iter().all(|&b| b == 0x11));
            assert!(data[256 * 1024..512 * 1024].iter().all(|&b| b == 0x22));
            assert_eq!(data[512 * 1024], 0xAB);
            let usage = store.metrics().snapshot();
            assert_eq!(usage.accepted_bytes, total as u64);
            assert_eq!(usage.bytes_written, total as u64);
            assert_eq!(usage.charged_bytes, total as u64);
        });
    }

    #[test]
    fn test_cancelled_flush_resumes_without_losing_bytes() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let data = b"cancelled flush";
            let store = LocalSpillStore::with_cap(data.len() as u64).unwrap();
            let (mut writer, spill) = store.new_spill().await.unwrap();
            let (release, wait) = std::sync::mpsc::channel();
            let (started, ready) = tokio::sync::oneshot::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                wait.recv().unwrap();
            });
            ready.await.unwrap();

            writer.write_all(data).await.unwrap();
            let mut flush = Box::pin(writer.flush());
            assert!(matches!(futures::poll!(flush.as_mut()), Poll::Pending));
            drop(flush);
            assert!(spill.reader().await.is_err());

            release.send(()).unwrap();
            blocker.await.unwrap();
            Writer::shutdown(writer.as_mut()).await.unwrap();

            let reader = spill.reader().await.unwrap();
            assert_eq!(reader.get_all().await.unwrap().as_ref(), data);
            let usage = store.metrics().snapshot();
            assert_eq!(usage.accepted_bytes, data.len() as u64);
            assert_eq!(usage.bytes_written, data.len() as u64);
            assert_eq!(usage.charged_bytes, data.len() as u64);
        });
    }

    struct TestNoopPreparedIo;
    impl PreparedSpillIo for TestNoopPreparedIo {
        fn start(self: Box<Self>) -> Result<Box<dyn Send + Sync>> {
            Ok(Box::new(()))
        }
    }

    #[derive(Debug)]
    struct TestNoopResources;
    impl SpillResources for TestNoopResources {
        fn check_open(&self, _stage: &str) -> Result<()> {
            Ok(())
        }
        fn reserve(&self, _stage: &str, _bytes: usize) -> Result<Box<dyn Send + Sync>> {
            Ok(Box::new(()))
        }
        fn prepare_io(&self, _stage: &'static str) -> Result<Box<dyn PreparedSpillIo>> {
            Ok(Box::new(TestNoopPreparedIo))
        }
    }

    #[tokio::test]
    async fn test_scope_with_resources_composes_quota_and_mirrors_metrics() {
        use std::sync::atomic::AtomicUsize;

        #[derive(Debug)]
        struct CountingResources {
            opens: AtomicUsize,
            reserves: AtomicUsize,
            ios: AtomicUsize,
        }

        impl SpillResources for CountingResources {
            fn check_open(&self, _stage: &str) -> Result<()> {
                self.opens.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }

            fn reserve(&self, _stage: &str, _bytes: usize) -> Result<Box<dyn Send + Sync>> {
                self.reserves.fetch_add(1, Ordering::Relaxed);
                Ok(Box::new(()))
            }

            fn prepare_io(&self, _stage: &'static str) -> Result<Box<dyn PreparedSpillIo>> {
                self.ios.fetch_add(1, Ordering::Relaxed);
                Ok(Box::new(TestNoopPreparedIo))
            }
        }

        let new_resources = || {
            Arc::new(CountingResources {
                opens: AtomicUsize::new(0),
                reserves: AtomicUsize::new(0),
                ios: AtomicUsize::new(0),
            })
        };

        let is_disk_cap_exceeded = |err: &std::io::Error| {
            matches!(
                err.get_ref().and_then(|e| e.downcast_ref::<Error>()),
                Some(Error::DiskCapExceeded { .. })
            )
        };

        // 1. Uncapped parent: child enforces cap, invokes resources, mirrors live
        //    usage to parent metrics, and keeps sibling scopes isolated.
        let parent_local = Arc::new(LocalSpillStore::new().unwrap());
        let parent_metrics = parent_local.metrics().clone();
        let parent: Arc<dyn SpillStore> = parent_local;
        let res_a = new_resources();
        let res_b = new_resources();
        let (child_a, metrics_a) = parent
            .scope_with_resources(Some(8 * 1024), res_a.clone())
            .unwrap();
        let (child_b, metrics_b) = parent
            .scope_with_resources(Some(8 * 1024), res_b.clone())
            .unwrap();

        let (mut wa, sa) = child_a.new_spill().await.unwrap();
        wa.write_all(&vec![0x11u8; 4096]).await.unwrap();
        Writer::shutdown(wa.as_mut()).await.unwrap();
        assert_eq!(metrics_a.snapshot().charged_bytes, 4096);
        assert_eq!(metrics_a.snapshot().live_files, 1);
        assert_eq!(metrics_b.snapshot().charged_bytes, 0);
        assert_eq!(parent_metrics.snapshot().charged_bytes, 4096);
        assert_eq!(parent_metrics.snapshot().live_files, 1);
        assert!(res_a.opens.load(Ordering::Relaxed) >= 1);
        assert!(res_a.reserves.load(Ordering::Relaxed) >= 1);
        assert!(res_a.ios.load(Ordering::Relaxed) >= 1);

        let (mut wb, sb) = child_b.new_spill().await.unwrap();
        wb.write_all(&vec![0x22u8; 2048]).await.unwrap();
        Writer::shutdown(wb.as_mut()).await.unwrap();
        assert_eq!(metrics_b.snapshot().charged_bytes, 2048);
        assert_eq!(parent_metrics.snapshot().charged_bytes, 6144);
        assert_eq!(parent_metrics.snapshot().live_files, 2);

        // Child A cannot exceed its 8 KiB cap even though parent is uncapped.
        let (mut wa2, _sa2) = child_a.new_spill().await.unwrap();
        let err = wa2.write_all(&vec![0x33u8; 5000]).await.unwrap_err();
        assert!(is_disk_cap_exceeded(&err), "got {err:?}");
        drop(wa2);
        drop(_sa2);

        drop(wa);
        drop(sa);
        drop(wb);
        drop(sb);
        assert_eq!(metrics_a.snapshot().charged_bytes, 0);
        assert_eq!(metrics_b.snapshot().charged_bytes, 0);
        assert_eq!(parent_metrics.snapshot().charged_bytes, 0);
        assert_eq!(parent_metrics.snapshot().live_files, 0);

        // 2. Capped parent: child composes parent cap so parent cap still wins.
        let capped_local = Arc::new(LocalSpillStore::with_cap(4096).unwrap());
        let capped_metrics = capped_local.metrics().clone();
        let capped_parent: Arc<dyn SpillStore> = capped_local;
        let (composed, composed_metrics) = capped_parent
            .scope_with_resources(Some(64 * 1024), new_resources())
            .unwrap();
        let (mut wc, _sc) = composed.new_spill().await.unwrap();
        let err = wc.write_all(&vec![0x44u8; 5000]).await.unwrap_err();
        assert!(is_disk_cap_exceeded(&err), "got {err:?}");
        drop(wc);
        drop(_sc);
        assert_eq!(composed_metrics.snapshot().charged_bytes, 0);
        assert_eq!(capped_metrics.snapshot().charged_bytes, 0);
    }

    #[test]
    fn test_scope_with_resources_aborted_write_retains_quota_until_io_reclaim() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let cap = 256 * 1024u64;
            let parent_local = Arc::new(LocalSpillStore::new().unwrap());
            let parent_metrics = parent_local.metrics().clone();
            let parent: Arc<dyn SpillStore> = parent_local;
            let (scoped, metrics) = parent
                .scope_with_resources(Some(cap), Arc::new(TestNoopResources))
                .unwrap();
            let (mut writer, spill) = scoped.new_spill().await.unwrap();
            // Pre-create the overlapping spill handle BEFORE occupying the
            // single blocking thread so `overlap_writer.write_all` exercises
            // synchronous DiskQuota admission without waiting on file open.
            let (mut overlap_writer, _overlap_spill) = scoped.new_spill().await.unwrap();

            // Block the single blocking thread so the background flush task is
            // queued holding an independent Arc<SpillBacking>.
            let (release, wait) = std::sync::mpsc::channel();
            let (started, ready) = tokio::sync::oneshot::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                wait.recv().unwrap();
            });
            ready.await.unwrap();

            // Trigger an in-flight background write of 256 KiB (fills LOCAL_SPILL_BUFFER_CAPACITY
            // so `write_all` spawns the background I/O task holding `Arc<SpillBacking>`).
            let payload = vec![0x7Au8; cap as usize];
            writer.write_all(&payload).await.unwrap();
            assert_eq!(metrics.snapshot().charged_bytes, cap);

            // Drop outer handles while background write is still blocked.
            drop(writer);
            drop(spill);

            // Backing is still held by the queued background write task, so
            // quota and metrics MUST remain charged and an immediate overlapping
            // allocation MUST fail with DiskCapExceeded.
            assert_eq!(
                metrics.snapshot().charged_bytes,
                cap,
                "aborted in-flight write must keep quota charged until backing reclaim"
            );
            let err = overlap_writer.write_all(&[0x11u8; 4096]).await.unwrap_err();
            assert!(
                matches!(
                    err.get_ref().and_then(|e| e.downcast_ref::<Error>()),
                    Some(Error::DiskCapExceeded { .. })
                ),
                "overlapping allocation during draining abort must hit DiskCapExceeded, got {err:?}"
            );
            drop(overlap_writer);
            drop(_overlap_spill);

            // Release the blocking thread so the draining write completes, drops
            // its Arc<SpillBacking>, unlinks the file, and releases quota.
            release.send(()).unwrap();
            blocker.await.unwrap();
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while metrics.snapshot().charged_bytes > 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("quota should release once draining write drops backing");
            assert_eq!(parent_metrics.snapshot().charged_bytes, 0);

            // Subsequent allocation now succeeds cleanly.
            let (mut w2, s2) = scoped.new_spill().await.unwrap();
            w2.write_all(&[0x22u8; 4096]).await.unwrap();
            Writer::shutdown(w2.as_mut()).await.unwrap();
            drop(w2);
            drop(s2);
            assert_eq!(metrics.snapshot().charged_bytes, 0);
        });
    }

    #[tokio::test]
    async fn test_scope_with_resources_large_write_passthrough_and_budget_fallback() {
        use std::sync::atomic::AtomicUsize;

        const DISPATCH_OVERHEAD_BYTES: usize = 1024;

        #[derive(Debug)]
        struct PoolLease {
            pool: Arc<AggregateBudgetResources>,
            bytes: usize,
        }

        impl Drop for PoolLease {
            fn drop(&mut self) {
                self.pool.used.fetch_sub(self.bytes, Ordering::SeqCst);
            }
        }

        struct PoolPreparedIo {
            lease: PoolLease,
        }

        impl PreparedSpillIo for PoolPreparedIo {
            fn start(self: Box<Self>) -> Result<Box<dyn Send + Sync>> {
                Ok(Box::new(self.lease))
            }
        }

        #[derive(Debug)]
        struct AggregateBudgetResources {
            limit: AtomicUsize,
            used: AtomicUsize,
            write_ios: AtomicUsize,
            max_single_write_buffer: AtomicUsize,
        }

        impl AggregateBudgetResources {
            fn new(limit: usize) -> Arc<Self> {
                Arc::new(Self {
                    limit: AtomicUsize::new(limit),
                    used: AtomicUsize::new(0),
                    write_ios: AtomicUsize::new(0),
                    max_single_write_buffer: AtomicUsize::new(0),
                })
            }

            fn try_charge(self: &Arc<Self>, bytes: usize) -> Result<PoolLease> {
                let mut current = self.used.load(Ordering::SeqCst);
                loop {
                    let limit = self.limit.load(Ordering::SeqCst);
                    let next = current
                        .checked_add(bytes)
                        .filter(|&n| n <= limit)
                        .ok_or_else(|| {
                            Error::execution(format!(
                                "aggregate spill pool exhausted: {current} + {bytes} > {limit}"
                            ))
                        })?;
                    match self.used.compare_exchange(
                        current,
                        next,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => {
                            return Ok(PoolLease {
                                pool: Arc::clone(self),
                                bytes,
                            });
                        }
                        Err(actual) => current = actual,
                    }
                }
            }
        }

        struct AggregateResourcesAdapter(Arc<AggregateBudgetResources>);

        impl std::fmt::Debug for AggregateResourcesAdapter {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                self.0.fmt(f)
            }
        }

        impl SpillResources for AggregateResourcesAdapter {
            fn check_open(&self, _stage: &str) -> Result<()> {
                Ok(())
            }

            fn reserve(&self, stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>> {
                let lease = self.0.try_charge(bytes)?;
                if stage == "spill write buffer" {
                    self.0
                        .max_single_write_buffer
                        .fetch_max(bytes, Ordering::SeqCst);
                }
                Ok(Box::new(lease))
            }

            fn prepare_io(&self, stage: &'static str) -> Result<Box<dyn PreparedSpillIo>> {
                let lease = self.0.try_charge(DISPATCH_OVERHEAD_BYTES)?;
                if stage == "write spill" {
                    self.0.write_ios.fetch_add(1, Ordering::SeqCst);
                }
                Ok(Box::new(PoolPreparedIo { lease }))
            }
        }

        let payload = vec![0x5Au8; 4 * LOCAL_SPILL_BUFFER_CAPACITY];
        let parent: Arc<dyn SpillStore> = Arc::new(LocalSpillStore::new().unwrap());

        // 1. Ample aggregate headroom: pass through 1 MiB in a single write I/O.
        let ample = AggregateBudgetResources::new(2 * payload.len());
        let (scoped_ample, _) = parent
            .scope_with_resources(
                Some(8 * 1024 * 1024),
                Arc::new(AggregateResourcesAdapter(ample.clone())),
            )
            .unwrap();
        let (mut writer, spill) = scoped_ample.new_spill().await.unwrap();
        writer.write_all(&payload).await.unwrap();
        Writer::shutdown(writer.as_mut()).await.unwrap();
        drop(writer);
        assert_eq!(ample.write_ios.load(Ordering::SeqCst), 1);
        assert_eq!(
            ample.max_single_write_buffer.load(Ordering::SeqCst),
            payload.len()
        );
        let read_back = spill.reader().await.unwrap().get_all().await.unwrap();
        assert_eq!(read_back.as_ref(), payload.as_slice());

        // 2. Exact-payload remaining budget after file creation (payload + 1 KiB
        // dispatch overhead > remaining): prepare_io runs first, large reserve
        // fails, and writer falls back cleanly to a 256 KiB chunk reusing the
        // permit. Assert the first `write` directly so the check is independent
        // of blocking-pool completion timing on subsequent `write_all` chunks.
        let exact_boundary = AggregateBudgetResources::new(usize::MAX);
        let (scoped_boundary, _) = parent
            .scope_with_resources(
                Some(8 * 1024 * 1024),
                Arc::new(AggregateResourcesAdapter(exact_boundary.clone())),
            )
            .unwrap();
        let (mut writer, spill) = scoped_boundary.new_spill().await.unwrap();
        let used_after_open = exact_boundary.used.load(Ordering::SeqCst);
        exact_boundary
            .limit
            .store(used_after_open + payload.len(), Ordering::SeqCst);
        let first_written = writer.write(&payload).await.unwrap();
        assert_eq!(first_written, LOCAL_SPILL_BUFFER_CAPACITY);
        assert_eq!(exact_boundary.write_ios.load(Ordering::SeqCst), 1);
        assert_eq!(
            exact_boundary
                .max_single_write_buffer
                .load(Ordering::SeqCst),
            LOCAL_SPILL_BUFFER_CAPACITY
        );
        writer.write_all(&payload[first_written..]).await.unwrap();
        Writer::shutdown(writer.as_mut()).await.unwrap();
        drop(writer);
        assert_eq!(exact_boundary.used.load(Ordering::SeqCst), used_after_open);
        exact_boundary.limit.store(usize::MAX, Ordering::SeqCst);
        let read_back = spill.reader().await.unwrap().get_all().await.unwrap();
        assert_eq!(read_back.as_ref(), payload.as_slice());

        // 3. Tight single-chunk + dispatch budget: completes via 256 KiB chunks
        // reaping each pending write before reserving the next dispatch/buffer.
        let tight = AggregateBudgetResources::new(usize::MAX);
        let (scoped_tight, _) = parent
            .scope_with_resources(
                Some(8 * 1024 * 1024),
                Arc::new(AggregateResourcesAdapter(tight.clone())),
            )
            .unwrap();
        let (mut writer, spill) = scoped_tight.new_spill().await.unwrap();
        let used_after_open = tight.used.load(Ordering::SeqCst);
        tight.limit.store(
            used_after_open + LOCAL_SPILL_BUFFER_CAPACITY + DISPATCH_OVERHEAD_BYTES,
            Ordering::SeqCst,
        );
        writer.write_all(&payload).await.unwrap();
        Writer::shutdown(writer.as_mut()).await.unwrap();
        drop(writer);
        assert_eq!(tight.used.load(Ordering::SeqCst), used_after_open);
        assert_eq!(tight.write_ios.load(Ordering::SeqCst), 4);
        assert_eq!(
            tight.max_single_write_buffer.load(Ordering::SeqCst),
            LOCAL_SPILL_BUFFER_CAPACITY
        );
        // Reclaim limit before reading back.
        tight.limit.store(usize::MAX, Ordering::SeqCst);
        let read_back = spill.reader().await.unwrap().get_all().await.unwrap();
        assert_eq!(read_back.as_ref(), payload.as_slice());
    }

    #[test]
    fn test_nested_scope_preserves_parent_resources_under_exhaustion_and_cancellation() {
        use std::sync::atomic::{AtomicBool, AtomicUsize};

        #[derive(Debug)]
        struct BoundedParentState {
            closed: AtomicBool,
            used: AtomicUsize,
            limit: AtomicUsize,
            in_flight_jobs: AtomicUsize,
            max_write_buffer: AtomicUsize,
        }

        struct ParentLease {
            state: Arc<BoundedParentState>,
            bytes: usize,
        }
        impl Drop for ParentLease {
            fn drop(&mut self) {
                self.state.used.fetch_sub(self.bytes, Ordering::SeqCst);
            }
        }

        struct ParentJob {
            state: Arc<BoundedParentState>,
        }
        impl Drop for ParentJob {
            fn drop(&mut self) {
                self.state.in_flight_jobs.fetch_sub(1, Ordering::SeqCst);
            }
        }

        struct ParentPreparedIo {
            state: Arc<BoundedParentState>,
        }
        impl PreparedSpillIo for ParentPreparedIo {
            fn start(self: Box<Self>) -> Result<Box<dyn Send + Sync>> {
                if self.state.closed.load(Ordering::SeqCst) {
                    return Err(Error::execution("parent spill resources closed"));
                }
                self.state.in_flight_jobs.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(ParentJob { state: self.state }))
            }
        }

        #[derive(Debug)]
        struct BoundedParentResources(Arc<BoundedParentState>);
        impl SpillResources for BoundedParentResources {
            fn check_open(&self, _stage: &str) -> Result<()> {
                if self.0.closed.load(Ordering::SeqCst) {
                    return Err(Error::execution("parent spill resources closed"));
                }
                Ok(())
            }

            fn reserve(&self, stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>> {
                self.check_open(stage)?;
                let mut current = self.0.used.load(Ordering::SeqCst);
                loop {
                    let limit = self.0.limit.load(Ordering::SeqCst);
                    let Some(next) = current.checked_add(bytes) else {
                        return Err(Error::execution("parent memory overflow"));
                    };
                    if next > limit {
                        return Err(Error::execution(format!(
                            "parent memory exhausted ({next} > {limit})"
                        )));
                    }
                    match self.0.used.compare_exchange_weak(
                        current,
                        next,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => {
                            if stage == "spill write buffer" {
                                self.0.max_write_buffer.fetch_max(bytes, Ordering::SeqCst);
                            }
                            return Ok(Box::new(ParentLease {
                                state: Arc::clone(&self.0),
                                bytes,
                            }));
                        }
                        Err(actual) => current = actual,
                    }
                }
            }

            fn prepare_io(&self, stage: &'static str) -> Result<Box<dyn PreparedSpillIo>> {
                self.check_open(stage)?;
                Ok(Box::new(ParentPreparedIo {
                    state: Arc::clone(&self.0),
                }))
            }
        }

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let state = Arc::new(BoundedParentState {
                closed: AtomicBool::new(false),
                used: AtomicUsize::new(0),
                limit: AtomicUsize::new(usize::MAX),
                in_flight_jobs: AtomicUsize::new(0),
                max_write_buffer: AtomicUsize::new(0),
            });
            let parent_res: Arc<dyn SpillResources> =
                Arc::new(BoundedParentResources(Arc::clone(&state)));
            let child_res: Arc<dyn SpillResources> = Arc::new(TestNoopResources);

            let root: Arc<dyn SpillStore> = Arc::new(LocalSpillStore::new().unwrap());
            let (bounded_parent, _) = root
                .scope_with_resources(Some(8 * 1024 * 1024), Arc::clone(&parent_res))
                .unwrap();
            let (nested, nested_metrics) = bounded_parent
                .scope_with_resources(Some(4 * 1024 * 1024), Arc::clone(&child_res))
                .unwrap();
            assert!(
                nested.uses_resources(&parent_res),
                "nested scope must retain parent resource ownership"
            );
            assert!(
                nested.uses_resources(&child_res),
                "nested scope must also recognize its child resources"
            );

            // 1. Exhausted parent memory budget: a 1 MiB write must NOT bypass
            //    parent reservation to allocate the full write buffer.
            let large_payload = vec![0xA5u8; 4 * LOCAL_SPILL_BUFFER_CAPACITY];
            let (mut w_exhausted, s_exhausted) = nested.new_spill().await.unwrap();
            let used_after_open = state.used.load(Ordering::SeqCst);
            state.limit.store(used_after_open, Ordering::SeqCst);
            let err = w_exhausted.write_all(&large_payload).await.unwrap_err();
            assert!(
                err.to_string().contains("parent memory exhausted"),
                "expected parent memory exhaustion error, got {err:?}"
            );
            assert_eq!(state.max_write_buffer.load(Ordering::SeqCst), 0);
            drop(w_exhausted);
            drop(s_exhausted);
            assert_eq!(state.used.load(Ordering::SeqCst), 0);

            // 2. Tight single-chunk parent budget: large write falls back to
            //    256 KiB chunks and never allocates a 1 MiB buffer.
            let (mut w_tight, s_tight) = nested.new_spill().await.unwrap();
            let used_after_open = state.used.load(Ordering::SeqCst);
            state
                .limit
                .store(used_after_open + LOCAL_SPILL_BUFFER_CAPACITY, Ordering::SeqCst);
            w_tight.write_all(&large_payload).await.unwrap();
            Writer::shutdown(w_tight.as_mut()).await.unwrap();
            drop(w_tight);
            assert_eq!(
                state.max_write_buffer.load(Ordering::SeqCst),
                LOCAL_SPILL_BUFFER_CAPACITY
            );
            drop(s_tight);
            assert_eq!(state.used.load(Ordering::SeqCst), 0);
            state.limit.store(usize::MAX, Ordering::SeqCst);

            // 3. Cancellation during a blocked write: parent job token and
            //    reservation remain held until the draining worker exits, and
            //    parent close rejects new work immediately.
            let (mut w_cancel, s_cancel) = nested.new_spill().await.unwrap();
            let (release, wait) = std::sync::mpsc::channel();
            let (started, ready) = tokio::sync::oneshot::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                wait.recv().unwrap();
            });
            ready.await.unwrap();

            let chunk = vec![0x3Cu8; LOCAL_SPILL_BUFFER_CAPACITY];
            w_cancel.write_all(&chunk).await.unwrap();
            assert_eq!(
                state.in_flight_jobs.load(Ordering::SeqCst),
                1,
                "parent must track the nested scope's in-flight write job"
            );

            // Cancel / close parent and drop handles while the write is blocked.
            state.closed.store(true, Ordering::SeqCst);
            drop(w_cancel);
            drop(s_cancel);

            assert_eq!(
                state.in_flight_jobs.load(Ordering::SeqCst),
                1,
                "parent cancellation drain must observe the blocked write until it exits"
            );
            assert!(
                state.used.load(Ordering::SeqCst) >= LOCAL_SPILL_BUFFER_CAPACITY,
                "parent memory reservation must stay charged until the blocked write drops its buffer"
            );
            let reopen_err = nested.new_spill().await.err().expect("closed parent must reject new spill");
            assert!(
                reopen_err.to_string().contains("parent spill resources closed"),
                "expected closed parent error, got {reopen_err:?}"
            );

            release.send(()).unwrap();
            blocker.await.unwrap();
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while state.in_flight_jobs.load(Ordering::SeqCst) > 0
                    || state.used.load(Ordering::SeqCst) > 0
                    || nested_metrics.snapshot().charged_bytes > 0
                {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("parent job token, memory reservation, and disk quota must drain after release");
        });
    }
}
