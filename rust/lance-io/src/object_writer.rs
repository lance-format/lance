// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::Poll;
use std::time::Instant;

use crate::storage::Storage;
use crate::storage::copy_diagnostics::{CopyDiagnostics, CopyOperation};
use crate::storage::providers::BuiltinPhysicalStoreKind;
use crate::storage::{Error as StorageError, Path, StorageBackend, StorageWriter, WriteCondition};
use bytes::Bytes;
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_derive::async_trait;
use tokio::io::{AsyncWrite, AsyncWriteExt};
use tokio::task::JoinHandle;

use lance_core::{Error, Result};
use tracing::Instrument;

use crate::traits::Writer;
use crate::utils::tracking_store::{IOTracker, IoMetricsGuard};
use tokio::runtime::Handle;

/// Start at 5MB.
pub(crate) const INITIAL_UPLOAD_STEP: usize = 1024 * 1024 * 5;

/// Maximum aggregate in-flight single-PUT payload bytes eligible for deferred
/// upload behind a single [`PendingSinglePutCollector`]. Once this budget is
/// exhausted, subsequent single-PUT writes fall back to the normal awaited PUT
/// to preserve streaming backpressure.
const MAX_DEFERRED_SINGLE_PUT_BYTES: usize = 16 * 1024 * 1024;

/// RAII reservation against a [`PendingSinglePutCollector`]'s aggregate byte
/// budget. Dropped automatically when the spawned upload task completes,
/// errors, or is cancelled.
struct DeferredUploadReservation {
    reserved_bytes: Arc<AtomicUsize>,
    bytes: usize,
}

impl Drop for DeferredUploadReservation {
    fn drop(&mut self) {
        self.reserved_bytes.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

#[derive(Debug, Default)]
struct WaitState {
    pending: Vec<JoinHandle<Result<()>>>,
    first_error: Option<String>,
}

/// Collects background single-PUT uploads started during [`ObjectWriter`]
/// shutdown so a caller can overlap data-file upload latency with pre-commit
/// catch-up and manifest staging, then enforce a strict durability barrier
/// before publishing the manifest.
///
/// [`Self::wait_all`] is cancel-safe, idempotent, and error-sticky across
/// commit retries: if a custom `CommitHandler` returns `CommitConflict`
/// without polling (or after partially polling) the barrier, subsequent retry
/// attempts still await every remaining upload and observe any recorded error.
#[derive(Clone, Debug)]
pub struct PendingSinglePutCollector {
    tasks: Arc<Mutex<Vec<JoinHandle<Result<()>>>>>,
    wait_state: Arc<tokio::sync::Mutex<WaitState>>,
    reserved_bytes: Arc<AtomicUsize>,
    max_bytes: usize,
}

impl Default for PendingSinglePutCollector {
    fn default() -> Self {
        Self::with_budget(MAX_DEFERRED_SINGLE_PUT_BYTES)
    }
}

impl PendingSinglePutCollector {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a collector with an explicit aggregate in-flight byte budget.
    pub fn with_budget(max_bytes: usize) -> Self {
        Self {
            tasks: Arc::new(Mutex::new(Vec::new())),
            wait_state: Arc::new(tokio::sync::Mutex::new(WaitState::default())),
            reserved_bytes: Arc::new(AtomicUsize::new(0)),
            max_bytes,
        }
    }

    /// Returns `true` if no deferred single-PUT uploads were registered yet.
    pub fn is_empty(&self) -> bool {
        self.tasks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }

    /// Returns the number of payload bytes currently reserved by in-flight
    /// deferred uploads.
    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes.load(Ordering::Acquire)
    }

    fn try_reserve(&self, bytes: usize) -> Option<DeferredUploadReservation> {
        let mut current = self.reserved_bytes.load(Ordering::Acquire);
        loop {
            let next = current.checked_add(bytes)?;
            if next > self.max_bytes {
                return None;
            }
            match self.reserved_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(DeferredUploadReservation {
                        reserved_bytes: self.reserved_bytes.clone(),
                        bytes,
                    });
                }
                Err(actual) => current = actual,
            }
        }
    }

    fn push(&self, handle: JoinHandle<Result<()>>) {
        self.tasks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(handle);
    }

    /// Await all registered single-PUT uploads to completion.
    ///
    /// Every handle remains stored until its future resolves, so cancelling or
    /// dropping this future mid-flight never loses an unawaited upload. Once an
    /// upload fails, the error is retained so any subsequent `wait_all()` call
    /// on retry also returns `Err` instead of reporting success.
    pub async fn wait_all(&self) -> Result<()> {
        let mut state = self.wait_state.lock().await;
        {
            let mut newly_pushed = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
            state.pending.append(&mut *newly_pushed);
        }
        while let Some(last) = state.pending.last_mut() {
            let res = last.await;
            state.pending.pop();
            match res {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    if state.first_error.is_none() {
                        state.first_error = Some(err.to_string());
                    }
                }
                Err(join_err) => {
                    if state.first_error.is_none() {
                        state.first_error = Some(format!(
                            "deferred single-PUT upload task failed: {join_err}"
                        ));
                    }
                }
            }
        }
        if let Some(err) = &state.first_error {
            return Err(Error::io(err.clone()));
        }
        Ok(())
    }
}

pub fn max_upload_parallelism() -> usize {
    static MAX_UPLOAD_PARALLELISM: OnceLock<usize> = OnceLock::new();
    *MAX_UPLOAD_PARALLELISM.get_or_init(|| {
        std::env::var("LANCE_UPLOAD_CONCURRENCY")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(10)
    })
}

const MAX_AUTO_PART_SIZE: usize = 1024 * 1024 * 1024;

// Each tier spans 100 parts. After the first 20 increases, grow by 25 MiB
// per tier so 5 TiB fits in fewer than 10,000 S3 parts.
pub(crate) fn streaming_part_size(tier: usize) -> usize {
    let steps = 1 + tier.min(20) + 5 * tier.min(100).saturating_sub(20);
    (steps * INITIAL_UPLOAD_STEP)
        .min(MAX_AUTO_PART_SIZE)
        .max(initial_upload_size())
}

/// Upper bound on the bytes one multipart upload of `total_bytes` holds at
/// once, including in-flight parts, the last part retained by OpenDAL
/// until the next write or close, and the part being assembled.
pub fn upload_memory_bound_bytes(total_bytes: u64, constant_upload_size: bool) -> u64 {
    // Callers without a storage binding must budget for OpenDAL's extra part.
    upload_memory_bound_with_buffers(total_bytes, constant_upload_size, 2)
}

pub(crate) fn upload_memory_bound_with_buffers(
    total_bytes: u64,
    constant_upload_size: bool,
    buffered_parts: u64,
) -> u64 {
    let initial = initial_upload_size() as u64;
    let mut part_size = initial;
    if !constant_upload_size {
        let mut covered = 0u64;
        let mut tier = 0;
        while covered < total_bytes {
            part_size = streaming_part_size(tier) as u64;
            if part_size >= MAX_AUTO_PART_SIZE as u64 {
                break;
            }
            covered = covered.saturating_add(part_size.saturating_mul(100));
            tier += 1;
        }
    }
    part_size.saturating_mul((max_upload_parallelism() as u64).saturating_add(buffered_parts))
}

/// Maximum body size for a single S3 PUT: strictly less than 5 GiB.
/// AWS rejects single-PUT bodies of exactly 5 GiB (= 5 * 1024^3) with
/// `EntityTooLarge`, so we clamp `LANCE_INITIAL_UPLOAD_SIZE` one byte
/// below that threshold to keep the buffer-fills-to-clamp single-PUT
/// path safe. See lance#6750 for the related txn-file write fix.
pub(crate) const MAX_UPLOAD_PART_SIZE: usize = {
    let s3_max = 5_u64 * 1024 * 1024 * 1024 - 1;
    if s3_max < isize::MAX as u64 {
        s3_max as usize
    } else {
        isize::MAX as usize
    }
};

/// Clamps a requested upload part size to the valid [5MB, 5GB] range.
/// Returns the clamped value and whether clamping was necessary.
fn clamp_initial_upload_size(raw: usize) -> (usize, bool) {
    let clamped = raw.clamp(INITIAL_UPLOAD_STEP, MAX_UPLOAD_PART_SIZE);
    (clamped, clamped != raw)
}

pub fn initial_upload_size() -> usize {
    static LANCE_INITIAL_UPLOAD_SIZE: OnceLock<usize> = OnceLock::new();
    *LANCE_INITIAL_UPLOAD_SIZE.get_or_init(|| {
        let Some(raw) = std::env::var("LANCE_INITIAL_UPLOAD_SIZE")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
        else {
            return INITIAL_UPLOAD_STEP;
        };
        let (clamped, was_clamped) = clamp_initial_upload_size(raw);
        if was_clamped {
            // OnceLock caches the result, so this warning fires at most once per process.
            tracing::warn!(
                requested = raw,
                clamped,
                "LANCE_INITIAL_UPLOAD_SIZE must be between 5MB and 5GB; clamping to valid range"
            );
        }
        clamped
    })
}

#[derive(Clone, Copy)]
enum PublicationMode {
    Overwrite,
    Create,
    // Native S3 can enforce create-only PUTs but not multipart completion.
    CreateOnSinglePut,
}

/// Writer to an object in an object store.
///
/// If the object is small enough, the writer will upload the object in a single
/// PUT request. If the object is larger, the writer will create a multipart
/// upload and upload parts in parallel.
///
/// Parts stay in flight across writes and flushes. See
/// [`upload_memory_bound_bytes`] for how part growth, buffering and
/// `LANCE_UPLOAD_CONCURRENCY` affect the writer's memory footprint.
///
/// This implements the `AsyncWrite` trait.
pub struct ObjectWriter {
    state: UploadState,
    pub(crate) diagnostics: CopyDiagnostics,
    part_index: u16,
    path: Arc<Path>,
    cursor: usize,

    buffer: Vec<u8>,
    mode: PublicationMode,
    pending_single_puts: Option<PendingSinglePutCollector>,
}

#[derive(Debug, Clone, Default)]
pub struct WriteResult {
    pub size: usize,
    pub e_tag: Option<String>,
}

/// An object-store upload failure, annotated with what Lance was uploading.
///
/// `object_store` reports its own elapsed time, but its clock starts inside
/// `RetryContext::new`, which runs on the *first poll* of the request future.
/// The `elapsed` reported here is measured from the moment Lance handed the
/// request to the uploader, so the two together tell a slow request (both
/// durations agree) apart from one whose task sat unpolled before it ever
/// issued (this duration is much larger). That distinction is what identifies
/// runtime starvation as the cause of a whole-request timeout, and it is not
/// recoverable from the object-store error alone.
#[derive(Debug)]
struct UploadFailure {
    context: String,
    /// The kind `into_io_error` restores. Without it every contextualized
    /// failure would collapse to `ErrorKind::Other`, changing what callers
    /// matching on the kind observe.
    kind: io::ErrorKind,
    source: Box<dyn std::error::Error + Send + Sync>,
}

impl UploadFailure {
    /// Wraps an object store error.
    ///
    /// The `io::ErrorKind` is taken from the storage error conversion rather
    /// than a local copy of its mapping, and the error itself is kept as the
    /// source, so both callers matching on the kind and `Error::is_not_found`
    /// (which downcasts along the source chain) keep working.
    fn new(context: String, source: StorageError) -> Self {
        let mapped = io::Error::from(source);
        let kind = mapped.kind();
        let source: Box<dyn std::error::Error + Send + Sync> =
            match mapped.downcast::<StorageError>() {
                Ok(source) => Box::new(source),
                Err(mapped) => Box::new(mapped),
            };
        Self {
            context,
            kind,
            source,
        }
    }

    fn into_io_error(self) -> io::Error {
        let kind = self.kind;
        io::Error::new(kind, self)
    }
}

impl std::fmt::Display for UploadFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.context, self.source)
    }
}

impl std::error::Error for UploadFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.source.as_ref())
    }
}

type UploadResult<T> = std::result::Result<T, UploadFailure>;

fn upload_settings() -> String {
    format!(
        "LANCE_INITIAL_UPLOAD_SIZE={} bytes, LANCE_UPLOAD_CONCURRENCY={}",
        initial_upload_size(),
        max_upload_parallelism()
    )
}

enum UploadState {
    Started(Arc<dyn StorageBackend>),
    Writing(BoxFuture<'static, UploadResult<Box<dyn StorageWriter>>>),
    Streaming(Box<dyn StorageWriter>),
    Publishing(BoxFuture<'static, UploadResult<WriteResult>>),
    Done(WriteResult),
    Failed,
}

impl ObjectWriter {
    /// Creates a buffered writer. The backend validates multipart settings when streaming starts.
    pub async fn new(storage: &Storage, path: &Path) -> Result<Self> {
        // GooseFS must rename without replacing the destination for both
        // buffered and streaming writes to be atomic.
        let mode = match storage.builtin_physical_store_kind() {
            Some(BuiltinPhysicalStoreKind::GooseFs) => PublicationMode::Create,
            _ => PublicationMode::Overwrite,
        };
        Ok(Self {
            state: UploadState::Started(storage.backend()),
            diagnostics: CopyDiagnostics::default(),
            part_index: 0,
            cursor: 0,
            path: Arc::new(path.clone()),
            // Grow lazily while in UploadState::Started so small single-PUT objects
            // (manifests, transactions, small data files) avoid allocating a full
            // initial_upload_size() (5 MiB+) buffer up front.
            buffer: Vec::new(),
            mode,
            pending_single_puts: None,
        })
    }

    /// Bind a [`PendingSinglePutCollector`] directly to this writer so small
    /// single-PUT shutdowns can overlap upload I/O with commit preparation
    /// without ambient task-local state.
    pub fn with_pending_single_put_collector(
        mut self,
        collector: PendingSinglePutCollector,
    ) -> Self {
        self.pending_single_puts = Some(collector);
        self
    }

    pub(crate) fn with_create_on_single_put(mut self) -> Self {
        self.mode = PublicationMode::CreateOnSinglePut;
        self
    }

    fn send_buffer(&mut self) {
        let data = Bytes::from(std::mem::take(&mut self.buffer));
        let state = std::mem::replace(&mut self.state, UploadState::Failed);
        let path = self.path.clone();
        let diagnostics = self.diagnostics.clone();
        let index = self.part_index;
        let mode = match self.mode {
            PublicationMode::Create => WriteCondition::Create,
            PublicationMode::Overwrite | PublicationMode::CreateOnSinglePut => {
                WriteCondition::Overwrite
            }
        };
        self.part_index = self.part_index.saturating_add(1);
        self.state = UploadState::Writing(Box::pin(async move {
            let mut writer = match state {
                UploadState::Started(store) => diagnostics
                    .run(CopyOperation::CreateMultipart, store.writer(&path, mode))
                    .await
                    .map_err(|e| {
                        UploadFailure::new(
                            format!(
                                "failed to create multipart upload for {path} ({})",
                                upload_settings()
                            ),
                            e,
                        )
                    })?,
                UploadState::Streaming(writer) => writer,
                _ => unreachable!(),
            };
            let size = data.len();
            let operation = diagnostics.submit(CopyOperation::UploadPart { index, bytes: size });
            let started = Instant::now();
            let result = diagnostics
                .run_submitted(operation, writer.write(data))
                .await;
            diagnostics.collected(operation);
            if let Err(error) = result {
                if let Err(e) = writer.abort().await {
                    log::warn!("Aborting upload for {path}: {e}");
                }
                return Err(UploadFailure::new(
                    format!(
                        "multipart upload of part {index} ({size} bytes) to {path} failed after {:?} ({})",
                        started.elapsed(),
                        upload_settings()
                    ),
                    error,
                ));
            }
            Ok(writer)
        }));
    }

    fn poll_pending(&mut self, cx: &mut std::task::Context<'_>) -> Poll<io::Result<()>> {
        let result = match &mut self.state {
            UploadState::Writing(f) => {
                std::task::ready!(f.as_mut().poll(cx)).map(UploadState::Streaming)
            }
            UploadState::Publishing(f) => {
                std::task::ready!(f.as_mut().poll(cx)).map(UploadState::Done)
            }
            UploadState::Failed => {
                return Poll::Ready(Err(io::Error::other(format!(
                    "upload of {} failed or was aborted",
                    self.path
                ))));
            }
            _ => return Poll::Ready(Ok(())),
        };
        match result {
            Ok(next) => {
                self.state = next;
                Poll::Ready(Ok(()))
            }
            Err(error) => {
                self.state = UploadState::Failed;
                Poll::Ready(Err(error.into_io_error()))
            }
        }
    }

    /// Stop staging data. A publication already in progress cannot safely be aborted.
    pub async fn abort(&mut self) {
        let state = std::mem::replace(&mut self.state, UploadState::Failed);
        // Dropping a pending write cancels it. Awaiting it here can block
        // forever on the very backpressure that prompted cancellation.
        if let UploadState::Streaming(writer) = state
            && let Err(error) = writer.abort().await
        {
            log::warn!("Aborting upload for {}: {error}", self.path)
        }
    }

    fn publish(&mut self) {
        let state = std::mem::replace(&mut self.state, UploadState::Failed);
        let path = self.path.clone();
        let size = self.cursor;
        let diagnostics = self.diagnostics.clone();
        let mode = match self.mode {
            PublicationMode::Create | PublicationMode::CreateOnSinglePut => WriteCondition::Create,
            PublicationMode::Overwrite => WriteCondition::Overwrite,
        };
        let bytes = std::mem::take(&mut self.buffer);
        let single = matches!(state, UploadState::Started(_));
        let publish = async move {
            let start = Instant::now();
            let (stage, result) = match state {
                UploadState::Started(store) => (
                    "single PUT",
                    diagnostics
                        .run(
                            CopyOperation::SinglePut,
                            store.write(&path, bytes.into(), mode),
                        )
                        .await,
                ),
                UploadState::Streaming(writer) => (
                    "completing multipart upload",
                    diagnostics
                        .run(CopyOperation::CompleteMultipart, writer.finish())
                        .await,
                ),
                _ => unreachable!(),
            };
            result
                .map(|e_tag| WriteResult { size, e_tag })
                .map_err(|error| {
                    UploadFailure::new(
                        format!(
                            "{stage} of {path} failed after {:?} ({size} bytes, {})",
                            start.elapsed(),
                            upload_settings()
                        ),
                        error,
                    )
                })
        };
        if single
            && let Some(collector) = &self.pending_single_puts
            && let Ok(handle) = Handle::try_current()
            && let Some(reservation) = collector.try_reserve(size)
        {
            let join = handle.spawn(
                async move {
                    let _reservation = reservation;
                    publish
                        .await
                        .map(|_| ())
                        .map_err(|e| Error::io_source(Box::new(e)))
                }
                .in_current_span(),
            );
            collector.push(join);
            self.state = UploadState::Done(WriteResult { size, e_tag: None });
        } else {
            self.state = UploadState::Publishing(Box::pin(publish));
        }
    }
}

impl Drop for ObjectWriter {
    fn drop(&mut self) {
        if let UploadState::Streaming(writer) =
            std::mem::replace(&mut self.state, UploadState::Failed)
            && let Ok(handle) = Handle::try_current()
        {
            handle.spawn(writer.abort());
        }
    }
}

impl AsyncWrite for ObjectWriter {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        std::task::ready!(self.poll_pending(cx))?;
        if buf.is_empty() {
            return Poll::Ready(Ok(0));
        }
        if matches!(self.state, UploadState::Done(_)) {
            return Poll::Ready(Err(io::Error::other(format!(
                "cannot write to ObjectWriter for {} after shutdown",
                self.path
            ))));
        }
        if self.buffer.len() == initial_upload_size() {
            self.send_buffer();
            std::task::ready!(self.poll_pending(cx))?;
        }
        let n = buf.len().min(initial_upload_size() - self.buffer.len());
        let cursor = self.cursor.checked_add(n).ok_or_else(|| {
            io::Error::new(io::ErrorKind::FileTooLarge, "ObjectWriter cursor overflow")
        })?;
        if self.buffer.len() + n > self.buffer.capacity() {
            let desired = (self.buffer.capacity() * 2)
                .max(self.buffer.len() + n)
                .min(initial_upload_size());
            let extra = desired - self.buffer.len();
            self.buffer.reserve_exact(extra);
        }
        self.buffer.extend_from_slice(&buf[..n]);
        self.cursor = cursor;
        Poll::Ready(Ok(n))
    }

    fn poll_flush(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<io::Result<()>> {
        self.poll_pending(cx)
    }

    fn poll_shutdown(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<io::Result<()>> {
        std::task::ready!(self.poll_pending(cx))?;
        if matches!(self.state, UploadState::Done(_)) {
            return Poll::Ready(Ok(()));
        }
        if matches!(self.state, UploadState::Streaming(_)) && !self.buffer.is_empty() {
            self.send_buffer();
            std::task::ready!(self.poll_pending(cx))?;
        }
        self.publish();
        self.poll_pending(cx)
    }
}

#[async_trait]
impl Writer for ObjectWriter {
    async fn tell(&mut self) -> Result<usize> {
        Ok(self.cursor)
    }

    async fn shutdown(&mut self) -> Result<WriteResult> {
        // Propagated structurally rather than formatted into a message: every
        // failure from this writer already names the path, and stringifying it
        // would flatten the object store error out of the source chain.
        AsyncWriteExt::shutdown(self).await?;
        if let UploadState::Done(result) = &self.state {
            Ok(result.clone())
        } else {
            unreachable!()
        }
    }
}

mod staged;
pub use staged::StagedLocalOutput;

pub struct LocalWriter {
    path: Path,
    state: LocalWriteState,
    fsync: bool,
}

#[cfg(test)]
static INJECTED_CLOSE_FAILURE: std::sync::Mutex<Option<std::path::PathBuf>> =
    std::sync::Mutex::new(None);

pub(crate) fn close_file(file: std::fs::File, path: &std::path::Path) -> io::Result<()> {
    #[cfg(not(test))]
    let _ = path;

    let result = close_file_raw(file);

    #[cfg(test)]
    if result.is_ok() {
        let mut injected = INJECTED_CLOSE_FAILURE.lock().unwrap();
        if injected.as_deref() == Some(path) {
            *injected = None;
            return Err(io::Error::other("injected close failure"));
        }
    }

    result
}

#[cfg(target_family = "unix")]
fn close_file_raw(file: std::fs::File) -> io::Result<()> {
    use std::os::fd::IntoRawFd;

    nix::unistd::close(file.into_raw_fd()).map_err(|error| error.into())
}

#[cfg(target_family = "windows")]
fn close_file_raw(file: std::fs::File) -> io::Result<()> {
    use std::os::windows::io::IntoRawHandle;

    // SAFETY: `into_raw_handle` transfers ownership of the handle, and
    // `CloseHandle` consumes it exactly once.
    let result = unsafe { windows_sys::Win32::Foundation::CloseHandle(file.into_raw_handle()) };
    if result == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(not(any(target_family = "unix", target_family = "windows")))]
fn close_file_raw(file: std::fs::File) -> io::Result<()> {
    drop(file);
    Ok(())
}

#[derive(Default)]
enum LocalWriteState {
    Writing(Box<WritingState>),
    Finishing {
        size: usize,
        future: BoxFuture<'static, Result<WriteResult>>,
    },
    Done(WriteResult),
    #[default]
    Poisoned,
}

struct WritingState {
    writer: tokio::io::BufWriter<tokio::fs::File>,
    cursor: usize,
    /// Temp path that auto-deletes on drop. Set to `None` after `persist()`.
    temp_path: tempfile::TempPath,
    io_tracker: Arc<IOTracker>,
    /// The whole file is reported as a single `put`, so this covers everything
    /// from opening the file to it being durable under its final path. A writer
    /// dropped before `persist()` records nothing, like an aborted upload.
    metrics: IoMetricsGuard,
}

/// Buffer capacity for [`LocalWriter`] to coalesce small writes and 64-byte
/// alignment padding into fewer `spawn_blocking` `write(2)` syscalls.
const LOCAL_WRITER_BUFFER_CAPACITY: usize = 256 * 1024;

impl LocalWriter {
    pub fn new(
        file: tokio::fs::File,
        path: Path,
        temp_path: tempfile::TempPath,
        io_tracker: Arc<IOTracker>,
    ) -> Self {
        Self {
            path,
            fsync: false,
            state: LocalWriteState::Writing(Box::new(WritingState {
                writer: tokio::io::BufWriter::with_capacity(LOCAL_WRITER_BUFFER_CAPACITY, file),
                cursor: 0,
                temp_path,
                metrics: io_tracker.begin_io("put"),
                io_tracker,
            })),
        }
    }

    pub(crate) fn with_fsync(mut self, fsync: bool) -> Self {
        self.fsync = fsync;
        self
    }

    fn already_closed_err(path: &Path) -> io::Error {
        io::Error::other(format!(
            "cannot write to LocalWriter for {} after shutdown",
            path
        ))
    }

    fn poisoned_err(path: &Path) -> io::Error {
        io::Error::other(format!("LocalWriter for {} is in poisoned state", path))
    }

    async fn persist(
        file: tokio::fs::File,
        temp_path: tempfile::TempPath,
        final_path: Path,
        size: usize,
        fsync: bool,
        io_tracker: Arc<IOTracker>,
        metrics: IoMetricsGuard,
    ) -> Result<WriteResult> {
        let local_path = crate::local::to_local_path(&final_path);
        let persisted = async {
            if fsync {
                file.sync_all().await.map_err(|e| {
                    Error::io(format!(
                        "failed to sync temp file for {}: {}",
                        final_path, e
                    ))
                })?;
            }
            let file = file.into_std().await;
            let final_path_for_close = final_path.clone();

            tokio::task::spawn_blocking(move || -> Result<String> {
                close_file(file, std::path::Path::new(&local_path)).map_err(|e| {
                    Error::io(format!(
                        "failed to close temp file for {}: {}",
                        final_path_for_close, e
                    ))
                })?;

                let persist_error = |e| {
                    Error::io(format!(
                        "failed to persist temp file to {}: {}",
                        local_path, e
                    ))
                };
                #[cfg(windows)]
                let persist_path = crate::local::tempfile_path(std::path::Path::new(&local_path))
                    .map_err(persist_error)?;
                #[cfg(not(windows))]
                let persist_path = std::path::Path::new(&local_path);
                temp_path
                    .persist(persist_path)
                    .map_err(|e| persist_error(e.error))?;

                #[cfg(unix)]
                if fsync {
                    let parent = std::path::Path::new(&local_path).parent().ok_or_else(|| {
                        Error::io(format!("file {} has no parent directory", local_path))
                    })?;
                    std::fs::File::open(parent)
                        .and_then(|directory| directory.sync_all())
                        .map_err(|e| {
                            Error::io(format!(
                                "failed to sync parent directory of {}: {}",
                                local_path, e
                            ))
                        })?;
                }

                let metadata = std::fs::metadata(&local_path).map_err(|e| {
                    Error::io(format!("failed to read metadata for {}: {}", local_path, e))
                })?;
                Ok(get_etag(&metadata))
            })
            .await
            .map_err(|e| Error::io(format!("spawn_blocking failed: {}", e)))?
        }
        .await;

        metrics.record(&persisted, size as u64);
        let e_tag = persisted?;

        io_tracker.record_write("put", final_path, size as u64);

        Ok(WriteResult {
            size,
            e_tag: Some(e_tag),
        })
    }
}

impl AsyncWrite for LocalWriter {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> Poll<std::result::Result<usize, std::io::Error>> {
        if let LocalWriteState::Writing(state) = &mut self.state {
            if buf.len() > usize::MAX - state.cursor {
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::FileTooLarge,
                    format!("file size exceeds usize::MAX at offset {}", state.cursor),
                )));
            }
            let poll = Pin::new(&mut state.writer).poll_write(cx, buf);
            if let Poll::Ready(Ok(n)) = &poll {
                state.cursor += *n;
            }
            poll
        } else {
            Poll::Ready(Err(Self::already_closed_err(&self.path)))
        }
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<std::result::Result<usize, std::io::Error>> {
        if let LocalWriteState::Writing(state) = &mut self.state {
            let total_len = bufs
                .iter()
                .try_fold(0usize, |acc, slice| acc.checked_add(slice.len()));
            if total_len.is_none_or(|len| len > usize::MAX - state.cursor) {
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::FileTooLarge,
                    format!("file size exceeds usize::MAX at offset {}", state.cursor),
                )));
            }
            let poll = Pin::new(&mut state.writer).poll_write_vectored(cx, bufs);
            if let Poll::Ready(Ok(n)) = &poll {
                state.cursor += *n;
            }
            poll
        } else {
            Poll::Ready(Err(Self::already_closed_err(&self.path)))
        }
    }

    fn is_write_vectored(&self) -> bool {
        matches!(self.state, LocalWriteState::Writing(_))
    }

    fn poll_flush(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<std::result::Result<(), std::io::Error>> {
        if let LocalWriteState::Writing(state) = &mut self.state {
            Pin::new(&mut state.writer).poll_flush(cx)
        } else {
            Poll::Ready(Err(Self::already_closed_err(&self.path)))
        }
    }

    fn poll_shutdown(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<std::result::Result<(), std::io::Error>> {
        let mut_self = &mut *self;
        loop {
            match &mut mut_self.state {
                LocalWriteState::Writing(state) => {
                    match Pin::new(&mut state.writer).poll_shutdown(cx) {
                        Poll::Pending => return Poll::Pending,
                        Poll::Ready(Err(err)) => {
                            mut_self.state = LocalWriteState::Poisoned;
                            return Poll::Ready(Err(err));
                        }
                        Poll::Ready(Ok(())) => {}
                    }

                    // Write is complete, we can transition to persisting.
                    let LocalWriteState::Writing(state) =
                        std::mem::replace(&mut mut_self.state, LocalWriteState::Poisoned)
                    else {
                        unreachable!()
                    };
                    let size = state.cursor;
                    mut_self.state = LocalWriteState::Finishing {
                        size,
                        future: Box::pin(Self::persist(
                            state.writer.into_inner(),
                            state.temp_path,
                            mut_self.path.clone(),
                            size,
                            mut_self.fsync,
                            state.io_tracker,
                            state.metrics,
                        )),
                    };
                }
                LocalWriteState::Finishing { future, .. } => match future.poll_unpin(cx) {
                    Poll::Ready(Ok(result)) => mut_self.state = LocalWriteState::Done(result),
                    Poll::Ready(Err(e)) => {
                        mut_self.state = LocalWriteState::Poisoned;
                        return Poll::Ready(Err(io::Error::other(e)));
                    }
                    Poll::Pending => return Poll::Pending,
                },
                LocalWriteState::Done(_) => return Poll::Ready(Ok(())),
                LocalWriteState::Poisoned => {
                    return Poll::Ready(Err(Self::poisoned_err(&self.path)));
                }
            }
        }
    }
}

#[async_trait]
impl Writer for LocalWriter {
    async fn tell(&mut self) -> Result<usize> {
        match &mut self.state {
            LocalWriteState::Writing(state) => Ok(state.cursor),
            LocalWriteState::Finishing { size, .. } => Ok(*size),
            LocalWriteState::Done(result) => Ok(result.size),
            LocalWriteState::Poisoned => Err(Self::poisoned_err(&self.path).into()),
        }
    }

    fn needs_batch_flush(&self) -> bool {
        false
    }

    async fn shutdown(&mut self) -> Result<WriteResult> {
        AsyncWriteExt::shutdown(self).await.map_err(|e| {
            Error::io(format!(
                "failed to shutdown local writer for {}: {}",
                self.path, e
            ))
        })?;

        match &self.state {
            LocalWriteState::Done(result) => Ok(result.clone()),
            _ => unreachable!(),
        }
    }
}

// Based on object store's implementation.
pub fn get_etag(metadata: &std::fs::Metadata) -> String {
    let inode = get_inode(metadata);
    let size = metadata.len();
    let mtime = metadata
        .modified()
        .ok()
        .and_then(|mtime| mtime.duration_since(std::time::SystemTime::UNIX_EPOCH).ok())
        .unwrap_or_default()
        .as_micros();

    // Use an ETag scheme matching `object_store::local::LocalFileSystem`
    // (RFC 9110 quoted entity-tag, based on <https://httpd.apache.org/docs/2.2/mod/core.html#fileetag>).
    format!("\"{inode:x}-{mtime:x}-{size:x}\"")
}

#[cfg(unix)]
fn get_inode(metadata: &std::fs::Metadata) -> u64 {
    std::os::unix::fs::MetadataExt::ino(metadata)
}

#[cfg(not(unix))]
fn get_inode(_metadata: &std::fs::Metadata) -> u64 {
    0
}

#[cfg(test)]
mod tests {
    use crate::storage::{
        Metadata, ReadOptions, ReadResponse, Result as StorageResult, StatOptions, WriteCondition,
        WritePayload,
    };

    use rstest::rstest;
    use std::sync::Mutex;
    use std::time::Duration;
    use tokio::io::AsyncWriteExt;
    use tokio::sync::Semaphore;

    use super::*;

    /// Which stage of an upload the mock store rejects.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum FailAt {
        Nothing,
        CreateMultipart,
        PutPart,
        Complete,
        SinglePut,
    }

    /// What the mock store saw, so a test can assert on uploads that are still
    /// in flight as well as on the object they eventually assemble.
    #[derive(Debug)]
    struct UploadObservations {
        /// One permit per part upload that has begun. A test waits on this
        /// rather than sampling a counter: `write_all` and a non-waiting
        /// `flush` can both complete without ever returning `Pending`, so on a
        /// current-thread runtime the spawned upload tasks may not have run yet.
        started: Semaphore,
        /// `(part index, body)` in completion order. The index is recorded
        /// because it, not completion order, determines the assembled object.
        parts: Mutex<Vec<(usize, Vec<u8>)>>,
    }

    impl Default for UploadObservations {
        fn default() -> Self {
            Self {
                started: Semaphore::new(0),
                parts: Mutex::new(Vec::new()),
            }
        }
    }

    fn rejected(stage: &'static str) -> StorageError {
        StorageError::Io {
            status: None,
            retryable: true,
            source: format!("{stage} rejected by test").into(),
        }
    }

    #[derive(Debug)]
    struct FailingUpload {
        fail_at: FailAt,
        /// When set, a part upload does not resolve until the gate is given a
        /// permit, so a test can hold requests in flight.
        gate: Option<Arc<Semaphore>>,
        observations: Arc<UploadObservations>,
        next_part: usize,
        pending: tokio::task::JoinSet<StorageResult<()>>,
    }

    #[async_trait]
    impl crate::storage::StorageWriter for FailingUpload {
        async fn write(&mut self, data: bytes::Bytes) -> crate::storage::Result<()> {
            let fails = self.fail_at == FailAt::PutPart;
            let part = self.next_part;
            self.next_part += 1;
            let observations = self.observations.clone();
            let gate = self.gate.clone();
            let gated = gate.is_some();
            let write = async move {
                observations.started.add_permits(1);
                if let Some(gate) = gate {
                    gate.acquire_owned().await.unwrap().forget();
                }
                if fails {
                    return Err(rejected("part"));
                }
                observations
                    .parts
                    .lock()
                    .unwrap()
                    .push((part, data.to_vec()));
                Ok(())
            };
            if gated {
                self.pending.spawn(write);
                Ok(())
            } else {
                write.await
            }
        }
        async fn finish(mut self: Box<Self>) -> crate::storage::Result<Option<String>> {
            while let Some(result) = self.pending.join_next().await {
                result.unwrap()?;
            }
            if self.fail_at == FailAt::Complete {
                Err(rejected("complete"))
            } else {
                Ok(None)
            }
        }
        async fn abort(self: Box<Self>) -> crate::storage::Result<()> {
            Ok(())
        }
    }

    /// Rejects exactly one stage of an upload so each failure site can be
    /// exercised on its own, and optionally holds part uploads open.
    #[derive(Debug)]
    struct FailingUploadStore {
        fail_at: FailAt,
        gate: Option<Arc<Semaphore>>,
        observations: Arc<UploadObservations>,
    }

    impl FailingUploadStore {
        fn new(fail_at: FailAt) -> Self {
            Self {
                fail_at,
                gate: None,
                observations: Arc::new(UploadObservations::default()),
            }
        }

        /// Builds a store whose part uploads stay in flight until the returned
        /// gate is given permits.
        fn gated(fail_at: FailAt) -> (Self, Arc<Semaphore>) {
            let gate = Arc::new(Semaphore::new(0));
            let store = Self {
                fail_at,
                gate: Some(gate.clone()),
                observations: Arc::new(UploadObservations::default()),
            };
            (store, gate)
        }
    }

    impl std::fmt::Display for FailingUploadStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FailingUploadStore")
        }
    }

    #[async_trait]
    impl StorageBackend for FailingUploadStore {
        fn capabilities(&self) -> crate::storage::Capabilities {
            Default::default()
        }
        async fn write(
            &self,
            _location: &Path,
            _bytes: WritePayload,
            _opts: WriteCondition,
        ) -> StorageResult<Option<String>> {
            if self.fail_at == FailAt::SinglePut {
                Err(rejected("single put"))
            } else {
                Ok(None)
            }
        }
        async fn writer(
            &self,
            _location: &Path,
            _opts: WriteCondition,
        ) -> StorageResult<Box<dyn StorageWriter>> {
            if self.fail_at == FailAt::CreateMultipart {
                Err(rejected("create multipart"))
            } else {
                Ok(Box::new(FailingUpload {
                    fail_at: self.fail_at,
                    gate: self.gate.clone(),
                    observations: self.observations.clone(),
                    next_part: 0,
                    pending: tokio::task::JoinSet::new(),
                }))
            }
        }
        async fn stat(&self, _location: &Path, _options: StatOptions) -> StorageResult<Metadata> {
            unimplemented!()
        }
        async fn read(
            &self,
            _location: &Path,
            _options: ReadOptions,
        ) -> StorageResult<ReadResponse> {
            unimplemented!()
        }
        async fn delete(
            &self,
            _targets: &[crate::storage::DeleteTarget],
        ) -> crate::storage::Result<crate::storage::DeleteReport> {
            unimplemented!()
        }
        fn list(
            &self,
            _req: crate::storage::ListRequest,
        ) -> futures::stream::BoxStream<'static, crate::storage::Result<crate::storage::ListPage>>
        {
            unimplemented!()
        }
        async fn copy(&self, _from: &Path, _to: &Path, _opts: WriteCondition) -> StorageResult<()> {
            unimplemented!()
        }
        async fn rename(
            &self,
            _from: &Path,
            _to: &Path,
            _opts: WriteCondition,
        ) -> StorageResult<()> {
            unimplemented!()
        }
    }

    const FAILING_UPLOAD_PATH: &str = "part_7_invert.lance";

    /// Enough bytes for two full multipart parts, so a failing part has a
    /// sibling in flight. Derived from the configured part size rather than the
    /// default, since `LANCE_INITIAL_UPLOAD_SIZE` may raise it.
    fn two_parts() -> usize {
        initial_upload_size() * 2
    }

    /// Drives a write against a store that rejects `fail_at`, returning the
    /// error. The failure can surface either from a write or from shutdown
    /// depending on when the rejected request is reaped, so both are checked.
    async fn failing_upload(fail_at: FailAt, num_bytes: usize) -> io::Error {
        let store = Storage::memory().with_test_backend(Arc::new(FailingUploadStore::new(fail_at)));

        let mut writer = ObjectWriter::new(&store, &Path::from(FAILING_UPLOAD_PATH))
            .await
            .unwrap();
        let buf = vec![0u8; num_bytes];
        match writer.write_all(buf.as_slice()).await {
            Err(err) => err,
            Ok(()) => AsyncWriteExt::shutdown(&mut writer)
                .await
                .expect_err("upload should have failed"),
        }
    }

    #[tokio::test]
    async fn test_part_upload_failure_reports_upload_context() {
        let err = failing_upload(FailAt::PutPart, two_parts()).await;
        let message = err.to_string();

        assert!(
            message.contains("multipart upload of part"),
            "should name the failing stage: {message}"
        );
        assert!(
            message.contains(FAILING_UPLOAD_PATH),
            "should name the object: {message}"
        );
        assert!(
            message.contains(&format!("{} bytes", initial_upload_size())),
            "should report the body size: {message}"
        );
        assert!(
            message.contains("LANCE_INITIAL_UPLOAD_SIZE")
                && message.contains("LANCE_UPLOAD_CONCURRENCY"),
            "should report the knobs governing the request: {message}"
        );
        assert!(
            message.contains("part rejected by test"),
            "should keep the underlying object store error: {message}"
        );
    }

    // The elapsed time is the whole point of the added context: it is what tells
    // a slow request apart from one whose task was never polled.
    #[tokio::test]
    async fn test_part_upload_failure_reports_elapsed_time() {
        let err = failing_upload(FailAt::PutPart, two_parts()).await;
        let message = err.to_string();
        assert!(
            message.contains("failed after"),
            "should report how long the request took: {message}"
        );
    }

    #[tokio::test]
    async fn test_part_upload_failure_preserves_source_chain() {
        let err = failing_upload(FailAt::PutPart, two_parts()).await;

        let failure = err
            .get_ref()
            .expect("io error should carry the upload failure");
        let source = std::error::Error::source(failure)
            .expect("upload failure should expose the object store error");
        assert!(
            source.downcast_ref::<StorageError>().is_some(),
            "source should still be the storage error, got: {source}"
        );
    }

    /// Adding context must not flatten the `io::ErrorKind` that storage errors
    /// map to, since that kind is observable to callers.
    #[test]
    fn test_upload_failure_preserves_error_kind() {
        fn not_found() -> StorageError {
            StorageError::NotFound {
                path: FAILING_UPLOAD_PATH.to_string(),
                source: "not found".into(),
            }
        }

        let unwrapped = io::Error::from(not_found());
        assert_eq!(unwrapped.kind(), io::ErrorKind::NotFound);

        let wrapped =
            UploadFailure::new("part upload failed".to_string(), not_found()).into_io_error();
        assert_eq!(wrapped.kind(), unwrapped.kind());
    }

    /// `Writer::shutdown` is the public boundary most callers see. The storage
    /// error has to remain reachable through it, not be flattened into a
    /// message.
    #[tokio::test]
    async fn test_writer_shutdown_preserves_storage_source() {
        let store = Storage::memory()
            .with_test_backend(Arc::new(FailingUploadStore::new(FailAt::SinglePut)));
        let mut writer = ObjectWriter::new(&store, &Path::from(FAILING_UPLOAD_PATH))
            .await
            .unwrap();
        writer.write_all(&[0u8; 256]).await.unwrap();
        let err = Writer::shutdown(&mut writer).await.unwrap_err();

        let mut current: Option<&(dyn std::error::Error + 'static)> = Some(&err);
        let mut found_storage = false;
        while let Some(source) = current {
            if source.downcast_ref::<StorageError>().is_some() {
                found_storage = true;
                break;
            }
            current = source.source();
        }
        assert!(found_storage, "source chain was flattened: {err:?}");

        assert!(
            err.to_string().contains(FAILING_UPLOAD_PATH),
            "should still name the object: {err}"
        );
    }

    #[tokio::test]
    async fn test_create_multipart_failure_reports_upload_context() {
        let err = failing_upload(FailAt::CreateMultipart, two_parts()).await;
        let message = err.to_string();

        assert!(
            message.contains("failed to create multipart upload for"),
            "should name the failing stage: {message}"
        );
        assert!(
            message.contains(FAILING_UPLOAD_PATH),
            "should name the object: {message}"
        );
        assert!(
            message.contains("create multipart rejected by test"),
            "should keep the underlying object store error: {message}"
        );
    }

    #[tokio::test]
    async fn test_complete_multipart_failure_reports_upload_context() {
        let num_bytes = two_parts();
        let err = failing_upload(FailAt::Complete, num_bytes).await;
        let message = err.to_string();

        assert!(
            message.contains("completing multipart upload of"),
            "should name the failing stage: {message}"
        );
        assert!(
            message.contains(&format!("{num_bytes} bytes")),
            "should report how much had been written: {message}"
        );
        assert!(
            message.contains("complete rejected by test"),
            "should keep the underlying object store error: {message}"
        );
    }

    #[tokio::test]
    async fn test_single_put_failure_reports_upload_context() {
        // Below the multipart threshold, so shutdown takes the single-PUT path.
        let err = failing_upload(FailAt::SinglePut, 256).await;
        let message = err.to_string();

        assert!(
            message.contains("single PUT of"),
            "should name the failing stage: {message}"
        );
        assert!(
            message.contains(FAILING_UPLOAD_PATH),
            "should name the object: {message}"
        );
        assert!(
            message.contains("256 bytes"),
            "should report the body size: {message}"
        );
        assert!(
            message.contains("single put rejected by test"),
            "should keep the underlying object store error: {message}"
        );
    }

    /// Released permits, comfortably above the part count of any test here so
    /// no test depends on the exact number of parts a payload produces.
    const GATE_RELEASE: usize = 64;

    /// How long a flush is allowed to take before it counts as waiting. A flush
    /// that does not wait resolves immediately; this bound only has to be short
    /// of the test harness timeout.
    const FLUSH_BOUND: Duration = Duration::from_secs(10);

    /// Blocks until a part upload has begun, so the assertions that follow are
    /// made against a request that is genuinely in flight.
    async fn await_part_in_flight(observations: &UploadObservations) {
        tokio::time::timeout(FLUSH_BOUND, observations.started.acquire())
            .await
            .expect("a part upload should have started")
            .unwrap()
            .forget();
    }

    #[tokio::test]
    async fn test_flush_does_not_wait_for_in_flight_parts() {
        let (store, gate) = FailingUploadStore::gated(FailAt::Nothing);
        let observations = store.observations.clone();
        let lance_store = Storage::memory().with_test_backend(Arc::new(store));

        let mut writer = ObjectWriter::new(&lance_store, &Path::from("gated.lance"))
            .await
            .unwrap();
        // Distinct bytes so a part landing out of order is detectable.
        let payload = (0..two_parts()).map(|i| i as u8).collect::<Vec<_>>();
        writer.write_all(payload.as_slice()).await.unwrap();
        await_part_in_flight(&observations).await;

        tokio::time::timeout(FLUSH_BOUND, AsyncWriteExt::flush(&mut writer))
            .await
            .expect("flush must not wait for in-flight part uploads")
            .unwrap();

        assert!(
            observations.parts.lock().unwrap().is_empty(),
            "no gated part may have completed before the gate opened"
        );

        gate.add_permits(GATE_RELEASE);
        let result = Writer::shutdown(&mut writer).await.unwrap();
        assert_eq!(result.size, payload.len());

        let mut parts = observations.parts.lock().unwrap().clone();
        parts.sort_by_key(|(part_idx, _)| *part_idx);
        let assembled = parts
            .into_iter()
            .flat_map(|(_, body)| body)
            .collect::<Vec<_>>();
        assert_eq!(
            assembled, payload,
            "parts must reassemble into the original bytes"
        );
    }

    #[tokio::test]
    async fn test_part_failure_after_flush_surfaces_at_shutdown() {
        let (store, gate) = FailingUploadStore::gated(FailAt::PutPart);
        let observations = store.observations.clone();
        let lance_store = Storage::memory().with_test_backend(Arc::new(store));

        let mut writer = ObjectWriter::new(&lance_store, &Path::from(FAILING_UPLOAD_PATH))
            .await
            .unwrap();
        writer
            .write_all(vec![0u8; two_parts()].as_slice())
            .await
            .unwrap();
        await_part_in_flight(&observations).await;
        // The parts are still gated, so nothing has failed yet and flush passes.
        AsyncWriteExt::flush(&mut writer).await.unwrap();

        // Now let them fail. Shutdown is the first place that can report it, so
        // no longer waiting in flush must not lose the error.
        gate.add_permits(GATE_RELEASE);
        let err = AsyncWriteExt::shutdown(&mut writer)
            .await
            .expect_err("a failed part upload must still surface");
        let message = err.to_string();
        assert!(
            message.contains(FAILING_UPLOAD_PATH),
            "should name the object being written: {message}"
        );
    }

    #[rstest]
    #[case::empty(0, 0)]
    #[case::below_boundary(1, -1)]
    #[case::at_boundary(1, 0)]
    #[case::above_boundary(1, 16)]
    #[case::multipart_tail(2, 1)]
    #[tokio::test]
    async fn test_upload_size_boundaries(#[case] full_parts: usize, #[case] tail: isize) {
        let store = Storage::memory();
        let path = Path::from("round-trip.lance");
        let mut writer = ObjectWriter::new(&store, &path).await.unwrap();
        let size = (initial_upload_size() * full_parts)
            .checked_add_signed(tail)
            .unwrap();
        let payload = (0..size).map(|i| i as u8).collect::<Vec<_>>();

        let result = tokio::time::timeout(Duration::from_millis(500), async {
            writer.write_all(&payload).await.unwrap();
            Writer::shutdown(&mut writer).await.unwrap()
        })
        .await
        .expect("valid concurrency must not stall writes or shutdown");
        assert_eq!(result.size, payload.len());
        let persisted = store.read_one_all(&path).await.unwrap();
        assert_eq!(persisted.as_ref(), payload.as_slice());
    }

    #[rstest]
    #[case::single_put(1)]
    #[case::multipart_short_tail(initial_upload_size() + 1)]
    #[case::multipart_exact_multiple(initial_upload_size())]
    #[tokio::test]
    async fn test_write_after_shutdown(#[case] size: usize) {
        let store = Storage::memory();
        let path = Path::from("closed.lance");
        let mut writer = ObjectWriter::new(&store, &path).await.unwrap();
        let payload = vec![0x5a; size];
        writer.write_all(&payload).await.unwrap();
        let finalized = Writer::shutdown(&mut writer).await.unwrap();
        assert_eq!(finalized.size, size);

        let error = writer
            .write(b"x")
            .now_or_never()
            .expect("a write after shutdown must resolve immediately")
            .expect_err("a closed writer must reject bytes");
        assert_eq!(error.kind(), io::ErrorKind::Other);
        assert!(error.to_string().contains(path.as_ref()));
        assert_eq!(writer.write(&[]).now_or_never().unwrap().unwrap(), 0);
        assert_eq!(writer.tell().await.unwrap(), size);

        let repeated = Writer::shutdown(&mut writer).await.unwrap();
        assert_eq!(repeated.size, size);
        assert_eq!(repeated.e_tag, finalized.e_tag);
        let persisted = store.read_one_all(&path).await.unwrap();
        assert_eq!(persisted.as_ref(), payload.as_slice());
    }

    #[tokio::test]
    async fn test_shutdown_waits_for_tail() {
        let (store, gate) = FailingUploadStore::gated(FailAt::Nothing);
        let observations = store.observations.clone();
        let lance_store = Storage::memory().with_test_backend(Arc::new(store));
        let mut writer = ObjectWriter::new(&lance_store, &Path::from("gated-tail.lance"))
            .await
            .unwrap();
        let payload = (0..initial_upload_size() + 16)
            .map(|i| i as u8)
            .collect::<Vec<_>>();
        writer.write_all(&payload).await.unwrap();
        await_part_in_flight(&observations).await;

        assert!(futures::poll!(Box::pin(AsyncWriteExt::shutdown(&mut writer))).is_pending());
        assert!(matches!(writer.state, UploadState::Publishing(_)));
        gate.add_permits(GATE_RELEASE);
        let result = Writer::shutdown(&mut writer).await.unwrap();
        assert_eq!(result.size, payload.len());
        let mut parts = observations.parts.lock().unwrap().clone();
        parts.sort_by_key(|(part_idx, _)| *part_idx);
        assert_eq!(parts.len(), 2);
        let assembled = parts
            .into_iter()
            .flat_map(|(_, body)| body)
            .collect::<Vec<_>>();
        assert_eq!(assembled, payload);
    }

    #[tokio::test]
    async fn test_write() {
        let store = Storage::memory();

        let mut object_writer = ObjectWriter::new(&store, &Path::from("/foo"))
            .await
            .unwrap();
        assert_eq!(object_writer.tell().await.unwrap(), 0);

        let buf = vec![0; 256];
        assert_eq!(object_writer.write(buf.as_slice()).await.unwrap(), 256);
        assert_eq!(object_writer.tell().await.unwrap(), 256);

        assert_eq!(object_writer.write(buf.as_slice()).await.unwrap(), 256);
        assert_eq!(object_writer.tell().await.unwrap(), 512);

        assert_eq!(object_writer.write(buf.as_slice()).await.unwrap(), 256);
        assert_eq!(object_writer.tell().await.unwrap(), 256 * 3);

        let res = Writer::shutdown(&mut object_writer).await.unwrap();
        assert_eq!(res.size, 256 * 3);

        // Trigger multi part upload
        let mut object_writer = ObjectWriter::new(&store, &Path::from("/bar"))
            .await
            .unwrap();
        let buf = vec![0; INITIAL_UPLOAD_STEP / 3 * 2];
        for i in 0..5 {
            // Write more data to trigger the multipart upload
            // This should be enough to trigger a multipart upload
            object_writer.write_all(buf.as_slice()).await.unwrap();
            // Check the cursor
            assert_eq!(object_writer.tell().await.unwrap(), (i + 1) * buf.len());
        }
        let res = Writer::shutdown(&mut object_writer).await.unwrap();
        assert_eq!(res.size, buf.len() * 5);
    }

    #[tokio::test]
    async fn test_poll_write_progresses_after_uploads_drain() {
        let store = FailingUploadStore::new(FailAt::Nothing);
        let observations = store.observations.clone();
        let lance_store = Storage::memory().with_test_backend(Arc::new(store));
        let path = Path::from("drained.lance");
        let mut writer = ObjectWriter::new(&lance_store, &path).await.unwrap();
        let upload = lance_store
            .backend()
            .writer(&path, WriteCondition::default())
            .await
            .unwrap();

        // Construct the post-drain state directly, without a timing-dependent race.
        writer.state = UploadState::Streaming(upload);
        writer.buffer = vec![0; 32];
        let capacity = writer.buffer.capacity();
        writer.buffer.resize(capacity, 0);
        writer.cursor = capacity;

        let payload = [1; 16];
        let waker = futures::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(matches!(
            Pin::new(&mut writer).poll_write(&mut cx, &payload),
            Poll::Ready(Ok(n)) if n == payload.len()
        ));
        assert_eq!(writer.cursor, capacity + payload.len());

        let result = Writer::shutdown(&mut writer).await.unwrap();
        assert_eq!(result.size, capacity + payload.len());
        let mut parts = observations.parts.lock().unwrap().clone();
        parts.sort_by_key(|(part_idx, _)| *part_idx);
        let assembled = parts
            .into_iter()
            .flat_map(|(_, body)| body)
            .collect::<Vec<_>>();
        let mut expected = vec![0; capacity];
        expected.extend_from_slice(&payload);
        assert_eq!(assembled, expected);
    }

    #[tokio::test]
    async fn test_poll_write_empty_input() {
        let store = Storage::memory();
        let path = Path::from("empty.lance");
        let mut writer = ObjectWriter::new(&store, &path).await.unwrap();
        let waker = futures::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(matches!(
            Pin::new(&mut writer).poll_write(&mut cx, &[]),
            Poll::Ready(Ok(0))
        ));
        assert_eq!(writer.cursor, 0);

        let upload = store
            .backend()
            .writer(&path, WriteCondition::default())
            .await
            .unwrap();
        writer.state = UploadState::Streaming(upload);
        writer.buffer = vec![0; 32];
        writer.buffer.resize(writer.buffer.capacity(), 0);
        writer.cursor = writer.buffer.len();
        let cursor = writer.cursor;
        assert!(matches!(
            Pin::new(&mut writer).poll_write(&mut cx, &[]),
            Poll::Ready(Ok(0))
        ));
        assert_eq!(writer.cursor, cursor);
        writer.abort().await;
    }

    #[tokio::test]
    async fn writer_rejects_unrepresentable_destination_before_accepting_bytes() {
        let store = Storage::memory();
        let mut writer = ObjectWriter::new(&store, &Path::from("too-large"))
            .await
            .unwrap();
        writer.cursor = usize::MAX;
        let error = writer.write_all(b"x").await.unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::FileTooLarge);
        assert!(writer.buffer.is_empty());
        assert_eq!(writer.cursor, usize::MAX);

        let temp = tempfile::NamedTempFile::new().unwrap();
        let path = Path::from_filesystem_path(temp.path()).unwrap();
        let (file, temp_path) = temp.into_parts();
        let mut writer = LocalWriter::new(
            tokio::fs::File::from_std(file),
            path,
            temp_path,
            Arc::default(),
        );
        let LocalWriteState::Writing(state) = &mut writer.state else {
            unreachable!()
        };
        state.cursor = usize::MAX;
        let error = writer.write_all(b"x").await.unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::FileTooLarge);
        assert_eq!(writer.tell().await.unwrap(), usize::MAX);
    }

    #[tokio::test]
    async fn test_abort_write() {
        let store = Storage::memory();

        let mut object_writer = ObjectWriter::new(&store, &Path::from("/foo"))
            .await
            .unwrap();
        object_writer.abort().await;
        assert!(object_writer.write_all(b"x").await.is_err());

        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        object_writer.state = UploadState::Writing(Box::pin(async move {
            rx.await.unwrap();
            panic!("cancelled write resumed")
        }));
        assert!(futures::poll!(Box::pin(object_writer.abort())).is_ready());
        assert!(tx.is_closed());
    }

    #[tokio::test]
    async fn test_local_writer_shutdown() {
        let tmp = lance_core::utils::tempfile::TempStdDir::default();
        let file_path = tmp.join("test_local_writer.bin");
        let os_path = Path::from_absolute_path(&file_path).unwrap();
        let io_tracker = Arc::new(IOTracker::default());

        let named_temp = tempfile::NamedTempFile::new_in(&*tmp).unwrap();
        let temp_file_path = named_temp.path().to_owned();
        let (std_file, temp_path) = named_temp.into_parts();
        let file = tokio::fs::File::from_std(std_file);
        let mut writer = LocalWriter::new(file, os_path, temp_path, io_tracker.clone());

        let data = b"hello local writer";
        writer.write_all(data).await.unwrap();

        // Before shutdown, the final path should not exist
        assert!(!file_path.exists());
        // But the temp file should exist
        assert!(temp_file_path.exists());

        let result = Writer::shutdown(&mut writer).await.unwrap();
        assert_eq!(result.size, data.len());
        assert!(result.e_tag.is_some());
        assert!(!result.e_tag.as_ref().unwrap().is_empty());

        // After shutdown, the final path should exist and temp should be gone
        assert!(file_path.exists());
        assert!(!temp_file_path.exists());

        let stats = io_tracker.stats();
        assert_eq!(stats.write_iops, 1);
        assert_eq!(stats.written_bytes, data.len() as u64);
    }

    #[tokio::test]
    async fn test_local_writer_flush_failure_does_not_publish() {
        let tmp = lance_core::utils::tempfile::TempStdDir::default();
        let file_path = tmp.join("flush_failed.bin");
        let os_path = Path::from_absolute_path(&file_path).unwrap();
        let named_temp = tempfile::NamedTempFile::new_in(&*tmp).unwrap();
        let temp_file_path = named_temp.path().to_owned();
        let (temp_file, temp_path) = named_temp.into_parts();
        drop(temp_file);

        let read_only = std::fs::OpenOptions::new()
            .read(true)
            .open(&temp_file_path)
            .unwrap();
        let mut writer = LocalWriter::new(
            tokio::fs::File::from_std(read_only),
            os_path,
            temp_path,
            Arc::new(IOTracker::default()),
        );
        writer.write_all(b"data").await.unwrap();

        assert!(Writer::shutdown(&mut writer).await.is_err());
        assert!(!file_path.exists());
        assert!(!temp_file_path.exists());
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn test_local_writer_sync_failure_does_not_publish() {
        let tmp = lance_core::utils::tempfile::TempStdDir::default();
        let file_path = tmp.join("unsynced.bin");
        let os_path = Path::from_absolute_path(&file_path).unwrap();
        let named_temp = tempfile::NamedTempFile::new_in(&*tmp).unwrap();
        let temp_file_path = named_temp.path().to_owned();
        let (temp_file, temp_path) = named_temp.into_parts();
        drop(temp_file);

        let unsyncable = std::fs::OpenOptions::new()
            .write(true)
            .open("/dev/null")
            .unwrap();
        let mut writer = LocalWriter::new(
            tokio::fs::File::from_std(unsyncable),
            os_path,
            temp_path,
            Arc::new(IOTracker::default()),
        )
        .with_fsync(true);
        writer.write_all(b"data").await.unwrap();

        let error = Writer::shutdown(&mut writer).await.unwrap_err();
        assert!(error.to_string().contains("failed to sync temp file"));
        assert!(!file_path.exists());
        assert!(!temp_file_path.exists());
    }

    #[tokio::test]
    async fn test_local_writer_close_failure_does_not_publish() {
        let tmp = lance_core::utils::tempfile::TempStdDir::default();
        let file_path = tmp.join("close_failed.bin");
        let os_path = Path::from_absolute_path(&file_path).unwrap();
        let named_temp = tempfile::NamedTempFile::new_in(&*tmp).unwrap();
        let temp_file_path = named_temp.path().to_owned();
        let (std_file, temp_path) = named_temp.into_parts();
        let file = tokio::fs::File::from_std(std_file);
        let mut writer = LocalWriter::new(file, os_path, temp_path, Arc::new(IOTracker::default()))
            .with_fsync(true);
        writer.write_all(b"data").await.unwrap();

        *INJECTED_CLOSE_FAILURE.lock().unwrap() = Some(std::path::PathBuf::from(
            crate::local::to_local_path(&writer.path),
        ));

        let error = Writer::shutdown(&mut writer).await.unwrap_err();
        assert!(error.to_string().contains("failed to close temp file"));
        assert!(!file_path.exists());
        assert!(!temp_file_path.exists());
    }

    #[tokio::test]
    async fn test_local_writer_drop_cleans_up() {
        let tmp = lance_core::utils::tempfile::TempStdDir::default();
        let file_path = tmp.join("test_drop.bin");
        let os_path = Path::from_absolute_path(&file_path).unwrap();
        let io_tracker = Arc::new(IOTracker::default());

        let named_temp = tempfile::NamedTempFile::new_in(&*tmp).unwrap();
        let temp_file_path = named_temp.path().to_owned();
        let (std_file, temp_path) = named_temp.into_parts();
        let file = tokio::fs::File::from_std(std_file);
        let mut writer = LocalWriter::new(file, os_path, temp_path, io_tracker);

        writer.write_all(b"some data").await.unwrap();
        assert!(temp_file_path.exists());

        // Drop without shutdown should clean up the temp file
        drop(writer);
        assert!(!temp_file_path.exists());
        assert!(!file_path.exists());
    }

    #[test]
    fn clamp_initial_upload_size_below_min_is_clamped_up() {
        assert_eq!(clamp_initial_upload_size(0), (INITIAL_UPLOAD_STEP, true));
        assert_eq!(
            clamp_initial_upload_size(INITIAL_UPLOAD_STEP - 1),
            (INITIAL_UPLOAD_STEP, true)
        );
    }

    #[test]
    fn clamp_initial_upload_size_within_range_is_unchanged() {
        assert_eq!(
            clamp_initial_upload_size(INITIAL_UPLOAD_STEP),
            (INITIAL_UPLOAD_STEP, false)
        );
        assert_eq!(
            clamp_initial_upload_size(MAX_UPLOAD_PART_SIZE),
            (MAX_UPLOAD_PART_SIZE, false)
        );
        let mid = INITIAL_UPLOAD_STEP * 8; // 40MB, in range
        assert_eq!(clamp_initial_upload_size(mid), (mid, false));
    }

    #[test]
    fn clamp_initial_upload_size_above_max_is_clamped_down() {
        assert_eq!(
            clamp_initial_upload_size(MAX_UPLOAD_PART_SIZE + 1),
            (MAX_UPLOAD_PART_SIZE, true)
        );
        assert_eq!(
            clamp_initial_upload_size(usize::MAX),
            (MAX_UPLOAD_PART_SIZE, true)
        );
    }

    /// Regression for the foot-gun where `LANCE_INITIAL_UPLOAD_SIZE=5368709120`
    /// (exactly 5 GiB, Pucheng's setting) caused a single-PUT of 5 GiB on
    /// shutdown — which S3 rejects with `EntityTooLarge`. After tightening
    /// `MAX_UPLOAD_PART_SIZE` to 5 GiB - 1, raw 5 GiB must clamp DOWN.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn clamp_initial_upload_size_at_5gib_clamps_down() {
        let exactly_5_gib: usize = 5 * 1024 * 1024 * 1024;
        assert_eq!(
            clamp_initial_upload_size(exactly_5_gib),
            (MAX_UPLOAD_PART_SIZE, true)
        );
    }

    #[tokio::test]
    async fn get_etag_matches_local_storage_if_match() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("manifest.bin");
        std::fs::write(&file_path, b"hello lance").unwrap();

        let metadata = std::fs::metadata(&file_path).unwrap();
        let computed = get_etag(&metadata);

        let store = object_store::local::LocalFileSystem::new_with_prefix(dir.path()).unwrap();
        let path = object_store::path::Path::from("manifest.bin");
        let meta = object_store::ObjectStoreExt::head(&store, &path)
            .await
            .unwrap();
        assert_eq!(meta.e_tag.as_deref(), Some(computed.as_str()));

        let res = object_store::ObjectStore::get_opts(
            &store,
            &path,
            object_store::GetOptions {
                if_match: Some(computed),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(res.bytes().await.unwrap().as_ref(), b"hello lance");
    }

    #[tokio::test]
    async fn test_local_writer_vectored_write_tell_and_contents() {
        use std::io::IoSlice;

        let tmp = lance_core::utils::tempfile::TempStdDir::default();
        let file_path = tmp.join("vectored.bin");
        let os_path = Path::from_absolute_path(&file_path).unwrap();
        let io_tracker = Arc::new(IOTracker::default());

        let named_temp = tempfile::NamedTempFile::new_in(&*tmp).unwrap();
        let (std_file, temp_path) = named_temp.into_parts();
        let file = tokio::fs::File::from_std(std_file);
        let mut writer = LocalWriter::new(file, os_path, temp_path, io_tracker);

        let part1 = vec![0x11u8; 4096];
        let part2 = vec![0x22u8; 70_000]; // crosses internal 64 KiB BufWriter buffer
        let part3 = vec![0x33u8; 1234];
        let parts: [&[u8]; 3] = [&part1, &part2, &part3];
        let mut expected = Vec::new();
        expected.extend_from_slice(&part1);
        expected.extend_from_slice(&part2);
        expected.extend_from_slice(&part3);

        // Drain all slices via write_vectored, verifying tell() after every write.
        let mut part_idx = 0usize;
        let mut offset_in_part = 0usize;
        let mut total_written = 0usize;
        while part_idx < parts.len() {
            let mut slices = Vec::with_capacity(parts.len() - part_idx);
            slices.push(IoSlice::new(&parts[part_idx][offset_in_part..]));
            for part in &parts[(part_idx + 1)..] {
                slices.push(IoSlice::new(part));
            }
            let n = writer.write_vectored(&slices).await.unwrap();
            assert!(n > 0);
            total_written += n;
            assert_eq!(writer.tell().await.unwrap(), total_written);
            let mut advance = n;
            while part_idx < parts.len() && advance > 0 {
                let rem = parts[part_idx].len() - offset_in_part;
                if advance >= rem {
                    advance -= rem;
                    part_idx += 1;
                    offset_in_part = 0;
                } else {
                    offset_in_part += advance;
                    advance = 0;
                }
            }
        }

        assert_eq!(total_written, expected.len());
        Writer::shutdown(&mut writer).await.unwrap();

        let on_disk = std::fs::read(&file_path).unwrap();
        assert_eq!(on_disk.len(), expected.len());
        assert_eq!(on_disk, expected);
    }

    #[tokio::test]
    async fn test_object_writer_grows_initial_buffer_lazily() {
        let store = Storage::memory();
        let path = Path::from("small-object.lance");
        let mut writer = ObjectWriter::new(&store, &path).await.unwrap();

        // Opening a writer must not pre-allocate initial_upload_size() (5 MiB+).
        assert_eq!(writer.buffer.capacity(), 0);

        let payload = vec![0x5a_u8; 4096];
        writer.write_all(&payload).await.unwrap();
        assert_eq!(writer.buffer.len(), payload.len());
        assert!(
            writer.buffer.capacity() < initial_upload_size(),
            "expected lazy buffer capacity < {} bytes, got {}",
            initial_upload_size(),
            writer.buffer.capacity()
        );

        let result = Writer::shutdown(&mut writer).await.unwrap();
        assert_eq!(result.size, payload.len());

        let stored = store.read_one_all(&path).await.unwrap();
        assert_eq!(stored.as_ref(), payload.as_slice());
    }

    #[tokio::test]
    async fn test_object_writer_lazy_buffer_caps_at_initial_upload_size_for_multipart() {
        let store = Storage::memory();
        let path = Path::from("multipart-lazy.lance");
        let mut writer = ObjectWriter::new(&store, &path).await.unwrap();

        let part_size = initial_upload_size();
        let chunk = vec![0x3c_u8; 64 * 1024];
        let mut written = 0usize;
        // Write up to 1 byte below the multipart threshold in small chunks.
        while written + chunk.len() < part_size {
            writer.write_all(&chunk).await.unwrap();
            written += chunk.len();
            assert!(
                writer.buffer.capacity() <= part_size,
                "initial buffer capacity {} exceeded initial_upload_size {}",
                writer.buffer.capacity(),
                part_size
            );
        }
        let tail = vec![0x7e_u8; (part_size - written) + 128];
        writer.write_all(&tail).await.unwrap();
        let expected_len = written + tail.len();

        let result = Writer::shutdown(&mut writer).await.unwrap();
        assert_eq!(result.size, expected_len);

        let stored = store.read_one_all(&path).await.unwrap();
        assert_eq!(stored.len(), expected_len);
        assert!(stored[..written].iter().all(|&b| b == 0x3c));
        assert!(stored[written..].iter().all(|&b| b == 0x7e));
    }

    #[tokio::test]
    async fn test_deferred_upload_respects_aggregate_memory_budget() {
        let store = Storage::memory();
        let pending = PendingSinglePutCollector::new();
        let bytes = vec![0xab_u8; 1024 * 1024];

        for i in 0..32 {
            let mut writer = ObjectWriter::new(&store, &Path::from(format!("data/{i}.lance")))
                .await
                .unwrap()
                .with_pending_single_put_collector(pending.clone());
            writer.write_all(&bytes).await.unwrap();
            Writer::shutdown(&mut writer).await.unwrap();
            assert!(
                pending.reserved_bytes() <= MAX_DEFERRED_SINGLE_PUT_BYTES,
                "reserved bytes {} exceeded budget {}",
                pending.reserved_bytes(),
                MAX_DEFERRED_SINGLE_PUT_BYTES
            );
        }

        let in_flight = pending
            .tasks
            .lock()
            .unwrap()
            .iter()
            .filter(|task| !task.is_finished())
            .count();
        pending.wait_all().await.unwrap();

        assert!(
            in_flight * bytes.len() <= MAX_DEFERRED_SINGLE_PUT_BYTES,
            "in-flight deferred bytes {} exceeded budget {}",
            in_flight * bytes.len(),
            MAX_DEFERRED_SINGLE_PUT_BYTES
        );
        assert_eq!(pending.reserved_bytes(), 0);

        for i in 0..32 {
            let meta = store
                .stat(&Path::from(format!("data/{i}.lance")))
                .await
                .unwrap();
            assert_eq!(meta.size, bytes.len() as u64);
        }
    }

    #[tokio::test]
    async fn test_deferred_upload_falls_back_to_awaited_put_when_budget_exhausted() {
        let store = Storage::memory();
        let pending = PendingSinglePutCollector::with_budget(2048);
        let payload = vec![0xcd_u8; 1024];

        // Hold the entire 2048-byte budget with a manual reservation to simulate
        // stalled background uploads.
        let held = pending.try_reserve(2048).unwrap();
        assert_eq!(pending.reserved_bytes(), 2048);

        let path = Path::from("data/awaited_fallback.lance");
        let mut writer = ObjectWriter::new(&store, &path)
            .await
            .unwrap()
            .with_pending_single_put_collector(pending.clone());
        writer.write_all(&payload).await.unwrap();
        Writer::shutdown(&mut writer).await.unwrap();

        // Because the budget was exhausted, the write must have fallen back
        // to a synchronous awaited PUT instead of spawning a deferred task.
        assert!(pending.is_empty());
        let meta = store.stat(&path).await.unwrap();
        assert_eq!(meta.size, payload.len() as u64);

        // Releasing the reservation restores deferred capacity for future writes.
        drop(held);
        assert_eq!(pending.reserved_bytes(), 0);

        let path2 = Path::from("data/deferred_after_release.lance");
        let mut writer = ObjectWriter::new(&store, &path2)
            .await
            .unwrap()
            .with_pending_single_put_collector(pending.clone());
        writer.write_all(&payload).await.unwrap();
        Writer::shutdown(&mut writer).await.unwrap();
        assert!(!pending.is_empty());

        pending.wait_all().await.unwrap();
        assert_eq!(pending.reserved_bytes(), 0);
        let meta = store.stat(&path2).await.unwrap();
        assert_eq!(meta.size, payload.len() as u64);
    }

    #[tokio::test]
    async fn test_pending_collector_wait_all_is_cancel_safe_and_error_sticky() {
        let pending = PendingSinglePutCollector::new();
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        pending.push(tokio::spawn(async move {
            let _ = rx.await;
            Err(Error::io("injected deferred upload failure"))
        }));

        // Drop a wait_all() future mid-flight (simulating tokio::select! or
        // an aborted first attempt in a custom CommitHandler).
        let timed_out =
            tokio::time::timeout(std::time::Duration::from_millis(10), pending.wait_all()).await;
        assert!(timed_out.is_err());

        // Release the background upload and verify a subsequent wait_all()
        // still observes the failure and keeps returning Err on further retries.
        let _ = tx.send(());
        let first_err = pending.wait_all().await.unwrap_err();
        assert!(
            first_err
                .to_string()
                .contains("injected deferred upload failure")
        );
        let second_err = pending.wait_all().await.unwrap_err();
        assert!(
            second_err
                .to_string()
                .contains("injected deferred upload failure")
        );
    }
}
