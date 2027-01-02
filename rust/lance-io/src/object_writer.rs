// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::future::Future;
use std::io;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::Poll;
use std::time::Instant;

use crate::storage::Storage;
use crate::storage::copy_diagnostics::{CopyDiagnostics, CopyOperation, Operation};
use crate::storage::{
    Error as StorageError, MultipartUpload, Path, PutMode, PutResult, StorageBackend,
};
use bytes::Bytes;
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_derive::async_trait;
use tokio::io::{AsyncWrite, AsyncWriteExt};
use tokio::task::{JoinHandle, JoinSet};

use lance_core::{Error, Result};
use tracing::Instrument;

use crate::traits::Writer;
use crate::utils::tracking_store::{IOTracker, IoMetricsGuard};
use tokio::runtime::Handle;

/// Start at 5MB.
const INITIAL_UPLOAD_STEP: usize = 1024 * 1024 * 5;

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

/// Upper bound on the bytes one multipart upload of `total_bytes` holds at
/// once: the parts in flight plus the buffer being filled, each at the part
/// size the growth rule in `ObjectWriter::next_part_buffer` has reached by the
/// end of the upload.
pub fn upload_memory_bound_bytes(total_bytes: u64, constant_upload_size: bool) -> u64 {
    let initial = initial_upload_size() as u64;
    let step = INITIAL_UPLOAD_STEP as u64;
    let mut part_size = initial;
    if !constant_upload_size {
        let mut covered = 0u64;
        let mut tier = 0u64;
        while covered < total_bytes {
            part_size = initial.max((tier + 1) * step);
            covered = covered.saturating_add(part_size.saturating_mul(100));
            tier += 1;
        }
    }
    part_size.saturating_mul(max_upload_parallelism() as u64 + 1)
}

/// Maximum body size for a single S3 PUT: strictly less than 5 GiB.
/// AWS rejects single-PUT bodies of exactly 5 GiB (= 5 * 1024^3) with
/// `EntityTooLarge`, so we clamp `LANCE_INITIAL_UPLOAD_SIZE` one byte
/// below that threshold to keep the buffer-fills-to-clamp single-PUT
/// path safe. See lance#6750 for the related txn-file write fix.
const MAX_UPLOAD_PART_SIZE: usize = {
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

/// Writer to an object in an object store.
///
/// If the object is small enough, the writer will upload the object in a single
/// PUT request. If the object is larger, the writer will create a multipart
/// upload and upload parts in parallel.
///
/// Parts stay in flight across writes and flushes, so a writer can hold up to
/// `LANCE_UPLOAD_CONCURRENCY` part bodies in memory at once. With a large
/// `LANCE_INITIAL_UPLOAD_SIZE` that product is what bounds the writer's
/// footprint, not the part size alone.
///
/// This implements the `AsyncWrite` trait.
pub struct ObjectWriter {
    state: UploadState,
    pub(crate) diagnostics: CopyDiagnostics,
    path: Arc<Path>,
    cursor: usize,
    upload_parallelism: NonZeroUsize,
    buffer: Vec<u8>,
    single_put_mode: PutMode,
    pending_single_puts: Option<PendingSinglePutCollector>,
    // TODO: use constant size to support R2
    use_constant_size_upload_parts: bool,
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
    /// The `io::ErrorKind` is taken from `object_store`'s own conversion rather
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

    /// Wraps a failure that carries no object store error to map a kind from.
    fn from_task(context: String, source: tokio::task::JoinError) -> Self {
        Self {
            context,
            kind: io::ErrorKind::Other,
            source: Box::new(source),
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

/// Identifies a single part upload, for its failure message.
struct PartUpload {
    path: Arc<Path>,
    part_idx: u16,
    /// Concurrent part uploads, counting this one, when it was submitted.
    parts_in_flight: usize,
    /// The part size in effect, which is the buffer capacity this part was
    /// filled to. [`ObjectWriter::next_part_buffer`] grows the part size every
    /// 100 parts so one upload can cover a very large object within the
    /// 10,000-part limit, so on a long upload this is a multiple of
    /// `LANCE_INITIAL_UPLOAD_SIZE` rather than equal to it. A body smaller than
    /// this is the final flush.
    part_size: usize,
}

/// Describes the upload knobs in effect, for inclusion in failure messages.
///
/// Both are process-global and read from the environment, so a failure that is
/// sensitive to either is impossible to interpret without them. Note that
/// `LANCE_INITIAL_UPLOAD_SIZE` is the starting part size, not the size in
/// effect: see [`PartUpload::part_size`].
fn upload_settings() -> String {
    format!(
        "LANCE_INITIAL_UPLOAD_SIZE={} bytes, LANCE_UPLOAD_CONCURRENCY={}",
        initial_upload_size(),
        max_upload_parallelism()
    )
}

/// A single PUT of `data` to `path` with `mode`.
///
/// A create-only PUT is not idempotent. When its first attempt lands but the
/// response is lost (a timeout, a dropped connection or a 5xx after the store
/// accepted the body), the client's retry finds our own object and is refused.
/// So a refused create is confirmed against the object at the path: if it holds
/// exactly the bytes we sent, the write is ours and succeeded. Anything else
/// keeps the original error.
async fn put_single(
    store: &dyn StorageBackend,
    path: &Path,
    data: Bytes,
    mode: PutMode,
) -> crate::storage::Result<PutResult> {
    let is_create = matches!(mode, PutMode::Create);
    let error = match store.put_opts(path, data.clone().into(), mode.into()).await {
        Ok(result) => return Ok(result),
        Err(error) => error,
    };
    if !is_create
        || !matches!(
            error,
            StorageError::AlreadyExists { .. } | StorageError::Precondition { .. }
        )
    {
        return Err(error);
    }
    let Ok(existing) = store.get_opts(path, Default::default()).await else {
        return Err(error);
    };
    if existing.meta.size != data.len() as u64 {
        return Err(error);
    }
    let (e_tag, version) = (existing.meta.e_tag.clone(), existing.meta.version.clone());
    match existing.bytes().await {
        Ok(bytes) if bytes == data => Ok(PutResult {
            e_tag,
            version,
            extensions: Default::default(),
        }),
        _ => Err(error),
    }
}

enum UploadState {
    /// The writer has been opened but no data has been written yet. Will be in
    /// this state until the buffer is full or the writer is shut down.
    Started(Arc<dyn StorageBackend>),
    /// The writer is in the process of creating a multipart upload.
    CreatingUpload(BoxFuture<'static, UploadResult<Box<dyn MultipartUpload>>>),
    /// The writer is in the process of uploading parts.
    InProgress {
        part_idx: u16,
        upload: Box<dyn MultipartUpload>,
        futures: JoinSet<(Option<Operation>, UploadResult<()>)>,
    },
    /// The writer is in the process of uploading data in a single PUT request.
    /// This happens when shutdown is called before the buffer is full.
    PuttingSingle(BoxFuture<'static, UploadResult<WriteResult>>),
    /// The writer is in the process of completing the multipart upload.
    Completing(BoxFuture<'static, UploadResult<WriteResult>>),
    /// The writer has been shut down and all data has been written.
    Done(WriteResult),
}

/// Owns the upload until completion or the explicit error-path abort finishes.
struct PendingMultipartCompletion {
    upload: Option<Box<dyn MultipartUpload>>,
    path: Arc<Path>,
}

impl Drop for PendingMultipartCompletion {
    fn drop(&mut self) {
        if let Some(mut upload) = self.upload.take()
            && let Ok(handle) = Handle::try_current()
        {
            let path = self.path.clone();
            handle.spawn(async move {
                if let Err(error) = upload.abort().await
                    && !matches!(error, StorageError::NotFound { .. })
                {
                    tracing::warn!(
                        path = %path,
                        error = %error,
                        "Failed to abort multipart upload after cancelled completion"
                    );
                }
            });
        }
    }
}

/// Methods for state transitions.
impl UploadState {
    fn started_to_putting_single(
        &mut self,
        path: Arc<Path>,
        buffer: Vec<u8>,
        mode: PutMode,
        diagnostics: CopyDiagnostics,
    ) {
        // To get owned self, we temporarily swap with Done.
        let this = std::mem::replace(self, Self::Done(WriteResult::default()));
        *self = match this {
            Self::Started(store) => {
                tracing::Span::current().record("part_count", 1_u64);
                let started_at = Instant::now();
                let fut = async move {
                    let size = buffer.len();
                    let res = diagnostics
                        .run(
                            CopyOperation::SinglePut,
                            put_single(store.as_ref(), &path, buffer.into(), mode),
                        )
                        .await
                        .map_err(|source| {
                            UploadFailure::new(
                                format!(
                                    "single PUT of {path} failed after {:?} ({size} bytes, {})",
                                    started_at.elapsed(),
                                    upload_settings()
                                ),
                                source,
                            )
                        })?;
                    Ok(WriteResult {
                        size,
                        e_tag: res.e_tag,
                    })
                };
                Self::PuttingSingle(Box::pin(fut))
            }
            _ => unreachable!(),
        }
    }

    fn in_progress_to_completing(
        &mut self,
        path: Arc<Path>,
        bytes_written: usize,
        diagnostics: CopyDiagnostics,
    ) {
        // To get owned self, we temporarily swap with Done.
        let this = std::mem::replace(self, Self::Done(WriteResult::default()));
        *self = match this {
            Self::InProgress {
                upload,
                futures,
                part_idx,
            } => {
                debug_assert!(futures.is_empty());
                tracing::Span::current().record("part_count", part_idx as u64);
                let started_at = Instant::now();
                let completion = PendingMultipartCompletion {
                    upload: Some(upload),
                    path: path.clone(),
                };
                let fut = async move {
                    let mut completion = completion;
                    let upload = completion
                        .upload
                        .as_mut()
                        .expect("pending multipart upload");
                    let result = match diagnostics
                        .run(CopyOperation::CompleteMultipart, upload.complete())
                        .await
                    {
                        Ok(result) => Ok(WriteResult {
                            size: 0, // This will be set properly later.
                            e_tag: result.e_tag,
                        }),
                        Err(source) => {
                            let elapsed = started_at.elapsed();
                            if let Err(error) = upload.abort().await {
                                tracing::warn!(
                                    path = %path,
                                    error = %error,
                                    "Failed to abort multipart upload after completion error"
                                );
                            }
                            Err(UploadFailure::new(
                                format!(
                                    "completing multipart upload of {path} failed after {:?} \
                                 ({part_idx} parts, {bytes_written} bytes, {})",
                                    elapsed,
                                    upload_settings()
                                ),
                                source,
                            ))
                        }
                    };
                    drop(completion.upload.take());
                    result
                };
                Self::Completing(Box::pin(fut))
            }
            _ => unreachable!(),
        };
    }
}

fn effective_upload_parallelism(
    configured: usize,
    explicit_env: bool,
    memory_limit: Option<u64>,
    part_bytes: usize,
) -> usize {
    if explicit_env || configured == 0 {
        return configured;
    }
    let Some(limit) = lance_core::memory::constrained_cgroup_limit_bytes(memory_limit) else {
        return configured;
    };
    // Under constrained Linux cgroups (< 2 GiB), keep a single writer's
    // staging + in-flight multipart buffers within ~1/16 of the container
    // limit (2 in-flight parts = 15 MiB total at 256 MiB with 5 MiB parts,
    // down from 10 in-flight = 55 MiB). >= 2 GiB pods and uncapped hosts
    // keep full upload parallelism.
    let total_parts = (limit / 16) / (part_bytes.max(1) as u64);
    let in_flight = total_parts.saturating_sub(1).max(1) as usize;
    configured.min(in_flight)
}

/// Upload parallelism used by ObjectWriter and callers admitting its buffers.
#[doc(hidden)]
pub fn resolved_upload_parallelism() -> usize {
    effective_upload_parallelism(
        max_upload_parallelism(),
        std::env::var_os("LANCE_UPLOAD_CONCURRENCY").is_some(),
        lance_core::memory::cgroup_memory_limit_bytes(),
        initial_upload_size(),
    )
}

impl ObjectWriter {
    /// Creates a writer, rejecting `LANCE_UPLOAD_CONCURRENCY=0` before allocating
    /// an upload buffer or issuing any requests.
    pub async fn new(storage: &Storage, path: &Path) -> Result<Self> {
        Self::with_upload_parallelism(storage, path, resolved_upload_parallelism())
    }

    fn with_upload_parallelism(
        storage: &Storage,
        path: &Path,
        upload_parallelism: usize,
    ) -> Result<Self> {
        let upload_parallelism = NonZeroUsize::new(upload_parallelism).ok_or_else(|| {
            Error::invalid_input(format!(
                "LANCE_UPLOAD_CONCURRENCY must be greater than zero, got {upload_parallelism}"
            ))
        })?;
        Ok(Self {
            state: UploadState::Started(storage.backend()),
            diagnostics: CopyDiagnostics::default(),
            cursor: 0,
            upload_parallelism,
            path: Arc::new(path.clone()),
            // Grow lazily while in UploadState::Started so small single-PUT objects
            // (manifests, transactions, small data files) avoid allocating a full
            // initial_upload_size() (5 MiB+) buffer up front.
            buffer: Vec::new(),
            single_put_mode: PutMode::Overwrite,
            pending_single_puts: None,
            use_constant_size_upload_parts: storage.use_constant_size_upload_parts,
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

    fn current_part_capacity(&self) -> usize {
        match self.state {
            UploadState::Started(_) | UploadState::CreatingUpload(_) => initial_upload_size(),
            _ => self.buffer.capacity(),
        }
    }

    pub(crate) fn with_single_put_mode(mut self, mode: PutMode) -> Self {
        self.single_put_mode = mode;
        self
    }

    /// Returns the contents of `buffer` as a `Bytes` object and resets `buffer`.
    /// The new capacity of `buffer` is determined by the current part index.
    fn next_part_buffer(buffer: &mut Vec<u8>, part_idx: u16, constant_upload_size: bool) -> Bytes {
        let new_capacity = if constant_upload_size {
            // The store does not support variable part sizes, so use the initial size.
            initial_upload_size()
        } else {
            // Increase the upload size every 100 parts. This gives maximum part size of 2.5TB.
            initial_upload_size().max(((part_idx / 100) as usize + 1) * INITIAL_UPLOAD_STEP)
        };
        let new_buffer = Vec::with_capacity(new_capacity);
        let part = std::mem::replace(buffer, new_buffer);
        Bytes::from(part)
    }

    fn put_part(
        upload: &mut dyn MultipartUpload,
        buffer: Bytes,
        part: PartUpload,
        diagnostics: CopyDiagnostics,
    ) -> BoxFuture<'static, (Option<Operation>, UploadResult<()>)> {
        let body_size = buffer.len();
        log::debug!("MultipartUpload submitting part with {} bytes", body_size);
        // Stamped before the future is spawned so the reported duration covers
        // any time the task spent waiting to be polled, not just the request.
        let queued_at = Instant::now();
        let operation = diagnostics.submit(CopyOperation::UploadPart {
            index: part.part_idx,
            bytes: body_size,
        });
        let fut = diagnostics.in_scope(operation, || upload.put_part(buffer.into()));
        Box::pin(async move {
            let result = diagnostics
                .run_submitted(operation, fut)
                .await
                .map_err(|source| {
                    let PartUpload {
                        path,
                        part_idx,
                        parts_in_flight,
                        part_size,
                    } = part;
                    UploadFailure::new(
                        format!(
                            "multipart upload of part {part_idx} of {path} failed after {:?} \
                         ({body_size} bytes, part_size={part_size} bytes, \
                          parts_in_flight={parts_in_flight} at submission, {})",
                            queued_at.elapsed(),
                            upload_settings()
                        ),
                        source,
                    )
                });
            (operation, result)
        })
    }

    fn poll_tasks(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::result::Result<(), io::Error> {
        let mut_self = &mut *self;
        loop {
            match &mut mut_self.state {
                UploadState::Started(_) | UploadState::Done(_) => break,
                UploadState::CreatingUpload(fut) => match fut.poll_unpin(cx) {
                    Poll::Ready(Ok(mut upload)) => {
                        let mut futures = JoinSet::new();

                        // Read before the buffer is swapped out: while creating the
                        // upload, part 0 was filled to initial_upload_size().
                        let part_size = mut_self.current_part_capacity();
                        let data = Self::next_part_buffer(
                            &mut mut_self.buffer,
                            0,
                            mut_self.use_constant_size_upload_parts,
                        );
                        futures.spawn(Self::put_part(
                            upload.as_mut(),
                            data,
                            PartUpload {
                                path: mut_self.path.clone(),
                                part_idx: 0,
                                parts_in_flight: 1,
                                part_size,
                            },
                            mut_self.diagnostics.clone(),
                        ));

                        mut_self.state = UploadState::InProgress {
                            part_idx: 1, // We just used 0
                            futures,
                            upload,
                        };
                    }
                    Poll::Ready(Err(err)) => return Err(err.into_io_error()),
                    Poll::Pending => break,
                },
                UploadState::InProgress { futures, .. } => {
                    while let Poll::Ready(Some(res)) = futures.poll_join_next(cx) {
                        match res {
                            Ok((operation, result)) => {
                                mut_self.diagnostics.collected(operation);
                                result.map_err(UploadFailure::into_io_error)?;
                            }
                            Err(err) => {
                                return Err(UploadFailure::from_task(
                                    format!(
                                        "multipart upload task for {} did not complete",
                                        mut_self.path
                                    ),
                                    err,
                                )
                                .into_io_error());
                            }
                        }
                    }
                    break;
                }
                UploadState::PuttingSingle(fut) | UploadState::Completing(fut) => {
                    match fut.poll_unpin(cx) {
                        Poll::Ready(Ok(mut res)) => {
                            res.size = mut_self.cursor;
                            mut_self.state = UploadState::Done(res)
                        }
                        Poll::Ready(Err(err)) => return Err(err.into_io_error()),
                        Poll::Pending => break,
                    }
                }
            }
        }
        Ok(())
    }

    pub async fn abort(&mut self) {
        let state = std::mem::replace(&mut self.state, UploadState::Done(WriteResult::default()));
        if let UploadState::InProgress { mut upload, .. } = state {
            let _ = upload.abort().await;
        }
    }
}

impl Drop for ObjectWriter {
    fn drop(&mut self) {
        // If there is a multipart upload started but not finished, we should abort it.
        if matches!(self.state, UploadState::InProgress { .. }) {
            // Take ownership of the state.
            let state =
                std::mem::replace(&mut self.state, UploadState::Done(WriteResult::default()));
            if let UploadState::InProgress { mut upload, .. } = state
                && let Ok(handle) = Handle::try_current()
            {
                handle.spawn(async move {
                    let _ = upload.abort().await;
                });
            }
        }
    }
}

impl AsyncWrite for ObjectWriter {
    fn poll_write(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> std::task::Poll<std::result::Result<usize, std::io::Error>> {
        loop {
            self.as_mut().poll_tasks(cx)?;
            // Nothing would wake a Pending zero-length write.
            if buf.is_empty() {
                return Poll::Ready(Ok(0));
            }
            if matches!(self.state, UploadState::Done(_)) {
                return Poll::Ready(Err(io::Error::other(format!(
                    "cannot write to ObjectWriter for {} after shutdown",
                    self.path
                ))));
            }

            // Fill buffer up to remaining part capacity.
            let part_capacity = self.current_part_capacity();
            let remaining_capacity = part_capacity - self.buffer.len();
            let bytes_to_write = std::cmp::min(remaining_capacity, buf.len());
            let next = self.cursor.checked_add(bytes_to_write).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::FileTooLarge,
                    format!("object size exceeds usize::MAX at offset {}", self.cursor),
                )
            })?;
            if bytes_to_write > 0 && matches!(self.state, UploadState::Started(_)) {
                let new_len = self.buffer.len() + bytes_to_write;
                if new_len > self.buffer.capacity() {
                    // Grow lazily for small objects, but cap at part_capacity so
                    // part 0 never overshoots initial_upload_size().
                    let target_cap = if self.buffer.capacity() == 0 {
                        new_len.min(part_capacity)
                    } else {
                        self.buffer
                            .capacity()
                            .saturating_mul(2)
                            .max(new_len)
                            .min(part_capacity)
                    };
                    let additional = target_cap - self.buffer.len();
                    self.buffer.reserve_exact(additional);
                }
            }
            self.buffer.extend_from_slice(&buf[..bytes_to_write]);
            self.cursor = next;

            // Rust needs a little help to borrow self mutably and immutably at the same time
            // through a Pin.
            let mut_self = &mut *self;

            // Instantiate next request, if available.
            if part_capacity == mut_self.buffer.len() {
                match &mut mut_self.state {
                    UploadState::Started(store) => {
                        let path = mut_self.path.clone();
                        let store = store.clone();
                        let started_at = Instant::now();
                        let diagnostics = mut_self.diagnostics.clone();
                        let fut = Box::pin(async move {
                            diagnostics.run(CopyOperation::CreateMultipart, store.put_multipart(path.as_ref())).await.map_err(|source| {
                                    UploadFailure::new(
                                        format!(
                                            "failed to create multipart upload for {path} after {:?} ({})",
                                            started_at.elapsed(),
                                            upload_settings()
                                        ),
                                        source,
                                    )
                                })
                        });
                        self.state = UploadState::CreatingUpload(fut);
                    }
                    UploadState::InProgress {
                        upload,
                        part_idx,
                        futures,
                        ..
                    } if futures.len() < mut_self.upload_parallelism.get() => {
                        // Read before the buffer is swapped out: capacity is the
                        // part size this body was filled to, which grows as the
                        // upload progresses.
                        let part_size = mut_self.buffer.capacity();
                        let data = Self::next_part_buffer(
                            &mut mut_self.buffer,
                            *part_idx,
                            mut_self.use_constant_size_upload_parts,
                        );
                        let part = PartUpload {
                            path: mut_self.path.clone(),
                            part_idx: *part_idx,
                            parts_in_flight: futures.len() + 1,
                            part_size,
                        };
                        futures.spawn(
                            Self::put_part(
                                upload.as_mut(),
                                data,
                                part,
                                mut_self.diagnostics.clone(),
                            )
                            .instrument(tracing::Span::current()),
                        );
                        *part_idx += 1;
                    }
                    _ => {}
                }
            }

            self.as_mut().poll_tasks(cx)?;

            if bytes_to_write > 0 {
                return Poll::Ready(Ok(bytes_to_write));
            }

            // The final poll can reap parts or finish creating the upload after
            // the checks above, freeing buffer space or an upload slot. Retry
            // instead of returning Pending while progress is already possible.
            if self.buffer.len() < self.current_part_capacity()
                || matches!(&self.state, UploadState::InProgress { futures, .. }
                    if futures.len() < self.upload_parallelism.get())
            {
                continue;
            }
            return Poll::Pending;
        }
    }

    fn poll_flush(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::result::Result<(), std::io::Error>> {
        self.as_mut().poll_tasks(cx)?;

        match &self.state {
            UploadState::Started(_) | UploadState::Done(_) => Poll::Ready(Ok(())),
            UploadState::CreatingUpload(_)
            | UploadState::Completing(_)
            | UploadState::PuttingSingle(_) => Poll::Pending,
            // In-flight parts are spawned tasks, so the runtime drives them
            // whether or not this writer is polled again; `poll_tasks` above
            // only reaps them. Waiting for them here would serialize every part
            // upload behind the caller's next batch, because callers flush once
            // per batch. `poll_shutdown` still drains them before completing the
            // upload, which is the only point at which the object becomes
            // readable. Note this never flushed the tail buffer either, so it
            // was not a "all data has reached the destination" barrier to begin
            // with.
            UploadState::InProgress { .. } => Poll::Ready(Ok(())),
        }
    }

    fn poll_shutdown(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::result::Result<(), std::io::Error>> {
        loop {
            self.as_mut().poll_tasks(cx)?;

            // Rust needs a little help to borrow self mutably and immutably at the same time
            // through a Pin.
            let mut_self = &mut *self;
            match &mut mut_self.state {
                UploadState::Done(_) => return Poll::Ready(Ok(())),
                UploadState::CreatingUpload(_)
                | UploadState::PuttingSingle(_)
                | UploadState::Completing(_) => return Poll::Pending,
                UploadState::Started(_) => {
                    // If we didn't start a multipart upload, we can just do a single put.
                    let part = std::mem::take(&mut mut_self.buffer);
                    let path = mut_self.path.clone();
                    let mode = std::mem::take(&mut mut_self.single_put_mode);
                    let diagnostics = mut_self.diagnostics.clone();
                    if let Some(collector) = mut_self.pending_single_puts.as_ref()
                        && let Ok(handle) = Handle::try_current()
                        && let Some(reservation) = collector.try_reserve(part.len())
                    {
                        let size = part.len();
                        let this = std::mem::replace(
                            &mut mut_self.state,
                            UploadState::Done(WriteResult { size, e_tag: None }),
                        );
                        let UploadState::Started(store) = this else {
                            unreachable!();
                        };
                        tracing::Span::current().record("part_count", 1_u64);
                        let started_at = Instant::now();
                        let span = tracing::Span::current();
                        let join = handle.spawn(
                            async move {
                                let _reservation = reservation;
                                diagnostics
                                    .run(
                                        CopyOperation::SinglePut,
                                        put_single(store.as_ref(), &path, part.into(), mode),
                                    )
                                    .await
                                    .map_err(|source| {
                                        Error::io(
                                            UploadFailure::new(
                                                format!(
                                                    "single PUT of {path} failed after {:?} ({size} bytes, {})",
                                                    started_at.elapsed(),
                                                    upload_settings()
                                                ),
                                                source,
                                            )
                                            .to_string(),
                                        )
                                    })?;
                                Ok(())
                            }
                            .instrument(span),
                        );
                        collector.push(join);
                        return Poll::Ready(Ok(()));
                    }
                    mut_self
                        .state
                        .started_to_putting_single(path, part, mode, diagnostics);
                }
                UploadState::InProgress {
                    upload,
                    futures,
                    part_idx,
                } => {
                    // Flush final batch
                    if !mut_self.buffer.is_empty()
                        && futures.len() < mut_self.upload_parallelism.get()
                    {
                        // We can just use `take` since we don't need the buffer anymore.
                        let part_size = mut_self.buffer.capacity();
                        let data = Bytes::from(std::mem::take(&mut mut_self.buffer));
                        let part = PartUpload {
                            path: mut_self.path.clone(),
                            part_idx: *part_idx,
                            parts_in_flight: futures.len() + 1,
                            part_size,
                        };
                        // Counted like every other part so the part total
                        // reported when completing the upload is accurate.
                        *part_idx += 1;
                        futures.spawn(
                            Self::put_part(
                                upload.as_mut(),
                                data,
                                part,
                                mut_self.diagnostics.clone(),
                            )
                            .instrument(tracing::Span::current()),
                        );
                        // We need to go back to beginning of loop to poll the
                        // new feature and get the waker registered on the ctx.
                        continue;
                    }

                    // We handle the transition from in progress to completing here.
                    if futures.is_empty() {
                        // No task can wake this writer if the tail could not be submitted.
                        // Never report success while accepted bytes remain buffered.
                        if !mut_self.buffer.is_empty() {
                            return Poll::Ready(Err(io::Error::other(format!(
                                "cannot complete multipart upload of {}: {} bytes remain buffered \
                                 with no outstanding parts (LANCE_UPLOAD_CONCURRENCY={})",
                                mut_self.path,
                                mut_self.buffer.len(),
                                mut_self.upload_parallelism
                            ))));
                        }
                        let path = mut_self.path.clone();
                        let bytes_written = mut_self.cursor;
                        mut_self.state.in_progress_to_completing(
                            path,
                            bytes_written,
                            mut_self.diagnostics.clone(),
                        );
                    } else {
                        return Poll::Pending;
                    }
                }
            }
        }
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

/// Writes to a local file, staged and then persisted on [`Writer::shutdown`].
///
/// By default writes go through `tokio::fs::File`. The `local_writer_thread` storage option
/// switches to a dedicated writer thread, which is much faster for large sequential writes.
///
/// # Completion and error timing with the writer thread
///
/// With the writer thread enabled, `poll_flush` (and so `flush().await`) only means the data has
/// been queued for the thread, not that it has been written. A write error can therefore be
/// reported by a later `write`, `flush` or `shutdown` rather than by the call that queued the
/// data. The file is published only after `shutdown` has waited for the thread and synced, so
/// callers that finish with `Writer::shutdown` (as Lance's file writers, the Python writer's
/// `finish` and the Java writer's `close` all do) need no changes. Code that treats a successful
/// `flush` as proof the data reached the file must call `shutdown` to learn of failures.
///
/// Memory held per writer is bounded by the channel depth times the size of the caller's
/// writes, plus the chunk being filled and the one being written. Each chunk is a fresh
/// allocation that is freed once written, so an idle writer holds nothing beyond that.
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
    writer: LocalFileSink,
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

/// Locks a mutex, ignoring poisoning: the guarded data is plain state that stays valid even if
/// a holder panicked.
fn lock_ignore_poison<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

enum LocalFileSink {
    Tokio(tokio::io::BufWriter<tokio::fs::File>),
    Threaded(Box<ThreadedFile>),
}

impl LocalFileSink {
    fn new(file: tokio::fs::File, threaded: bool) -> Self {
        if threaded {
            match file.try_into_std() {
                Ok(std_file) => match ThreadedFile::new(std_file) {
                    Ok(t) => return Self::Threaded(Box::new(t)),
                    Err(std_file) => {
                        return Self::tokio(tokio::fs::File::from_std(std_file));
                    }
                },
                Err(file) => return Self::tokio(file),
            }
        }
        Self::tokio(file)
    }

    fn tokio(file: tokio::fs::File) -> Self {
        Self::Tokio(tokio::io::BufWriter::with_capacity(
            LOCAL_WRITER_BUFFER_CAPACITY,
            file,
        ))
    }

    /// The underlying file once the sink has been shut down.
    fn into_inner(self) -> io::Result<tokio::fs::File> {
        match self {
            Self::Tokio(w) => Ok(w.into_inner()),
            Self::Threaded(t) => t
                .finished
                .map(tokio::fs::File::from_std)
                .ok_or_else(|| io::Error::other("local writer sink was not shut down")),
        }
    }
}

impl AsyncWrite for LocalFileSink {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Tokio(w) => Pin::new(w).poll_write(cx, buf),
            Self::Threaded(t) => t.poll_write(cx, buf),
        }
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Tokio(w) => Pin::new(w).poll_write_vectored(cx, bufs),
            Self::Threaded(t) => {
                let first = bufs
                    .iter()
                    .find(|b| !b.is_empty())
                    .map_or(&[][..], |b| &**b);
                t.poll_write(cx, first)
            }
        }
    }

    fn is_write_vectored(&self) -> bool {
        match self {
            Self::Tokio(w) => w.is_write_vectored(),
            Self::Threaded(_) => false,
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Tokio(w) => Pin::new(w).poll_flush(cx),
            Self::Threaded(t) => t.poll_flush(cx),
        }
    }

    fn poll_shutdown(
        self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Tokio(w) => Pin::new(w).poll_shutdown(cx),
            Self::Threaded(t) => t.poll_shutdown(cx),
        }
    }
}

/// Number of chunks that may be queued for the writer thread. Together with the chunk being
/// filled and the one being written this bounds the memory held by a writer to a few multiples
/// of the chunk size.
const THREADED_CHANNEL_DEPTH: usize = 8;

/// A write failure recorded by the writer thread. `io::Error` is not `Clone`, so keep the kind
/// and message and rebuild an error for every later call.
type ThreadError = Option<(io::ErrorKind, String)>;

/// Writes buffers to a file on a dedicated thread, so the async caller only copies each
/// buffer into a `Vec` and sends it through a bounded channel.
///
/// `poll_flush` only guarantees the data has been handed to the thread. `poll_shutdown` waits for
/// the thread to write everything and return the file, so a later `sync_all` covers all data.
/// Dropping the sink without shutting it down closes the channel; the thread discards nothing
/// already queued, then exits and closes the file.
struct ThreadedFile {
    tx: tokio_util::sync::PollSender<Vec<u8>>,
    error: Arc<std::sync::Mutex<ThreadError>>,
    buf: Vec<u8>,
    done: Option<tokio::sync::oneshot::Receiver<std::fs::File>>,
    finished: Option<std::fs::File>,
}

impl ThreadedFile {
    /// Starts the writer thread. On failure to start it, gives the file back.
    fn new(file: std::fs::File) -> std::result::Result<Self, std::fs::File> {
        // The thread owns `file`; keep a duplicate so it can be handed back if spawning fails.
        let Ok(spare) = file.try_clone() else {
            return Err(file);
        };
        let (tx, mut rx) = tokio::sync::mpsc::channel::<Vec<u8>>(THREADED_CHANNEL_DEPTH);
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let error: Arc<std::sync::Mutex<ThreadError>> = Arc::default();
        let thread_error = error.clone();
        let spawned = std::thread::Builder::new()
            .name("lance-local-writer".into())
            .spawn(move || {
                use std::io::Write;
                let mut file = file;
                let mut failed = false;
                while let Some(chunk) = rx.blocking_recv() {
                    if !failed && let Err(e) = file.write_all(&chunk) {
                        *lock_ignore_poison(&thread_error) = Some((e.kind(), e.to_string()));
                        failed = true;
                    }
                }
                let _ = done_tx.send(file);
            });
        if spawned.is_err() {
            return Err(spare);
        }
        drop(spare);
        Ok(Self {
            tx: tokio_util::sync::PollSender::new(tx),
            error,
            buf: Vec::new(),
            done: Some(done_rx),
            finished: None,
        })
    }

    fn check_error(&self) -> io::Result<()> {
        match lock_ignore_poison(&self.error).as_ref() {
            Some((kind, msg)) => Err(io::Error::new(*kind, msg.clone())),
            None => Ok(()),
        }
    }

    fn stopped_err(&self) -> io::Error {
        self.check_error()
            .err()
            .unwrap_or_else(|| io::Error::other("local writer thread stopped"))
    }

    /// Sends the coalescing buffer to the writer thread, waiting for a free channel slot.
    fn poll_send_buf(&mut self, cx: &mut std::task::Context<'_>) -> Poll<io::Result<()>> {
        self.check_error()?;
        if self.buf.is_empty() {
            return Poll::Ready(Ok(()));
        }
        match self.tx.poll_reserve(cx) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(Err(_)) => return Poll::Ready(Err(self.stopped_err())),
            Poll::Ready(Ok(())) => {}
        }
        let chunk = std::mem::take(&mut self.buf);
        if self.tx.send_item(chunk).is_err() {
            return Poll::Ready(Err(self.stopped_err()));
        }
        Poll::Ready(Ok(()))
    }

    fn poll_write(
        &mut self,
        cx: &mut std::task::Context<'_>,
        data: &[u8],
    ) -> Poll<io::Result<usize>> {
        // Send a full buffer first. Waiting here is what bounds the memory: `buf` never
        // holds more than one chunk plus a single caller write.
        if self.buf.len() >= LOCAL_WRITER_BUFFER_CAPACITY {
            match self.poll_send_buf(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
                Poll::Ready(Ok(())) => {}
            }
        } else {
            self.check_error()?;
        }
        self.buf.extend_from_slice(data);
        Poll::Ready(Ok(data.len()))
    }

    fn poll_flush(&mut self, cx: &mut std::task::Context<'_>) -> Poll<io::Result<()>> {
        self.poll_send_buf(cx)
    }

    fn poll_shutdown(&mut self, cx: &mut std::task::Context<'_>) -> Poll<io::Result<()>> {
        match self.poll_send_buf(cx) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
            Poll::Ready(Ok(())) => {}
        }
        self.tx.close();
        if let Some(done) = self.done.as_mut() {
            match Pin::new(done).poll(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Ok(file)) => {
                    self.finished = Some(file);
                    self.done = None;
                }
                Poll::Ready(Err(_)) => {
                    return Poll::Ready(Err(io::Error::other("local writer thread panicked")));
                }
            }
        }
        Poll::Ready(self.check_error())
    }
}

impl LocalWriter {
    pub fn new(
        file: tokio::fs::File,
        path: Path,
        temp_path: tempfile::TempPath,
        io_tracker: Arc<IOTracker>,
    ) -> Self {
        Self::new_with_thread(file, path, temp_path, io_tracker, false)
    }

    pub(crate) fn new_with_thread(
        file: tokio::fs::File,
        path: Path,
        temp_path: tempfile::TempPath,
        io_tracker: Arc<IOTracker>,
        threaded: bool,
    ) -> Self {
        Self {
            path,
            fsync: false,
            state: LocalWriteState::Writing(Box::new(WritingState {
                writer: LocalFileSink::new(file, threaded),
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
                    let file = match state.writer.into_inner() {
                        Ok(file) => file,
                        Err(err) => return Poll::Ready(Err(err)),
                    };
                    mut_self.state = LocalWriteState::Finishing {
                        size,
                        future: Box::pin(Self::persist(
                            file,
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
        CopyOptions, GetOptions, GetResult, ListResult, ObjectMeta, PutMultipartOptions,
        PutOptions, PutPayload, PutResult, RenameOptions, Result as StorageResult, UploadPart,
    };
    use futures::stream::BoxStream;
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
        StorageError::Generic {
            store: "FailingUploadStore",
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
    }

    #[async_trait]
    impl MultipartUpload for FailingUpload {
        fn put_part(&mut self, data: PutPayload) -> UploadPart {
            let fails = self.fail_at == FailAt::PutPart;
            let part_idx = self.next_part;
            self.next_part += 1;
            let gate = self.gate.clone();
            let observations = self.observations.clone();
            Box::pin(async move {
                observations.started.add_permits(1);
                if let Some(gate) = gate {
                    // `forget` keeps the permit from being returned on drop, so
                    // adding N permits releases exactly N parts.
                    gate.acquire_owned().await.unwrap().forget();
                }
                if fails {
                    return Err(rejected("part"));
                }
                let body = data
                    .iter()
                    .flat_map(|chunk| chunk.iter().copied())
                    .collect();
                observations.parts.lock().unwrap().push((part_idx, body));
                Ok(())
            })
        }

        async fn complete(&mut self) -> StorageResult<PutResult> {
            if self.fail_at == FailAt::Complete {
                Err(rejected("complete"))
            } else {
                Ok(PutResult {
                    e_tag: None,
                    version: None,
                    extensions: Default::default(),
                })
            }
        }

        async fn abort(&mut self) -> StorageResult<()> {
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
        async fn put_opts(
            &self,
            _location: &Path,
            _bytes: PutPayload,
            _opts: PutOptions,
        ) -> StorageResult<PutResult> {
            if self.fail_at == FailAt::SinglePut {
                Err(rejected("single put"))
            } else {
                Ok(PutResult {
                    e_tag: None,
                    version: None,
                    extensions: Default::default(),
                })
            }
        }

        async fn put_multipart_opts(
            &self,
            _location: &Path,
            _opts: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>> {
            if self.fail_at == FailAt::CreateMultipart {
                Err(rejected("create multipart"))
            } else {
                Ok(Box::new(FailingUpload {
                    fail_at: self.fail_at,
                    gate: self.gate.clone(),
                    observations: self.observations.clone(),
                    next_part: 0,
                }))
            }
        }

        async fn get_opts(
            &self,
            _location: &Path,
            _options: GetOptions,
        ) -> StorageResult<GetResult> {
            unimplemented!()
        }

        async fn get_ranges(
            &self,
            _location: &Path,
            _ranges: &[std::ops::Range<u64>],
        ) -> StorageResult<Vec<Bytes>> {
            unimplemented!()
        }

        fn delete_stream(
            &self,
            _locations: BoxStream<'static, StorageResult<Path>>,
        ) -> BoxStream<'static, StorageResult<Path>> {
            unimplemented!()
        }

        fn list(&self, _prefix: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            unimplemented!()
        }

        fn list_with_offset(
            &self,
            _prefix: Option<&Path>,
            _offset: &Path,
        ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            unimplemented!()
        }

        async fn list_with_delimiter(&self, _prefix: Option<&Path>) -> StorageResult<ListResult> {
            unimplemented!()
        }

        async fn list_paginated(
            &self,
            _prefix: Option<&str>,
            _options: crate::storage::PaginatedListOptions,
        ) -> StorageResult<crate::storage::PaginatedListResult> {
            unimplemented!()
        }

        async fn copy_opts(
            &self,
            _from: &Path,
            _to: &Path,
            _opts: CopyOptions,
        ) -> StorageResult<()> {
            unimplemented!()
        }

        async fn rename_opts(
            &self,
            _from: &Path,
            _to: &Path,
            _opts: RenameOptions,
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
            message.contains(&format!("part_size={} bytes", initial_upload_size())),
            "should report the part size in effect: {message}"
        );
        assert!(
            message.contains("parts_in_flight="),
            "should report upload concurrency in use: {message}"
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

    // `part_size` in the failure message is the live buffer capacity, which is
    // what makes it report the size actually in effect. The part size grows
    // every 100 parts, so on a long upload that diverges from
    // LANCE_INITIAL_UPLOAD_SIZE by a multiple; reporting only the configured
    // value would understate a late part by that factor. Reaching part 100
    // through the writer would mean allocating hundreds of MiB, so the growth
    // is asserted on the buffer the message reads from.
    #[test]
    fn test_part_buffer_capacity_tracks_grown_part_size() {
        let mut buffer = Vec::<u8>::with_capacity(initial_upload_size());
        assert_eq!(buffer.capacity(), initial_upload_size());

        let _ = ObjectWriter::next_part_buffer(&mut buffer, 0, false);
        assert_eq!(
            buffer.capacity(),
            initial_upload_size(),
            "early parts stay at the configured size"
        );

        let _ = ObjectWriter::next_part_buffer(&mut buffer, 100, false);
        assert_eq!(
            buffer.capacity(),
            initial_upload_size().max(2 * INITIAL_UPLOAD_STEP),
            "the part size has grown past the first step"
        );

        // A store pinned to constant part sizes never grows, so the reported
        // size stays equal to the configured one.
        let _ = ObjectWriter::next_part_buffer(&mut buffer, 100, true);
        assert_eq!(buffer.capacity(), initial_upload_size());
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

    #[test]
    fn test_zero_upload_parallelism_rejected() {
        let store = Storage::memory();
        let path = Path::from("zero-concurrency.lance");
        let error = ObjectWriter::with_upload_parallelism(&store, &path, 0)
            .err()
            .expect("zero concurrency must be rejected");

        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("LANCE_UPLOAD_CONCURRENCY"));
        assert!(error.to_string().contains("got 0"));
    }

    #[rstest]
    #[case::empty(0, 0)]
    #[case::below_boundary(1, -1)]
    #[case::at_boundary(1, 0)]
    #[case::above_boundary(1, 16)]
    #[case::multipart_tail(2, 1)]
    #[tokio::test]
    async fn test_upload_parallelism_round_trip(
        #[case] full_parts: usize,
        #[case] tail: isize,
        #[values(Some(1), None)] upload_parallelism: Option<usize>,
    ) {
        let store = Storage::memory();
        let path = Path::from("round-trip.lance");
        let mut writer = match upload_parallelism {
            Some(upload_parallelism) => {
                ObjectWriter::with_upload_parallelism(&store, &path, upload_parallelism).unwrap()
            }
            None => ObjectWriter::new(&store, &path).await.unwrap(),
        };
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
    async fn test_shutdown_waits_for_tail_at_concurrency_one() {
        let (store, gate) = FailingUploadStore::gated(FailAt::Nothing);
        let observations = store.observations.clone();
        let lance_store = Storage::memory().with_test_backend(Arc::new(store));
        let mut writer =
            ObjectWriter::with_upload_parallelism(&lance_store, &Path::from("gated-tail.lance"), 1)
                .unwrap();
        let payload = (0..initial_upload_size() + 16)
            .map(|i| i as u8)
            .collect::<Vec<_>>();
        writer.write_all(&payload).await.unwrap();
        await_part_in_flight(&observations).await;

        assert!(futures::poll!(Box::pin(AsyncWriteExt::shutdown(&mut writer))).is_pending());
        assert_eq!(writer.buffer.len(), 16);
        assert!(matches!(writer.state, UploadState::InProgress { .. }));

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
            .put_multipart_opts(&path, PutMultipartOptions::default())
            .await
            .unwrap();

        // Construct the post-drain state directly, without a timing-dependent race.
        writer.state = UploadState::InProgress {
            part_idx: 0,
            upload,
            futures: JoinSet::new(),
        };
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
            .put_multipart_opts(&path, PutMultipartOptions::default())
            .await
            .unwrap();
        writer.state = UploadState::InProgress {
            part_idx: 0,
            upload,
            futures: JoinSet::new(),
        };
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

    #[test]
    fn test_effective_upload_parallelism_respects_cgroup_and_env_override() {
        let mib = 1024 * 1024;
        let part = 5 * mib as usize;
        // Constrained cgroups (< 2 GiB) bound in-flight multipart upload buffers.
        assert_eq!(
            effective_upload_parallelism(10, false, Some(256 * mib), part),
            2
        );
        assert_eq!(
            effective_upload_parallelism(10, false, Some(512 * mib), part),
            5
        );
        assert_eq!(
            effective_upload_parallelism(10, false, Some(64 * mib), part),
            1
        );
        // >= 2 GiB production pods and uncapped hosts keep full parallelism.
        assert_eq!(
            effective_upload_parallelism(10, false, Some(2048 * mib), part),
            10
        );
        assert_eq!(
            effective_upload_parallelism(10, false, Some(4096 * mib), part),
            10
        );
        assert_eq!(effective_upload_parallelism(10, false, None, part), 10);
        // Explicit LANCE_UPLOAD_CONCURRENCY override and zero-validation stay untouched.
        assert_eq!(
            effective_upload_parallelism(10, true, Some(256 * mib), part),
            10
        );
        assert_eq!(
            effective_upload_parallelism(0, false, Some(256 * mib), part),
            0
        );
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
            let mut writer = ObjectWriter::with_upload_parallelism(
                &store,
                &Path::from(format!("data/{i}.lance")),
                1,
            )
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
        let mut writer = ObjectWriter::with_upload_parallelism(&store, &path, 1)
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
        let mut writer = ObjectWriter::with_upload_parallelism(&store, &path2, 1)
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

    fn pattern(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    fn local_writer_in(dir: &std::path::Path, threaded: bool) -> (LocalWriter, std::path::PathBuf) {
        let temp = tempfile::NamedTempFile::new_in(dir).unwrap();
        let final_path = dir.join("out.bin");
        let path = Path::from_absolute_path(&final_path).unwrap();
        let (file, temp_path) = temp.into_parts();
        let writer = LocalWriter::new_with_thread(
            tokio::fs::File::from_std(file),
            path,
            temp_path,
            Arc::default(),
            threaded,
        );
        (writer, final_path)
    }

    #[rstest]
    #[tokio::test]
    async fn test_local_writer_sink_roundtrip(#[values(false, true)] threaded: bool) {
        let dir = tempfile::tempdir().unwrap();
        let (mut writer, final_path) = local_writer_in(dir.path(), threaded);

        // Mix tiny writes, writes around the coalescing capacity, and multi-chunk writes.
        let sizes = [
            0,
            1,
            7,
            LOCAL_WRITER_BUFFER_CAPACITY - 1,
            LOCAL_WRITER_BUFFER_CAPACITY,
            LOCAL_WRITER_BUFFER_CAPACITY + 1,
            5 * LOCAL_WRITER_BUFFER_CAPACITY + 3,
            3,
        ];
        let mut expected = Vec::new();
        for size in sizes {
            let data = pattern(size);
            writer.write_all(&data).await.unwrap();
            expected.extend_from_slice(&data);
            // `tell` counts every accepted byte, even if still queued for the thread.
            assert_eq!(writer.tell().await.unwrap(), expected.len());
        }
        // Many small writes exercise coalescing.
        for i in 0..2000usize {
            let data = [(i % 251) as u8; 13];
            writer.write_all(&data).await.unwrap();
            expected.extend_from_slice(&data);
        }
        writer.flush().await.unwrap();
        assert_eq!(writer.tell().await.unwrap(), expected.len());
        Writer::shutdown(&mut writer).await.unwrap();

        assert_eq!(std::fs::read(&final_path).unwrap(), expected);
        assert_eq!(writer.tell().await.unwrap(), expected.len());
    }

    #[tokio::test]
    async fn test_local_writer_thread_vectored_write() {
        let dir = tempfile::tempdir().unwrap();
        let (mut writer, final_path) = local_writer_in(dir.path(), true);
        let (a, b) = (pattern(10), pattern(20));
        let mut expected = Vec::new();
        for bufs in [[&a[..], &b[..]], [&[][..], &a[..]]] {
            let slices = [io::IoSlice::new(bufs[0]), io::IoSlice::new(bufs[1])];
            let n = writer.write_vectored(&slices).await.unwrap();
            let mut joined = bufs[0].to_vec();
            joined.extend_from_slice(bufs[1]);
            expected.extend_from_slice(&joined[..n]);
            assert_eq!(writer.tell().await.unwrap(), expected.len());
        }
        Writer::shutdown(&mut writer).await.unwrap();
        assert_eq!(std::fs::read(&final_path).unwrap(), expected);
    }

    #[tokio::test]
    async fn test_local_writer_thread_propagates_write_error() {
        let dir = tempfile::tempdir().unwrap();
        let temp = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        let (_file, temp_path) = temp.into_parts();
        // A read-only handle makes every write(2) fail with EBADF.
        let read_only = std::fs::File::open(&temp_path).unwrap();
        let path = Path::from_absolute_path(dir.path().join("out.bin")).unwrap();
        let mut writer = LocalWriter::new_with_thread(
            tokio::fs::File::from_std(read_only),
            path,
            temp_path,
            Arc::default(),
            true,
        );

        // The failure happens on the writer thread, so it surfaces on a later call at the
        // latest on shutdown. It must never be swallowed.
        let data = pattern(2 * LOCAL_WRITER_BUFFER_CAPACITY);
        let mut failed = false;
        for _ in 0..64 {
            if writer.write_all(&data).await.is_err() {
                failed = true;
                break;
            }
        }
        let shutdown = Writer::shutdown(&mut writer).await;
        assert!(failed || shutdown.is_err());
        assert!(!dir.path().join("out.bin").exists());
    }

    #[rstest]
    #[tokio::test]
    async fn test_local_writer_drop_before_persist_removes_temp_file(
        #[values(false, true)] threaded: bool,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let (mut writer, final_path) = local_writer_in(dir.path(), threaded);
        writer
            .write_all(&pattern(3 * LOCAL_WRITER_BUFFER_CAPACITY))
            .await
            .unwrap();
        writer.flush().await.unwrap();
        drop(writer);

        assert!(!final_path.exists());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }
}
