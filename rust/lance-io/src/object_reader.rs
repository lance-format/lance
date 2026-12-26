// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fs::File;
use std::ops::Range;
use std::sync::Arc;

use crate::local::join_local_io;
#[cfg(windows)]
use crate::local::read_exact_at;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

use crate::storage::{
    Error as StorageError, GetOptions, GetResult, GetResultPayload, Path, Result as OSResult,
    StorageBackend,
};
use bytes::{Bytes, BytesMut};
use futures::{
    FutureExt, TryStreamExt,
    future::{BoxFuture, Shared},
    stream::{self, StreamExt},
};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::{Error, Result, error::CloneableError};
use tokio::sync::OnceCell;
use tracing::instrument;

use crate::{
    storage::DEFAULT_CLOUD_IO_PARALLELISM,
    storage::SnapshotGet,
    storage::hf_throttle::is_storage_huggingface_rate_limited,
    traits::{ByteStream, Reader, buffer_length, checked_usize, range_length},
};

mod streaming;
pub(crate) use streaming::{read_stream_with_meta, read_with_meta};

/// GetResult extension for adapters whose conditional options differ from the
/// object_store API. Returning an identifier does not imply support for using it.
#[derive(Clone, Copy)]
pub(crate) struct ConditionalGetSupport {
    pub(crate) has_if_match: bool,
    pub(crate) has_version: bool,
}

trait StaticGetRange {
    fn path(&self) -> &Path;
    fn get_range(&self) -> BoxFuture<'static, OSResult<GetResult>>;
}

/// A wrapper around an object store and a path that implements a static
/// get_range method by assuming self is stored in an Arc.
struct GetRequest {
    storage: Arc<dyn StorageBackend>,
    path: Path,
    options: GetOptions,
}

impl StaticGetRange for Arc<GetRequest> {
    fn path(&self) -> &Path {
        &self.path
    }

    fn get_range(&self) -> BoxFuture<'static, OSResult<GetResult>> {
        let store_and_path = self.clone();
        Box::pin(async move {
            store_and_path
                .storage
                .get_opts(&store_and_path.path, store_and_path.options.clone())
                .await
        })
    }
}

/// Object Reader
///
/// Object Store + Base Path
#[derive(Debug)]
pub struct CloudObjectReader {
    // Storage backend.
    pub storage: Arc<dyn StorageBackend>,
    // File path
    pub path: Path,
    // File size, if known.
    size: OnceCell<u64>,

    block_size: usize,
    io_parallelism: usize,
    download_retry_count: usize,
    observe_transport: bool,
    expected_generation: Option<(Arc<str>, u64)>,
    limit_range_body: bool,
}

impl DeepSizeOf for CloudObjectReader {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // Skipping object_store because there is no easy way to do that and it shouldn't be too big
        self.path.as_ref().deep_size_of_children(context)
    }
}

impl CloudObjectReader {
    /// Create an ObjectReader from URI
    pub fn new(
        storage: Arc<dyn StorageBackend>,
        path: Path,
        block_size: usize,
        known_size: Option<usize>,
        download_retry_count: usize,
    ) -> Result<Self> {
        Self::new_with_size_u64(
            storage,
            path,
            block_size,
            known_size.map(|size| size as u64),
            download_retry_count,
        )
    }

    pub(crate) fn new_with_size_u64(
        storage: Arc<dyn StorageBackend>,
        path: Path,
        block_size: usize,
        known_size: Option<u64>,
        download_retry_count: usize,
    ) -> Result<Self> {
        Ok(Self {
            storage,
            path,
            size: OnceCell::new_with(known_size),
            block_size,
            io_parallelism: DEFAULT_CLOUD_IO_PARALLELISM,
            download_retry_count,
            observe_transport: true,
            expected_generation: None,
            limit_range_body: false,
        })
    }

    /// Override the I/O parallelism this reader advertises.
    ///
    /// `Storage::open` / `open_with_size` pass their normalized effective
    /// parallelism (`LANCE_IO_THREADS` override applied, at least 1) so
    /// consumers that size concurrency windows off the reader honor the
    /// configured request limit instead of the hardcoded cloud default.
    pub fn with_io_parallelism(mut self, io_parallelism: usize) -> Self {
        self.io_parallelism = io_parallelism;
        self
    }

    pub(crate) fn with_transport_stats(mut self, observe_transport: bool) -> Self {
        self.observe_transport = observe_transport;
        self
    }

    pub(crate) fn with_expected_generation(mut self, etag: &str, size: u64) -> Self {
        self.expected_generation = Some((etag.into(), size));
        self
    }

    pub(crate) fn with_range_body_limit(mut self, limit: bool) -> Self {
        self.limit_range_body = limit;
        self
    }

    fn get_range_observed(
        &self,
        range: Range<u64>,
        stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> BoxFuture<'static, OSResult<Bytes>> {
        if let Err(error) = buffer_length(&range) {
            return futures::future::ready(Err(error)).boxed();
        }
        let mut options = GetOptions {
            range: Some(range.clone()),
            ..Default::default()
        };
        if let Some((etag, _)) = &self.expected_generation {
            options.if_match = Some(etag.to_string());
            options.extensions.insert(SnapshotGet);
        }
        let get_request = Arc::new(GetRequest {
            storage: self.storage.clone(),
            path: self.path.clone(),
            options,
        });
        let download_retry_count = self.download_retry_count;
        let expected_range = self
            .expected_generation
            .as_ref()
            .map(|(_, size)| (*size, range.clone()));
        let expected_body = self
            .limit_range_body
            .then(|| ExpectedBody::Range(range.clone()));
        Box::pin(async move {
            do_get_with_outer_retry::<StorageError>(
                download_retry_count,
                get_request,
                expected_body,
                expected_range,
                move || format!("range {}..{}", range.start, range.end),
                stats,
            )
            .await
        })
    }

    fn get_all_observed(
        &self,
        stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> BoxFuture<'static, OSResult<Bytes>> {
        if let Some((_, size)) = &self.expected_generation {
            return self.get_range_observed(0..*size, stats);
        }
        let get_request = Arc::new(GetRequest {
            storage: self.storage.clone(),
            path: self.path.clone(),
            options: GetOptions::default(),
        });
        let download_retry_count = self.download_retry_count;
        Box::pin(async move {
            do_get_with_outer_retry::<StorageError>(
                download_retry_count,
                get_request,
                None,
                None,
                || "read_all".to_string(),
                stats,
            )
            .await
        })
    }
}

// Retries for the initial request are handled by object store, but
// there are no retries for failures that occur during the streaming
// of the response body. Thus we add an outer retry loop here.
async fn do_with_retry<'a, O>(f: impl Fn() -> BoxFuture<'a, OSResult<O>> + Clone) -> OSResult<O> {
    do_with_retry_observed(f, None).await
}

async fn do_with_retry_observed<'a, O>(
    f: impl Fn() -> BoxFuture<'a, OSResult<O>> + Clone,
    stats: Option<&Arc<dyn IoStatsRecorder>>,
) -> OSResult<O> {
    let mut retries = 3;
    loop {
        let f = f.clone();
        match f().await {
            Ok(val) => return Ok(val),
            Err(err) => {
                if let Some(stats) = stats {
                    stats.record_cloud_reader_attempt(0, true);
                }
                // OpenDAL owns the Hugging Face rate-limit response: it either
                // spent the retry budget or surfaced an over-limit Retry-After.
                // Repeating the request here would bypass that decision.
                if retries == 0 || is_storage_huggingface_rate_limited(&err) {
                    return Err(err);
                }
                retries -= 1;
            }
        }
    }
}

enum ExpectedBody {
    WholeObject(usize),
    Range(Range<u64>),
}

impl ExpectedBody {
    fn size(&self, result: &GetResult, path: &Path) -> Result<usize> {
        match self {
            Self::WholeObject(size)
                if result.meta.size == *size as u64 && result.range == (0..*size as u64) =>
            {
                Ok(*size)
            }
            Self::Range(range) if &result.range == range => Ok(buffer_length(range)?),
            Self::WholeObject(size) => Err(Error::invalid_input(format!(
                "object at '{path}' has {} bytes and response range {:?}, expected complete file of {size} bytes",
                result.meta.size, result.range
            ))),
            Self::Range(range) => Err(Error::io(format!(
                "object at '{path}' returned range {:?}, expected {range:?}",
                result.range
            ))),
        }
    }
}

// We have a separate retry loop here.  This is because object_store does not
// attempt retries on downloads that fail during streaming of the response body.
//
// However, this failure is pretty common (e.g. timeout) and we want to retry in these
// situations.  In addition, we provide additional logging information in these
// failures cases.
async fn do_get_with_outer_retry<E: From<StorageError> + From<Error>>(
    download_retry_count: usize,
    get_request: Arc<GetRequest>,
    expected_body: Option<ExpectedBody>,
    expected_range: Option<(u64, Range<u64>)>,
    desc: impl Fn() -> String,
    stats: Option<Arc<dyn IoStatsRecorder>>,
) -> std::result::Result<Bytes, E> {
    let mut retries = download_retry_count;
    loop {
        let get_request_clone = get_request.clone();
        let get_result = if expected_range.is_some() {
            // A rejected condition must fall back to the ordinary read path.
            get_request_clone.get_range().await
        } else {
            do_with_retry_observed(move || get_request_clone.get_range(), stats.as_ref()).await
        }
        .map_err(E::from)?;
        if let Some((size, range)) = &expected_range
            && (get_result.meta.e_tag != get_request.options.if_match
                || get_result.meta.size != *size
                || &get_result.range != range
                || get_result
                    .extensions
                    .get::<ConditionalGetSupport>()
                    .is_some_and(|support| !support.has_if_match))
        {
            return Err(StorageError::Precondition {
                path: get_request.path().to_string(),
                source: "could not establish the object generation for this range".into(),
            }
            .into());
        }
        let (mut body, body_bytes) = match &expected_body {
            Some(expected_body) => {
                // Check before allocating or consuming the response body.
                let size = expected_body.size(&get_result, get_request.path())?;
                let body = read_sized_body(get_result, size).await;
                let body_bytes = if stats.is_some() {
                    body.as_ref().map_or(0, |bytes| bytes.len() as u64)
                } else {
                    0
                };
                (body, body_bytes)
            }
            None => {
                buffer_length(&get_result.range).map_err(E::from)?;
                if stats.is_some() {
                    read_body_observed(get_result).await
                } else {
                    (get_result.bytes().await, 0)
                }
            }
        };
        if let Some((_, range)) = &expected_range
            && body
                .as_ref()
                .is_ok_and(|bytes| bytes.len() as u64 != range.end - range.start)
        {
            body = Err(Error::io(format!(
                "short read of object '{}' at range {range:?}",
                get_request.path()
            ))
            .into());
        }
        if let Some(stats) = &stats {
            stats.record_cloud_reader_attempt(body_bytes, body.is_err());
        }
        match body {
            Ok(bytes) => return Ok(bytes),
            Err(err) => {
                if retries == 0 {
                    log::warn!(
                        "Failed to download {} from {} after {} attempts.  This may indicate that cloud storage is overloaded or your timeout settings are too restrictive.  Error details: {:?}",
                        desc(),
                        get_request.path(),
                        download_retry_count,
                        err
                    );
                    return Err(err.into());
                }
                log::debug!(
                    "Retrying {} from {} (remaining retries: {}).  Error details: {:?}",
                    desc(),
                    get_request.path(),
                    retries,
                    err
                );
                retries -= 1;
            }
        }
    }
}

async fn read_body_observed(result: GetResult) -> (OSResult<Bytes>, u64) {
    #[cfg(not(target_arch = "wasm32"))]
    if matches!(&result.payload, GetResultPayload::File(..)) {
        let body = result.bytes().await;
        let observed = body.as_ref().map_or(0, |bytes| bytes.len() as u64);
        return (body, observed);
    }

    let range_hint =
        usize::try_from(result.range.end.saturating_sub(result.range.start)).unwrap_or_default();
    let mut stream = result.into_stream();
    let mut observed = 0_u64;

    let first = match stream.next().await {
        Some(Ok(chunk)) => chunk,
        Some(Err(error)) => return (Err(error), observed),
        None => return (Ok(Bytes::new()), observed),
    };
    observed = observed.saturating_add(first.len() as u64);

    let second = match stream.next().await {
        Some(Ok(chunk)) => chunk,
        Some(Err(error)) => return (Err(error), observed),
        None => return (Ok(first), observed),
    };
    observed = observed.saturating_add(second.len() as u64);
    let initial_len = first.len().saturating_add(second.len());

    let mut bytes = BytesMut::with_capacity(range_hint.max(initial_len));
    bytes.extend_from_slice(&first);
    bytes.extend_from_slice(&second);
    while let Some(chunk) = stream.next().await {
        let chunk = match chunk {
            Ok(chunk) => chunk,
            Err(error) => return (Err(error), observed),
        };
        observed = observed.saturating_add(chunk.len() as u64);
        bytes.extend_from_slice(&chunk);
    }
    (Ok(bytes.freeze()), observed)
}

// Keep the existing small-file buffer bounded even if a store returns a body
// inconsistent with its metadata. Body failures retain the download retry loop.
async fn read_sized_body(result: GetResult, size: usize) -> OSResult<Bytes> {
    let path = result.meta.location.clone();
    let mut stream = result.into_stream();
    let mut bytes = BytesMut::with_capacity(size);
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if chunk.len() > size - bytes.len() {
            return Err(Error::io(format!(
                "object body at '{path}' exceeds expected {size} bytes"
            ))
            .into());
        }
        bytes.extend_from_slice(&chunk);
    }
    if bytes.len() != size {
        return Err(Error::io(format!(
            "object body at '{path}' has {} bytes, expected {size}",
            bytes.len()
        ))
        .into());
    }
    Ok(bytes.freeze())
}

impl Reader for CloudObjectReader {
    fn path(&self) -> &Path {
        &self.path
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn io_parallelism(&self) -> usize {
        self.io_parallelism
    }

    /// Object/File Size.
    fn size(&self) -> BoxFuture<'_, OSResult<usize>> {
        Box::pin(async move { checked_usize(self.size_u64().await?) })
    }

    fn size_u64(&self) -> BoxFuture<'_, OSResult<u64>> {
        Box::pin(async move {
            self.size
                .get_or_try_init(|| async move {
                    let meta = do_with_retry(|| Box::pin(self.storage.head(&self.path))).await?;
                    Ok(meta.size)
                })
                .await
                .cloned()
        })
    }

    fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, OSResult<Bytes>> {
        self.get_range_u64(range.start as u64..range.end as u64)
    }

    #[instrument(level = "debug", skip(self))]
    fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, OSResult<Bytes>> {
        // Downloading a range is the same two layers as downloading the whole
        // object, so it goes through the same retry loop: `do_with_retry`
        // retries the request, and the outer loop retries a body that stops
        // partway.
        self.get_range_observed(range, None)
    }

    fn get_range_with_stats(
        &self,
        range: Range<usize>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, OSResult<Bytes>> {
        self.get_range_with_stats_u64(range.start as u64..range.end as u64, stats)
    }

    #[instrument(level = "debug", skip(self, stats))]
    fn get_range_with_stats_u64(
        &self,
        range: Range<u64>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, OSResult<Bytes>> {
        if self.observe_transport && stats.records_cloud_reader_attempts() {
            self.get_range_observed(range, Some(stats))
        } else {
            self.get_range_observed(range, None)
        }
    }

    #[instrument(level = "debug", skip_all)]
    fn get_all(&self) -> BoxFuture<'_, OSResult<Bytes>> {
        self.get_all_observed(None)
    }

    fn get_stream(&self) -> BoxFuture<'_, OSResult<ByteStream>> {
        if self.expected_generation.is_some() {
            return Box::pin(async move {
                Ok(stream::once(std::future::ready(Ok(self.get_all().await?))).boxed())
            });
        }
        let get_request = GetRequest {
            storage: self.storage.clone(),
            path: self.path.clone(),
            options: GetOptions::default(),
        };
        Box::pin(streaming::get_stream(
            get_request,
            self.download_retry_count,
        ))
    }

    fn get_range_stream(&self, range: Range<usize>) -> BoxFuture<'_, OSResult<ByteStream>> {
        self.get_range_stream_u64(range.start as u64..range.end as u64)
    }

    fn get_range_stream_u64(&self, range: Range<u64>) -> BoxFuture<'_, OSResult<ByteStream>> {
        if self.expected_generation.is_some() {
            return Box::pin(async move {
                Ok(stream::once(std::future::ready(Ok(self.get_range_u64(range).await?))).boxed())
            });
        }
        if let Err(error) = range_length(&range) {
            return futures::future::ready(Err(error)).boxed();
        }
        let get_request = GetRequest {
            storage: self.storage.clone(),
            path: self.path.clone(),
            options: GetOptions {
                range: Some(range),
                ..Default::default()
            },
        };
        Box::pin(streaming::get_stream(
            get_request,
            self.download_retry_count,
        ))
    }
}

#[derive(Debug)]
pub struct SmallReaderInner {
    path: Path,
    size: usize,
    observe_transport: bool,
    state: std::sync::Mutex<SmallReaderState>,
}

/// A reader for a file so small, we just eagerly read it all into memory.
///
/// When created, it represents a future that will read the whole file into memory.
///
/// On the first read call, it will start the read. Multiple threads can call read at the same time.
///
/// Once the read is complete, any thread can call read again to get the result.
#[derive(Clone, Debug)]
pub struct SmallReader {
    inner: Arc<SmallReaderInner>,
}

enum SmallReaderState {
    Pending {
        store: Arc<dyn StorageBackend>,
        download_retry_count: usize,
    },
    Loading(Shared<BoxFuture<'static, std::result::Result<Bytes, CloneableError>>>),
    Finished(std::result::Result<Bytes, CloneableError>),
}

impl std::fmt::Debug for SmallReaderState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pending { .. } => write!(f, "Pending"),
            Self::Loading(_) => write!(f, "Loading"),
            Self::Finished(Ok(data)) => {
                write!(f, "Finished({} bytes)", data.len())
            }
            Self::Finished(Err(err)) => {
                write!(f, "Finished({})", err.inner())
            }
        }
    }
}

impl SmallReader {
    pub fn new(
        store: Arc<dyn StorageBackend>,
        path: Path,
        download_retry_count: usize,
        size: usize,
    ) -> Self {
        Self::new_inner(store, path, download_retry_count, size, false)
    }

    pub(crate) fn new_with_transport_stats(
        store: Arc<dyn StorageBackend>,
        path: Path,
        download_retry_count: usize,
        size: usize,
    ) -> Self {
        // A SmallReader shares one whole-object download across all callers.
        // Attribute that download to the first observing caller; cached reads
        // do not represent another transport attempt.
        Self::new_inner(store, path, download_retry_count, size, true)
    }

    fn new_inner(
        store: Arc<dyn StorageBackend>,
        path: Path,
        download_retry_count: usize,
        size: usize,
        observe_transport: bool,
    ) -> Self {
        Self {
            inner: Arc::new(SmallReaderInner {
                path,
                size,
                observe_transport,
                state: std::sync::Mutex::new(SmallReaderState::Pending {
                    store,
                    download_retry_count,
                }),
            }),
        }
    }

    /// Admit a checkpoint length before exposing the reader to its caller.
    /// Ordinary known-size readers do not require this stricter contract.
    pub(crate) async fn open_with_expected_size(
        store: Arc<dyn StorageBackend>,
        path: Path,
        download_retry_count: usize,
        expected_size: usize,
    ) -> Result<Self> {
        let request = Arc::new(GetRequest {
            storage: store,
            path: path.clone(),
            options: GetOptions::default(),
        });
        // No caller can share the reader until validation succeeds. Propagate
        // the original error so storage can classify a length mismatch.
        let bytes = do_get_with_outer_retry::<Error>(
            download_retry_count,
            request,
            Some(ExpectedBody::WholeObject(expected_size)),
            None,
            || "read_all".to_string(),
            None,
        )
        .await?;
        Ok(Self {
            inner: Arc::new(SmallReaderInner {
                path,
                size: expected_size,
                observe_transport: false,
                state: std::sync::Mutex::new(SmallReaderState::Finished(Ok(bytes))),
            }),
        })
    }
}

impl SmallReaderInner {
    async fn wait(&self, stats: Option<Arc<dyn IoStatsRecorder>>) -> Result<Bytes> {
        let future = {
            let mut state = self.state.lock().unwrap();
            match &*state {
                SmallReaderState::Pending {
                    store,
                    download_retry_count,
                } => {
                    let store = store.clone();
                    let download_retry_count = *download_retry_count;
                    let path = self.path.clone();
                    let stats = self
                        .observe_transport
                        .then_some(stats)
                        .flatten()
                        .filter(|stats| stats.records_cloud_reader_attempts());
                    let future = async move {
                        let result = async {
                            let reader =
                                CloudObjectReader::new(store, path, 0, None, download_retry_count)?;
                            match stats {
                                Some(stats) => reader.get_all_observed(Some(stats)).await,
                                None => reader.get_all().await,
                            }
                            .map_err(Error::from)
                        }
                        .await;
                        result.map_err(CloneableError::new)
                    }
                    .boxed()
                    .shared();
                    *state = SmallReaderState::Loading(future.clone());
                    future
                }
                SmallReaderState::Loading(future) => future.clone(),
                SmallReaderState::Finished(result) => {
                    return result.clone().map_err(|err| err.into_inner());
                }
            }
        };

        let result = future.await;
        let result_to_return = result.clone().map_err(|err| err.into_inner());
        let mut state = self.state.lock().unwrap();
        if matches!(*state, SmallReaderState::Loading(_)) {
            *state = SmallReaderState::Finished(result);
        }
        result_to_return
    }

    fn slice(&self, bytes: Bytes, range: Range<usize>) -> OSResult<Bytes> {
        if range.start > range.end || range.start >= bytes.len() || range.end > bytes.len() {
            return Err(StorageError::Generic {
                store: "memory",
                source: format!(
                    "Invalid range {}..{} for object '{}' of size {} bytes",
                    range.start,
                    range.end,
                    self.path,
                    bytes.len()
                )
                .into(),
            });
        }
        Ok(bytes.slice(range))
    }
}

impl Reader for SmallReader {
    fn path(&self) -> &Path {
        &self.inner.path
    }

    fn block_size(&self) -> usize {
        64 * 1024
    }

    fn io_parallelism(&self) -> usize {
        1024
    }

    /// Object/File Size.
    fn size(&self) -> BoxFuture<'_, OSResult<usize>> {
        let size = self.inner.size;
        Box::pin(async move { Ok(size) })
    }

    fn try_get_range_sync(&self, range: Range<u64>) -> Option<OSResult<Bytes>> {
        let state = self.inner.state.try_lock().ok()?;
        let bytes = match &*state {
            SmallReaderState::Finished(Ok(bytes)) => bytes.clone(),
            _ => return None,
        };
        drop(state);
        let start = usize::try_from(range.start).ok()?;
        let end = usize::try_from(range.end).ok()?;
        Some(self.inner.slice(bytes, start..end))
    }

    fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, OSResult<Bytes>> {
        let inner = self.inner.clone();
        Box::pin(async move {
            let bytes = inner.wait(None).await.map_err(StorageError::from)?;
            inner.slice(bytes, range)
        })
    }

    fn get_range_with_stats(
        &self,
        range: Range<usize>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, OSResult<Bytes>> {
        let inner = self.inner.clone();
        Box::pin(async move {
            let bytes = inner.wait(Some(stats)).await.map_err(StorageError::from)?;
            inner.slice(bytes, range)
        })
    }

    fn get_all(&self) -> BoxFuture<'_, OSResult<Bytes>> {
        Box::pin(async move { self.inner.wait(None).await.map_err(StorageError::from) })
    }
}

pub(crate) fn stream_local_range(
    file: Arc<File>,
    path: Path,
    io_tracker: Arc<crate::utils::tracking_store::IOTracker>,
    range: Range<u64>,
    chunk_size: usize,
) -> ByteStream {
    stream::try_unfold(
        (file, path, io_tracker, range.start, range.end),
        move |state| async move {
            let (file, path, io_tracker, start, end) = state;
            if start >= end {
                return Ok(None);
            }

            let next = start.saturating_add(chunk_size as u64).min(end);
            let len = buffer_length(&(start..next))?;
            let file_clone = file.clone();
            let path_clone = path.clone();
            let num_bytes = len as u64;
            let metrics = io_tracker.begin_io("get");
            let result = join_local_io(tokio::task::spawn_blocking(move || {
                let mut buf = bytes::BytesMut::with_capacity(len);
                // Safety: buffer capacity matches the exact number of bytes we read below.
                unsafe { buf.set_len(len) };
                #[cfg(unix)]
                file_clone.read_exact_at(buf.as_mut(), start)?;
                #[cfg(windows)]
                read_exact_at(file_clone, buf.as_mut(), start)?;
                Ok::<_, std::io::Error>(buf.freeze())
            }))
            .await;
            metrics.record(&result, num_bytes);
            let bytes = result?;

            io_tracker.record_read("get_range_stream", path_clone, num_bytes, Some(start..next));

            Ok(Some((bytes, (file, path, io_tracker, next, end))))
        },
    )
    .boxed()
}

impl DeepSizeOf for SmallReader {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        let mut size = self.inner.path.as_ref().deep_size_of_children(context);

        if let Ok(guard) = self.inner.state.try_lock()
            && let SmallReaderState::Finished(Ok(data)) = &*guard
        {
            size += data.len();
        }

        size
    }
}

/// A [`Reader`] that keeps no file descriptor open between reads.
///
/// Each read reopens the object through the [`Storage`](crate::storage::Storage)
/// and closes it when the read completes. Use this for readers that are stored
/// inside long-lived cache entries: a reader holding an open file pins the
/// inode even after the file is deleted, so cached readers would otherwise
/// accumulate descriptors for files cleanup has already removed.
///
/// The trade-off is one extra open per read. Reads of a warm cache entry are
/// served without touching the reader at all, so the cost only shows up when
/// data is actually re-read.
#[derive(Debug)]
pub struct LazyReader {
    storage: Arc<crate::storage::Storage>,
    path: Path,
    size: OnceCell<u64>,
    block_size: usize,
    io_parallelism: usize,
    max_batched_ranges_hint: usize,
    max_batched_read_bytes_hint: u64,
}

impl LazyReader {
    /// Create a lazy reader over `path` in `storage`.
    ///
    /// `known_size`, when given, saves the HEAD request that the first
    /// [`Reader::size`] call would otherwise make.
    pub fn new(
        storage: Arc<crate::storage::Storage>,
        path: Path,
        known_size: Option<usize>,
    ) -> Self {
        Self::new_with_size_u64(storage, path, known_size.map(|size| size as u64))
    }

    /// Create a lazy reader with an optional 64-bit file size hint.
    pub fn new_with_size_u64(
        storage: Arc<crate::storage::Storage>,
        path: Path,
        known_size: Option<u64>,
    ) -> Self {
        Self {
            block_size: storage.block_size(),
            io_parallelism: storage.io_parallelism(),
            max_batched_ranges_hint: storage.max_batched_ranges_hint(),
            max_batched_read_bytes_hint: storage.max_batched_read_bytes_hint(),
            storage,
            path,
            size: OnceCell::new_with(known_size),
        }
    }
}

#[derive(Clone)]
enum LazyBatchMode {
    Plain,
    AfterSyncMiss,
    Stats(Arc<dyn IoStatsRecorder>),
    StatsAfterSyncMiss(Arc<dyn IoStatsRecorder>),
}

fn split_ranges_by_batch_limits(
    ranges: Vec<Range<u64>>,
    max_ranges: usize,
    max_bytes: u64,
) -> Vec<Vec<Range<u64>>> {
    let max_ranges = max_ranges.max(1);
    let mut chunks = Vec::new();
    let mut current = Vec::new();
    let mut current_bytes = 0u64;
    for range in ranges {
        let len = range.end.saturating_sub(range.start);
        if !current.is_empty()
            && (current.len() >= max_ranges || current_bytes.saturating_add(len) > max_bytes)
        {
            chunks.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
        current.push(range);
        current_bytes = current_bytes.saturating_add(len);
        if len > max_bytes || current.len() >= max_ranges {
            chunks.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

async fn fetch_lazy_chunk(
    reader: &dyn Reader,
    chunk: Vec<Range<u64>>,
    mode: &LazyBatchMode,
    skip_sync_probe: bool,
) -> OSResult<Vec<Bytes>> {
    let chunk_len = chunk.len();
    if chunk_len == 1 {
        let range = chunk[0].clone();
        if range.start == range.end {
            return Ok(vec![Bytes::new()]);
        }
        let bytes = match mode {
            LazyBatchMode::Plain | LazyBatchMode::AfterSyncMiss => {
                if skip_sync_probe {
                    reader.get_range_after_sync_miss_u64(range).await?
                } else {
                    reader.get_range_u64(range).await?
                }
            }
            LazyBatchMode::Stats(stats) | LazyBatchMode::StatsAfterSyncMiss(stats) => {
                if skip_sync_probe {
                    reader
                        .get_range_with_stats_after_sync_miss_u64(range, Arc::clone(stats))
                        .await?
                } else {
                    reader
                        .get_range_with_stats_u64(range, Arc::clone(stats))
                        .await?
                }
            }
        };
        return Ok(vec![bytes]);
    }
    let bytes = match mode {
        LazyBatchMode::Plain | LazyBatchMode::AfterSyncMiss => {
            if skip_sync_probe {
                reader.get_ranges_after_sync_miss_u64(chunk).await?
            } else {
                reader.get_ranges_u64(chunk).await?
            }
        }
        LazyBatchMode::Stats(stats) | LazyBatchMode::StatsAfterSyncMiss(stats) => {
            if skip_sync_probe {
                reader
                    .get_ranges_with_stats_after_sync_miss_u64(chunk, Arc::clone(stats))
                    .await?
            } else {
                reader
                    .get_ranges_with_stats_u64(chunk, Arc::clone(stats))
                    .await?
            }
        }
    };
    if bytes.len() != chunk_len {
        return Err(StorageError::Generic {
            store: "LazyReader",
            source: format!(
                "batched read returned {} buffers for {chunk_len} ranges",
                bytes.len()
            )
            .into(),
        });
    }
    Ok(bytes)
}

async fn read_lazy_batch(
    reader: &dyn Reader,
    ranges: Vec<Range<u64>>,
    mode: LazyBatchMode,
) -> OSResult<Vec<Bytes>> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let chunks = split_ranges_by_batch_limits(
        ranges,
        reader.max_batched_ranges(),
        reader.max_batched_read_bytes(),
    );
    let after_sync_miss = matches!(
        mode,
        LazyBatchMode::AfterSyncMiss | LazyBatchMode::StatsAfterSyncMiss(_)
    );
    if chunks.len() == 1 {
        let chunk = chunks.into_iter().next().unwrap();
        return fetch_lazy_chunk(reader, chunk, &mode, after_sync_miss).await;
    }
    let parallelism = reader.io_parallelism().max(1);
    let futures = chunks.into_iter().enumerate().map(|(chunk_idx, chunk)| {
        let skip_sync_probe = chunk_idx == 0 && after_sync_miss;
        fetch_lazy_chunk(reader, chunk, &mode, skip_sync_probe).boxed()
    });
    let results: Vec<Vec<Bytes>> = futures::stream::iter(futures)
        .buffered(parallelism)
        .try_collect()
        .await?;
    Ok(results.into_iter().flatten().collect())
}

impl Reader for LazyReader {
    fn path(&self) -> &Path {
        &self.path
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn io_parallelism(&self) -> usize {
        self.io_parallelism
    }

    fn max_batched_ranges(&self) -> usize {
        self.max_batched_ranges_hint
    }

    fn max_batched_read_bytes(&self) -> u64 {
        self.max_batched_read_bytes_hint
    }

    fn size(&self) -> BoxFuture<'_, OSResult<usize>> {
        Box::pin(async move { checked_usize(self.size_u64().await?) })
    }

    fn size_u64(&self) -> BoxFuture<'_, OSResult<u64>> {
        Box::pin(async move {
            self.size
                .get_or_try_init(|| async {
                    let meta = do_with_retry(|| Box::pin(self.storage.stat(&self.path))).await?;
                    Ok(meta.size)
                })
                .await
                .cloned()
        })
    }

    fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, OSResult<Bytes>> {
        self.get_range_u64(range.start as u64..range.end as u64)
    }

    fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, OSResult<Bytes>> {
        let storage = self.storage.clone();
        let path = self.path.clone();
        Box::pin(async move {
            let reader = storage.open(&path).await?;
            reader.get_range_u64(range).await
        })
    }

    fn get_range_with_stats(
        &self,
        range: Range<usize>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, OSResult<Bytes>> {
        self.get_range_with_stats_u64(range.start as u64..range.end as u64, stats)
    }

    fn get_range_with_stats_u64(
        &self,
        range: Range<u64>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, OSResult<Bytes>> {
        let storage = self.storage.clone();
        let path = self.path.clone();
        Box::pin(async move {
            let reader = storage.open(&path).await?;
            reader.get_range_with_stats_u64(range, stats).await
        })
    }

    fn get_ranges_u64(&self, ranges: Vec<Range<u64>>) -> BoxFuture<'static, OSResult<Vec<Bytes>>> {
        if ranges.is_empty() {
            return futures::future::ready(Ok(Vec::new())).boxed();
        }
        let storage = self.storage.clone();
        let path = self.path.clone();
        Box::pin(async move {
            let reader = storage.open(&path).await?;
            read_lazy_batch(reader.as_ref(), ranges, LazyBatchMode::Plain).await
        })
    }

    fn get_ranges_after_sync_miss_u64(
        &self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'static, OSResult<Vec<Bytes>>> {
        if ranges.is_empty() {
            return futures::future::ready(Ok(Vec::new())).boxed();
        }
        let storage = self.storage.clone();
        let path = self.path.clone();
        Box::pin(async move {
            let reader = storage.open(&path).await?;
            read_lazy_batch(reader.as_ref(), ranges, LazyBatchMode::AfterSyncMiss).await
        })
    }

    fn get_ranges_with_stats_u64(
        &self,
        ranges: Vec<Range<u64>>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, OSResult<Vec<Bytes>>> {
        if ranges.is_empty() {
            return futures::future::ready(Ok(Vec::new())).boxed();
        }
        let storage = self.storage.clone();
        let path = self.path.clone();
        Box::pin(async move {
            let reader = storage.open(&path).await?;
            read_lazy_batch(reader.as_ref(), ranges, LazyBatchMode::Stats(stats)).await
        })
    }

    fn get_ranges_with_stats_after_sync_miss_u64(
        &self,
        ranges: Vec<Range<u64>>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, OSResult<Vec<Bytes>>> {
        if ranges.is_empty() {
            return futures::future::ready(Ok(Vec::new())).boxed();
        }
        let storage = self.storage.clone();
        let path = self.path.clone();
        Box::pin(async move {
            let reader = storage.open(&path).await?;
            read_lazy_batch(
                reader.as_ref(),
                ranges,
                LazyBatchMode::StatsAfterSyncMiss(stats),
            )
            .await
        })
    }

    fn get_range_stream_u64(&self, range: Range<u64>) -> BoxFuture<'_, OSResult<ByteStream>> {
        Box::pin(async move {
            let reader = self.storage.open(&self.path).await?;
            reader.get_range_stream_u64(range).await
        })
    }

    fn get_all(&self) -> BoxFuture<'_, OSResult<Bytes>> {
        let storage = self.storage.clone();
        let path = self.path.clone();
        Box::pin(async move {
            let reader = storage.open(&path).await?;
            reader.get_all().await
        })
    }
}

impl DeepSizeOf for LazyReader {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.path.as_ref().deep_size_of_children(context)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::fmt::{Display, Formatter};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use futures::stream::BoxStream;
    use rstest::rstest;

    use super::*;
    use crate::scheduler::SchedulerErrorMode;
    use crate::storage::StorageParams;
    use crate::storage::providers::StorageRegistry;
    use crate::storage::{
        Attributes, BackendConfig, CopyOptions, Error as StorageError, GetResult, GetResultPayload,
        ListResult, MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, RangeReaderFactory,
        ReaderOpenContext, RenameOptions, Result as StorageResult, StorageBackend,
        backend::object_store::from_object_store,
    };
    use crate::traits::{WriteExt, Writer};
    use crate::utils::testing::{ProxyBackend, ProxyBackendPolicy, TestStorageProvider};
    use crate::utils::tracking_store::{IoStats, IoTrackingBackend};

    /// Injects request failures, response metadata, and partial streaming bodies.
    #[derive(Debug)]
    struct PartialBodyStore {
        responses: Option<Mutex<VecDeque<StorageResult<GetResult>>>>,
        request_options: Mutex<Vec<GetOptions>>,
        metadata_size: u64,
        returned_range: Option<Range<u64>>,
        body: Vec<Bytes>,
        failed_body: Vec<Bytes>,
        failed_downloads: usize,
        requests: AtomicUsize,
        body_polls: Arc<AtomicUsize>,
        head_requests: AtomicUsize,
        body_gate: Option<Arc<tokio::sync::Notify>>,
    }

    impl Default for PartialBodyStore {
        fn default() -> Self {
            Self {
                responses: None,
                request_options: Mutex::new(Vec::new()),
                metadata_size: 1024,
                returned_range: None,
                body: vec![Bytes::from(vec![7; 1024])],
                failed_body: Vec::new(),
                failed_downloads: usize::MAX,
                requests: AtomicUsize::new(0),
                body_polls: Arc::new(AtomicUsize::new(0)),
                head_requests: AtomicUsize::new(0),
                body_gate: None,
            }
        }
    }

    impl Display for PartialBodyStore {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "PartialBodyStore")
        }
    }

    #[lance_derive::async_trait]
    impl StorageBackend for PartialBodyStore {
        async fn put_opts(
            &self,
            _location: &Path,
            _payload: PutPayload,
            _opts: PutOptions,
        ) -> StorageResult<PutResult> {
            unimplemented!("put_opts is not used by these tests")
        }
        async fn put_multipart_opts(
            &self,
            _location: &Path,
            _opts: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>> {
            unimplemented!("put_multipart_opts is not used by these tests")
        }
        async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
            let request = self.requests.fetch_add(1, Ordering::SeqCst);
            if let Some(responses) = &self.responses {
                self.request_options.lock().unwrap().push(options);
                return responses.lock().unwrap().pop_front().unwrap();
            }
            if options.head {
                self.head_requests.fetch_add(1, Ordering::SeqCst);
            }
            let range = self.returned_range.clone().unwrap_or_else(|| {
                options
                    .range
                    .map(|r| r.start..r.end.min(self.metadata_size))
                    .unwrap_or(0..self.metadata_size)
            });
            let chunks: Vec<StorageResult<Bytes>> = if request < self.failed_downloads {
                self.failed_body
                    .iter()
                    .cloned()
                    .map(Ok)
                    .chain(std::iter::once(Err(StorageError::Generic {
                        store: "PartialBodyStore",
                        source: "connection reset".into(),
                    })))
                    .collect()
            } else {
                self.body.iter().cloned().map(Ok).collect()
            };
            let polls = self.body_polls.clone();
            let gate = self.body_gate.clone();
            Ok(GetResult {
                payload: GetResultPayload::Stream(
                    stream::iter(chunks)
                        .then(move |chunk| {
                            let gate = gate.clone();
                            async move {
                                if let Some(gate) = gate {
                                    gate.notified().await;
                                }
                                chunk
                            }
                        })
                        .inspect(move |_| {
                            polls.fetch_add(1, Ordering::SeqCst);
                        })
                        .boxed(),
                ),
                meta: ObjectMeta {
                    location: location.clone(),
                    last_modified: Default::default(),
                    size: self.metadata_size,
                    e_tag: None,
                    version: None,
                },
                range,
                attributes: Attributes::default(),
                extensions: Default::default(),
            })
        }
        async fn get_ranges(
            &self,
            _location: &Path,
            _ranges: &[Range<u64>],
        ) -> StorageResult<Vec<Bytes>> {
            unimplemented!("get_ranges is not used by these tests")
        }
        fn delete_stream(
            &self,
            _locations: BoxStream<'static, StorageResult<Path>>,
        ) -> BoxStream<'static, StorageResult<Path>> {
            unimplemented!("delete_stream is not used by these tests")
        }
        fn list(&self, _prefix: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            unimplemented!("list is not used by these tests")
        }
        fn list_with_offset(
            &self,
            _prefix: Option<&Path>,
            _offset: &Path,
        ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            unimplemented!("list_with_offset is not used by these tests")
        }
        async fn list_with_delimiter(&self, _prefix: Option<&Path>) -> StorageResult<ListResult> {
            unimplemented!("list_with_delimiter is not used by these tests")
        }
        async fn list_paginated(
            &self,
            _prefix: Option<&str>,
            _options: PaginatedListOptions,
        ) -> StorageResult<PaginatedListResult> {
            unimplemented!("list_paginated is not used by these tests")
        }
        async fn copy_opts(
            &self,
            _from: &Path,
            _to: &Path,
            _opts: CopyOptions,
        ) -> StorageResult<()> {
            unimplemented!("copy_opts is not used by these tests")
        }
        async fn rename_opts(
            &self,
            _from: &Path,
            _to: &Path,
            _opts: RenameOptions,
        ) -> StorageResult<()> {
            unimplemented!("rename_opts is not used by these tests")
        }
    }

    fn reader(store: Arc<dyn StorageBackend>, download_retry_count: usize) -> CloudObjectReader {
        CloudObjectReader::new(
            store,
            Path::from("test/data.lance"),
            4096,
            None,
            download_retry_count,
        )
        .unwrap()
    }

    fn test_storage(
        inner: Arc<dyn StorageBackend>,
        scheme: &str,
        block_size: usize,
        is_remote: bool,
    ) -> crate::storage::Storage {
        let mut config = BackendConfig::new(inner, scheme);
        config.block_size = block_size;
        config.io_parallelism = 8;
        config.is_local = false;
        config.is_remote = is_remote;
        StorageRegistry::assemble(
            config,
            &StorageParams::default(),
            scheme,
            SchedulerErrorMode::default(),
        )
        .unwrap()
    }

    fn streaming_store(responses: Vec<StorageResult<GetResult>>) -> Arc<PartialBodyStore> {
        Arc::new(PartialBodyStore {
            responses: Some(Mutex::new(responses.into())),
            ..Default::default()
        })
    }

    fn stream_response(
        range: Range<u64>,
        chunks: Vec<StorageResult<Bytes>>,
    ) -> StorageResult<GetResult> {
        Ok(GetResult {
            payload: GetResultPayload::Stream(stream::iter(chunks).boxed()),
            meta: ObjectMeta {
                location: Path::from("test/data.lance"),
                last_modified: Default::default(),
                size: 16,
                e_tag: Some("original-etag".into()),
                version: Some("original-version".into()),
            },
            range,
            attributes: Attributes::default(),
            extensions: Default::default(),
        })
    }

    fn connection_reset() -> StorageError {
        StorageError::Generic {
            store: "PartialBodyStore",
            source: "connection reset".into(),
        }
    }

    fn memory_backend() -> Arc<dyn StorageBackend> {
        from_object_store(Arc::new(object_store::memory::InMemory::new()))
    }

    #[tokio::test]
    async fn snapshot_rejects_weak_etag_from_a_resuming_client() {
        let mut response = stream_response(0..16, vec![]).unwrap();
        response.meta.e_tag = Some("W/\"original\"".into());
        let store = streaming_store(vec![Ok(response)]);
        let mut options = GetOptions::default();
        options.extensions.insert(SnapshotGet);
        let error = read_stream_with_meta(store, &Path::from("data.lance"), options, 1)
            .await
            .err()
            .unwrap();
        assert!(matches!(error, StorageError::Precondition { .. }));
        assert!(error.to_string().contains("weak ETag"), "{error}");
    }

    #[tokio::test]
    async fn streamed_copy_resumes_above_4gib() {
        let end = u64::MAX;
        let start = end - 4;
        let response = |range, chunks| {
            let mut response = stream_response(range, chunks)?;
            response.meta.size = end;
            Ok(response)
        };
        let source = streaming_store(vec![
            response(
                start..end,
                vec![Ok(Bytes::from_static(b"ab")), Err(connection_reset())],
            ),
            response(start + 2..end, vec![Ok(Bytes::from_static(b"cd"))]),
        ]);
        let reader = reader(source.clone(), 1);
        let target = crate::storage::Storage::memory();
        let path = Path::from("copied");
        let mut writer = target.create(&path).await.unwrap();
        let copied = writer
            .copy_range_from_reader_u64(&reader, start..end)
            .await
            .unwrap();
        writer.shutdown().await.unwrap();
        assert_eq!(copied, 4);
        assert_eq!(target.read_one_all(&path).await.unwrap().as_ref(), b"abcd");
        let requests = source.request_options.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].range, Some(start..end));
        assert_eq!(requests[1].range, Some(start + 2..end));
        assert_eq!(requests[1].if_match.as_deref(), Some("original-etag"));
    }

    #[tokio::test]
    async fn streamed_copy_counts_more_than_4gib() {
        let chunk = Bytes::from(vec![0; 1024 * 1024]);
        let size = (1u64 << 32) + chunk.len() as u64;
        // The object has a suffix beyond the requested end. A 32-bit store
        // serves an open-ended GET, including that suffix, on both attempts.
        let object_size = size + 3;
        let open_ended = size > usize::MAX as u64;
        let response_end = if open_ended { object_size } else { size };
        let response = |start, chunks| {
            let mut result = stream_response(start..response_end, chunks)?;
            result.meta.size = object_size;
            Ok(result)
        };
        let chunks = vec![Ok(Bytes::from_static(b"x")), Err(connection_reset())];
        let mut resumed = vec![Ok(chunk.slice(1..))];
        resumed.extend(std::iter::repeat_n(chunk, 4096).map(Ok));
        if open_ended {
            resumed.push(Ok(Bytes::from_static(b"end")));
        }
        let store = streaming_store(vec![response(0, chunks), response(1, resumed)]);
        let reader = reader(store.clone(), 1);
        let copied = tokio::io::sink()
            .copy_range_from_reader_u64(&reader, 0..size)
            .await
            .unwrap();
        let requests = store.request_options.lock().unwrap();
        assert_eq!(requests.len(), 2);
        for (start, options) in requests.iter().enumerate() {
            let start = start as u64;
            assert_eq!(options.range, Some(start..size));
        }
        assert_eq!(requests[1].if_match.as_deref(), Some("original-etag"));
        assert_eq!(copied, size);
    }

    // The sink accepts shared chunks without copying their contents. A ranged
    // copy should neither query the destination offset nor close the writer.
    #[lance_derive::async_trait]
    impl Writer for tokio::io::Sink {
        async fn tell(&mut self) -> Result<usize> {
            unreachable!("ranged copy queried the destination offset")
        }

        async fn shutdown(&mut self) -> Result<crate::object_writer::WriteResult> {
            unreachable!("ranged copy shut down the destination")
        }
    }

    #[tokio::test]
    async fn oversized_buffer_is_rejected_before_reading() {
        let end = isize::MAX as u64 + 1;
        let store = Arc::new(PartialBodyStore {
            metadata_size: end,
            ..Default::default()
        });
        let reader = reader(store.clone(), 0);
        let error = reader.get_range_u64(0..end).await.unwrap_err();
        assert!(matches!(error, StorageError::Generic { .. }));
        assert!(error.to_string().contains(&format!("0..{end}")), "{error}");
        assert_eq!(store.requests.load(Ordering::SeqCst), 0);
        let error = reader.get_all().await.unwrap_err();
        assert!(matches!(error, StorageError::Generic { .. }));
        assert!(error.to_string().contains("single buffer"), "{error}");
        assert_eq!(store.body_polls.load(Ordering::SeqCst), 0);
    }

    #[rstest]
    #[case::unsupported_condition(Some("original-etag"), false)]
    #[case::different_generation(Some("changed-etag"), true)]
    #[case::missing_generation(None, true)]
    #[tokio::test]
    async fn generation_checked_reader_refuses_unbound_body(
        #[case] response_etag: Option<&str>,
        #[case] has_if_match: bool,
    ) {
        let mut response = stream_response(0..4, vec![Ok(Bytes::from_static(b"new!"))]).unwrap();
        response.meta.e_tag = response_etag.map(str::to_owned);
        response.extensions.insert(ConditionalGetSupport {
            has_if_match,
            has_version: false,
        });
        let store = streaming_store(vec![Ok(response)]);
        let reader = reader(store.clone(), 2).with_expected_generation("original-etag", 16);
        let result = reader.get_range_u64(0..4).await;
        assert!(matches!(result, Err(StorageError::Precondition { .. })));
        let options = store.request_options.lock().unwrap();
        assert_eq!(options.len(), 1);
        assert_eq!(options[0].if_match.as_deref(), Some("original-etag"));
    }

    #[rstest]
    #[case::resume(1, false)]
    #[case::replaced(1, true)]
    #[case::disabled(0, false)]
    #[tokio::test]
    async fn test_read_with_meta_truncated(#[case] retries: usize, #[case] replaced: bool) {
        let mut tail =
            stream_response(4..16, vec![Ok(Bytes::from_static(b"efghijklmnop"))]).unwrap();
        if replaced {
            tail.meta.version = Some("replacement".into());
        }
        let store = streaming_store(vec![
            stream_response(0..16, vec![Ok(Bytes::from_static(b"abcd"))]),
            Ok(tail),
        ]);
        let result = read_with_meta(
            store.clone(),
            &Path::from("test/data.lance"),
            GetOptions::default(),
            retries,
        )
        .await;
        if retries == 0 {
            let error = result.unwrap_err();
            assert!(error.to_string().contains("ended before"), "{error}");
        } else if replaced {
            let error = result.unwrap_err();
            assert!(
                matches!(error, StorageError::Precondition { .. }),
                "{error}"
            );
            assert!(error.to_string().contains("replacement"), "{error}");
        } else {
            let (bytes, meta) = result.unwrap();
            assert_eq!(bytes.as_ref(), b"abcdefghijklmnop");
            assert_eq!(meta.version.as_deref(), Some("original-version"));
        }
        let requests = store.request_options.lock().unwrap();
        assert_eq!(requests.len(), 1 + retries);
        if retries > 0 {
            assert_eq!(requests[1].if_match.as_deref(), Some("original-etag"));
            assert_eq!(requests[1].range, Some(4..16));
        }
    }

    #[rstest]
    #[case::whole_object(None)]
    #[case::range(Some(3..13))]
    #[tokio::test]
    async fn streaming_copy_resumes_at_the_first_undelivered_byte(
        #[case] range: Option<Range<usize>>,
        #[values(0, 4)] delivered: usize,
        #[values(false, true)] is_truncated: bool,
    ) {
        let data = Bytes::from_static(b"abcdefghijklmnop");
        let requested = range.clone().unwrap_or(0..data.len());
        let offset = requested.start + delivered;
        let mut partial = vec![Ok(data.slice(requested.start..offset))];
        if !is_truncated {
            partial.push(Err(connection_reset()));
        }
        let store = streaming_store(vec![
            stream_response(requested.start as u64..requested.end as u64, partial),
            stream_response(
                offset as u64..requested.end as u64,
                vec![Ok(data.slice(offset..requested.end))],
            ),
        ]);
        let reader = reader(store.clone(), 1);
        let target = crate::storage::Storage::memory();
        let target_path = Path::from("copied");
        let mut writer = crate::object_writer::ObjectWriter::new(&target, &target_path)
            .await
            .unwrap();
        let copied = match range {
            Some(range) => writer
                .copy_range_from_reader_u64(&reader, range.start as u64..range.end as u64)
                .await
                .unwrap(),
            None => writer.copy_from_reader(&reader).await.unwrap() as u64,
        };
        writer.shutdown().await.unwrap();
        assert_eq!(copied, requested.len() as u64);
        assert_eq!(
            target.read_one_all(&target_path).await.unwrap(),
            data.slice(requested.clone())
        );
        let options = store.request_options.lock().unwrap();
        assert_eq!(options.len(), 2);
        assert_eq!(options[1].range, Some(offset as u64..requested.end as u64));
        assert_eq!(options[1].if_match.as_deref(), Some("original-etag"));
        assert!(options[1].version.is_none());
    }

    #[rstest]
    #[case::no_retries(0)]
    #[case::one_retry(1)]
    #[case::default(3)]
    #[case::raised(5)]
    #[tokio::test]
    async fn streaming_request_retries_follow_configuration(
        #[case] retry_count: usize,
        #[values(false, true)] is_range: bool,
    ) {
        let store = streaming_store((0..=retry_count).map(|_| Err(connection_reset())).collect());
        let reader = reader(store.clone(), retry_count);
        let result = if is_range {
            reader.get_range_stream_u64(3..13).await
        } else {
            reader.get_stream().await
        };
        let error = result.err().unwrap();
        assert!(matches!(error, StorageError::Generic { .. }));
        assert!(error.to_string().contains("connection reset"), "{error}");
        assert_eq!(store.requests.load(Ordering::SeqCst), retry_count + 1);
    }

    #[rstest]
    #[case::initial_request(false)]
    #[case::resumed_request(true)]
    #[tokio::test]
    async fn streaming_does_not_retry_handled_huggingface_rate_limits(
        #[case] is_resumed: bool,
        #[values(false, true)] is_range: bool,
    ) {
        let start = if is_range { 3 } else { 0 };
        let end = if is_range { 13 } else { 16 };
        let mut responses = Vec::with_capacity(2);
        if is_resumed {
            responses.push(stream_response(
                start..end,
                vec![Ok(Bytes::from_static(b"abcd")), Err(connection_reset())],
            ));
        }
        responses.push(Err(crate::storage::backend::object_store::from_error(
            crate::storage::hf_throttle::mark_huggingface_rate_limited(
                object_store::Error::Generic {
                    store: "RateLimited",
                    source: "handled Hugging Face rate limit".into(),
                },
            ),
        )));
        let store = streaming_store(responses);
        let reader = reader(store.clone(), 3);
        let result = if is_range {
            reader.get_range_stream_u64(start..end).await
        } else {
            reader.get_stream().await
        };
        let error = if is_resumed {
            let mut stream = result.unwrap();
            assert_eq!(stream.next().await.unwrap().unwrap(), "abcd");
            let error = stream.next().await.unwrap().unwrap_err();
            assert!(stream.next().await.is_none());
            error
        } else {
            result.err().unwrap()
        };
        assert!(is_storage_huggingface_rate_limited(&error));
        assert!(
            error
                .to_string()
                .contains("handled Hugging Face rate limit"),
            "{error}"
        );
        assert_eq!(
            store.requests.load(Ordering::SeqCst),
            if is_resumed { 2 } else { 1 }
        );
    }

    #[rstest]
    #[case::no_retries(0)]
    #[case::one_retry(1)]
    #[case::default(3)]
    #[case::raised(5)]
    #[tokio::test]
    async fn streaming_body_retries_are_bounded_across_delivered_chunks(
        #[case] retry_count: usize,
        #[values(false, true)] is_range: bool,
    ) {
        let start = if is_range { 3 } else { 0 };
        let end = if is_range { 13 } else { 16 };
        let store = streaming_store(
            (0..=retry_count)
                .map(|attempt| {
                    stream_response(
                        start + attempt as u64..end,
                        vec![Ok(Bytes::from_static(b"a")), Err(connection_reset())],
                    )
                })
                .collect(),
        );
        let reader = reader(store.clone(), retry_count);
        let mut stream = if is_range {
            reader.get_range_stream_u64(start..end).await
        } else {
            reader.get_stream().await
        }
        .unwrap();
        for _ in 0..=retry_count {
            assert_eq!(stream.next().await.unwrap().unwrap(), "a");
        }
        let error = stream.next().await.unwrap().unwrap_err();
        assert!(matches!(error, StorageError::Generic { .. }));
        assert!(error.to_string().contains("connection reset"), "{error}");
        assert!(stream.next().await.is_none());
        assert_eq!(store.requests.load(Ordering::SeqCst), retry_count + 1);
    }

    #[rstest]
    #[case::exhausted(2, false)]
    #[case::recovered(3, true)]
    #[tokio::test]
    async fn streaming_request_and_body_failures_share_one_retry_budget(
        #[case] retry_count: usize,
        #[case] is_recovered: bool,
    ) {
        let store = streaming_store(vec![
            Err(connection_reset()),
            stream_response(
                0..16,
                vec![Ok(Bytes::from_static(b"abcd")), Err(connection_reset())],
            ),
            Err(connection_reset()),
            stream_response(4..16, vec![Ok(Bytes::from_static(b"efghijklmnop"))]),
        ]);
        let reader = reader(store.clone(), retry_count);
        let mut stream = reader.get_stream().await.unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap(), "abcd");
        let next = stream.next().await.unwrap();
        if is_recovered {
            assert_eq!(next.unwrap(), "efghijklmnop");
        } else {
            let error = next.unwrap_err();
            assert!(matches!(error, StorageError::Generic { .. }));
            assert!(error.to_string().contains("connection reset"), "{error}");
        }
        assert!(stream.next().await.is_none());
        assert_eq!(store.requests.load(Ordering::SeqCst), retry_count + 1);
        let options = store.request_options.lock().unwrap();
        for options in &options[2..] {
            assert_eq!(options.range, Some(4..16));
            assert_eq!(options.if_match.as_deref(), Some("original-etag"));
        }
    }

    #[rstest]
    #[case::etag_only(true, false)]
    #[case::version_only(false, true)]
    #[case::neither(false, false)]
    #[tokio::test]
    async fn streaming_resume_requires_an_object_identifier(
        #[case] has_etag: bool,
        #[case] has_version: bool,
    ) {
        let mut initial = stream_response(0..16, vec![Err(connection_reset())]).unwrap();
        let mut resumed =
            stream_response(0..16, vec![Ok(Bytes::from_static(b"abcdefghijklmnop"))]).unwrap();
        for result in [&mut initial, &mut resumed] {
            if !has_etag {
                result.meta.e_tag = None;
            }
            if !has_version {
                result.meta.version = None;
            }
        }
        let store = streaming_store(vec![Ok(initial), Ok(resumed)]);
        let reader = reader(store.clone(), 1);
        let mut stream = reader.get_stream().await.unwrap();
        let result = stream.next().await.unwrap();
        if has_etag || has_version {
            assert_eq!(result.unwrap(), "abcdefghijklmnop");
            let options = store.request_options.lock().unwrap();
            assert_eq!(options.len(), 2);
            assert_eq!(options[1].if_match.is_some(), has_etag);
            assert_eq!(options[1].version.is_some(), has_version);
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, StorageError::Generic { .. }));
            assert!(error.to_string().contains("connection reset"), "{error}");
            assert_eq!(store.requests.load(Ordering::SeqCst), 1);
        }
        assert!(stream.next().await.is_none());
    }

    #[rstest]
    #[case::version_fallback(false, true)]
    #[case::neither_supported(false, false)]
    #[case::unsupported_request(true, true)]
    #[tokio::test]
    async fn streaming_resume_obeys_conditional_support(
        #[case] has_if_match: bool,
        #[case] has_version: bool,
    ) {
        let mut initial = stream_response(0..16, vec![Err(connection_reset())]).unwrap();
        initial.extensions.insert(ConditionalGetSupport {
            has_if_match,
            has_version,
        });
        let resumed = if has_if_match {
            Err(StorageError::NotSupported {
                source: "conditional requests unavailable".into(),
            })
        } else {
            stream_response(0..16, vec![Ok(Bytes::from_static(b"abcdefghijklmnop"))])
        };
        let store = streaming_store(vec![Ok(initial), resumed]);
        let reader = reader(store.clone(), 3);
        let mut stream = reader.get_stream().await.unwrap();
        let result = stream.next().await.unwrap();
        assert!(stream.next().await.is_none());
        let options = store.request_options.lock().unwrap();
        if !has_if_match && has_version {
            assert_eq!(result.unwrap(), "abcdefghijklmnop");
            assert!(options[1].if_match.is_none());
            assert_eq!(options[1].version.as_deref(), Some("original-version"));
        } else {
            let error = result.unwrap_err();
            assert!(matches!(
                error,
                StorageError::Generic {
                    store: "PartialBodyStore",
                    ..
                }
            ));
            assert!(error.to_string().contains("connection reset"), "{error}");
        }
        assert_eq!(
            options.len(),
            if has_if_match || has_version { 2 } else { 1 }
        );
    }

    #[rstest]
    #[case::etag("etag")]
    #[case::version("version")]
    #[case::size("size")]
    #[case::precondition("precondition")]
    #[tokio::test]
    async fn streaming_resume_rejects_object_replacement(#[case] changed: &str) {
        let mut resumed =
            stream_response(4..16, vec![Ok(Bytes::from_static(b"NEW CONTENT!"))]).unwrap();
        match changed {
            "etag" => resumed.meta.e_tag = Some("replacement-etag".into()),
            "version" => resumed.meta.version = Some("replacement-version".into()),
            "size" => resumed.meta.size += 1,
            "precondition" => (),
            _ => unreachable!(),
        }
        let resumed = if changed == "precondition" {
            Err(StorageError::Precondition {
                path: "test/data.lance".into(),
                source: "object changed".into(),
            })
        } else {
            // Deliberately ignore the request's conditions to exercise response validation.
            Ok(resumed)
        };
        let store = streaming_store(vec![
            stream_response(
                0..16,
                vec![Ok(Bytes::from_static(b"abcd")), Err(connection_reset())],
            ),
            resumed,
        ]);
        let reader = reader(store.clone(), 3);
        let mut stream = reader.get_stream().await.unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap(), "abcd");
        let error = stream.next().await.unwrap().unwrap_err();
        assert!(matches!(error, StorageError::Precondition { .. }));
        assert!(error.to_string().contains("object changed"), "{error}");
        assert!(stream.next().await.is_none());
        assert_eq!(store.requests.load(Ordering::SeqCst), 2);
    }

    #[rstest]
    #[case::initial_range(false, false, "expected 0..16")]
    #[case::resumed_range(true, false, "expected remaining range 4..16")]
    #[case::overlong_body(false, true, "exceeds remaining range")]
    #[tokio::test]
    async fn streaming_rejects_inconsistent_responses(
        #[case] is_retry: bool,
        #[case] is_overlong: bool,
        #[case] message: &str,
    ) {
        let bad_response = if is_overlong {
            stream_response(
                0..16,
                vec![Ok(Bytes::from_static(b"too many bytes for this object"))],
            )
        } else {
            stream_response(0..15, vec![])
        };
        let responses = if is_retry {
            vec![
                stream_response(
                    0..16,
                    vec![Ok(Bytes::from_static(b"abcd")), Err(connection_reset())],
                ),
                bad_response,
            ]
        } else {
            vec![bad_response]
        };
        let store = streaming_store(responses);
        let reader = reader(store.clone(), 3);
        let error = match reader.get_stream().await {
            Err(error) => error,
            Ok(mut stream) => {
                if is_retry {
                    assert_eq!(stream.next().await.unwrap().unwrap(), "abcd");
                }
                let error = stream.next().await.unwrap().unwrap_err();
                assert!(stream.next().await.is_none());
                error
            }
        };
        assert!(matches!(error, StorageError::Generic { .. }));
        assert!(error.to_string().contains(message), "{error}");
        assert_eq!(
            store.requests.load(Ordering::SeqCst),
            if is_retry { 2 } else { 1 }
        );
    }

    #[tokio::test]
    async fn streaming_does_not_resume_until_polled() {
        let store = streaming_store(vec![stream_response(
            0..16,
            vec![Ok(Bytes::from_static(b"abcd")), Err(connection_reset())],
        )]);
        let reader = reader(store.clone(), 3);
        let mut stream = reader.get_stream().await.unwrap();
        assert_eq!(store.requests.load(Ordering::SeqCst), 1);
        assert_eq!(stream.next().await.unwrap().unwrap(), "abcd");
        drop(stream);
        assert_eq!(store.requests.load(Ordering::SeqCst), 1);
    }

    #[rstest]
    #[case::empty(b"")]
    #[case::nonempty(b"abcdefghijklmnop")]
    #[tokio::test]
    async fn streaming_reads_without_retries(#[case] data: &'static [u8]) {
        let store = memory_backend();
        let path = Path::from("test/data.lance");
        store
            .put(&path, Bytes::from_static(data).into())
            .await
            .unwrap();
        let reader = reader(store, 0);
        let mut stream = reader.get_stream().await.unwrap();
        let mut actual = BytesMut::new();
        while let Some(chunk) = stream.next().await {
            actual.extend_from_slice(&chunk.unwrap());
        }
        assert_eq!(actual.as_ref(), data);
    }

    #[rstest]
    #[tokio::test]
    async fn streaming_does_not_retry_after_delivering_the_complete_body(
        #[values(0, 3)] retry_count: usize,
    ) {
        let store = streaming_store(vec![stream_response(
            0..16,
            vec![
                Ok(Bytes::from_static(b"abcdefghijklmnop")),
                Err(connection_reset()),
            ],
        )]);
        let reader = reader(store.clone(), retry_count);
        let mut stream = reader.get_stream().await.unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap(), "abcdefghijklmnop");
        let error = stream.next().await.unwrap().unwrap_err();
        assert!(matches!(error, StorageError::Generic { .. }));
        assert!(error.to_string().contains("connection reset"), "{error}");
        assert!(stream.next().await.is_none());
        assert_eq!(store.requests.load(Ordering::SeqCst), 1);
    }

    #[derive(Debug, Default)]
    struct TransportStats {
        attempts: AtomicU64,
        failures: AtomicU64,
        body_bytes: AtomicU64,
    }

    impl IoStatsRecorder for TransportStats {
        fn record_request(&self, _ranges: &[Range<u64>]) {}

        fn records_cloud_reader_attempts(&self) -> bool {
            true
        }

        fn record_cloud_reader_attempt(&self, body_bytes: u64, failed: bool) {
            self.attempts.fetch_add(1, Ordering::Relaxed);
            self.body_bytes.fetch_add(body_bytes, Ordering::Relaxed);
            if failed {
                self.failures.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[tokio::test]
    async fn observed_range_counts_partial_retry_bytes_without_changing_default_path() {
        let store = Arc::new(PartialBodyStore {
            body: vec![Bytes::from(vec![7; 128])],
            failed_body: vec![Bytes::from(vec![3; 32])],
            failed_downloads: 1,
            ..Default::default()
        });
        let reader = reader(store, 1);
        let stats = Arc::new(TransportStats::default());

        let bytes = reader
            .get_range_with_stats_u64(0..128, stats.clone())
            .await
            .unwrap();

        assert_eq!(bytes.len(), 128);
        assert_eq!(stats.attempts.load(Ordering::Relaxed), 2);
        assert_eq!(stats.failures.load(Ordering::Relaxed), 1);
        assert_eq!(stats.body_bytes.load(Ordering::Relaxed), 160);

        reader.get_range_u64(0..128).await.unwrap();
        assert_eq!(stats.attempts.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn observed_body_collects_multiple_chunks_and_empty_streams() {
        let store = PartialBodyStore {
            metadata_size: 96,
            body: vec![
                Bytes::from(vec![1; 32]),
                Bytes::from(vec![2; 32]),
                Bytes::from(vec![3; 32]),
            ],
            failed_downloads: 0,
            ..Default::default()
        };
        let result = store
            .get_opts(&Path::from("multi"), GetOptions::default())
            .await
            .unwrap();
        let (body, observed) = read_body_observed(result).await;
        assert_eq!(body.unwrap().len(), 96);
        assert_eq!(observed, 96);

        let store = PartialBodyStore {
            metadata_size: 0,
            body: Vec::new(),
            failed_downloads: 0,
            ..Default::default()
        };
        let result = store
            .get_opts(&Path::from("empty"), GetOptions::default())
            .await
            .unwrap();
        let (body, observed) = read_body_observed(result).await;
        assert!(body.unwrap().is_empty());
        assert_eq!(observed, 0);
        assert_eq!(store.body_polls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn non_cloud_readers_do_not_report_cloud_reader_attempts() {
        let inner = Arc::new(PartialBodyStore {
            metadata_size: 8192,
            body: vec![Bytes::from(vec![7; 8192])],
            failed_downloads: 0,
            ..Default::default()
        });
        let storage = test_storage(inner, "memory", 4096, false);

        let reader = storage.open(&Path::from("unknown-size")).await.unwrap();
        let stats = Arc::new(TransportStats::default());
        reader
            .get_range_with_stats_u64(0..8192, stats.clone())
            .await
            .unwrap();
        assert_eq!(stats.attempts.load(Ordering::Relaxed), 0);

        let reader = storage
            .open_with_size_u64(&Path::from("known-size"), 8192)
            .await
            .unwrap();
        reader
            .get_range_with_stats_u64(0..8192, stats.clone())
            .await
            .unwrap();
        assert_eq!(stats.attempts.load(Ordering::Relaxed), 0);

        let inner = Arc::new(PartialBodyStore {
            metadata_size: 1024,
            body: vec![Bytes::from(vec![7; 1024])],
            failed_downloads: 0,
            ..Default::default()
        });
        let storage = test_storage(inner, "memory", 4096, false);
        let reader = storage
            .open_with_size_u64(&Path::from("small"), 1024)
            .await
            .unwrap();
        reader
            .get_range_with_stats_u64(0..1024, stats.clone())
            .await
            .unwrap();
        assert_eq!(stats.attempts.load(Ordering::Relaxed), 0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn observed_file_payload_counts_the_complete_range() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("file"), vec![9; 32 * 1024]).unwrap();
        let store = from_object_store(Arc::new(
            object_store::local::LocalFileSystem::new_with_prefix(directory.path()).unwrap(),
        ));
        let reader =
            CloudObjectReader::new(store, Path::from("file"), 4096, Some(32 * 1024), 0).unwrap();
        let stats = Arc::new(TransportStats::default());

        let bytes = reader
            .get_range_with_stats_u64(0..32 * 1024, stats.clone())
            .await
            .unwrap();
        assert_eq!(bytes.len(), 32 * 1024);
        assert_eq!(stats.attempts.load(Ordering::Relaxed), 1);
        assert_eq!(stats.body_bytes.load(Ordering::Relaxed), 32 * 1024);
    }

    #[tokio::test]
    async fn small_cloud_reader_attributes_only_its_shared_download() {
        let store = Arc::new(PartialBodyStore {
            failed_downloads: 0,
            ..Default::default()
        });
        let storage = test_storage(store.clone(), "s3", 64 * 1024, true);
        let reader = storage
            .open_with_size_u64(&Path::from("small"), 1024)
            .await
            .unwrap();
        let first = Arc::new(TransportStats::default());

        let bytes = reader
            .get_range_with_stats_u64(8..16, first.clone())
            .await
            .unwrap();
        assert_eq!(bytes, Bytes::from_static(&[7; 8]));
        assert_eq!(first.attempts.load(Ordering::Relaxed), 1);
        assert_eq!(first.body_bytes.load(Ordering::Relaxed), 1024);
        assert_eq!(store.requests.load(Ordering::SeqCst), 1);
        assert_eq!(Arc::strong_count(&first), 1);

        let cached = Arc::new(TransportStats::default());
        reader
            .get_range_with_stats_u64(16..24, cached.clone())
            .await
            .unwrap();
        assert_eq!(cached.attempts.load(Ordering::Relaxed), 0);
        assert_eq!(store.requests.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn lazy_reader_forwards_transport_stats() {
        let inner = Arc::new(PartialBodyStore {
            body: vec![Bytes::from(vec![5; 128])],
            failed_downloads: 0,
            metadata_size: 128,
            ..Default::default()
        });
        let store = Arc::new(test_storage(inner, "s3", 64 * 1024, true));
        let reader = LazyReader::new(store, Path::from("lazy"), Some(128));
        let stats = Arc::new(TransportStats::default());

        let bytes = reader
            .get_range_with_stats_u64(0..128, stats.clone())
            .await
            .unwrap();
        assert_eq!(bytes.len(), 128);
        assert_eq!(stats.attempts.load(Ordering::Relaxed), 1);
        assert_eq!(stats.body_bytes.load(Ordering::Relaxed), 128);
    }

    /// A body that stops partway is what `download_retry_count` documents, and
    /// `get_range` has to honor it like `get_all` already did.
    #[rstest]
    #[case::no_retries(0, 1)]
    #[case::one_retry(1, 2)]
    #[case::default(3, 4)]
    #[case::raised(10, 11)]
    #[tokio::test]
    async fn get_range_retries_a_partial_download_as_configured(
        #[case] download_retry_count: usize,
        #[case] expected_requests: u64,
    ) {
        let stats = Arc::new(Mutex::new(IoStats::default()));
        let store = IoTrackingBackend::new(Arc::new(PartialBodyStore::default()), stats.clone());
        let reader = reader(Arc::new(store), download_retry_count);

        reader.get_range_u64(0..128).await.unwrap_err();

        assert_eq!(stats.lock().unwrap().read_iops, expected_requests);
    }

    /// `do_with_retry` gives the request its own fixed retries, so the
    /// configured download count does not stretch or shrink them.
    #[tokio::test]
    async fn get_range_leaves_the_request_retries_alone() {
        // Counted by the policy: `IoTrackingStore` records only requests that
        // succeed, and none of these do.
        let requests = Arc::new(AtomicUsize::new(0));
        let counted = requests.clone();
        let mut policy = ProxyBackendPolicy::new();
        policy.set_before_policy(
            "fail_every_request",
            Arc::new(move |_, _| {
                counted.fetch_add(1, Ordering::Relaxed);
                Err(Error::io("connection reset"))
            }),
        );
        let store = ProxyBackend::new(memory_backend(), Arc::new(Mutex::new(policy)));
        let reader = reader(Arc::new(store), 10);

        reader.get_range_u64(0..128).await.unwrap_err();

        assert_eq!(requests.load(Ordering::Relaxed), 4);
    }
    #[rstest]
    #[case::known(false)]
    #[case::verified(true)]
    #[tokio::test]
    async fn large_size_hint_reads_only_the_requested_bytes(#[case] verify_size: bool) {
        let size = isize::MAX as u64 + 1;
        let store = crate::storage::Storage::memory().with_block_size(usize::MAX);
        let inner = Arc::new(PartialBodyStore {
            metadata_size: size,
            body: vec![Bytes::from_static(b"x")],
            failed_downloads: 0,
            ..Default::default()
        });
        let store = store.with_test_backend(inner.clone());
        let path = Path::from("part");
        let reader = if verify_size {
            store.open_with_expected_size(&path, size).await
        } else {
            store.open_with_size_u64(&path, size).await
        }
        .unwrap();
        assert_eq!(reader.size_u64().await.unwrap(), size);
        assert_eq!(
            reader.get_range_u64(size - 1..size).await.unwrap().as_ref(),
            b"x"
        );
        assert_eq!(
            inner.head_requests.load(Ordering::SeqCst),
            usize::from(verify_size)
        );
        assert_eq!(inner.body_polls.load(Ordering::SeqCst), 1);
    }

    #[rstest]
    #[case::same_size(1024, false)]
    #[case::stale_hint(1023, false)]
    #[case::partial_metadata_range(1024, true)]
    #[tokio::test]
    async fn known_size_open_preserves_body_collection_and_shared_bytes(
        #[case] known_size: usize,
        #[case] mismatched_range: bool,
    ) {
        let body = Bytes::from(vec![7; 1024]);
        let inner = Arc::new(PartialBodyStore {
            body: vec![body.clone()],
            returned_range: mismatched_range.then_some(0..512),
            failed_downloads: 0,
            ..Default::default()
        });
        let store = crate::storage::Storage::memory();
        let store = store.with_test_backend(inner.clone());
        let reader = store
            .open_with_size_u64(&Path::from("part"), known_size as u64)
            .await
            .unwrap();
        assert_eq!(inner.requests.load(Ordering::SeqCst), 0);
        let (first, second) = tokio::join!(reader.get_all(), reader.get_range_u64(8..16));
        if mismatched_range {
            for result in [first, second] {
                let error = result.unwrap_err();
                assert!(matches!(error, StorageError::External { .. }), "{error}");
                assert!(
                    error.to_string().contains("expected 512 bytes, got 1024"),
                    "{error}"
                );
            }
            return;
        }
        let first = first.unwrap();
        let second = second.unwrap();
        assert_eq!(first, body);
        assert_eq!(first.as_ptr(), body.as_ptr());
        assert_eq!(second.as_ptr(), body.slice(8..16).as_ptr());
        assert_eq!(inner.requests.load(Ordering::SeqCst), 1);
        assert_eq!(inner.head_requests.load(Ordering::SeqCst), 0);
        assert_eq!(inner.body_polls.load(Ordering::SeqCst), 1);
    }

    #[rstest]
    #[case::short(1023, None)]
    #[case::long(1025, None)]
    #[case::partial_range(1024, Some(0..512))]
    #[tokio::test]
    async fn small_reader_rejects_metadata_before_body(
        #[case] metadata_size: u64,
        #[case] returned_range: Option<Range<u64>>,
    ) {
        let store = Arc::new(PartialBodyStore {
            metadata_size,
            returned_range,
            failed_downloads: 0,
            ..Default::default()
        });
        let error = crate::storage::Storage::memory()
            .with_test_backend(store.clone())
            .open_with_expected_size(&Path::from("part"), 1024)
            .await
            .unwrap_err();
        assert!(
            matches!(error, StorageError::InvalidInput { .. }),
            "{error}"
        );
        assert!(
            error.to_string().contains("expected complete file"),
            "{error}"
        );
        assert_eq!(store.requests.load(Ordering::SeqCst), 1);
        assert_eq!(store.body_polls.load(Ordering::SeqCst), 0);
    }

    #[rstest]
    #[case::truncated(1023, "has 1023 bytes")]
    #[case::overlong(1025, "exceeds expected")]
    #[tokio::test]
    async fn small_reader_rejects_body_length_with_existing_retry_budget(
        #[case] size: usize,
        #[case] message: &str,
    ) {
        let store = Arc::new(PartialBodyStore {
            body: vec![Bytes::from(vec![0; size])],
            failed_downloads: 0,
            ..Default::default()
        });
        let error =
            SmallReader::open_with_expected_size(store.clone(), Path::from("part"), 1, 1024)
                .await
                .unwrap_err();
        assert!(matches!(error.find_root(), Error::IO { .. }), "{error}");
        assert!(error.to_string().contains(message), "{error}");
        assert_eq!(store.requests.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn small_reader_retries_body_then_shares_the_validated_bytes() {
        let store = Arc::new(PartialBodyStore {
            failed_downloads: 1,
            ..Default::default()
        });
        let reader =
            SmallReader::open_with_expected_size(store.clone(), Path::from("part"), 1, 1024)
                .await
                .unwrap();
        let (first, second) = tokio::join!(reader.get_all(), reader.get_range_u64(8..16));
        assert_eq!(first.unwrap(), Bytes::from(vec![7; 1024]));
        assert_eq!(second.unwrap(), Bytes::from(vec![7; 8]));
        assert_eq!(store.requests.load(Ordering::SeqCst), 2);
    }

    #[rstest]
    #[case::truncated(3)]
    #[case::grown(5)]
    #[tokio::test]
    async fn small_reader_checks_replaced_object_on_first_read(#[case] size: usize) {
        let store = memory_backend();
        let path = Path::from("part");
        store
            .put(&path, Bytes::from_static(b"old!").into())
            .await
            .unwrap();
        let opening = SmallReader::open_with_expected_size(store.clone(), path.clone(), 3, 4);
        store
            .put(&path, Bytes::from(vec![0; size]).into())
            .await
            .unwrap();
        let error = opening.await.unwrap_err();
        assert!(
            matches!(error.find_root(), Error::InvalidInput { .. }),
            "{error}"
        );
        assert!(
            error.to_string().contains("expected complete file"),
            "{error}"
        );
    }

    #[rstest]
    #[case::small(0, 0)]
    #[case::large(1, 1)]
    #[tokio::test]
    async fn checked_open_keeps_the_existing_small_file_threshold(
        #[case] extra: usize,
        #[case] expected_heads: usize,
    ) {
        let store = crate::storage::Storage::memory();
        let size = store.block_size() + extra;
        let inner = Arc::new(PartialBodyStore {
            metadata_size: size as u64,
            body: vec![Bytes::from(vec![9; size])],
            failed_downloads: 0,
            ..Default::default()
        });
        let store = store.with_test_backend(inner.clone());
        let reader = store
            .open_with_expected_size(&Path::from("part"), size as u64)
            .await
            .unwrap();
        assert_eq!(reader.get_all().await.unwrap(), Bytes::from(vec![9; size]));
        assert_eq!(inner.head_requests.load(Ordering::SeqCst), expected_heads);
        assert_eq!(inner.requests.load(Ordering::SeqCst), 1 + expected_heads);
    }

    #[tokio::test]
    async fn small_reader_cancellation_drops_the_pending_body() {
        let gate = Arc::new(tokio::sync::Notify::new());
        let store = Arc::new(PartialBodyStore {
            failed_downloads: 0,
            body_gate: Some(gate.clone()),
            ..Default::default()
        });
        let mut opening = Box::pin(SmallReader::open_with_expected_size(
            store.clone(),
            Path::from("part"),
            3,
            1024,
        ));
        assert!(opening.as_mut().now_or_never().is_none());
        assert_eq!(store.requests.load(Ordering::SeqCst), 1);
        drop(opening);
        assert_eq!(Arc::strong_count(&gate), 2); // Test and store only; no pending stream.
        assert_eq!(store.body_polls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn small_reader_try_get_range_sync_ready_and_contended() {
        let store = memory_backend();
        let path = Path::from("small_sync");
        let payload = Bytes::from_static(b"0123456789abcdef");
        store.put(&path, payload.clone().into()).await.unwrap();

        let reader = SmallReader::new(store, path, 3, payload.len());
        // Force download to finish before testing the synchronous slice path.
        assert_eq!(reader.get_all().await.unwrap(), payload);
        assert_eq!(
            reader.try_get_range_sync(4..10).unwrap().unwrap(),
            Bytes::from_static(b"456789")
        );

        // Holding the internal state lock must cause try_get_range_sync to
        // return None immediately rather than blocking the calling thread.
        let _guard = reader.inner.state.lock().unwrap();
        assert!(reader.try_get_range_sync(0..4).is_none());
    }

    #[derive(Debug, Default)]
    struct LazyBatchCalls {
        batches: Vec<Vec<Range<u64>>>,
        after_sync_batches: Vec<Vec<Range<u64>>>,
        stats_batches: Vec<Vec<Range<u64>>>,
        stats_after_sync_batches: Vec<Vec<Range<u64>>>,
        singles: Vec<Range<u64>>,
    }

    #[derive(Debug)]
    struct LazyBatchReader {
        path: Path,
        data: Bytes,
        max_ranges: usize,
        max_bytes: u64,
        calls: Arc<Mutex<LazyBatchCalls>>,
    }

    impl LazyBatchReader {
        fn slice(&self, range: &Range<u64>) -> StorageResult<Bytes> {
            if range.start > range.end || range.end > self.data.len() as u64 {
                return Err(StorageError::Generic {
                    store: "LazyBatchReader",
                    source: format!("invalid range {range:?} for {} bytes", self.data.len()).into(),
                });
            }
            Ok(self.data.slice(range.start as usize..range.end as usize))
        }

        fn slice_all(&self, ranges: &[Range<u64>]) -> StorageResult<Vec<Bytes>> {
            ranges.iter().map(|range| self.slice(range)).collect()
        }
    }

    impl DeepSizeOf for LazyBatchReader {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            self.data.len()
        }
    }

    #[allow(deprecated)]
    impl Reader for LazyBatchReader {
        fn path(&self) -> &Path {
            &self.path
        }
        fn block_size(&self) -> usize {
            4
        }
        fn io_parallelism(&self) -> usize {
            1
        }
        fn max_batched_ranges(&self) -> usize {
            self.max_ranges
        }
        fn max_batched_read_bytes(&self) -> u64 {
            self.max_bytes
        }
        fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
            Box::pin(async move { Ok(self.data.len()) })
        }
        fn size_u64(&self) -> BoxFuture<'_, StorageResult<u64>> {
            Box::pin(async move { Ok(self.data.len() as u64) })
        }
        fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
            self.get_range_u64(range.start as u64..range.end as u64)
        }
        fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, StorageResult<Bytes>> {
            self.calls.lock().unwrap().singles.push(range.clone());
            let result = self.slice(&range);
            Box::pin(async move { result })
        }
        fn get_ranges_u64(
            &self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'static, StorageResult<Vec<Bytes>>> {
            self.calls.lock().unwrap().batches.push(ranges.clone());
            let result = self.slice_all(&ranges);
            Box::pin(async move { result })
        }
        fn get_ranges_after_sync_miss_u64(
            &self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'static, StorageResult<Vec<Bytes>>> {
            self.calls
                .lock()
                .unwrap()
                .after_sync_batches
                .push(ranges.clone());
            let result = self.slice_all(&ranges);
            Box::pin(async move { result })
        }
        fn get_ranges_with_stats_u64(
            &self,
            ranges: Vec<Range<u64>>,
            stats: Arc<dyn IoStatsRecorder>,
        ) -> BoxFuture<'static, StorageResult<Vec<Bytes>>> {
            self.calls
                .lock()
                .unwrap()
                .stats_batches
                .push(ranges.clone());
            stats.record_request(&ranges);
            let result = self.slice_all(&ranges);
            Box::pin(async move { result })
        }
        fn get_ranges_with_stats_after_sync_miss_u64(
            &self,
            ranges: Vec<Range<u64>>,
            stats: Arc<dyn IoStatsRecorder>,
        ) -> BoxFuture<'static, StorageResult<Vec<Bytes>>> {
            self.calls
                .lock()
                .unwrap()
                .stats_after_sync_batches
                .push(ranges.clone());
            stats.record_request(&ranges);
            let result = self.slice_all(&ranges);
            Box::pin(async move { result })
        }
        fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
            Box::pin(async move { Ok(self.data.clone()) })
        }
    }

    #[derive(Debug)]
    struct LazyBatchFactory {
        data: Bytes,
        actual_ranges: usize,
        actual_bytes: u64,
        opens: Arc<AtomicUsize>,
        calls: Arc<Mutex<LazyBatchCalls>>,
    }

    #[lance_derive::async_trait]
    impl RangeReaderFactory for LazyBatchFactory {
        async fn open_range_reader(
            &self,
            ctx: ReaderOpenContext<'_>,
        ) -> StorageResult<Option<Box<dyn Reader>>> {
            self.opens.fetch_add(1, Ordering::Relaxed);
            Ok(Some(Box::new(LazyBatchReader {
                path: ctx.path().clone(),
                data: self.data.clone(),
                max_ranges: self.actual_ranges,
                max_bytes: self.actual_bytes,
                calls: self.calls.clone(),
            })))
        }
    }

    #[derive(Debug, Default)]
    struct LazyCountingStats(AtomicUsize);

    impl IoStatsRecorder for LazyCountingStats {
        fn record_request(&self, _ranges: &[Range<u64>]) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn lazy_batch_reader(
        data: Bytes,
        hint_ranges: usize,
        hint_bytes: u64,
        actual_ranges: usize,
        actual_bytes: u64,
    ) -> (LazyReader, Arc<AtomicUsize>, Arc<Mutex<LazyBatchCalls>>) {
        let opens = Arc::new(AtomicUsize::new(0));
        let calls = Arc::new(Mutex::new(LazyBatchCalls::default()));
        let factory = Arc::new(LazyBatchFactory {
            data: data.clone(),
            actual_ranges,
            actual_bytes,
            opens: opens.clone(),
            calls: calls.clone(),
        });
        let config = BackendConfig::new(memory_backend(), "batchtest")
            .with_range_reader_factory(factory)
            .with_max_batched_ranges_hint(hint_ranges)
            .with_max_batched_read_bytes_hint(hint_bytes);
        let store = Arc::new(TestStorageProvider(config).build(
            url::Url::parse("batchtest:///").unwrap(),
            &StorageParams::default(),
        ));
        let reader =
            LazyReader::new_with_size_u64(store, Path::from("lazy-batch"), Some(data.len() as u64));
        (reader, opens, calls)
    }

    #[tokio::test]
    async fn lazy_reader_reports_hints_and_batches_by_underlying_capability() {
        let data: Bytes = (0u8..64).collect::<Vec<_>>().into();
        let (reader, opens, calls) = lazy_batch_reader(data.clone(), 4, 64, 2, 8);
        assert_eq!(reader.max_batched_ranges(), 4);
        assert_eq!(reader.max_batched_read_bytes(), 64);

        assert!(reader.get_ranges_u64(vec![]).await.unwrap().is_empty());
        assert_eq!(opens.load(Ordering::Relaxed), 0);

        let ranges: Vec<Range<u64>> = vec![0..4, 10..14, 20..22, 30..35];
        let out = reader.get_ranges_u64(ranges.clone()).await.unwrap();
        assert_eq!(out.len(), ranges.len());
        for (range, bytes) in ranges.iter().zip(&out) {
            assert_eq!(
                bytes.as_ref(),
                &data[range.start as usize..range.end as usize]
            );
        }
        assert_eq!(opens.load(Ordering::Relaxed), 1);
        let calls = calls.lock().unwrap();
        assert_eq!(
            calls.batches,
            vec![vec![0..4, 10..14], vec![20..22, 30..35]]
        );
        assert!(calls.singles.is_empty());
        assert!(calls.after_sync_batches.is_empty());
    }

    #[tokio::test]
    async fn lazy_reader_forwards_sync_miss_and_stats_batch_modes() {
        let data: Bytes = (0u8..64).collect::<Vec<_>>().into();
        let (reader, opens, calls) = lazy_batch_reader(data.clone(), 4, 64, 2, 8);
        let ranges: Vec<Range<u64>> = vec![0..4, 10..14, 20..22, 30..35];

        let out = reader
            .get_ranges_after_sync_miss_u64(ranges.clone())
            .await
            .unwrap();
        for (range, bytes) in ranges.iter().zip(&out) {
            assert_eq!(
                bytes.as_ref(),
                &data[range.start as usize..range.end as usize]
            );
        }
        let stats = Arc::new(LazyCountingStats::default());
        reader
            .get_ranges_with_stats_u64(ranges.clone(), stats.clone())
            .await
            .unwrap();
        let stats_after_miss = Arc::new(LazyCountingStats::default());
        reader
            .get_ranges_with_stats_after_sync_miss_u64(ranges, stats_after_miss.clone())
            .await
            .unwrap();

        assert_eq!(opens.load(Ordering::Relaxed), 3);
        assert_eq!(stats.0.load(Ordering::Relaxed), 2);
        assert_eq!(stats_after_miss.0.load(Ordering::Relaxed), 2);
        let calls = calls.lock().unwrap();
        assert_eq!(calls.after_sync_batches, vec![vec![0..4, 10..14]]);
        assert_eq!(
            calls.stats_batches,
            vec![
                vec![0..4, 10..14],
                vec![20..22, 30..35],
                vec![20..22, 30..35],
            ]
        );
        assert_eq!(calls.stats_after_sync_batches, vec![vec![0..4, 10..14]]);
        assert_eq!(calls.batches, vec![vec![20..22, 30..35]]);
        assert!(calls.singles.is_empty());
    }

    #[tokio::test]
    async fn lazy_reader_splits_when_underlying_only_supports_single_ranges() {
        let data: Bytes = (0u8..32).collect::<Vec<_>>().into();
        let (reader, opens, calls) = lazy_batch_reader(data.clone(), 4, u64::MAX, 1, u64::MAX);
        let out = reader.get_ranges_u64(vec![0..4, 10..14]).await.unwrap();
        assert_eq!(out, vec![data.slice(0..4), data.slice(10..14),]);
        assert_eq!(opens.load(Ordering::Relaxed), 1);
        let calls = calls.lock().unwrap();
        assert_eq!(calls.singles, vec![0..4, 10..14]);
        assert!(calls.batches.is_empty());
    }
}
