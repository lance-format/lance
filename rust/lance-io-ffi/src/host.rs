// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Host side: use a provider received through the C interface as a lance-io provider.
//!
//! [`ForeignProvider::import`] turns an [`FfiProvider`] into a [`StorageProvider`].
//! Registered under a URL scheme in a `StorageRegistry`, it serves Lance exactly like a
//! built-in store: block size, I/O parallelism, retries, tracing, metrics and wrappers are all
//! applied on this side. Interface version 1 is read-only, so writes fail with
//! `storage::Error::NotSupported`.
//!
//! External stores serve keys relative to the URL authority: `example://bucket/a/b` reads
//! `a/b`. This adapter uses the default provider path and prefix rules; it does not translate
//! custom mappings from existing Lance providers.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::future::Future;
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};

use async_trait::async_trait;
use bytes::Bytes;
use chrono::DateTime;
use futures::StreamExt;
use futures::stream::{self, BoxStream};
use lance_core::{Error, Result};
use lance_io::storage::BackendConfig;
use lance_io::storage::{
    self, Capabilities, DEFAULT_CLOUD_IO_PARALLELISM, DeleteReport, DeleteTarget, ListEntry,
    ListMode, ListPage, ListRequest, Metadata, Pagination, Path, ReadGuard, ReadOptions,
    ReadResponse, ReadSpan, StatOptions, StorageBackend, StorageParams, StorageProvider,
    StorageWriter, WriteCondition, WritePayload,
};
use tokio::sync::oneshot;
use url::Url;

use crate::abi::{
    ErrorKind, FfiBuffer, FfiByteStream, FfiChunkCompletion, FfiError, FfiGetCompletion, FfiGetFn,
    FfiGetOptions, FfiGetResult, FfiHeader, FfiKeyValue, FfiListCompletion, FfiListFn, FfiListPage,
    FfiListRequest, FfiObjectMeta, FfiOpenStoreCompletion, FfiOpenStoreFn, FfiOpenStoreRequest,
    FfiOperation, FfiProvider, FfiRange, FfiReleaseFn, FfiStore, FfiStr, RangeKind,
    STORE_LEXICALLY_ORDERED_LIST, STORE_PAGINATED_LIST, read_versioned,
};
use crate::contain_panic;

/// Keys per list page when the store lists in lexical order, so a reader that stops early (such
/// as the search for the newest manifest) reads one page. Matches common object store limits.
const LIST_PAGE_SIZE: u64 = 1000;

/// A provider received through the C interface, usable as a lance-io [`StorageProvider`].
///
/// ```
/// use std::sync::Arc;
///
/// use lance_io::storage::{Storage, StorageParams, StorageRegistry};
/// use lance_io_ffi::export::{ExportProvider, ExportStore, ExportedProvider, OpenStoreRequest};
/// use lance_io_ffi::host::ForeignProvider;
/// use object_store::memory::InMemory;
/// use object_store::{ObjectStoreExt, path::Path};
///
/// #[derive(Debug)]
/// struct MemoryProvider(Arc<InMemory>);
///
/// #[async_trait::async_trait]
/// impl ExportProvider for MemoryProvider {
///     async fn open_store(&self, _request: OpenStoreRequest) -> object_store::Result<ExportStore> {
///         Ok(ExportStore::new(self.0.clone()).with_lexically_ordered_list(true))
///     }
/// }
///
/// # tokio::runtime::Runtime::new().unwrap().block_on(async {
/// let backend = Arc::new(InMemory::new());
/// backend.put(&Path::from("data/greeting.txt"), "hello".into()).await?;
///
/// // Normally the provider comes from a separately built library, for example through a
/// // Python capsule. Here it is exported in process.
/// let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build()?;
/// let exported = ExportedProvider::new("memory", MemoryProvider(backend), runtime)?;
/// // SAFETY: `exported` is a valid provider for the duration of the call.
/// let provider = unsafe { ForeignProvider::import(exported.as_ffi()) }?;
///
/// let registry = Arc::new(StorageRegistry::default());
/// registry.insert("example", Arc::new(provider));
/// let (store, path) = Storage::from_uri_and_params(
///     registry,
///     "example://bucket/data/greeting.txt",
///     &StorageParams::default(),
/// )
/// .await?;
/// assert_eq!(store.read_one_all(&path).await?.as_ref(), b"hello");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// # }).unwrap();
/// ```
pub struct ForeignProvider {
    provider: Arc<ProviderHandle>,
}

impl ForeignProvider {
    /// Import the provider `provider` points to, adding a reference of its own.
    ///
    /// The caller keeps the reference it holds (for example the one a Python capsule owns) and
    /// releases it as usual. Fails if the provider speaks another interface major version, its
    /// struct is too small, or a required function is missing.
    ///
    /// # Safety
    ///
    /// `provider` is null or points to an [`FfiProvider`] that follows the interface contract
    /// and stays valid for the duration of this call.
    ///
    /// The code of the library the provider comes from must stay loaded for as long as anything
    /// derived from it can still call into it, which outlives this value: stores opened through
    /// it, body streams, running operations and their completions, every [`bytes::Bytes`] read
    /// through it (each frees its memory with the provider's code when dropped), and the
    /// provider's own background work, such as a runtime still shutting down after its last
    /// reference is released. The interface does not signal when all of that has finished, so
    /// unless the loader can prove it by other means, it should keep the library loaded until
    /// the process exits.
    pub unsafe fn import(provider: *const FfiProvider) -> Result<Self> {
        let ffi = read_versioned(provider).map_err(|error| {
            Error::invalid_input(format!("cannot import object store provider: {error}"))
        })?;
        let (Some(retain), Some(release), Some(open_store)) =
            (ffi.retain, ffi.release, ffi.open_store)
        else {
            return Err(Error::invalid_input(format!(
                "cannot import object store provider: a required function is missing (retain: {}, release: {}, open_store: {})",
                ffi.retain.is_some(),
                ffi.release.is_some(),
                ffi.open_store.is_some()
            )));
        };
        let name = match ffi.name.as_str() {
            Ok(Some(name)) => name.to_string(),
            Ok(None) => "unnamed".to_string(),
            Err(error) => {
                return Err(Error::invalid_input(format!(
                    "cannot import object store provider: its name is not UTF-8: {error}"
                )));
            }
        };
        retain(ffi.data);
        Ok(Self {
            provider: Arc::new(ProviderHandle {
                ffi,
                open_store,
                release,
                name,
            }),
        })
    }

    /// The name the provider gave itself.
    pub fn name(&self) -> &str {
        &self.provider.name
    }

    async fn open_store(
        &self,
        url: &str,
        storage_options: &HashMap<String, String>,
    ) -> Result<Arc<StoreHandle>> {
        let provider = &self.provider;
        let pending = {
            let options: Vec<FfiKeyValue> = storage_options
                .iter()
                .map(|(key, value)| FfiKeyValue {
                    key: FfiStr::new(key),
                    value: FfiStr::new(value),
                })
                .collect();
            let request = FfiOpenStoreRequest {
                header: FfiHeader::of::<FfiOpenStoreRequest>(),
                url: FfiStr::new(url),
                storage_options: options.as_ptr(),
                storage_options_len: options.len(),
            };
            let (ctx, receiver) = completion_context::<StoreHandle>();
            let done = FfiOpenStoreCompletion {
                ctx,
                complete: Some(complete_open_store),
            };
            // SAFETY: the provider is alive, and the request outlives the call.
            let operation = unsafe { (provider.open_store)(provider.ffi.data, &request, done) };
            PendingOperation::new(receiver, operation)
        };
        let mut store = pending
            .await
            .map_err(|error| error.into_lance(&provider.name, url))?;
        store.provider.clone_from(&provider.name);
        Ok(Arc::new(store))
    }
}

impl fmt::Debug for ForeignProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ForeignProvider")
            .field("name", &self.provider.name)
            .field("abi_minor", &self.provider.ffi.header.abi_minor)
            .finish()
    }
}

#[async_trait]
impl StorageProvider for ForeignProvider {
    async fn new_backend(&self, base_path: Url, params: &StorageParams) -> Result<BackendConfig> {
        let storage_options = params.storage_options().cloned().unwrap_or_default();
        let store = self
            .open_store(base_path.as_str(), &storage_options)
            .await?;
        let block_size = usize::try_from(store.ffi.block_size)
            .ok()
            .filter(|size| *size > 0);
        let io_parallelism = usize::try_from(store.ffi.io_parallelism)
            .ok()
            .filter(|parallelism| *parallelism > 0)
            .unwrap_or(DEFAULT_CLOUD_IO_PARALLELISM);
        let store_prefix = self.calculate_storage_prefix(&base_path, params.storage_options())?;
        let backend = Arc::new(ForeignBackend { store });
        let mut config = BackendConfig::new(backend, base_path.scheme());
        config.store_prefix = Some(store_prefix);
        if let Some(block_size) = block_size {
            config = config.with_block_size(block_size);
        }
        config.io_parallelism = io_parallelism;
        Ok(config)
    }
}

struct ProviderHandle {
    ffi: FfiProvider,
    open_store: FfiOpenStoreFn,
    release: FfiReleaseFn,
    name: String,
}

// SAFETY: provider functions are thread-safe by the interface contract.
unsafe impl Send for ProviderHandle {}
// SAFETY: as above.
unsafe impl Sync for ProviderHandle {}

impl Drop for ProviderHandle {
    fn drop(&mut self) {
        // SAFETY: gives back the reference `ForeignProvider::import` added.
        unsafe { (self.release)(self.ffi.data) }
    }
}

/// An open store, released when the last user drops it.
struct StoreHandle {
    ffi: FfiStore,
    get: FfiGetFn,
    list: Option<FfiListFn>,
    release: FfiReleaseFn,
    provider: String,
}

// SAFETY: store functions are thread-safe by the interface contract.
unsafe impl Send for StoreHandle {}
// SAFETY: as above.
unsafe impl Sync for StoreHandle {}

impl StoreHandle {
    fn is_list_lexically_ordered(&self) -> bool {
        self.ffi.capabilities & STORE_LEXICALLY_ORDERED_LIST != 0
    }

    fn read_only(&self, operation: &str, path: &Path) -> storage::Error {
        storage::Error::NotSupported {
            source: format!(
                "object store provider '{}' is read-only: interface version 1 cannot {operation} '{path}'",
                self.provider
            )
            .into(),
        }
    }
}

impl Drop for StoreHandle {
    fn drop(&mut self) {
        // SAFETY: gives back the one reference the host holds.
        unsafe { (self.release)(self.ffi.data) }
    }
}

impl fmt::Debug for StoreHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoreHandle")
            .field("provider", &self.provider)
            .field("capabilities", &self.ffi.capabilities)
            .finish()
    }
}

/// An error the provider reported, or a violation of the interface contract.
#[derive(Debug)]
struct ForeignError {
    kind: ErrorKind,
    message: String,
}

impl ForeignError {
    fn protocol(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Generic,
            message: format!("interface contract violated: {}", message.into()),
        }
    }

    /// Take over an error the provider handed over.
    ///
    /// # Safety
    ///
    /// `error` follows the [`FfiError`] contract and its message is not used elsewhere.
    unsafe fn adopt(error: FfiError) -> Self {
        let message = OwnedBuffer(error.message);
        Self {
            kind: ErrorKind::from_raw(error.kind),
            message: String::from_utf8_lossy(message.as_ref()).into_owned(),
        }
    }

    fn into_storage(self, path: &str, provider: &str) -> storage::Error {
        use storage::Error as OSError;
        let path = path.to_string();
        let source = format!("object store provider '{provider}': {}", self.message).into();
        match self.kind {
            ErrorKind::NotFound => OSError::NotFound { path, source },
            ErrorKind::AlreadyExists => OSError::AlreadyExists { path, source },
            ErrorKind::Precondition => OSError::Precondition { path, source },
            ErrorKind::NotModified => OSError::Precondition { path, source },
            ErrorKind::PermissionDenied => OSError::PermissionDenied { path, source },
            ErrorKind::Unauthenticated => OSError::Unauthenticated { path, source },
            ErrorKind::NotSupported => OSError::NotSupported { source },
            ErrorKind::NotImplemented => OSError::NotSupported { source },
            ErrorKind::InvalidArgument => OSError::InvalidInput { source },
            ErrorKind::InvalidPath => OSError::InvalidPath { source },
            ErrorKind::Generic | ErrorKind::Cancelled | ErrorKind::Panicked => OSError::Io {
                status: None,
                retryable: false,
                source,
            },
        }
    }

    fn into_lance(self, provider: &str, url: &str) -> Error {
        let message = format!(
            "object store provider '{provider}' could not open '{url}': {}",
            self.message
        );
        match self.kind {
            ErrorKind::NotFound => Error::not_found(message),
            ErrorKind::InvalidPath | ErrorKind::InvalidArgument => Error::invalid_input(message),
            ErrorKind::NotSupported | ErrorKind::NotImplemented => Error::not_supported(message),
            _ => Error::io(message),
        }
    }
}

type Outcome<T> = std::result::Result<T, ForeignError>;

/// A completion context: the boxed sending half of a channel the waiting future reads.
fn completion_context<T>() -> (*mut c_void, oneshot::Receiver<Outcome<T>>) {
    let (sender, receiver) = oneshot::channel::<Outcome<T>>();
    (Box::into_raw(Box::new(sender)).cast(), receiver)
}

/// Send an outcome through a context made by [`completion_context`], freeing it.
///
/// # Safety
///
/// `ctx` came from `completion_context::<T>` and has not been used.
unsafe fn deliver<T>(ctx: *mut c_void, outcome: impl FnOnce() -> Outcome<T>) {
    let sender = Box::from_raw(ctx.cast::<oneshot::Sender<Outcome<T>>>());
    contain_panic("completion", move || {
        // Without a receiver the waiting future was dropped; dropping the outcome releases it.
        let _ = sender.send(outcome());
    });
}

/// The outcome of a completion: its error, or its result taken over by `adopt`.
///
/// # Safety
///
/// The pointers follow the completion contract: each is null or points to a value whose
/// ownership moves to the host.
unsafe fn take_outcome<R, T>(
    result: *mut R,
    error: *mut FfiError,
    adopt: impl FnOnce(*mut R) -> Outcome<T>,
) -> Outcome<T> {
    if !error.is_null() {
        return Err(ForeignError::adopt(error.read()));
    }
    if result.is_null() {
        return Err(ForeignError::protocol(
            "a completion carried neither a result nor an error",
        ));
    }
    adopt(result)
}

extern "C" fn complete_open_store(ctx: *mut c_void, store: *mut FfiStore, error: *mut FfiError) {
    // SAFETY: `ctx` is ours and the provider hands over a valid store or error.
    unsafe {
        deliver(ctx, || {
            take_outcome(store, error, |store| adopt_store(store))
        })
    }
}

extern "C" fn complete_get(ctx: *mut c_void, result: *mut FfiGetResult, error: *mut FfiError) {
    // SAFETY: `ctx` is ours and the provider hands over a valid result or error.
    unsafe {
        deliver(ctx, || {
            take_outcome(result, error, |result| adopt_get_result(result))
        })
    }
}

extern "C" fn complete_list(ctx: *mut c_void, page: *mut FfiListPage, error: *mut FfiError) {
    // SAFETY: `ctx` is ours and the provider hands over a valid page or error.
    unsafe {
        deliver(ctx, || {
            take_outcome(page, error, |page| adopt_list_page(page))
        })
    }
}

extern "C" fn complete_chunk(ctx: *mut c_void, chunk: *mut FfiBuffer, error: *mut FfiError) {
    // SAFETY: `ctx` is ours and the provider hands over a valid chunk or error, or neither at
    // the end of the stream.
    unsafe {
        deliver(ctx, || {
            if !error.is_null() {
                return Err(ForeignError::adopt(error.read()));
            }
            if chunk.is_null() {
                return Ok(None);
            }
            Ok(Some(OwnedBuffer(chunk.read())))
        })
    }
}

/// # Safety
///
/// `store` points to a store whose reference moves to the host.
unsafe fn adopt_store(store: *mut FfiStore) -> Outcome<StoreHandle> {
    let ffi = read_versioned(store.cast_const())
        .map_err(|error| ForeignError::protocol(format!("invalid store: {error}")))?;
    let Some(release) = ffi.release else {
        return Err(ForeignError::protocol("the store has no release function"));
    };
    let Some(get) = ffi.get else {
        release(ffi.data);
        return Err(ForeignError::protocol("the store has no get function"));
    };
    Ok(StoreHandle {
        list: ffi.list,
        ffi,
        get,
        release,
        provider: String::new(),
    })
}

/// Bytes the provider handed over, released through the provider when dropped.
struct OwnedBuffer(FfiBuffer);

// SAFETY: the bytes are immutable until released, and release may run on any thread.
unsafe impl Send for OwnedBuffer {}
// SAFETY: as above.
unsafe impl Sync for OwnedBuffer {}

impl OwnedBuffer {
    fn into_bytes(self) -> Bytes {
        if self.0.len == 0 {
            return Bytes::new();
        }
        Bytes::from_owner(self)
    }
}

impl AsRef<[u8]> for OwnedBuffer {
    fn as_ref(&self) -> &[u8] {
        if self.0.ptr.is_null() || self.0.len == 0 {
            return &[];
        }
        // SAFETY: the provider keeps `len` bytes at `ptr` valid until release.
        unsafe { std::slice::from_raw_parts(self.0.ptr, self.0.len) }
    }
}

impl Drop for OwnedBuffer {
    fn drop(&mut self) {
        if let Some(release) = self.0.release {
            // SAFETY: the buffer is released exactly once, here.
            unsafe { release(self.0.owner) }
        }
    }
}

/// A body stream the provider handed over, released through the provider when dropped.
struct OwnedByteStream(FfiByteStream);

// SAFETY: stream functions may be called from any thread, one `next` at a time, which
// `&mut self` in `next_chunk` enforces.
unsafe impl Send for OwnedByteStream {}

impl OwnedByteStream {
    async fn next_chunk(&mut self) -> Outcome<Option<OwnedBuffer>> {
        let Some(next) = self.0.next else {
            return Err(ForeignError::protocol("a body stream has no next function"));
        };
        let pending = {
            let (ctx, receiver) = completion_context::<Option<OwnedBuffer>>();
            let done = FfiChunkCompletion {
                ctx,
                complete: Some(complete_chunk),
            };
            // SAFETY: the stream is alive and no other `next` is running.
            let operation = unsafe { next(self.0.data, done) };
            PendingOperation::new(receiver, operation)
        };
        pending.await
    }
}

impl Drop for OwnedByteStream {
    fn drop(&mut self) {
        if let Some(release) = self.0.release {
            // SAFETY: the stream is released exactly once, here.
            unsafe { release(self.0.data) }
        }
    }
}

/// An operation handle, released when dropped.
struct OperationHandle(FfiOperation);

// SAFETY: operation functions may be called from any thread.
unsafe impl Send for OperationHandle {}

impl OperationHandle {
    fn cancel(&mut self) {
        if self.0.data.is_null() {
            return;
        }
        if let Some(cancel) = self.0.cancel.take() {
            // SAFETY: the handle is alive, and cancel runs at most once and before release.
            unsafe { cancel(self.0.data) }
        }
    }
}

impl Drop for OperationHandle {
    fn drop(&mut self) {
        if self.0.data.is_null() {
            return;
        }
        if let Some(release) = self.0.release {
            // SAFETY: the handle is released exactly once, here.
            unsafe { release(self.0.data) }
        }
    }
}

/// Waits for a submitted operation. Dropped before the operation completes, it cancels it; the
/// late completion then frees the context and releases whatever it carries.
struct PendingOperation<T> {
    receiver: oneshot::Receiver<Outcome<T>>,
    operation: OperationHandle,
    is_finished: bool,
}

impl<T> PendingOperation<T> {
    fn new(receiver: oneshot::Receiver<Outcome<T>>, operation: FfiOperation) -> Self {
        Self {
            receiver,
            operation: OperationHandle(operation),
            is_finished: false,
        }
    }
}

impl<T> Future for PendingOperation<T> {
    type Output = Outcome<T>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Outcome<T>> {
        let outcome = ready!(Pin::new(&mut self.receiver).poll(cx));
        self.is_finished = true;
        Poll::Ready(outcome.unwrap_or_else(|_| {
            Err(ForeignError::protocol(
                "an operation ended without delivering an outcome",
            ))
        }))
    }
}

impl<T> Drop for PendingOperation<T> {
    fn drop(&mut self) {
        if !self.is_finished {
            self.operation.cancel();
        }
    }
}

/// # Safety
///
/// Unless absent, `value` points to `len` readable bytes for `'a`.
unsafe fn read_str<'a>(value: FfiStr, what: &str) -> Outcome<Option<&'a str>> {
    value
        .as_str()
        .map_err(|error| ForeignError::protocol(format!("{what} is not UTF-8: {error}")))
}

fn parse_path(value: &str, what: &str) -> Outcome<Path> {
    Path::parse(value).map_err(|error| ForeignError {
        kind: ErrorKind::InvalidPath,
        message: format!("the provider returned an invalid {what} '{value}': {error}"),
    })
}

/// # Safety
///
/// The strings of `meta` are valid for the duration of the call.
unsafe fn meta_from_ffi(meta: &FfiObjectMeta) -> Outcome<Metadata> {
    let location = read_str(meta.location, "location")?
        .ok_or_else(|| ForeignError::protocol("object metadata without a location"))?;
    let last_modified =
        DateTime::from_timestamp(meta.last_modified.seconds, meta.last_modified.nanos).ok_or_else(
            || {
                ForeignError::protocol(format!(
                    "last_modified of '{location}' is out of range: {} seconds and {} nanoseconds",
                    meta.last_modified.seconds, meta.last_modified.nanos
                ))
            },
        )?;
    Ok(Metadata {
        location: parse_path(location, "location")?,
        last_modified,
        size: meta.size,
        e_tag: read_str(meta.e_tag, "e_tag")?.map(str::to_string),
        version: read_str(meta.version, "version")?.map(str::to_string),
    })
}

/// # Safety
///
/// Unless `len == 0`, `ptr` points to `len` readable values for `'a`.
unsafe fn read_array<'a, T>(ptr: *const T, len: usize, what: &str) -> Outcome<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(ForeignError::protocol(format!(
            "{what} has {len} elements but a null array"
        )));
    }
    Ok(std::slice::from_raw_parts(ptr, len))
}

struct ForeignGetResult {
    meta: Metadata,
    range: Range<u64>,
    chunks: Vec<OwnedBuffer>,
    rest: Option<OwnedByteStream>,
}

/// # Safety
///
/// `result` points to a get result whose ownership moves to the host.
unsafe fn adopt_get_result(result: *mut FfiGetResult) -> Outcome<ForeignGetResult> {
    let result = read_versioned(result.cast_const())
        .map_err(|error| ForeignError::protocol(format!("invalid get result: {error}")))?;
    // Take over the chunks and the stream before the owner is released: they outlive it.
    let chunks = read_array(result.body, result.body_len, "the get result body").map(|body| {
        body.iter()
            .map(|chunk| OwnedBuffer(std::ptr::read(chunk)))
            .collect::<Vec<_>>()
    });
    let rest = (!result.body_rest.data.is_null()).then(|| OwnedByteStream(result.body_rest));
    let meta = meta_from_ffi(&result.meta);
    if let Some(release) = result.release {
        release(result.owner);
    }
    Ok(ForeignGetResult {
        meta: meta?,
        range: result.range_start..result.range_end,
        chunks: chunks?,
        rest,
    })
}

struct ForeignListPage {
    objects: Vec<Metadata>,
    common_prefixes: Vec<Path>,
    next_page_token: Option<String>,
}

/// # Safety
///
/// `page` points to a list page whose ownership moves to the host.
unsafe fn adopt_list_page(page: *mut FfiListPage) -> Outcome<ForeignListPage> {
    let page = read_versioned(page.cast_const())
        .map_err(|error| ForeignError::protocol(format!("invalid list page: {error}")))?;
    let converted = convert_list_page(&page);
    if let Some(release) = page.release {
        release(page.owner);
    }
    converted
}

/// # Safety
///
/// The arrays and strings of `page` are valid for the duration of the call.
unsafe fn convert_list_page(page: &FfiListPage) -> Outcome<ForeignListPage> {
    let objects = read_array(page.objects, page.objects_len, "the list page objects")?
        .iter()
        .map(|meta| meta_from_ffi(meta))
        .collect::<Outcome<Vec<_>>>()?;
    let common_prefixes = read_array(
        page.common_prefixes,
        page.common_prefixes_len,
        "the list page common prefixes",
    )?
    .iter()
    .map(|prefix| {
        let prefix = read_str(*prefix, "common prefix")?
            .ok_or_else(|| ForeignError::protocol("an absent common prefix"))?;
        parse_path(prefix, "common prefix")
    })
    .collect::<Outcome<Vec<_>>>()?;
    Ok(ForeignListPage {
        objects,
        common_prefixes,
        next_page_token: read_str(page.next_page_token, "next_page_token")?.map(str::to_string),
    })
}

fn get_options_to_ffi(options: &ReadOptions, head: bool) -> FfiGetOptions {
    let range = match &options.span {
        ReadSpan::Full => FfiRange::default(),
        ReadSpan::Range(r) if r.end == u64::MAX => FfiRange {
            kind: RangeKind::Offset as u32,
            start: r.start,
            end: 0,
        },
        ReadSpan::Range(r) => FfiRange {
            kind: RangeKind::Bounded as u32,
            start: r.start,
            end: r.end,
        },
        ReadSpan::Suffix(n) => FfiRange {
            kind: RangeKind::Suffix as u32,
            start: *n,
            end: 0,
        },
    };
    let (etag, version) = match &options.guard {
        Some(ReadGuard::IfMatch(value)) => (Some(value.as_str()), None),
        Some(ReadGuard::Version(value)) => (None, Some(value.as_str())),
        None => (None, None),
    };
    FfiGetOptions {
        header: FfiHeader::of::<FfiGetOptions>(),
        range,
        if_match: FfiStr::from_option(etag),
        version: FfiStr::from_option(version),
        if_none_match: FfiStr::from_option(None),
        if_modified_since: Default::default(),
        if_unmodified_since: Default::default(),
        head: u8::from(head),
    }
}

struct ListPageRequest {
    prefix: Option<String>,
    offset: Option<String>,
    page_token: Option<String>,
    max_keys: u64,
    has_delimiter: bool,
}

async fn list_page(
    store: &StoreHandle,
    request: &ListPageRequest,
) -> storage::Result<ForeignListPage> {
    let Some(list) = store.list else {
        return Err(storage::Error::NotSupported {
            source: format!(
                "object store provider '{}' does not support listing",
                store.provider
            )
            .into(),
        });
    };
    let pending = {
        let ffi_request = FfiListRequest {
            header: FfiHeader::of::<FfiListRequest>(),
            prefix: FfiStr::from_option(request.prefix.as_deref()),
            offset: FfiStr::from_option(request.offset.as_deref()),
            page_token: FfiStr::from_option(request.page_token.as_deref()),
            max_keys: request.max_keys,
            delimiter: u8::from(request.has_delimiter),
        };
        let (ctx, receiver) = completion_context::<ForeignListPage>();
        let done = FfiListCompletion {
            ctx,
            complete: Some(complete_list),
        };
        // SAFETY: the store is alive, and the request outlives the call.
        let operation = unsafe { list(store.ffi.data, &ffi_request, done) };
        PendingOperation::new(receiver, operation)
    };
    pending.await.map_err(|error| {
        error.into_storage(
            request.prefix.as_deref().unwrap_or_default(),
            &store.provider,
        )
    })
}

fn body_stream(
    chunks: Vec<OwnedBuffer>,
    rest: Option<OwnedByteStream>,
    store: Arc<StoreHandle>,
    location: Path,
) -> BoxStream<'static, storage::Result<Bytes>> {
    let leading = stream::iter(chunks.into_iter().map(|chunk| Ok(chunk.into_bytes())));
    let Some(rest) = rest else {
        return leading.boxed();
    };
    // Ending the stream drops `rest`, which releases it; so does dropping the stream early.
    let rest = stream::try_unfold(rest, move |mut rest| {
        let store = store.clone();
        let location = location.clone();
        async move {
            let chunk = rest
                .next_chunk()
                .await
                .map_err(|error| error.into_storage(location.as_ref(), &store.provider))?;
            Ok::<_, storage::Error>(chunk.map(|chunk| (chunk.into_bytes(), rest)))
        }
    });
    leading.chain(rest).boxed()
}

#[derive(Debug)]
struct ForeignBackend {
    store: Arc<StoreHandle>,
}

impl fmt::Display for ForeignBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ForeignBackend({})", self.store.provider)
    }
}

impl ForeignBackend {
    async fn get(
        &self,
        location: &Path,
        options: ReadOptions,
        is_head: bool,
    ) -> storage::Result<ReadResponse> {
        let path = location.as_ref();
        let pending = {
            let ffi_options = get_options_to_ffi(&options, is_head);
            let (ctx, receiver) = completion_context::<ForeignGetResult>();
            let done = FfiGetCompletion {
                ctx,
                complete: Some(complete_get),
            };
            // SAFETY: the store is alive, and the arguments outlive the call.
            let operation = unsafe {
                (self.store.get)(self.store.ffi.data, FfiStr::new(path), &ffi_options, done)
            };
            PendingOperation::new(receiver, operation)
        };
        let result = pending
            .await
            .map_err(|error| error.into_storage(path, &self.store.provider))?;
        let payload = if is_head {
            stream::empty().boxed()
        } else {
            body_stream(
                result.chunks,
                result.rest,
                self.store.clone(),
                location.clone(),
            )
        };

        let meta = result.meta;
        if !is_head {
            let expected = match &options.span {
                ReadSpan::Full => 0..meta.size,
                ReadSpan::Range(range) if !range.is_empty() && range.start < meta.size => {
                    range.start..range.end.min(meta.size)
                }
                ReadSpan::Suffix(size) if *size > 0 => meta.size.saturating_sub(*size)..meta.size,
                _ => {
                    return Err(storage::Error::InvalidRange {
                        path: location.to_string(),
                        source: format!(
                            "invalid read span {:?} for {} bytes",
                            options.span, meta.size
                        )
                        .into(),
                    });
                }
            };
            if result.range != expected {
                return Err(storage::Error::Io {
                    status: None,
                    retryable: false,
                    source: format!(
                        "foreign read of {location} returned {:?}, expected {expected:?}",
                        result.range
                    )
                    .into(),
                });
            }
        }
        let valid = match &options.guard {
            Some(ReadGuard::IfMatch(etag)) => etag == "*" || meta.e_tag.as_ref() == Some(etag),
            Some(ReadGuard::Version(version)) => meta.version.as_ref() == Some(version),
            None => true,
        };
        if !valid || (options.snapshot && meta.location != *location) {
            return Err(storage::Error::Precondition {
                path: location.to_string(),
                source: "foreign response does not match read guard".into(),
            });
        }
        let resume = match options.guard {
            Some(ReadGuard::Version(id)) if !id.is_empty() => Some(ReadGuard::Version(id)),
            _ => meta
                .e_tag
                .as_ref()
                .filter(|v| storage::strong_etag(v))
                .cloned()
                .map(ReadGuard::IfMatch)
                .or_else(|| {
                    meta.version
                        .clone()
                        .filter(|v| !v.is_empty())
                        .map(ReadGuard::Version)
                }),
        };
        Ok(ReadResponse {
            meta,
            range: result.range,
            body: payload,
            resume,
        })
    }
}

#[async_trait]
impl StorageBackend for ForeignBackend {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            ordered_list: self.store.is_list_lexically_ordered(),
            pagination: if self.store.ffi.capabilities & STORE_PAGINATED_LIST != 0
                && self.store.list.is_some()
            {
                Pagination::Fixed
            } else {
                Pagination::Stream
            },
            ..Default::default()
        }
    }
    async fn read(&self, path: &Path, options: ReadOptions) -> storage::Result<ReadResponse> {
        self.get(path, options, false).await
    }
    async fn stat(&self, path: &Path, options: StatOptions) -> storage::Result<Metadata> {
        Ok(self
            .get(
                path,
                ReadOptions {
                    guard: options.guard,
                    cacheable: options.cacheable,
                    ..Default::default()
                },
                true,
            )
            .await?
            .meta)
    }
    async fn write(
        &self,
        path: &Path,
        _: WritePayload,
        _: WriteCondition,
    ) -> storage::Result<Option<String>> {
        Err(self.store.read_only("put", path))
    }
    async fn writer(
        &self,
        path: &Path,
        _: WriteCondition,
    ) -> storage::Result<Box<dyn StorageWriter>> {
        Err(self.store.read_only("upload", path))
    }
    async fn copy(&self, _: &Path, path: &Path, _: WriteCondition) -> storage::Result<()> {
        Err(self.store.read_only("copy", path))
    }
    async fn rename(&self, _: &Path, path: &Path, _: WriteCondition) -> storage::Result<()> {
        Err(self.store.read_only("rename", path))
    }
    async fn delete(&self, _: &[DeleteTarget]) -> storage::Result<DeleteReport> {
        Err(self.store.read_only("delete", &Path::default()))
    }
    fn list(&self, req: ListRequest) -> BoxStream<'static, storage::Result<ListPage>> {
        let store = self.store.clone();
        let paged = req.limit.is_some() || req.page_token.is_some();
        let prefix = if paged {
            req.prefix
        } else {
            req.prefix
                .filter(|s| !s.is_empty())
                .map(|s| format!("{}/", s.trim_end_matches('/')))
        };
        let request = ListPageRequest {
            prefix,
            offset: req.offset,
            page_token: req.page_token,
            has_delimiter: req.mode == ListMode::Children,
            max_keys: req.limit.map_or_else(
                || {
                    if store.is_list_lexically_ordered() {
                        LIST_PAGE_SIZE
                    } else {
                        0
                    }
                },
                |v| v.get(),
            ),
        };
        stream::try_unfold(Some(request), move |request| {
            let store = store.clone();
            async move {
                let Some(mut request) = request else {
                    return Ok(None);
                };
                let page = list_page(&store, &request).await?;
                let entries = page
                    .objects
                    .into_iter()
                    .map(|meta| ListEntry::Object {
                        meta,
                        raw_key: None,
                    })
                    .chain(
                        page.common_prefixes
                            .into_iter()
                            .map(|location| ListEntry::Prefix {
                                location,
                                raw_key: None,
                            }),
                    )
                    .collect();
                request.page_token = page.next_page_token.clone();
                let next = (!paged && request.page_token.is_some()).then_some(request);
                Ok(Some((
                    ListPage {
                        entries,
                        next_token: page.next_page_token,
                    },
                    next,
                )))
            }
        })
        .boxed()
    }
}

#[cfg(all(test, feature = "export"))]
mod tests {
    use futures::TryStreamExt;
    use object_store::ObjectStoreExt;
    use object_store::memory::InMemory;
    use rstest::rstest;

    use super::*;
    use crate::export::{ExportProvider, ExportStore, ExportedProvider, OpenStoreRequest};

    #[derive(Debug)]
    struct MemoryProvider {
        store: Arc<InMemory>,
        is_ordered: bool,
    }

    #[async_trait]
    impl ExportProvider for MemoryProvider {
        async fn open_store(
            &self,
            _request: OpenStoreRequest,
        ) -> object_store::Result<ExportStore> {
            Ok(ExportStore::new(self.store.clone()).with_lexically_ordered_list(self.is_ordered))
        }
    }

    async fn split_store(is_ordered: bool) -> (Arc<InMemory>, ForeignBackend) {
        let backend = Arc::new(InMemory::new());
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let provider = MemoryProvider {
            store: backend.clone(),
            is_ordered,
        };
        let exported = ExportedProvider::new("memory", provider, runtime).unwrap();
        let provider = unsafe { ForeignProvider::import(exported.as_ffi()) }.unwrap();
        let store = provider
            .open_store("memory://bucket", &HashMap::new())
            .await
            .unwrap();
        (backend, ForeignBackend { store })
    }

    /// The host side of a store that lists in lexical order reads list pages lazily; the other
    /// lets the provider return the whole listing. Both list through the exporter's own paging,
    /// since the memory store has no native paging API.
    #[rstest]
    #[case::lexically_ordered(true)]
    #[case::unordered(false)]
    #[tokio::test]
    async fn test_reads_conform_to_storage(#[case] is_ordered: bool) {
        let (store, lister) = split_store(is_ordered).await;
        let path = Path::from("root/child");
        assert!(matches!(
            lister.stat(&path, Default::default()).await,
            Err(storage::Error::NotFound { .. })
        ));
        store
            .put(
                &object_store::path::Path::from("root/child"),
                "value".into(),
            )
            .await
            .unwrap();
        let bytes = lister
            .read(
                &path,
                ReadOptions {
                    span: ReadSpan::Range(1..4),
                    ..Default::default()
                },
            )
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(bytes.as_ref(), b"alu");
        let suffix = lister
            .read(
                &path,
                ReadOptions {
                    span: ReadSpan::Suffix(2),
                    snapshot: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(suffix.range, 3..5);
        assert_eq!(suffix.bytes().await.unwrap().as_ref(), &b"value"[3..]);
        assert_eq!(lister.capabilities().ordered_list, is_ordered);
    }

    #[rstest]
    #[case::all(None, vec!["a", "a-", "a0"], vec!["a"])]
    #[case::after_object(Some("a"), vec!["a-", "a0"], vec!["a"])]
    #[case::after_prefix(Some("a/"), vec!["a0"], vec![])]
    #[tokio::test]
    async fn test_delimiter_pages_preserve_objects_and_prefixes(
        #[case] offset: Option<&str>,
        #[case] expected_objects: Vec<&str>,
        #[case] expected_prefixes: Vec<&str>,
        #[values(None, Some("a"))] prefix: Option<&str>,
        #[values(0, 1, 2)] max_keys: usize,
    ) {
        let (store, lister) = split_store(true).await;
        for key in ["a", "a-", "a/b", "a0"] {
            store
                .put(&object_store::path::Path::from(key), "value".into())
                .await
                .unwrap();
        }
        let mut objects = Vec::new();
        let mut prefixes = Vec::new();
        let mut page_token = None;
        for _ in 0..4 {
            let page = storage::PaginatedListResult::from(
                lister
                    .list(ListRequest {
                        prefix: prefix.map(str::to_owned),
                        mode: ListMode::Children,
                        limit: std::num::NonZeroU64::new(if max_keys == 0 {
                            1000
                        } else {
                            max_keys as u64
                        }),
                        offset: offset.map(str::to_string),
                        page_token,
                    })
                    .try_next()
                    .await
                    .unwrap()
                    .unwrap(),
            );
            assert!(
                max_keys == 0
                    || page.result.objects.len() + page.result.common_prefixes.len() <= max_keys
            );
            objects.extend(
                page.result
                    .objects
                    .into_iter()
                    .map(|meta| meta.location.to_string()),
            );
            prefixes.extend(
                page.result
                    .common_prefixes
                    .into_iter()
                    .map(|path| path.to_string()),
            );
            page_token = page.page_token;
            if page_token.is_none() {
                break;
            }
        }
        assert!(page_token.is_none(), "pagination did not finish");
        objects.sort();
        prefixes.sort();
        assert_eq!(objects, expected_objects);
        assert_eq!(prefixes, expected_prefixes);
    }

    #[rstest]
    #[case::lexically_ordered(true)]
    #[case::unordered(false)]
    #[tokio::test]
    async fn test_raw_keys_survive_metadata_round_trips(#[case] is_ordered: bool) {
        let (store, lister) = split_store(is_ordered).await;
        let fixtures = [
            ("a b", "space"),
            ("a%20b", "percent"),
            ("dir name/item", "space directory"),
            ("dir%20name/item", "percent directory"),
        ];
        for (key, contents) in fixtures {
            store
                .put(
                    &object_store::path::Path::parse(key).unwrap(),
                    contents.into(),
                )
                .await
                .unwrap();
        }
        let mut listed = Vec::new();
        let mut pages = lister.list(ListRequest::default());
        while let Some(page) = pages.try_next().await.unwrap() {
            listed.extend(storage::PaginatedListResult::from(page).result.objects)
        }
        listed.sort_by(|left, right| left.location.cmp(&right.location));
        assert_eq!(
            listed
                .iter()
                .map(|meta| meta.location.as_ref())
                .collect::<Vec<_>>(),
            vec!["a b", "a%20b", "dir name/item", "dir%20name/item"]
        );
        for (meta, (key, contents)) in listed.into_iter().zip(fixtures) {
            let result = lister
                .read(&meta.location, Default::default())
                .await
                .unwrap();
            assert_eq!(result.meta.location.as_ref(), key);
            assert_eq!(result.bytes().await.unwrap().as_ref(), contents.as_bytes());
            assert_eq!(
                lister
                    .stat(&meta.location, Default::default())
                    .await
                    .unwrap()
                    .location
                    .as_ref(),
                key
            );
        }
        let mut directory = storage::PaginatedListResult::from(
            lister
                .list(ListRequest {
                    mode: ListMode::Children,
                    ..Default::default()
                })
                .try_next()
                .await
                .unwrap()
                .unwrap(),
        )
        .result;
        directory.common_prefixes.sort();
        assert_eq!(
            directory
                .common_prefixes
                .iter()
                .map(|path| path.as_ref())
                .collect::<Vec<_>>(),
            vec!["dir name", "dir%20name"]
        );
        let mut page_token = None;
        for (key, contents) in &fixtures[..2] {
            let page = storage::PaginatedListResult::from(
                lister
                    .list(ListRequest {
                        prefix: Some("a".into()),
                        limit: std::num::NonZeroU64::new(1),
                        page_token,
                        ..Default::default()
                    })
                    .try_next()
                    .await
                    .unwrap()
                    .unwrap(),
            );
            assert_eq!(page.result.objects.len(), 1);
            let location = &page.result.objects[0].location;
            assert_eq!(location.as_ref(), *key);
            let bytes = lister
                .read(location, Default::default())
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            assert_eq!(bytes.as_ref(), contents.as_bytes());
            page_token = page.page_token;
        }
        assert!(page_token.is_none());
    }

    #[tokio::test]
    async fn test_large_bodies_stream_in_chunks() {
        let (store, reads) = split_store(true).await;
        let bytes = Bytes::from(vec![42; 5 * 1024 * 1024]);
        store
            .put(
                &object_store::path::Path::from("large"),
                bytes.clone().into(),
            )
            .await
            .unwrap();
        let response = reads
            .read(&Path::from("large"), Default::default())
            .await
            .unwrap();
        assert_eq!(response.bytes().await.unwrap(), bytes);
    }

    #[tokio::test]
    async fn test_writes_are_not_supported() {
        let (_, store) = split_store(true).await;
        let path = Path::from("a");
        let error = store
            .write(&path, "x".into(), WriteCondition::Overwrite)
            .await
            .unwrap_err();
        assert!(
            matches!(error, storage::Error::NotSupported { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("read-only"), "{error}");
        let error = store
            .delete(&[DeleteTarget::Object(path)])
            .await
            .unwrap_err();
        assert!(
            matches!(error, storage::Error::NotSupported { .. }),
            "{error}"
        );
    }
}
