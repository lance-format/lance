// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Provider side: serve object stores through the C interface.
//!
//! Implement [`ExportProvider`] and wrap it with [`ExportedProvider::new`], which takes the
//! multi-thread runtime the provider runs its I/O on, or with
//! [`ExportedProvider::new_with_handle`], which runs it on a multi-thread runtime the caller
//! already owns. The exporter keeps every promise of the interface for you: each operation runs
//! on that runtime and completes exactly once, including when the host cancels it, when provider
//! code panics and when the runtime shuts down; every buffer it hands out is freed by this side's
//! code; and no panic crosses the boundary.
//!
//! Provider errors are [`object_store::Error`]s, sent to the host with the matching
//! [`ErrorKind`]. To reject a request as invalid, such as a malformed URL or storage option,
//! return an [`InvalidArgumentError`].

use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::future::Future;
use std::mem::ManuallyDrop;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::{Arc, Mutex, Weak};

use async_trait::async_trait;
use bytes::Bytes;
use chrono::{DateTime, Utc};
use futures::channel::oneshot;
use futures::future::{Abortable, Either, Shared};
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt, TryStreamExt, future};
use object_store::list::{PaginatedListOptions, PaginatedListStore};
use object_store::path::Path;
use object_store::{GetOptions, GetRange, ObjectMeta, ObjectStore};
use tokio::runtime::{Handle, Runtime, RuntimeFlavor};
use tokio::task::AbortHandle;

use crate::abi::{
    ErrorKind, FfiBuffer, FfiByteStream, FfiChunkCompletion, FfiError, FfiGetCompletion,
    FfiGetOptions, FfiGetResult, FfiHeader, FfiListCompletion, FfiListPage, FfiListRequest,
    FfiObjectMeta, FfiOpenStoreCompletion, FfiOpenStoreRequest, FfiOperation, FfiOptionalTimestamp,
    FfiProvider, FfiStore, FfiStr, FfiTimestamp, RangeKind, STORE_LEXICALLY_ORDERED_LIST,
    STORE_PAGINATED_LIST, read_versioned,
};
use crate::{contain_panic, panic_message};

/// Bodies up to this many bytes are returned inline with the get result, so a ranged read
/// crosses the boundary once. It matches Lance's default largest coalesced read; larger bodies
/// stream chunk by chunk.
const INLINE_BODY_LIMIT: u64 = 16 * 1024 * 1024;

/// Arguments of [`ExportProvider::open_store`].
#[derive(Debug, Clone)]
pub struct OpenStoreRequest {
    /// The URL Lance opens, such as `scheme://bucket/path/to/table`. The store is rooted at its
    /// authority: Lance reads keys such as `path/to/table/_versions/1.manifest`.
    pub url: String,
    /// Storage options as given to Lance.
    pub storage_options: HashMap<String, String>,
}

/// A store to serve through the interface, and the properties the host should use for it.
pub struct ExportStore {
    store: Arc<dyn ObjectStore>,
    paginated_lister: Option<Arc<dyn PaginatedListStore>>,
    block_size: u64,
    io_parallelism: u64,
    is_list_lexically_ordered: bool,
}

impl ExportStore {
    /// Serve `store`, with the host's default properties and paging done by the exporter.
    pub fn new(store: Arc<dyn ObjectStore>) -> Self {
        Self {
            store,
            paginated_lister: None,
            block_size: 0,
            io_parallelism: 0,
            is_list_lexically_ordered: false,
        }
    }

    /// Serve list pages from the store's native paging API. The host then pushes directory
    /// paging down to the store.
    pub fn with_paginated_lister(mut self, lister: Arc<dyn PaginatedListStore>) -> Self {
        self.paginated_lister = Some(lister);
        self
    }

    /// Preferred read block size in bytes; 0 keeps the host default.
    pub fn with_block_size(mut self, block_size: u64) -> Self {
        self.block_size = block_size;
        self
    }

    /// Default number of concurrent requests the host issues; 0 keeps the host default.
    pub fn with_io_parallelism(mut self, io_parallelism: u64) -> Self {
        self.io_parallelism = io_parallelism;
        self
    }

    /// Declare that listings return keys in lexical order, as most object stores do.
    pub fn with_lexically_ordered_list(mut self, is_ordered: bool) -> Self {
        self.is_list_lexically_ordered = is_ordered;
        self
    }
}

impl fmt::Debug for ExportStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExportStore")
            .field("store", &self.store)
            .field("paginated_lister", &self.paginated_lister.is_some())
            .field("block_size", &self.block_size)
            .field("io_parallelism", &self.io_parallelism)
            .field("is_list_lexically_ordered", &self.is_list_lexically_ordered)
            .finish()
    }
}

/// A request the provider rejects as invalid, such as a malformed URL or an unknown or
/// malformed storage option.
///
/// Convert it into an [`object_store::Error`] with `into()`, from
/// [`ExportProvider::open_store`] or from a served store, and the host receives
/// [`ErrorKind::InvalidArgument`] with this message. Lance reports a store that cannot be
/// opened for this reason as invalid input, which Python raises as `ValueError`. Other errors
/// keep the kind of their [`object_store::Error`] variant.
///
/// ```
/// use lance_io_ffi::export::{ExportProvider, ExportStore, InvalidArgumentError, OpenStoreRequest};
///
/// #[derive(Debug)]
/// struct StrictProvider;
///
/// #[async_trait::async_trait]
/// impl ExportProvider for StrictProvider {
///     async fn open_store(&self, request: OpenStoreRequest) -> object_store::Result<ExportStore> {
///         if let Some(key) = request.storage_options.keys().find(|key| *key != "region") {
///             return Err(InvalidArgumentError::new(format!("unknown storage option '{key}'")).into());
///         }
///         Err(object_store::Error::NotImplemented {
///             operation: "open_store".to_string(),
///             implementer: "StrictProvider".to_string(),
///         })
///     }
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidArgumentError {
    message: String,
}

impl InvalidArgumentError {
    /// An error that tells the host why the request is invalid.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for InvalidArgumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for InvalidArgumentError {}

impl From<InvalidArgumentError> for object_store::Error {
    fn from(error: InvalidArgumentError) -> Self {
        Self::Generic {
            store: "provider",
            source: Box::new(error),
        }
    }
}

/// A provider that serves stores through the interface.
#[async_trait]
pub trait ExportProvider: Send + Sync + 'static {
    /// Open the store for `request.url`. Runs on the runtime the provider was exported with.
    async fn open_store(&self, request: OpenStoreRequest) -> object_store::Result<ExportStore>;
}

/// An [`ExportProvider`] as an [`FfiProvider`] that holds one reference.
///
/// Dropping it releases the reference; cloning it adds one. A runtime given to
/// [`ExportedProvider::new`] stays alive until the last reference to the provider and to every
/// store it opened is released, and then shuts down without blocking. A runtime shared through
/// [`ExportedProvider::new_with_handle`] stays with its owner.
///
/// ```
/// use std::sync::Arc;
///
/// use lance_io_ffi::abi::ABI_MAJOR;
/// use lance_io_ffi::export::{ExportProvider, ExportStore, ExportedProvider, OpenStoreRequest};
/// use object_store::memory::InMemory;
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
/// let runtime = tokio::runtime::Builder::new_multi_thread()
///     .worker_threads(1)
///     .enable_all()
///     .build()
///     .unwrap();
/// let provider = ExportedProvider::new("memory", MemoryProvider(Arc::new(InMemory::new())), runtime)
///     .unwrap();
/// // Hand `provider.as_ffi()` to a host, for example inside a Python capsule.
/// assert_eq!(provider.as_ffi().header.abi_major, ABI_MAJOR);
/// ```
#[repr(transparent)]
pub struct ExportedProvider(FfiProvider);

// SAFETY: the exported functions are thread-safe and the state they share is `Send + Sync`.
unsafe impl Send for ExportedProvider {}
// SAFETY: as above.
unsafe impl Sync for ExportedProvider {}

impl ExportedProvider {
    /// Export `provider`, which runs its operations on `runtime`. `name` appears in host
    /// messages and logs.
    ///
    /// # Errors
    ///
    /// Returns [`object_store::Error::NotSupported`] if `runtime` is a current-thread runtime,
    /// and shuts that runtime down without blocking. Nothing drives a runtime once it is handed
    /// over here, so only a runtime with its own worker threads, built with
    /// [`tokio::runtime::Builder::new_multi_thread`], completes operations.
    pub fn new(
        name: impl Into<String>,
        provider: impl ExportProvider,
        runtime: Runtime,
    ) -> object_store::Result<Self> {
        let handle = runtime.handle().clone();
        Self::build(name.into(), provider, handle, RuntimeHolder::owned(runtime))
    }

    /// Export `provider`, which runs its operations on the existing runtime of `handle`.
    /// `name` appears in host messages and logs.
    ///
    /// The caller owns that runtime and keeps it running for as long as the provider is used:
    /// the provider and its stores do not keep it alive. Releasing the last reference to the
    /// provider and its stores cancels their running operations, as with
    /// [`ExportedProvider::new`], and leaves the runtime running. If the runtime shuts down
    /// first, operations in progress and every later operation complete with
    /// [`ErrorKind::Cancelled`] instead of hanging.
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use lance_io_ffi::export::{ExportProvider, ExportStore, ExportedProvider, OpenStoreRequest};
    /// use object_store::memory::InMemory;
    ///
    /// #[derive(Debug)]
    /// struct MemoryProvider(Arc<InMemory>);
    ///
    /// #[async_trait::async_trait]
    /// impl ExportProvider for MemoryProvider {
    ///     async fn open_store(&self, _request: OpenStoreRequest) -> object_store::Result<ExportStore> {
    ///         Ok(ExportStore::new(self.0.clone()))
    ///     }
    /// }
    ///
    /// // A runtime the provider library already runs, and keeps running.
    /// let runtime = tokio::runtime::Builder::new_multi_thread()
    ///     .worker_threads(1)
    ///     .enable_all()
    ///     .build()
    ///     .unwrap();
    /// let provider = ExportedProvider::new_with_handle(
    ///     "memory",
    ///     MemoryProvider(Arc::new(InMemory::new())),
    ///     runtime.handle().clone(),
    /// )
    /// .unwrap();
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`object_store::Error::NotSupported`] if `handle` belongs to a current-thread
    /// runtime, as [`ExportedProvider::new`] does.
    pub fn new_with_handle(
        name: impl Into<String>,
        provider: impl ExportProvider,
        handle: Handle,
    ) -> object_store::Result<Self> {
        Self::build(name.into(), provider, handle, RuntimeHolder::shared())
    }

    /// `runtime` holds the runtime of `handle` when the provider owns it.
    fn build(
        name: String,
        provider: impl ExportProvider,
        handle: Handle,
        runtime: RuntimeHolder,
    ) -> object_store::Result<Self> {
        if handle.runtime_flavor() == RuntimeFlavor::CurrentThread {
            return Err(object_store::Error::NotSupported {
                source: format!(
                    "object store provider {name:?} needs a multi-thread Tokio runtime: nothing \
                     drives a current-thread runtime once it is handed over, so its operations \
                     would never complete"
                )
                .into(),
            });
        }
        let state = Arc::new(ProviderState {
            name,
            provider: Arc::new(provider),
            handle,
            runtime: Arc::new(runtime),
        });
        let name = FfiStr::new(&state.name);
        Ok(Self(FfiProvider {
            header: FfiHeader::of::<FfiProvider>(),
            data: Arc::into_raw(state).cast_mut().cast(),
            retain: Some(provider_retain),
            release: Some(provider_release),
            open_store: Some(provider_open_store),
            name,
        }))
    }

    /// The provider struct, for a host to import (which adds its own reference).
    pub fn as_ffi(&self) -> &FfiProvider {
        &self.0
    }

    /// Give up this value's reference as a plain struct. Its holder must call `release`.
    pub fn into_ffi(self) -> FfiProvider {
        let this = ManuallyDrop::new(self);
        // SAFETY: `this` is never dropped, so the reference moves into the returned copy.
        unsafe { ptr::read(&this.0) }
    }
}

impl Clone for ExportedProvider {
    fn clone(&self) -> Self {
        provider_retain(self.0.data);
        // SAFETY: the copy carries the reference just added.
        Self(unsafe { ptr::read(&self.0) })
    }
}

impl Drop for ExportedProvider {
    fn drop(&mut self) {
        provider_release(self.0.data);
    }
}

impl fmt::Debug for ExportedProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // SAFETY: `name` borrows from the provider state this value keeps alive.
        let name = unsafe { self.0.name.as_str() }.ok().flatten();
        f.debug_struct("ExportedProvider")
            .field("name", &name)
            .finish()
    }
}

/// Lives while any provider, store or body stream reference exists. Dropping it cancels every
/// running operation.
enum RuntimeHolder {
    /// A runtime the provider owns, kept alive by the holder; shutting it down when the holder
    /// is dropped cancels the operations still running on it.
    Owned(Option<Runtime>),
    /// A runtime the provider shares with its caller, which keeps running after the holder is
    /// dropped. Dropping the holder drops `_release`, which resolves `released`.
    Shared {
        _release: oneshot::Sender<()>,
        released: Shared<oneshot::Receiver<()>>,
    },
}

impl RuntimeHolder {
    fn owned(runtime: Runtime) -> Self {
        Self::Owned(Some(runtime))
    }

    fn shared() -> Self {
        let (release, released) = oneshot::channel();
        Self::Shared {
            _release: release,
            released: released.shared(),
        }
    }

    /// End `operation` as cancelled once the last provider, store and body stream reference is
    /// released.
    ///
    /// An owned runtime cancels its operations itself when it shuts down, so only operations on
    /// a shared runtime are wrapped.
    fn cancel_on_release<T, F>(
        &self,
        operation: F,
    ) -> impl Future<Output = Result<T, ExportError>> + Send + 'static + use<T, F>
    where
        T: Send + 'static,
        F: Future<Output = Result<T, ExportError>> + Send + 'static,
    {
        match self {
            Self::Owned(_) => Either::Left(operation),
            Self::Shared { released, .. } => {
                let released = released.clone();
                Either::Right(async move {
                    match future::select(Box::pin(operation), released).await {
                        Either::Left((outcome, _)) => outcome,
                        Either::Right(_) => Err(ExportError::new(
                            ErrorKind::Cancelled,
                            "the provider and its stores were released",
                        )),
                    }
                })
            }
        }
    }
}

impl Drop for RuntimeHolder {
    fn drop(&mut self) {
        if let Self::Owned(runtime) = self
            && let Some(runtime) = runtime.take()
        {
            // The last reference may be released on any thread, including a worker of some
            // other runtime, where a blocking shutdown would panic. Tasks still running are
            // dropped, and their completion guards report them as cancelled.
            runtime.shutdown_background();
        }
    }
}

struct ProviderState {
    name: String,
    provider: Arc<dyn ExportProvider>,
    handle: Handle,
    runtime: Arc<RuntimeHolder>,
}

// Running operations hold no strong reference to the runtime holder, so releasing the last
// provider, store and stream reference drops it and cancels them, as the interface promises.
struct StoreState {
    store: Arc<dyn ObjectStore>,
    paginated_lister: Option<Arc<dyn PaginatedListStore>>,
    is_list_lexically_ordered: bool,
    handle: Handle,
    runtime: Arc<RuntimeHolder>,
}

struct StreamState {
    // Taken out while a `next` runs, which is how a second concurrent `next` is detected.
    stream: Mutex<Option<BoxStream<'static, object_store::Result<Bytes>>>>,
    // Aborts the latest `next`. A running `next` owns the stream, so releasing the stream has to
    // abort it to cancel the rest of the body.
    next_abort: Mutex<Option<future::AbortHandle>>,
    handle: Handle,
    runtime: Arc<RuntimeHolder>,
}

impl Drop for StreamState {
    fn drop(&mut self) {
        let next_abort = self
            .next_abort
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(abort) = next_abort.take() {
            abort.abort();
        }
    }
}

/// Clone the `Arc` that `data` came from, leaving the reference `data` holds in place.
///
/// # Safety
///
/// `data` came from `Arc::<T>::into_raw` and that reference has not been released.
unsafe fn clone_arc<T>(data: *mut c_void) -> Arc<T> {
    let data = data.cast_const().cast::<T>();
    Arc::increment_strong_count(data);
    Arc::from_raw(data)
}

extern "C" fn provider_retain(data: *mut c_void) {
    contain_panic("provider retain", || {
        // SAFETY: `data` is the provider state pointer, and the caller holds a reference.
        unsafe { Arc::increment_strong_count(data.cast_const().cast::<ProviderState>()) }
    });
}

extern "C" fn provider_release(data: *mut c_void) {
    contain_panic("provider release", || {
        // SAFETY: the caller gives back one reference it holds.
        drop(unsafe { Arc::from_raw(data.cast_const().cast::<ProviderState>()) })
    });
}

extern "C" fn store_release(data: *mut c_void) {
    contain_panic("store release", || {
        // SAFETY: the host gives back the one reference it holds.
        drop(unsafe { Arc::from_raw(data.cast_const().cast::<StoreState>()) })
    });
}

extern "C" fn stream_release(data: *mut c_void) {
    contain_panic("body stream release", || {
        // SAFETY: the host gives back the one reference it holds.
        drop(unsafe { Arc::from_raw(data.cast_const().cast::<StreamState>()) })
    });
}

/// An error to send to the host.
#[derive(Debug)]
struct ExportError {
    kind: ErrorKind,
    message: String,
}

impl ExportError {
    fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    fn invalid_argument(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidArgument, message)
    }

    fn into_ffi(self) -> FfiError {
        FfiError {
            kind: self.kind.as_raw(),
            message: bytes_to_ffi(Bytes::from(self.message)),
        }
    }
}

impl From<object_store::Error> for ExportError {
    fn from(error: object_store::Error) -> Self {
        use object_store::Error;
        // The host rebuilds the variant around the message, so send the source rather than
        // the variant's own wording ("Object at location ... not found: ...").
        let (kind, message) = match &error {
            Error::Generic { source, .. } if source.is::<InvalidArgumentError>() => {
                (ErrorKind::InvalidArgument, source.to_string())
            }
            Error::NotFound { source, .. } => (ErrorKind::NotFound, source.to_string()),
            Error::AlreadyExists { source, .. } => (ErrorKind::AlreadyExists, source.to_string()),
            Error::Precondition { source, .. } => (ErrorKind::Precondition, source.to_string()),
            Error::NotModified { source, .. } => (ErrorKind::NotModified, source.to_string()),
            Error::PermissionDenied { source, .. } => {
                (ErrorKind::PermissionDenied, source.to_string())
            }
            Error::Unauthenticated { source, .. } => {
                (ErrorKind::Unauthenticated, source.to_string())
            }
            Error::NotSupported { source } => (ErrorKind::NotSupported, source.to_string()),
            Error::NotImplemented { .. } => (ErrorKind::NotImplemented, error.to_string()),
            Error::InvalidPath { .. } => (ErrorKind::InvalidPath, error.to_string()),
            _ => (ErrorKind::Generic, error.to_string()),
        };
        Self::new(kind, message)
    }
}

/// Hand `bytes` to the host without copying; the host's release drops them on this side.
fn bytes_to_ffi(bytes: Bytes) -> FfiBuffer {
    if bytes.is_empty() {
        return FfiBuffer::EMPTY;
    }
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    FfiBuffer {
        ptr,
        len,
        owner: Box::into_raw(Box::new(bytes)).cast(),
        release: Some(release_boxed::<Bytes>),
    }
}

extern "C" fn release_boxed<T>(owner: *mut c_void) {
    contain_panic("buffer release", || {
        // SAFETY: `owner` came from `Box::<T>::into_raw` and is released once.
        drop(unsafe { Box::from_raw(owner.cast::<T>()) })
    });
}

fn timestamp_to_ffi(time: DateTime<Utc>) -> FfiTimestamp {
    FfiTimestamp {
        seconds: time.timestamp(),
        nanos: time.timestamp_subsec_nanos(),
    }
}

fn meta_to_ffi(meta: &ObjectMeta) -> FfiObjectMeta {
    FfiObjectMeta {
        location: FfiStr::new(meta.location.as_ref()),
        last_modified: timestamp_to_ffi(meta.last_modified),
        size: meta.size,
        e_tag: FfiStr::from_option(meta.e_tag.as_deref()),
        version: FfiStr::from_option(meta.version.as_deref()),
    }
}

/// A completion this side owes the host.
trait Completion: Send + 'static {
    type Value: Send + 'static;

    /// Deliver the outcome to the host. Called exactly once.
    fn deliver(self, outcome: Result<Self::Value, ExportError>);
}

/// Owns a completion until it is delivered. Dropped undelivered, which happens when the task
/// is aborted, panics or is dropped by a runtime shutdown, it reports the operation as
/// cancelled or panicked, so every operation completes exactly once.
struct CompletionGuard<C: Completion>(Option<C>);

impl<C: Completion> CompletionGuard<C> {
    fn new(completion: C) -> Self {
        Self(Some(completion))
    }

    fn complete(mut self, outcome: Result<C::Value, ExportError>) {
        if let Some(completion) = self.0.take() {
            completion.deliver(outcome);
        }
    }
}

impl<C: Completion> Drop for CompletionGuard<C> {
    fn drop(&mut self) {
        if let Some(completion) = self.0.take() {
            let error = if std::thread::panicking() {
                ExportError::new(ErrorKind::Panicked, "provider panicked")
            } else {
                ExportError::new(ErrorKind::Cancelled, "operation cancelled")
            };
            contain_panic("completion", || completion.deliver(Err(error)));
        }
    }
}

/// Run `operation` on the provider's runtime and complete it exactly once.
fn spawn_operation<C: Completion>(
    handle: &Handle,
    guard: CompletionGuard<C>,
    operation: impl Future<Output = Result<C::Value, ExportError>> + Send + 'static,
) -> FfiOperation {
    let task = handle.spawn(async move {
        let outcome = AssertUnwindSafe(operation)
            .catch_unwind()
            .await
            .unwrap_or_else(|payload| {
                Err(ExportError::new(
                    ErrorKind::Panicked,
                    format!("provider panicked: {}", panic_message(payload.as_ref())),
                ))
            });
        guard.complete(outcome);
    });
    FfiOperation {
        data: Box::into_raw(Box::new(task.abort_handle())).cast(),
        cancel: Some(operation_cancel),
        release: Some(release_boxed::<AbortHandle>),
    }
}

extern "C" fn operation_cancel(data: *mut c_void) {
    contain_panic("operation cancel", || {
        // SAFETY: `data` is the boxed abort handle of an operation the host has not released.
        // Aborting drops the task's future, whose guard then completes the operation.
        unsafe { &*data.cast_const().cast::<AbortHandle>() }.abort()
    });
}

/// Start an operation: read its arguments on the calling thread, then run it on the runtime.
///
/// `start` returns the runtime and the future to run, or an error to complete with at once.
/// A panic while reading the arguments completes the operation as panicked.
fn submit<C, F>(
    completion: Option<C>,
    start: impl FnOnce() -> Result<(Handle, F), ExportError>,
) -> FfiOperation
where
    C: Completion,
    F: Future<Output = Result<C::Value, ExportError>> + Send + 'static,
{
    let Some(completion) = completion else {
        log::error!("an operation was submitted without a completion function; ignoring it");
        return FfiOperation::NONE;
    };
    let guard = CompletionGuard::new(completion);
    match catch_unwind(AssertUnwindSafe(start)) {
        // Spawning does not panic in practice; if it did, the guard inside the dropped task
        // would complete the operation as panicked.
        Ok(Ok((handle, operation))) => catch_unwind(AssertUnwindSafe(|| {
            spawn_operation(&handle, guard, operation)
        }))
        .unwrap_or(FfiOperation::NONE),
        Ok(Err(error)) => {
            guard.complete(Err(error));
            FfiOperation::NONE
        }
        Err(payload) => {
            guard.complete(Err(ExportError::new(
                ErrorKind::Panicked,
                format!("provider panicked: {}", panic_message(payload.as_ref())),
            )));
            FfiOperation::NONE
        }
    }
}

/// Read a borrowed string argument; `None` when absent.
///
/// # Safety
///
/// `value` follows the [`FfiStr`] contract for the duration of the call.
unsafe fn read_string(value: FfiStr, what: &str) -> Result<Option<String>, ExportError> {
    value
        .as_str()
        .map(|value| value.map(str::to_string))
        .map_err(|error| ExportError::invalid_argument(format!("{what} is not UTF-8: {error}")))
}

fn read_timestamp(
    value: FfiOptionalTimestamp,
    what: &str,
) -> Result<Option<DateTime<Utc>>, ExportError> {
    if value.is_set == 0 {
        return Ok(None);
    }
    DateTime::from_timestamp(value.seconds, value.nanos)
        .map(Some)
        .ok_or_else(|| {
            ExportError::invalid_argument(format!(
                "{what} is out of range: {} seconds and {} nanoseconds",
                value.seconds, value.nanos
            ))
        })
}

fn parse_path(value: &str, what: &str) -> Result<Path, ExportError> {
    Path::parse(value).map_err(|error| {
        ExportError::new(ErrorKind::InvalidPath, format!("{what} '{value}': {error}"))
    })
}

struct OpenStoreDone(FfiOpenStoreCompletion);

// SAFETY: the interface allows completing an operation from any thread.
unsafe impl Send for OpenStoreDone {}

impl Completion for OpenStoreDone {
    type Value = (ExportStore, Handle, Arc<RuntimeHolder>);

    fn deliver(self, outcome: Result<Self::Value, ExportError>) {
        let Some(complete) = self.0.complete else {
            return;
        };
        match outcome {
            Ok((store, handle, runtime)) => {
                let mut store = store_to_ffi(store, handle, runtime);
                // SAFETY: the host's completion takes over the store reference.
                unsafe { complete(self.0.ctx, &mut store, ptr::null_mut()) }
            }
            Err(error) => {
                let mut error = error.into_ffi();
                // SAFETY: the host's completion takes over the message.
                unsafe { complete(self.0.ctx, ptr::null_mut(), &mut error) }
            }
        }
    }
}

extern "C" fn provider_open_store(
    data: *mut c_void,
    request: *const FfiOpenStoreRequest,
    done: FfiOpenStoreCompletion,
) -> FfiOperation {
    let completion = done.complete.is_some().then_some(OpenStoreDone(done));
    submit(completion, || {
        // SAFETY: the host passes the provider pointer it holds a reference for, and a request
        // that is valid for the duration of this call.
        let (state, request) = unsafe {
            let state = clone_arc::<ProviderState>(data);
            (state, read_open_store_request(request)?)
        };
        let provider = state.provider.clone();
        let handle = state.handle.clone();
        let runtime = Arc::downgrade(&state.runtime);
        let operation = async move {
            let store = provider.open_store(request).await?;
            Ok((store, handle, upgrade_runtime(&runtime)?))
        };
        Ok((
            state.handle.clone(),
            state.runtime.cancel_on_release(operation),
        ))
    })
}

/// # Safety
///
/// `request` follows the [`FfiOpenStoreRequest`] contract for the duration of the call.
unsafe fn read_open_store_request(
    request: *const FfiOpenStoreRequest,
) -> Result<OpenStoreRequest, ExportError> {
    let request = read_versioned(request)
        .map_err(|error| ExportError::invalid_argument(format!("open_store request: {error}")))?;
    let url = read_string(request.url, "url")?
        .ok_or_else(|| ExportError::invalid_argument("open_store request has no url"))?;
    let options = if request.storage_options_len == 0 {
        &[][..]
    } else if request.storage_options.is_null() {
        return Err(ExportError::invalid_argument(format!(
            "open_store request has {} storage options but a null array",
            request.storage_options_len
        )));
    } else {
        std::slice::from_raw_parts(request.storage_options, request.storage_options_len)
    };
    let mut storage_options = HashMap::with_capacity(options.len());
    for option in options {
        let key = read_string(option.key, "storage option key")?
            .ok_or_else(|| ExportError::invalid_argument("storage option without a key"))?;
        let value = read_string(option.value, "storage option value")?.unwrap_or_default();
        storage_options.insert(key, value);
    }
    Ok(OpenStoreRequest {
        url,
        storage_options,
    })
}

fn upgrade_runtime(runtime: &Weak<RuntimeHolder>) -> Result<Arc<RuntimeHolder>, ExportError> {
    runtime.upgrade().ok_or_else(|| {
        ExportError::new(
            ErrorKind::Cancelled,
            "the provider was released while the operation ran",
        )
    })
}

fn store_to_ffi(store: ExportStore, handle: Handle, runtime: Arc<RuntimeHolder>) -> FfiStore {
    let mut capabilities = 0;
    if store.is_list_lexically_ordered {
        capabilities |= STORE_LEXICALLY_ORDERED_LIST;
    }
    if store.paginated_lister.is_some() {
        capabilities |= STORE_PAGINATED_LIST;
    }
    let state = Arc::new(StoreState {
        store: store.store,
        paginated_lister: store.paginated_lister,
        is_list_lexically_ordered: store.is_list_lexically_ordered,
        handle,
        runtime,
    });
    FfiStore {
        header: FfiHeader::of::<FfiStore>(),
        data: Arc::into_raw(state).cast_mut().cast(),
        release: Some(store_release),
        block_size: store.block_size,
        io_parallelism: store.io_parallelism,
        capabilities,
        get: Some(store_get),
        list: Some(store_list),
    }
}

struct GetValue {
    meta: ObjectMeta,
    range: Range<u64>,
    chunks: Vec<Bytes>,
    rest: Option<(
        BoxStream<'static, object_store::Result<Bytes>>,
        Handle,
        Arc<RuntimeHolder>,
    )>,
}

/// Owns what a delivered [`FfiGetResult`] borrows, until the host releases it.
struct GetResultOwner {
    meta: ObjectMeta,
    // The host moves the elements out; dropping an `FfiBuffer` does not release it.
    body: Vec<FfiBuffer>,
}

struct GetDone(FfiGetCompletion);

// SAFETY: the interface allows completing an operation from any thread.
unsafe impl Send for GetDone {}

impl Completion for GetDone {
    type Value = GetValue;

    fn deliver(self, outcome: Result<GetValue, ExportError>) {
        let Some(complete) = self.0.complete else {
            return;
        };
        match outcome {
            Ok(value) => {
                let body_rest = value
                    .rest
                    .map_or(FfiByteStream::NONE, |(stream, handle, runtime)| {
                        stream_to_ffi(stream, handle, runtime)
                    });
                let mut owner = Box::new(GetResultOwner {
                    meta: value.meta,
                    body: value.chunks.into_iter().map(bytes_to_ffi).collect(),
                });
                let meta = meta_to_ffi(&owner.meta);
                let (body, body_len) = (owner.body.as_mut_ptr(), owner.body.len());
                let mut result = FfiGetResult {
                    header: FfiHeader::of::<FfiGetResult>(),
                    meta,
                    range_start: value.range.start,
                    range_end: value.range.end,
                    body,
                    body_len,
                    body_rest,
                    owner: Box::into_raw(owner).cast(),
                    release: Some(release_boxed::<GetResultOwner>),
                };
                // SAFETY: the host's completion takes over the result.
                unsafe { complete(self.0.ctx, &mut result, ptr::null_mut()) }
            }
            Err(error) => {
                let mut error = error.into_ffi();
                // SAFETY: the host's completion takes over the message.
                unsafe { complete(self.0.ctx, ptr::null_mut(), &mut error) }
            }
        }
    }
}

extern "C" fn store_get(
    data: *mut c_void,
    path: FfiStr,
    options: *const FfiGetOptions,
    done: FfiGetCompletion,
) -> FfiOperation {
    let completion = done.complete.is_some().then_some(GetDone(done));
    submit(completion, || {
        // SAFETY: the host passes the store pointer it holds a reference for, and arguments
        // that are valid for the duration of this call.
        let (state, path, options) = unsafe {
            let state = clone_arc::<StoreState>(data);
            let path = read_string(path, "path")?
                .ok_or_else(|| ExportError::invalid_argument("get without a path"))?;
            (state, path, read_get_options(options)?)
        };
        let path = parse_path(&path, "get path")?;
        let operation = get_object(
            state.store.clone(),
            path,
            options,
            state.handle.clone(),
            Arc::downgrade(&state.runtime),
        );
        Ok((
            state.handle.clone(),
            state.runtime.cancel_on_release(operation),
        ))
    })
}

/// # Safety
///
/// `options` follows the [`FfiGetOptions`] contract for the duration of the call.
unsafe fn read_get_options(options: *const FfiGetOptions) -> Result<GetOptions, ExportError> {
    let options = read_versioned(options)
        .map_err(|error| ExportError::invalid_argument(format!("get options: {error}")))?;
    let range = match RangeKind::from_raw(options.range.kind) {
        Some(RangeKind::All) => None,
        Some(RangeKind::Bounded) => Some(GetRange::Bounded(options.range.start..options.range.end)),
        Some(RangeKind::Offset) => Some(GetRange::Offset(options.range.start)),
        Some(RangeKind::Suffix) => Some(GetRange::Suffix(options.range.start)),
        None => {
            return Err(ExportError::invalid_argument(format!(
                "unknown range kind {}",
                options.range.kind
            )));
        }
    };
    Ok(GetOptions {
        range,
        if_match: read_string(options.if_match, "if_match")?,
        if_none_match: read_string(options.if_none_match, "if_none_match")?,
        if_modified_since: read_timestamp(options.if_modified_since, "if_modified_since")?,
        if_unmodified_since: read_timestamp(options.if_unmodified_since, "if_unmodified_since")?,
        version: read_string(options.version, "version")?,
        head: options.head != 0,
        ..Default::default()
    })
}

async fn get_object(
    store: Arc<dyn ObjectStore>,
    path: Path,
    options: GetOptions,
    handle: Handle,
    runtime: Weak<RuntimeHolder>,
) -> Result<GetValue, ExportError> {
    let is_head = options.head;
    let version = options.version.clone();
    let result = store.get_opts(&path, options).await?;
    // Some stores, such as the local file system and memory, ignore the version. Return only
    // what the store reports it read, rather than silently serving the latest version.
    if let Some(version) = version
        && result.meta.version.as_deref() != Some(version.as_str())
    {
        return Err(ExportError::new(
            ErrorKind::NotSupported,
            format!(
                "reading version '{version}' of '{path}': the store read version {:?}",
                result.meta.version
            ),
        ));
    }
    let meta = result.meta.clone();
    let range = result.range.clone();
    if is_head {
        return Ok(GetValue {
            meta,
            range,
            chunks: Vec::new(),
            rest: None,
        });
    }
    let body = result.into_stream();
    if range.end.saturating_sub(range.start) <= INLINE_BODY_LIMIT {
        let chunks = body.try_collect().await?;
        return Ok(GetValue {
            meta,
            range,
            chunks,
            rest: None,
        });
    }
    Ok(GetValue {
        meta,
        range,
        chunks: Vec::new(),
        rest: Some((body, handle, upgrade_runtime(&runtime)?)),
    })
}

fn stream_to_ffi(
    stream: BoxStream<'static, object_store::Result<Bytes>>,
    handle: Handle,
    runtime: Arc<RuntimeHolder>,
) -> FfiByteStream {
    let state = Arc::new(StreamState {
        stream: Mutex::new(Some(stream)),
        next_abort: Mutex::new(None),
        handle,
        runtime,
    });
    FfiByteStream {
        data: Arc::into_raw(state).cast_mut().cast(),
        next: Some(stream_next),
        release: Some(stream_release),
    }
}

struct ChunkDone(FfiChunkCompletion);

// SAFETY: the interface allows completing an operation from any thread.
unsafe impl Send for ChunkDone {}

impl Completion for ChunkDone {
    type Value = Option<Bytes>;

    fn deliver(self, outcome: Result<Option<Bytes>, ExportError>) {
        let Some(complete) = self.0.complete else {
            return;
        };
        match outcome {
            Ok(Some(chunk)) => {
                let mut chunk = bytes_to_ffi(chunk);
                // SAFETY: the host's completion takes over the buffer.
                unsafe { complete(self.0.ctx, &mut chunk, ptr::null_mut()) }
            }
            // SAFETY: both pointers null announce the end of the stream.
            Ok(None) => unsafe { complete(self.0.ctx, ptr::null_mut(), ptr::null_mut()) },
            Err(error) => {
                let mut error = error.into_ffi();
                // SAFETY: the host's completion takes over the message.
                unsafe { complete(self.0.ctx, ptr::null_mut(), &mut error) }
            }
        }
    }
}

extern "C" fn stream_next(data: *mut c_void, done: FfiChunkCompletion) -> FfiOperation {
    let completion = done.complete.is_some().then_some(ChunkDone(done));
    submit(completion, || {
        // SAFETY: the host passes the stream pointer it holds a reference for.
        let state = unsafe { clone_arc::<StreamState>(data) };
        let stream = state
            .stream
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        let Some(mut stream) = stream else {
            return Err(ExportError::invalid_argument(
                "next was called while another next was running, or after the body ended",
            ));
        };
        let handle = state.handle.clone();
        let weak_state = Arc::downgrade(&state);
        // Registered before the task exists, so a `next` started from this one's completion
        // cannot be overtaken by it.
        let (abort, registration) = future::AbortHandle::new_pair();
        *state
            .next_abort
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(abort);
        let read = async move {
            let outcome: Result<Option<Bytes>, ExportError> = match stream.next().await {
                Some(Ok(chunk)) => {
                    // A released stream needs no next chunk; the body is dropped with it.
                    if let Some(state) = weak_state.upgrade() {
                        *state
                            .stream
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(stream);
                    }
                    Ok(Some(chunk))
                }
                Some(Err(error)) => Err(error.into()),
                None => Ok(None),
            };
            outcome
        };
        let operation = Abortable::new(read, registration).map(|outcome| {
            outcome.unwrap_or_else(|_| {
                Err(ExportError::new(
                    ErrorKind::Cancelled,
                    "the body stream was released",
                ))
            })
        });
        Ok((handle, state.runtime.cancel_on_release(operation)))
    })
}

struct ListRequest {
    prefix: String,
    offset: Option<String>,
    page_token: Option<String>,
    max_keys: usize,
    has_delimiter: bool,
}

struct ListValue {
    objects: Vec<ObjectMeta>,
    common_prefixes: Vec<Path>,
    next_page_token: Option<String>,
}

/// Owns what a delivered [`FfiListPage`] borrows, until the host releases it.
struct ListPageOwner {
    value: ListValue,
    objects: Vec<FfiObjectMeta>,
    common_prefixes: Vec<FfiStr>,
}

struct ListDone(FfiListCompletion);

// SAFETY: the interface allows completing an operation from any thread.
unsafe impl Send for ListDone {}

impl Completion for ListDone {
    type Value = ListValue;

    fn deliver(self, outcome: Result<ListValue, ExportError>) {
        let Some(complete) = self.0.complete else {
            return;
        };
        match outcome {
            Ok(value) => {
                let objects = value.objects.iter().map(meta_to_ffi).collect();
                let common_prefixes = value
                    .common_prefixes
                    .iter()
                    .map(|prefix| FfiStr::new(prefix.as_ref()))
                    .collect();
                let owner = Box::new(ListPageOwner {
                    value,
                    objects,
                    common_prefixes,
                });
                let mut page = FfiListPage {
                    header: FfiHeader::of::<FfiListPage>(),
                    objects: owner.objects.as_ptr(),
                    objects_len: owner.objects.len(),
                    common_prefixes: owner.common_prefixes.as_ptr(),
                    common_prefixes_len: owner.common_prefixes.len(),
                    next_page_token: FfiStr::from_option(owner.value.next_page_token.as_deref()),
                    owner: ptr::null_mut(),
                    release: Some(release_boxed::<ListPageOwner>),
                };
                page.owner = Box::into_raw(owner).cast();
                // SAFETY: the host's completion takes over the page.
                unsafe { complete(self.0.ctx, &mut page, ptr::null_mut()) }
            }
            Err(error) => {
                let mut error = error.into_ffi();
                // SAFETY: the host's completion takes over the message.
                unsafe { complete(self.0.ctx, ptr::null_mut(), &mut error) }
            }
        }
    }
}

extern "C" fn store_list(
    data: *mut c_void,
    request: *const FfiListRequest,
    done: FfiListCompletion,
) -> FfiOperation {
    let completion = done.complete.is_some().then_some(ListDone(done));
    submit(completion, || {
        // SAFETY: the host passes the store pointer it holds a reference for, and a request
        // that is valid for the duration of this call.
        let (state, request) = unsafe {
            let state = clone_arc::<StoreState>(data);
            (state, read_list_request(request)?)
        };
        let operation = list_page(
            state.store.clone(),
            state.paginated_lister.clone(),
            state.is_list_lexically_ordered,
            request,
        );
        Ok((
            state.handle.clone(),
            state.runtime.cancel_on_release(operation),
        ))
    })
}

/// # Safety
///
/// `request` follows the [`FfiListRequest`] contract for the duration of the call.
unsafe fn read_list_request(request: *const FfiListRequest) -> Result<ListRequest, ExportError> {
    let request = read_versioned(request)
        .map_err(|error| ExportError::invalid_argument(format!("list request: {error}")))?;
    let max_keys = usize::try_from(request.max_keys).map_err(|_| {
        ExportError::invalid_argument(format!("max_keys {} is too large", request.max_keys))
    })?;
    Ok(ListRequest {
        prefix: read_string(request.prefix, "prefix")?.unwrap_or_default(),
        offset: read_string(request.offset, "offset")?,
        page_token: read_string(request.page_token, "page_token")?,
        max_keys,
        has_delimiter: request.delimiter != 0,
    })
}

async fn list_page(
    store: Arc<dyn ObjectStore>,
    paginated_lister: Option<Arc<dyn PaginatedListStore>>,
    is_list_lexically_ordered: bool,
    request: ListRequest,
) -> Result<ListValue, ExportError> {
    if let Some(lister) = paginated_lister {
        let options = PaginatedListOptions {
            offset: request.offset,
            delimiter: request.has_delimiter.then_some(Cow::Borrowed("/")),
            max_keys: (request.max_keys > 0).then_some(request.max_keys),
            page_token: request.page_token,
            ..Default::default()
        };
        let prefix = Some(request.prefix.as_str()).filter(|prefix| !prefix.is_empty());
        let page = lister.list_paginated(prefix, options).await?;
        return Ok(ListValue {
            objects: page.result.objects,
            common_prefixes: page.result.common_prefixes,
            next_page_token: page.page_token,
        });
    }
    if request.has_delimiter {
        list_directory_page(store.as_ref(), request).await
    } else {
        list_flat_page(store.as_ref(), is_list_lexically_ordered, request).await
    }
}

/// The directory to list for a raw key prefix: `a/b/` lists `a/b`, `a/b` lists `a` and keeps
/// the keys that start with `a/b`.
fn prefix_directory(prefix: &str) -> Result<Option<Path>, ExportError> {
    let directory = prefix.rfind('/').map_or("", |end| &prefix[..end]);
    if directory.is_empty() {
        return Ok(None);
    }
    parse_path(directory, "list prefix").map(Some)
}

/// The key a page starts after: the later of the offset and the previous page's last key,
/// which this exporter uses as its page token.
fn start_after(request: &ListRequest) -> Option<&str> {
    match (request.offset.as_deref(), request.page_token.as_deref()) {
        (Some(offset), Some(token)) => Some(offset.max(token)),
        (offset, token) => offset.or(token),
    }
}

/// Keep the first `max_keys` entries (0 keeps all) and return the page token for the rest.
fn truncate_page<T>(
    entries: &mut Vec<T>,
    max_keys: usize,
    key: impl Fn(&T) -> &str,
) -> Option<String> {
    if max_keys == 0 || entries.len() <= max_keys {
        return None;
    }
    entries.truncate(max_keys);
    entries.last().map(|last| key(last).to_string())
}

async fn list_flat_page(
    store: &dyn ObjectStore,
    is_ordered: bool,
    request: ListRequest,
) -> Result<ListValue, ExportError> {
    let directory = prefix_directory(&request.prefix)?;
    let listing = match start_after(&request) {
        Some(offset) => {
            store.list_with_offset(directory.as_ref(), &parse_path(offset, "list offset")?)
        }
        None => store.list(directory.as_ref()),
    };
    let prefix = request.prefix.clone();
    let listing =
        listing.try_filter(move |meta| future::ready(meta.location.as_ref().starts_with(&prefix)));
    let mut objects: Vec<ObjectMeta> = if is_ordered && request.max_keys > 0 {
        // One more than a page shows whether another page follows.
        listing.take(request.max_keys + 1).try_collect().await?
    } else {
        listing.try_collect().await?
    };
    if !is_ordered && request.max_keys > 0 {
        objects.sort_unstable_by(|a, b| a.location.cmp(&b.location));
    }
    let next_page_token = truncate_page(&mut objects, request.max_keys, |meta| {
        meta.location.as_ref()
    });
    Ok(ListValue {
        objects,
        common_prefixes: Vec::new(),
        next_page_token,
    })
}

enum DirectoryEntry {
    Object(ObjectMeta),
    Prefix { location: Path, key: String },
}

impl DirectoryEntry {
    fn key(&self) -> &str {
        match self {
            Self::Object(meta) => meta.location.as_ref(),
            Self::Prefix { key, .. } => key,
        }
    }
}

async fn list_directory_page(
    store: &dyn ObjectStore,
    request: ListRequest,
) -> Result<ListValue, ExportError> {
    let directory = prefix_directory(&request.prefix)?;
    let listing = store.list_with_delimiter(directory.as_ref()).await?;
    let after = start_after(&request).map(str::to_string);
    let mut entries: Vec<DirectoryEntry> = listing
        .objects
        .into_iter()
        .map(DirectoryEntry::Object)
        .chain(
            listing
                .common_prefixes
                .into_iter()
                .map(|location| DirectoryEntry::Prefix {
                    key: format!("{location}/"),
                    location,
                }),
        )
        .filter(|entry| {
            let key = entry.key();
            key.starts_with(&request.prefix) && after.as_deref().is_none_or(|after| key > after)
        })
        .collect();
    if request.max_keys > 0 {
        entries.sort_unstable_by(|a, b| a.key().cmp(b.key()));
    }
    let next_page_token = truncate_page(&mut entries, request.max_keys, DirectoryEntry::key);
    let mut objects = Vec::with_capacity(entries.len());
    let mut common_prefixes = Vec::new();
    for entry in entries {
        match entry {
            DirectoryEntry::Object(meta) => objects.push(meta),
            DirectoryEntry::Prefix { location, .. } => common_prefixes.push(location),
        }
    }
    Ok(ListValue {
        objects,
        common_prefixes,
        next_page_token,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::task::Poll;
    use std::time::{Duration, Instant};

    use futures::stream;
    use object_store::local::LocalFileSystem;
    use object_store::memory::InMemory;
    use object_store::{
        CopyOptions, GetResult, GetResultPayload, ListResult, MultipartUpload, ObjectStoreExt,
        PutMultipartOptions, PutOptions, PutPayload, PutResult,
    };
    use rstest::rstest;

    use super::*;
    use crate::abi::{ABI_MAJOR, FfiRange};

    /// A store whose reads delegate to memory, except at `panic`, which panics, at `pending`,
    /// which never finishes, at `pending-body`, whose body streams but never yields a chunk,
    /// at `versioned`, which reads any requested version, and at `invalid`, which rejects the
    /// request as invalid.
    #[derive(Debug, Default)]
    struct ScriptedStore {
        inner: InMemory,
        pending_started: AtomicBool,
        pending_dropped: Arc<AtomicBool>,
        body_polled: Arc<AtomicBool>,
        body_dropped: Arc<AtomicBool>,
    }

    fn wait_until(flag: &AtomicBool, what: &str) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !flag.load(Ordering::SeqCst) {
            assert!(Instant::now() < deadline, "{what} never happened");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    impl ScriptedStore {
        /// Wait until the runtime has started reading `pending`; until then, dropping the
        /// operation would not reach the store at all.
        fn wait_for_pending(&self) {
            wait_until(&self.pending_started, "the pending read");
        }
    }

    impl fmt::Display for ScriptedStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "ScriptedStore")
        }
    }

    struct SetOnDrop(Arc<AtomicBool>);

    impl Drop for SetOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl ObjectStore for ScriptedStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            match location.as_ref() {
                "panic" => panic!("scripted panic"),
                "invalid" => Err(InvalidArgumentError::new("scripted invalid argument").into()),
                "pending" => {
                    let _dropped = SetOnDrop(self.pending_dropped.clone());
                    self.pending_started.store(true, Ordering::SeqCst);
                    future::pending().await
                }
                "pending-body" => {
                    let dropped = SetOnDrop(self.body_dropped.clone());
                    let polled = self.body_polled.clone();
                    let body = stream::poll_fn(move |_| {
                        let _owned_by_the_body = &dropped;
                        polled.store(true, Ordering::SeqCst);
                        Poll::<Option<object_store::Result<Bytes>>>::Pending
                    });
                    // Larger than an inline body, so the host receives it as a stream.
                    let size = INLINE_BODY_LIMIT + 1;
                    Ok(GetResult {
                        payload: GetResultPayload::Stream(body.boxed()),
                        meta: ObjectMeta {
                            location: location.clone(),
                            last_modified: Utc::now(),
                            size,
                            e_tag: None,
                            version: None,
                        },
                        range: 0..size,
                        attributes: Default::default(),
                        extensions: Default::default(),
                    })
                }
                "versioned" => {
                    let version = options.version.clone();
                    let mut result = self.inner.get_opts(location, options).await?;
                    result.meta.version = version;
                    Ok(result)
                }
                _ => self.inner.get_opts(location, options).await,
            }
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, object_store::Result<Path>>,
        ) -> BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    #[derive(Debug)]
    struct ScriptedProvider(Arc<dyn ObjectStore>);

    #[async_trait]
    impl ExportProvider for ScriptedProvider {
        async fn open_store(
            &self,
            _request: OpenStoreRequest,
        ) -> object_store::Result<ExportStore> {
            Ok(ExportStore::new(self.0.clone()))
        }
    }

    /// Plays the host: records every completion it receives instead of trusting there is one.
    #[derive(Default)]
    struct Recorder {
        calls: AtomicUsize,
        store: Mutex<Option<FfiStore>>,
        body: Mutex<Vec<u8>>,
        rest: Mutex<Option<FfiByteStream>>,
        error: Mutex<Option<(ErrorKind, String)>>,
    }

    // SAFETY: the recorded store and body stream are only used by the test thread.
    unsafe impl Send for Recorder {}
    // SAFETY: as above.
    unsafe impl Sync for Recorder {}

    impl Recorder {
        /// Wait for `calls` completions, then check no further one arrives.
        fn wait_for(&self, calls: usize) {
            let deadline = Instant::now() + Duration::from_secs(5);
            while self.calls.load(Ordering::SeqCst) < calls && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            std::thread::sleep(Duration::from_millis(20));
            assert_eq!(self.calls.load(Ordering::SeqCst), calls);
        }

        fn error(&self) -> Option<(ErrorKind, String)> {
            self.error.lock().unwrap().clone()
        }
    }

    unsafe fn take_buffer(buffer: FfiBuffer) -> Vec<u8> {
        let bytes = if buffer.len == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(buffer.ptr, buffer.len).to_vec()
        };
        if let Some(release) = buffer.release {
            release(buffer.owner);
        }
        bytes
    }

    unsafe fn record_error(recorder: &Recorder, error: *mut FfiError) {
        if !error.is_null() {
            let error = error.read();
            let message = String::from_utf8(take_buffer(error.message)).unwrap();
            *recorder.error.lock().unwrap() = Some((ErrorKind::from_raw(error.kind), message));
        }
    }

    unsafe extern "C" fn record_store(
        ctx: *mut c_void,
        store: *mut FfiStore,
        error: *mut FfiError,
    ) {
        let recorder = &*ctx.cast_const().cast::<Recorder>();
        recorder.calls.fetch_add(1, Ordering::SeqCst);
        if !store.is_null() {
            *recorder.store.lock().unwrap() = Some(store.read());
        }
        record_error(recorder, error);
    }

    unsafe extern "C" fn record_get(
        ctx: *mut c_void,
        result: *mut FfiGetResult,
        error: *mut FfiError,
    ) {
        let recorder = &*ctx.cast_const().cast::<Recorder>();
        recorder.calls.fetch_add(1, Ordering::SeqCst);
        if !result.is_null() {
            let result = result.read();
            let mut body = recorder.body.lock().unwrap();
            for index in 0..result.body_len {
                body.extend(take_buffer(result.body.add(index).read()));
            }
            if !result.body_rest.data.is_null() {
                *recorder.rest.lock().unwrap() = Some(result.body_rest);
            }
            (result.release.unwrap())(result.owner);
        }
        record_error(recorder, error);
    }

    unsafe extern "C" fn record_chunk(
        ctx: *mut c_void,
        chunk: *mut FfiBuffer,
        error: *mut FfiError,
    ) {
        let recorder = &*ctx.cast_const().cast::<Recorder>();
        recorder.calls.fetch_add(1, Ordering::SeqCst);
        if !chunk.is_null() {
            recorder
                .body
                .lock()
                .unwrap()
                .extend(take_buffer(chunk.read()));
        }
        record_error(recorder, error);
    }

    fn ctx(recorder: &Arc<Recorder>) -> *mut c_void {
        Arc::as_ptr(recorder).cast_mut().cast()
    }

    struct Fixture {
        provider: ExportedProvider,
        store: FfiStore,
        backend: Arc<ScriptedStore>,
    }

    impl Fixture {
        fn new() -> Self {
            let backend = Arc::new(ScriptedStore::default());
            let (provider, store) = serve(backend.clone());
            Self {
                provider,
                store,
                backend,
            }
        }

        fn get(
            &self,
            path: &[u8],
            options: &FfiGetOptions,
            recorder: &Arc<Recorder>,
        ) -> FfiOperation {
            get(&self.store, path, options, recorder)
        }
    }

    /// Export `backend` and open a store of it through the interface.
    fn serve(backend: Arc<dyn ObjectStore>) -> (ExportedProvider, FfiStore) {
        let provider = ExportedProvider::new(
            "scripted",
            ScriptedProvider(backend),
            multi_thread_runtime(),
        )
        .unwrap();
        let store = open_store(&provider).store.lock().unwrap().take().unwrap();
        (provider, store)
    }

    fn multi_thread_runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap()
    }

    /// Open a store through the interface and return the completion it received.
    fn open_store(provider: &ExportedProvider) -> Arc<Recorder> {
        let recorder = Arc::new(Recorder::default());
        let url = "scripted://bucket";
        let request = FfiOpenStoreRequest {
            header: FfiHeader::of::<FfiOpenStoreRequest>(),
            url: FfiStr::new(url),
            storage_options: ptr::null(),
            storage_options_len: 0,
        };
        let done = FfiOpenStoreCompletion {
            ctx: ctx(&recorder),
            complete: Some(record_store),
        };
        let ffi = provider.as_ffi();
        let operation = unsafe { (ffi.open_store.unwrap())(ffi.data, &request, done) };
        recorder.wait_for(1);
        release_operation(operation);
        recorder
    }

    fn get(
        store: &FfiStore,
        path: &[u8],
        options: &FfiGetOptions,
        recorder: &Arc<Recorder>,
    ) -> FfiOperation {
        let path = FfiStr {
            ptr: path.as_ptr(),
            len: path.len(),
        };
        let done = FfiGetCompletion {
            ctx: ctx(recorder),
            complete: Some(record_get),
        };
        unsafe { (store.get.unwrap())(store.data, path, options, done) }
    }

    fn release_operation(operation: FfiOperation) {
        if !operation.data.is_null() {
            unsafe { (operation.release.unwrap())(operation.data) }
        }
    }

    fn get_options(range: FfiRange, head: bool) -> FfiGetOptions {
        FfiGetOptions {
            header: FfiHeader::of::<FfiGetOptions>(),
            range,
            if_match: FfiStr::ABSENT,
            if_none_match: FfiStr::ABSENT,
            if_modified_since: FfiOptionalTimestamp::default(),
            if_unmodified_since: FfiOptionalTimestamp::default(),
            version: FfiStr::ABSENT,
            head: u8::from(head),
        }
    }

    fn range(kind: RangeKind, start: u64, end: u64) -> FfiRange {
        FfiRange {
            kind: kind as u32,
            start,
            end,
        }
    }

    #[rstest]
    #[case::whole_object(range(RangeKind::All, 0, 0), false, b"hello world".as_slice())]
    #[case::bounded_range(range(RangeKind::Bounded, 6, 11), false, b"world".as_slice())]
    #[case::offset_range(range(RangeKind::Offset, 6, 0), false, b"world".as_slice())]
    #[case::suffix_range(range(RangeKind::Suffix, 5, 0), false, b"world".as_slice())]
    #[case::head(range(RangeKind::All, 0, 0), true, b"".as_slice())]
    fn test_get_completes_exactly_once(
        #[case] range: FfiRange,
        #[case] head: bool,
        #[case] expected: &[u8],
    ) {
        let fixture = Fixture::new();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime
            .block_on(
                fixture
                    .backend
                    .put(&Path::from("a/b"), "hello world".into()),
            )
            .unwrap();
        let recorder = Arc::new(Recorder::default());
        let operation = fixture.get(b"a/b", &get_options(range, head), &recorder);
        recorder.wait_for(1);
        release_operation(operation);
        assert_eq!(recorder.error(), None);
        assert_eq!(recorder.body.lock().unwrap().as_slice(), expected);
        unsafe { (fixture.store.release.unwrap())(fixture.store.data) };
    }

    #[test]
    fn test_missing_object_is_not_found() {
        let fixture = Fixture::new();
        let recorder = Arc::new(Recorder::default());
        let operation = fixture.get(
            b"missing",
            &get_options(FfiRange::default(), false),
            &recorder,
        );
        recorder.wait_for(1);
        release_operation(operation);
        assert_eq!(recorder.error().unwrap().0, ErrorKind::NotFound);
        unsafe { (fixture.store.release.unwrap())(fixture.store.data) };
    }

    #[test]
    fn test_invalid_argument_from_the_store_reaches_the_host() {
        let fixture = Fixture::new();
        let recorder = Arc::new(Recorder::default());
        let operation = fixture.get(
            b"invalid",
            &get_options(FfiRange::default(), false),
            &recorder,
        );
        recorder.wait_for(1);
        release_operation(operation);
        assert_eq!(
            recorder.error(),
            Some((
                ErrorKind::InvalidArgument,
                "scripted invalid argument".to_string()
            ))
        );
        unsafe { (fixture.store.release.unwrap())(fixture.store.data) };
    }

    #[rstest]
    #[case::invalid_argument(
        InvalidArgumentError::new("bad option").into(),
        ErrorKind::InvalidArgument,
        "bad option"
    )]
    #[case::other_generic_error(
        object_store::Error::Generic { store: "test", source: "bad option".into() },
        ErrorKind::Generic,
        "Generic test error: bad option"
    )]
    fn test_provider_errors_keep_their_kind(
        #[case] error: object_store::Error,
        #[case] kind: ErrorKind,
        #[case] message: &str,
    ) {
        let error = ExportError::from(error);
        assert_eq!((error.kind, error.message.as_str()), (kind, message));
    }

    #[test]
    fn test_cancel_completes_exactly_once() {
        let fixture = Fixture::new();
        let recorder = Arc::new(Recorder::default());
        let operation = fixture.get(
            b"pending",
            &get_options(FfiRange::default(), false),
            &recorder,
        );
        assert!(!operation.data.is_null());
        fixture.backend.wait_for_pending();
        assert_eq!(recorder.calls.load(Ordering::SeqCst), 0);

        unsafe { (operation.cancel.unwrap())(operation.data) };
        recorder.wait_for(1);
        release_operation(operation);
        assert_eq!(recorder.error().unwrap().0, ErrorKind::Cancelled);
        assert!(fixture.backend.pending_dropped.load(Ordering::SeqCst));
        unsafe { (fixture.store.release.unwrap())(fixture.store.data) };
    }

    #[test]
    fn test_panic_completes_with_panicked() {
        let fixture = Fixture::new();
        let recorder = Arc::new(Recorder::default());
        let operation = fixture.get(
            b"panic",
            &get_options(FfiRange::default(), false),
            &recorder,
        );
        recorder.wait_for(1);
        release_operation(operation);
        let (kind, message) = recorder.error().unwrap();
        assert_eq!(kind, ErrorKind::Panicked);
        assert!(message.contains("scripted panic"), "{message}");

        // The panic stayed inside its operation: the store still serves requests.
        let recorder = Arc::new(Recorder::default());
        let operation = fixture.get(
            b"missing",
            &get_options(FfiRange::default(), false),
            &recorder,
        );
        recorder.wait_for(1);
        release_operation(operation);
        assert_eq!(recorder.error().unwrap().0, ErrorKind::NotFound);
        unsafe { (fixture.store.release.unwrap())(fixture.store.data) };
    }

    #[rstest]
    fn test_releasing_everything_cancels_running_operations(
        #[values(false, true)] shared_runtime: bool,
    ) {
        // A runtime shared with the caller keeps running after the release, so only the
        // release itself can cancel the operation there.
        let caller_runtime = multi_thread_runtime();
        let backend = Arc::new(ScriptedStore::default());
        let provider = if shared_runtime {
            ExportedProvider::new_with_handle(
                "scripted",
                ScriptedProvider(backend.clone()),
                caller_runtime.handle().clone(),
            )
        } else {
            ExportedProvider::new(
                "scripted",
                ScriptedProvider(backend.clone()),
                multi_thread_runtime(),
            )
        }
        .unwrap();
        let store = open_store(&provider).store.lock().unwrap().take().unwrap();
        let recorder = Arc::new(Recorder::default());
        let operation = get(
            &store,
            b"pending",
            &get_options(FfiRange::default(), false),
            &recorder,
        );
        backend.wait_for_pending();
        release_operation(operation);
        unsafe { (store.release.unwrap())(store.data) };
        assert_eq!(recorder.calls.load(Ordering::SeqCst), 0);

        drop(provider);
        recorder.wait_for(1);
        assert_eq!(recorder.error().unwrap().0, ErrorKind::Cancelled);
        assert!(backend.pending_dropped.load(Ordering::SeqCst));
        // The caller's runtime is still running.
        caller_runtime
            .block_on(caller_runtime.spawn(async {}))
            .unwrap();
    }

    #[test]
    fn test_release_cancels_a_pending_next() {
        let fixture = Fixture::new();
        let recorder = Arc::new(Recorder::default());
        let operation = fixture.get(
            b"pending-body",
            &get_options(FfiRange::default(), false),
            &recorder,
        );
        recorder.wait_for(1);
        release_operation(operation);
        assert_eq!(recorder.error(), None);
        let rest = recorder.rest.lock().unwrap().take().unwrap();

        let chunks = Arc::new(Recorder::default());
        let done = FfiChunkCompletion {
            ctx: ctx(&chunks),
            complete: Some(record_chunk),
        };
        let next = unsafe { (rest.next.unwrap())(rest.data, done) };
        wait_until(&fixture.backend.body_polled, "polling the body");
        assert_eq!(chunks.calls.load(Ordering::SeqCst), 0);

        // Release the stream without cancelling the `next`. The provider, store and runtime
        // stay alive, so only the release can end the read.
        unsafe { (rest.release.unwrap())(rest.data) };
        chunks.wait_for(1);
        assert_eq!(chunks.error().unwrap().0, ErrorKind::Cancelled);
        assert!(chunks.body.lock().unwrap().is_empty());
        assert!(fixture.backend.body_dropped.load(Ordering::SeqCst));
        release_operation(next);
        unsafe { (fixture.store.release.unwrap())(fixture.store.data) };
    }

    #[rstest]
    #[case::memory(false)]
    #[case::local_file_system(true)]
    fn test_version_the_store_ignores_is_not_supported(
        #[case] local: bool,
        #[values(false, true)] head: bool,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let backend: Arc<dyn ObjectStore> = if local {
            Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap())
        } else {
            Arc::new(InMemory::new())
        };
        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(backend.put(&Path::from("a"), "hello".into()))
            .unwrap();
        let (_provider, store) = serve(backend);

        let recorder = Arc::new(Recorder::default());
        let mut options = get_options(FfiRange::default(), head);
        options.version = FfiStr::new("1");
        let operation = get(&store, b"a", &options, &recorder);
        recorder.wait_for(1);
        release_operation(operation);
        let (kind, message) = recorder.error().unwrap();
        assert_eq!(kind, ErrorKind::NotSupported, "{message}");
        assert!(message.contains("version '1'"), "{message}");
        assert!(recorder.body.lock().unwrap().is_empty());

        // The same read without a version succeeds.
        let recorder = Arc::new(Recorder::default());
        let operation = get(
            &store,
            b"a",
            &get_options(FfiRange::default(), head),
            &recorder,
        );
        recorder.wait_for(1);
        release_operation(operation);
        assert_eq!(recorder.error(), None);
        let expected: &[u8] = if head { b"" } else { b"hello" };
        assert_eq!(recorder.body.lock().unwrap().as_slice(), expected);
        unsafe { (store.release.unwrap())(store.data) };
    }

    #[test]
    fn test_version_the_store_reads_succeeds() {
        let fixture = Fixture::new();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime
            .block_on(
                fixture
                    .backend
                    .put(&Path::from("versioned"), "hello".into()),
            )
            .unwrap();
        let recorder = Arc::new(Recorder::default());
        let mut options = get_options(FfiRange::default(), false);
        options.version = FfiStr::new("7");
        let operation = fixture.get(b"versioned", &options, &recorder);
        recorder.wait_for(1);
        release_operation(operation);
        assert_eq!(recorder.error(), None);
        assert_eq!(recorder.body.lock().unwrap().as_slice(), b"hello");
        unsafe { (fixture.store.release.unwrap())(fixture.store.data) };
    }

    #[rstest]
    #[case::path_is_not_utf8(b"\xff\xfe".as_slice(), ABI_MAJOR, RangeKind::All as u32)]
    #[case::options_of_another_major_version(b"a".as_slice(), ABI_MAJOR + 1, RangeKind::All as u32)]
    #[case::unknown_range_kind(b"a".as_slice(), ABI_MAJOR, 99)]
    fn test_invalid_arguments_complete_before_returning(
        #[case] path: &[u8],
        #[case] abi_major: u16,
        #[case] range_kind: u32,
    ) {
        let fixture = Fixture::new();
        let recorder = Arc::new(Recorder::default());
        let mut options = get_options(FfiRange::default(), false);
        options.header.abi_major = abi_major;
        options.range.kind = range_kind;
        let operation = fixture.get(path, &options, &recorder);
        // Completed on the calling thread, so there is nothing left to cancel.
        assert_eq!(recorder.calls.load(Ordering::SeqCst), 1);
        assert!(operation.data.is_null());
        assert_eq!(recorder.error().unwrap().0, ErrorKind::InvalidArgument);
        unsafe { (fixture.store.release.unwrap())(fixture.store.data) };
    }

    #[rstest]
    #[case::outside_a_runtime(false)]
    #[case::inside_a_runtime(true)]
    fn test_current_thread_runtime_is_rejected(
        #[case] inside_runtime: bool,
        #[values(false, true)] by_handle: bool,
    ) {
        let export = || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let provider = ScriptedProvider(Arc::new(ScriptedStore::default()));
            if by_handle {
                let result = ExportedProvider::new_with_handle(
                    "scripted",
                    provider,
                    runtime.handle().clone(),
                );
                // A blocking shutdown would panic inside the other runtime.
                runtime.shutdown_background();
                result
            } else {
                ExportedProvider::new("scripted", provider, runtime)
            }
        };
        let result = if inside_runtime {
            tokio::runtime::Runtime::new()
                .unwrap()
                .block_on(async { export() })
        } else {
            export()
        };
        let error = result.unwrap_err();
        assert!(
            matches!(error, object_store::Error::NotSupported { .. }),
            "{error:?}"
        );
        assert!(
            error
                .to_string()
                .contains("\"scripted\" needs a multi-thread Tokio runtime"),
            "{error}"
        );
    }

    #[test]
    fn test_shutting_down_a_shared_runtime_fails_operations() {
        let runtime = multi_thread_runtime();
        let backend = Arc::new(ScriptedStore::default());
        runtime
            .block_on(backend.put(&Path::from("a"), "hello".into()))
            .unwrap();
        let provider = ExportedProvider::new_with_handle(
            "scripted",
            ScriptedProvider(backend.clone()),
            runtime.handle().clone(),
        )
        .unwrap();
        let store = open_store(&provider).store.lock().unwrap().take().unwrap();

        let recorder = Arc::new(Recorder::default());
        let operation = get(
            &store,
            b"a",
            &get_options(FfiRange::default(), false),
            &recorder,
        );
        recorder.wait_for(1);
        release_operation(operation);
        assert_eq!(recorder.error(), None);
        assert_eq!(recorder.body.lock().unwrap().as_slice(), b"hello");

        let in_flight = Arc::new(Recorder::default());
        let operation = get(
            &store,
            b"pending",
            &get_options(FfiRange::default(), false),
            &in_flight,
        );
        backend.wait_for_pending();
        // The provider and its store do not keep the caller's runtime alive.
        drop(runtime);
        in_flight.wait_for(1);
        release_operation(operation);
        assert_eq!(in_flight.error().unwrap().0, ErrorKind::Cancelled);
        assert!(backend.pending_dropped.load(Ordering::SeqCst));

        let later = Arc::new(Recorder::default());
        let operation = get(
            &store,
            b"a",
            &get_options(FfiRange::default(), false),
            &later,
        );
        later.wait_for(1);
        release_operation(operation);
        assert_eq!(later.error().unwrap().0, ErrorKind::Cancelled);
        assert_eq!(
            open_store(&provider).error().unwrap().0,
            ErrorKind::Cancelled
        );
        unsafe { (store.release.unwrap())(store.data) };
    }

    #[test]
    fn test_into_ffi_keeps_the_reference_of_the_clone() {
        let fixture = Fixture::new();
        let raw = fixture.provider.clone().into_ffi();
        let Fixture {
            provider, store, ..
        } = fixture;
        drop(provider);
        unsafe { (store.release.unwrap())(store.data) };

        // `raw` still holds a reference, so the provider still opens stores.
        let recorder = Arc::new(Recorder::default());
        let request = FfiOpenStoreRequest {
            header: FfiHeader::of::<FfiOpenStoreRequest>(),
            url: FfiStr::new("scripted://bucket"),
            storage_options: ptr::null(),
            storage_options_len: 0,
        };
        let done = FfiOpenStoreCompletion {
            ctx: ctx(&recorder),
            complete: Some(record_store),
        };
        let operation = unsafe { (raw.open_store.unwrap())(raw.data, &request, done) };
        recorder.wait_for(1);
        release_operation(operation);
        let store = recorder.store.lock().unwrap().take().unwrap();
        unsafe {
            (store.release.unwrap())(store.data);
            (raw.release.unwrap())(raw.data);
        }
    }
}
