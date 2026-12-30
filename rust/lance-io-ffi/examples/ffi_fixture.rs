// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A provider built as its own shared library, for the tests of `lance-io-ffi`.
//!
//! Like a provider built separately from the Lance that loads it, it has its own allocator,
//! async runtime and copy of every dependency. Its allocator offsets every allocation, so
//! memory freed by the wrong side fails loudly instead of passing by luck.
//!
//! It serves a local directory. Two keys behave specially: `special/panic` panics and
//! `special/pending` never finishes. The storage option `fixture.deny` makes opening a
//! store fail.

use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt;
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt, future};
use lance_io_ffi::abi::{FfiHeader, FfiProvider, FfiStr};
use lance_io_ffi::export::{
    ExportProvider, ExportStore, ExportedProvider, InvalidArgumentError, OpenStoreRequest,
};
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, GetResultPayload, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

#[global_allocator]
static ALLOCATOR: OffsetAllocator = OffsetAllocator;

/// Hands out pointers past the start of each system allocation. Memory this library allocated
/// and another allocator frees is then not the start of any allocation, which the system
/// allocator detects.
struct OffsetAllocator;

fn offset(layout: Layout) -> usize {
    // A multiple of the alignment, so the returned pointer stays aligned.
    layout.align().max(16)
}

fn padded(layout: Layout) -> Option<Layout> {
    let size = layout.size().checked_add(offset(layout))?;
    Layout::from_size_align(size, offset(layout)).ok()
}

// SAFETY: every pointer handed out lies `offset` bytes into a system allocation of the padded
// layout, which `dealloc` gives back with the same layout.
unsafe impl GlobalAlloc for OffsetAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some(padded) = padded(layout) else {
            return ptr::null_mut();
        };
        let ptr = unsafe { System.alloc(padded) };
        if ptr.is_null() {
            return ptr;
        }
        unsafe { ptr.add(offset(layout)) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if let Some(padded) = padded(layout) {
            unsafe { System.dealloc(ptr.sub(offset(layout)), padded) }
        }
    }
}

/// Counters the loading test owns and reads. The layout is shared with the tests.
#[repr(C)]
#[derive(Debug, Default)]
pub struct FixtureCounters {
    /// Body buffers handed out and not yet released.
    pub live_buffers: AtomicI64,
    /// Reads of `special/pending` that started.
    pub pending_reads_started: AtomicU64,
    /// Reads of `special/pending` that were dropped.
    pub pending_reads_dropped: AtomicU64,
    /// Stores dropped.
    pub dropped_stores: AtomicU64,
    /// Providers dropped.
    pub dropped_providers: AtomicU64,
}

struct TrackedBuffer {
    bytes: Bytes,
    counters: &'static FixtureCounters,
}

impl AsRef<[u8]> for TrackedBuffer {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for TrackedBuffer {
    fn drop(&mut self) {
        self.counters.live_buffers.fetch_sub(1, Ordering::SeqCst);
    }
}

fn tracked(bytes: Bytes, counters: &'static FixtureCounters) -> Bytes {
    counters.live_buffers.fetch_add(1, Ordering::SeqCst);
    Bytes::from_owner(TrackedBuffer { bytes, counters })
}

struct CountOnDrop(&'static AtomicU64);

impl Drop for CountOnDrop {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct FixtureStore {
    inner: LocalFileSystem,
    counters: &'static FixtureCounters,
}

impl Drop for FixtureStore {
    fn drop(&mut self) {
        self.counters.dropped_stores.fetch_add(1, Ordering::SeqCst);
    }
}

impl fmt::Display for FixtureStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FixtureStore({})", self.inner)
    }
}

#[async_trait]
impl ObjectStore for FixtureStore {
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
            "special/panic" => panic!("fixture panic"),
            "special/pending" => {
                let _dropped = CountOnDrop(&self.counters.pending_reads_dropped);
                self.counters
                    .pending_reads_started
                    .fetch_add(1, Ordering::SeqCst);
                future::pending().await
            }
            _ => {
                let result = self.inner.get_opts(location, options).await?;
                let meta = result.meta.clone();
                let range = result.range.clone();
                let attributes = result.attributes.clone();
                let counters = self.counters;
                let stream = result
                    .into_stream()
                    .map_ok(move |bytes| tracked(bytes, counters))
                    .boxed();
                Ok(GetResult {
                    payload: GetResultPayload::Stream(stream),
                    meta,
                    range,
                    attributes,
                    extensions: Default::default(),
                })
            }
        }
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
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
struct FixtureProvider {
    root: PathBuf,
    counters: &'static FixtureCounters,
}

impl Drop for FixtureProvider {
    fn drop(&mut self) {
        self.counters
            .dropped_providers
            .fetch_add(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl ExportProvider for FixtureProvider {
    async fn open_store(&self, request: OpenStoreRequest) -> object_store::Result<ExportStore> {
        if let Some(reason) = request.storage_options.get("fixture.deny") {
            return Err(object_store::Error::PermissionDenied {
                path: request.url,
                source: format!("denied by the fixture: {reason}").into(),
            });
        }
        if let Some(reason) = request.storage_options.get("fixture.invalid") {
            return Err(
                InvalidArgumentError::new(format!("rejected by the fixture: {reason}")).into(),
            );
        }
        let store = FixtureStore {
            inner: LocalFileSystem::new_with_prefix(&self.root)?,
            counters: self.counters,
        };
        Ok(ExportStore::new(Arc::new(store)).with_block_size(4096))
    }
}

fn build(root: FfiStr, counters: *const FixtureCounters) -> Result<ExportedProvider, String> {
    // SAFETY: the caller passes a valid string.
    let root = unsafe { root.as_str() }
        .map_err(|error| error.to_string())?
        .ok_or("no root directory")?;
    // SAFETY: the caller keeps the counters alive for as long as the library is loaded.
    let counters = unsafe { counters.as_ref() }.ok_or("no counters")?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_name("ffi-fixture")
        .enable_all()
        .build()
        .map_err(|error| error.to_string())?;
    let provider = FixtureProvider {
        root: PathBuf::from(root),
        counters,
    };
    ExportedProvider::new("fixture", provider, runtime).map_err(|error| error.to_string())
}

/// A provider serving the directory `root`, holding one reference for the caller. On failure
/// the provider has major version 0, which no host accepts.
///
/// # Safety
///
/// `root` is a valid string for the duration of the call, and `counters` points to counters
/// that stay alive while the library is loaded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lance_io_ffi_fixture_provider(
    root: FfiStr,
    counters: *const FixtureCounters,
) -> FfiProvider {
    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| build(root, counters)));
    match built {
        Ok(Ok(provider)) => provider.into_ffi(),
        _ => FfiProvider {
            header: FfiHeader {
                abi_major: 0,
                abi_minor: 0,
                struct_size: 0,
            },
            data: ptr::null_mut(),
            retain: None,
            release: None,
            open_store: None,
            name: FfiStr::ABSENT,
        },
    }
}
