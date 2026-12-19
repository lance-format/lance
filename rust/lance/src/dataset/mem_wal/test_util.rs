// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Test-only object store that injects WAL and SSTable write failures and
//! records the paths it serves (for
//! asserting which opens actually resolved through a given `ObjectStoreParams`).

use std::fmt::{Debug, Display, Formatter};
use std::ops::Range;
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use bytes::Bytes;
use futures::stream::BoxStream;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore as OSObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    RenameOptions, Result as OSResult,
};
use tokio::sync::{Notify, oneshot};

use lance_io::object_store::{
    ObjectStore, ObjectStoreParams, ObjectStoreRegistry, WrappingObjectStore,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardManifestRenameFailure {
    BeforePublish,
    AfterPublish,
}

#[derive(Debug)]
struct HeadBarrier {
    started: oneshot::Sender<()>,
    resume: oneshot::Receiver<()>,
}

#[derive(Debug)]
struct GetBarrier {
    request: HeldGet,
    started: oneshot::Sender<()>,
    resume: oneshot::Receiver<bool>,
}

#[derive(Debug)]
enum HeldGet {
    RangeStart(u64),
    FullObject(Path),
}

/// Knobs controlling injected failures, shared with the test.
#[derive(Debug, Default)]
pub struct FailControls {
    /// Hold generation writes while later flushes are queued, then fail a
    /// bounded number of attempts once released. WAL writes remain independent.
    sstable_put_failures: AtomicUsize,
    block_sstable_puts: AtomicBool,
    sstable_put_release: Notify,
    sstable_put_attempts: AtomicUsize,
    /// Remaining WAL-entry `put_opts` calls to fail; saturates at 0. Set high to
    /// "always fail", set to 0 to "recover".
    wal_put_failures: AtomicUsize,
    /// When failing, write to the inner store anyway before reporting the error,
    /// simulating a lost acknowledgement (the PUT actually landed).
    simulate_lost_ack: AtomicBool,
    /// WAL-entry `put_opts` attempts observed, for assertions.
    wal_put_attempts: AtomicUsize,
    /// Remaining Blob sidecar `put_opts` calls to fail.
    blob_put_failures: AtomicUsize,
    /// Block Blob sidecar PUTs forever so cancellation can drop the caller.
    block_blob_puts: AtomicBool,
    /// Blob sidecar `put_opts` attempts observed, for assertions.
    blob_put_attempts: AtomicUsize,
    /// Every location written through this store.
    put_paths: StdMutex<Vec<String>>,
    /// Every location read through this store.
    get_paths: StdMutex<Vec<String>>,
    next_head: StdMutex<Option<HeadBarrier>>,
    get_barriers: StdMutex<Vec<GetBarrier>>,
    /// Fail every write whose path contains this substring.
    fail_writes_under: StdMutex<Option<String>>,
    /// Hold only writes to the selected object path until released.
    hold_write_path: StdMutex<Option<Path>>,
    held_put: StdMutex<Option<HeldPut>>,
    held_blob_put: StdMutex<Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>>,
    /// Fail the atomic rename to this exact shard manifest destination.
    manifest_rename_failure: StdMutex<Option<(Path, ShardManifestRenameFailure)>>,
    manifest_rename_failures: AtomicUsize,
}

impl FailControls {
    /// Pause just the next `.blob` sidecar PUT before it writes to the inner store.
    pub fn hold_next_blob_put(&self) -> (oneshot::Receiver<()>, oneshot::Sender<()>) {
        let (entered, wait_for_put) = oneshot::channel();
        let (release_put, release) = oneshot::channel();
        *self.held_blob_put.lock().unwrap() = Some((entered, release));
        (wait_for_put, release_put)
    }

    /// Pause just the next PUT to a path, so a competing writer can publish first.
    pub fn hold_next_put(&self, path: Path) -> (oneshot::Receiver<()>, oneshot::Sender<()>) {
        let (entered, wait_for_put) = oneshot::channel();
        let (release_put, release) = oneshot::channel();
        *self.held_put.lock().unwrap() = Some(HeldPut {
            path,
            entered,
            release,
        });
        (wait_for_put, release_put)
    }

    pub fn fail_sstable_puts(&self, n: usize) {
        self.sstable_put_failures.store(n, Ordering::SeqCst);
    }
    pub fn hold_sstable_puts(&self) {
        self.block_sstable_puts.store(true, Ordering::SeqCst);
    }
    pub fn release_sstable_puts(&self) {
        self.hold_write_path.lock().unwrap().take();
        self.block_sstable_puts.store(false, Ordering::SeqCst);
        self.sstable_put_release.notify_waiters();
    }
    pub fn hold_write_to(&self, path: Path) {
        *self.hold_write_path.lock().unwrap() = Some(path);
    }
    pub fn sstable_attempts(&self) -> usize {
        self.sstable_put_attempts.load(Ordering::SeqCst)
    }

    async fn before_sstable_put(&self, location: &Path) -> OSResult<()> {
        if !location.as_ref().contains("_gen_") {
            return Ok(());
        }
        self.sstable_put_attempts.fetch_add(1, Ordering::SeqCst);
        let released = self.sstable_put_release.notified();
        tokio::pin!(released);
        released.as_mut().enable();
        let hold_path = self.hold_write_path.lock().unwrap().as_ref() == Some(location);
        if self.block_sstable_puts.load(Ordering::SeqCst) || hold_path {
            released.await;
        }
        if self
            .sstable_put_failures
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok()
        {
            return Err(object_store::Error::Generic {
                store: "failing-test-store",
                source: "injected SSTable write failure".into(),
            });
        }
        Ok(())
    }

    pub fn fail_wal_puts(&self, n: usize) {
        self.wal_put_failures.store(n, Ordering::SeqCst);
    }
    pub fn recover(&self) {
        self.wal_put_failures.store(0, Ordering::SeqCst);
    }
    pub fn set_lost_ack(&self, v: bool) {
        self.simulate_lost_ack.store(v, Ordering::SeqCst);
    }
    /// Fail every write whose path contains `needle`, until cleared.
    pub fn fail_writes_under(&self, needle: &str) {
        *self.fail_writes_under.lock().unwrap() = Some(needle.to_string());
    }
    /// Stop failing the writes [`Self::fail_writes_under`] targets.
    pub fn clear_write_failures(&self) {
        *self.fail_writes_under.lock().unwrap() = None;
    }
    pub fn fail_manifest_rename(&self, path: Path, failure: ShardManifestRenameFailure) {
        *self.manifest_rename_failure.lock().unwrap() = Some((path, failure));
    }
    pub fn clear_manifest_rename_failure(&self) {
        self.manifest_rename_failure.lock().unwrap().take();
    }
    pub fn manifest_rename_failures(&self) -> usize {
        self.manifest_rename_failures.load(Ordering::SeqCst)
    }
    /// Whether a write to `location` should fail.
    fn fails_write(&self, location: &Path) -> bool {
        self.fail_writes_under
            .lock()
            .unwrap()
            .as_deref()
            .is_some_and(|needle| location.as_ref().contains(needle))
    }
    pub fn attempts(&self) -> usize {
        self.wal_put_attempts.load(Ordering::SeqCst)
    }
    pub fn fail_blob_puts(&self, n: usize) {
        self.blob_put_failures.store(n, Ordering::SeqCst);
    }
    pub fn set_block_blob_puts(&self, value: bool) {
        self.block_blob_puts.store(value, Ordering::SeqCst);
    }
    pub fn blob_attempts(&self) -> usize {
        self.blob_put_attempts.load(Ordering::SeqCst)
    }

    /// Did any write land on a path containing `needle`? An open that resolved
    /// its store from other params never reaches this store, so a `false` here
    /// means the params under test did not reach that open.
    pub fn wrote_under(&self, needle: &str) -> bool {
        self.put_paths
            .lock()
            .unwrap()
            .iter()
            .any(|p| p.contains(needle))
    }

    /// Did any read land on a path containing `needle`? See [`Self::wrote_under`].
    pub fn read_under(&self, needle: &str) -> bool {
        self.read_count_under(needle) != 0
    }

    pub(crate) fn read_count_under(&self, needle: &str) -> usize {
        self.get_paths
            .lock()
            .unwrap()
            .iter()
            .filter(|p| p.contains(needle))
            .count()
    }

    pub(crate) fn hold_next_head(&self) -> (oneshot::Receiver<()>, oneshot::Sender<()>) {
        let (started, entered) = oneshot::channel();
        let (release, resume) = oneshot::channel();
        *self.next_head.lock().unwrap() = Some(HeadBarrier { started, resume });
        (entered, release)
    }

    pub(crate) fn hold_range_at(
        &self,
        start: u64,
    ) -> (oneshot::Receiver<()>, oneshot::Sender<bool>) {
        self.hold_get(HeldGet::RangeStart(start))
    }

    pub(crate) fn hold_next_full_get(
        &self,
        path: Path,
    ) -> (oneshot::Receiver<()>, oneshot::Sender<bool>) {
        self.hold_get(HeldGet::FullObject(path))
    }

    fn hold_get(&self, request: HeldGet) -> (oneshot::Receiver<()>, oneshot::Sender<bool>) {
        let (started, entered) = oneshot::channel();
        let (release, resume) = oneshot::channel();
        self.get_barriers.lock().unwrap().push(GetBarrier {
            request,
            started,
            resume,
        });
        (entered, release)
    }
}

/// Wraps the inner store with [`FailingObjectStore`] at construction.
#[derive(Debug)]
struct FailingWrapper {
    controls: Arc<FailControls>,
}

impl WrappingObjectStore for FailingWrapper {
    fn wrap(&self, _prefix: &str, original: Arc<dyn OSObjectStore>) -> Arc<dyn OSObjectStore> {
        Arc::new(FailingObjectStore {
            inner: original,
            controls: self.controls.clone(),
        })
    }

    // Injects behaviour into every request, so a listing must not go around it.
    fn wrap_paginated(
        &self,
        _store_prefix: &str,
        _original: Arc<dyn object_store::list::PaginatedListStore>,
    ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
        None
    }
}

#[derive(Debug)]
struct HeldPut {
    path: Path,
    entered: oneshot::Sender<()>,
    release: oneshot::Receiver<()>,
}

/// Delegates everything to `inner`, failing WAL-entry PUTs per [`FailControls`].
#[derive(Debug)]
struct FailingObjectStore {
    inner: Arc<dyn OSObjectStore>,
    controls: Arc<FailControls>,
}

impl FailingObjectStore {
    /// WAL entries live under `.../wal/`; manifests (`.../manifest/`) are never
    /// failed so `ShardWriter::open`/`claim_epoch` still work.
    fn is_wal_entry(location: &Path) -> bool {
        location.as_ref().contains("/wal/")
    }

    fn injected_error() -> object_store::Error {
        object_store::Error::Generic {
            store: "failing-test-store",
            source: "injected transient WAL put failure".to_string().into(),
        }
    }
}

impl Display for FailingObjectStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "FailingObjectStore({})", self.inner)
    }
}

#[lance_derive::async_trait]
impl OSObjectStore for FailingObjectStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        let held = {
            let mut held = self.controls.held_put.lock().unwrap();
            if held.as_ref().is_some_and(|hold| hold.path == *location) {
                held.take()
            } else {
                None
            }
        };
        if let Some(held) = held {
            let _ = held.entered.send(());
            let _ = held.release.await;
        }
        self.controls
            .put_paths
            .lock()
            .unwrap()
            .push(location.to_string());
        self.controls.before_sstable_put(location).await?;
        if self.controls.fails_write(location) {
            return Err(Self::injected_error());
        }
        if location.as_ref().ends_with(".blob") {
            self.controls
                .blob_put_attempts
                .fetch_add(1, Ordering::SeqCst);
            let held_blob = self.controls.held_blob_put.lock().unwrap().take();
            if let Some((entered, release)) = held_blob {
                let _ = entered.send(());
                let _ = release.await;
            }
            if self.controls.block_blob_puts.load(Ordering::SeqCst) {
                std::future::pending::<()>().await;
            }
            if self.controls.blob_put_failures.load(Ordering::SeqCst) > 0 {
                self.controls
                    .blob_put_failures
                    .fetch_sub(1, Ordering::SeqCst);
                return Err(Self::injected_error());
            }
        }
        if Self::is_wal_entry(location) {
            self.controls
                .wal_put_attempts
                .fetch_add(1, Ordering::SeqCst);
            if self.controls.wal_put_failures.load(Ordering::SeqCst) > 0 {
                self.controls
                    .wal_put_failures
                    .fetch_sub(1, Ordering::SeqCst);
                if self.controls.simulate_lost_ack.load(Ordering::SeqCst) {
                    // The write lands but we still report failure (lost ack).
                    let _ = self.inner.put_opts(location, payload, opts).await;
                }
                return Err(Self::injected_error());
            }
        }
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        // Data files (`*.lance`) are written multipart, not via `put_opts`.
        self.controls
            .put_paths
            .lock()
            .unwrap()
            .push(location.to_string());
        self.controls.before_sstable_put(location).await?;
        if self.controls.fails_write(location) {
            return Err(Self::injected_error());
        }
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
        self.controls
            .get_paths
            .lock()
            .unwrap()
            .push(location.to_string());
        if options.head {
            let barrier = self.controls.next_head.lock().unwrap().take();
            if let Some(barrier) = barrier {
                let _ = barrier.started.send(());
                let _ = barrier.resume.await;
            }
        }
        if !options.head {
            let barrier = {
                let mut barriers = self.controls.get_barriers.lock().unwrap();
                barriers
                    .iter()
                    .position(|barrier| match (&barrier.request, &options.range) {
                        (HeldGet::RangeStart(start), Some(GetRange::Bounded(range))) => {
                            *start == range.start
                        }
                        (HeldGet::FullObject(path), None) => path == location,
                        _ => false,
                    })
                    .map(|position| barriers.swap_remove(position))
            };
            if let Some(barrier) = barrier {
                let _ = barrier.started.send(());
                if barrier.resume.await.unwrap_or(false) {
                    return Err(Self::injected_error());
                }
            }
        }
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
        self.controls
            .get_paths
            .lock()
            .unwrap()
            .push(location.to_string());
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<Path>>,
    ) -> BoxStream<'static, OSResult<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> OSResult<()> {
        self.inner.copy_opts(from, to, opts).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, opts: RenameOptions) -> OSResult<()> {
        let failure = self
            .controls
            .manifest_rename_failure
            .lock()
            .unwrap()
            .as_ref()
            .filter(|(path, _)| path == to)
            .map(|(_, failure)| *failure);
        if failure != Some(ShardManifestRenameFailure::BeforePublish) {
            self.inner.rename_opts(from, to, opts).await?;
        }
        if failure.is_some() {
            self.controls
                .manifest_rename_failures
                .fetch_add(1, Ordering::SeqCst);
            return Err(object_store::Error::Generic {
                store: "failing-test-store",
                source: "injected shard manifest rename failure".into(),
            });
        }
        Ok(())
    }
}

/// `ObjectStoreParams` carrying the observable store wrapper, plus the controls
/// to drive and inspect it. Open a dataset with these and every store resolved
/// *from these params* — the base and any derived URI they are threaded to —
/// reports its traffic back through the controls.
pub fn observable_store_params() -> (ObjectStoreParams, Arc<FailControls>) {
    let controls = Arc::new(FailControls::default());
    let params = ObjectStoreParams {
        object_store_wrapper: Some(Arc::new(FailingWrapper {
            controls: controls.clone(),
        })),
        ..Default::default()
    };
    (params, controls)
}

/// Build an in-memory `ObjectStore` whose WAL-entry writes can be failed on
/// demand. Returns the store, its base path, and the shared controls.
pub async fn failing_memory_store() -> (Arc<ObjectStore>, Path, Arc<FailControls>) {
    let (params, controls) = observable_store_params();
    let (store, base) = ObjectStore::from_uri_and_params(
        Arc::new(ObjectStoreRegistry::default()),
        "memory:///",
        &params,
    )
    .await
    .unwrap();
    (store, base, controls)
}
