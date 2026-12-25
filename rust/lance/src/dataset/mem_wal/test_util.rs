// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Test-only object store that injects WAL and SSTable write failures and
//! records the paths it serves (for
//! asserting which opens actually resolved through a given `StorageParams`).

use std::fmt::{Debug, Display, Formatter};

use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use lance_io::storage::{
    BackendWrapper, Error as StorageError, Metadata, Path, ReadOptions, ReadResponse,
    Result as OSResult, StatOptions, StorageBackend, StorageWriter, WriteCondition, WritePayload,
};
use lance_io::storage::{Storage, StorageParams, StorageRegistry};
use tokio::sync::{Notify, oneshot};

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
    /// Remaining WAL-entry writes to fail; saturates at 0. Set high to
    /// "always fail", set to 0 to "recover".
    wal_put_failures: AtomicUsize,
    /// When failing, write to the inner store anyway before reporting the error,
    /// simulating a lost acknowledgement (the PUT actually landed).
    simulate_lost_ack: AtomicBool,
    pub(super) contend_once: AtomicBool,
    /// WAL-entry write attempts observed, for assertions.
    wal_put_attempts: AtomicUsize,
    /// Remaining Blob sidecar writes to fail.
    blob_put_failures: AtomicUsize,
    /// Block Blob sidecar PUTs forever so cancellation can drop the caller.
    block_blob_puts: AtomicBool,
    /// Blob sidecar write attempts observed, for assertions.
    blob_put_attempts: AtomicUsize,
    /// Every location written through this store.
    put_paths: StdMutex<Vec<String>>,
    /// Every location read through this store.
    get_paths: StdMutex<Vec<String>>,
    next_head: StdMutex<Option<HeadBarrier>>,
    get_barriers: StdMutex<Vec<GetBarrier>>,
    /// Fail every write whose path contains this substring.
    fail_writes_under: StdMutex<Option<String>>,
    held_put: StdMutex<Option<HeldPut>>,
    held_blob_put: StdMutex<Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>>,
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
        self.block_sstable_puts.store(false, Ordering::SeqCst);
        self.sstable_put_release.notify_waiters();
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
        if self.block_sstable_puts.load(Ordering::SeqCst) {
            released.await;
        }
        if self
            .sstable_put_failures
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok()
        {
            return Err(StorageError::Io {
                status: None,
                retryable: true,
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

/// Wraps the inner store with [`FailingStorage`] at construction.
#[derive(Debug)]
struct FailingWrapper {
    controls: Arc<FailControls>,
}

impl BackendWrapper for FailingWrapper {
    fn wrap(&self, _prefix: &str, original: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(FailingStorage {
            inner: original,
            controls: self.controls.clone(),
        })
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
struct FailingStorage {
    inner: Arc<dyn StorageBackend>,
    controls: Arc<FailControls>,
}

impl FailingStorage {
    /// WAL entries live under `.../wal/`; manifests (`.../manifest/`) are never
    /// failed so `ShardWriter::open`/`claim_epoch` still work.
    fn is_wal_entry(location: &Path) -> bool {
        location.as_ref().contains("/wal/")
    }

    fn injected_error() -> StorageError {
        StorageError::Io {
            status: None,
            retryable: true,
            source: "injected transient WAL put failure".to_string().into(),
        }
    }
}

impl Display for FailingStorage {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "FailingStorage({})", self.inner)
    }
}

#[lance_derive::async_trait]
impl StorageBackend for FailingStorage {
    fn capabilities(&self) -> lance_io::storage::Capabilities {
        self.inner.capabilities()
    }
    async fn write(
        &self,
        location: &Path,
        payload: WritePayload,
        opts: WriteCondition,
    ) -> OSResult<Option<String>> {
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
            if self.controls.contend_once.swap(false, Ordering::SeqCst) {
                return Err(StorageError::RetryableContention {
                    path: location.to_string(),
                    source: "conditional request conflict".into(),
                });
            }
            if self.controls.wal_put_failures.load(Ordering::SeqCst) > 0 {
                self.controls
                    .wal_put_failures
                    .fetch_sub(1, Ordering::SeqCst);
                if self.controls.simulate_lost_ack.load(Ordering::SeqCst) {
                    // The write lands but we still report failure (lost ack).
                    self.inner.write(location, payload, opts).await?;
                    return Err(StorageError::OutcomeUnknown {
                        path: location.to_string(),
                        source: "lost acknowledgement".into(),
                    });
                }
                return Err(Self::injected_error());
            }
        }
        self.inner.write(location, payload, opts).await
    }
    async fn writer(
        &self,
        location: &Path,
        opts: WriteCondition,
    ) -> OSResult<Box<dyn StorageWriter>> {
        // Data files can use streaming uploads.
        self.controls
            .put_paths
            .lock()
            .unwrap()
            .push(location.to_string());
        self.controls.before_sstable_put(location).await?;
        if self.controls.fails_write(location) {
            return Err(Self::injected_error());
        }
        self.inner.writer(location, opts).await
    }
    async fn stat(&self, location: &Path, options: StatOptions) -> OSResult<Metadata> {
        self.controls
            .get_paths
            .lock()
            .unwrap()
            .push(location.to_string());
        let barrier = self.controls.next_head.lock().unwrap().take();
        if let Some(barrier) = barrier {
            let _ = barrier.started.send(());
            let _ = barrier.resume.await;
        }

        self.inner.stat(location, options).await
    }
    async fn read(&self, location: &Path, options: ReadOptions) -> OSResult<ReadResponse> {
        self.controls
            .get_paths
            .lock()
            .unwrap()
            .push(location.to_string());

        let barrier = {
            let mut barriers = self.controls.get_barriers.lock().unwrap();
            barriers
                .iter()
                .position(|barrier| match (&barrier.request, &options.span) {
                    (HeldGet::RangeStart(start), lance_io::storage::ReadSpan::Range(range)) => {
                        *start == range.start
                    }
                    (HeldGet::FullObject(path), lance_io::storage::ReadSpan::Full) => {
                        path == location
                    }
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
        self.inner.read(location, options).await
    }
    async fn delete(
        &self,
        targets: &[lance_io::storage::DeleteTarget],
    ) -> lance_io::storage::Result<lance_io::storage::DeleteReport> {
        self.inner.delete(targets).await
    }
    fn list(
        &self,
        req: lance_io::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ListPage>>
    {
        self.inner.list(req)
    }
    async fn copy(&self, from: &Path, to: &Path, opts: WriteCondition) -> OSResult<()> {
        self.inner.copy(from, to, opts).await
    }
    async fn rename(&self, from: &Path, to: &Path, opts: WriteCondition) -> OSResult<()> {
        self.inner.rename(from, to, opts).await
    }
}

/// `StorageParams` carrying the observable store wrapper, plus the controls
/// to drive and inspect it. Open a dataset with these and every store resolved
/// *from these params* — the base and any derived URI they are threaded to —
/// reports its traffic back through the controls.
pub fn observable_store_params() -> (StorageParams, Arc<FailControls>) {
    let controls = Arc::new(FailControls::default());
    let params = StorageParams {
        backend_wrappers: vec![Arc::new(FailingWrapper {
            controls: controls.clone(),
        })],
        ..Default::default()
    };
    (params, controls)
}

/// Build an in-memory `Storage` whose WAL-entry writes can be failed on
/// demand. Returns the store, its base path, and the shared controls.
pub async fn failing_memory_store() -> (Arc<Storage>, Path, Arc<FailControls>) {
    let (params, controls) = observable_store_params();
    let (store, base) =
        Storage::from_uri_and_params(Arc::new(StorageRegistry::default()), "memory:///", &params)
            .await
            .unwrap();
    (store, base, controls)
}
