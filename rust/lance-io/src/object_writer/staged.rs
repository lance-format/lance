// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    future::Future,
    io,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    task::{Context, Poll},
};

use lance_core::{Error, Result};
use lance_derive::async_trait;
use tokio::{
    io::{AsyncWrite, AsyncWriteExt},
    task::JoinHandle,
};

use crate::{
    local_cleanup::{LocalArtifact, LocalCleanupWorker, remove_owned_file},
    spill::{LocalSpillWriter, SpillResources},
    traits::Writer,
};

use super::{WriteResult, close_file};

struct StagingFile {
    artifact: Option<Box<StagingArtifact>>,
    cleanup: Arc<LocalCleanupWorker>,
}

impl StagingFile {
    fn artifact_mut(staging: &mut Arc<Self>) -> Result<&mut StagingArtifact> {
        Arc::get_mut(staging)
            .and_then(|staging| staging.artifact.as_deref_mut())
            .ok_or_else(|| Error::internal("staged output still has a writer"))
    }

    fn reclaim(&mut self) -> io::Result<()> {
        if let Some(artifact) = self.artifact.take()
            && let Err(error) = artifact.unlink()
        {
            artifact.cleanup_failed(&error);
            self.cleanup.retry(artifact);
            return Err(error);
        }
        Ok(())
    }
}

impl Drop for StagingFile {
    fn drop(&mut self) {
        let _ = self.reclaim();
    }
}

struct StagingArtifact {
    path: PathBuf,
    rollback: Option<PathBuf>,
    temporary_manifest: Option<PathBuf>,
    #[cfg(unix)]
    cleanup_sync: Option<Arc<AtomicBool>>,
    #[cfg(feature = "test-util")]
    final_observer: Option<FinalManifestObserver>,
    _reservation: Box<dyn Send + Sync>,
}

impl LocalArtifact for StagingArtifact {
    fn path(&self) -> &Path {
        &self.path
    }

    fn unlink(&self) -> io::Result<()> {
        #[cfg(feature = "test-util")]
        if let (Some(observer), Some(path)) = (&self.final_observer, &self.temporary_manifest) {
            observer(FinalManifestPhase::BeforeUnlink, path)?;
        }
        remove_owned_file(self.path())?;
        if let Some(path) = &self.rollback {
            remove_owned_file(path)?;
        }
        if let Some(path) = &self.temporary_manifest {
            remove_owned_file(path)?;
            #[cfg(unix)]
            if let Some(synced) = &self.cleanup_sync {
                #[cfg(feature = "test-util")]
                if let Some(observer) = &self.final_observer {
                    observer(FinalManifestPhase::BeforeCleanupSync, path)?;
                }
                // The namespace may have removed the entire manifest
                // directory while the final worker still owned its staging files.
                match std::fs::File::open(parent_dir(path)?) {
                    Ok(directory) => {
                        directory.sync_all()?;
                        synced.store(true, Ordering::Release);
                    }
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(())
    }

    fn cleanup_failed(&self, error: &io::Error) {
        log::warn!(
            "Failed to clean up staged output {}: {error}",
            self.path.display()
        );
    }

    fn reclaimed(self: Box<Self>) {}
}

#[cfg(feature = "test-util")]
type WriteObserver = Arc<dyn Fn(&Path) + Send + Sync>;

#[cfg(feature = "test-util")]
tokio::task_local! {
    static STAGED_WRITE_OBSERVER: WriteObserver;
}

/// Run a test with an observer called by the staged file's blocking write worker.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub async fn with_staged_write_observer<F: Future>(
    observer: WriteObserver,
    future: F,
) -> F::Output {
    STAGED_WRITE_OBSERVER.scope(observer, future).await
}

/// Worker checkpoints for fault injection in final manifest publication.
#[cfg(feature = "test-util")]
#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FinalManifestPhase {
    BeforeLink,
    BeforeUnlink,
    BeforeFinalSync,
    BeforeCleanupSync,
}

#[cfg(feature = "test-util")]
type FinalManifestObserver = Arc<dyn Fn(FinalManifestPhase, &Path) -> io::Result<()> + Send + Sync>;

#[cfg(feature = "test-util")]
tokio::task_local! {
    static FINAL_MANIFEST_OBSERVER: FinalManifestObserver;
}

/// Run a test with an observer on the native final link and cleanup.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub async fn with_final_manifest_observer<F: Future>(
    observer: FinalManifestObserver,
    future: F,
) -> F::Output {
    FINAL_MANIFEST_OBSERVER.scope(observer, future).await
}

#[derive(Debug)]
enum FinalManifestPhaseError {
    Link,
    #[cfg(unix)]
    DirectorySync {
        cleanup_sync: Arc<AtomicBool>,
    },
    TemporaryCleanup,
}

#[derive(Debug)]
struct FinalManifestError {
    manifest: PathBuf,
    phase: FinalManifestPhaseError,
    source: io::Error,
}

impl std::fmt::Display for FinalManifestError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let operation = match self.phase {
            FinalManifestPhaseError::Link => "final manifest link failed",
            #[cfg(unix)]
            FinalManifestPhaseError::DirectorySync { .. } => "final directory sync failed",
            FinalManifestPhaseError::TemporaryCleanup => "temporary manifest cleanup failed",
        };
        write!(
            formatter,
            "{operation} for {}: {}",
            self.manifest.display(),
            self.source
        )
    }
}

impl std::error::Error for FinalManifestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Readback can prove visibility after a sync failure. Only a successful sync
/// of the same directory, including one performed by cleanup, proves durability.
#[cfg(unix)]
#[doc(hidden)]
pub fn manifest_durability_unconfirmed(error: &Error) -> bool {
    if let Error::Wrapped { error, .. } = error.find_root()
        && let Some(FinalManifestError {
            phase: FinalManifestPhaseError::DirectorySync { cleanup_sync },
            ..
        }) = error.downcast_ref()
    {
        !cleanup_sync.load(Ordering::Acquire)
    } else {
        false
    }
}

#[cfg(not(unix))]
#[doc(hidden)]
pub fn manifest_durability_unconfirmed(_: &Error) -> bool {
    false
}

/// The grant and temporary file for one local manifest publication attempt.
#[doc(hidden)]
#[derive(Clone)]
pub struct StagedManifestWrite {
    pub resources: Arc<dyn SpillResources>,
    before_publish: Arc<dyn Fn() + Send + Sync>,
    dispatched: Arc<AtomicBool>,
    temporary: Arc<Mutex<Option<StagedLocalOutput>>>,
    #[cfg(feature = "test-util")]
    observer: Option<FinalManifestObserver>,
}

impl StagedManifestWrite {
    pub fn new(
        resources: Arc<dyn SpillResources>,
        before_publish: Arc<dyn Fn() + Send + Sync>,
    ) -> Self {
        Self {
            resources,
            before_publish,
            dispatched: Arc::new(AtomicBool::new(false)),
            temporary: Arc::new(Mutex::new(None)),
            #[cfg(feature = "test-util")]
            observer: FINAL_MANIFEST_OBSERVER.try_with(Clone::clone).ok(),
        }
    }

    /// Expose the sealed temporary name to the handler under an owned cleanup token.
    pub fn stage(&self, mut output: StagedLocalOutput) -> Result<()> {
        let mut temporary = self
            .temporary
            .lock()
            .map_err(|_| Error::internal("staged manifest lock poisoned"))?;
        if temporary.is_some() {
            return Err(Error::invalid_input(
                "the manifest attempt already has a staged file",
            ));
        }
        output.link(true)?;
        #[cfg(feature = "test-util")]
        {
            StagingFile::artifact_mut(&mut output.staging)?.final_observer = self.observer.clone();
        }
        *temporary = Some(output);
        Ok(())
    }

    /// Whether this attempt submitted its final link to the native worker.
    pub fn is_dispatched(&self) -> bool {
        self.dispatched.load(Ordering::Acquire)
    }

    /// Dispatch the create-only final link and cleanup. False means the
    /// destination already exists. The worker keeps the temporary manifest
    /// and its grant even if the caller drops the await.
    pub async fn publish_final(
        &self,
        temporary: &crate::storage::Path,
        destination: &crate::storage::Path,
    ) -> Result<bool> {
        let temporary = crate::local::path_to_filesystem(temporary)?;
        let destination = crate::local::path_to_filesystem(destination)?;
        let mut output = self
            .temporary
            .lock()
            .map_err(|_| Error::internal("staged manifest lock poisoned"))?
            .take()
            .ok_or_else(|| Error::invalid_input("the manifest attempt has no staged file"))?;
        if output.destination != temporary
            || temporary.parent() != destination.parent()
            || temporary == destination
        {
            return Err(Error::invalid_input(
                "the final manifest must use the owned staging file in the same directory",
            ));
        }
        #[cfg(unix)]
        let cleanup_sync = StagingFile::artifact_mut(&mut output.staging)?
            .cleanup_sync
            .clone();
        let job = self.resources.start_io("publish final manifest")?;
        #[cfg(feature = "test-util")]
        let observer = self.observer.clone();
        (self.before_publish)();
        self.dispatched.store(true, Ordering::Release);
        tokio::task::spawn_blocking(move || {
            let _job = job;
            #[cfg(feature = "test-util")]
            if let Some(observer) = &observer {
                observer(FinalManifestPhase::BeforeLink, &destination)?;
            }
            let linked = match std::fs::hard_link(&temporary, &destination) {
                Ok(()) => Ok(true),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(false),
                Err(error) => Err(error),
            };
            #[cfg(unix)]
            let final_sync = if matches!(linked, Ok(true)) && cleanup_sync.is_some() {
                (|| {
                    #[cfg(feature = "test-util")]
                    if let Some(observer) = &observer {
                        observer(FinalManifestPhase::BeforeFinalSync, &destination)?;
                    }
                    sync_parent(&destination)
                })()
            } else {
                Ok(())
            };
            // Only temporary paths belong to this cleanup token, even when
            // linking succeeded and a subsequent durability check failed.
            let cleanup = Arc::get_mut(&mut output.staging)
                .ok_or_else(|| Error::internal("staged manifest still has a writer"))?
                .reclaim();
            match linked {
                Ok(false) => Ok(false),
                Err(source) => Err(Error::wrapped(Box::new(FinalManifestError {
                    manifest: destination,
                    phase: FinalManifestPhaseError::Link,
                    source,
                }))),
                Ok(true) => {
                    #[cfg(unix)]
                    if let Err(source) = final_sync
                        && let Some(cleanup_sync) = cleanup_sync
                        && !cleanup_sync.load(Ordering::Acquire)
                    {
                        return Err(Error::wrapped(Box::new(FinalManifestError {
                            manifest: destination,
                            phase: FinalManifestPhaseError::DirectorySync { cleanup_sync },
                            source,
                        })));
                    }
                    cleanup.map(|()| true).map_err(|source| {
                        Error::wrapped(Box::new(FinalManifestError {
                            manifest: destination,
                            phase: FinalManifestPhaseError::TemporaryCleanup,
                            source,
                        }))
                    })
                }
            }
        })
        .await?
    }
}

#[cfg(unix)]
fn sync_parent(path: &Path) -> io::Result<()> {
    std::fs::File::open(parent_dir(path)?)?.sync_all()
}

#[cfg(unix)]
fn parent_dir(path: &Path) -> io::Result<&Path> {
    path.parent()
        .ok_or_else(|| io::Error::other("staged output has no parent"))
}

/// Publication right for a charged native writer. Dropping it abandons the
/// output. I/O still in flight retains the staging file and its cleanup charge.
#[doc(hidden)]
pub struct StagedLocalOutput {
    staging: Arc<StagingFile>,
    source: PathBuf,
    destination: PathBuf,
    #[cfg(unix)]
    fsync: bool,
    sealed: Arc<AtomicBool>,
    resources: Arc<dyn SpillResources>,
}

impl StagedLocalOutput {
    pub(crate) async fn create(
        destination: PathBuf,
        fsync: bool,
        resources: Arc<dyn SpillResources>,
    ) -> Result<(Box<dyn Writer>, Self)> {
        let reservation = resources.reserve(
            "staged file and cleanup",
            destination
                .as_os_str()
                .len()
                .checked_mul(8)
                .and_then(|bytes| bytes.checked_add(8192))
                .ok_or_else(|| Error::invalid_input("staged file allowance overflow"))?,
        )?;
        let job = resources.start_io("create staged file")?;
        let cleanup = LocalCleanupWorker::get()?;
        #[cfg(feature = "test-util")]
        let observer = STAGED_WRITE_OBSERVER.try_with(Clone::clone).ok();
        tokio::task::spawn_blocking(move || {
            let _job = job;
            let parent = destination.parent().ok_or_else(|| {
                Error::invalid_input(format!("missing parent for {}", destination.display()))
            })?;
            if fsync {
                crate::local::create_dir_all_durable(parent)?;
            } else {
                std::fs::create_dir_all(parent)?;
            }
            #[cfg(windows)]
            let parent = crate::local::tempfile_path(parent)?;
            let mut builder = tempfile::Builder::new();
            builder.suffix("#1");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                builder.permissions(std::fs::Permissions::from_mode(0o666));
            }
            let (file, path) = builder
                .tempfile_in(parent)?
                .keep()
                .map_err(|error| error.error)?;
            let staging = Arc::new(StagingFile {
                artifact: Some(Box::new(StagingArtifact {
                    path: path.clone(),
                    rollback: None,
                    temporary_manifest: None,
                    #[cfg(unix)]
                    cleanup_sync: None,
                    #[cfg(feature = "test-util")]
                    final_observer: None,
                    _reservation: reservation,
                })),
                cleanup,
            });
            let sealed = Arc::new(AtomicBool::new(false));
            let writer =
                LocalSpillWriter::new(file, staging.clone(), Some(resources.clone()), None);
            #[cfg(feature = "test-util")]
            let writer = {
                let destination = destination.clone();
                writer.with_write_observer(observer.map(|observer| {
                    Arc::new(move || observer(&destination)) as Arc<dyn Fn() + Send + Sync>
                }))
            };
            let writer: Box<dyn Writer> = Box::new(StagedWriter {
                state: WriteState::Writing(writer),
                staging: staging.clone(),
                destination: destination.clone(),
                fsync,
                sealed: sealed.clone(),
                resources: resources.clone(),
            });
            Ok((
                writer,
                Self {
                    staging,
                    source: path,
                    destination,
                    #[cfg(unix)]
                    fsync,
                    sealed,
                    resources,
                },
            ))
        })
        .await?
    }

    /// Commit a sealed file at a synchronous, create-only publication point.
    /// No publication can be queued by a dropped shutdown future.
    pub fn publish(mut self) -> Result<()> {
        self.link(false)
    }

    fn link(&mut self, temporary_manifest: bool) -> Result<()> {
        self.resources.check_open("publish staged file")?;
        if !self.sealed.load(Ordering::Acquire) {
            return Err(Error::invalid_input(
                "cannot publish an unsealed staged file",
            ));
        }
        let destination = &self.destination;
        #[cfg(unix)]
        let fsync = self.fsync;
        let artifact = StagingFile::artifact_mut(&mut self.staging)?;
        std::fs::hard_link(&self.source, destination).map_err(|error| {
            Error::io(format!(
                "publish staged output {}: {error}",
                destination.display()
            ))
        })?;
        if temporary_manifest {
            artifact.temporary_manifest = Some(destination.clone());
            #[cfg(unix)]
            {
                artifact.cleanup_sync = fsync.then(|| Arc::new(AtomicBool::new(false)));
            }
        }
        #[cfg(unix)]
        if fsync && let Err(error) = sync_parent(destination) {
            if !temporary_manifest {
                artifact.rollback = Some(destination.clone());
            }
            return Err(error.into());
        }
        Ok(())
    }
}

enum WriteState {
    Writing(LocalSpillWriter),
    Closing {
        close: JoinHandle<io::Result<()>>,
        size: usize,
    },
    Sealed(usize),
    Failed,
}

struct StagedWriter {
    state: WriteState,
    staging: Arc<StagingFile>,
    destination: PathBuf,
    fsync: bool,
    sealed: Arc<AtomicBool>,
    resources: Arc<dyn SpillResources>,
}

impl StagedWriter {
    fn inner(&mut self) -> io::Result<&mut LocalSpillWriter> {
        match &mut self.state {
            WriteState::Writing(writer) => Ok(writer),
            _ => Err(io::Error::other("staged writer is closed")),
        }
    }
}

impl AsyncWrite for StagedWriter {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        let result = Pin::new(self.inner()?).poll_write(cx, bytes);
        if matches!(&result, Poll::Ready(Err(_))) {
            self.state = WriteState::Failed;
        }
        result
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let result = Pin::new(self.inner()?).poll_flush(cx);
        if matches!(&result, Poll::Ready(Err(_))) {
            self.state = WriteState::Failed;
        }
        result
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        loop {
            match &mut self.state {
                WriteState::Writing(writer) => {
                    let flushed = std::task::ready!(Pin::new(&mut *writer).poll_shutdown(cx));
                    let state = std::mem::replace(&mut self.state, WriteState::Failed);
                    flushed?;
                    let WriteState::Writing(writer) = state else {
                        unreachable!("only a writing file can be sealed");
                    };
                    let size = writer.position();
                    let job = self
                        .resources
                        .start_io("seal staged file")
                        .map_err(io::Error::other)?;
                    let file = writer.into_file().map_err(io::Error::other)?;
                    let staging = self.staging.clone();
                    let fsync = self.fsync;
                    let destination = self.destination.clone();
                    let close = tokio::task::spawn_blocking(move || {
                        let (_job, _staging) = (job, staging);
                        if fsync {
                            file.sync_all()?;
                        }
                        close_file(file, &destination)
                    });
                    self.state = WriteState::Closing { close, size };
                }
                WriteState::Closing { close, size } => {
                    let result = std::task::ready!(Pin::new(close).poll(cx));
                    let size = *size;
                    self.state = WriteState::Failed;
                    result.map_err(io::Error::other)??;
                    self.state = WriteState::Sealed(size);
                    self.sealed.store(true, Ordering::Release);
                }
                WriteState::Sealed(_) => return Poll::Ready(Ok(())),
                WriteState::Failed => {
                    return Poll::Ready(Err(io::Error::other("staged writer failed")));
                }
            }
        }
    }
}

#[async_trait]
impl Writer for StagedWriter {
    async fn tell(&mut self) -> Result<usize> {
        match &self.state {
            WriteState::Writing(writer) => Ok(writer.position()),
            WriteState::Closing { size, .. } | WriteState::Sealed(size) => Ok(*size),
            WriteState::Failed => Err(Error::io("staged writer failed")),
        }
    }

    async fn shutdown(&mut self) -> Result<WriteResult> {
        AsyncWriteExt::shutdown(self).await?;
        Ok(WriteResult {
            size: self.tell().await?,
            e_tag: None,
        })
    }

    fn needs_batch_flush(&self) -> bool {
        false
    }
}
