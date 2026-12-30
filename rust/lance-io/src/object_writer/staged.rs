// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    future::Future,
    io,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc,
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

impl Drop for StagingFile {
    fn drop(&mut self) {
        if let Some(artifact) = self.artifact.take()
            && let Err(error) = artifact.unlink()
        {
            artifact.cleanup_failed(&error);
            self.cleanup.retry(artifact);
        }
    }
}

struct StagingArtifact {
    path: PathBuf,
    rollback: Option<PathBuf>,
    _reservation: Box<dyn Send + Sync>,
}

impl LocalArtifact for StagingArtifact {
    fn path(&self) -> &Path {
        &self.path
    }

    fn unlink(&self) -> io::Result<()> {
        remove_owned_file(self.path())?;
        if let Some(path) = &self.rollback {
            remove_owned_file(path)?;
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
                    _reservation: reservation,
                })),
                cleanup,
            });
            let sealed = Arc::new(AtomicBool::new(false));
            let writer: Box<dyn Writer> = Box::new(StagedWriter {
                state: WriteState::Writing(LocalSpillWriter::new(
                    file,
                    staging.clone(),
                    Some(resources.clone()),
                    None,
                )),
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
        self.resources.check_open("publish staged file")?;
        if !self.sealed.load(Ordering::Acquire) {
            return Err(Error::invalid_input(
                "cannot publish an unsealed staged file",
            ));
        }
        let artifact = Arc::get_mut(&mut self.staging)
            .and_then(|staging| staging.artifact.as_mut())
            .ok_or_else(|| Error::internal("staged output still has a writer"))?;
        std::fs::hard_link(&self.source, &self.destination).map_err(|error| {
            Error::io(format!(
                "publish staged output {}: {error}",
                self.destination.display()
            ))
        })?;
        #[cfg(unix)]
        if self.fsync {
            let sync = self
                .destination
                .parent()
                .ok_or_else(|| io::Error::other("staged output has no parent"))
                .and_then(std::fs::File::open)
                .and_then(|parent| parent.sync_all());
            if let Err(error) = sync {
                artifact.rollback = Some(self.destination);
                return Err(error.into());
            }
        }
        #[cfg(not(unix))]
        let _ = artifact;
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
