// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Invocation-local file ownership, independent of shared index UUID directories.

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, Ordering},
    },
};

use datafusion_execution::memory_pool::MemoryReservation;
use lance_core::{Error, Result};
use lance_io::local_cleanup::{LocalArtifact, LocalCleanupWorker};

use super::IndexBuildResources;

const INACTIVE: u8 = 0;
const BUILDING: u8 = 1;
const PUBLISHING: u8 = 2;
const KEPT: u8 = 3;
const FAILED: u8 = 4;

#[derive(Default)]
pub(super) struct OutputRegistry {
    // Drop the vector before the shared outcome. Each record owns a separate
    // outcome reference, without a reference back to this registry.
    records: Mutex<Vec<Arc<IndexBuildOutput>>>,
    outcome: Arc<AtomicU8>,
    #[cfg(test)]
    block_unlink: Option<Arc<AtomicBool>>,
}

/// Ownership token for an invocation's local output file.
///
/// Hold the token through actual I/O, and acknowledge publication only after
/// this invocation creates the path with no-replace semantics. See
/// [`IndexBuildResources::output_lifecycle`].
pub struct IndexBuildOutput {
    cleanup: Option<OutputCleanup>,
    worker: Arc<LocalCleanupWorker>,
    published: AtomicBool,
    outcome: Arc<AtomicU8>,
}

struct OutputCleanup {
    path: PathBuf,
    _control: MemoryReservation,
    #[cfg(test)]
    block_unlink: Option<Arc<AtomicBool>>,
}

impl LocalArtifact for OutputCleanup {
    fn path(&self) -> &Path {
        &self.path
    }

    #[cfg(test)]
    fn unlink(&self) -> std::io::Result<()> {
        if self
            .block_unlink
            .as_ref()
            .is_some_and(|blocked| blocked.load(Ordering::Acquire))
        {
            return Err(std::io::Error::other("injected unlink failure"));
        }
        lance_io::local_cleanup::remove_owned_file(&self.path)
    }

    fn cleanup_failed(&self, error: &std::io::Error) {
        tracing::warn!(path = %self.path.display(), %error, "index output cleanup failed");
    }

    fn reclaimed(self: Box<Self>) {}
}

impl std::fmt::Debug for IndexBuildOutput {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("IndexOutput")
            .field("path", &self.cleanup.as_ref().map(|cleanup| &cleanup.path))
            .finish_non_exhaustive()
    }
}

impl IndexBuildOutput {
    /// Acknowledge successful no-replace creation by this invocation. The
    /// caller must keep the path exclusive to this output until cleanup or
    /// publication completes.
    pub fn published(&self) {
        self.published.store(true, Ordering::Release);
    }
}

impl Drop for IndexBuildOutput {
    fn drop(&mut self) {
        if self.published.load(Ordering::Acquire)
            && self.outcome.load(Ordering::Acquire) == FAILED
            && let Some(cleanup) = self.cleanup.take()
            && let Err(error) = cleanup.unlink()
        {
            cleanup.cleanup_failed(&error);
            self.worker.retry(Box::new(cleanup));
        }
    }
}

impl OutputRegistry {
    pub(super) fn is_building(&self) -> bool {
        self.outcome.load(Ordering::Acquire) == BUILDING
    }

    pub(super) fn begin(&self) -> Result<()> {
        self.outcome
            .compare_exchange(INACTIVE, BUILDING, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| Error::invalid_input("index build resources already ran an invocation"))?;
        Ok(())
    }

    pub(super) fn register(
        &self,
        path: &Path,
        resources: &IndexBuildResources,
    ) -> Result<Option<Arc<IndexBuildOutput>>> {
        if self.outcome.load(Ordering::Acquire) == INACTIVE {
            return Ok(None);
        }
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if self.outcome.load(Ordering::Acquire) != BUILDING {
            return Err(Error::execution(
                "index output creation requested after its invocation closed or began publication",
            ));
        }
        if !path.is_absolute() {
            return Err(Error::invalid_input(format!(
                "index output cleanup requires an absolute path, got '{}'",
                path.display()
            )));
        }
        // Covers the retained path, token and registry vector growth. A writer
        // keeps the allowance through its last I/O and the deletion attempt.
        let bytes = path
            .as_os_str()
            .len()
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_add(8192))
            .ok_or_else(|| Error::invalid_input("index output cleanup state size overflow"))?;
        let control = resources.reservation("index output cleanup ownership", false);
        control.try_grow(bytes).map_err(|error| Error::External {
            source: Box::new(error),
        })?;
        let record = Arc::new(IndexBuildOutput {
            cleanup: Some(OutputCleanup {
                path: path.to_owned(),
                _control: control,
                #[cfg(test)]
                block_unlink: self.block_unlink.clone(),
            }),
            worker: LocalCleanupWorker::get()?,
            published: AtomicBool::new(false),
            outcome: self.outcome.clone(),
        });
        records.push(record.clone());
        Ok(Some(record))
    }

    pub(super) fn publishing(&self) {
        let _records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let _ = self.outcome.compare_exchange(
            BUILDING,
            PUBLISHING,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    pub(super) fn publication_conflicted(&self) {
        let _ = self.outcome.compare_exchange(
            PUBLISHING,
            BUILDING,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    pub(super) fn finish(&self, successful: bool) {
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let outcome = self.outcome.load(Ordering::Acquire);
        if outcome == BUILDING {
            self.outcome
                .store(if successful { KEPT } else { FAILED }, Ordering::Release);
        } else if outcome == PUBLISHING {
            // A dropped commit await cannot establish that metadata publication
            // failed. Preserve complete files once publication has begun.
            self.outcome.store(KEPT, Ordering::Release);
        }
        // I/O retains its own record until publication actually completes.
        // Completed invocations need not retain paths or delay failure cleanup
        // merely because a caller still holds the resource context.
        let completed = std::mem::take(&mut *records);
        drop(records);
        drop(completed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::IndexBuildOptions;
    use lance_core::utils::tempfile::TempDir;
    use lance_io::spill::LocalSpillStore;
    use std::{fs::OpenOptions, io::Write, process::Command};

    #[tokio::test]
    async fn detached_output_retains_cleanup_ownership() {
        let directory = TempDir::default();
        let path = directory.std_path().join("detached");
        let resources = IndexBuildResources::try_new(
            IndexBuildOptions::default(),
            Arc::new(LocalSpillStore::default()),
        )
        .unwrap();
        let statistics = resources.statistics();
        let mut detached = None;
        let error = resources
            .run(async {
                detached = resources.output_lifecycle(&path)?;
                Err::<(), _>(Error::execution("cancelled output"))
            })
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Execution { .. }));
        drop(resources);
        assert!(statistics.snapshot().accounted_memory_bytes > 0);
        let owner = detached.unwrap();
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap()
            .write_all(b"owned")
            .unwrap();
        owner.published();
        drop(owner);
        assert!(!path.exists());
        assert_eq!(statistics.snapshot().accounted_memory_bytes, 0);
    }

    #[tokio::test]
    async fn rejects_relative_output_without_reserving_cleanup() {
        let resources = IndexBuildResources::try_new(
            IndexBuildOptions::default(),
            Arc::new(LocalSpillStore::default()),
        )
        .unwrap();
        resources
            .run(async {
                let error = resources
                    .output_lifecycle(Path::new("index/data.lance"))
                    .unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }));
                assert!(error.to_string().contains("absolute path"));
                assert!(error.to_string().contains("index/data.lance"));
                assert_eq!(
                    resources
                        .statistics()
                        .snapshot()
                        .peak_accounted_memory_bytes,
                    0
                );
                assert!(resources.outputs.records.lock().unwrap().is_empty());
                Ok(())
            })
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn aborted_output_retry_keeps_absolute_path_after_cwd_change() {
        const CHILD: &str = "LANCE_TEST_OUTPUT_CLEANUP_CWD";
        if std::env::var_os(CHILD).is_none() {
            let result = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "resources::output::tests::aborted_output_retry_keeps_absolute_path_after_cwd_change",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr),
            );
            return;
        }

        use super::super::admission::{IndexBuildCoordinator, IndexBuildCoordinatorConfig};
        use std::time::Duration;

        const GRANT: usize = 1 << 20;
        let coordinator = IndexBuildCoordinator::try_new(IndexBuildCoordinatorConfig {
            total_memory_limit_bytes: GRANT + 4096 + 512,
            default_memory_limit_bytes: GRANT,
            max_queued_builds: 1,
        })
        .unwrap();
        let directory = TempDir::default();
        let other_directory = TempDir::default();
        let path = directory.std_path().join("output");
        let foreign = other_directory.std_path().join("output");
        std::fs::write(&foreign, b"foreign").unwrap();
        let original_cwd = std::env::current_dir().unwrap();
        std::env::set_current_dir(directory.std_path()).unwrap();
        let blocked = Arc::new(AtomicBool::new(true));
        let mut resources = IndexBuildResources::with_grant(
            IndexBuildOptions {
                memory_limit_bytes: Some(GRANT),
                ..Default::default()
            },
            Arc::new(LocalSpillStore::default()),
            Some(coordinator.admit(None).await.unwrap()),
        )
        .unwrap();
        let unique = Arc::get_mut(&mut resources).unwrap();
        Arc::get_mut(&mut unique.outputs).unwrap().block_unlink = Some(blocked.clone());
        let statistics = resources.statistics();
        let mut next = Box::pin(coordinator.admit(None));
        assert!(futures::poll!(&mut next).is_pending());

        let mut detached = None;
        resources
            .run(async {
                detached = resources.output_lifecycle(&path)?;
                Err::<(), _>(Error::execution("aborted before publication"))
            })
            .await
            .unwrap_err();
        drop(resources);
        let owner = detached.unwrap();
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap()
            .write_all(b"owned")
            .unwrap();
        owner.published();
        drop(owner);

        assert!(path.exists());
        assert_eq!(coordinator.stats().granted_memory_bytes, GRANT);
        assert!(statistics.snapshot().accounted_memory_bytes > 0);
        assert!(futures::poll!(&mut next).is_pending());
        std::env::set_current_dir(other_directory.std_path()).unwrap();
        blocked.store(false, Ordering::Release);
        let admitted = tokio::time::timeout(Duration::from_secs(3), next).await;
        std::env::set_current_dir(original_cwd).unwrap();
        let next_grant = admitted.unwrap().unwrap();
        assert!(!path.exists());
        assert_eq!(std::fs::read(&foreign).unwrap(), b"foreign");
        assert_eq!(statistics.snapshot().accounted_memory_bytes, 0);
        assert_eq!(coordinator.stats().granted_memory_bytes, GRANT);
        assert_eq!(coordinator.stats().active_builds, 1);
        drop(next_grant);
        assert_eq!(coordinator.stats().granted_memory_bytes, 0);
        assert_eq!(coordinator.stats().active_builds, 0);
    }

    #[rstest::rstest]
    #[case::source_error(0)]
    #[case::future_drop(1)]
    #[case::publication_race(2)]
    #[case::successful_uncommitted(3)]
    #[case::foreign_collision(4)]
    #[tokio::test]
    async fn resource_outputs_preserve_other_workers(#[case] mode: u8) {
        let directory = TempDir::default();
        let owned = directory.std_path().join("owned.lance");
        let foreign = directory.std_path().join("foreign.lance");
        std::fs::write(&foreign, b"other worker").unwrap();
        let resources = IndexBuildResources::try_new(
            IndexBuildOptions {
                memory_limit_bytes: Some(8 << 20),
                ..Default::default()
            },
            Arc::new(LocalSpillStore::default()),
        )
        .unwrap();
        let usage = resources.memory_pool().clone();
        let (ready, published) = tokio::sync::oneshot::channel();
        {
            let invocation = resources.run(async {
                let owner = resources.output_lifecycle(&owned)?.unwrap();
                OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&owned)?
                    .write_all(b"owned")?;
                owner.published();
                if mode == 2 {
                    resources.mark_publication_started();
                }
                let _ = ready.send(());
                match mode {
                    0 => Err(Error::invalid_input(
                        "injected failure after file publication",
                    )),
                    1 | 2 => futures::future::pending::<Result<()>>().await,
                    3 => Ok(()),
                    _ => {
                        let _owner = resources.output_lifecycle(&foreign)?.unwrap();
                        OpenOptions::new()
                            .write(true)
                            .create_new(true)
                            .open(&foreign)?;
                        unreachable!("create_new accepted an existing file")
                    }
                }
            });
            tokio::pin!(invocation);
            if mode == 1 || mode == 2 {
                tokio::select! {
                    result = &mut invocation => panic!("invocation must remain pending: {result:?}"),
                    result = published => result.unwrap(),
                }
            } else {
                let result = invocation.await;
                if mode == 3 {
                    result.unwrap();
                } else {
                    let error = result.unwrap_err();
                    if mode == 0 {
                        assert!(matches!(error, Error::InvalidInput { .. }));
                        assert!(error.to_string().contains("injected failure"));
                    } else {
                        assert!(matches!(error, Error::IO { .. }), "{error:?}");
                        assert!(error.to_string().to_lowercase().contains("exists"));
                    }
                }
            }
        }
        assert_eq!(usage.reserved(), 0);
        drop(resources);
        assert_eq!(std::fs::read(&foreign).unwrap(), b"other worker");
        if mode == 2 || mode == 3 {
            assert_eq!(std::fs::read(&owned).unwrap(), b"owned");
        } else {
            assert!(!owned.exists());
        }
        assert_eq!(
            std::fs::read_dir(directory.std_path()).unwrap().count(),
            if mode == 2 || mode == 3 { 2 } else { 1 }
        );
    }
}
