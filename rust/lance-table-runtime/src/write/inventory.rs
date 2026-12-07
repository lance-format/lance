// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::{Arc, Mutex};

use futures::future::{BoxFuture, Shared};
use futures::{FutureExt, StreamExt};
use lance_core::{Error, Result};
use lance_io::object_store::ObjectStore;
use object_store::path::Path;

/// Private storage objects created by one write attempt. By default this records
/// newly allocated managed Blob payloads, which are absent from fragment metadata.
/// A writer can also track fresh data files and their per-file sidecars until
/// it returns their fragments. Clones share records and pending publications.
#[derive(Clone, Debug, Default)]
pub struct StagedWriteInventory {
    owned: Arc<Mutex<OwnedObjects>>,
    track_data_files: bool,
}

#[derive(Debug, Default)]
struct OwnedObjects {
    blobs: Vec<(ObjectStore, Path)>,
    fragment_objects: Vec<(ObjectStore, Path)>,
    cancelled: bool,
    cleanup: Vec<Shared<BoxFuture<'static, ()>>>,
}

impl OwnedObjects {
    fn take_paths(&mut self) -> Vec<(ObjectStore, Path)> {
        self.blobs.append(&mut self.fragment_objects);
        std::mem::take(&mut self.blobs)
    }

    fn schedule(
        &mut self,
        runtime: &tokio::runtime::Handle,
        work: impl Future<Output = ()> + Send + 'static,
    ) {
        let task = runtime.spawn(work);
        self.cleanup.push(
            async move {
                if let Err(error) = task.await {
                    log::warn!("Staged object cleanup did not complete: {error}");
                }
            }
            .boxed()
            .shared(),
        );
    }
}

impl StagedWriteInventory {
    /// Give this writer ownership of its fresh UUID-named data files and their
    /// private sidecars. Existing descriptors and caller-assigned filenames
    /// never establish ownership.
    pub fn including_new_data_files(&self) -> Self {
        Self {
            owned: self.owned.clone(),
            track_data_files: true,
        }
    }

    pub(crate) fn tracks_data_files(&self) -> bool {
        self.track_data_files
    }

    pub(crate) fn record_blob(&self, store: &ObjectStore, path: &Path) -> Result<()> {
        let mut owned = self.owned.lock().unwrap();
        if owned.cancelled {
            return Err(Error::io(
                "Managed blob write cancelled before opening its payload",
            ));
        }
        owned.blobs.push((store.clone(), path.clone()));
        Ok(())
    }

    pub(crate) async fn finish_data_file<T: Send + 'static>(
        &self,
        store: &ObjectStore,
        path: Path,
        finish: impl Future<Output = Result<T>> + Send + 'static,
    ) -> Result<T> {
        self.record_fragment_object(store, &path)?;
        self.finish_object(store, path, finish).await
    }

    pub(crate) fn record_fragment_object(&self, store: &ObjectStore, path: &Path) -> Result<()> {
        let mut owned = self.owned.lock().unwrap();
        if owned.cancelled {
            return Err(Error::io("Fragment write cancelled before publication"));
        }
        owned.fragment_objects.push((store.clone(), path.clone()));
        Ok(())
    }

    /// Transfer the data files and per-file sidecars to the returned transaction.
    /// Managed payloads remain owned here because fragments do not list them.
    pub fn handoff_fragment_objects(&self) {
        self.owned.lock().unwrap().fragment_objects = Vec::new();
    }

    /// Return the completed staging result to its caller, or reclaim its private
    /// objects on error or cancellation. The resulting fragments own their data
    /// file paths while Blob ownership remains with this inventory.
    pub async fn stage<T>(&self, write: impl Future<Output = Result<T>>) -> Result<T> {
        struct OnCancel<'a> {
            inventory: &'a StagedWriteInventory,
            runtime: Option<tokio::runtime::Handle>,
        }
        impl Drop for OnCancel<'_> {
            fn drop(&mut self) {
                if let Some(runtime) = self.runtime.take() {
                    let mut owned = self.inventory.owned.lock().unwrap();
                    owned.cancelled = true;
                    let paths = owned.take_paths();
                    if !paths.is_empty() {
                        owned.schedule(&runtime, delete_objects(paths));
                    }
                }
            }
        }
        let mut guard = OnCancel {
            inventory: self,
            runtime: Some(tokio::runtime::Handle::current()),
        };
        let result = write.await;
        if result.is_ok() {
            self.handoff_fragment_objects();
        } else {
            self.delete_all().await;
        }
        guard.runtime.take();
        result
    }

    /// Delete recorded private objects. A failed delete is logged so ordinary
    /// garbage collection can retry where the storage location supports it.
    pub async fn delete_all(&self) {
        {
            let mut owned = self.owned.lock().unwrap();
            let paths = owned.take_paths();
            if !paths.is_empty() {
                owned.schedule(&tokio::runtime::Handle::current(), delete_objects(paths));
            }
        }
        self.wait_for_cleanup().await;
    }

    /// Wait for the cancelled attempt's in-flight publications and deletes,
    /// without resuming its source or starting a commit.
    pub async fn wait_for_cleanup(&self) {
        let cleanup = self.owned.lock().unwrap().cleanup.clone();
        futures::future::join_all(cleanup).await;
    }

    /// Local renames and remote PUTs may still land after shutdown has been
    /// polled. Quiesce that one publication before deleting its private path.
    pub(crate) async fn finish_object<T: Send + 'static>(
        &self,
        store: &ObjectStore,
        path: Path,
        finish: impl Future<Output = Result<T>> + Send + 'static,
    ) -> Result<T> {
        if self.owned.lock().unwrap().cancelled {
            return Err(Error::io(
                "Write cancelled before finishing its private object",
            ));
        }
        struct PendingFinish<T: Send + 'static> {
            write: Option<BoxFuture<'static, Result<T>>>,
            path: Path,
            store: ObjectStore,
            runtime: tokio::runtime::Handle,
            inventory: StagedWriteInventory,
        }
        impl<T: Send + 'static> Drop for PendingFinish<T> {
            fn drop(&mut self) {
                if let Some(write) = self.write.take() {
                    let path = self.path.clone();
                    let store = self.store.clone();
                    self.inventory
                        .owned
                        .lock()
                        .unwrap()
                        .schedule(&self.runtime, async move {
                            let _ = write.await;
                            delete_objects(vec![(store, path)]).await;
                        });
                }
            }
        }
        let mut pending = PendingFinish {
            write: Some(finish.boxed()),
            path,
            store: store.clone(),
            runtime: tokio::runtime::Handle::current(),
            inventory: self.clone(),
        };
        let result = pending.write.as_mut().unwrap().await;
        pending.write.take();
        let cancelled = self.owned.lock().unwrap().cancelled;
        if cancelled {
            delete_objects(vec![(store.clone(), pending.path.clone())]).await;
        }
        result
    }
}

async fn delete_objects(paths: Vec<(ObjectStore, Path)>) {
    let parallelism = paths
        .iter()
        .map(|(store, _)| store.io_parallelism())
        .min()
        .unwrap_or(1)
        .max(1);
    futures::stream::iter(paths)
        .for_each_concurrent(parallelism, |(store, path)| async move {
            match store.delete(&path).await {
                Ok(()) | Err(Error::NotFound { .. }) => {}
                Err(error) => log::warn!("Failed to clean up private object '{path}': {error}"),
            }
        })
        .await;
}
