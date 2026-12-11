// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, Mutex};

use lance_core::error::CloneableError;
use lance_core::{Error, Result};
use lance_io::object_store::ObjectStore;
use lance_table::format::{IndexMetadata, Manifest};
use lance_table::io::commit::{ManifestLocation, PrefetchedManifestTail};
use object_store::path::Path;
use tokio::sync::OnceCell;

#[derive(Eq, Hash, PartialEq)]
struct ManifestLoadKey {
    store: usize,
    uri: String,
    path: Path,
    version: u64,
    size: Option<u64>,
    e_tag: Option<String>,
    prefetched_expected_size: Option<Option<u64>>,
}

#[derive(Clone)]
pub(crate) struct LoadedManifest {
    pub(crate) location: ManifestLocation,
    pub(crate) manifest: Arc<Manifest>,
    pub(crate) indices: Option<Arc<Vec<IndexMetadata>>>,
}

type Load = OnceCell<std::result::Result<LoadedManifest, CloneableError>>;

#[derive(Default)]
struct ActiveLoad {
    cell: Arc<Load>,
    callers: usize,
}

#[derive(Clone, Default)]
pub(crate) struct ManifestLoads(Arc<Mutex<HashMap<Arc<ManifestLoadKey>, ActiveLoad>>>);

struct PendingLoad<'a> {
    loads: &'a ManifestLoads,
    key: Arc<ManifestLoadKey>,
    cell: Arc<Load>,
}

impl Drop for PendingLoad<'_> {
    fn drop(&mut self) {
        let Ok(mut loads) = self.loads.0.lock() else {
            return;
        };
        if let Some(load) = loads.get_mut(&self.key) {
            load.callers -= 1;
            if load.callers == 0 {
                loads.remove(&self.key);
            }
        }
    }
}

impl ManifestLoads {
    pub(crate) async fn load<Fut: Future<Output = Result<LoadedManifest>>>(
        &self,
        store: &ObjectStore,
        location: &ManifestLocation,
        uri: &str,
        tail: Option<&PrefetchedManifestTail>,
        loader: impl FnOnce() -> Fut,
    ) -> Result<LoadedManifest> {
        let key = Arc::new(ManifestLoadKey {
            // The borrowed store remains alive for the lifetime of each caller.
            store: std::ptr::from_ref(store).addr(),
            uri: uri.to_owned(),
            path: location.path.clone(),
            version: location.version,
            size: location.size,
            e_tag: location.e_tag.clone(),
            prefetched_expected_size: tail.map(|tail| tail.expected_size),
        });
        let cell = {
            let mut loads = self
                .0
                .lock()
                .map_err(|_| Error::internal("Manifest load table lock poisoned".to_owned()))?;
            let load = loads.entry(key.clone()).or_default();
            load.callers += 1;
            load.cell.clone()
        };
        let pending = PendingLoad {
            loads: self,
            key,
            cell,
        };
        // OnceCell lets a waiter take over if the initializing caller is
        // cancelled. A completed error is shared with the current waiters.
        let mut original_error = None;
        let original_error_slot = &mut original_error;
        let result = pending
            .cell
            .get_or_init(|| async move {
                match loader().await {
                    Ok(manifest) => Ok(manifest),
                    Err(error) => {
                        let error = CloneableError(error);
                        let shared_error = error.clone();
                        *original_error_slot = Some(error.0);
                        Err(shared_error)
                    }
                }
            })
            .await;
        match result {
            Ok(manifest) => Ok(manifest.clone()),
            Err(error) => Err(original_error.unwrap_or_else(|| error.clone().0)),
        }
    }
}
