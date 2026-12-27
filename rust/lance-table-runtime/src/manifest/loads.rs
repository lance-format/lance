// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, Mutex};

use lance_core::{Error, Result};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_table::format::{IndexMetadata, Manifest};
use lance_table::io::commit::{ManifestLocation, PrefetchedManifestTail};
use tokio::sync::OnceCell;

#[derive(Eq, Hash, PartialEq)]
struct ManifestLoadKey {
    store: usize,
    uri: String,
    path: Path,
    version: u64,
    size: Option<u64>,
    e_tag: Option<String>,
    identity: Option<String>,
    prefetched_expected_size: Option<Option<u64>>,
}

#[derive(Clone)]
pub struct LoadedManifest {
    pub location: ManifestLocation,
    pub manifest: Arc<Manifest>,
    pub indices: Option<Arc<Vec<IndexMetadata>>>,
}

type Load = OnceCell<LoadedManifest>;

#[derive(Default)]
struct ActiveLoad {
    cell: Arc<Load>,
    callers: usize,
}

#[derive(Clone, Default)]
pub struct ManifestLoads(Arc<Mutex<HashMap<Arc<ManifestLoadKey>, ActiveLoad>>>);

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
    pub async fn load<Fut: Future<Output = Result<LoadedManifest>>>(
        &self,
        store: &Storage,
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
            identity: location.identity.clone(),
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
        // A failure or cancellation leaves the cell empty so a waiter can retry
        // and receive its own error with the original variant.
        pending.cell.get_or_try_init(loader).await.cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::{pending, ready};
    use std::pin::pin;

    use futures::poll;
    use lance_table::io::commit::ManifestNamingScheme;
    use tokio::sync::oneshot;

    fn fixture() -> LoadedManifest {
        LoadedManifest {
            location: ManifestLocation {
                path: Path::from("test.manifest"),
                size: Some(64),
                version: 1,
                naming_scheme: ManifestNamingScheme::V2,
                e_tag: Some("generation-1".into()),
                identity: None,
                last_modified: None,
            },
            manifest: Arc::new(Manifest::new(
                lance_core::datatypes::Schema::default(),
                Arc::new(Vec::new()),
                Default::default(),
                HashMap::new(),
            )),
            indices: None,
        }
    }

    #[tokio::test]
    async fn concurrent_callers_share_success_until_last_caller_leaves() {
        let loads = ManifestLoads::default();
        let uri = "memory://";
        let (store, _) = Storage::from_uri(uri).await.unwrap();
        let fixture = fixture();
        let location = &fixture.location;
        let (send, receive) = oneshot::channel();
        let mut first = pin!(loads.load(&store, location, uri, None, || async {
            receive.await.unwrap();
            Ok(fixture.clone())
        }));
        assert!(poll!(&mut first).is_pending());
        let mut second = pin!(loads.load(&store, location, uri, None, || async {
            panic!("the first caller should load the manifest");
        }));
        assert!(poll!(&mut second).is_pending());

        send.send(()).unwrap();
        let first = first.await.unwrap();
        assert_eq!(loads.0.lock().unwrap().len(), 1);
        let second = second.await.unwrap();
        assert!(Arc::ptr_eq(&first.manifest, &second.manifest));
        assert!(loads.0.lock().unwrap().is_empty());

        let later = loads
            .load(&store, location, uri, None, || {
                let mut next = fixture.clone();
                next.manifest = Arc::new(fixture.manifest.as_ref().clone());
                ready(Ok(next))
            })
            .await
            .unwrap();
        assert!(!Arc::ptr_eq(&first.manifest, &later.manifest));
        assert!(loads.0.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn unresolved_generation_opens_from_storage() {
        let session = crate::TableSession::default();
        let uri = "memory://";
        let (store, _) = Storage::from_uri(uri).await.unwrap();
        let mut fixture = fixture();
        fixture.location.e_tag = None;
        fixture.location.size = None;
        fixture.location.naming_scheme = ManifestNamingScheme::V1;
        let location = &fixture.location;
        let (send, receive) = oneshot::channel();
        let mut first = pin!(
            session
                .manifest_loads
                .load(&store, location, uri, None, || async {
                    receive.await.unwrap();
                    Ok(fixture.clone())
                })
        );
        let mut waiter = pin!(
            session
                .manifest_loads
                .load(&store, location, uri, None, pending)
        );
        assert!(poll!(&mut first).is_pending());
        assert!(poll!(&mut waiter).is_pending());
        send.send(()).unwrap();
        first.await.unwrap();

        // Storage has no object at this path, even though a previous caller's
        // result is still in the load table.
        let storage = crate::TableStorage::simple(store.clone(), Path::from(""), uri)
            .with_store_registry(session.store_registry())
            .with_metadata_cache(Arc::new(session.metadata_cache().for_dataset(uri)));
        let error = crate::Table::get_manifest(&storage, location, &session)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::DatasetNotFound { .. }), "{error}");
        waiter.await.unwrap();
    }

    #[tokio::test]
    async fn waiter_takes_over_cancelled_load() {
        let loads = ManifestLoads::default();
        let uri = "memory://";
        let (store, _) = Storage::from_uri(uri).await.unwrap();
        let fixture = fixture();
        let location = &fixture.location;
        let mut first = Box::pin(loads.load(&store, location, uri, None, pending));
        assert!(poll!(&mut first).is_pending());
        let mut second =
            pin!(loads.load(&store, location, uri, None, || ready(Ok(fixture.clone()))));
        assert!(poll!(&mut second).is_pending());

        drop(first);
        let loaded = second.await.unwrap();
        assert!(Arc::ptr_eq(&loaded.manifest, &fixture.manifest));
        assert!(loads.0.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn each_failed_caller_gets_its_own_error_variant() {
        let loads = ManifestLoads::default();
        let uri = "memory://";
        let (store, _) = Storage::from_uri(uri).await.unwrap();
        let fixture = fixture();
        let location = &fixture.location;
        let (send, receive) = oneshot::channel();
        let mut first = pin!(loads.load(&store, location, uri, None, || async {
            receive.await.unwrap();
            Err(Error::internal("first caller failed".to_owned()))
        }));
        assert!(poll!(&mut first).is_pending());
        let mut second = pin!(loads.load(&store, location, uri, None, || {
            ready(Err(Error::not_found("second caller failed")))
        }));
        assert!(poll!(&mut second).is_pending());

        send.send(()).unwrap();
        let Err(first) = first.await else {
            panic!("expected first error")
        };
        assert!(matches!(first, Error::Internal { .. }));
        assert!(first.to_string().contains("first caller failed"));
        let Err(second) = second.await else {
            panic!("expected second error")
        };
        assert!(matches!(second, Error::NotFound { .. }));
        assert!(second.to_string().contains("second caller failed"));
        assert!(loads.0.lock().unwrap().is_empty());
    }
}
