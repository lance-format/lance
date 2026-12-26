// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::HashMap,
    sync::{Arc, LazyLock, Mutex},
};

use crate::storage::Path;
use crate::storage::{
    StorageParams, StorageProvider,
    providers::{BackendConfig, memory::MemoryStoreProvider},
};
use lance_core::error::Result;
use object_store::memory::InMemory;
use url::Url;

/// Process-global pool of in-memory backends keyed by URL authority.
///
/// Different authorities map to different backends (act as "buckets"); same
/// authority across any caller in the process resolves to the same `Arc<InMemory>`.
/// The pool grows for the lifetime of the process — entries are never evicted.
static SHARED_BACKENDS: LazyLock<Mutex<HashMap<String, Arc<InMemory>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn shared_backend_for(url: &Url) -> Arc<InMemory> {
    SHARED_BACKENDS
        .lock()
        .expect("SHARED_BACKENDS mutex poisoned")
        .entry(url.authority().to_string())
        .or_insert_with(|| Arc::new(InMemory::new()))
        .clone()
}

/// Like [`MemoryStoreProvider`], but every caller resolving a `shared-memory://<authority>/...`
/// URL with the same `<authority>` sees the same backing bytes — across `StorageRegistry`
/// instances, threads, and unrelated components in the same process.
///
/// Intended for tests and harnesses that need multiple actors to coordinate through a
/// common in-memory object store (e.g. a writer and an independent reader, multi-pod
/// fence simulations). Choose distinct authorities for isolation
/// (`shared-memory://test-a` vs `shared-memory://test-b`).
///
/// Unlike `memory://` — which mints a fresh `InMemory` per `new_backend` call — this
/// provider is opt-in precisely so existing tests relying on per-call isolation are
/// unaffected.
#[derive(Default, Debug)]
pub struct SharedMemoryStoreProvider {
    inner: MemoryStoreProvider,
}

#[lance_derive::async_trait]
impl StorageProvider for SharedMemoryStoreProvider {
    fn builtin_physical_provider_token(&self) -> Option<super::BuiltinPhysicalProviderToken> {
        Some(super::BuiltinPhysicalProviderToken::shared_memory())
    }

    async fn new_backend(&self, base_path: Url, params: &StorageParams) -> Result<BackendConfig> {
        let mut config = self.inner.new_backend_with_in_memory(
            &base_path,
            params,
            shared_backend_for(&base_path),
        )?;
        config.scheme = String::from("shared-memory");
        config.store_prefix = Some(self.calculate_storage_prefix(&base_path, None)?);
        config.physical_store_id = Some(
            crate::storage::physical_id::shared_memory_physical_store_id(base_path.authority()),
        );
        config.physical_store_provenance = Some(super::BuiltinPhysicalProviderKind::SharedMemory);
        Ok(config)
    }

    fn extract_path(&self, url: &Url) -> Result<Path> {
        // The authority is the bucket; the URL path is the object path within it.
        Ok(Path::from(url.path().trim_start_matches('/')))
    }

    fn calculate_storage_prefix(
        &self,
        url: &Url,
        _storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        Ok(format!("shared-memory${}", url.authority()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{BackendWrapper, PutPayload, StorageBackend};
    use crate::storage::{Storage, StorageRegistry};
    use bytes::Bytes;

    async fn store_for(uri: &str) -> (Arc<Storage>, Path) {
        let registry = Arc::new(StorageRegistry::default());
        let (store, path) = Storage::from_uri_and_params(registry, uri, &Default::default())
            .await
            .unwrap();
        (store, path)
    }

    #[tokio::test]
    async fn same_authority_shares_bytes_across_registries() {
        let (writer, _) = store_for("shared-memory://bucket-a/").await;
        writer
            .put_payload(&Path::from("file"), PutPayload::from_static(b"hello"))
            .await
            .unwrap();

        // Build a *separate* registry — no shared state at the registry layer.
        let (reader, _) = store_for("shared-memory://bucket-a/").await;
        let bytes = reader.read_one_all(&Path::from("file")).await.unwrap();
        assert_eq!(bytes, Bytes::from_static(b"hello"));
    }

    #[tokio::test]
    async fn custom_wrapper_does_not_inherit_shared_memory_etag_support() {
        #[derive(Debug)]
        struct IdentityWrapper;
        impl BackendWrapper for IdentityWrapper {
            fn wrap(
                &self,
                _store_prefix: &str,
                original: Arc<dyn StorageBackend>,
            ) -> Arc<dyn StorageBackend> {
                original
            }
        }

        let (store, _) = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
            "shared-memory://wrapped/",
            &StorageParams {
                backend_wrappers: vec![Arc::new(IdentityWrapper)],
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let path = Path::from("tag");
        store.put(&path, b"original").await.unwrap();
        assert!(store.read_for_update(&path).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn different_authorities_are_isolated() {
        let (a, _) = store_for("shared-memory://iso-a/").await;
        let (b, _) = store_for("shared-memory://iso-b/").await;
        a.put_payload(&Path::from("k"), PutPayload::from_static(b"in-a"))
            .await
            .unwrap();
        assert!(b.read_object(&Path::from("k")).await.is_err());
    }

    #[tokio::test]
    async fn extract_path_strips_authority() {
        let provider = SharedMemoryStoreProvider::default();
        let url = Url::parse("shared-memory://bucket/foo/bar").unwrap();
        assert_eq!(provider.extract_path(&url).unwrap(), Path::from("foo/bar"));
    }

    #[tokio::test]
    async fn from_uri_and_params_resolves_path_correctly() {
        let (store, path) = store_for("shared-memory://path-test/sub/dir/obj").await;
        assert_eq!(path, Path::from("sub/dir/obj"));
        store
            .put_payload(&path, PutPayload::from_static(b"payload"))
            .await
            .unwrap();

        let (peer, peer_path) = store_for("shared-memory://path-test/sub/dir/obj").await;
        let bytes = peer.read_one_all(&peer_path).await.unwrap();
        assert_eq!(bytes, Bytes::from_static(b"payload"));
    }

    #[test]
    fn calculate_prefix_is_per_authority() {
        let provider = SharedMemoryStoreProvider::default();
        let a = provider
            .calculate_storage_prefix(&Url::parse("shared-memory://x/p").unwrap(), None)
            .unwrap();
        let b = provider
            .calculate_storage_prefix(&Url::parse("shared-memory://y/p").unwrap(), None)
            .unwrap();
        assert_ne!(a, b);
        assert_eq!(a, "shared-memory$x");
    }

    #[tokio::test]
    async fn test_shared_memory_new_backend_shares_state() {
        let provider = SharedMemoryStoreProvider::default();
        let params = StorageParams::default();
        let url = Url::parse("shared-memory://backend-shared-test/").unwrap();
        let writer = provider.new_backend(url.clone(), &params).await.unwrap();
        let reader = provider.new_backend(url, &params).await.unwrap();
        assert_eq!(writer.scheme, "shared-memory");
        assert!(writer.prefers_lite_scheduler);

        let key = crate::storage::Path::from("obj");
        writer
            .backend
            .put(&key, crate::storage::PutPayload::from_static(b"shared"))
            .await
            .unwrap();
        let bytes = reader
            .backend
            .get(&key)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(bytes.as_ref(), b"shared");
    }
}
