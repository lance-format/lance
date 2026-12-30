// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, sync::Arc};

use crate::storage::Path;
use crate::storage::{
    DEFAULT_CLOUD_IO_PARALLELISM, DEFAULT_LOCAL_BLOCK_SIZE, MutationBackend, StorageParams,
    StorageProvider,
    providers::{BackendConfig, LocalIo},
};
use lance_core::error::Result;
use object_store::memory::InMemory;
use url::Url;

/// Provides a fresh in-memory object store for each call to `new_backend`.
#[derive(Default, Debug)]
pub struct MemoryStoreProvider;

impl MemoryStoreProvider {
    pub(super) fn default_backend() -> BackendConfig {
        let mut config = BackendConfig::new(
            crate::storage::backend::object_store::from_object_store(Arc::new(InMemory::new())),
            "memory",
        );
        config.store_prefix = Some("memory".to_owned());
        config.block_size = DEFAULT_LOCAL_BLOCK_SIZE;
        config.io_parallelism = DEFAULT_CLOUD_IO_PARALLELISM;
        config.list_is_lexically_ordered = true;
        config.local_io = LocalIo::Backend;
        config.is_local = false;
        config.is_remote = false;
        config.prefers_lite_scheduler = true;
        config.mutation_backend = Some(MutationBackend::Memory);
        config.physical_store_id = Some(crate::storage::physical_id::memory_physical_store_id());
        config.physical_store_provenance = Some(super::BuiltinPhysicalProviderKind::Memory);
        config
    }

    pub(super) fn new_backend_with_in_memory(
        &self,
        base_path: &Url,
        params: &StorageParams,
        backend: Arc<InMemory>,
    ) -> Result<BackendConfig> {
        let block_size = params.block_size.unwrap_or(DEFAULT_LOCAL_BLOCK_SIZE);
        let mut config = BackendConfig::new(
            crate::storage::backend::object_store::from_object_store(backend),
            "memory",
        );
        config.store_prefix =
            Some(self.calculate_storage_prefix(base_path, params.storage_options())?);
        config.block_size = block_size;
        config.has_explicit_block_size = params.block_size.is_some();
        config.io_parallelism = DEFAULT_CLOUD_IO_PARALLELISM;
        config.list_is_lexically_ordered = true;
        config.local_io = LocalIo::Backend;
        config.is_local = false;
        config.is_remote = false;
        config.prefers_lite_scheduler = true;
        config.mutation_backend = Some(MutationBackend::Memory);
        config.physical_store_id = Some(crate::storage::physical_id::memory_physical_store_id());
        config.physical_store_provenance = Some(super::BuiltinPhysicalProviderKind::Memory);
        Ok(config)
    }
}

#[lance_derive::async_trait]
impl StorageProvider for MemoryStoreProvider {
    fn builtin_physical_provider_token(&self) -> Option<super::BuiltinPhysicalProviderToken> {
        Some(super::BuiltinPhysicalProviderToken::memory())
    }

    async fn new_backend(&self, base_path: Url, params: &StorageParams) -> Result<BackendConfig> {
        self.new_backend_with_in_memory(&base_path, params, Arc::new(InMemory::new()))
    }

    fn extract_path(&self, url: &Url) -> Result<Path> {
        let mut output = String::new();
        if let Some(domain) = url.domain() {
            output.push_str(domain);
        }
        output.push_str(url.path());
        // The in-memory store uses the Path directly as a key with no HTTP layer,
        // so there is no re-encoding step and thus no double-encoding to avoid.
        // Path::from also tolerates the empty segments that local temp paths embed.
        Ok(Path::from(output))
    }

    fn calculate_storage_prefix(
        &self,
        _url: &Url,
        _storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        Ok("memory".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_store_path() {
        let provider = MemoryStoreProvider;

        let url = Url::parse("memory://path/to/file").unwrap();
        let path = provider.extract_path(&url).unwrap();
        let expected_path = Path::from("path/to/file");
        assert_eq!(path, expected_path);
    }

    #[test]
    fn test_calculate_storage_prefix() {
        let provider = MemoryStoreProvider;
        assert_eq!(
            "memory",
            provider
                .calculate_storage_prefix(&Url::parse("memory://etc").unwrap(), None)
                .unwrap()
        );
    }

    #[tokio::test]
    async fn test_memory_new_backend_round_trip() {
        let provider = MemoryStoreProvider;
        let config = provider
            .new_backend(
                Url::parse("memory://bucket/path").unwrap(),
                &StorageParams::default(),
            )
            .await
            .unwrap();
        assert_eq!(config.scheme, "memory");
        assert!(!config.is_local);
        assert!(!config.is_remote);
        assert!(config.prefers_lite_scheduler);
        assert!(config.list_is_lexically_ordered);
        let path = crate::storage::Path::from("k");
        config
            .backend
            .put(&path, crate::storage::PutPayload::from_static(b"v"))
            .await
            .unwrap();
        let bytes = config
            .backend
            .get(&path)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(bytes.as_ref(), b"v");
    }
}
