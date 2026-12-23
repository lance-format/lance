// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, sync::Arc};

use crate::object_store::{
    DEFAULT_CLOUD_IO_PARALLELISM, DEFAULT_LOCAL_BLOCK_SIZE, DEFAULT_MAX_IOP_SIZE, MutationBackend,
    ObjectStore, ObjectStoreParams, ObjectStoreProvider, StorageOptions,
    providers::{BackendConfig, LocalIo},
};
use lance_core::error::Result;
use object_store::{memory::InMemory, path::Path};
use url::Url;

/// Provides a fresh in-memory object store for each call to `new_store`.
#[derive(Default, Debug)]
pub struct MemoryStoreProvider;

impl MemoryStoreProvider {
    pub(super) fn new_store_with_backend(
        &self,
        base_path: &Url,
        params: &ObjectStoreParams,
        backend: Arc<InMemory>,
    ) -> Result<ObjectStore> {
        let block_size = params.block_size.unwrap_or(DEFAULT_LOCAL_BLOCK_SIZE);
        let storage_options = StorageOptions(params.storage_options().cloned().unwrap_or_default());
        let download_retry_count = storage_options.download_retry_count();
        let inner: Arc<dyn object_store::ObjectStore> = backend;
        Ok(ObjectStore {
            mutation_backend: Some((MutationBackend::Memory, Arc::downgrade(&inner))),
            opendal_path_encoding: None,
            inner,
            external_blob_inner: None,
            _external_blob_origin: None,
            local_dir_operations: None,
            directory_store: None,
            local_fsync: false,
            scheme: String::from("memory"),
            block_size,
            has_explicit_block_size: params.block_size.is_some(),
            max_iop_size: *DEFAULT_MAX_IOP_SIZE,
            use_constant_size_upload_parts: false,
            list_is_lexically_ordered: true,
            io_parallelism: params.resolved_io_parallelism(DEFAULT_CLOUD_IO_PARALLELISM)?,
            download_retry_count,
            scheduler_error_mode: Default::default(),
            io_tracker: Default::default(),
            store_prefix: self
                .calculate_object_store_prefix(base_path, params.storage_options())?,
            // Listed in full: the store is already in memory, so a page costs no less than
            // the directory does.
            paginated_lister: None,
            native_s3_lister_backend: None,
            builtin_physical_store: None,
            commit_handler_type: None,
        })
    }

    pub(super) fn new_backend_with_in_memory(
        &self,
        base_path: &Url,
        params: &ObjectStoreParams,
        backend: Arc<InMemory>,
    ) -> Result<BackendConfig> {
        let block_size = params.block_size.unwrap_or(DEFAULT_LOCAL_BLOCK_SIZE);
        let mut config = BackendConfig::new(
            crate::storage::backend::object_store::from_object_store(backend),
            "memory",
        );
        config.store_prefix =
            Some(self.calculate_object_store_prefix(base_path, params.storage_options())?);
        config.block_size = block_size;
        config.has_explicit_block_size = params.block_size.is_some();
        config.io_parallelism = DEFAULT_CLOUD_IO_PARALLELISM;
        config.list_is_lexically_ordered = true;
        config.local_io = LocalIo::Backend;
        config.is_local = false;
        config.is_remote = false;
        config.prefers_lite_scheduler = true;
        config.mutation_backend = Some(MutationBackend::Memory);
        Ok(config)
    }
}

#[lance_derive::async_trait]
impl ObjectStoreProvider for MemoryStoreProvider {
    async fn new_store(&self, base_path: Url, params: &ObjectStoreParams) -> Result<ObjectStore> {
        self.new_store_with_backend(&base_path, params, Arc::new(InMemory::new()))
    }

    async fn new_backend(
        &self,
        base_path: Url,
        params: &ObjectStoreParams,
    ) -> Result<BackendConfig> {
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

    fn calculate_object_store_prefix(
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
    fn test_calculate_object_store_prefix() {
        let provider = MemoryStoreProvider;
        assert_eq!(
            "memory",
            provider
                .calculate_object_store_prefix(&Url::parse("memory://etc").unwrap(), None)
                .unwrap()
        );
    }

    #[tokio::test]
    async fn test_memory_new_backend_round_trip() {
        let provider = MemoryStoreProvider;
        let config = provider
            .new_backend(
                Url::parse("memory://bucket/path").unwrap(),
                &ObjectStoreParams::default(),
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
