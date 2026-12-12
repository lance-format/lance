// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, sync::Arc};

use crate::object_store::{
    DEFAULT_CLOUD_IO_PARALLELISM, DEFAULT_LOCAL_BLOCK_SIZE, DEFAULT_MAX_IOP_SIZE, MutationBackend,
    ObjectStore, ObjectStoreParams, ObjectStoreProvider, StorageOptions,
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
            table_scope: None,
            cache_binding: None,
            unbound_route: None,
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
            commit_handler_type: None,
        })
    }
}

#[lance_derive::async_trait]
impl ObjectStoreProvider for MemoryStoreProvider {
    fn empty_options_are_default(&self) -> bool {
        // An accessor can carry only a base grant's origin. A cache miss
        // here would allocate a different set of files for a fresh reader.
        true
    }

    async fn new_store(&self, base_path: Url, params: &ObjectStoreParams) -> Result<ObjectStore> {
        let mut store =
            self.new_store_with_backend(&base_path, params, Arc::new(InMemory::new()))?;
        // Each allocation owns a different set of objects, even if its URI
        // and all non-credential options match a previous allocation.
        store.cache_binding = Some(uuid::Uuid::new_v4());
        Ok(store)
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
}
