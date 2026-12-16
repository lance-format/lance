// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use lance_core::utils::testing::{ProxyObjectStore, ProxyObjectStorePolicy};
use lance_io::object_store::{ObjectStoreProvider, WrappingObjectStore};
use lance_namespace::models::GetTableStatsRequest;

#[derive(Debug)]
struct CountingDataFileReads(Arc<Mutex<ProxyObjectStorePolicy>>);

#[async_trait]
impl ObjectStoreProvider for CountingDataFileReads {
    async fn new_store(&self, base_path: Url, params: &ObjectStoreParams) -> Result<ObjectStore> {
        let mut store = FileStoreProvider.new_store(base_path, params).await?;
        store.apply_wrapper(self);
        Ok(store)
    }

    fn extract_path(&self, url: &Url) -> Result<Path> {
        FileStoreProvider.extract_path(url)
    }

    fn calculate_object_store_prefix(
        &self,
        url: &Url,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        FileStoreProvider.calculate_object_store_prefix(url, storage_options)
    }
}

impl WrappingObjectStore for CountingDataFileReads {
    fn wrap(&self, _: &str, store: Arc<dyn OSObjectStore>) -> Arc<dyn OSObjectStore> {
        Arc::new(ProxyObjectStore::new(store, self.0.clone()))
    }

    fn wrap_paginated(
        &self,
        _: &str,
        lister: Arc<dyn object_store::list::PaginatedListStore>,
    ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
        Some(lister)
    }
}

pub(super) async fn assert_manifest_file_sizes(unknown_sizes: usize) {
    let (writer, temp_dir) = create_test_namespace().await;
    create_scalar_table(&writer, "items").await;
    let mut dataset = open_dataset(&writer, "items").await;
    append_scalar_version(&mut dataset, 100).await;
    let mut manifest = dataset.manifest().clone();
    assert_eq!(manifest.fragments.len(), 2);
    assert!(manifest.fragments.iter().all(|fragment| {
        fragment.files.len() == 1 && fragment.files[0].file_size_bytes.get().is_some()
    }));
    let expected_bytes: u64 = std::fs::read_dir(temp_dir.join("items.lance/data"))
        .unwrap()
        .map(|entry| entry.unwrap().metadata().unwrap().len())
        .sum();
    if unknown_sizes > 0 {
        Arc::make_mut(&mut manifest.fragments)[0].files[0].file_size_bytes = Default::default();
        let store = dataset.object_store(None).await.unwrap();
        lance_table::io::commit::write_manifest_file_to_path(
            &store,
            &mut manifest,
            None,
            &dataset.manifest_location().path,
            None,
        )
        .await
        .unwrap();
    }

    let data_file_reads = Arc::new(AtomicUsize::new(0));
    let count = data_file_reads.clone();
    let mut policy = ProxyObjectStorePolicy::new();
    policy.set_before_policy(
        "data file reads",
        Arc::new(move |method: &str, path: &Path| {
            if matches!(method, "get_opts" | "get_ranges")
                && path.as_ref().contains("/items.lance/data/")
                && path.extension() == Some("lance")
            {
                count.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        }),
    );
    let registry = Arc::new(ObjectStoreRegistry::default());
    registry.insert(
        "file",
        Arc::new(CountingDataFileReads(Arc::new(Mutex::new(policy)))),
    );
    let reader = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .session(Arc::new(Session::new(0, 0, registry)))
        .build()
        .await
        .unwrap();
    let mut request = GetTableStatsRequest::new();
    request.id = Some(vec!["items".to_string()]);
    data_file_reads.store(0, Ordering::Relaxed);
    let response = reader.get_table_stats(request).await.unwrap();
    assert_eq!(
        data_file_reads.load(Ordering::Relaxed),
        unknown_sizes,
        "data-file HEAD and GET count"
    );
    assert_eq!(response.total_bytes, expected_bytes as i64);
    assert_eq!(response.num_rows, 5);
    assert_eq!(response.fragment_stats.num_fragments, 2);
    assert_eq!(response.fragment_stats.num_small_fragments, 2);
}
