// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use futures::{StreamExt, TryStreamExt, stream, stream::BoxStream};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore as OSObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    RenameOptions,
};
use tokio::sync::RwLock;

use crate::storage::StorageOptionsAccessor;
use crate::storage::opendal_store::OpendalStore;
use lance_core::Result;

type NormalizeConfigFn = fn(&HashMap<String, String>) -> Result<HashMap<String, String>>;
type BuildStoreFn = fn(HashMap<String, String>) -> Result<OpendalStore>;

#[derive(Debug, Clone)]
struct CachedOpenDalStore {
    config: HashMap<String, String>,
    store: Arc<OpendalStore>,
}

#[derive(Clone)]
pub(in crate::storage) struct DynamicOpenDalStore {
    name: Arc<str>,
    base_options: Arc<HashMap<String, String>>,
    accessor: Arc<StorageOptionsAccessor>,
    normalize_config: NormalizeConfigFn,
    build_store: BuildStoreFn,
    protected_keys: Vec<&'static str>,
    fallback_option: Option<(&'static [&'static str], String)>,
    cache: Arc<RwLock<Option<CachedOpenDalStore>>>,
}

impl fmt::Debug for DynamicOpenDalStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamicOpenDalStore")
            .field("name", &self.name)
            .field("accessor", &self.accessor)
            .finish()
    }
}

impl DynamicOpenDalStore {
    pub(in crate::storage) fn new(
        name: impl Into<Arc<str>>,
        base_options: HashMap<String, String>,
        accessor: Arc<StorageOptionsAccessor>,
        normalize_config: NormalizeConfigFn,
        build_store: BuildStoreFn,
    ) -> Self {
        Self {
            name: name.into(),
            base_options: Arc::new(base_options),
            accessor,
            normalize_config,
            build_store,
            protected_keys: Vec::new(),
            fallback_option: None,
            cache: Arc::new(RwLock::new(None)),
        }
    }

    pub(in crate::storage) fn with_protected_keys(
        mut self,
        keys: impl IntoIterator<Item = &'static str>,
    ) -> Self {
        self.protected_keys = keys.into_iter().collect();
        self
    }

    /// Set `spellings[0]` to `value` after merging when no option uses any of
    /// `spellings`, in any case. The value then never outranks an option the
    /// provider returns under another spelling.
    pub(in crate::storage) fn with_fallback_option(
        mut self,
        spellings: &'static [&'static str],
        value: Option<String>,
    ) -> Self {
        self.fallback_option = value.map(|value| (spellings, value));
        self
    }

    fn merge_options(
        &self,
        mut dynamic_options: HashMap<String, String>,
    ) -> HashMap<String, String> {
        for key in &self.protected_keys {
            dynamic_options.remove(*key);
        }
        let mut merged = self.base_options.as_ref().clone();
        merged.extend(dynamic_options);
        if let Some((spellings, value)) = &self.fallback_option
            && !merged.keys().any(|key| {
                spellings
                    .iter()
                    .any(|spelling| key.eq_ignore_ascii_case(spelling))
            })
        {
            merged.insert(spellings[0].to_string(), value.clone());
        }
        merged
    }

    pub(in crate::storage) async fn current_store(&self) -> Result<Arc<OpendalStore>> {
        let merged_options = self.merge_options(self.accessor.get_storage_options().await?.0);
        let config = (self.normalize_config)(&merged_options)?;

        // Cache reuse depends on exact normalized config equality. Providers
        // should return stable, canonicalized values for semantically identical
        // configurations to avoid unnecessary store rebuilds.
        {
            let cache = self.cache.read().await;
            if let Some(cached) = cache.as_ref()
                && cached.config == config
            {
                return Ok(cached.store.clone());
            }
        }

        let store = Arc::new((self.build_store)(config.clone())?);
        let mut cache = self.cache.write().await;
        if let Some(cached) = cache.as_ref()
            && cached.config == config
        {
            return Ok(cached.store.clone());
        }

        *cache = Some(CachedOpenDalStore {
            config,
            store: store.clone(),
        });
        Ok(store)
    }

    fn list_files(
        &self,
        prefix: Option<&Path>,
        offset: Option<&Path>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let prefix = prefix.cloned();
        let offset = offset.cloned();
        let this = self.clone();
        stream::once(async move {
            this.current_store()
                .await
                .map_err(|e| this.map_store_error(e))
        })
        .map_ok(move |store| match offset.as_ref() {
            Some(offset) => store.list_with_offset(prefix.as_ref(), offset),
            None => store.list(prefix.as_ref()),
        })
        .try_flatten()
        .boxed()
    }

    fn map_store_error(&self, error: lance_core::Error) -> object_store::Error {
        object_store::Error::Generic {
            store: "DynamicOpenDalStore",
            source: Box::new(error),
        }
    }
}

impl fmt::Display for DynamicOpenDalStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DynamicOpenDalStore({})", self.name)
    }
}

#[lance_derive::async_trait]
impl super::backend::object_store::Bridge for DynamicOpenDalStore {
    async fn delete_marker(&self, location: &Path) -> object_store::Result<()> {
        self.current_store()
            .await
            .map_err(|e| self.map_store_error(e))?
            .delete_marker(location)
            .await
    }
    async fn read_bound(
        &self,
        location: &Path,
        options: GetOptions,
        snapshot: bool,
    ) -> object_store::Result<(GetResult, bool, bool)> {
        self.current_store()
            .await
            .map_err(|e| self.map_store_error(e))?
            .read_bound(location, options, snapshot)
            .await
    }
}

#[lance_derive::async_trait]
impl OSObjectStore for DynamicOpenDalStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.current_store()
            .await
            .map_err(|e| self.map_store_error(e))?
            .put_opts(location, payload, opts)
            .await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.current_store()
            .await
            .map_err(|e| self.map_store_error(e))?
            .put_multipart_opts(location, opts)
            .await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.current_store()
            .await
            .map_err(|e| self.map_store_error(e))?
            .get_opts(location, options)
            .await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.current_store()
            .await
            .map_err(|e| self.map_store_error(e))?
            .get_ranges(location, ranges)
            .await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        let this = self.clone();

        stream::once(async move {
            let store = this
                .current_store()
                .await
                .map_err(|e| this.map_store_error(e))?;
            Ok::<_, object_store::Error>((store, locations))
        })
        .map_ok(move |(store, locations)| store.delete_stream(locations))
        .try_flatten()
        .boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.list_files(prefix, None)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.list_files(prefix, Some(offset))
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.current_store()
            .await
            .map_err(|e| self.map_store_error(e))?
            .list_with_delimiter(prefix)
            .await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: CopyOptions,
    ) -> object_store::Result<()> {
        self.current_store()
            .await
            .map_err(|e| self.map_store_error(e))?
            .copy_opts(from, to, opts)
            .await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: RenameOptions,
    ) -> object_store::Result<()> {
        self.current_store()
            .await
            .map_err(|e| self.map_store_error(e))?
            .rename_opts(from, to, opts)
            .await
    }
}

#[cfg(test)]
mod tests {
    use mock_instant::thread_local::MockClock;
    use std::collections::HashMap;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::time::Duration;

    use lance_derive::async_trait;
    use object_store::ObjectStoreExt as _;
    use opendal::{Operator, services::Memory};

    use super::*;
    use crate::storage::Storage;
    use crate::storage::providers::opendal::finish_opendal_store;
    use crate::storage::test_utils::StaticMockStorageOptionsProvider;
    use crate::storage::{StorageOptions, StorageOptionsProvider};

    fn build_memory_store(config: HashMap<String, String>) -> Result<OpendalStore> {
        let storage_options = StorageOptions(config);
        let operator = Operator::new(Memory::default()).map_err(|e| {
            lance_core::Error::invalid_input(format!("Failed to create memory operator: {e:?}"))
        })?;
        Ok(finish_opendal_store(
            operator,
            storage_options.client_max_retries(),
        ))
    }

    #[tokio::test]
    async fn test_dynamic_store_caches_by_normalized_config() {
        let accessor = Arc::new(StorageOptionsAccessor::with_provider(Arc::new(
            StaticMockStorageOptionsProvider {
                options: HashMap::from([("token".to_string(), "value".to_string())]),
            },
        )));

        let store = DynamicOpenDalStore::new(
            "memory",
            HashMap::new(),
            accessor,
            |options| Ok(options.clone()),
            build_memory_store,
        );

        let first = store
            .current_store()
            .await
            .expect("first store should build");
        let second = store
            .current_store()
            .await
            .expect("second store should reuse cache");

        assert!(Arc::ptr_eq(&first, &second));
        let dynamic = Arc::new(store);
        let (mut storage, _) = Storage::from_uri("memory://").await.unwrap();
        let storage_mut = Arc::get_mut(&mut storage).unwrap();
        storage_mut.inner = crate::storage::backend::object_store::from_object_store(dynamic);
        first
            .put(
                &Path::from("dataset/file"),
                Bytes::from_static(b"test").into(),
            )
            .await
            .unwrap();
        storage.remove_dir_all("dataset").await.unwrap();
        assert!(matches!(
            first.head(&Path::from("dataset/file")).await,
            Err(object_store::Error::NotFound { .. })
        ));
    }

    #[derive(Debug)]
    struct ChangingRetryConfigProvider {
        fetch_count: AtomicUsize,
    }

    #[async_trait]
    impl StorageOptionsProvider for ChangingRetryConfigProvider {
        async fn fetch_storage_options(&self) -> Result<Option<HashMap<String, String>>> {
            let fetch_count = self.fetch_count.fetch_add(1, Ordering::SeqCst);
            Ok(Some(HashMap::from([
                (
                    "client_max_retries".to_string(),
                    (fetch_count + 1).to_string(),
                ),
                ("expires_at_millis".to_string(), "0".to_string()),
            ])))
        }

        fn provider_id(&self) -> String {
            "ChangingRetryConfigProvider".to_string()
        }
    }

    #[tokio::test]
    async fn test_dynamic_store_rebuilds_when_retry_config_changes() {
        let accessor = Arc::new(StorageOptionsAccessor::with_provider(Arc::new(
            ChangingRetryConfigProvider {
                fetch_count: AtomicUsize::new(0),
            },
        )));
        let store = DynamicOpenDalStore::new(
            "memory",
            HashMap::new(),
            accessor,
            |options| Ok(options.clone()),
            build_memory_store,
        );

        let first = store
            .current_store()
            .await
            .expect("first store should build");
        let second = store
            .current_store()
            .await
            .expect("changed retry config should rebuild store");

        assert!(!Arc::ptr_eq(&first, &second));
    }
    #[test]
    fn test_merge_options_preserves_protected_base_keys() {
        let accessor = Arc::new(StorageOptionsAccessor::with_provider(Arc::new(
            StaticMockStorageOptionsProvider {
                options: HashMap::new(),
            },
        )));
        let store = DynamicOpenDalStore::new(
            "memory",
            HashMap::from([
                ("bucket".to_string(), "url-bucket".to_string()),
                ("root".to_string(), "/".to_string()),
                ("token".to_string(), "base-token".to_string()),
            ]),
            accessor,
            |options| Ok(options.clone()),
            build_memory_store,
        )
        .with_protected_keys(["bucket", "root"]);

        let merged = store.merge_options(HashMap::from([
            ("bucket".to_string(), "provider-bucket".to_string()),
            ("root".to_string(), "/provider-root".to_string()),
            ("token".to_string(), "provider-token".to_string()),
        ]));

        assert_eq!(merged.get("bucket").unwrap(), "url-bucket");
        assert_eq!(merged.get("root").unwrap(), "/");
        assert_eq!(merged.get("token").unwrap(), "provider-token");
    }

    #[derive(Debug, Default)]
    struct InitiallyAbsentProvider {
        calls: AtomicUsize,
        available: AtomicBool,
    }

    #[async_trait]
    impl StorageOptionsProvider for InitiallyAbsentProvider {
        async fn fetch_storage_options(&self) -> Result<Option<HashMap<String, String>>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.available.load(Ordering::SeqCst).then(|| {
                HashMap::from([
                    ("token".into(), "shared".into()),
                    ("base_7.token".into(), "seven".into()),
                ])
            }))
        }

        fn provider_id(&self) -> String {
            "initially-absent".into()
        }
    }

    #[rstest::rstest]
    #[case::default_scope(None, "shared")]
    #[case::numbered_scope(Some(7), "seven")]
    #[tokio::test]
    async fn operations_refresh_scoped_absence_without_repeated_provider_calls(
        #[case] base_id: Option<u32>,
        #[case] expected_token: &str,
    ) {
        MockClock::set_system_time(Duration::from_secs(100_000));
        let provider = Arc::new(InitiallyAbsentProvider::default());
        let parent = Arc::new(StorageOptionsAccessor::with_provider(provider.clone()));
        assert!(parent.get_storage_options().await.unwrap().0.is_empty());
        provider.available.store(true, Ordering::SeqCst);
        MockClock::advance(Duration::from_secs(1));
        MockClock::advance_system_time(Duration::from_secs(1));
        let store = DynamicOpenDalStore::new(
            "memory",
            HashMap::new(),
            parent.scoped_to_base(base_id),
            |options| Ok(options.clone()),
            build_memory_store,
        );
        let path = Path::from("file");
        store
            .put(&path, Bytes::from_static(b"before").into())
            .await
            .unwrap();
        let before = store.current_store().await.unwrap();
        for _ in 0..8 {
            store.head(&path).await.unwrap();
            assert_eq!(
                store.get(&path).await.unwrap().bytes().await.unwrap(),
                Bytes::from_static(b"before")
            );
        }
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        MockClock::advance(Duration::from_secs(59));
        MockClock::advance_system_time(Duration::from_secs(59));
        store
            .put(&path, Bytes::from_static(b"after").into())
            .await
            .unwrap();
        let after = store.current_store().await.unwrap();
        assert!(!Arc::ptr_eq(&before, &after));
        assert_eq!(
            store.cache.read().await.as_ref().unwrap().config["token"],
            expected_token
        );
        for _ in 0..8 {
            store.head(&path).await.unwrap();
            assert_eq!(
                store.get(&path).await.unwrap().bytes().await.unwrap(),
                Bytes::from_static(b"after")
            );
        }
        assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
    }
}
