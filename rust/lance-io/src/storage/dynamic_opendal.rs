// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::storage::backend::opendal::{OpendalBackend, capabilities};
use crate::storage::{
    Capabilities, DeleteReport, DeleteTarget, ListPage, ListRequest, Metadata, Path, ReadOptions,
    ReadResponse, Result as StorageResult, StatOptions, StorageBackend, StorageOptionsAccessor,
    StorageWriter, WriteCondition, WritePayload,
};
use futures::{StreamExt, TryStreamExt, stream, stream::BoxStream};
use lance_core::Result;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use tokio::sync::RwLock;

type NormalizeConfigFn = fn(&HashMap<String, String>) -> Result<HashMap<String, String>>;
type BuildStoreFn = fn(HashMap<String, String>) -> Result<OpendalBackend>;

#[derive(Debug, Clone)]
struct CachedBackend {
    config: HashMap<String, String>,
    store: Arc<OpendalBackend>,
}

#[derive(Clone)]
pub(in crate::storage) struct DynamicOpendalBackend {
    name: Arc<str>,
    base_options: Arc<HashMap<String, String>>,
    accessor: Arc<StorageOptionsAccessor>,
    normalize_config: NormalizeConfigFn,
    build_store: BuildStoreFn,
    ordered_list: bool,
    constant_parts: bool,
    protected_keys: Vec<&'static str>,
    fallback_option: Option<(&'static [&'static str], String)>,
    cache: Arc<RwLock<Option<CachedBackend>>>,
}

impl fmt::Debug for DynamicOpendalBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamicOpendalBackend")
            .field("name", &self.name)
            .field("accessor", &self.accessor)
            .finish()
    }
}

// OpenDAL deserializes configuration keys case-insensitively. Remove all
// spellings before installing the URI's identity or merging refreshed options.
pub(in crate::storage) fn remove_protected_keys(
    options: &mut HashMap<String, String>,
    protected: &[&str],
) {
    options.retain(|key, _| !protected.iter().any(|name| key.eq_ignore_ascii_case(name)));
}

impl DynamicOpendalBackend {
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
            ordered_list: true,
            constant_parts: false,
            protected_keys: Vec::new(),
            fallback_option: None,
            cache: Arc::new(RwLock::new(None)),
        }
    }

    pub(in crate::storage) fn with_ordered_list(mut self, ordered: bool) -> Self {
        self.ordered_list = ordered;
        self
    }

    #[cfg(any(feature = "oss", feature = "tencent", feature = "tos"))]
    pub(in crate::storage) fn with_constant_parts(mut self, constant_parts: bool) -> Self {
        self.constant_parts = constant_parts;
        self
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
    #[cfg(feature = "huggingface")]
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
        remove_protected_keys(&mut dynamic_options, &self.protected_keys);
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

    pub(in crate::storage) async fn current_store(&self) -> Result<Arc<OpendalBackend>> {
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

        let store = Arc::new(
            (self.build_store)(config.clone())?
                .with_ordered_list(self.ordered_list)
                .with_constant_parts(self.constant_parts),
        );
        let mut cache = self.cache.write().await;
        if let Some(cached) = cache.as_ref()
            && cached.config == config
        {
            return Ok(cached.store.clone());
        }

        *cache = Some(CachedBackend {
            config,
            store: store.clone(),
        });
        Ok(store)
    }
}

impl fmt::Display for DynamicOpendalBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DynamicOpendalBackend({})", self.name)
    }
}

#[lance_derive::async_trait]
impl StorageBackend for DynamicOpendalBackend {
    fn capabilities(&self) -> Capabilities {
        capabilities(self.ordered_list)
    }

    async fn stat(&self, path: &Path, opts: StatOptions) -> StorageResult<Metadata> {
        self.current_store().await?.stat(path, opts).await
    }

    async fn read(&self, path: &Path, opts: ReadOptions) -> StorageResult<ReadResponse> {
        self.current_store().await?.read(path, opts).await
    }

    async fn write(
        &self,
        path: &Path,
        data: WritePayload,
        condition: WriteCondition,
    ) -> StorageResult<Option<String>> {
        self.current_store()
            .await?
            .write(path, data, condition)
            .await
    }

    async fn writer(
        &self,
        path: &Path,
        condition: WriteCondition,
    ) -> StorageResult<Box<dyn StorageWriter>> {
        // The returned writer owns this operator's service and credentials.
        self.current_store().await?.writer(path, condition).await
    }

    async fn copy(&self, from: &Path, to: &Path, condition: WriteCondition) -> StorageResult<()> {
        self.current_store().await?.copy(from, to, condition).await
    }

    async fn rename(&self, from: &Path, to: &Path, condition: WriteCondition) -> StorageResult<()> {
        self.current_store()
            .await?
            .rename(from, to, condition)
            .await
    }

    fn list(&self, req: ListRequest) -> BoxStream<'static, StorageResult<ListPage>> {
        let backend = self.clone();
        stream::once(async move { StorageResult::Ok(backend.current_store().await?.list(req)) })
            .try_flatten()
            .boxed()
    }

    async fn delete(&self, targets: &[DeleteTarget]) -> StorageResult<DeleteReport> {
        self.current_store().await?.delete(targets).await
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

    use bytes::Bytes;
    use lance_derive::async_trait;
    use opendal::{Operator, services::Memory};

    use super::*;
    use crate::storage::Storage;
    use crate::storage::providers::opendal::finish_opendal_store;
    use crate::storage::test_utils::StaticMockStorageOptionsProvider;
    use crate::storage::{StorageOptions, StorageOptionsProvider};

    fn build_memory_store(config: HashMap<String, String>) -> Result<OpendalBackend> {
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

        let store = DynamicOpendalBackend::new(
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
        storage_mut.inner = dynamic;
        first
            .write(
                &Path::from("dataset/file"),
                Bytes::from_static(b"test").into(),
                WriteCondition::Overwrite,
            )
            .await
            .unwrap();
        storage.remove_dir_all("dataset").await.unwrap();
        assert!(matches!(
            first
                .stat(&Path::from("dataset/file"), Default::default())
                .await,
            Err(crate::storage::Error::NotFound { .. })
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
        let store = DynamicOpendalBackend::new(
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
        let store = DynamicOpendalBackend::new(
            "memory",
            HashMap::from([
                ("bucket".to_string(), "url-bucket".to_string()),
                ("root".to_string(), "/".to_string()),
                ("revision".to_string(), "pinned".to_string()),
                ("token".to_string(), "base-token".to_string()),
            ]),
            accessor,
            |options| Ok(options.clone()),
            build_memory_store,
        )
        .with_protected_keys(["bucket", "root", "revision"]);

        let merged = store.merge_options(HashMap::from([
            ("bucket".to_string(), "provider-bucket".to_string()),
            ("root".to_string(), "/provider-root".to_string()),
            ("ROOT".to_string(), "/other".to_string()),
            ("BUCKET".to_string(), "other".to_string()),
            ("REVISION".to_string(), "other".to_string()),
            ("token".to_string(), "provider-token".to_string()),
        ]));

        assert_eq!(merged.len(), 4);
        assert_eq!(merged.get("revision").unwrap(), "pinned");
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
        let store = DynamicOpendalBackend::new(
            "memory",
            HashMap::new(),
            parent.scoped_to_base(base_id),
            |options| Ok(options.clone()),
            build_memory_store,
        );
        let path = Path::from("file");
        store
            .write(
                &path,
                Bytes::from_static(b"before").into(),
                WriteCondition::Overwrite,
            )
            .await
            .unwrap();
        let before = store.current_store().await.unwrap();
        let upload = Path::from("in-flight");
        let mut writer = store.writer(&upload, WriteCondition::Create).await.unwrap();
        writer.write(Bytes::from_static(b"first")).await.unwrap();
        for _ in 0..8 {
            store.stat(&path, Default::default()).await.unwrap();
            assert_eq!(
                store
                    .read(&path, Default::default())
                    .await
                    .unwrap()
                    .bytes()
                    .await
                    .unwrap(),
                Bytes::from_static(b"before")
            );
        }
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        MockClock::advance(Duration::from_secs(59));
        MockClock::advance_system_time(Duration::from_secs(59));
        store
            .write(
                &path,
                Bytes::from_static(b"after").into(),
                WriteCondition::Overwrite,
            )
            .await
            .unwrap();
        let after = store.current_store().await.unwrap();
        assert!(!Arc::ptr_eq(&before, &after));
        writer.write(Bytes::from_static(b"second")).await.unwrap();
        writer.finish().await.unwrap();
        assert_eq!(
            before
                .read(&upload, Default::default())
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap(),
            "firstsecond"
        );
        assert!(matches!(
            after.stat(&upload, Default::default()).await,
            Err(crate::storage::Error::NotFound { .. })
        ));
        assert_eq!(
            store.cache.read().await.as_ref().unwrap().config["token"],
            expected_token
        );
        for _ in 0..8 {
            store.stat(&path, Default::default()).await.unwrap();
            assert_eq!(
                store
                    .read(&path, Default::default())
                    .await
                    .unwrap()
                    .bytes()
                    .await
                    .unwrap(),
                Bytes::from_static(b"after")
            );
        }
        assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
    }
}
