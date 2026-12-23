// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::Arc;

use futures::stream::BoxStream;
use object_store::{ObjectMeta, ObjectStore as OSObjectStore, path::Path};
use opendal::{Operator, services::Tos};
use url::Url;

use crate::object_store::dynamic_opendal::DynamicOpenDalStore;
use crate::object_store::opendal_store::OpendalStore;
use crate::object_store::{
    DEFAULT_CLOUD_BLOCK_SIZE, DEFAULT_CLOUD_IO_PARALLELISM, DEFAULT_MAX_IOP_SIZE, FirstPageLister,
    ObjectStore, ObjectStoreParams, ObjectStoreProvider, StorageOptions,
};
use lance_core::error::{Error, Result};

use super::opendal::finish_opendal_store;

#[derive(Default, Debug)]
pub struct TosStoreProvider;

pub(in crate::object_store) trait TosList: OSObjectStore {
    fn list_with_first_page_limit(
        &self,
        dir: &Path,
        limit: NonZeroUsize,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>>;
}

impl TosList for OpendalStore {
    fn list_with_first_page_limit(
        &self,
        dir: &Path,
        limit: NonZeroUsize,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.list_files(Some(dir), None, Some(limit.get()))
    }
}

impl TosList for DynamicOpenDalStore {
    fn list_with_first_page_limit(
        &self,
        dir: &Path,
        limit: NonZeroUsize,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.list_files(Some(dir), None, Some(limit.get()))
    }
}

impl TosStoreProvider {
    fn tos_env_options_from_iter<I, K, V>(vars: I) -> HashMap<String, String>
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        let vars = vars
            .into_iter()
            .map(|(key, value)| (key.into(), value.into()))
            .collect::<Vec<_>>();
        let mut config_map = HashMap::new();

        for prefix in ["VOLCENGINE_", "TOS_"] {
            for (key, value) in &vars {
                if let Some(stripped_key) = key.strip_prefix(prefix) {
                    config_map.insert(stripped_key.to_ascii_lowercase(), value.clone());
                }
            }
        }

        config_map
    }

    fn base_tos_options(
        base_path: &Url,
        storage_options: &StorageOptions,
    ) -> Result<HashMap<String, String>> {
        let bucket = base_path
            .host_str()
            .ok_or_else(|| Error::invalid_input("TOS URL must contain bucket name"))?
            .to_string();

        let prefix = base_path.path().trim_start_matches('/').to_string();

        let mut config_map = Self::tos_env_options_from_iter(std::env::vars());

        config_map.extend(storage_options.0.clone());

        config_map.insert("bucket".to_string(), bucket);
        if prefix.is_empty() {
            config_map.remove("root");
        } else {
            config_map.insert("root".to_string(), "/".to_string());
        }

        Ok(config_map)
    }

    /// Normalize TOS storage options, resolving aliases for well-known keys
    /// while passing through all other options so that OpenDAL can use them.
    fn normalize_tos_config(options: &HashMap<String, String>) -> Result<HashMap<String, String>> {
        let mut config_map = options.clone();

        let alias_groups: &[(&str, &[&str])] = &[
            ("endpoint", &["tos_endpoint"]),
            ("region", &["tos_region"]),
            ("access_key_id", &["tos_access_key_id"]),
            ("secret_access_key", &["tos_secret_access_key"]),
            ("security_token", &["tos_security_token"]),
        ];

        for (canonical, aliases) in alias_groups {
            for alias in *aliases {
                if let Some(value) = config_map.remove(*alias) {
                    config_map.insert(canonical.to_string(), value);
                    break;
                }
            }
        }

        if !config_map.contains_key("endpoint") {
            return Err(Error::invalid_input(
                "TOS endpoint is required. Please provide 'tos_endpoint' in storage options or set TOS_ENDPOINT environment variable",
            ));
        }

        Ok(config_map)
    }

    fn build_tos_store(config_map: HashMap<String, String>) -> Result<OpendalStore> {
        let storage_options = StorageOptions(config_map);
        let max_retries = storage_options.client_max_retries();
        let operator = Operator::from_iter::<Tos>(storage_options.0)
            .map_err(|e| Error::invalid_input(format!("Failed to create TOS operator: {:?}", e)))?;
        Ok(finish_opendal_store(operator, max_retries))
    }
}

#[lance_derive::async_trait]
impl ObjectStoreProvider for TosStoreProvider {
    fn builtin_physical_provider_token(&self) -> Option<super::BuiltinPhysicalProviderToken> {
        Some(super::BuiltinPhysicalProviderToken::new(
            super::BuiltinPhysicalStoreKind::Tos,
        ))
    }
    async fn new_store(&self, base_path: Url, params: &ObjectStoreParams) -> Result<ObjectStore> {
        let block_size = params.block_size.unwrap_or(DEFAULT_CLOUD_BLOCK_SIZE);
        let storage_options =
            StorageOptions::new(params.storage_options().cloned().unwrap_or_default());

        let base_options = Self::base_tos_options(&base_path, &storage_options)?;
        let accessor = params.get_accessor();

        let (lister, directory_store): (Arc<dyn TosList>, Arc<dyn OSObjectStore>) =
            if let Some(accessor) = accessor.filter(|a| a.has_provider()) {
                let dynamic = DynamicOpenDalStore::new(
                    format!("tos:{}", base_path),
                    base_options,
                    accessor,
                    Self::normalize_tos_config,
                    Self::build_tos_store,
                )
                .with_protected_keys(["bucket", "root"]);
                (
                    Arc::new(dynamic.clone()),
                    Arc::new(dynamic.with_directory_view()),
                )
            } else {
                let store = Self::build_tos_store(Self::normalize_tos_config(&base_options)?)?;
                (Arc::new(store.clone()), Arc::new(store.directory_view()))
            };

        let inner: Arc<dyn OSObjectStore> = lister.clone();
        let mut url = base_path;
        if !url.path().ends_with('/') {
            url.set_path(&format!("{}/", url.path()));
        }

        Ok(ObjectStore {
            scheme: "tos".to_string(),
            first_page_lister: Some((FirstPageLister::Tos(lister), Arc::downgrade(&inner))),
            opendal_path_encoding: Some(Arc::downgrade(&inner)),
            directory_store: Some((directory_store, Arc::downgrade(&inner))),
            builtin_physical_store: Some((
                super::BuiltinPhysicalStoreKind::Tos,
                Arc::downgrade(&inner),
            )),
            inner,
            external_blob_inner: None,
            mutation_backend: None,
            _external_blob_origin: None,
            local_dir_operations: None,
            local_fsync: false,
            block_size,
            has_explicit_block_size: params.block_size.is_some(),
            max_iop_size: *DEFAULT_MAX_IOP_SIZE,
            use_constant_size_upload_parts: params.use_constant_size_upload_parts,
            list_is_lexically_ordered: params.list_is_lexically_ordered.unwrap_or(true),
            io_parallelism: params.resolved_io_parallelism(DEFAULT_CLOUD_IO_PARALLELISM)?,
            download_retry_count: storage_options.download_retry_count(),
            scheduler_error_mode: Default::default(),
            io_tracker: Default::default(),
            store_prefix: self.calculate_object_store_prefix(&url, params.storage_options())?,
            // Listed in full: no paginated lister covers OpenDAL yet.
            paginated_lister: None,
            commit_handler_type: None,
        })
    }

    async fn new_backend(
        &self,
        base_path: Url,
        params: &ObjectStoreParams,
    ) -> Result<super::BackendConfig> {
        let store = self.new_store(base_path, params).await?;
        let mut config = super::BackendConfig::new(
            crate::storage::backend::object_store::from_object_store(store.inner.clone()),
            store.scheme,
        );
        config.directory_backend = store
            .directory_store
            .map(|(dir, _)| crate::storage::backend::object_store::from_object_store(dir));
        config.store_prefix = Some(store.store_prefix);
        config.block_size = store.block_size;
        config.has_explicit_block_size = store.has_explicit_block_size;
        config.max_iop_size = store.max_iop_size;
        config.io_parallelism = DEFAULT_CLOUD_IO_PARALLELISM;
        config.use_constant_size_upload_parts = store.use_constant_size_upload_parts;
        config.list_is_lexically_ordered = store.list_is_lexically_ordered;
        config.opendal_path_encoding = true;
        config.builtin_physical_store = Some(super::BuiltinPhysicalStoreKind::Tos);
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use futures::TryStreamExt;
    use http::{Method, Request, Response};
    use object_store::path::Path;
    use object_store::{ObjectStore as _, ObjectStoreExt as _, memory::InMemory};
    use opendal::{Buffer, HttpBody, HttpTransport, HttpTransporter, OperationContext, Operator};
    use rstest::rstest;
    use serde_json::json;
    use std::collections::BTreeSet;
    use std::collections::HashMap;
    use std::num::NonZeroUsize;
    use std::sync::{Arc, Mutex};

    use super::{Tos, TosStoreProvider};
    use crate::object_store::FirstPageLister;
    use crate::object_store::StorageOptionsAccessor;
    use crate::object_store::dynamic_opendal::DynamicOpenDalStore;
    use crate::object_store::test_utils::StaticMockStorageOptionsProvider;
    use crate::object_store::{ObjectStore, opendal_store::OpendalStore};
    use url::Url;

    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    struct ListRequest {
        prefix: String,
        delimiter: String,
        token: Option<String>,
        start_after: Option<String>,
        limit: Option<usize>,
    }

    #[derive(Clone, Default)]
    struct HierarchicalTos {
        keys: Arc<Mutex<BTreeSet<String>>>,
        deleted: Arc<Mutex<Vec<String>>>,
        fail_delete: Option<String>,
        list_requests: Arc<Mutex<BTreeSet<ListRequest>>>,
        page_size: Option<usize>,
        expected_start_after: Option<String>,
    }

    impl HttpTransport for HierarchicalTos {
        async fn fetch(&self, request: Request<Buffer>) -> opendal::Result<Response<HttpBody>> {
            let mut keys = self.keys.lock().unwrap();
            let (status, body) = if request.method() == Method::GET {
                let url = Url::parse(&request.uri().to_string()).unwrap();
                let prefix = url
                    .query_pairs()
                    .find(|(key, _)| key == "prefix")
                    .unwrap()
                    .1;
                let token = url
                    .query_pairs()
                    .find(|(key, _)| key == "continuation-token")
                    .map(|(_, value)| value.into_owned());
                let start_after = url
                    .query_pairs()
                    .find(|(key, _)| key == "start-after")
                    .map(|(_, value)| value.into_owned());
                let limit = url
                    .query_pairs()
                    .find(|(key, _)| key == "max-keys")
                    .map(|(_, value)| value.parse::<usize>().unwrap());
                if token.is_none() && limit.is_none() {
                    assert_eq!(start_after.as_deref(), self.expected_start_after.as_deref());
                }
                let delimiter = url
                    .query_pairs()
                    .find(|(key, _)| key == "delimiter")
                    .map(|(_, value)| value.into_owned())
                    .unwrap_or_default();
                assert!(
                    self.list_requests.lock().unwrap().insert(ListRequest {
                        prefix: prefix.to_string(),
                        delimiter: delimiter.clone(),
                        token: token.clone(),
                        start_after: start_after.clone(),
                        limit,
                    }),
                    "a list page was read twice"
                );
                let entries = keys
                    .iter()
                    .filter(|key| key.starts_with(prefix.as_ref()))
                    .map(|key| {
                        if delimiter == "/"
                            && let Some((child, _)) = key[prefix.len()..].split_once('/')
                        {
                            (format!("{prefix}{child}/"), true)
                        } else {
                            (key.clone(), false)
                        }
                    })
                    .collect::<BTreeSet<_>>();
                let after = token.or(start_after);
                let mut remaining = entries
                    .iter()
                    .filter(|(key, _)| after.as_ref().is_none_or(|after| key > after));
                let page = remaining
                    .by_ref()
                    .take(
                        limit
                            .into_iter()
                            .chain(self.page_size)
                            .min()
                            .unwrap_or(usize::MAX),
                    )
                    .collect::<Vec<_>>();
                let is_truncated = remaining.next().is_some();
                let next_token = page.last().map(|(key, _)| key);
                let common_prefixes = page
                    .iter()
                    .filter(|(_, directory)| *directory)
                    .map(|(key, _)| json!({"Prefix": key}))
                    .collect::<Vec<_>>();
                let contents = page
                    .iter()
                    .filter(|(_, directory)| !*directory)
                    .map(|(key, _)| {
                        // Include both nonempty files and zero-byte files alongside directories.
                        let size = if key.ends_with("part.lance") { 128 } else { 0 };
                        json!({"Key": key, "Size": size, "LastModified": "2026-10-09T00:00:00Z"})
                    })
                    .collect::<Vec<_>>();
                (
                    200,
                    json!({"Contents": contents, "CommonPrefixes": common_prefixes, "IsTruncated": is_truncated, "NextContinuationToken": next_token}),
                )
            } else {
                assert_eq!(
                    request.method(),
                    Method::DELETE,
                    "directory deletion must use single-object requests"
                );
                let key =
                    opendal::raw::percent_decode_path(request.uri().path().trim_start_matches('/'));
                self.deleted.lock().unwrap().push(key.clone());
                let directory = format!("{}/", key.trim_end_matches('/'));
                if self.fail_delete.as_deref() == Some(key.as_str()) {
                    (
                        403,
                        json!({"Code": "AccessDenied", "Message": "Deletion denied"}),
                    )
                } else if keys.contains(&directory)
                    && keys
                        .iter()
                        .any(|child| child.starts_with(&directory) && child != &directory)
                {
                    (
                        409,
                        json!({"Code": "CannotDelete", "Message": "Directory is not empty"}),
                    )
                } else {
                    keys.remove(&key);
                    (204, json!({}))
                }
            };
            let buffer = Buffer::from(body.to_string());
            let size = buffer.len() as u64;
            Ok(Response::builder()
                .status(status)
                .body(HttpBody::new(
                    futures::stream::iter([Ok(buffer)]),
                    Some(size),
                ))
                .unwrap())
        }
    }

    fn mock_tos_store(mock: HierarchicalTos) -> OpendalStore {
        let operator = Operator::from_iter::<Tos>(HashMap::from([
            ("bucket".to_string(), "test-bucket".to_string()),
            (
                "endpoint".to_string(),
                "https://tos-cn-beijing.volces.com".to_string(),
            ),
            ("region".to_string(), "cn-beijing".to_string()),
            ("access_key_id".to_string(), "test-key".to_string()),
            ("secret_access_key".to_string(), "test-secret".to_string()),
        ]))
        .unwrap()
        .with_context(OperationContext::new().with_http_transport(HttpTransporter::new(mock)));
        OpendalStore::new(operator)
    }

    async fn hierarchical_store(mock: HierarchicalTos) -> Arc<ObjectStore> {
        let native = Arc::new(mock_tos_store(mock));
        let directories = Arc::new(native.directory_view());
        let (mut store, _) = ObjectStore::from_uri("memory://").await.unwrap();
        let store_mut = Arc::get_mut(&mut store).unwrap();
        store_mut.inner = native.clone();
        store_mut.set_builtin_physical_store(Some(super::super::BuiltinPhysicalStoreKind::Tos));
        store_mut.set_first_page_lister(Some(FirstPageLister::Tos(native)));
        store_mut.set_directory_store(Some(directories));
        store
    }

    #[rstest]
    #[case::versions("18446744073709551613.manifest", "18446744073709551614.manifest")]
    #[case::marker_then_valid("", "18446744073709551614.manifest")]
    #[case::escaped_cursor("!", "#")]
    #[tokio::test]
    async fn bounded_tos_listing_resumes_with_raw_key(#[case] first: &str, #[case] second: &str) {
        let dir = Path::from("table/_versions");
        let keys = BTreeSet::from([
            format!("{dir}/{first}"),
            format!("{dir}/{second}"),
            format!("{dir}/a"),
            format!("{dir}/b"),
            format!("{dir}/c"),
            format!("{dir}/d"),
        ]);
        let cursor = keys.iter().nth(1).unwrap().clone();
        let expected = keys
            .iter()
            .filter(|key| !key.ends_with('/'))
            .map(|key| Path::from(key.as_str()))
            .collect::<Vec<_>>();
        let mock = HierarchicalTos {
            keys: Arc::new(Mutex::new(keys)),
            page_size: Some(3),
            expected_start_after: Some(cursor.clone()),
            ..Default::default()
        };
        let store = hierarchical_store(mock.clone()).await;
        let mut stream = store
            .try_list_with_first_page_limit(dir, NonZeroUsize::new(2).unwrap())
            .unwrap();
        let item = stream.try_next().await.unwrap().unwrap();
        assert_eq!(item.location, expected[0]);
        {
            let requests = mock.list_requests.lock().unwrap();
            assert_eq!(requests.len(), 1);
            assert_eq!(requests.first().unwrap().limit, Some(2));
        }
        let rest = stream
            .map_ok(|meta| meta.location)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(rest, expected[1..]);
        let requests = mock.list_requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        assert!(
            requests
                .iter()
                .any(|r| r.limit.is_none() && r.start_after.as_ref() == Some(&cursor))
        );
        assert!(
            requests
                .iter()
                .any(|r| r.limit.is_none() && r.token.is_some())
        );
    }

    #[tokio::test]
    async fn dynamic_tos_binds_limit_before_resolving_credentials() {
        let dynamic = DynamicOpenDalStore::new(
            "tos",
            HashMap::new(),
            Arc::new(StorageOptionsAccessor::with_provider(Arc::new(
                StaticMockStorageOptionsProvider {
                    options: HashMap::new(),
                },
            ))),
            |options| Ok(options.clone()),
            |_| {
                Ok(mock_tos_store(HierarchicalTos {
                    keys: Arc::new(Mutex::new(BTreeSet::from([
                        "v/a".into(),
                        "v/b".into(),
                        "v/c".into(),
                    ]))),
                    expected_start_after: Some("v/b".into()),
                    ..Default::default()
                }))
            },
        );
        let mut store = ObjectStore::memory();
        let dynamic = Arc::new(dynamic);
        store.inner = dynamic.clone();
        store.set_builtin_physical_store(Some(super::super::BuiltinPhysicalStoreKind::Tos));
        store.set_first_page_lister(Some(FirstPageLister::Tos(dynamic)));
        let dir = Path::from("v");
        let limit = NonZeroUsize::new(2).unwrap();
        let paths = store
            .try_read_dir_all_with_first_page_limit(dir, limit)
            .unwrap()
            .map_ok(|m| m.location)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(
            paths,
            [Path::from("v/a"), Path::from("v/b"), Path::from("v/c")]
        );
    }

    #[tokio::test]
    async fn bounded_listing_requires_native_ordered_tos() {
        use crate::object_store::{ObjectStoreParams, ObjectStoreRegistry};
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_provider(
                Arc::new(StaticMockStorageOptionsProvider {
                    options: HashMap::new(),
                }),
            ))),
            ..Default::default()
        };
        let (store, dir) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            "tos://bucket/table/_versions",
            &params,
        )
        .await
        .unwrap();
        let mut store = (*store).clone();
        let limit = NonZeroUsize::new(2).unwrap();
        assert!(
            store
                .try_list_with_first_page_limit(dir.clone(), limit)
                .is_some()
        );
        store.list_is_lexically_ordered = false;
        assert!(
            store
                .try_list_with_first_page_limit(dir.clone(), limit)
                .is_none()
        );
        store.list_is_lexically_ordered = true;
        let mut replaced = store.clone();
        replaced.inner = Arc::new(InMemory::new());
        assert!(
            replaced
                .try_list_with_first_page_limit(dir.clone(), limit)
                .is_none()
        );
        store.apply_wrapper(&crate::utils::tracking_store::IOTracker::default());
        assert!(store.try_list_with_first_page_limit(dir, limit).is_none());
    }

    #[tokio::test]
    async fn dynamic_listing_forwards_start_after() {
        let store = DynamicOpenDalStore::new(
            "tos",
            HashMap::new(),
            Arc::new(StorageOptionsAccessor::with_provider(Arc::new(
                StaticMockStorageOptionsProvider {
                    options: HashMap::new(),
                },
            ))),
            |options| Ok(options.clone()),
            |_| {
                Ok(mock_tos_store(HierarchicalTos {
                    keys: Arc::new(Mutex::new(BTreeSet::from([
                        "data/a".into(),
                        "data/b".into(),
                        "data/c".into(),
                        "other/d".into(),
                    ]))),
                    expected_start_after: Some("data/a".into()),
                    page_size: Some(1),
                    ..Default::default()
                }))
            },
        );
        let paths = store
            .list_with_offset(Some(&Path::from("data")), &Path::from("data/a"))
            .map_ok(|meta| meta.location)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(paths, [Path::from("data/b"), Path::from("data/c")]);
    }

    #[rstest]
    #[case::raw_precedes_escaped("data/$", "data/#x")]
    #[case::literal_percent("data/#x", "data/%23x")]
    #[tokio::test]
    async fn list_offset_preserves_encoded_path_order(#[case] offset: &str, #[case] key: &str) {
        let store = mock_tos_store(HierarchicalTos {
            keys: Arc::new(Mutex::new(BTreeSet::from([key.into(), "data/!".into()]))),
            ..Default::default()
        });
        let paths = store
            .list_with_offset(Some(&Path::from("data")), &Path::from(offset))
            .map_ok(|meta| meta.location)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(paths, [Path::from(key)]);
    }

    #[rstest]
    #[case::hierarchical("dataset", true)]
    #[case::flat("dataset", false)]
    #[case::reserved_character("dataset/run~1", true)]
    #[case::literal_percent_escape("dataset/run%25231", true)]
    #[tokio::test]
    async fn test_remove_dir_all_preserves_directory_semantics(
        #[case] base_url: &str,
        #[case] hierarchical: bool,
        #[values(None, Some(2))] page_size: Option<usize>,
    ) {
        let base = Path::from_url_path(base_url).unwrap();
        let prefix = opendal::raw::percent_decode_path(base.as_ref());
        let mut keys = BTreeSet::from([
            format!("{prefix}/data/part.lance"),
            format!("{prefix}/_versions/1.manifest"),
            format!("{prefix}-other/keep"),
        ]);
        if hierarchical {
            keys.extend([
                format!("{prefix}/"),
                format!("{prefix}/data/"),
                format!("{prefix}/_versions/"),
                format!("{prefix}/empty/"),
                format!("{prefix}/empty/nested/"),
            ]);
        }
        let mock = HierarchicalTos {
            page_size,
            keys: Arc::new(Mutex::new(keys)),
            ..Default::default()
        };
        let store = hierarchical_store(mock.clone()).await;
        store.remove_dir_all(base.clone()).await.unwrap();
        assert_eq!(
            *mock.keys.lock().unwrap(),
            BTreeSet::from([format!("{prefix}-other/keep")])
        );
        // Zero-byte files must also be deleted before their parent directories.
        {
            let deleted = mock.deleted.lock().unwrap();
            assert_eq!(deleted.len(), if hierarchical { 7 } else { 5 });
            if hierarchical {
                assert_eq!(deleted.last().unwrap(), &format!("{prefix}/"));
            }
        }
        mock.list_requests.lock().unwrap().clear();
        store.remove_dir_all(base).await.unwrap();
    }

    #[rstest]
    #[case::empty_directory(true)]
    #[case::missing_directory(false)]
    #[tokio::test]
    async fn test_remove_empty_or_missing_directory(#[case] exists: bool) {
        let mock = HierarchicalTos::default();
        if exists {
            mock.keys.lock().unwrap().insert("empty/".to_string());
        }
        hierarchical_store(mock.clone())
            .await
            .remove_dir_all("empty")
            .await
            .unwrap();
        assert!(mock.keys.lock().unwrap().is_empty());
        assert_eq!(*mock.deleted.lock().unwrap(), ["empty/"]);
    }

    #[rstest]
    #[case::hash("name%23", "name#")]
    #[case::slash("name%2Fpart", "name/part")]
    #[tokio::test]
    async fn test_remove_listed_directory_preserves_escaped_descendant(
        #[case] name: &str,
        #[case] sibling: &str,
    ) {
        // The raw '~' makes the adapter restore the requested prefix spelling.
        // The descendant must retain its own escaping for the next list/delete.
        let base = Path::parse("dataset/run~1").unwrap();
        let target = format!("{base}/{name}/");
        let sibling = format!("{base}/{sibling}/");
        let mock = HierarchicalTos {
            keys: Arc::new(Mutex::new(BTreeSet::from([
                target.clone(),
                sibling.clone(),
            ]))),
            ..Default::default()
        };
        let store = hierarchical_store(mock.clone()).await;
        let listed = store.list_with_delimiter(Some(&base)).await.unwrap();
        let expected = base.join(name);
        let selected = listed
            .common_prefixes
            .into_iter()
            .find(|location| location == &expected)
            .expect("listed marker must preserve the literal escaped descendant");

        store.remove_dir_all(selected).await.unwrap();

        assert_eq!(*mock.deleted.lock().unwrap(), [target]);
        assert_eq!(*mock.keys.lock().unwrap(), BTreeSet::from([sibling]));
    }

    #[rstest]
    #[case::empty_file("dataset/file")]
    #[case::nonempty_file("dataset/part.lance")]
    #[case::directory("dataset/")]
    #[tokio::test]
    async fn test_remove_dir_all_propagates_deletion_failure(#[case] fail_delete: &str) {
        let file = if fail_delete == "dataset/part.lance" {
            fail_delete
        } else {
            "dataset/file"
        };
        let keys = BTreeSet::from(["dataset/".to_string(), file.to_string()]);
        let mock = HierarchicalTos {
            keys: Arc::new(Mutex::new(keys.clone())),
            fail_delete: Some(fail_delete.to_string()),
            ..Default::default()
        };
        let error = hierarchical_store(mock.clone())
            .await
            .remove_dir_all("dataset")
            .await
            .unwrap_err();
        assert!(matches!(error, lance_core::Error::IO { .. }));
        assert!(error.to_string().contains("Deletion denied"), "{error}");
        if fail_delete == file {
            assert_eq!(*mock.keys.lock().unwrap(), keys);
            assert_eq!(*mock.deleted.lock().unwrap(), [file]);
        } else {
            assert_eq!(
                *mock.keys.lock().unwrap(),
                BTreeSet::from(["dataset/".to_string()])
            );
            assert_eq!(*mock.deleted.lock().unwrap(), ["dataset/file", "dataset/"]);
        }
    }

    #[tokio::test]
    async fn test_remove_dir_all_respects_wrapped_listing_and_deletion() {
        let mock = HierarchicalTos {
            keys: Arc::new(Mutex::new(BTreeSet::from([
                "dataset/".to_string(),
                "dataset/hidden".to_string(),
            ]))),
            ..Default::default()
        };
        let mut store = hierarchical_store(mock.clone()).await;
        let wrapped = Arc::new(InMemory::new());
        wrapped
            .put(&Path::from("dataset/visible"), bytes::Bytes::new().into())
            .await
            .unwrap();
        Arc::get_mut(&mut store).unwrap().inner = wrapped.clone();
        store.remove_dir_all("dataset").await.unwrap();
        assert!(matches!(
            wrapped.head(&Path::from("dataset/visible")).await,
            Err(object_store::Error::NotFound { .. })
        ));
        assert!(mock.deleted.lock().unwrap().is_empty());
        assert!(mock.keys.lock().unwrap().contains("dataset/hidden"));
    }

    #[tokio::test]
    async fn test_remove_dir_all_respects_rewritten_paths() {
        let mock = HierarchicalTos {
            keys: Arc::new(Mutex::new(BTreeSet::from([
                "tenant/dataset/".to_string(),
                "tenant/dataset/data/".to_string(),
                "tenant/dataset/data/part.lance".to_string(),
                "tenant/dataset/data/empty".to_string(),
                "tenant/other/keep".to_string(),
            ]))),
            ..Default::default()
        };
        let mut store = hierarchical_store(mock.clone()).await;
        let store_mut = Arc::get_mut(&mut store).unwrap();
        let directories = store_mut.selected_directory_store().unwrap();
        store_mut.inner = Arc::new(object_store::prefix::PrefixStore::new(
            store_mut.inner.clone(),
            "tenant",
        ));
        store_mut.set_directory_store(Some(Arc::new(object_store::prefix::PrefixStore::new(
            directories,
            "tenant",
        ))));
        store.remove_dir_all("dataset").await.unwrap();
        assert_eq!(
            *mock.keys.lock().unwrap(),
            BTreeSet::from(["tenant/other/keep".to_string()])
        );
        let deleted = mock.deleted.lock().unwrap();
        assert_eq!(
            &deleted[..2],
            [
                "tenant/dataset/data/empty",
                "tenant/dataset/data/part.lance"
            ]
        );
        assert_eq!(deleted.last().unwrap(), "tenant/dataset/");
    }

    #[test]
    fn test_tos_env_options_normalize_supported_prefixes() {
        let config = TosStoreProvider::tos_env_options_from_iter([
            ("VOLCENGINE_ENDPOINT", "https://tos-cn-beijing.volces.com"),
            ("TOS_ACCESS_KEY_ID", "tos-akid"),
            ("TOS_SECRET_ACCESS_KEY", "tos-secret"),
        ]);

        assert_eq!(
            config.get("endpoint").unwrap(),
            "https://tos-cn-beijing.volces.com"
        );
        assert_eq!(config.get("access_key_id").unwrap(), "tos-akid");
        assert_eq!(config.get("secret_access_key").unwrap(), "tos-secret");
    }

    #[test]
    fn test_tos_alias_options_override_canonical_env_options() {
        let config = TosStoreProvider::normalize_tos_config(&HashMap::from([
            (
                "endpoint".to_string(),
                "https://env.example.com".to_string(),
            ),
            (
                "tos_endpoint".to_string(),
                "https://user.example.com".to_string(),
            ),
            ("region".to_string(), "env-region".to_string()),
            ("tos_region".to_string(), "user-region".to_string()),
            ("access_key_id".to_string(), "env-akid".to_string()),
            ("tos_access_key_id".to_string(), "user-akid".to_string()),
            ("secret_access_key".to_string(), "env-secret".to_string()),
            (
                "tos_secret_access_key".to_string(),
                "user-secret".to_string(),
            ),
            ("security_token".to_string(), "env-token".to_string()),
            ("tos_security_token".to_string(), "user-token".to_string()),
            ("bucket".to_string(), "bucket".to_string()),
        ]))
        .unwrap();

        assert_eq!(config.get("endpoint").unwrap(), "https://user.example.com");
        assert_eq!(config.get("region").unwrap(), "user-region");
        assert_eq!(config.get("access_key_id").unwrap(), "user-akid");
        assert_eq!(config.get("secret_access_key").unwrap(), "user-secret");
        assert_eq!(config.get("security_token").unwrap(), "user-token");
        assert!(!config.contains_key("tos_endpoint"));
        assert!(!config.contains_key("tos_secret_access_key"));
        assert!(!config.contains_key("tos_security_token"));
    }

    #[test]
    fn test_tos_url_bucket_and_root_are_authoritative() {
        let storage_options = crate::object_store::StorageOptions(HashMap::from([
            (
                "tos_endpoint".to_string(),
                "https://tos-cn-beijing.volces.com".to_string(),
            ),
            ("bucket".to_string(), "storage-options-bucket".to_string()),
            ("root".to_string(), "/storage-options-root".to_string()),
        ]));
        let base_options = TosStoreProvider::base_tos_options(
            &Url::parse("tos://url-bucket/path").unwrap(),
            &storage_options,
        )
        .unwrap();
        let config = TosStoreProvider::normalize_tos_config(&base_options).unwrap();

        assert_eq!(config.get("bucket").unwrap(), "url-bucket");
        assert_eq!(config.get("root").unwrap(), "/");

        let base_options = TosStoreProvider::base_tos_options(
            &Url::parse("tos://url-bucket").unwrap(),
            &storage_options,
        )
        .unwrap();
        let config = TosStoreProvider::normalize_tos_config(&base_options).unwrap();

        assert_eq!(config.get("bucket").unwrap(), "url-bucket");
        assert!(!config.contains_key("root"));
    }

    #[tokio::test]
    async fn test_dynamic_opendal_tos_store_uses_provider_credentials() {
        let accessor = Arc::new(StorageOptionsAccessor::with_provider(Arc::new(
            StaticMockStorageOptionsProvider {
                options: HashMap::from([
                    (
                        "tos_endpoint".to_string(),
                        "https://tos-cn-beijing.volces.com".to_string(),
                    ),
                    ("tos_region".to_string(), "cn-beijing".to_string()),
                    ("tos_access_key_id".to_string(), "akid".to_string()),
                    ("tos_secret_access_key".to_string(), "secret".to_string()),
                    ("tos_security_token".to_string(), "token".to_string()),
                ]),
            },
        )));

        let base_options = TosStoreProvider::base_tos_options(
            &Url::parse("tos://url-bucket/path").unwrap(),
            &crate::object_store::StorageOptions(HashMap::new()),
        )
        .unwrap();

        let store = DynamicOpenDalStore::new(
            "tos",
            base_options,
            accessor,
            TosStoreProvider::normalize_tos_config,
            TosStoreProvider::build_tos_store,
        )
        .with_protected_keys(["bucket", "root"]);

        let current_store = store
            .current_store()
            .await
            .expect("dynamic OpenDAL TOS store should build");

        assert!(current_store.to_string().contains("Opendal"));
    }
}
