// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::HashMap,
    str::FromStr,
    sync::{Arc, LazyLock},
};

use object_store::ObjectStore as OSObjectStore;
use object_store::list::PaginatedListStore;
use opendal::{Operator, services::Azblob, services::Azdls};

use object_store::azure::{AzureConfigKey, AzureCredential, MicrosoftAzure, MicrosoftAzureBuilder};
use url::Url;

use crate::object_store::{
    DEFAULT_CLOUD_BLOCK_SIZE, DEFAULT_CLOUD_IO_PARALLELISM, DEFAULT_MAX_IOP_SIZE, ObjectStore,
    ObjectStoreParams, ObjectStoreProvider, StorageOptions, StorageOptionsAccessor,
    dynamic_credentials::build_dynamic_credential_provider,
    throttle::{
        AimdThrottleState, Transport, cloud_http_connector, reject_http_connector_for_opendal,
        shared_throttle_state, with_throttling,
    },
};
use lance_core::error::{Error, Result};
use lance_core::utils::parse::str_is_truthy;

use super::opendal::finish_opendal_store;

#[derive(Default, Debug)]
pub struct AzureBlobStoreProvider;

impl AzureBlobStoreProvider {
    /// Normalize Azure storage options for OpenDAL, resolving aliases for
    /// well-known keys while passing through all other options (e.g.
    /// `client_id`, `tenant_id`, `encryption_key`, etc.) so that OpenDAL
    /// can use them directly.
    fn normalize_opendal_azure_options(
        options: &HashMap<String, String>,
    ) -> HashMap<String, String> {
        // Start with all options so unknown keys are forwarded to OpenDAL.
        let mut config_map = options.clone();

        // Normalize well-known aliases into canonical OpenDAL key names.
        // Remove the alias after resolving to avoid duplicate/conflicting entries.
        let alias_groups: &[(&str, &[&str])] = &[
            ("account_name", &["azure_storage_account_name"]),
            ("endpoint", &["azure_storage_endpoint", "azure_endpoint"]),
            (
                "account_key",
                &[
                    "azure_storage_account_key",
                    "azure_storage_access_key",
                    "azure_storage_master_key",
                    "access_key",
                    "master_key",
                ],
            ),
            (
                "sas_token",
                &[
                    "azure_storage_sas_token",
                    "azure_storage_sas_key",
                    "sas_key",
                ],
            ),
        ];

        for (canonical, aliases) in alias_groups {
            if !config_map.contains_key(*canonical) {
                for alias in *aliases {
                    if let Some(value) = config_map.remove(*alias) {
                        config_map.insert(canonical.to_string(), value);
                        break;
                    }
                }
            } else {
                // Canonical key exists; remove aliases to avoid conflicts.
                for alias in *aliases {
                    config_map.remove(*alias);
                }
            }
        }

        config_map
    }

    fn build_opendal_operator(
        base_path: &Url,
        storage_options: &StorageOptions,
    ) -> Result<Operator> {
        // Start with all storage options as the config map
        // OpenDAL will handle environment variables through its default credentials chain
        let mut config_map = Self::normalize_opendal_azure_options(&storage_options.0);

        match base_path.scheme() {
            "az" => {
                let container = base_path
                    .host_str()
                    .ok_or_else(|| Error::invalid_input("Azure URL must contain container name"))?
                    .to_string();

                config_map.insert("container".to_string(), container);

                // Object paths already start with the URL path, so it must not
                // also be the OpenDAL root.
                let prefix = base_path.path().trim_start_matches('/');
                if !prefix.is_empty() {
                    config_map.insert("root".to_string(), "/".to_string());
                }

                Operator::from_iter::<Azblob>(config_map).map_err(|e| {
                    Error::invalid_input(format!("Failed to create Azure Blob operator: {:?}", e))
                })
            }
            "abfss" => {
                let filesystem = base_path.username();
                if filesystem.is_empty() {
                    return Err(Error::invalid_input(
                        "abfss:// URL must include account: abfss://<filesystem>@<account>.dfs.core.windows.net/path",
                    ));
                }
                let host = base_path.host_str().ok_or_else(|| {
                    Error::invalid_input(
                        "abfss:// URL must include account: abfss://<filesystem>@<account>.dfs.core.windows.net/path"
                    )
                })?;

                config_map.insert("filesystem".to_string(), filesystem.to_string());
                config_map.insert("endpoint".to_string(), format!("https://{}", host));
                config_map
                    .entry("account_name".to_string())
                    .or_insert_with(|| host.split('.').next().unwrap_or(host).to_string());

                let root_path = base_path.path().trim_start_matches('/');
                if !root_path.is_empty() {
                    config_map.insert("root".to_string(), "/".to_string());
                }

                Operator::from_iter::<Azdls>(config_map).map_err(|e| {
                    Error::invalid_input(format!(
                        "Failed to create Azure DFS (ADLS Gen2) operator: {:?}",
                        e
                    ))
                })
            }
            _ => Err(Error::invalid_input(format!(
                "Unsupported Azure scheme: {}",
                base_path.scheme()
            ))),
        }
    }

    async fn build_opendal_azure_store(
        &self,
        base_path: &Url,
        storage_options: &StorageOptions,
    ) -> Result<crate::object_store::opendal_store::OpendalStore> {
        let operator = Self::build_opendal_operator(base_path, storage_options)?;
        Ok(finish_opendal_store(
            operator,
            storage_options.client_max_retries(),
        ))
    }

    async fn build_microsoft_azure_store(
        &self,
        base_path: &Url,
        storage_options: &StorageOptions,
        accessor: Option<Arc<StorageOptionsAccessor>>,
        throttle_state: Option<&AimdThrottleState>,
        transport: Transport,
        // Concrete rather than `dyn`, so the caller keeps the handle a paginated listing
        // needs: `PaginatedListStore` is a separate trait from `ObjectStore`.
    ) -> Result<Arc<MicrosoftAzure>> {
        // Use a low retry count since the AIMD throttle layer handles
        // throttle recovery with its own retry loop.
        let retry_config = storage_options.client_retry_config()?;

        let mut builder = MicrosoftAzureBuilder::new()
            .with_url(base_path.as_ref())
            .with_retry(retry_config)
            .with_client_options(storage_options.client_options()?);
        for (key, value) in storage_options.as_azure_options() {
            builder = builder.with_config(key, value);
        }

        if let Some(credentials) =
            build_dynamic_credential_provider::<AzureCredential>(accessor).await?
        {
            builder = builder.with_credentials(credentials);
        }

        let store_prefix =
            self.calculate_object_store_prefix(base_path, Some(&storage_options.0))?;
        builder = builder.with_http_connector(cloud_http_connector(
            throttle_state,
            crate::object_store::metrics_base(&store_prefix, base_path),
            transport,
        ));

        Ok(Arc::new(builder.build()?))
    }

    fn calculate_object_store_prefix_with_env(
        url: &Url,
        storage_options: Option<&HashMap<String, String>>,
        env_options: &HashMap<String, String>,
    ) -> Result<String> {
        let authority = url.authority();
        let (container, account) = match authority.find("@") {
            Some(at_index) => {
                // The URI has an:
                // - az:// schema type and is similar to 'az://container@account.dfs.core.windows.net/path-part/file
                //         or possibly 'az://container@account/path-part/file' (the short version).
                // - abfss:// schema type and is similar to 'abfss://filesystem@account.dfs.core.windows.net/path-part/file'.
                let container = &authority[..at_index];
                let account = &authority[at_index + 1..];
                (
                    container,
                    account.split(".").next().unwrap_or_default().to_string(),
                )
            }
            None => {
                // The URI looks like 'az://container/path-part/file'.
                // We must look at the storage options to find the account.
                let mut account = match storage_options {
                    Some(opts) => StorageOptions::find_configured_storage_account(opts),
                    None => None,
                };
                if account.is_none() {
                    account = StorageOptions::find_configured_storage_account(env_options);
                }
                let account = account.ok_or(Error::invalid_input("Unable to find object store prefix: no Azure account name in URI, and no storage account configured."))?;
                (authority, account)
            }
        };
        Ok(format!("{}${}@{}", url.scheme(), container, account))
    }
}

#[lance_derive::async_trait]
impl ObjectStoreProvider for AzureBlobStoreProvider {
    fn builtin_physical_provider_token(&self) -> Option<super::BuiltinPhysicalProviderToken> {
        Some(super::BuiltinPhysicalProviderToken::new(
            super::BuiltinPhysicalStoreKind::Azure,
        ))
    }
    async fn new_store(&self, base_path: Url, params: &ObjectStoreParams) -> Result<ObjectStore> {
        let scheme = base_path.scheme().to_string();
        if scheme != "az" && scheme != "abfss" {
            return Err(Error::invalid_input(format!(
                "Unsupported Azure scheme '{}', expected 'az' or 'abfss'",
                scheme
            )));
        }

        let block_size = params.block_size.unwrap_or(DEFAULT_CLOUD_BLOCK_SIZE);
        let mut storage_options =
            StorageOptions::new(params.storage_options().cloned().unwrap_or_default());
        storage_options.with_env_azure();
        let download_retry_count = storage_options.download_retry_count();

        let use_opendal = storage_options
            .0
            .get("use_opendal")
            .map(|v| str_is_truthy(v.as_str()))
            .unwrap_or(false);

        let accessor = params.get_accessor();

        // Keyed like the registry cache so per-dataset stores share the bucket's budget.
        let store_prefix =
            self.calculate_object_store_prefix(&base_path, params.storage_options())?;
        let throttle_state = shared_throttle_state(&store_prefix, params, Default::default())?;

        let (inner, paginated_lister, directory_store) = if use_opendal {
            reject_http_connector_for_opendal(params)?;
            // OpenDAL Azure intentionally uses static/environment-backed configuration only.
            // Namespace-vended dynamic credentials are supported on the native object_store path.
            // Listed in full: no paginated lister covers OpenDAL yet.
            let store = self
                .build_opendal_azure_store(&base_path, &storage_options)
                .await?;
            (
                Arc::new(store.clone()) as Arc<dyn OSObjectStore>,
                None,
                Some(Arc::new(store.directory_view()) as Arc<dyn OSObjectStore>),
            )
        } else {
            let store = self
                .build_microsoft_azure_store(
                    &base_path,
                    &storage_options,
                    accessor,
                    throttle_state.as_ref(),
                    Transport::new(params.http_connector.as_ref()),
                )
                .await?;
            (
                store.clone() as Arc<dyn OSObjectStore>,
                Some(store as Arc<dyn PaginatedListStore>),
                None,
            )
        };
        let directory_store = directory_store
            .map(|store| with_throttling(throttle_state.clone(), false, store, None).0);
        let (inner, paginated_lister) =
            with_throttling(throttle_state, !use_opendal, inner, paginated_lister);

        Ok(ObjectStore {
            directory_store: directory_store.map(|store| (store, Arc::downgrade(&inner))),
            mutation_backend: (!use_opendal && params.http_connector.is_none()).then(|| {
                (
                    crate::object_store::MutationBackend::SinglePutGeneration {
                        use_version_id: false,
                    },
                    Arc::downgrade(&inner),
                )
            }),
            opendal_path_encoding: use_opendal.then(|| Arc::downgrade(&inner)),
            builtin_physical_store: Some((
                super::BuiltinPhysicalStoreKind::Azure,
                Arc::downgrade(&inner),
            )),
            inner,
            external_blob_inner: None,
            _external_blob_origin: None,
            local_dir_operations: None,
            local_fsync: false,
            scheme,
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
                .calculate_object_store_prefix(&base_path, params.storage_options())?,
            paginated_lister,
            native_s3_lister_backend: None,
            commit_handler_type: None,
        })
    }

    async fn new_backend(
        &self,
        base_path: Url,
        params: &ObjectStoreParams,
    ) -> Result<super::BackendConfig> {
        let scheme = base_path.scheme().to_string();
        if scheme != "az" && scheme != "abfss" {
            return Err(Error::invalid_input(format!(
                "Unsupported Azure scheme '{}', expected 'az' or 'abfss'",
                scheme
            )));
        }

        let block_size = params.block_size.unwrap_or(DEFAULT_CLOUD_BLOCK_SIZE);
        let mut storage_options =
            StorageOptions::new(params.storage_options().cloned().unwrap_or_default());
        storage_options.with_env_azure();

        let use_opendal = storage_options
            .0
            .get("use_opendal")
            .map(|v| str_is_truthy(v.as_str()))
            .unwrap_or(false);

        let accessor = params.get_accessor();
        let store_prefix =
            self.calculate_object_store_prefix(&base_path, params.storage_options())?;
        let throttle_state = shared_throttle_state(&store_prefix, params, Default::default())?;

        let (backend, directory_backend) = if use_opendal {
            reject_http_connector_for_opendal(params)?;
            let store = self
                .build_opendal_azure_store(&base_path, &storage_options)
                .await?;
            let backend = crate::storage::backend::object_store::from_object_store(Arc::new(
                store.clone(),
            )
                as Arc<dyn OSObjectStore>);
            let dir = crate::storage::backend::object_store::from_object_store(Arc::new(
                store.directory_view(),
            )
                as Arc<dyn OSObjectStore>);
            (backend, Some(dir))
        } else {
            let store = self
                .build_microsoft_azure_store(
                    &base_path,
                    &storage_options,
                    accessor,
                    throttle_state.as_ref(),
                    Transport::new(params.http_connector.as_ref()),
                )
                .await?;
            let backend = crate::storage::backend::object_store::from_object_store_with_pagination(
                store.clone() as Arc<dyn OSObjectStore>,
                store as Arc<dyn PaginatedListStore>,
            );
            (backend, None)
        };

        let directory_backend = directory_backend.map(|dir| {
            crate::object_store::throttle::with_backend_throttling(
                throttle_state.clone(),
                false,
                dir,
            )
        });
        let backend = crate::object_store::throttle::with_backend_throttling(
            throttle_state,
            !use_opendal,
            backend,
        );

        let mut backend_config = super::BackendConfig::new(backend, scheme);
        backend_config.directory_backend = directory_backend;
        backend_config.store_prefix = Some(store_prefix);
        backend_config.block_size = block_size;
        backend_config.has_explicit_block_size = params.block_size.is_some();
        backend_config.io_parallelism = DEFAULT_CLOUD_IO_PARALLELISM;
        backend_config.list_is_lexically_ordered = true;
        backend_config.mutation_backend = (!use_opendal && params.http_connector.is_none())
            .then_some(crate::object_store::MutationBackend::SinglePutGeneration {
                use_version_id: false,
            });
        backend_config.opendal_path_encoding = use_opendal;
        backend_config.builtin_physical_store = Some(super::BuiltinPhysicalStoreKind::Azure);
        Ok(backend_config)
    }

    fn calculate_object_store_prefix(
        &self,
        url: &Url,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        Self::calculate_object_store_prefix_with_env(url, storage_options, &ENV_OPTIONS.0)
    }
}

static ENV_OPTIONS: LazyLock<StorageOptions> = LazyLock::new(StorageOptions::from_env);

impl StorageOptions {
    /// Iterate over all environment variables, looking for anything related to Azure.
    fn from_env() -> Self {
        let mut opts = HashMap::<String, String>::new();
        for (os_key, os_value) in std::env::vars_os() {
            if let (Some(key), Some(value)) = (os_key.to_str(), os_value.to_str())
                && let Ok(config_key) = AzureConfigKey::from_str(&key.to_ascii_lowercase())
            {
                opts.insert(config_key.as_ref().to_string(), value.to_string());
            }
        }
        Self(opts)
    }

    /// Add values from the environment without overriding explicit options,
    /// including aliases, case variants, and empty-string values.
    pub fn with_env_azure(&mut self) {
        self.merge_env_options(&ENV_OPTIONS.0, |key| {
            AzureConfigKey::from_str(key)
                .ok()
                .map(|key| key.as_ref().to_string())
        });
    }

    /// Return options recognized by [`AzureConfigKey`], ignoring unknown keys.
    ///
    /// When aliases conflict, the exact canonical name (such as
    /// `azure_storage_account_name`) wins, followed by case variants of that name.
    /// Remaining ties use the lexicographically smallest original key. Empty
    /// values are preserved.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use lance_io::object_store::StorageOptions;
    /// use object_store::azure::AzureConfigKey;
    ///
    /// let options = StorageOptions(HashMap::from([
    ///     ("account_name".into(), "alias".into()),
    ///     ("azure_storage_account_name".into(), "canonical".into()),
    /// ]));
    /// assert_eq!(options.as_azure_options()[&AzureConfigKey::AccountName], "canonical");
    /// ```
    pub fn as_azure_options(&self) -> HashMap<AzureConfigKey, String> {
        self.as_cloud_options()
    }

    /// The account name as the rest of the stack reads it.
    ///
    /// Resolving it through [`Self::as_azure_options`] is what keeps the
    /// prefix naming the account the store connects to: that resolver takes
    /// keys in any case and settles conflicting spellings in the order it
    /// documents, and a prefix derived any other way can disagree with it.
    fn find_configured_storage_account(map: &HashMap<String, String>) -> Option<String> {
        Self(map.clone())
            .as_azure_options()
            .remove(&AzureConfigKey::AccountName)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::object_store::test_utils::RecordingConnector;
    use crate::object_store::test_utils::StaticMockStorageOptionsProvider;
    use crate::object_store::{ObjectStoreParams, ObjectStoreRegistry, StorageOptionsAccessor};
    use std::collections::HashMap;

    #[tokio::test]
    async fn test_opendal_azure_uses_dataset_path_once() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::any())
            .respond_with(wiremock::ResponseTemplate::new(404))
            .mount(&server)
            .await;

        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("use_opendal".to_string(), "true".to_string()),
                    ("account_name".to_string(), "testaccount".to_string()),
                    ("account_key".to_string(), "dGVzdA==".to_string()),
                    ("endpoint".to_string(), server.uri()),
                ]),
            ))),
            ..Default::default()
        };
        let (store, base) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            "az://container/prefix/table.lance",
            &params,
        )
        .await
        .unwrap();
        assert_eq!(base.as_ref(), "prefix/table.lance");
        // The object is missing; only the key the request names matters.
        let _ = store.exists(&base.join("probe")).await;

        let requests = server.received_requests().await.unwrap();
        assert!(!requests.is_empty());
        for request in requests {
            let path = request.url.path().to_string();
            assert_eq!(path, "/container/prefix/table.lance/probe");
        }
    }

    #[rstest::rstest]
    #[case::canonical("azure_storage_account_name", "account_name")]
    #[case::canonical_over_case_variant("azure_storage_account_name", "AZURE_STORAGE_ACCOUNT_NAME")]
    #[case::canonical_case_tie("AZURE_STORAGE_ACCOUNT_NAME", "Azure_Storage_Account_Name")]
    #[case::case_variant_over_alias("AZURE_STORAGE_ACCOUNT_NAME", "account_name")]
    #[case::lexical_alias("ACCOUNT_NAME", "account_name")]
    fn test_storage_options_alias_precedence(
        #[case] preferred_key: &str,
        #[case] conflicting_key: &str,
        #[values("preferred", "")] preferred_value: &str,
        #[values(false, true)] is_reversed: bool,
    ) {
        // Exercise fresh hash seeds as well as both insertion orders.
        for _ in 0..16 {
            let mut entries = [
                (preferred_key.to_string(), preferred_value.to_string()),
                (conflicting_key.to_string(), "conflicting".to_string()),
                ("lance_custom_option".to_string(), "ignored".to_string()),
            ];
            if is_reversed {
                entries.reverse();
            }
            let options = StorageOptions(HashMap::from(entries));
            assert_eq!(
                options.as_azure_options(),
                HashMap::from([(AzureConfigKey::AccountName, preferred_value.to_string())])
            );
            // The store prefix has to name the account the store connects to.
            assert_eq!(
                StorageOptions::find_configured_storage_account(&options.0),
                Some(preferred_value.to_string())
            );
        }
    }

    #[tokio::test]
    async fn test_use_opendal_flag() {
        let provider = AzureBlobStoreProvider;
        let url = Url::parse("az://test-container/path").unwrap();
        let params_with_flag = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("use_opendal".to_string(), "true".to_string()),
                    ("account_name".to_string(), "test_account".to_string()),
                    (
                        "endpoint".to_string(),
                        "https://test_account.blob.core.windows.net".to_string(),
                    ),
                    (
                        "account_key".to_string(),
                        "dGVzdF9hY2NvdW50X2tleQ==".to_string(),
                    ),
                ]),
            ))),
            ..Default::default()
        };

        let store = provider
            .new_store(url.clone(), &params_with_flag)
            .await
            .unwrap();
        assert_eq!(store.scheme, "az");
        let inner_desc = store.inner.to_string();
        assert!(
            inner_desc.contains("Opendal") && inner_desc.contains("azblob"),
            "az:// with use_opendal=true should use OpenDAL Azblob, got: {}",
            inner_desc
        );
    }

    #[tokio::test]
    async fn test_dynamic_azure_credentials_provider() {
        let accessor = Arc::new(StorageOptionsAccessor::with_provider(Arc::new(
            StaticMockStorageOptionsProvider {
                options: HashMap::from([(
                    "azure_storage_sas_token".to_string(),
                    "?sv=2022-11-02&sp=rl&sig=test".to_string(),
                )]),
            },
        )));

        let credentials = build_dynamic_credential_provider::<AzureCredential>(Some(accessor))
            .await
            .expect("dynamic azure credentials should build")
            .expect("expected credential provider")
            .get_credential()
            .await
            .expect("expected azure credential");

        match credentials.as_ref() {
            AzureCredential::SASToken(pairs) => {
                assert!(
                    pairs
                        .iter()
                        .any(|(key, value)| key == "sig" && value == "test")
                );
            }
            other => panic!("expected SAS token, got {other:?}"),
        }
    }

    #[test]
    fn test_find_configured_storage_account() {
        assert_eq!(
            Some("myaccount".to_string()),
            StorageOptions::find_configured_storage_account(&HashMap::from_iter(
                [
                    ("access_key".to_string(), "myaccesskey".to_string()),
                    (
                        "azure_storage_account_name".to_string(),
                        "myaccount".to_string()
                    )
                ]
                .into_iter()
            ))
        );
    }

    /// Mixed-case keys name an account for every other parser, so the prefix
    /// has to resolve one from them as well.
    #[rstest::rstest]
    #[case::canonical_upper(&[("AZURE_STORAGE_ACCOUNT_NAME", "myaccount")])]
    #[case::alias_upper(&[("ACCOUNT_NAME", "myaccount")])]
    #[case::alias_mixed(&[("Account_Name", "myaccount")])]
    fn test_find_configured_storage_account_ignores_key_case(#[case] options: &[(&str, &str)]) {
        let options: HashMap<String, String> = options
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect();
        assert_eq!(
            Some("myaccount".to_string()),
            StorageOptions::find_configured_storage_account(&options)
        );
    }

    #[test]
    fn test_calculate_object_store_prefix_from_url_and_options() {
        let provider = AzureBlobStoreProvider;
        let options = HashMap::from_iter([("account_name".to_string(), "bob".to_string())]);
        assert_eq!(
            "az$container@bob",
            provider
                .calculate_object_store_prefix(
                    &Url::parse("az://container/path").unwrap(),
                    Some(&options)
                )
                .unwrap()
        );
    }

    #[test]
    fn test_calculate_object_store_prefix_from_url_and_ignored_options() {
        let provider = AzureBlobStoreProvider;
        let options = HashMap::from_iter([("account_name".to_string(), "bob".to_string())]);
        assert_eq!(
            "az$container@account",
            provider
                .calculate_object_store_prefix(
                    &Url::parse("az://container@account.dfs.core.windows.net/path").unwrap(),
                    Some(&options)
                )
                .unwrap()
        );
    }

    #[test]
    fn test_calculate_object_store_prefix_from_url_short_account() {
        let provider = AzureBlobStoreProvider;
        let options = HashMap::from_iter([("account_name".to_string(), "bob".to_string())]);
        assert_eq!(
            "az$container@account",
            provider
                .calculate_object_store_prefix(
                    &Url::parse("az://container@account/path").unwrap(),
                    Some(&options)
                )
                .unwrap()
        );
    }

    /// A prefix for a URI without an account in it, from an upper-case key.
    #[test]
    fn test_calculate_object_store_prefix_from_upper_case_account_key() {
        let options = HashMap::from_iter([("ACCOUNT_NAME".to_string(), "bob".to_string())]);
        assert_eq!(
            "az$container@bob",
            AzureBlobStoreProvider::calculate_object_store_prefix_with_env(
                &Url::parse("az://container/path").unwrap(),
                Some(&options),
                &HashMap::new(),
            )
            .unwrap()
        );
    }

    #[test]
    fn test_fail_to_calculate_object_store_prefix_from_url() {
        let options = HashMap::from_iter([("access_key".to_string(), "myaccesskey".to_string())]);
        let expected = "Invalid user input: Unable to find object store prefix: no Azure account name in URI, and no storage account configured.";
        let result = AzureBlobStoreProvider::calculate_object_store_prefix_with_env(
            &Url::parse("az://container/path").unwrap(),
            Some(&options),
            &HashMap::new(),
        )
        .expect_err("expected error")
        .to_string();
        assert_eq!(expected, &result[..expected.len()]);
    }

    // --- abfss:// tests ---

    #[test]
    fn test_abfss_extract_path() {
        let provider = AzureBlobStoreProvider;
        let url = Url::parse("abfss://myfs@myaccount.dfs.core.windows.net/path/to/dataset.lance")
            .unwrap();
        let path = provider.extract_path(&url).unwrap();
        assert_eq!(
            path,
            object_store::path::Path::from("path/to/dataset.lance")
        );
    }

    #[test]
    fn test_calculate_abfss_prefix() {
        let provider = AzureBlobStoreProvider;
        let url = Url::parse("abfss://myfs@myaccount.dfs.core.windows.net/path/to/data").unwrap();
        let prefix = provider.calculate_object_store_prefix(&url, None).unwrap();
        assert_eq!(prefix, "abfss$myfs@myaccount");
    }

    #[test]
    fn test_calculate_abfss_prefix_ignores_storage_options() {
        let provider = AzureBlobStoreProvider;
        let options =
            HashMap::from_iter([("account_name".to_string(), "other_account".to_string())]);
        let url = Url::parse("abfss://myfs@myaccount.dfs.core.windows.net/path").unwrap();
        let prefix = provider
            .calculate_object_store_prefix(&url, Some(&options))
            .unwrap();
        assert_eq!(prefix, "abfss$myfs@myaccount");
    }

    #[tokio::test]
    async fn test_abfss_default_uses_microsoft_builder() {
        use crate::object_store::StorageOptionsAccessor;
        let provider = AzureBlobStoreProvider;
        let url = Url::parse("abfss://testfs@testaccount.dfs.core.windows.net/data").unwrap();
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("account_name".to_string(), "testaccount".to_string()),
                    ("account_key".to_string(), "dGVzdA==".to_string()),
                ]),
            ))),
            ..Default::default()
        };

        let store = provider.new_store(url, &params).await.unwrap();
        assert_eq!(store.scheme, "abfss");
        assert!(!store.is_local());
        assert!(store.is_cloud());
        let inner_desc = store.inner.to_string();
        assert!(
            inner_desc.contains("MicrosoftAzure"),
            "abfss:// without use_opendal should use MicrosoftAzureBuilder, got: {}",
            inner_desc
        );
        assert!(
            store.paginated_lister.is_some(),
            "the native store pages an ADLS Gen2 account by continuation token"
        );
    }

    #[tokio::test]
    async fn test_a_blob_container_is_paged() {
        use crate::object_store::StorageOptionsAccessor;
        let provider = AzureBlobStoreProvider;
        let url = Url::parse("az://container@testaccount.blob.core.windows.net/data").unwrap();
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("account_name".to_string(), "testaccount".to_string()),
                    ("account_key".to_string(), "dGVzdA==".to_string()),
                ]),
            ))),
            ..Default::default()
        };

        let store = provider.new_store(url, &params).await.unwrap();
        assert!(store.paginated_lister.is_some());
    }

    #[tokio::test]
    async fn test_unsupported_scheme_rejected() {
        use crate::object_store::StorageOptionsAccessor;
        let provider = AzureBlobStoreProvider;
        let url = Url::parse("wasbs://container@myaccount.blob.core.windows.net/path").unwrap();
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("account_name".to_string(), "myaccount".to_string()),
                    ("account_key".to_string(), "dGVzdA==".to_string()),
                ]),
            ))),
            ..Default::default()
        };

        let err = provider
            .new_store(url, &params)
            .await
            .expect_err("expected error for unsupported scheme");
        assert!(
            err.to_string().contains("Unsupported Azure scheme"),
            "unexpected error: {}",
            err
        );
    }

    #[rstest::rstest]
    #[case::blob("az://container/path/dataset.lance", "az", "azblob")]
    #[case::adls(
        "abfss://testfs@testaccount.dfs.core.windows.net/path/dataset.lance",
        "abfss",
        "azdls"
    )]
    #[tokio::test]
    async fn test_azure_uris_construct_opendal_store(
        #[case] uri: &str,
        #[case] expected_scheme: &str,
        #[case] expected_backend: &str,
    ) {
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("use_opendal".to_string(), "true".to_string()),
                    ("account_name".to_string(), "testaccount".to_string()),
                    ("account_key".to_string(), "dGVzdA==".to_string()),
                    (
                        "azure_endpoint".to_string(),
                        "https://testaccount.blob.core.windows.net".to_string(),
                    ),
                ]),
            ))),
            ..Default::default()
        };

        let (store, path) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            uri,
            &params,
        )
        .await
        .unwrap();
        assert_eq!(store.scheme, expected_scheme);
        assert_eq!(path.as_ref(), "path/dataset.lance");
        assert!(!store.is_local());
        assert!(store.is_cloud());
        let inner_desc = store.inner.to_string();
        assert!(
            inner_desc.contains("Opendal") && inner_desc.contains(expected_backend),
            "{uri} with use_opendal=true should use {expected_backend}, got: {inner_desc}"
        );
    }

    #[test]
    fn test_azdls_capabilities_differ_from_azblob() {
        let common_opts = StorageOptions(HashMap::from([
            ("account_name".to_string(), "testaccount".to_string()),
            ("account_key".to_string(), "dGVzdA==".to_string()),
            (
                "endpoint".to_string(),
                "https://testaccount.blob.core.windows.net".to_string(),
            ),
        ]));

        // Build az:// operator (uses Azblob backend)
        let az_url = Url::parse("az://test-container/path").unwrap();
        let az_operator =
            AzureBlobStoreProvider::build_opendal_operator(&az_url, &common_opts).unwrap();

        // Build abfss:// operator (uses Azdls backend)
        let abfss_url = Url::parse("abfss://testfs@testaccount.dfs.core.windows.net/data").unwrap();
        let abfss_operator =
            AzureBlobStoreProvider::build_opendal_operator(&abfss_url, &common_opts).unwrap();

        let azblob_cap = az_operator.info().capability();
        let azdls_cap = abfss_operator.info().capability();

        // Both support basic operations
        assert!(azblob_cap.read);
        assert!(azdls_cap.read);
        assert!(azblob_cap.write);
        assert!(azdls_cap.write);
        assert!(azblob_cap.list);
        assert!(azdls_cap.list);

        // Azdls supports rename and create_dir (HNS features); Azblob does not
        assert!(azdls_cap.rename, "Azdls should support rename");
        assert!(azdls_cap.create_dir, "Azdls should support create_dir");
        assert!(!azblob_cap.rename, "Azblob should not support rename");
    }

    #[rstest::rstest]
    #[case::az_with_account_option(
        "az://container/path/dataset.lance",
        Some("account"),
        "account.blob.core.windows.net/container",
        "path/dataset.lance"
    )]
    #[case::az_with_blob_authority(
        "az://container@account.blob.core.windows.net/path/dataset.lance",
        None,
        "account.blob.core.windows.net/container",
        "path/dataset.lance"
    )]
    #[case::az_with_dfs_authority(
        "az://container@account.dfs.core.windows.net/path/dataset.lance",
        None,
        "account.blob.core.windows.net/container",
        "path/dataset.lance"
    )]
    #[case::abfss_with_account_option(
        "abfss://filesystem/path/dataset.lance",
        Some("account"),
        "account.blob.core.windows.net/filesystem",
        "path/dataset.lance"
    )]
    #[case::abfss_with_adls_authority(
        "abfss://filesystem@account.dfs.core.windows.net/path/dataset.lance",
        None,
        "account.blob.core.windows.net/filesystem",
        "path/dataset.lance"
    )]
    #[case::abfss_with_fabric_authority(
        "abfss://workspace@onelake.dfs.fabric.microsoft.com/lakehouse.lakehouse/Files/dataset.lance",
        None,
        "onelake.blob.fabric.microsoft.com/workspace",
        "lakehouse.lakehouse/Files/dataset.lance"
    )]
    #[case::abfss_with_fabric_guids(
        concat!(
            "abfss://11111111-1111-4111-8111-111111111111@onelake.dfs.fabric.microsoft.com/",
            "22222222-2222-4222-8222-222222222222/Files/dataset.lance"
        ),
        None,
        "onelake.blob.fabric.microsoft.com/11111111-1111-4111-8111-111111111111",
        "22222222-2222-4222-8222-222222222222/Files/dataset.lance"
    )]
    #[tokio::test]
    async fn test_azure_store_opens_its_clients_with_the_given_http_connector(
        #[case] uri: &str,
        #[case] account_name: Option<&str>,
        #[case] expected_authority_and_container: &str,
        #[case] expected_path: &str,
    ) {
        let connector = Arc::new(RecordingConnector::default());
        let mut options = HashMap::from([("azure_skip_signature".to_string(), "true".to_string())]);
        if let Some(account_name) = account_name {
            options.insert(
                "azure_storage_account_name".to_string(),
                account_name.to_string(),
            );
        }
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            http_connector: Some(connector.clone()),
            ..Default::default()
        };

        let (store, path) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            uri,
            &params,
        )
        .await
        .unwrap();
        assert_eq!(path.as_ref(), expected_path);
        assert!(
            store
                .read_for_generation_update(&path)
                .await
                .unwrap()
                .is_none()
        );
        assert!(!store.exists(&path).await.unwrap());
        assert!(connector.connects.load(std::sync::atomic::Ordering::SeqCst) >= 1);
        assert_eq!(
            connector.requests.lock().unwrap().as_slice(),
            &[format!(
                "https://{expected_authority_and_container}/{expected_path}"
            )]
        );
    }

    #[rstest::rstest]
    #[case::abfs("abfs://filesystem@account.dfs.core.windows.net/dataset.lance", "abfs")]
    #[case::adl("adl://container/dataset.lance", "adl")]
    #[case::blob_https(
        "https://account.blob.core.windows.net/container/dataset.lance",
        "https"
    )]
    #[case::adls_https(
        "https://account.dfs.core.windows.net/filesystem/dataset.lance",
        "https"
    )]
    #[case::fabric_https(
        "https://onelake.dfs.fabric.microsoft.com/workspace/lakehouse.lakehouse/Files/dataset.lance",
        "https"
    )]
    #[tokio::test]
    async fn test_azure_dataset_uri_rejects_unregistered_scheme(
        #[case] uri: &str,
        #[case] scheme: &str,
    ) {
        let error = ObjectStore::from_uri(uri).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains(&format!(
                "No object store provider found for scheme: '{scheme}'"
            )),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_azure_dataset_uri_rejects_bare_account_authority() {
        let uri = "az://container@account/dataset.lance";
        let error = ObjectStore::from_uri(uri).await.unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(
            error.to_string().contains(&format!(
                "URL did not match any known pattern for scheme: {uri}"
            )),
            "{error}"
        );
    }
}
