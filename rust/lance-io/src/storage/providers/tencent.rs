// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use opendal::{Operator, services::Cos};
use url::Url;

use crate::storage::backend::opendal::OpendalBackend;
use crate::storage::dynamic_opendal::DynamicOpendalBackend;
use crate::storage::{
    CommitHandlerType, DEFAULT_CLOUD_BLOCK_SIZE, DEFAULT_CLOUD_IO_PARALLELISM, StorageOptions,
    StorageParams, StorageProvider,
};
use lance_core::error::{Error, Result};

use super::opendal::finish_opendal_store;

#[derive(Default, Debug)]
pub struct TencentStoreProvider;

impl TencentStoreProvider {
    fn base_cos_options(
        base_path: &Url,
        storage_options: &StorageOptions,
    ) -> Result<HashMap<String, String>> {
        let bucket = base_path
            .host_str()
            .ok_or_else(|| Error::invalid_input("Tencent COS URL must contain bucket name"))?;

        // Snapshot environment defaults. Explicit storage options (including
        // credentials vended by a namespace) take precedence over them.
        let vars: HashMap<_, _> = std::env::vars().collect();
        let mut options = HashMap::new();
        for prefix in ["TENCENTCLOUD_", "COS_"] {
            for (key, value) in &vars {
                if let Some(key) = key.strip_prefix(prefix) {
                    options.insert(key.to_ascii_lowercase(), value.clone());
                }
            }
        }
        options.extend(storage_options.0.clone());
        crate::storage::dynamic_opendal::remove_protected_keys(&mut options, &["bucket", "root"]);
        options.insert("bucket".to_string(), bucket.to_string());
        // The URI supplies the object path, not a second OpenDAL root.
        options.insert("root".to_string(), "/".to_string());
        Ok(options)
    }

    fn normalize_cos_config(options: &HashMap<String, String>) -> Result<HashMap<String, String>> {
        let mut config = options.clone();
        // COS namespaces commonly vend a region instead of an endpoint.
        // Prefer the explicitly supplied location over ambient defaults.
        if let Some(endpoint) = config.remove("cos_endpoint") {
            config.insert("endpoint".to_string(), endpoint);
        } else if let Some(region) = config.remove("cos_region").or_else(|| {
            if config.contains_key("endpoint") {
                None
            } else {
                config.remove("region")
            }
        }) {
            if region.is_empty()
                || region.len() > 63
                || !region.as_bytes()[0].is_ascii_alphanumeric()
                || !region.as_bytes()[region.len() - 1].is_ascii_alphanumeric()
                || !region
                    .bytes()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
            {
                return Err(Error::invalid_input("COS region must be a valid DNS label"));
            }
            config.insert(
                "endpoint".to_string(),
                format!("https://cos.{region}.myqcloud.com"),
            );
        }

        if !config.contains_key("endpoint") {
            return Err(Error::invalid_input(
                "COS endpoint or region is required. Provide cos_endpoint or cos_region in storage options, or set COS_ENDPOINT",
            ));
        }

        // Explicit session tokens override the environment. Without one,
        // preserve the documented environment-based configuration.
        let secret_id = config.remove("cos_secret_id");
        let secret_key = config.remove("cos_secret_key");
        let token = config.remove("cos_security_token");
        match (secret_id, secret_key) {
            (Some(id), Some(key)) => {
                config.insert("secret_id".to_string(), id);
                config.insert("secret_key".to_string(), key);
                if token.is_some() {
                    config.insert("disable_config_load".to_string(), "true".to_string());
                }
            }
            (None, None) => {}
            _ => {
                return Err(Error::invalid_input(
                    "COS secret ID and secret key must be supplied together",
                ));
            }
        }
        if let Some(token) = token.or_else(|| config.remove("token")) {
            config.insert("security_token".to_string(), token);
        }
        if let Some(enable_versioning) = config.remove("cos_enable_versioning") {
            config.insert("enable_versioning".to_string(), enable_versioning);
        }
        Ok(config)
    }

    fn build_cos_store(config: HashMap<String, String>) -> Result<OpendalBackend> {
        let storage_options = StorageOptions(config);
        let max_retries = storage_options.client_max_retries();
        let operator = Operator::from_iter::<Cos>(storage_options.0)
            .map_err(|e| Error::invalid_input(format!("Failed to create COS operator: {e:?}")))?;
        Ok(finish_opendal_store(operator, max_retries))
    }
}

#[lance_derive::async_trait]
impl StorageProvider for TencentStoreProvider {
    fn builtin_physical_provider_token(&self) -> Option<super::BuiltinPhysicalProviderToken> {
        Some(super::BuiltinPhysicalProviderToken::new(
            super::BuiltinPhysicalStoreKind::Tencent,
        ))
    }
    fn calculate_storage_prefix(
        &self,
        url: &Url,
        _storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        let scheme = if url.scheme() == "cosn" {
            "cos"
        } else {
            url.scheme()
        };
        Ok(format!("{scheme}${}", url.authority()))
    }

    async fn new_backend(
        &self,
        base_path: Url,
        params: &StorageParams,
    ) -> Result<super::BackendConfig> {
        let block_size = params.block_size.unwrap_or(DEFAULT_CLOUD_BLOCK_SIZE);
        let storage_options =
            StorageOptions::new(params.storage_options().cloned().unwrap_or_default());
        let base_options = Self::base_cos_options(&base_path, &storage_options)?;
        let accessor = params.get_accessor();
        let ordered = params.list_is_lexically_ordered.unwrap_or(true);
        let inner: Arc<dyn crate::storage::StorageBackend> =
            if let Some(accessor) = accessor.filter(|a| a.has_provider()) {
                let dynamic = DynamicOpendalBackend::new(
                    format!("cos:{base_path}"),
                    base_options,
                    accessor,
                    Self::normalize_cos_config,
                    Self::build_cos_store,
                )
                .with_protected_keys(["bucket", "root"]);
                Arc::new(
                    dynamic
                        .with_ordered_list(ordered)
                        .with_constant_parts(params.use_constant_size_upload_parts),
                )
            } else {
                let store = Self::build_cos_store(Self::normalize_cos_config(&base_options)?)?;
                Arc::new(
                    store
                        .with_ordered_list(ordered)
                        .with_constant_parts(params.use_constant_size_upload_parts),
                )
            };

        let mut url = base_path;
        if !url.path().ends_with('/') {
            url.set_path(&format!("{}/", url.path()));
        }

        let mut config = super::BackendConfig::new(inner, "cos");

        config.store_prefix = Some(self.calculate_storage_prefix(&url, params.storage_options())?);
        config.block_size = block_size;
        config.has_explicit_block_size = params.block_size.is_some();
        config.io_parallelism = DEFAULT_CLOUD_IO_PARALLELISM;
        config.use_constant_size_upload_parts = params.use_constant_size_upload_parts;
        config.commit_handler_type = Some(CommitHandlerType::TencentCos);
        config.opendal_path_encoding = true;
        config.builtin_physical_store = Some(super::BuiltinPhysicalStoreKind::Tencent);
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::providers::StorageRegistry;
    use crate::storage::{
        Error as StorageError, Path, StorageOptionsAccessor, StorageOptionsProvider,
        WriteCondition, WritePayload,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn vended_options() -> HashMap<String, String> {
        HashMap::from([
            ("cos_region".to_string(), "ap-shanghai".to_string()),
            ("cos_secret_id".to_string(), "test-id".to_string()),
            ("cos_secret_key".to_string(), "test-key".to_string()),
            ("cos_security_token".to_string(), "test-token".to_string()),
        ])
    }

    #[test]
    fn test_vended_cos_options_override_environment() {
        let mut options = HashMap::from([
            (
                "endpoint".to_string(),
                "https://cos.ap-beijing.myqcloud.com".to_string(),
            ),
            ("secret_id".to_string(), "ambient-id".to_string()),
            ("secret_key".to_string(), "ambient-key".to_string()),
            ("security_token".to_string(), "ambient-token".to_string()),
        ]);
        options.extend(vended_options());
        let config = TencentStoreProvider::normalize_cos_config(&options).unwrap();
        assert_eq!(config["endpoint"], "https://cos.ap-shanghai.myqcloud.com");
        assert_eq!(config["secret_id"], "test-id");
        assert_eq!(config["secret_key"], "test-key");
        assert_eq!(config["security_token"], "test-token");
        assert_eq!(config["disable_config_load"], "true");

        options.remove("cos_security_token");
        let config = TencentStoreProvider::normalize_cos_config(&options).unwrap();
        assert_eq!(config["security_token"], "ambient-token");

        options.insert(
            "cos_endpoint".to_string(),
            "https://cos.example.com".to_string(),
        );
        let config = TencentStoreProvider::normalize_cos_config(&options).unwrap();
        assert_eq!(config["endpoint"], "https://cos.example.com");
    }

    #[test]
    fn test_invalid_cos_region_and_partial_credentials() {
        let mut options = vended_options();
        options.insert(
            "cos_region".to_string(),
            "ap-shanghai.example.com".to_string(),
        );
        let error = TencentStoreProvider::normalize_cos_config(&options).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("valid DNS label"));

        let mut options = vended_options();
        options.remove("cos_secret_key");
        let error = TencentStoreProvider::normalize_cos_config(&options).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("must be supplied together"));
    }

    #[tokio::test]
    async fn test_cosn_alias_preserves_cos_commit_policy() {
        let registry = StorageRegistry::default();
        let options = vended_options();
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options.clone(),
            ))),
            ..Default::default()
        };
        let uri = "cosn://bucket-123456789/dataset";
        let store = registry
            .new_store(Url::parse(uri).unwrap(), &params)
            .await
            .unwrap();
        assert_eq!(store.scheme, "cos");
        assert_eq!(
            store.commit_handler_type(),
            Some(CommitHandlerType::TencentCos)
        );
        assert_eq!(
            registry
                .calculate_storage_prefix(uri, Some(&options))
                .unwrap(),
            registry
                .calculate_storage_prefix("cos://bucket-123456789/dataset", Some(&options))
                .unwrap()
        );
    }

    #[derive(Debug, Default)]
    struct RotatingCosCredentials(AtomicUsize);

    #[lance_derive::async_trait]
    impl StorageOptionsProvider for RotatingCosCredentials {
        async fn fetch_storage_options(&self) -> Result<Option<HashMap<String, String>>> {
            let mut options = vended_options();
            let version = self.0.fetch_add(1, Ordering::Relaxed);
            options.insert(
                "cos_security_token".to_string(),
                format!("test-token-{version}"),
            );
            Ok(Some(options))
        }

        fn provider_id(&self) -> String {
            "rotating-cos-test".to_string()
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn cos_rejects_conditional_create_before_io(#[values(false, true)] dynamic: bool) {
        let server = wiremock::MockServer::start().await;
        let mut options = vended_options();
        options.insert("cos_endpoint".into(), server.uri());
        let accessor = if dynamic {
            StorageOptionsAccessor::with_initial_and_provider(
                options,
                Arc::new(RotatingCosCredentials::default()),
            )
        } else {
            StorageOptionsAccessor::with_static_options(options)
        };
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(accessor)),
            ..Default::default()
        };
        let store = StorageRegistry::default()
            .new_store("cos://bucket-123456789/dataset".parse().unwrap(), &params)
            .await
            .unwrap();
        let backend = store.backend();
        let from = Path::from("source");
        let to = Path::from("target");
        let payload = || WritePayload::from_static(b"new");
        let create = WriteCondition::Create;
        for result in [
            store.put_if_absent(&to, payload()).await,
            store
                .put_payload_opts(&to, payload(), create.clone())
                .await
                .map(drop),
            store.copy_if_not_exists(&from, &to).await,
            backend
                .write(&to, payload(), create.clone())
                .await
                .map(drop),
            backend.copy(&from, &to, create.clone()).await,
            backend.writer(&to, create.clone()).await.map(drop),
            backend.rename(&from, &to, create).await,
        ] {
            assert!(
                matches!(result, Err(StorageError::NotSupported { .. })),
                "{result:?}"
            );
        }
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_dynamic_cos_store_refreshes_vended_credentials() {
        let accessor = Arc::new(StorageOptionsAccessor::with_provider(Arc::new(
            RotatingCosCredentials::default(),
        )));
        let base = TencentStoreProvider::base_cos_options(
            &Url::parse("cosn://bucket-123456789/dataset").unwrap(),
            &StorageOptions(HashMap::new()),
        )
        .unwrap();
        let store = DynamicOpendalBackend::new(
            "cos",
            base,
            accessor.clone(),
            TencentStoreProvider::normalize_cos_config,
            TencentStoreProvider::build_cos_store,
        )
        .with_protected_keys(["bucket", "root"]);
        let initial = store.current_store().await.unwrap();
        assert!(Arc::ptr_eq(&initial, &store.current_store().await.unwrap()));
        accessor.refresh_storage_options().await.unwrap();
        let refreshed = store.current_store().await.unwrap();
        assert!(!Arc::ptr_eq(&initial, &refreshed));
        assert!(Arc::ptr_eq(
            &refreshed,
            &store.current_store().await.unwrap()
        ));
    }
}
