// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, str::FromStr, sync::Arc};

#[cfg(test)]
use std::time::Duration;

use crate::object_store::directory_markers::MarkerConnector;
use object_store::list::PaginatedListStore;
use object_store::{
    ClientOptions, CredentialProvider, ObjectStore as OSObjectStore, Result as ObjectStoreResult,
    client::{HttpClient, HttpConnector, HttpRequestBody, ReqwestConnector},
};
use opendal::{Operator, services::Gcs};
use reqsign_core::{Context as ReqsignContext, HttpSend, OsEnv, ProvideCredential};
use reqsign_file_read_tokio::TokioFileRead;
use reqsign_google::{Credential as ReqsignCredential, FileCredentialProvider};
use tokio::sync::RwLock;

use object_store::{
    StaticCredentialProvider,
    gcp::{GcpCredential, GoogleCloudStorage, GoogleCloudStorageBuilder, GoogleConfigKey},
};
use url::Url;

use crate::object_store::{
    DEFAULT_CLOUD_BLOCK_SIZE, DEFAULT_CLOUD_IO_PARALLELISM, DEFAULT_MAX_IOP_SIZE, ObjectStore,
    ObjectStoreParams, ObjectStoreProvider, StorageOptions, StorageOptionsAccessor,
    dynamic_credentials::build_dynamic_credential_provider,
    storage_options::find_option,
    throttle::{
        AimdThrottleState, Transport, cloud_http_connector, reject_http_connector_for_opendal,
        shared_throttle_state, with_throttling,
    },
};
use lance_core::error::{Error, Result};
use lance_core::utils::parse::str_is_truthy;

use super::opendal::finish_opendal_store;

#[derive(Default, Debug)]
pub struct GcsStoreProvider;

#[derive(Debug)]
struct ObjectStoreHttpSend {
    client: HttpClient,
}

impl HttpSend for ObjectStoreHttpSend {
    async fn http_send(
        &self,
        request: http::Request<bytes::Bytes>,
    ) -> reqsign_core::Result<http::Response<bytes::Bytes>> {
        let (parts, body) = request.into_parts();
        let request = http::Request::from_parts(parts, HttpRequestBody::from(body));
        let response = self.client.execute(request).await.map_err(|source| {
            reqsign_core::Error::unexpected("failed to send Google workload identity HTTP request")
                .with_source(source)
        })?;
        let (parts, body) = response.into_parts();
        let body = body.bytes().await.map_err(|source| {
            reqsign_core::Error::unexpected("failed to read Google workload identity HTTP response")
                .with_source(source)
        })?;
        Ok(http::Response::from_parts(parts, body))
    }
}

#[derive(Debug)]
struct WorkloadIdentityCredentialProvider {
    provider: FileCredentialProvider,
    context: ReqsignContext,
    cached_credential: RwLock<Option<ReqsignCredential>>,
}

impl WorkloadIdentityCredentialProvider {
    fn new(application_credentials_path: String, http_client: HttpClient) -> Self {
        let context = ReqsignContext::new()
            .with_file_read(TokioFileRead)
            .with_http_send(ObjectStoreHttpSend {
                client: http_client,
            })
            .with_env(OsEnv);
        Self {
            provider: FileCredentialProvider::new(application_credentials_path),
            context,
            cached_credential: RwLock::new(None),
        }
    }
}

fn usable_gcp_credential(credential: &ReqsignCredential) -> Option<GcpCredential> {
    credential
        .token
        .as_ref()
        .filter(|_| credential.has_valid_token())
        .map(|token| GcpCredential {
            bearer: token.access_token.clone(),
        })
}

fn workload_identity_error(
    source: impl std::error::Error + Send + Sync + 'static,
) -> object_store::Error {
    object_store::Error::Generic {
        store: "GCS workload identity credentials",
        source: Box::new(source),
    }
}

#[lance_derive::async_trait]
impl CredentialProvider for WorkloadIdentityCredentialProvider {
    type Credential = GcpCredential;

    async fn get_credential(&self) -> ObjectStoreResult<Arc<Self::Credential>> {
        if let Some(credential) = self
            .cached_credential
            .read()
            .await
            .as_ref()
            .and_then(usable_gcp_credential)
        {
            return Ok(Arc::new(credential));
        }

        let mut cached_credential = self.cached_credential.write().await;
        if let Some(credential) = cached_credential.as_ref().and_then(usable_gcp_credential) {
            return Ok(Arc::new(credential));
        }

        let credential = self
            .provider
            .provide_credential(&self.context)
            .await
            .map_err(workload_identity_error)?
            .ok_or_else(|| {
                workload_identity_error(std::io::Error::other(
                    "application credentials did not provide a Google access token",
                ))
            })?;
        let gcp_credential = usable_gcp_credential(&credential).ok_or_else(|| {
            workload_identity_error(std::io::Error::other(
                "application credentials provided an expired or unusable Google access token",
            ))
        })?;
        *cached_credential = Some(credential);
        Ok(Arc::new(gcp_credential))
    }
}

#[derive(serde::Deserialize)]
struct ApplicationCredentialKind {
    #[serde(rename = "type")]
    credential_type: String,
}

struct GcsClientOptions {
    object_requests: ClientOptions,
    credential_requests: ClientOptions,
}

fn gcs_client_options(storage_options: &StorageOptions) -> Result<GcsClientOptions> {
    let mut object_requests = storage_options.client_options()?;
    // headers.* options are scoped to object requests and may contain secrets. Credential
    // exchanges can target unrelated identity endpoints, so only share typed client settings.
    let mut credential_requests = object_requests
        .clone()
        .with_default_headers(Default::default());
    for (key, value) in storage_options.as_gcs_options() {
        if let GoogleConfigKey::Client(key) = key {
            object_requests = object_requests.with_config(key, value.clone());
            credential_requests = credential_requests.with_config(key, value);
        }
    }
    Ok(GcsClientOptions {
        object_requests,
        credential_requests,
    })
}

fn workload_identity_credential_provider(
    storage_options: &StorageOptions,
    client_options: &ClientOptions,
) -> Result<Option<Arc<dyn CredentialProvider<Credential = GcpCredential>>>> {
    let gcs_options = storage_options.as_gcs_options();
    if gcs_options.contains_key(&GoogleConfigKey::ServiceAccount)
        || gcs_options.contains_key(&GoogleConfigKey::ServiceAccountKey)
    {
        return Ok(None);
    }

    let Some(application_credentials_path) =
        gcs_options.get(&GoogleConfigKey::ApplicationCredentials)
    else {
        return Ok(None);
    };
    let Ok(contents) = std::fs::read(application_credentials_path) else {
        return Ok(None);
    };
    let Ok(credential_kind) = serde_json::from_slice::<ApplicationCredentialKind>(&contents) else {
        return Ok(None);
    };
    if credential_kind.credential_type != "external_account" {
        return Ok(None);
    }

    let http_client = ReqwestConnector::default().connect(client_options)?;
    Ok(Some(Arc::new(WorkloadIdentityCredentialProvider::new(
        application_credentials_path.clone(),
        http_client,
    ))))
}

impl GcsStoreProvider {
    async fn build_opendal_gcs_store(
        &self,
        base_path: &Url,
        storage_options: &StorageOptions,
    ) -> Result<crate::object_store::opendal_store::OpendalStore> {
        let bucket = base_path
            .host_str()
            .ok_or_else(|| Error::invalid_input("GCS URL must contain bucket name"))?
            .to_string();

        let prefix = base_path.path().trim_start_matches('/').to_string();

        // Start with all storage options as the config map
        // OpenDAL will handle environment variables through its default credentials chain
        let mut config_map: HashMap<String, String> = storage_options.0.clone();

        // Set required OpenDAL configuration
        config_map.insert("bucket".to_string(), bucket);

        // Object paths already start with the URL path, so it must not also be
        // the OpenDAL root.
        if !prefix.is_empty() {
            config_map.insert("root".to_string(), "/".to_string());
        }

        let operator = Operator::from_iter::<Gcs>(config_map)
            .map_err(|e| Error::invalid_input(format!("Failed to create GCS operator: {:?}", e)))?;
        let store = finish_opendal_store(operator, storage_options.client_max_retries());
        Ok(store)
    }

    async fn build_google_cloud_store(
        &self,
        base_path: &Url,
        storage_options: &StorageOptions,
        accessor: Option<Arc<StorageOptionsAccessor>>,
        throttle_state: Option<&AimdThrottleState>,
        transport: Transport,
        // Concrete rather than `dyn`, so the caller keeps the handle a paginated listing
        // needs: `PaginatedListStore` is a separate trait from `ObjectStore`.
    ) -> Result<(Arc<GoogleCloudStorage>, Arc<dyn OSObjectStore>)> {
        // Use a low retry count since the AIMD throttle layer handles
        // throttle recovery with its own retry loop.
        let retry_config = storage_options.client_retry_config()?;

        let client_options = gcs_client_options(storage_options)?;

        let mut builder = GoogleCloudStorageBuilder::new()
            .with_url(base_path.as_ref())
            .with_retry(retry_config)
            .with_client_options(client_options.object_requests.clone());
        for (key, value) in storage_options.as_gcs_options() {
            builder = builder.with_config(key, value);
        }

        if let Some(credentials) =
            build_dynamic_credential_provider::<GcpCredential>(accessor).await?
        {
            builder = builder.with_credentials(credentials);
        } else if let Some(storage_token) =
            find_option(&storage_options.0, &["google_storage_token"])
        {
            let credential = GcpCredential {
                bearer: storage_token.clone(),
            };
            let credential_provider = Arc::new(StaticCredentialProvider::new(credential)) as _;
            builder = builder.with_credentials(credential_provider);
        } else if let Some(credential_provider) = workload_identity_credential_provider(
            storage_options,
            &client_options.credential_requests,
        )? {
            // object_store cannot exchange external-account ADC files, while reqsign supports
            // the workload identity format emitted by google-github-actions/auth.
            builder = builder.with_credentials(credential_provider);
        }

        let store_prefix =
            self.calculate_object_store_prefix(base_path, Some(&storage_options.0))?;
        let metrics_base = crate::object_store::metrics_base(&store_prefix, base_path);
        let files_store = builder
            .clone()
            .with_http_connector(MarkerConnector::files(cloud_http_connector(
                throttle_state,
                metrics_base.clone(),
                transport.clone(),
            )))
            .build()?;

        // Keep credential refresh on the files transport. The directory transport
        // only accepts object DELETE requests.
        let directory_store = builder
            .with_disable_bulk_delete(true)
            .with_credentials(files_store.credentials().clone())
            .with_signing_credentials(files_store.signing_credentials().clone())
            .with_http_connector(MarkerConnector::gcs_directories(cloud_http_connector(
                throttle_state,
                metrics_base,
                transport,
            )))
            .build()?;

        Ok((Arc::new(files_store), Arc::new(directory_store)))
    }
}

#[lance_derive::async_trait]
impl ObjectStoreProvider for GcsStoreProvider {
    fn builtin_physical_provider_token(&self) -> Option<super::BuiltinPhysicalProviderToken> {
        Some(super::BuiltinPhysicalProviderToken::new(
            super::BuiltinPhysicalStoreKind::Gcp,
        ))
    }
    async fn new_store(&self, base_path: Url, params: &ObjectStoreParams) -> Result<ObjectStore> {
        let block_size = params.block_size.unwrap_or(DEFAULT_CLOUD_BLOCK_SIZE);
        let mut storage_options =
            StorageOptions::new(params.storage_options().cloned().unwrap_or_default());
        storage_options.with_env_gcs();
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
            // OpenDAL GCS intentionally uses static/environment-backed configuration only.
            // Namespace-vended dynamic credentials are supported on the native object_store path.
            // Listed in full: no paginated lister covers OpenDAL yet.
            let store = self
                .build_opendal_gcs_store(&base_path, &storage_options)
                .await?;
            (
                Arc::new(store.clone()) as Arc<dyn OSObjectStore>,
                None,
                Arc::new(store.directory_view()) as Arc<dyn OSObjectStore>,
            )
        } else {
            let (store, directory_store) = self
                .build_google_cloud_store(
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
                directory_store,
            )
        };
        let directory_store =
            with_throttling(throttle_state.clone(), !use_opendal, directory_store, None).0;
        let (inner, paginated_lister) =
            with_throttling(throttle_state, !use_opendal, inner, paginated_lister);

        Ok(ObjectStore {
            directory_store: Some((directory_store, Arc::downgrade(&inner))),
            // GCS XML multipart completion cannot check a destination generation.
            mutation_backend: (!use_opendal && params.http_connector.is_none()).then(|| {
                (
                    crate::object_store::MutationBackend::SinglePutGeneration {
                        use_version_id: true,
                    },
                    Arc::downgrade(&inner),
                )
            }),
            opendal_path_encoding: use_opendal.then(|| Arc::downgrade(&inner)),
            builtin_physical_store: Some((
                super::BuiltinPhysicalStoreKind::Gcp,
                Arc::downgrade(&inner),
            )),
            inner,
            external_blob_inner: None,
            _external_blob_origin: None,
            local_dir_operations: None,
            local_fsync: false,
            scheme: String::from("gs"),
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
        let block_size = params.block_size.unwrap_or(DEFAULT_CLOUD_BLOCK_SIZE);
        let mut storage_options =
            StorageOptions::new(params.storage_options().cloned().unwrap_or_default());
        storage_options.with_env_gcs();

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
                .build_opendal_gcs_store(&base_path, &storage_options)
                .await?;
            let backend = crate::storage::backend::object_store::from_object_store(Arc::new(
                store.clone(),
            )
                as Arc<dyn OSObjectStore>);
            let dir = crate::storage::backend::object_store::from_object_store(Arc::new(
                store.directory_view(),
            )
                as Arc<dyn OSObjectStore>);
            (backend, dir)
        } else {
            let (store, directory_store) = self
                .build_google_cloud_store(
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
            let dir = crate::storage::backend::object_store::from_object_store(directory_store);
            (backend, dir)
        };

        let directory_backend = crate::object_store::throttle::with_backend_throttling(
            throttle_state.clone(),
            !use_opendal,
            directory_backend,
        );
        let backend = crate::object_store::throttle::with_backend_throttling(
            throttle_state,
            !use_opendal,
            backend,
        );

        let mut backend_config = super::BackendConfig::new(backend, String::from("gs"));
        backend_config.directory_backend = Some(directory_backend);
        backend_config.store_prefix = Some(store_prefix);
        backend_config.block_size = block_size;
        backend_config.has_explicit_block_size = params.block_size.is_some();
        backend_config.io_parallelism = DEFAULT_CLOUD_IO_PARALLELISM;
        backend_config.list_is_lexically_ordered = true;
        backend_config.mutation_backend = (!use_opendal && params.http_connector.is_none())
            .then_some(crate::object_store::MutationBackend::SinglePutGeneration {
                use_version_id: true,
            });
        backend_config.opendal_path_encoding = use_opendal;
        backend_config.builtin_physical_store = Some(super::BuiltinPhysicalStoreKind::Gcp);
        Ok(backend_config)
    }
}

impl StorageOptions {
    /// Add values from the environment without overriding explicit options,
    /// including aliases, case variants, and empty-string values.
    pub fn with_env_gcs(&mut self) {
        self.merge_env_options(std::env::vars_os(), |key| {
            GoogleConfigKey::from_str(key)
                .ok()
                .map(|key| key.as_ref().to_string())
        });
        // Check for GOOGLE_STORAGE_TOKEN until GoogleConfigKey supports storage token.
        let token_key = "google_storage_token";
        for (os_key, os_value) in std::env::vars_os() {
            if let (Some(key), Some(value)) = (os_key.to_str(), os_value.to_str())
                && key.eq_ignore_ascii_case(token_key)
                && find_option(&self.0, &[token_key]).is_none()
            {
                self.0.insert(token_key.to_string(), value.to_string());
            }
        }
    }

    /// Return options recognized by [`GoogleConfigKey`], ignoring unknown keys.
    ///
    /// When aliases conflict, the exact canonical name (such as
    /// `google_service_account`) wins, followed by case variants of that name.
    /// Remaining ties use the lexicographically smallest original key. Empty
    /// values are preserved.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use lance_io::object_store::StorageOptions;
    /// use object_store::gcp::GoogleConfigKey;
    ///
    /// let options = StorageOptions(HashMap::from([
    ///     ("service_account".into(), "alias.json".into()),
    ///     ("google_service_account".into(), "canonical.json".into()),
    /// ]));
    /// assert_eq!(options.as_gcs_options()[&GoogleConfigKey::ServiceAccount], "canonical.json");
    /// ```
    pub fn as_gcs_options(&self) -> HashMap<GoogleConfigKey, String> {
        self.as_cloud_options()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        collections::{BTreeSet, HashMap},
        fs,
        sync::{Arc, Mutex},
    };

    use crate::object_store::test_utils::RecordingConnector;
    use crate::object_store::test_utils::StaticMockStorageOptionsProvider;
    use crate::object_store::{ObjectStoreParams, ObjectStoreRegistry, StorageOptionsAccessor};
    use crate::object_writer::initial_upload_size;
    use http::{StatusCode, header::AUTHORIZATION};
    use object_store::{
        ObjectStoreExt as _,
        client::{
            HttpError, HttpErrorKind, HttpRequest, HttpResponse, HttpResponseBody, HttpService,
        },
        path::Path,
    };
    use tempfile::TempDir;
    use tokio::io::{AsyncBufReadExt, BufReader};
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{header, method, path, query_param},
    };

    #[rstest::rstest]
    #[case::native(false)]
    #[case::opendal(true)]
    #[tokio::test]
    async fn test_gcs_tag_overwrite_preserves_multipart(#[case] use_opendal: bool) {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/bucket/tag"))
            .and(query_param("uploads", ""))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "<InitiateMultipartUploadResult><UploadId>test</UploadId></InitiateMultipartUploadResult>",
            ))
            .expect(1)
            .mount(&server)
            .await;
        let part_size = initial_upload_size();
        for (part_number, size) in [("1", part_size), ("2", 1)] {
            Mock::given(method("PUT"))
                .and(path("/bucket/tag"))
                .and(query_param("uploadId", "test"))
                .and(query_param("partNumber", part_number))
                .and(header("content-length", size.to_string()))
                .respond_with(ResponseTemplate::new(200).insert_header("etag", "\"part\""))
                .expect(1)
                .mount(&server)
                .await;
        }
        Mock::given(method("POST"))
            .and(path("/bucket/tag"))
            .and(query_param("uploadId", "test"))
            .respond_with(ResponseTemplate::new(200).insert_header("etag", "\"v2\"").set_body_string(
                "<CompleteMultipartUploadResult><ETag>\"v2\"</ETag></CompleteMultipartUploadResult>",
            ))
            .expect(1)
            .mount(&server)
            .await;

        let options = HashMap::from([
            ("use_opendal".into(), use_opendal.to_string()),
            ("google_base_url".into(), server.uri()),
            ("google_storage_token".into(), "test-token".into()),
            ("allow_http".into(), "true".into()),
            ("endpoint".into(), server.uri()),
            ("disable_config_load".into(), "true".into()),
            ("disable_vm_metadata".into(), "true".into()),
            ("skip_signature".into(), "true".into()),
        ]);
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            ..Default::default()
        };
        let (store, root) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            "gs://bucket",
            &params,
        )
        .await
        .unwrap();
        let tag = root.join("tag");
        assert!(store.read_for_update(&tag).await.unwrap().is_none());
        let payload = vec![b'x'; part_size + 1];
        let result = store.put(&tag, &payload).await.unwrap();
        assert_eq!(result.size, payload.len());
        assert_eq!(result.e_tag.as_deref(), Some("\"v2\""));
    }

    #[tokio::test]
    async fn test_opendal_gcs_uses_dataset_path_once() {
        let server = MockServer::start().await;
        Mock::given(wiremock::matchers::any())
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;

        let options = HashMap::from([
            ("use_opendal".into(), "true".into()),
            ("allow_http".into(), "true".into()),
            ("endpoint".into(), server.uri()),
            ("token".into(), "test-token".into()),
            ("disable_config_load".into(), "true".into()),
            ("disable_vm_metadata".into(), "true".into()),
        ]);
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            ..Default::default()
        };
        let (store, base) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            "gs://bucket/prefix/table.lance",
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
            let url = request.url.to_string().replace("%2F", "/");
            assert!(url.contains("prefix/table.lance/probe"), "{url}");
            assert!(!url.contains("table.lance/prefix"), "{url}");
        }
    }

    #[rstest::rstest]
    #[case::canonical("google_service_account", "service_account")]
    #[case::canonical_over_case_variant("google_service_account", "GOOGLE_SERVICE_ACCOUNT")]
    #[case::canonical_case_tie("GOOGLE_SERVICE_ACCOUNT", "Google_Service_Account")]
    #[case::case_variant_over_alias("GOOGLE_SERVICE_ACCOUNT", "service_account_path")]
    #[case::lexical_alias("service_account", "service_account_path")]
    #[case::case_alias("SERVICE_ACCOUNT", "service_account")]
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
                options.as_gcs_options(),
                HashMap::from([(GoogleConfigKey::ServiceAccount, preferred_value.to_string())])
            );
        }
    }

    fn external_account_storage_options(
        temp_dir: &TempDir,
        token_url: String,
    ) -> HashMap<String, String> {
        let subject_token_path = temp_dir.path().join("oidc-token");
        fs::write(&subject_token_path, "github-oidc-token").unwrap();
        let application_credentials_path = temp_dir.path().join("credentials.json");
        fs::write(
            &application_credentials_path,
            serde_json::to_vec(&serde_json::json!({
                "type": "external_account",
                "audience": "test-audience",
                "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "token_url": token_url,
                "credential_source": {
                    "file": subject_token_path.to_string_lossy(),
                    "format": { "type": "text" }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        HashMap::from([
            (
                "google_application_credentials".to_string(),
                application_credentials_path.to_string_lossy().into_owned(),
            ),
            ("allow_http".to_string(), "true".to_string()),
        ])
    }

    #[tokio::test]
    async fn test_use_opendal_flag() {
        let provider = GcsStoreProvider;
        let url = Url::parse("gs://test-bucket/path").unwrap();
        let params_with_flag = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("use_opendal".to_string(), "true".to_string()),
                    (
                        "service_account".to_string(),
                        "test@example.iam.gserviceaccount.com".to_string(),
                    ),
                ]),
            ))),
            ..Default::default()
        };

        let store = provider
            .new_store(url.clone(), &params_with_flag)
            .await
            .unwrap();
        assert_eq!(store.scheme, "gs");
    }

    #[tokio::test]
    async fn test_dynamic_gcp_credentials_provider() {
        let accessor = Arc::new(StorageOptionsAccessor::with_provider(Arc::new(
            StaticMockStorageOptionsProvider {
                options: HashMap::from([(
                    "google_storage_token".to_string(),
                    "gcp-token".to_string(),
                )]),
            },
        )));

        let credentials = build_dynamic_credential_provider::<GcpCredential>(Some(accessor))
            .await
            .expect("dynamic gcp credentials should build")
            .expect("expected credential provider")
            .get_credential()
            .await
            .expect("expected gcp credential");

        assert_eq!(credentials.bearer, "gcp-token");
    }

    #[tokio::test]
    async fn test_external_account_application_credentials() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "federated-token",
                "expires_in": 3600
            })))
            .expect(1)
            .mount(&mock_server)
            .await;

        let temp_dir = tempfile::tempdir().unwrap();
        let mut storage_options =
            external_account_storage_options(&temp_dir, format!("{}/token", mock_server.uri()));
        storage_options.insert(
            "headers.Authorization".to_string(),
            "Bearer storage-secret".to_string(),
        );
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                storage_options.clone(),
            ))),
            ..Default::default()
        };

        let store = GcsStoreProvider
            .new_store(Url::parse("gs://test-bucket/path").unwrap(), &params)
            .await
            .expect("external account credentials should build a GCS store");
        assert_eq!(store.scheme, "gs");

        let storage_options = StorageOptions::new(storage_options);
        let client_options = gcs_client_options(&storage_options).unwrap();
        let credential_provider = workload_identity_credential_provider(
            &storage_options,
            &client_options.credential_requests,
        )
        .expect("external account credential provider should build")
        .expect("external account credentials should select the reqsign provider");
        for _ in 0..2 {
            let credential = credential_provider
                .get_credential()
                .await
                .expect("workload identity token exchange should succeed");
            assert_eq!(credential.bearer, "federated-token");
        }
        mock_server.verify().await;
        let requests = mock_server.received_requests().await.unwrap();
        assert!(!requests[0].headers.contains_key("authorization"));
    }

    #[tokio::test(start_paused = true)]
    async fn test_external_account_respects_client_timeout() {
        // Keep virtual time stationary while real file and socket I/O completes.
        // Dropping the sender also releases the blocking task if an assertion panics.
        let (release_clock, clock_inhibited) = std::sync::mpsc::channel::<()>();
        let clock_guard = tokio::task::spawn_blocking(move || {
            let _ = clock_inhibited.recv_timeout(Duration::from_secs(10));
        });
        let start = tokio::time::Instant::now();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let temp_dir = tempfile::tempdir().unwrap();
        let mut storage_options = external_account_storage_options(
            &temp_dir,
            format!("http://{}/token", listener.local_addr().unwrap()),
        );
        storage_options.insert("timeout".to_string(), "50ms".to_string());
        let storage_options = StorageOptions::new(storage_options);
        let client_options = gcs_client_options(&storage_options).unwrap();
        let credential_provider = workload_identity_credential_provider(
            &storage_options,
            &client_options.credential_requests,
        )
        .expect("external account credential provider should build")
        .expect("external account credentials should select the reqsign provider");
        let mut request = tokio::spawn(async move { credential_provider.get_credential().await });

        // Hold the connection open without responding, so only the client timeout
        // can end the exchange. The endpoint uses the same runtime as the client.
        let accept_request = async {
            let (socket, _) = listener.accept().await.unwrap();
            let mut socket = BufReader::new(socket);
            let mut request_line = String::new();
            socket.read_line(&mut request_line).await.unwrap();
            assert_eq!(request_line, "POST /token HTTP/1.1\r\n");
            socket
        };
        let _connection = tokio::select! {
            result = &mut request => panic!("credential request ended before reaching the endpoint: {result:?}"),
            connection = tokio::time::timeout(Duration::from_secs(1), accept_request) => {
                connection.expect("credential request should reach the endpoint")
            }
        };
        assert_eq!(start.elapsed(), Duration::ZERO);

        let observe_timeout = async {
            tokio::time::sleep(Duration::from_millis(40)).await;
            assert!(
                !request.is_finished(),
                "credential request timed out too early"
            );
            tokio::time::timeout(Duration::from_millis(20), &mut request)
                .await
                .expect("configured 50ms client timeout should end the request")
                .unwrap()
        };
        tokio::pin!(observe_timeout);
        // Register the observation timer before allowing virtual time to advance.
        assert!(futures::poll!(&mut observe_timeout).is_pending());
        drop(release_clock);
        let error = observe_timeout
            .await
            .expect_err("the unanswered token exchange should time out");
        clock_guard.await.unwrap();
        assert!(matches!(&error, object_store::Error::Generic { .. }));
        assert!(
            error
                .to_string()
                .contains("failed to send Google workload identity HTTP request"),
            "unexpected error: {error}"
        );
        let mut cause: &(dyn std::error::Error + 'static) = &error;
        let http_error = loop {
            if let Some(http_error) = cause.downcast_ref::<HttpError>() {
                break http_error;
            }
            cause = cause
                .source()
                .expect("HTTP timeout source should be preserved");
        };
        assert_eq!(http_error.kind(), HttpErrorKind::Timeout);
    }

    #[derive(Clone, Debug)]
    struct AuthorizedUserGcsMock {
        keys: Arc<Mutex<BTreeSet<&'static str>>>,
    }

    impl HttpConnector for AuthorizedUserGcsMock {
        fn connect(&self, _: &ClientOptions) -> ObjectStoreResult<HttpClient> {
            Ok(HttpClient::new(self.clone()))
        }
    }

    #[lance_derive::async_trait]
    impl HttpService for AuthorizedUserGcsMock {
        async fn call(&self, request: HttpRequest) -> std::result::Result<HttpResponse, HttpError> {
            let (status, body) = match (request.method().as_str(), request.uri().path()) {
                ("POST", "/o/oauth2/token") => (
                    StatusCode::OK,
                    r#"{"access_token":"fixture-token","expires_in":3600}"#,
                ),
                ("DELETE", path) => {
                    assert_eq!(request.headers()[AUTHORIZATION], "Bearer fixture-token");
                    let key = path.strip_prefix("/bucket/").unwrap();
                    assert!(
                        self.keys.lock().unwrap().remove(key),
                        "unexpected key {key}"
                    );
                    (StatusCode::NO_CONTENT, "")
                }
                (method, path) => panic!("unexpected GCS mock request: {method} {path}"),
            };
            let mut response = HttpResponse::new(HttpResponseBody::from(body.to_string()));
            *response.status_mut() = status;
            Ok(response)
        }
    }

    #[tokio::test]
    async fn test_gcs_directory_removal_uses_lazy_credentials() {
        let temp_dir = tempfile::tempdir().unwrap();
        let adc_path = temp_dir.path().join("authorized-user.json");
        fs::write(
            &adc_path,
            serde_json::to_vec(&serde_json::json!({
                "type": "authorized_user",
                "client_id": "fixture-client",
                "client_secret": "fixture-secret",
                "refresh_token": "fixture-refresh-token",
            }))
            .unwrap(),
        )
        .unwrap();
        let storage_options = StorageOptions::new(HashMap::from([
            (
                "google_application_credentials".to_string(),
                adc_path.to_string_lossy().into_owned(),
            ),
            (
                "google_base_url".to_string(),
                "http://127.0.0.1".to_string(),
            ),
            ("client_max_retries".to_string(), "0".to_string()),
        ]));
        let keys = Arc::new(Mutex::new(BTreeSet::from(["dataset", "dataset/"])));
        let connector: Arc<dyn HttpConnector> =
            Arc::new(AuthorizedUserGcsMock { keys: keys.clone() });

        // Build from explicit options so the fixture always selects the upstream ADC provider.
        let (_, directory_store) = GcsStoreProvider
            .build_google_cloud_store(
                &Url::parse("gs://bucket").unwrap(),
                &storage_options,
                None,
                None,
                Transport::new(Some(&connector)),
            )
            .await
            .unwrap();

        // The first request uses the directory view, before any file I/O can fetch a token.
        directory_store
            .delete(&Path::from("dataset"))
            .await
            .unwrap();
        assert_eq!(*keys.lock().unwrap(), BTreeSet::from(["dataset"]));
    }

    #[tokio::test]
    async fn test_gcs_store_opens_its_clients_with_the_given_http_connector() {
        let connector = Arc::new(RecordingConnector::default());
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([("google_skip_signature".to_string(), "true".to_string())]),
            ))),
            http_connector: Some(connector.clone()),
            ..Default::default()
        };

        let url = Url::parse("gs://bucket/path").unwrap();
        let store = GcsStoreProvider.new_store(url, &params).await.unwrap();
        assert!(
            store
                .read_for_generation_update(&object_store::path::Path::from("path/file"))
                .await
                .unwrap()
                .is_none()
        );
        let found = object_store::ObjectStoreExt::get(
            store.inner.as_ref(),
            &object_store::path::Path::from("path/file"),
        )
        .await;

        assert!(
            matches!(found, Err(object_store::Error::NotFound { .. })),
            "{found:?}"
        );
        assert!(connector.connects.load(std::sync::atomic::Ordering::SeqCst) >= 1);
        let requests = connector.requests.lock().unwrap();
        assert_eq!(requests.len(), 1, "{requests:?}");
        assert!(requests[0].ends_with("/bucket/path%2Ffile"), "{requests:?}");
    }
}
