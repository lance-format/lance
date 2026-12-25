// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use opendal::{Operator, services::Huggingface};
use url::Url;

use crate::storage::Path;
use crate::storage::backend::opendal::OpendalBackend;
use crate::storage::dynamic_opendal::DynamicOpendalBackend;
use crate::storage::storage_options::find_option;
use crate::storage::{
    DEFAULT_CLOUD_BLOCK_SIZE, DEFAULT_CLOUD_IO_PARALLELISM, HF_DEFAULT_REVISION,
    HfRevisionResolution, ParsedHfUrl, StorageOptions, StorageParams, StorageProvider,
    is_hf_repo_type_prefix, parse_hf_url, resolve_hf_revision, resolve_hf_revision_inner,
    validate_hf_revision_option,
};
#[cfg(any(test, feature = "test-util"))]
use crate::storage::{Storage, StorageRegistry};
use lance_core::error::{Error, Result};

use super::opendal::finish_huggingface_store;

/// Hugging Face object store provider backed by OpenDAL.
#[derive(Default, Debug)]
pub struct HuggingfaceStoreProvider;

/// Internal endpoint override for tests. It is only compiled for crate tests
/// or the `test-util` feature and never becomes a production storage option.
#[cfg(any(test, feature = "test-util"))]
const TEST_ENDPOINT_OPTION: &str = "__lance_hf_test_endpoint";

fn build_hf_base_options(
    repo_type: &str,
    repo_id: &str,
    revision: Option<&str>,
    storage_options: &StorageOptions,
) -> HashMap<String, String> {
    let mut options = storage_options.0.clone();
    options.insert("repo_type".to_string(), repo_type.to_string());
    options.insert("repo_id".to_string(), repo_id.to_string());
    if let Some(revision) = revision {
        options.insert("revision".to_string(), revision.to_string());
    }
    options
}

/// The spellings of the Hugging Face token option, preferred first.
const HF_TOKEN_SPELLINGS: &[&str] = &["hf_token", "token"];

/// The token in the `HF_TOKEN` or `HUGGINGFACE_TOKEN` environment variable.
fn ambient_hf_token(env_var: impl Fn(&str) -> Option<String>) -> Option<String> {
    env_var("HF_TOKEN").or_else(|| env_var("HUGGINGFACE_TOKEN"))
}

/// Reads an environment variable. Tests can set values for the current thread
/// instead of changing the process environment.
fn read_env_var(name: &str) -> Option<String> {
    #[cfg(test)]
    if let Some(value) = tests::TEST_ENV.with(|env| env.borrow().get(name).cloned()) {
        return Some(value);
    }
    std::env::var(name).ok()
}

/// Use the `HF_TOKEN` or `HUGGINGFACE_TOKEN` environment variable when the
/// options hold no token under any spelling.
fn add_ambient_hf_token(
    options: &mut HashMap<String, String>,
    env_var: impl Fn(&str) -> Option<String>,
) {
    if find_option(options, HF_TOKEN_SPELLINGS).is_some() {
        return;
    }
    if let Some(token) = ambient_hf_token(env_var) {
        options.insert(HF_TOKEN_SPELLINGS[0].to_string(), token);
    }
}

fn normalize_download_mode(download_mode: String) -> Result<String> {
    match download_mode.to_lowercase().as_str() {
        "xet" => Ok("xet".to_string()),
        "http" => Ok("http".to_string()),
        _ => Err(Error::invalid_input(format!(
            "Invalid Huggingface download_mode: {download_mode}. Expected one of: xet, http"
        ))),
    }
}

fn normalize_hf_config(options: &HashMap<String, String>) -> Result<HashMap<String, String>> {
    let mut config_map = HashMap::new();

    let repo_type = options
        .get("repo_type")
        .cloned()
        .ok_or_else(|| Error::invalid_input("Huggingface repo_type is required"))?;
    let repo_id = options
        .get("repo_id")
        .cloned()
        .ok_or_else(|| Error::invalid_input("Huggingface repo_id is required"))?;

    config_map.insert("repo_type".to_string(), repo_type);
    config_map.insert("repo_id".to_string(), repo_id);

    if let Some(revision) = options
        .get("hf_revision")
        .or_else(|| options.get("revision"))
    {
        let key = if options.contains_key("hf_revision") {
            "hf_revision"
        } else {
            "revision"
        };
        // A provider refresh can supply an empty revision. Reject it instead of
        // silently falling back to the repository's default branch.
        validate_hf_revision_option(key, revision)?;
        config_map.insert("revision".to_string(), revision.clone());
    }

    if let Some(root) = options
        .get("hf_root")
        .cloned()
        .or_else(|| options.get("root").cloned())
        && !root.is_empty()
    {
        config_map.insert("root".to_string(), root);
    }

    if let Some(token) = find_option(options, &["hf_token", "token"]).cloned()
        && !token.is_empty()
    {
        config_map.insert("token".to_string(), token);
    }

    let download_mode = options
        .get("hf_download_mode")
        .filter(|download_mode| !download_mode.is_empty())
        .cloned()
        .or_else(|| {
            options
                .get("download_mode")
                .filter(|download_mode| !download_mode.is_empty())
                .cloned()
        })
        .unwrap_or_else(|| "http".to_string());
    config_map.insert(
        "download_mode".to_string(),
        normalize_download_mode(download_mode)?,
    );

    if let Some(enabled) = options
        .get("hf_enable_resolve_cache")
        .or_else(|| options.get("enable_resolve_cache"))
    {
        config_map.insert("enable_resolve_cache".to_string(), enabled.clone());
    }

    if let Some((_, max_retries)) = options
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case("client_max_retries"))
    {
        config_map.insert("client_max_retries".to_string(), max_retries.clone());
    }

    #[cfg(any(test, feature = "test-util"))]
    if let Some(endpoint) = options.get(TEST_ENDPOINT_OPTION) {
        config_map.insert(TEST_ENDPOINT_OPTION.to_string(), endpoint.clone());
    }

    Ok(config_map)
}

fn build_hf_store(config_map: HashMap<String, String>) -> Result<OpendalBackend> {
    build_hf_store_inner(config_map, None)
}

#[cfg(any(test, feature = "test-util"))]
fn build_hf_store_with_endpoint(
    config_map: HashMap<String, String>,
    endpoint: &str,
) -> Result<OpendalBackend> {
    build_hf_store_inner(config_map, Some(endpoint))
}

fn build_hf_store_inner(
    config_map: HashMap<String, String>,
    endpoint: Option<&str>,
) -> Result<OpendalBackend> {
    let storage_options = StorageOptions(config_map);
    let max_retries = storage_options.client_max_retries();
    let config_map = &storage_options.0;
    let repo_type = config_map
        .get("repo_type")
        .ok_or_else(|| Error::invalid_input("Huggingface repo_type is required"))?;
    let repo_id = config_map
        .get("repo_id")
        .ok_or_else(|| Error::invalid_input("Huggingface repo_id is required"))?;

    let enable_cache = config_map
        .get("enable_resolve_cache")
        .map(|enabled| {
            enabled.parse::<bool>().map_err(|_| {
                Error::invalid_input(format!(
                    "Invalid Huggingface enable_resolve_cache: {enabled:?}. Expected true or false"
                ))
            })
        })
        .transpose()?
        .unwrap_or(false);
    let build = |cache| {
        let mut builder = Huggingface::default().repo_type(repo_type).repo_id(repo_id);
        if let Some(revision) = config_map.get("revision") {
            builder = builder.revision(revision);
        }
        if let Some(root) = config_map.get("root") {
            builder = builder.root(root);
        }
        if let Some(token) = config_map.get("token") {
            builder = builder.token(token);
        }
        #[cfg(any(test, feature = "test-util"))]
        let endpoint =
            endpoint.or_else(|| config_map.get(TEST_ENDPOINT_OPTION).map(String::as_str));
        if let Some(endpoint) = endpoint {
            builder = builder.endpoint(endpoint);
        }
        if let Some(download_mode) = config_map.get("download_mode") {
            builder = builder.download_mode(download_mode);
        }
        Operator::new(builder.enable_resolve_cache(cache)).map_err(|e| {
            Error::invalid_input(format!("Failed to create Huggingface operator: {:?}", e))
        })
    };
    // The resolve cache belongs to the service and is shared by operator
    // clones. Only opt-in immutable reads may use the caching service.
    let cached = enable_cache.then(|| build(true)).transpose()?;
    Ok(finish_huggingface_store(build(false)?, cached, max_retries))
}

/// Repository label used by the legacy store prefix.
///
/// The plural dataset, model, and space prefixes use `owner/repo`. The
/// singular and bucket prefixes use the URL authority and first path segment.
/// Keep the prefix stable for existing metrics and base matching.
fn hf_prefix_repo_id(url: &Url, parsed: &ParsedHfUrl) -> String {
    if matches!(url.authority(), "datasets" | "models" | "spaces") {
        parsed.repo_id.clone()
    } else if is_hf_repo_type_prefix(url.authority()) {
        let first = parsed
            .repo_id
            .split_once('/')
            .map(|(first, _)| first)
            .unwrap_or(&parsed.repo_id);
        format!("{}/{}", url.authority(), first)
    } else {
        parsed.repo_id.clone()
    }
}

fn hf_storage_prefix(url: &Url, parsed: &ParsedHfUrl, revision: Option<&str>) -> String {
    let mut prefix = format!(
        "{}${}@{}",
        url.scheme(),
        url.authority(),
        hf_prefix_repo_id(url, parsed)
    );
    // Bucket repositories have no revision and kept the same prefix before HF
    // URL parsing was centralized, including when a revision option was set.
    if parsed.repo_type != "bucket"
        && let Some(revision) = revision
    {
        prefix.push('@');
        prefix.push_str(revision);
    }
    prefix
}

pub(in crate::storage) fn needs_default_revision_pin(
    url: &Url,
    params: &StorageParams,
) -> Result<bool> {
    if url.scheme() != "hf"
        || !params
            .storage_options_accessor
            .as_ref()
            .is_some_and(|accessor| accessor.has_provider())
    {
        return Ok(false);
    }
    let parsed = parse_hf_url(url)?;
    let params = params.scoped_to_base(None);
    Ok(parsed.repo_type != "bucket"
        && resolve_hf_revision(parsed.revision.as_deref(), params.storage_options())?.is_none())
}

impl HuggingfaceStoreProvider {
    async fn new_backend_impl(
        &self,
        base_path: Url,
        params: &StorageParams,
        #[cfg_attr(not(any(test, feature = "test-util")), allow(unused_variables))]
        endpoint: Option<&str>,
        pin_default_revision: bool,
    ) -> Result<super::BackendConfig> {
        let ParsedHfUrl {
            repo_type,
            repo_id,
            revision,
            ..
        } = parse_hf_url(&base_path)?;

        let block_size = params.block_size.unwrap_or(DEFAULT_CLOUD_BLOCK_SIZE);
        let storage_options =
            StorageOptions::new(params.storage_options().cloned().unwrap_or_default());
        let revision = resolve_hf_revision(revision.as_deref(), Some(&storage_options.0))?;
        let bound_revision = revision.as_deref().or_else(|| {
            (pin_default_revision && repo_type != "bucket").then_some(HF_DEFAULT_REVISION)
        });

        let mut base_options =
            build_hf_base_options(&repo_type, &repo_id, bound_revision, &storage_options);
        #[cfg(any(test, feature = "test-util"))]
        if let Some(endpoint) = endpoint {
            base_options.insert(TEST_ENDPOINT_OPTION.to_string(), endpoint.to_string());
        }

        let accessor = params.get_accessor();
        let ordered = params.list_is_lexically_ordered.unwrap_or(true);
        let inner: Arc<dyn crate::storage::StorageBackend> =
            if let Some(accessor) = accessor.filter(|a| a.has_provider()) {
                let mut protected_keys = vec!["repo_type", "repo_id"];
                if bound_revision.is_some() {
                    protected_keys.extend(["revision", "hf_revision"]);
                }
                #[cfg(any(test, feature = "test-util"))]
                if endpoint.is_some() {
                    protected_keys.push(TEST_ENDPOINT_OPTION);
                }
                Arc::new(
                    DynamicOpendalBackend::new(
                        format!("hf:{}", base_path),
                        base_options,
                        accessor,
                        normalize_hf_config,
                        build_hf_store,
                    )
                    .with_protected_keys(protected_keys)
                    .with_ordered_list(ordered)
                    // The provider's options are only known on each read, so the
                    // ambient token is applied after they are merged.
                    .with_fallback_option(HF_TOKEN_SPELLINGS, ambient_hf_token(read_env_var)),
                )
            } else {
                add_ambient_hf_token(&mut base_options, read_env_var);
                let config_map = normalize_hf_config(&base_options)?;
                #[cfg(any(test, feature = "test-util"))]
                let store = match endpoint {
                    Some(endpoint) => build_hf_store_with_endpoint(config_map, endpoint)?,
                    None => build_hf_store(config_map)?,
                };
                #[cfg(not(any(test, feature = "test-util")))]
                let store = build_hf_store(config_map)?;
                Arc::new(store.with_ordered_list(ordered))
            };

        let mut config = super::BackendConfig::new(inner, "hf");
        config.store_prefix =
            Some(self.calculate_storage_prefix(&base_path, params.storage_options())?);
        config.block_size = block_size;
        config.has_explicit_block_size = params.block_size.is_some();
        config.io_parallelism = DEFAULT_CLOUD_IO_PARALLELISM;
        config.use_constant_size_upload_parts = params.use_constant_size_upload_parts;
        config.opendal_path_encoding = true;
        Ok(config)
    }

    /// Endpoint seam for the existing Hugging Face rate-limit tests.
    #[cfg(test)]
    async fn new_store_with_endpoint(
        &self,
        base_path: Url,
        params: &StorageParams,
        endpoint: &str,
    ) -> Result<Storage> {
        self.new_store_with_test_endpoint(base_path, params, endpoint)
            .await
    }

    /// Build a backend against an explicit local endpoint. This is a test-only
    /// seam; it is not a production storage option.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub async fn new_backend_with_test_endpoint(
        &self,
        base_path: Url,
        params: &StorageParams,
        endpoint: &str,
    ) -> Result<super::BackendConfig> {
        self.new_backend_impl(base_path, params, Some(endpoint), false)
            .await
    }

    /// Build a store against an explicit local endpoint. This is a test-only
    /// seam; it is not a production storage option.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub async fn new_store_with_test_endpoint(
        &self,
        base_path: Url,
        params: &StorageParams,
        endpoint: &str,
    ) -> Result<Storage> {
        let store_prefix = self.calculate_storage_prefix(&base_path, params.storage_options())?;
        let config = self
            .new_backend_impl(base_path, params, Some(endpoint), false)
            .await?;
        StorageRegistry::assemble(
            config,
            params,
            &store_prefix,
            params.scheduler_error_mode()?,
        )
    }
}

#[lance_derive::async_trait]
impl StorageProvider for HuggingfaceStoreProvider {
    async fn new_backend(
        &self,
        base_path: Url,
        params: &StorageParams,
    ) -> Result<super::BackendConfig> {
        self.new_backend_impl(base_path, params, None, false).await
    }

    async fn new_backend_for_authorized_read(
        &self,
        base_path: Url,
        params: &StorageParams,
    ) -> Result<super::BackendConfig> {
        self.new_backend_impl(base_path, params, None, true).await
    }

    fn extract_path(&self, url: &Url) -> Result<Path> {
        let parsed = parse_hf_url(url)?;
        Path::from_url_path(&parsed.relative_path)
            .map_err(|e| Error::invalid_input_source(Box::new(e)))
    }

    fn calculate_storage_prefix(
        &self,
        url: &Url,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        let parsed = parse_hf_url(url)?;
        let revision = resolve_hf_revision(parsed.revision.as_deref(), storage_options)?;
        Ok(hf_storage_prefix(url, &parsed, revision.as_deref()))
    }

    fn calculate_storage_prefix_for_match(
        &self,
        url: &Url,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<Option<String>> {
        let parsed = parse_hf_url(url)?;
        match resolve_hf_revision_inner(parsed.revision.as_deref(), storage_options)? {
            HfRevisionResolution::Selected(revision) => {
                Ok(Some(hf_storage_prefix(url, &parsed, revision.as_deref())))
            }
            HfRevisionResolution::Conflict { .. } => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use bytes::Bytes;
    use rstest::rstest;
    use wiremock::matchers::{header, method, path, path_regex};
    use wiremock::{Mock, MockServer, Request as MockRequest, ResponseTemplate};

    use crate::storage::StorageOptionsAccessor;
    use crate::storage::dynamic_opendal::DynamicOpendalBackend;
    use crate::storage::test_utils::StaticMockStorageOptionsProvider;

    thread_local! {
        /// Environment variables seen by `read_env_var` on this thread.
        pub(super) static TEST_ENV: std::cell::RefCell<HashMap<String, String>> =
            std::cell::RefCell::new(HashMap::new());
    }

    const TEST_TOKEN: &str = "synthetic-test-token";
    const TEST_AUTH: &str = "Bearer synthetic-test-token";

    /// Records whether every mock request carried the synthetic test token.
    #[derive(Clone, Default)]
    struct RecordedAuth(Arc<std::sync::Mutex<Vec<bool>>>);

    impl RecordedAuth {
        fn record(&self, request: &MockRequest) {
            let is_synthetic = request
                .headers
                .get("authorization")
                .and_then(|value| value.to_str().ok())
                == Some(TEST_AUTH);
            self.0.lock().unwrap().push(is_synthetic);
        }

        fn assert_all_synthetic(&self) {
            let values = self.0.lock().unwrap();
            assert!(!values.is_empty(), "mock received no request");
            assert!(
                values.iter().all(|is_synthetic| *is_synthetic),
                "mock request did not carry the synthetic test token"
            );
        }
    }

    #[test]
    fn parse_basic_url() {
        let url = Url::parse("hf://datasets/acme/repo/path/to/table.lance").unwrap();
        let parsed = parse_hf_url(&url).unwrap();
        assert_eq!(
            parsed,
            ParsedHfUrl {
                repo_type: "dataset".to_string(),
                repo_id: "acme/repo".to_string(),
                revision: None,
                relative_path: "path/to/table.lance".to_string(),
            }
        );
    }

    #[rstest]
    #[case::dataset("hf://datasets/acme/repo@0123/path/to/table.lance", "dataset")]
    #[case::model("hf://models/acme/repo@0123/path/to/table.lance", "model")]
    #[case::space("hf://spaces/acme/repo@0123/path/to/table.lance", "space")]
    fn parse_url_with_revision(#[case] uri: &str, #[case] repo_type: &str) {
        let url = Url::parse(uri).unwrap();
        let parsed = parse_hf_url(&url).unwrap();
        assert_eq!(parsed.repo_type, repo_type);
        assert_eq!(parsed.repo_id, "acme/repo");
        assert_eq!(parsed.revision.as_deref(), Some("0123"));
        assert_eq!(parsed.relative_path, "path/to/table.lance");
    }

    #[test]
    fn parse_legacy_url_without_repo_type() {
        let url = Url::parse("hf://acme/repo@0123/path/to/file").unwrap();
        let parsed = parse_hf_url(&url).unwrap();
        assert_eq!(
            parsed,
            ParsedHfUrl {
                repo_type: "model".to_string(),
                repo_id: "acme/repo".to_string(),
                revision: Some("0123".to_string()),
                relative_path: "path/to/file".to_string(),
            }
        );
    }

    #[rstest]
    #[case::plural("hf://buckets/acme/repo/data/file.bin", "hf$buckets@buckets/acme")]
    #[case::singular("hf://bucket/acme/repo/data/file.bin", "hf$bucket@bucket/acme")]
    #[tokio::test]
    async fn bucket_url_preserves_legacy_routing(#[case] uri: &str, #[case] prefix: &str) {
        let url = Url::parse(uri).unwrap();
        let parsed = parse_hf_url(&url).unwrap();
        assert_eq!(parsed.repo_type, "bucket");
        assert_eq!(parsed.repo_id, "acme/repo");
        assert_eq!(parsed.revision, None);
        assert_eq!(parsed.relative_path, "data/file.bin");

        let provider = HuggingfaceStoreProvider;
        assert_eq!(
            provider.extract_path(&url).unwrap().to_string(),
            "data/file.bin"
        );
        assert_eq!(
            provider.calculate_storage_prefix(&url, None).unwrap(),
            prefix
        );

        let server = MockServer::start().await;
        let auth = RecordedAuth::default();
        let auth_in_mock = auth.clone();
        Mock::given(method("GET"))
            .and(path_regex(r"^/buckets/acme/repo/resolve/data/file\.bin$"))
            .respond_with(move |request: &MockRequest| {
                auth_in_mock.record(request);
                ResponseTemplate::new(200).set_body_bytes(b"bucket".to_vec())
            })
            .mount(&server)
            .await;

        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("hf_token".to_string(), TEST_TOKEN.to_string()),
                    ("hf_download_mode".to_string(), "http".to_string()),
                ]),
            ))),
            ..Default::default()
        };
        let store = provider
            .new_store_with_test_endpoint(url, &params, &server.uri())
            .await
            .unwrap();
        assert_eq!(store.store_prefix, prefix);
        assert_eq!(
            store
                .read_one_all(&Path::from("data/file.bin"))
                .await
                .unwrap(),
            Bytes::from_static(b"bucket")
        );
        auth.assert_all_synthetic();
    }

    /// A token scoped to a base, in any case, must win over the ambient
    /// `HF_TOKEN`; the ambient token is used only when no token is set.
    #[rstest]
    #[case::upper_case("HF_TOKEN")]
    #[case::mixed_case("Hf_Token")]
    #[tokio::test]
    async fn scoped_hf_token_beats_ambient_token(#[case] scoped_key: &str) {
        let parent = StorageOptionsAccessor::with_static_options(HashMap::from([
            ("hf_token".to_string(), "synthetic-shared-token".to_string()),
            (
                format!("base_1.{scoped_key}"),
                "synthetic-scoped-token".to_string(),
            ),
        ]));
        let scoped = Arc::new(parent).scoped_to_base(Some(1));
        let storage_options = StorageOptions::new(scoped.get_storage_options().await.unwrap().0);
        let mut options = build_hf_base_options("datasets", "acme/repo", None, &storage_options);
        add_ambient_hf_token(&mut options, |name| {
            (name == "HF_TOKEN").then(|| "synthetic-ambient-token".to_string())
        });
        let config = normalize_hf_config(&options).unwrap();
        assert_eq!(
            config.get("token").map(String::as_str),
            Some("synthetic-scoped-token")
        );
    }

    /// A token scoped to a base must win over the ambient `HF_TOKEN` on the
    /// request also when the scoped options come only from a provider.
    #[rstest]
    #[case::static_options(false)]
    #[case::provider_options(true)]
    #[tokio::test]
    async fn scoped_hf_token_beats_ambient_token_on_request(#[case] from_provider: bool) {
        TEST_ENV.with(|env| {
            env.borrow_mut().insert(
                "HF_TOKEN".to_string(),
                "synthetic-ambient-token".to_string(),
            )
        });
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/datasets/acme/repo/resolve/pinned/payload.bin"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"payload".to_vec()))
            .mount(&server)
            .await;
        let options = HashMap::from([
            ("hf_download_mode".to_string(), "http".to_string()),
            ("hf_token".to_string(), "synthetic-shared-token".to_string()),
            (
                "base_1.HF_TOKEN".to_string(),
                "synthetic-scoped-token".to_string(),
            ),
        ]);
        let parent = if from_provider {
            StorageOptionsAccessor::with_provider(Arc::new(StaticMockStorageOptionsProvider {
                options,
            }))
        } else {
            StorageOptionsAccessor::with_static_options(options)
        };
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(parent).scoped_to_base(Some(1))),
            ..Default::default()
        };
        let store = HuggingfaceStoreProvider
            .new_store_with_test_endpoint(
                Url::parse("hf://datasets/acme/repo@pinned").unwrap(),
                &params,
                &server.uri(),
            )
            .await
            .unwrap();
        TEST_ENV.with(|env| env.borrow_mut().clear());

        store
            .read_one_all(&Path::from("payload.bin"))
            .await
            .unwrap();
        let requests = server.received_requests().await.unwrap();
        assert!(!requests.is_empty());
        for request in requests {
            assert_eq!(
                request.headers.get("authorization").unwrap(),
                "Bearer synthetic-scoped-token"
            );
        }
    }

    /// The ambient token still fills in a missing token when the options come
    /// from a provider.
    #[tokio::test]
    async fn ambient_hf_token_fills_missing_provider_token() {
        TEST_ENV.with(|env| {
            env.borrow_mut()
                .insert("HF_TOKEN".to_string(), TEST_TOKEN.to_string())
        });
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(header("authorization", TEST_AUTH))
            .and(path("/datasets/acme/repo/resolve/pinned/payload.bin"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"payload".to_vec()))
            .mount(&server)
            .await;
        let accessor =
            StorageOptionsAccessor::with_provider(Arc::new(StaticMockStorageOptionsProvider {
                options: HashMap::from([("hf_download_mode".to_string(), "http".to_string())]),
            }));
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(accessor)),
            ..Default::default()
        };
        let store = HuggingfaceStoreProvider
            .new_store_with_test_endpoint(
                Url::parse("hf://datasets/acme/repo@pinned").unwrap(),
                &params,
                &server.uri(),
            )
            .await
            .unwrap();
        TEST_ENV.with(|env| env.borrow_mut().clear());

        assert_eq!(
            store
                .read_one_all(&Path::from("payload.bin"))
                .await
                .unwrap(),
            Bytes::from_static(b"payload")
        );
    }

    #[test]
    fn ambient_hf_token_fills_missing_token() {
        let mut options = HashMap::from([
            ("repo_type".to_string(), "datasets".to_string()),
            ("repo_id".to_string(), "acme/repo".to_string()),
        ]);
        add_ambient_hf_token(&mut options, |name| {
            (name == "HUGGINGFACE_TOKEN").then(|| "synthetic-ambient-token".to_string())
        });
        let config = normalize_hf_config(&options).unwrap();
        assert_eq!(
            config.get("token").map(String::as_str),
            Some("synthetic-ambient-token")
        );
    }

    #[test]
    fn singular_repo_type_preserves_legacy_prefix() {
        let url = Url::parse("hf://dataset/acme/repo/data/file.bin").unwrap();
        let parsed = parse_hf_url(&url).unwrap();
        assert_eq!(parsed.repo_type, "dataset");
        assert_eq!(parsed.repo_id, "acme/repo");
        assert_eq!(parsed.relative_path, "data/file.bin");
        assert_eq!(
            HuggingfaceStoreProvider
                .calculate_storage_prefix(&url, None)
                .unwrap(),
            "hf$dataset@dataset/acme"
        );
    }

    #[tokio::test]
    async fn legacy_url_preserves_repository_path_and_prefix() {
        let url = Url::parse("hf://acme/repo/path/to/file").unwrap();
        let parsed = parse_hf_url(&url).unwrap();
        assert_eq!(parsed.repo_type, "model");
        assert_eq!(parsed.repo_id, "acme/repo");
        assert_eq!(parsed.revision, None);
        assert_eq!(parsed.relative_path, "path/to/file");

        let provider = HuggingfaceStoreProvider;
        assert_eq!(
            provider.extract_path(&url).unwrap().to_string(),
            "path/to/file"
        );
        assert_eq!(
            provider.calculate_storage_prefix(&url, None).unwrap(),
            "hf$acme@acme/repo"
        );

        let server = MockServer::start().await;
        let auth = RecordedAuth::default();
        let auth_in_mock = auth.clone();
        Mock::given(method("GET"))
            .and(path_regex(r"^/acme/repo/resolve/main/path/to/file$"))
            .respond_with(move |request: &MockRequest| {
                auth_in_mock.record(request);
                ResponseTemplate::new(200).set_body_bytes(b"legacy".to_vec())
            })
            .mount(&server)
            .await;

        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("hf_token".to_string(), TEST_TOKEN.to_string()),
                    ("hf_download_mode".to_string(), "http".to_string()),
                ]),
            ))),
            ..Default::default()
        };
        let store = provider
            .new_store_with_test_endpoint(url, &params, &server.uri())
            .await
            .unwrap();
        assert_eq!(store.store_prefix, "hf$acme@acme/repo");
        assert_eq!(
            store
                .read_one_all(&Path::from("path/to/file"))
                .await
                .unwrap(),
            Bytes::from_static(b"legacy")
        );
        auth.assert_all_synthetic();
    }

    #[test]
    fn prefix_for_match_treats_other_revision_as_non_match() {
        let provider = HuggingfaceStoreProvider;
        let options = HashMap::from([("hf_revision".to_string(), "commit-b".to_string())]);
        let matched = provider
            .calculate_storage_prefix_for_match(
                &Url::parse("hf://datasets/acme/repo@commit-a/data").unwrap(),
                Some(&options),
            )
            .unwrap();
        assert_eq!(matched, None);
    }

    #[test]
    fn prefix_for_match_keeps_malformed_errors() {
        let provider = HuggingfaceStoreProvider;
        let options = HashMap::from([("hf_revision".to_string(), "commit-b".to_string())]);
        let err = provider
            .calculate_storage_prefix_for_match(
                &Url::parse("hf://datasets/acme/repo@/data").unwrap(),
                Some(&options),
            )
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("revision"));
    }

    #[test]
    fn prefix_for_match_still_matches_unrelated_options() {
        let provider = HuggingfaceStoreProvider;
        let options = HashMap::from([("hf_revision".to_string(), "commit-b".to_string())]);
        assert_eq!(
            provider
                .calculate_storage_prefix_for_match(
                    &Url::parse("hf://datasets/acme/repo@commit-b/data").unwrap(),
                    Some(&options),
                )
                .unwrap()
                .as_deref(),
            Some("hf$datasets@acme/repo@commit-b")
        );
    }

    #[test]
    fn parse_at_in_path_is_not_a_revision() {
        let url = Url::parse("hf://datasets/acme/repo@0123/path/to/file@name").unwrap();
        let parsed = parse_hf_url(&url).unwrap();
        assert_eq!(parsed.revision.as_deref(), Some("0123"));
        assert_eq!(parsed.relative_path, "path/to/file@name");

        let url = Url::parse("hf://datasets/acme/repo/path/to/@name").unwrap();
        let parsed = parse_hf_url(&url).unwrap();
        assert_eq!(parsed.revision, None);
        assert_eq!(parsed.relative_path, "path/to/@name");
    }

    #[rstest]
    #[case::empty_at_end("hf://datasets/acme/repo@/path")]
    #[case::extra_at("hf://datasets/acme/repo@@rev/path")]
    #[case::encoded_space("hf://datasets/acme/repo@bad%20rev/path")]
    #[case::encoded_slash("hf://datasets/acme/repo@refs%2Fpr%2F1/path")]
    fn parse_rejects_malformed_revision(#[case] uri: &str) {
        let url = Url::parse(uri).unwrap();
        let err = parse_hf_url(&url).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string().contains("revision"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn parse_invalid_url_errors() {
        let url = Url::parse("hf://datasets/only-owner").unwrap();
        let err = parse_hf_url(&url).unwrap_err();
        assert!(err.to_string().contains("repository name"));
    }

    #[rstest]
    #[case::matching_hf(Some("pinned"), Some("pinned"), None, Some("pinned"))]
    #[case::matching_plain(None, None, Some("pinned"), Some("pinned"))]
    #[case::url_wins(Some("pinned"), None, None, Some("pinned"))]
    #[case::prefixed_option_precedence(None, Some("prefixed"), Some("plain"), Some("prefixed"))]
    fn resolve_revision(
        #[case] url_revision: Option<&str>,
        #[case] hf_revision: Option<&str>,
        #[case] revision: Option<&str>,
        #[case] expected: Option<&str>,
    ) {
        let mut options = HashMap::new();
        if let Some(value) = hf_revision {
            options.insert("hf_revision".to_string(), value.to_string());
        }
        if let Some(value) = revision {
            options.insert("revision".to_string(), value.to_string());
        }
        assert_eq!(
            resolve_hf_revision(url_revision, Some(&options))
                .unwrap()
                .as_deref(),
            expected
        );
    }

    #[rstest]
    #[case::prefixed("hf_revision")]
    #[case::unprefixed("revision")]
    fn resolve_rejects_conflicting_option(#[case] key: &str) {
        let options = HashMap::from([(key.to_string(), "other".to_string())]);
        let err = resolve_hf_revision(Some("pinned"), Some(&options)).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains(key), "unexpected error: {err}");
        assert!(
            err.to_string().contains("pinned"),
            "unexpected error: {err}"
        );
    }

    #[rstest]
    #[case::prefixed("hf_revision")]
    #[case::unprefixed("revision")]
    fn resolve_rejects_empty_option(#[case] key: &str) {
        let options = HashMap::from([(key.to_string(), String::new())]);
        let err = resolve_hf_revision(None, Some(&options)).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains(key), "unexpected error: {err}");
    }

    #[test]
    fn storage_option_revision_takes_precedence_without_url_pin() {
        let config = normalize_hf_config(&build_hf_base_options(
            "dataset",
            "acme/repo",
            resolve_hf_revision(
                None,
                Some(&HashMap::from([
                    ("hf_revision".to_string(), "prefixed".to_string()),
                    ("revision".to_string(), "plain".to_string()),
                ])),
            )
            .unwrap()
            .as_deref(),
            &StorageOptions(HashMap::new()),
        ))
        .unwrap();

        assert_eq!(config.get("revision").unwrap(), "prefixed");
    }

    #[test]
    fn normalize_prefers_hf_revision_over_revision() {
        let config = normalize_hf_config(&HashMap::from([
            ("repo_type".to_string(), "dataset".to_string()),
            ("repo_id".to_string(), "acme/repo".to_string()),
            ("hf_revision".to_string(), "prefixed".to_string()),
            ("revision".to_string(), "plain".to_string()),
        ]))
        .unwrap();

        assert_eq!(config.get("revision").unwrap(), "prefixed");
    }

    #[test]
    fn storage_options_cannot_override_url_repo_identity() {
        let config = normalize_hf_config(&build_hf_base_options(
            "dataset",
            "acme/repo",
            Some("stable"),
            &StorageOptions(HashMap::from([
                ("repo_type".to_string(), "model".to_string()),
                ("repo_id".to_string(), "other/repo".to_string()),
                ("hf_revision".to_string(), "stable".to_string()),
            ])),
        ))
        .unwrap();

        assert_eq!(config.get("repo_type").unwrap(), "dataset");
        assert_eq!(config.get("repo_id").unwrap(), "acme/repo");
        assert_eq!(config.get("revision").unwrap(), "stable");
    }

    #[test]
    fn normalize_rejects_empty_revision_option() {
        let err = normalize_hf_config(&HashMap::from([
            ("repo_type".to_string(), "dataset".to_string()),
            ("repo_id".to_string(), "acme/repo".to_string()),
            ("hf_revision".to_string(), String::new()),
        ]))
        .unwrap_err();

        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("hf_revision"));
    }

    #[test]
    fn storage_option_download_mode_takes_hf_prefix_precedence() {
        let config = normalize_hf_config(&build_hf_base_options(
            "dataset",
            "acme/repo",
            None,
            &StorageOptions(HashMap::from([
                ("download_mode".to_string(), "xet".to_string()),
                ("hf_download_mode".to_string(), "http".to_string()),
            ])),
        ))
        .unwrap();

        assert_eq!(config.get("download_mode").unwrap(), "http");
    }

    #[test]
    fn storage_option_download_mode_defaults_to_http() {
        let config = normalize_hf_config(&build_hf_base_options(
            "dataset",
            "acme/repo",
            None,
            &StorageOptions(HashMap::new()),
        ))
        .unwrap();

        assert_eq!(config.get("download_mode").unwrap(), "http");
    }

    #[rstest]
    #[case::default(None, None, None)]
    #[case::prefixed_enabled(Some("true"), None, Some("true"))]
    #[case::prefixed_disabled(Some("false"), None, Some("false"))]
    #[case::unprefixed_enabled(None, Some("true"), Some("true"))]
    #[case::unprefixed_disabled(None, Some("false"), Some("false"))]
    #[case::prefixed_takes_precedence(Some("false"), Some("true"), Some("false"))]
    fn storage_option_resolve_cache(
        #[case] prefixed: Option<&str>,
        #[case] unprefixed: Option<&str>,
        #[case] expected: Option<&str>,
    ) {
        let mut options = HashMap::new();
        if let Some(value) = prefixed {
            options.insert("hf_enable_resolve_cache".to_string(), value.to_string());
        }
        if let Some(value) = unprefixed {
            options.insert("enable_resolve_cache".to_string(), value.to_string());
        }
        let config = normalize_hf_config(&build_hf_base_options(
            "dataset",
            "acme/repo",
            None,
            &StorageOptions(options),
        ))
        .unwrap();

        assert_eq!(
            config.get("enable_resolve_cache").map(String::as_str),
            expected
        );
        build_hf_store(config).unwrap();
    }

    #[rstest]
    #[case::prefixed("hf_enable_resolve_cache", "invalid")]
    #[case::unprefixed("enable_resolve_cache", "invalid")]
    #[case::empty("hf_enable_resolve_cache", "")]
    #[case::uppercase("hf_enable_resolve_cache", "TRUE")]
    #[case::numeric("hf_enable_resolve_cache", "1")]
    #[tokio::test]
    async fn new_store_rejects_invalid_resolve_cache(#[case] key: &str, #[case] value: &str) {
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([(key.to_string(), value.to_string())]),
            ))),
            ..Default::default()
        };
        let err = HuggingfaceStoreProvider
            .new_backend(
                Url::parse("hf://datasets/acme/repo/table.lance").unwrap(),
                &params,
            )
            .await
            .unwrap_err();

        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("enable_resolve_cache"));
        assert!(err.to_string().contains("Expected true or false"));
    }

    #[rstest]
    #[case::prefixed("hf_revision")]
    #[case::unprefixed("revision")]
    #[tokio::test]
    async fn new_store_rejects_conflicting_revision_option(#[case] key: &str) {
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([(key.to_string(), "other".to_string())]),
            ))),
            ..Default::default()
        };
        let err = HuggingfaceStoreProvider
            .new_backend(
                Url::parse("hf://datasets/acme/repo@pinned/table.lance").unwrap(),
                &params,
            )
            .await
            .unwrap_err();

        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains(key), "unexpected error: {err}");
        assert!(
            err.to_string().contains("pinned"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn storage_option_preserves_client_max_retries() {
        let config = normalize_hf_config(&build_hf_base_options(
            "dataset",
            "acme/repo",
            None,
            &StorageOptions(HashMap::from([(
                "CLIENT_MAX_RETRIES".to_string(),
                "5".to_string(),
            )])),
        ))
        .unwrap();

        assert_eq!(config.get("client_max_retries").unwrap(), "5");
    }

    async fn hf_store(server: &wiremock::MockServer, options: &[(&str, &str)]) -> Storage {
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options
                    .iter()
                    .map(|(key, value)| (key.to_string(), value.to_string()))
                    .collect(),
            ))),
            ..Default::default()
        };
        HuggingfaceStoreProvider
            .new_store_with_endpoint(
                Url::parse("hf://datasets/acme/repo").unwrap(),
                &params,
                &server.uri(),
            )
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn simulated_suffix_is_rejected_before_stat() {
        let server = MockServer::start().await;
        let store = hf_store(&server, &[]).await;
        let options = crate::storage::ReadOptions {
            span: crate::storage::ReadSpan::Suffix(10),
            ..Default::default()
        };
        assert!(matches!(
            store.inner.read(&Path::from("file"), options).await,
            Err(crate::storage::Error::NotSupported { .. })
        ));
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn external_reads_bypass_cached_hf_resolution() {
        let server = MockServer::start().await;
        // A plain HTTP response to an Xet probe caches the decision to skip
        // Xet negotiation on subsequent reads of this path.
        Mock::given(method("GET"))
            .and(header("accept", "application/vnd.xet-fileinfo+json"))
            .respond_with(ResponseTemplate::new(200).set_body_string("fresh"))
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_string("cached"))
            .expect(2)
            .mount(&server)
            .await;

        let store = hf_store(
            &server,
            &[
                ("hf_download_mode", "xet"),
                ("hf_enable_resolve_cache", "true"),
            ],
        )
        .await;
        let path = Path::from("file");
        for _ in 0..2 {
            let reader = store.open(&path).await.unwrap();
            assert_eq!(reader.get_range_u64(0..6).await.unwrap(), "cached");
        }
        let external = store.open_external(&path).await.unwrap();
        assert_eq!(external.get_range_u64(0..5).await.unwrap(), "fresh");
    }

    #[rstest]
    #[case::same_oid("\"abcdef\"", true)]
    #[case::different_oid("\"fedcba\"", false)]
    #[tokio::test]
    async fn snapshot_huggingface_normalizes_listing_and_download_etags(
        #[case] header: &str,
        #[case] is_same_generation: bool,
    ) {
        use futures::TryStreamExt as _;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/datasets/acme/repo/tree/main"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                r#"[{"type":"file","oid":"abcdef","size":8,"path":"data.manifest"}]"#,
                "application/json",
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/datasets/acme/repo/resolve/main/data.manifest"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("etag", header)
                    .set_body_bytes(b"manifest".to_vec()),
            )
            .expect(1)
            .mount(&server)
            .await;
        let store = hf_store(&server, &[("download_mode", "http")]).await;
        let listed = crate::storage::operations::objects(store.inner.as_ref(), None, None)
            .try_next()
            .await
            .unwrap()
            .unwrap();
        let (downloaded, _, _) = store
            .read_snapshot_stream(&listed.location, Default::default())
            .await
            .unwrap();
        assert_eq!(listed.e_tag.as_deref(), Some("abcdef"));
        assert_eq!(listed.e_tag == downloaded.e_tag, is_same_generation);
    }

    #[tokio::test]
    async fn hf_store_honors_retry_after_before_first_retry() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        let calls = Arc::new(AtomicUsize::new(0));
        let request_times = Arc::new(Mutex::new(Vec::new()));
        let responder = {
            let calls = calls.clone();
            let request_times = request_times.clone();
            move |_request: &wiremock::Request| {
                request_times
                    .lock()
                    .unwrap()
                    .push(std::time::Instant::now());
                if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    ResponseTemplate::new(429).insert_header("retry-after", "1")
                } else {
                    ResponseTemplate::new(200).set_body_bytes(b"hf-data".to_vec())
                }
            }
        };
        Mock::given(method("GET"))
            .respond_with(responder)
            .mount(&server)
            .await;

        let store = hf_store(&server, &[("client_max_retries", "3")]).await;

        let data = store
            .inner
            .read(&Path::from("frames.lance"), Default::default())
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(data.as_ref(), b"hf-data");

        let request_times = request_times.lock().unwrap();
        assert_eq!(request_times.len(), 2);
        assert!(
            request_times[1] - request_times[0] >= std::time::Duration::from_secs(1),
            "the first retry must not start before Retry-After"
        );
    }

    #[tokio::test]
    async fn hf_store_mixed_responses_share_retry_budget() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        let calls = Arc::new(AtomicUsize::new(0));
        let request_times = Arc::new(Mutex::new(Vec::new()));
        let responder = {
            let calls = calls.clone();
            let request_times = request_times.clone();
            move |_request: &wiremock::Request| {
                request_times
                    .lock()
                    .unwrap()
                    .push(std::time::Instant::now());
                match calls.fetch_add(1, Ordering::SeqCst) {
                    0 => ResponseTemplate::new(429).insert_header("retry-after", "1"),
                    1 => ResponseTemplate::new(500),
                    2 => ResponseTemplate::new(429).insert_header("retry-after", "1"),
                    _ => ResponseTemplate::new(200).set_body_bytes(b"hf-data".to_vec()),
                }
            }
        };
        Mock::given(method("GET"))
            .respond_with(responder)
            .mount(&server)
            .await;

        // Two retries: 429 (wait), 500, then 429 (wait, terminal). The terminal
        // 429 must not start a fourth request after OpenDAL's budget is spent.
        let store = hf_store(&server, &[("client_max_retries", "2")]).await;
        let err = store
            .inner
            .read(&Path::from("frames.lance"), Default::default())
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("RateLimited"),
            "unexpected error: {err}"
        );

        let request_times = request_times.lock().unwrap();
        assert_eq!(request_times.len(), 3);
        assert!(
            request_times[1] - request_times[0] >= std::time::Duration::from_secs(1),
            "the retry after the first 429 must wait for Retry-After"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn hf_store_retains_retries_for_other_transient_errors() {
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(500))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"hf-data".to_vec()))
            .mount(&server)
            .await;

        let store = hf_store(&server, &[("client_max_retries", "3")]).await;

        let data = store
            .inner
            .read(&Path::from("frames.lance"), Default::default())
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(data.as_ref(), b"hf-data");
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn hf_store_retries_429_without_retry_after() {
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(429))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"hf-data".to_vec()))
            .mount(&server)
            .await;

        let store = hf_store(&server, &[("client_max_retries", "3")]).await;

        let data = store
            .inner
            .read(&Path::from("frames.lance"), Default::default())
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(data.as_ref(), b"hf-data");
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
    }

    #[tokio::test]
    async fn hf_store_bounds_retry_after_retries() {
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(429).insert_header("retry-after", "0"))
            .mount(&server)
            .await;

        let store = hf_store(&server, &[("client_max_retries", "2")]).await;

        let err = store
            .inner
            .read(&Path::from("frames.lance"), Default::default())
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("RateLimited"),
            "unexpected error: {err}"
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 3);
    }

    #[tokio::test(start_paused = true)]
    async fn hf_store_zero_retries_makes_one_request() {
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(429).insert_header("retry-after", "1"))
            .mount(&server)
            .await;

        let store = hf_store(&server, &[("client_max_retries", "0")]).await;

        let start = tokio::time::Instant::now();
        assert!(
            store
                .inner
                .read(&Path::from("frames.lance"), Default::default())
                .await
                .is_err()
        );
        assert!(
            start.elapsed() < std::time::Duration::from_secs(1),
            "a zero retry budget must not wait for Retry-After"
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }

    async fn hf_store_with_terminal_rate_limit(server: &wiremock::MockServer) -> Storage {
        use wiremock::matchers::method;
        use wiremock::{Mock, ResponseTemplate};

        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(429).insert_header("retry-after", "3600"))
            .mount(server)
            .await;
        hf_store(server, &[("client_max_retries", "3")]).await
    }

    #[tokio::test]
    async fn hf_reader_get_range_stops_after_terminal_rate_limit() {
        use wiremock::MockServer;

        let server = MockServer::start().await;
        let store = hf_store_with_terminal_rate_limit(&server).await;
        let reader = store.open(&Path::from("frames.lance")).await.unwrap();

        let err = reader.get_range_u64(0..4).await.unwrap_err();
        assert!(
            err.to_string().contains("exceeds the 300s retry bound"),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains("RateLimited"),
            "unexpected error: {err}"
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn hf_recursive_list_stops_after_terminal_rate_limit() {
        use futures::TryStreamExt as _;
        use wiremock::MockServer;

        let server = MockServer::start().await;
        let store = hf_store_with_terminal_rate_limit(&server).await;

        let err = store.list(None).try_next().await.unwrap_err();
        assert!(
            matches!(&err, crate::storage::Error::RateLimited {
            retry_after: Some(delay), retryable: false, ..
        } if *delay == std::time::Duration::from_secs(3600)),
            "{err}"
        );
        assert!(
            err.to_string().contains("exceeds the 300s retry bound"),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains("RateLimited"),
            "unexpected error: {err}"
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }

    #[test]
    fn storage_option_download_mode_rejects_invalid_value() {
        let err = normalize_hf_config(&build_hf_base_options(
            "dataset",
            "acme/repo",
            None,
            &StorageOptions(HashMap::from([(
                "hf_download_mode".to_string(),
                "invalid".to_string(),
            )])),
        ))
        .unwrap_err();

        assert!(
            err.to_string().contains("download_mode"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn extract_path_returns_relative() {
        let url = Url::parse("hf://datasets/acme/repo/sub/dir/table.lance").unwrap();
        let provider = HuggingfaceStoreProvider;
        let path = provider.extract_path(&url).unwrap();
        assert_eq!(path.to_string(), "sub/dir/table.lance");
    }

    #[test]
    fn extract_path_ignores_revision_and_preserves_escapes() {
        let url = Url::parse("hf://datasets/acme/repo@0123/sub%20dir/file%2Bname%40suffix.lance")
            .unwrap();
        let provider = HuggingfaceStoreProvider;
        let path = provider.extract_path(&url).unwrap();
        assert_eq!(path.to_string(), "sub dir/file+name@suffix.lance");
    }

    #[test]
    fn calculate_prefix_uses_repo_id() {
        let provider = HuggingfaceStoreProvider;
        let url = Url::parse("hf://datasets/acme/repo/path").unwrap();
        let prefix = provider.calculate_storage_prefix(&url, None).unwrap();
        assert_eq!(prefix, "hf$datasets@acme/repo");
    }

    #[test]
    fn calculate_prefix_includes_url_revision() {
        let provider = HuggingfaceStoreProvider;
        let first = provider
            .calculate_storage_prefix(
                &Url::parse("hf://datasets/acme/repo@commit-one/data").unwrap(),
                None,
            )
            .unwrap();
        let second = provider
            .calculate_storage_prefix(
                &Url::parse("hf://datasets/acme/repo@commit-two/data").unwrap(),
                None,
            )
            .unwrap();

        assert_eq!(first, "hf$datasets@acme/repo@commit-one");
        assert_eq!(second, "hf$datasets@acme/repo@commit-two");
        assert_ne!(first, second);
    }

    #[test]
    fn calculate_prefix_includes_option_revision() {
        let provider = HuggingfaceStoreProvider;
        let options = HashMap::from([("revision".to_string(), "commit-one".to_string())]);
        let prefix = provider
            .calculate_storage_prefix(
                &Url::parse("hf://datasets/acme/repo/data").unwrap(),
                Some(&options),
            )
            .unwrap();
        assert_eq!(prefix, "hf$datasets@acme/repo@commit-one");
    }

    #[test]
    fn calculate_prefix_accepts_matching_url_and_option_revision() {
        let provider = HuggingfaceStoreProvider;
        let options = HashMap::from([
            ("hf_revision".to_string(), "commit-one".to_string()),
            ("revision".to_string(), "commit-one".to_string()),
        ]);
        let prefix = provider
            .calculate_storage_prefix(
                &Url::parse("hf://datasets/acme/repo@commit-one/data").unwrap(),
                Some(&options),
            )
            .unwrap();
        assert_eq!(prefix, "hf$datasets@acme/repo@commit-one");
    }

    #[test]
    fn calculate_prefix_rejects_conflicting_option_revision() {
        let provider = HuggingfaceStoreProvider;
        let options = HashMap::from([("hf_revision".to_string(), "other".to_string())]);
        let err = provider
            .calculate_storage_prefix(
                &Url::parse("hf://datasets/acme/repo@commit-one/data").unwrap(),
                Some(&options),
            )
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("hf_revision"));
    }

    #[rstest]
    #[case::dataset("dataset")]
    #[case::model("model")]
    #[case::space("space")]
    #[case::bucket("bucket")]
    #[case::buckets("buckets")]
    #[tokio::test]
    async fn registry_separates_repositories_with_the_same_prefix(#[case] alias: &str) {
        let registry = crate::storage::StorageRegistry::default();
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([("hf_token".to_string(), TEST_TOKEN.to_string())]),
            ))),
            ..Default::default()
        };
        let open = |repo, table| {
            registry.get_store_for_authorized_read(
                Url::parse(&format!("hf://{alias}/offline-fixture/{repo}/{table}")).unwrap(),
                &params,
            )
        };
        let first = open("first", "table").await.unwrap();
        let second = open("second", "table").await.unwrap();
        let sibling = open("first", "sibling").await.unwrap();

        assert_eq!(first.store_prefix, second.store_prefix);
        assert!(!Arc::ptr_eq(&first, &second));
        #[cfg(feature = "metrics")]
        let dataset_metrics = crate::storage::metrics::base_label_mode()
            == crate::storage::metrics::BaseLabelMode::Dataset;
        #[cfg(not(feature = "metrics"))]
        let dataset_metrics = false;
        assert_eq!(Arc::ptr_eq(&first, &sibling), !dataset_metrics);
    }

    #[tokio::test]
    async fn test_dynamic_opendal_hf_store_uses_provider_token() {
        let parsed = parse_hf_url(&Url::parse("hf://datasets/acme/repo/path").unwrap()).unwrap();
        let accessor = Arc::new(StorageOptionsAccessor::with_provider(Arc::new(
            StaticMockStorageOptionsProvider {
                options: HashMap::from([
                    ("hf_token".to_string(), "dynamic-token".to_string()),
                    ("hf_enable_resolve_cache".to_string(), "true".to_string()),
                ]),
            },
        )));

        let store = DynamicOpendalBackend::new(
            "hf",
            build_hf_base_options(
                &parsed.repo_type,
                &parsed.repo_id,
                parsed.revision.as_deref(),
                &StorageOptions(HashMap::new()),
            ),
            accessor,
            normalize_hf_config,
            build_hf_store,
        );

        let current_store = store
            .current_store()
            .await
            .expect("dynamic OpenDAL HuggingFace store should build");

        assert!(current_store.to_string().contains("Opendal"));
    }

    #[rstest]
    #[case::prefixed("hf_revision")]
    #[case::unprefixed("revision")]
    #[tokio::test]
    async fn dynamic_refresh_selects_unpinned_revision(#[case] key: &str) {
        let server = MockServer::start().await;
        let auth = RecordedAuth::default();
        let auth_in_mock = auth.clone();
        Mock::given(method("GET"))
            .and(path_regex(
                r"^/datasets/acme/repo/resolve/dynamic/payload\.bin$",
            ))
            .respond_with(move |request: &MockRequest| {
                auth_in_mock.record(request);
                ResponseTemplate::new(200).set_body_bytes(b"dynamic".to_vec())
            })
            .mount(&server)
            .await;

        let accessor = Arc::new(StorageOptionsAccessor::with_initial_and_provider(
            HashMap::from([
                ("hf_download_mode".to_string(), "http".to_string()),
                ("hf_token".to_string(), TEST_TOKEN.to_string()),
                ("expires_at_millis".to_string(), "0".to_string()),
            ]),
            Arc::new(StaticMockStorageOptionsProvider {
                options: HashMap::from([(key.to_string(), "dynamic".to_string())]),
            }),
        ));
        let params = StorageParams {
            storage_options_accessor: Some(accessor),
            ..Default::default()
        };
        let store = HuggingfaceStoreProvider
            .new_store_with_test_endpoint(
                Url::parse("hf://datasets/acme/repo/payload.bin").unwrap(),
                &params,
                &server.uri(),
            )
            .await
            .unwrap();

        assert_eq!(store.store_prefix, "hf$datasets@acme/repo");
        assert_eq!(
            store
                .read_one_all(&Path::from("payload.bin"))
                .await
                .unwrap(),
            Bytes::from_static(b"dynamic")
        );
        auth.assert_all_synthetic();
    }

    #[tokio::test]
    async fn authorized_reads_keep_the_default_revision() {
        let server = MockServer::start().await;
        for revision in ["main", "dynamic"] {
            Mock::given(method("GET"))
                .and(header("authorization", TEST_AUTH))
                .and(path(format!(
                    "/datasets/acme/repo/resolve/{revision}/table/payload.bin"
                )))
                .respond_with(
                    ResponseTemplate::new(200).set_body_bytes(revision.as_bytes().to_vec()),
                )
                .mount(&server)
                .await;
        }
        let accessor = Arc::new(StorageOptionsAccessor::with_initial_and_provider(
            HashMap::from([
                (TEST_ENDPOINT_OPTION.to_string(), server.uri()),
                ("hf_token".to_string(), "expired-test-token".to_string()),
                ("expires_at_millis".to_string(), "0".to_string()),
            ]),
            Arc::new(StaticMockStorageOptionsProvider {
                options: HashMap::from([
                    ("hf_token".to_string(), TEST_TOKEN.to_string()),
                    ("hf_revision".to_string(), "dynamic".to_string()),
                    ("revision".to_string(), "dynamic".to_string()),
                ]),
            }),
        ));
        let params = StorageParams {
            storage_options_accessor: Some(accessor),
            ..Default::default()
        };
        let registry = Arc::new(crate::storage::StorageRegistry::default());
        let uri = "hf://datasets/acme/repo/table";
        let (unpinned, root) = Storage::from_uri_and_params(registry.clone(), uri, &params)
            .await
            .unwrap();
        let payload = root.join("payload.bin");
        let (cached, _) =
            Storage::from_uri_and_params_for_authorized_read(registry.clone(), uri, &params)
                .await
                .unwrap();
        let (uncached, _) =
            Storage::from_uri_and_params_for_authorized_read_uncached(registry, uri, &params)
                .await
                .unwrap();
        for store in [cached, uncached] {
            assert_eq!(
                store.read_one_all(&payload).await.unwrap(),
                Bytes::from_static(b"main")
            );
        }
        assert_eq!(
            unpinned.read_one_all(&payload).await.unwrap(),
            Bytes::from_static(b"dynamic")
        );
    }

    #[tokio::test]
    async fn dynamic_refresh_cannot_override_url_revision() {
        let server = MockServer::start().await;
        let auth = RecordedAuth::default();
        let auth_in_mock = auth.clone();
        Mock::given(method("GET"))
            .and(path_regex(
                r"^/datasets/acme/repo/resolve/pinned/payload\.bin$",
            ))
            .respond_with(move |request: &MockRequest| {
                auth_in_mock.record(request);
                ResponseTemplate::new(200).set_body_bytes(b"pinned".to_vec())
            })
            .mount(&server)
            .await;

        let accessor = Arc::new(StorageOptionsAccessor::with_initial_and_provider(
            HashMap::from([
                ("hf_download_mode".to_string(), "http".to_string()),
                ("hf_token".to_string(), TEST_TOKEN.to_string()),
                ("expires_at_millis".to_string(), "0".to_string()),
            ]),
            Arc::new(StaticMockStorageOptionsProvider {
                options: HashMap::from([
                    ("hf_revision".to_string(), "revised".to_string()),
                    ("revision".to_string(), "other".to_string()),
                ]),
            }),
        ));
        let params = StorageParams {
            storage_options_accessor: Some(accessor),
            ..Default::default()
        };
        let store = HuggingfaceStoreProvider
            .new_store_with_test_endpoint(
                Url::parse("hf://datasets/acme/repo@pinned/payload.bin").unwrap(),
                &params,
                &server.uri(),
            )
            .await
            .unwrap();

        assert_eq!(store.store_prefix, "hf$datasets@acme/repo@pinned");
        assert_eq!(
            store
                .read_one_all(&Path::from("payload.bin"))
                .await
                .unwrap(),
            Bytes::from_static(b"pinned")
        );
        auth.assert_all_synthetic();
    }

    #[tokio::test]
    async fn dynamic_refresh_cannot_override_static_option_revision() {
        let server = MockServer::start().await;
        let auth = RecordedAuth::default();
        let auth_in_mock = auth.clone();
        Mock::given(method("GET"))
            .and(path_regex(
                r"^/datasets/acme/repo/resolve/static/payload\.bin$",
            ))
            .respond_with(move |request: &MockRequest| {
                auth_in_mock.record(request);
                ResponseTemplate::new(200).set_body_bytes(b"static".to_vec())
            })
            .mount(&server)
            .await;

        let accessor = Arc::new(StorageOptionsAccessor::with_initial_and_provider(
            HashMap::from([
                ("hf_revision".to_string(), "static".to_string()),
                ("hf_download_mode".to_string(), "http".to_string()),
                ("hf_token".to_string(), TEST_TOKEN.to_string()),
                ("expires_at_millis".to_string(), "0".to_string()),
            ]),
            Arc::new(StaticMockStorageOptionsProvider {
                options: HashMap::from([
                    ("hf_revision".to_string(), "revised".to_string()),
                    ("revision".to_string(), "other".to_string()),
                ]),
            }),
        ));
        let params = StorageParams {
            storage_options_accessor: Some(accessor),
            ..Default::default()
        };
        let store = HuggingfaceStoreProvider
            .new_store_with_test_endpoint(
                Url::parse("hf://datasets/acme/repo/payload.bin").unwrap(),
                &params,
                &server.uri(),
            )
            .await
            .unwrap();

        assert_eq!(store.store_prefix, "hf$datasets@acme/repo@static");
        assert_eq!(
            store
                .read_one_all(&Path::from("payload.bin"))
                .await
                .unwrap(),
            Bytes::from_static(b"static")
        );
        auth.assert_all_synthetic();
    }
}
