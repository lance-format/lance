// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Opaque physical storage target identifiers for cross-open cache isolation.

use std::collections::HashMap;
use std::fmt;
use std::sync::LazyLock;

use lance_core::deepsize::{Context, DeepSizeOf};
use sha2::{Digest, Sha256};
use url::Url;
use uuid::Uuid;

#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
use object_store::ClientConfigKey;
#[cfg(feature = "azure")]
use object_store::azure::AzureConfigKey;
#[cfg(feature = "gcp")]
use object_store::gcp::GoogleConfigKey;

#[cfg(feature = "azure")]
use lance_core::utils::parse::str_is_truthy;

const DOMAIN_SEPARATOR: &[u8] = b"lance-io:physical-store-id:v1\0";

static SHARED_MEMORY_SALT: LazyLock<[u8; 16]> = LazyLock::new(|| *Uuid::new_v4().as_bytes());

/// Opaque, comparable identifier for a verified physical storage target.
///
/// Two [`Storage`](crate::storage::Storage) handles yield the same `PhysicalStoreId`
/// only when Lance can confirm they address the same underlying physical target
/// (same provider, bucket/container/root, and effective endpoint routing),
/// independent of rotated credentials or identity-preserving wrappers such as
/// [`IOTracker`](crate::utils::tracking_store::IOTracker).
///
/// This identifier never exposes raw URLs, endpoints, or credential options.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysicalStoreId([u8; 32]);

impl PhysicalStoreId {
    /// Return the underlying 32-byte digest.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub(crate) fn from_canonical_target(update: impl FnOnce(&mut PhysicalStoreIdHasher)) -> Self {
        let mut hasher = PhysicalStoreIdHasher::new();
        update(&mut hasher);
        hasher.finish()
    }
}

impl fmt::Debug for PhysicalStoreId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PhysicalStoreId(\"")?;
        for byte in &self.0[..8] {
            write!(f, "{byte:02x}")?;
        }
        write!(f, "...\")")
    }
}

impl fmt::Display for PhysicalStoreId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in &self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

impl DeepSizeOf for PhysicalStoreId {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        0
    }
}

pub(crate) struct PhysicalStoreIdHasher {
    hasher: Sha256,
}

impl PhysicalStoreIdHasher {
    fn new() -> Self {
        let mut hasher = Sha256::new();
        hasher.update(DOMAIN_SEPARATOR);
        Self { hasher }
    }

    pub(crate) fn update_field(&mut self, tag: u8, bytes: &[u8]) {
        self.hasher.update([tag]);
        self.hasher.update((bytes.len() as u64).to_le_bytes());
        self.hasher.update(bytes);
    }

    pub(crate) fn update_str(&mut self, tag: u8, value: &str) {
        self.update_field(tag, value.as_bytes());
    }

    #[cfg(any(feature = "aws", feature = "azure"))]
    pub(crate) fn update_bool(&mut self, tag: u8, value: bool) {
        self.update_field(tag, &[u8::from(value)]);
    }

    pub(crate) fn update_opt_str(&mut self, tag: u8, value: Option<&str>) {
        match value {
            Some(v) => {
                self.hasher.update([tag, 1]);
                self.hasher.update((v.len() as u64).to_le_bytes());
                self.hasher.update(v.as_bytes());
            }
            None => {
                self.hasher.update([tag, 0]);
            }
        }
    }

    fn finish(self) -> PhysicalStoreId {
        PhysicalStoreId(self.hasher.finalize().into())
    }
}

/// Canonicalize an explicit HTTP(S) endpoint URL while preserving trailing
/// slash distinctions verbatim (matching `object_store 0.14.3`).
///
/// Rejects empty strings, non-HTTP(S) schemes, missing hosts, userinfo, query
/// parameters, and fragments conservatively by returning `None`.
pub(crate) fn canonicalize_endpoint_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let url = Url::parse(trimmed).ok()?;
    let scheme = url.scheme();
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let host = url.host_str().filter(|h| !h.is_empty())?;
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return None;
    }

    let mut out = format!("{scheme}://{host}");
    if let Some(port) = url.port()
        && !((scheme == "http" && port == 80) || (scheme == "https" && port == 443))
    {
        use std::fmt::Write as _;
        let _ = write!(&mut out, ":{port}");
    }

    let path = url.path();
    if path == "/" {
        if trimmed.ends_with('/') {
            out.push('/');
        }
    } else {
        out.push_str(path);
    }

    Some(out)
}

/// Returns `true` when raw storage options include default HTTP headers
/// (`headers.*`) or proxy routing options that can alter physical routing.
pub(crate) fn has_custom_headers_or_proxy(options: &HashMap<String, String>) -> bool {
    options.keys().any(|key| {
        (key.len() >= 8 && key[..8].eq_ignore_ascii_case("headers."))
            || matches!(
                key.to_ascii_lowercase().as_str(),
                "proxy_url"
                    | "proxy_excludes"
                    | "aws_proxy_url"
                    | "aws_proxy_excludes"
                    | "google_proxy_url"
                    | "google_proxy_excludes"
                    | "azure_proxy_url"
                    | "azure_proxy_excludes"
                    | "http_proxy"
                    | "https_proxy"
                    | "no_proxy"
                    | "proxy"
                    | "proxy_ca_certificate"
            )
    })
}

pub(crate) fn local_physical_store_id(root: Option<&str>) -> PhysicalStoreId {
    PhysicalStoreId::from_canonical_target(|h| {
        h.update_str(1, "local");
        h.update_opt_str(2, root);
    })
}

pub(crate) fn memory_physical_store_id() -> PhysicalStoreId {
    let nonce = Uuid::new_v4();
    PhysicalStoreId::from_canonical_target(|h| {
        h.update_str(1, "memory");
        h.update_field(2, nonce.as_bytes());
    })
}

pub(crate) fn shared_memory_physical_store_id(authority: &str) -> PhysicalStoreId {
    PhysicalStoreId::from_canonical_target(|h| {
        h.update_str(1, "shared-memory");
        h.update_field(2, &*SHARED_MEMORY_SALT);
        h.update_str(3, authority);
    })
}

#[cfg(feature = "aws")]
pub(crate) fn aws_physical_store_id(
    bucket: &str,
    region: &str,
    is_s3_express: bool,
    virtual_hosted_style_request: bool,
    endpoint: Option<&str>,
    has_proxy: bool,
) -> Option<PhysicalStoreId> {
    if bucket.is_empty() || region.is_empty() || has_proxy {
        return None;
    }
    let canonical_endpoint = match endpoint {
        Some(raw) => Some(canonicalize_endpoint_url(raw)?),
        None => None,
    };
    Some(PhysicalStoreId::from_canonical_target(|h| {
        h.update_str(1, "aws");
        h.update_str(2, bucket);
        h.update_str(3, region);
        h.update_bool(4, is_s3_express);
        h.update_bool(5, virtual_hosted_style_request);
        h.update_opt_str(6, canonical_endpoint.as_deref());
    }))
}

#[cfg(feature = "gcp")]
pub(crate) fn gcs_physical_store_id(
    bucket: &str,
    gcs_options: &HashMap<GoogleConfigKey, String>,
    raw_options: &HashMap<String, String>,
) -> Option<PhysicalStoreId> {
    if bucket.is_empty() || has_custom_headers_or_proxy(raw_options) {
        return None;
    }
    if gcs_options.keys().any(|k| {
        matches!(
            k,
            GoogleConfigKey::Client(ClientConfigKey::ProxyUrl | ClientConfigKey::ProxyExcludes)
        )
    }) {
        return None;
    }

    let canonical_endpoint = match gcs_options.get(&GoogleConfigKey::BaseUrl) {
        Some(raw) if !raw.trim().is_empty() => Some(canonicalize_endpoint_url(raw)?),
        _ => {
            if std::env::var_os("STORAGE_EMULATOR_HOST").is_some_and(|v| !v.is_empty()) {
                return None;
            }
            if gcs_options.contains_key(&GoogleConfigKey::ServiceAccount)
                || gcs_options.contains_key(&GoogleConfigKey::ServiceAccountKey)
                || gcs_options.contains_key(&GoogleConfigKey::ApplicationCredentials)
                || std::env::var_os("GOOGLE_APPLICATION_CREDENTIALS").is_some_and(|v| !v.is_empty())
            {
                return None;
            }
            None
        }
    };

    Some(PhysicalStoreId::from_canonical_target(|h| {
        h.update_str(1, "gcp");
        h.update_str(2, bucket);
        h.update_opt_str(3, canonical_endpoint.as_deref());
    }))
}

#[cfg(feature = "azure")]
fn is_pure_auth_azure_sas_key(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "sv" | "ss"
            | "srt"
            | "sp"
            | "se"
            | "st"
            | "spr"
            | "sig"
            | "sr"
            | "sip"
            | "si"
            | "skoid"
            | "sktid"
            | "skt"
            | "ske"
            | "sks"
            | "skv"
            | "sdd"
            | "ses"
    )
}

#[cfg(feature = "azure")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn azure_physical_store_id(
    base_path: &Url,
    container: &str,
    account: &str,
    use_fabric_endpoint: bool,
    endpoint: Option<&str>,
    azure_options: &HashMap<AzureConfigKey, String>,
    raw_options: &HashMap<String, String>,
    has_dynamic_provider: bool,
) -> Option<PhysicalStoreId> {
    if has_dynamic_provider
        || base_path.query().is_some()
        || container.is_empty()
        || account.is_empty()
        || has_custom_headers_or_proxy(raw_options)
    {
        return None;
    }
    if azure_options.keys().any(|k| {
        matches!(
            k,
            AzureConfigKey::Client(ClientConfigKey::ProxyUrl | ClientConfigKey::ProxyExcludes)
        )
    }) {
        return None;
    }
    if azure_options
        .get(&AzureConfigKey::UseEmulator)
        .is_some_and(|v| str_is_truthy(v))
    {
        return None;
    }
    if let Some(sas) = azure_options.get(&AzureConfigKey::SasKey) {
        let pairs = object_store::azure::split_sas(sas).ok()?;
        if pairs.is_empty() || pairs.iter().any(|(k, _)| !is_pure_auth_azure_sas_key(k)) {
            return None;
        }
    }

    let canonical_endpoint = match endpoint {
        Some(raw) if !raw.trim().is_empty() => Some(canonicalize_endpoint_url(raw)?),
        _ => None,
    };

    let normalized_url_host = if base_path.authority().contains('@') {
        base_path.host_str().map(|h| h.to_ascii_lowercase())
    } else {
        None
    };

    Some(PhysicalStoreId::from_canonical_target(|h| {
        h.update_str(1, "azure");
        h.update_str(2, container);
        h.update_str(3, account);
        h.update_opt_str(4, normalized_url_host.as_deref());
        h.update_bool(5, use_fabric_endpoint);
        h.update_opt_str(6, canonical_endpoint.as_deref());
    }))
}

#[cfg(any(feature = "oss", feature = "tencent", feature = "tos"))]
fn is_allowed_opendal_key(key: &str, allow_addressing_style: bool) -> bool {
    if allow_addressing_style && key == "addressing_style" {
        return true;
    }
    matches!(
        key,
        "bucket"
            | "endpoint"
            | "root"
            | "access_key_id"
            | "access_key_secret"
            | "secret_access_key"
            | "secret_id"
            | "secret_key"
            | "security_token"
            | "region"
            | "allow_anonymous"
            | "role_arn"
            | "oidc_provider_arn"
            | "oidc_token_file"
            | "role_session_name"
            | "sts_endpoint"
            | "disable_config_load"
            | "client_max_retries"
            | "timeout"
            | "connect_timeout"
    )
}

#[cfg(any(feature = "oss", feature = "tencent", feature = "tos"))]
pub(crate) fn opendal_physical_store_id(
    kind: &str,
    config: &HashMap<String, String>,
    allow_addressing_style: bool,
) -> Option<PhysicalStoreId> {
    let mut normalized = HashMap::with_capacity(config.len());
    for (key, value) in config {
        let lower = key.to_ascii_lowercase();
        if !is_allowed_opendal_key(&lower, allow_addressing_style) {
            return None;
        }
        if let Some(prev) = normalized.insert(lower, value.as_str())
            && prev != value.as_str()
        {
            return None;
        }
    }

    let bucket = normalized.get("bucket").copied().filter(|b| !b.is_empty())?;
    let endpoint = normalized.get("endpoint").copied()?;
    let canonical_endpoint = canonicalize_endpoint_url(endpoint)?;
    let normalized_root = normalized.get("root").copied().unwrap_or("");

    let oss_addressing_style = if allow_addressing_style {
        match normalized
            .get("addressing_style")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            None | Some("") | Some("virtual") => Some("virtual"),
            Some("cname") => Some("cname"),
            Some("path") => Some("path"),
            Some(_) => return None,
        }
    } else {
        None
    };

    Some(PhysicalStoreId::from_canonical_target(|h| {
        h.update_str(1, kind);
        h.update_str(2, bucket);
        h.update_str(3, &canonical_endpoint);
        h.update_str(4, normalized_root);
        h.update_opt_str(5, oss_addressing_style);
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{
        BackendWrapper, Storage, StorageBackend, StorageOptionsAccessor, StorageParams,
        StorageProvider, StorageRegistry, providers::BackendConfig,
    };
    use crate::utils::tracking_store::IOTracker;
    use std::sync::Arc;

    #[test]
    fn test_canonicalize_endpoint_url_preserves_trailing_slash_and_rejects_unsafe() {
        assert_eq!(
            canonicalize_endpoint_url("HTTPS://EXAMPLE.COM:443"),
            Some("https://example.com".to_string())
        );
        assert_eq!(
            canonicalize_endpoint_url("https://example.com/"),
            Some("https://example.com/".to_string())
        );
        assert_ne!(
            canonicalize_endpoint_url("https://example.com"),
            canonicalize_endpoint_url("https://example.com/")
        );
        assert_ne!(
            canonicalize_endpoint_url("https://example.com/prefix"),
            canonicalize_endpoint_url("https://example.com/prefix/")
        );
        assert_eq!(
            canonicalize_endpoint_url("http://127.0.0.1:80/p"),
            Some("http://127.0.0.1/p".to_string())
        );
        assert_eq!(
            canonicalize_endpoint_url("http://127.0.0.1:9000/p/"),
            Some("http://127.0.0.1:9000/p/".to_string())
        );

        // Conservative rejections
        assert_eq!(canonicalize_endpoint_url(""), None);
        assert_eq!(canonicalize_endpoint_url("   "), None);
        assert_eq!(canonicalize_endpoint_url("ftp://example.com"), None);
        assert_eq!(
            canonicalize_endpoint_url("https://user:pass@example.com"),
            None
        );
        assert_eq!(
            canonicalize_endpoint_url("https://example.com?foo=bar"),
            None
        );
        assert_eq!(canonicalize_endpoint_url("https://example.com#frag"), None);
    }

    #[test]
    fn test_debug_display_redacts_secrets_and_urls() {
        let id = local_physical_store_id(Some("/secret/tenant/endpoint"));
        let dbg = format!("{id:?}");
        let disp = format!("{id}");
        assert!(dbg.starts_with("PhysicalStoreId(\""));
        assert!(dbg.ends_with("...\")"));
        assert_eq!(disp.len(), 64);
        assert!(!dbg.contains("secret"));
        assert!(!disp.contains("secret"));
        assert_eq!(id.as_bytes().len(), 32);
    }

    #[tokio::test]
    async fn test_local_memory_shared_memory_and_wrappers() {
        let local1 = Storage::local();
        let local2 = Storage::local();
        assert!(local1.physical_store_id().is_some());
        assert_eq!(local1.physical_store_id(), local2.physical_store_id());

        let tmp_a = tempfile::tempdir().unwrap();
        let tmp_b = tempfile::tempdir().unwrap();
        let rooted_a = crate::storage::providers::local::rooted_local_store_for_test(
            tmp_a.path(),
            "file$a".to_string(),
        )
        .unwrap();
        let rooted_b = crate::storage::providers::local::rooted_local_store_for_test(
            tmp_b.path(),
            "file$b".to_string(),
        )
        .unwrap();
        assert!(rooted_a.physical_store_id().is_some());
        assert_ne!(rooted_a.physical_store_id(), local1.physical_store_id());
        assert_ne!(rooted_a.physical_store_id(), rooted_b.physical_store_id());

        // Memory stores mint distinct IDs per instance
        let mem1 = Storage::memory();
        let mem2 = Storage::memory();
        assert!(mem1.physical_store_id().is_some());
        assert!(mem2.physical_store_id().is_some());
        assert_ne!(mem1.physical_store_id(), mem2.physical_store_id());
        assert!(mem1.builtin_physical_store_kind().is_none());

        // SharedMemory stores match by authority
        let reg1 = Arc::new(StorageRegistry::default());
        let reg2 = Arc::new(StorageRegistry::default());
        let (sm1, _) = Storage::from_uri_and_params(
            reg1.clone(),
            "shared-memory://alpha/",
            &StorageParams::default(),
        )
        .await
        .unwrap();
        let (sm2, _) = Storage::from_uri_and_params(
            reg2.clone(),
            "shared-memory://alpha/",
            &StorageParams::default(),
        )
        .await
        .unwrap();
        let (sm3, _) = Storage::from_uri_and_params(
            reg2,
            "shared-memory://beta/",
            &StorageParams::default(),
        )
        .await
        .unwrap();
        assert!(sm1.physical_store_id().is_some());
        assert_eq!(sm1.physical_store_id(), sm2.physical_store_id());
        assert_ne!(sm1.physical_store_id(), sm3.physical_store_id());
        assert!(sm1.builtin_physical_store_kind().is_none());

        // IOTracker preserves identity; default BackendWrapper clears it
        let mut tracked = Storage::local();
        let orig_id = tracked.physical_store_id();
        tracked.apply_wrapper(&IOTracker::default());
        assert_eq!(tracked.physical_store_id(), orig_id);

        #[derive(Debug)]
        struct DefaultWrapper;
        impl BackendWrapper for DefaultWrapper {
            fn wrap(
                &self,
                _store_prefix: &str,
                original: Arc<dyn StorageBackend>,
            ) -> Arc<dyn StorageBackend> {
                original
            }
        }
        tracked.apply_wrapper(&DefaultWrapper);
        assert!(tracked.physical_store_id().is_none());
    }

    #[tokio::test]
    async fn test_custom_and_delegating_provider_returns_none() {
        #[derive(Debug)]
        struct DelegatingProvider;
        #[lance_derive::async_trait]
        impl StorageProvider for DelegatingProvider {
            async fn new_backend(
                &self,
                base_path: Url,
                params: &StorageParams,
            ) -> lance_core::Result<BackendConfig> {
                let mut cfg = crate::storage::providers::local::FileStoreProvider
                    .new_backend(base_path, params)
                    .await?;
                // Replace backend so capability_owner no longer matches
                cfg.backend = crate::storage::backend::object_store::from_object_store(Arc::new(
                    object_store::memory::InMemory::new(),
                ));
                Ok(cfg)
            }
        }

        let reg = Arc::new(StorageRegistry::empty());
        reg.register("custom", Arc::new(DelegatingProvider));
        let (store, _) = Storage::from_uri_and_params(
            reg,
            "custom:///tmp/test",
            &StorageParams::default(),
        )
        .await
        .unwrap();
        assert!(store.physical_store_id().is_none());
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn test_aws_physical_store_id_routing_and_guards() {
        let make_s3 = |uri: &str, opts: HashMap<String, String>| async move {
            let reg = Arc::new(StorageRegistry::default());
            let params = StorageParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(opts),
                )),
                ..Default::default()
            };
            Storage::from_uri_and_params(reg, uri, &params)
                .await
                .unwrap()
                .0
        };

        let base_opts = |ep: &str, key: &str, token: &str| {
            HashMap::from([
                ("aws_region".to_string(), "us-east-1".to_string()),
                ("aws_endpoint".to_string(), ep.to_string()),
                ("aws_access_key_id".to_string(), key.to_string()),
                ("aws_secret_access_key".to_string(), "secret".to_string()),
                ("aws_session_token".to_string(), token.to_string()),
                ("allow_http".to_string(), "true".to_string()),
            ])
        };

        let s1 = make_s3(
            "s3://shared-bucket/idx",
            base_opts("http://127.0.0.1:9000", "AK1", "TOK1"),
        )
        .await;
        // Rotated credentials + uppercase host + s3+ddb query -> identical PhysicalStoreId
        let s1_rot = make_s3(
            "s3+ddb://shared-bucket/idx?ddbTableName=locks",
            base_opts("HTTP://127.0.0.1:9000", "AK2", "TOK2"),
        )
        .await;
        // Trailing slash difference -> distinct PhysicalStoreId
        let s1_slash = make_s3(
            "s3://shared-bucket/idx",
            base_opts("http://127.0.0.1:9000/", "AK1", "TOK1"),
        )
        .await;
        // Different endpoint on same bucket -> distinct PhysicalStoreId
        let s2 = make_s3(
            "s3://shared-bucket/idx",
            base_opts("http://127.0.0.1:9001", "AK1", "TOK1"),
        )
        .await;

        assert!(s1.physical_store_id().is_some());
        assert_eq!(s1.physical_store_id(), s1_rot.physical_store_id());
        assert_ne!(s1.physical_store_id(), s1_slash.physical_store_id());
        assert_ne!(s1.physical_store_id(), s2.physical_store_id());

        // Virtual hosted style sensitivity
        let mut vh_opts = base_opts("http://127.0.0.1:9000", "AK1", "TOK1");
        vh_opts.insert("virtual_hosted_style_request".to_string(), "true".to_string());
        let s1_vh = make_s3("s3://shared-bucket/idx", vh_opts).await;
        assert_ne!(s1.physical_store_id(), s1_vh.physical_store_id());

        // Region sensitivity
        let mut reg_opts = base_opts("http://127.0.0.1:9000", "AK1", "TOK1");
        reg_opts.insert("aws_region".to_string(), "us-west-2".to_string());
        let s1_west = make_s3("s3://shared-bucket/idx", reg_opts).await;
        assert_ne!(s1.physical_store_id(), s1_west.physical_store_id());

        // Headers, proxy, and use_opendal -> None
        let mut hdr_opts = base_opts("http://127.0.0.1:9000", "AK1", "TOK1");
        hdr_opts.insert("headers.x-tenant".to_string(), "a".to_string());
        assert!(
            make_s3("s3://shared-bucket/idx", hdr_opts)
                .await
                .physical_store_id()
                .is_none()
        );

        let mut proxy_opts = base_opts("http://127.0.0.1:9000", "AK1", "TOK1");
        proxy_opts.insert("proxy_url".to_string(), "http://127.0.0.1:8080".to_string());
        assert!(
            make_s3("s3://shared-bucket/idx", proxy_opts)
                .await
                .physical_store_id()
                .is_none()
        );

        let mut opendal_opts = base_opts("http://127.0.0.1:9000", "AK1", "TOK1");
        opendal_opts.insert("use_opendal".to_string(), "true".to_string());
        assert!(
            make_s3("s3://shared-bucket/idx", opendal_opts)
                .await
                .physical_store_id()
                .is_none()
        );

        // PrefixWrapper clears identity
        let reg = Arc::new(StorageRegistry::default());
        let params = StorageParams {
            backend_wrappers: vec![Arc::new(crate::storage::test_utils::prefix::PrefixWrapper)],
            storage_options_accessor: Some(Arc::new(
                StorageOptionsAccessor::with_static_options(base_opts(
                    "http://127.0.0.1:9000",
                    "AK1",
                    "TOK1",
                )),
            )),
            ..Default::default()
        };
        let (wrapped, _) =
            Storage::from_uri_and_params(reg, "s3://shared-bucket/idx", &params)
                .await
                .unwrap();
        assert!(wrapped.physical_store_id().is_none());
    }

    #[cfg(feature = "azure")]
    #[test]
    fn test_azure_physical_store_id_sas_and_routing() {
        let base = Url::parse("az://container/path").unwrap();
        let make_opts = |sas: &str| {
            HashMap::from([
                (AzureConfigKey::AccountName, "acct".to_string()),
                (AzureConfigKey::SasKey, sas.to_string()),
            ])
        };

        // Pure-auth SAS with rotated sig/se -> identical PhysicalStoreId
        let sas1 = "sv=2022-11-02&ss=b&srt=o&sp=r&se=2027-01-01T00:00:00Z&sig=AAA";
        let sas2 = "sv=2022-11-02&ss=b&srt=o&sp=r&se=2028-01-01T00:00:00Z&sig=BBB";
        let id1 = azure_physical_store_id(
            &base,
            "container",
            "acct",
            false,
            None,
            &make_opts(sas1),
            &HashMap::new(),
            false,
        );
        let id2 = azure_physical_store_id(
            &base,
            "container",
            "acct",
            false,
            None,
            &make_opts(sas2),
            &HashMap::new(),
            false,
        );
        assert!(id1.is_some());
        assert_eq!(id1, id2);

        // Non-auth SAS query params (raw AND percent-encoded) -> None
        for bad_sas in [
            "sv=2022-11-02&sig=AAA&versionid=1",
            "sv=2022-11-02&sig=AAA&snapshot=2026-01-01",
            "sv=2022-11-02&sig=AAA&rsct=text/plain",
            "sv=2022-11-02&sig=AAA%26versionid=1",
            "sv=2022-11-02&sig=AAA&%76ersionid=1",
        ] {
            let id = azure_physical_store_id(
                &base,
                "container",
                "acct",
                false,
                None,
                &make_opts(bad_sas),
                &HashMap::new(),
                false,
            );
            assert!(id.is_none(), "expected None for SAS: {bad_sas}");
        }

        // Dynamic Azure provider -> None
        assert!(
            azure_physical_store_id(
                &base,
                "container",
                "acct",
                false,
                None,
                &make_opts(sas1),
                &HashMap::new(),
                true,
            )
            .is_none()
        );

        // URL query -> None
        let with_query = Url::parse("az://container/path?versionid=1").unwrap();
        assert!(
            azure_physical_store_id(
                &with_query,
                "container",
                "acct",
                false,
                None,
                &make_opts(sas1),
                &HashMap::new(),
                false,
            )
            .is_none()
        );

        // UseEmulator -> None
        let mut emu = make_opts(sas1);
        emu.insert(AzureConfigKey::UseEmulator, "true".to_string());
        assert!(
            azure_physical_store_id(
                &base,
                "container",
                "acct",
                false,
                None,
                &emu,
                &HashMap::new(),
                false,
            )
            .is_none()
        );

        // Distinct authority hosts (Fabric vs Blob) -> distinct IDs
        let blob_url = Url::parse("az://c@acct.blob.core.windows.net/p").unwrap();
        let fabric_url = Url::parse("abfss://c@onelake.dfs.fabric.microsoft.com/p").unwrap();
        let blob_id = azure_physical_store_id(
            &blob_url,
            "c",
            "acct",
            false,
            None,
            &HashMap::new(),
            &HashMap::new(),
            false,
        );
        let fabric_id = azure_physical_store_id(
            &fabric_url,
            "c",
            "acct",
            true,
            None,
            &HashMap::new(),
            &HashMap::new(),
            false,
        );
        assert!(blob_id.is_some());
        assert!(fabric_id.is_some());
        assert_ne!(blob_id, fabric_id);
    }

    #[cfg(feature = "gcp")]
    #[test]
    fn test_gcs_physical_store_id_base_url_and_service_account_guard() {
        let opts_a = HashMap::from([(
            GoogleConfigKey::BaseUrl,
            "https://gcs-a.example.com".to_string(),
        )]);
        let opts_b = HashMap::from([(
            GoogleConfigKey::BaseUrl,
            "https://gcs-b.example.com".to_string(),
        )]);
        let id_a = gcs_physical_store_id("bucket", &opts_a, &HashMap::new());
        let id_b = gcs_physical_store_id("bucket", &opts_b, &HashMap::new());
        assert!(id_a.is_some());
        assert!(id_b.is_some());
        assert_ne!(id_a, id_b);

        // Unset BaseUrl + service account JSON -> None (gcs_base_url risk)
        let sa_opts = HashMap::from([(
            GoogleConfigKey::ServiceAccountKey,
            "{}".to_string(),
        )]);
        assert!(gcs_physical_store_id("bucket", &sa_opts, &HashMap::new()).is_none());

        // Explicit BaseUrl overrides service account JSON ambiguity
        let sa_with_base = HashMap::from([
            (
                GoogleConfigKey::BaseUrl,
                "https://gcs-a.example.com".to_string(),
            ),
            (GoogleConfigKey::ServiceAccountKey, "{}".to_string()),
        ]);
        assert_eq!(
            gcs_physical_store_id("bucket", &sa_with_base, &HashMap::new()),
            id_a
        );
    }

    #[cfg(any(feature = "oss", feature = "tencent", feature = "tos"))]
    #[test]
    fn test_opendal_physical_store_id_allowlist_and_oss_addressing_style() {
        let base = |style: Option<&str>| {
            let mut m = HashMap::from([
                ("bucket".to_string(), "b".to_string()),
                ("endpoint".to_string(), "https://oss.example.com".to_string()),
                ("root".to_string(), "/".to_string()),
                ("access_key_id".to_string(), "ak1".to_string()),
                ("access_key_secret".to_string(), "sk1".to_string()),
            ]);
            if let Some(s) = style {
                m.insert("addressing_style".to_string(), s.to_string());
            }
            m
        };

        let id_default = opendal_physical_store_id("oss", &base(None), true);
        let id_virtual = opendal_physical_store_id("oss", &base(Some("virtual")), true);
        let id_cname = opendal_physical_store_id("oss", &base(Some("cname")), true);
        let id_path = opendal_physical_store_id("oss", &base(Some("path")), true);
        assert!(id_default.is_some());
        assert_eq!(id_default, id_virtual);
        assert_ne!(id_virtual, id_cname);
        assert_ne!(id_virtual, id_path);
        assert_ne!(id_cname, id_path);
        assert!(opendal_physical_store_id("oss", &base(Some("unknown")), true).is_none());

        // Rotated credentials produce identical ID
        let mut rotated = base(Some("virtual"));
        rotated.insert("access_key_id".to_string(), "ak2".to_string());
        rotated.insert("security_token".to_string(), "sts2".to_string());
        assert_eq!(opendal_physical_store_id("oss", &rotated, true), id_virtual);

        // COS enable_versioning and unknown OpenDAL options -> None
        let mut cos = HashMap::from([
            ("bucket".to_string(), "b".to_string()),
            (
                "endpoint".to_string(),
                "https://cos.ap-shanghai.myqcloud.com".to_string(),
            ),
            ("root".to_string(), "/".to_string()),
        ]);
        assert!(opendal_physical_store_id("cos", &cos, false).is_some());
        cos.insert("enable_versioning".to_string(), "true".to_string());
        assert!(opendal_physical_store_id("cos", &cos, false).is_none());
    }
}
