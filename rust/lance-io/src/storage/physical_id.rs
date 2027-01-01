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

#[cfg(any(feature = "azure", feature = "gcp"))]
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

pub struct PhysicalStoreIdHasher {
    hasher: Sha256,
}

impl PhysicalStoreIdHasher {
    fn new() -> Self {
        let mut hasher = Sha256::new();
        hasher.update(DOMAIN_SEPARATOR);
        Self { hasher }
    }

    pub fn update_field(&mut self, tag: u8, bytes: &[u8]) {
        self.hasher.update([tag]);
        self.hasher.update((bytes.len() as u64).to_le_bytes());
        self.hasher.update(bytes);
    }

    pub fn update_str(&mut self, tag: u8, value: &str) {
        self.update_field(tag, value.as_bytes());
    }

    #[cfg(any(feature = "aws", feature = "azure"))]
    pub fn update_bool(&mut self, tag: u8, value: bool) {
        self.update_field(tag, &[u8::from(value)]);
    }

    pub fn update_opt_str(&mut self, tag: u8, value: Option<&str>) {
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
#[cfg_attr(
    not(any(
        feature = "aws",
        feature = "gcp",
        feature = "azure",
        feature = "oss",
        feature = "tencent",
        feature = "huggingface",
        test
    )),
    allow(dead_code)
)]
pub fn canonicalize_endpoint_url(raw: &str) -> Option<String> {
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
pub fn has_custom_headers_or_proxy(options: &HashMap<String, String>) -> bool {
    options.keys().any(|key| {
        key.as_bytes()
            .get(..8)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"headers."))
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

pub fn local_physical_store_id(root: Option<&str>) -> PhysicalStoreId {
    PhysicalStoreId::from_canonical_target(|h| {
        h.update_str(1, "local");
        h.update_opt_str(2, root);
    })
}

pub fn memory_physical_store_id() -> PhysicalStoreId {
    let nonce = Uuid::new_v4();
    PhysicalStoreId::from_canonical_target(|h| {
        h.update_str(1, "memory");
        h.update_field(2, nonce.as_bytes());
    })
}

pub fn shared_memory_physical_store_id(authority: &str) -> PhysicalStoreId {
    PhysicalStoreId::from_canonical_target(|h| {
        h.update_str(1, "shared-memory");
        h.update_field(2, &*SHARED_MEMORY_SALT);
        h.update_str(3, authority);
    })
}

#[cfg(feature = "aws")]
#[allow(clippy::too_many_arguments)]
pub fn aws_physical_store_id(
    base_path: &Url,
    configured_bucket: Option<&str>,
    region: &str,
    is_s3_express: bool,
    virtual_hosted_style_request: bool,
    use_dualstack_endpoint: bool,
    endpoint: Option<&str>,
    has_proxy: bool,
) -> Option<PhysicalStoreId> {
    if region.is_empty() || has_proxy {
        return None;
    }
    // `object_store::aws::AmazonS3Builder::with_url` defers URL parsing until
    // `build()`. Mirror its `parse_url` resolution for `s3://` / `s3a://` and
    // fail closed if an explicit `Bucket` option disagrees with the URL host.
    let url_bucket = match base_path.scheme() {
        "s3" | "s3a" => base_path.host_str().filter(|h| !h.is_empty())?,
        _ => return None,
    };
    if let Some(explicit) = configured_bucket.filter(|b| !b.is_empty())
        && explicit != url_bucket
    {
        return None;
    }
    let canonical_endpoint = match endpoint {
        Some(raw) => Some(canonicalize_endpoint_url(raw)?),
        None => None,
    };
    Some(PhysicalStoreId::from_canonical_target(|h| {
        h.update_str(1, "aws");
        h.update_str(2, url_bucket);
        h.update_str(3, region);
        h.update_bool(4, is_s3_express);
        h.update_bool(5, virtual_hosted_style_request);
        h.update_bool(6, use_dualstack_endpoint);
        h.update_opt_str(7, canonical_endpoint.as_deref());
    }))
}

#[cfg(feature = "gcp")]
const DEFAULT_GCS_BASE_URL: &str = "https://storage.googleapis.com";

/// Mirror `object_store::gcp::GoogleCloudStorageBuilder::build` (`0.14.3`):
/// only explicit `ServiceAccountKey` JSON (already snapshotted from any
/// `ServiceAccount` file before building the backend) can supply a
/// `gcs_base_url` override; ADC (`ApplicationCredentials` /
/// `GOOGLE_APPLICATION_CREDENTIALS`) never overrides the GCS object endpoint.
/// Returns `None` (fail closed) if both path and key are configured, if an
/// un-snapshotted `ServiceAccount` path is passed directly, or if the
/// service-account JSON is not a JSON object with an optional string
/// `gcs_base_url`.
#[cfg(feature = "gcp")]
fn gcs_service_account_base_url(
    gcs_options: &HashMap<GoogleConfigKey, String>,
) -> Option<Option<String>> {
    match (
        gcs_options.get(&GoogleConfigKey::ServiceAccount),
        gcs_options.get(&GoogleConfigKey::ServiceAccountKey),
    ) {
        (Some(_), _) => None,
        (None, Some(key)) => {
            let serde_json::Value::Object(map) =
                serde_json::from_str::<serde_json::Value>(key).ok()?
            else {
                return None;
            };
            match map.get("gcs_base_url") {
                None | Some(serde_json::Value::Null) => Some(None),
                Some(serde_json::Value::String(url)) => Some(Some(url.clone())),
                Some(_) => None,
            }
        }
        (None, None) => Some(None),
    }
}

#[cfg(feature = "gcp")]
pub fn gcs_physical_store_id(
    bucket: &str,
    gcs_options: &HashMap<GoogleConfigKey, String>,
    raw_options: &HashMap<String, String>,
) -> Option<PhysicalStoreId> {
    if bucket.is_empty() || has_custom_headers_or_proxy(raw_options) {
        return None;
    }
    if let Some(explicit) = gcs_options
        .get(&GoogleConfigKey::Bucket)
        .filter(|b| !b.is_empty())
        && explicit != bucket
    {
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
    if gcs_options.contains_key(&GoogleConfigKey::ServiceAccount)
        && gcs_options.contains_key(&GoogleConfigKey::ServiceAccountKey)
    {
        return None;
    }

    let canonical_endpoint = match gcs_options.get(&GoogleConfigKey::BaseUrl) {
        Some(raw) => canonicalize_endpoint_url(raw)?,
        None => match gcs_service_account_base_url(gcs_options)? {
            Some(raw) => canonicalize_endpoint_url(&raw)?,
            None => canonicalize_endpoint_url(DEFAULT_GCS_BASE_URL)?,
        },
    };

    Some(PhysicalStoreId::from_canonical_target(|h| {
        h.update_str(1, "gcp");
        h.update_str(2, bucket);
        h.update_str(3, &canonical_endpoint);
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
struct ParsedAzureUrlTarget {
    container: Option<String>,
    account: Option<String>,
    endpoint: Option<String>,
    use_fabric_endpoint: bool,
}

/// Mirror `object_store::azure::MicrosoftAzureBuilder::parse_url` (`0.14.3`),
/// which defers URL parsing until `build()`. Returns `None` for unrecognized
/// URLs so identity derivation fails closed.
#[cfg(feature = "azure")]
fn parse_azure_url_target(parsed: &Url) -> Option<ParsedAzureUrlTarget> {
    let host = parsed.host_str()?;
    let validate = |s: &str| (!s.is_empty() && !s.contains('.')).then(|| s.to_string());
    let mut out = ParsedAzureUrlTarget {
        container: None,
        account: None,
        endpoint: None,
        use_fabric_endpoint: false,
    };

    match parsed.scheme() {
        "adl" | "azure" => {
            out.container = Some(validate(host)?);
        }
        "az" | "abfs" | "abfss" => {
            if parsed.username().is_empty() {
                out.container = Some(validate(host)?);
            } else {
                match host.split_once('.') {
                    Some((workspaceid, rest))
                        if rest.starts_with('z') && rest.ends_with("fabric.microsoft.com") =>
                    {
                        let (zone, _) = rest.split_once('.').unwrap_or((rest, ""));
                        out.account = Some(format!("{workspaceid}.{zone}"));
                        out.endpoint = Some(format!("https://{host}"));
                        out.container = Some(validate(parsed.username())?);
                        out.use_fabric_endpoint = true;
                    }
                    Some((a, "dfs.core.windows.net")) | Some((a, "blob.core.windows.net")) => {
                        out.account = Some(validate(a)?);
                        out.container = Some(validate(parsed.username())?);
                    }
                    Some((a, "dfs.fabric.microsoft.com"))
                    | Some((a, "blob.fabric.microsoft.com")) => {
                        out.account = Some(validate(a)?);
                        out.container = Some(validate(parsed.username())?);
                        out.use_fabric_endpoint = true;
                    }
                    _ => return None,
                }
            }
        }
        "https" => match host.split_once('.') {
            Some((workspaceid, rest))
                if rest.starts_with('z') && rest.ends_with("fabric.microsoft.com") =>
            {
                let (zone, _) = rest.split_once('.').unwrap_or((rest, ""));
                out.account = Some(format!("{workspaceid}.{zone}"));
                out.endpoint = Some(format!("https://{host}"));
                let container = parsed.path_segments()?.next().unwrap_or("");
                if !container.is_empty() {
                    out.container = Some(validate(container)?);
                }
                out.use_fabric_endpoint = true;
            }
            Some((a, "dfs.core.windows.net")) | Some((a, "blob.core.windows.net")) => {
                out.account = Some(validate(a)?);
                let container = parsed.path_segments()?.next().unwrap_or("");
                if !container.is_empty() {
                    out.container = Some(validate(container)?);
                }
            }
            Some((a, "dfs.fabric.microsoft.com")) | Some((a, "blob.fabric.microsoft.com")) => {
                out.account = Some(validate(a)?);
                let workspace = parsed.path_segments()?.next().unwrap_or("");
                if !workspace.is_empty() {
                    out.container = Some(workspace.to_string());
                }
                out.use_fabric_endpoint = true;
            }
            _ => return None,
        },
        _ => return None,
    }

    Some(out)
}

#[cfg(feature = "azure")]
#[allow(clippy::too_many_arguments)]
pub fn azure_physical_store_id(
    base_path: &Url,
    configured_container: Option<&str>,
    configured_account: Option<&str>,
    configured_use_fabric_endpoint: bool,
    configured_endpoint: Option<&str>,
    azure_options: &HashMap<AzureConfigKey, String>,
    raw_options: &HashMap<String, String>,
    has_dynamic_provider: bool,
) -> Option<PhysicalStoreId> {
    if has_dynamic_provider
        || base_path.query().is_some()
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

    let url_target = parse_azure_url_target(base_path)?;

    let configured_container = configured_container.filter(|s| !s.is_empty());
    let configured_account = configured_account.filter(|s| !s.is_empty());
    let configured_endpoint = configured_endpoint.map(str::trim).filter(|s| !s.is_empty());

    // Fail closed if explicit config options disagree with URL-derived routing.
    if let (Some(url_c), Some(cfg_c)) = (&url_target.container, configured_container)
        && url_c != cfg_c
    {
        return None;
    }
    if let (Some(url_a), Some(cfg_a)) = (&url_target.account, configured_account)
        && url_a != cfg_a
    {
        return None;
    }
    if let (Some(url_ep), Some(cfg_ep)) = (&url_target.endpoint, configured_endpoint)
        && canonicalize_endpoint_url(url_ep)? != canonicalize_endpoint_url(cfg_ep)?
    {
        return None;
    }

    let container = url_target.container.as_deref().or(configured_container)?;
    let account = url_target.account.as_deref().or(configured_account)?;
    let use_fabric_endpoint = url_target.use_fabric_endpoint || configured_use_fabric_endpoint;
    let effective_endpoint = url_target.endpoint.as_deref().or(configured_endpoint);

    let canonical_endpoint = match effective_endpoint {
        Some(raw) => Some(canonicalize_endpoint_url(raw)?),
        None => None,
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
pub fn opendal_physical_store_id(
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

    let bucket = normalized
        .get("bucket")
        .copied()
        .filter(|b| !b.is_empty())?;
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
    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    use crate::storage::StorageOptionsAccessor;
    use crate::storage::{
        BackendWrapper, Storage, StorageBackend, StorageParams, StorageProvider, StorageRegistry,
        providers::BackendConfig,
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
        let (sm3, _) =
            Storage::from_uri_and_params(reg2, "shared-memory://beta/", &StorageParams::default())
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
        reg.insert("custom", Arc::new(DelegatingProvider));
        let (store, _) =
            Storage::from_uri_and_params(reg, "custom:///tmp/test", &StorageParams::default())
                .await
                .unwrap();
        assert!(store.physical_store_id().is_none());
    }

    #[test]
    fn test_custom_header_detection_handles_multibyte_utf8_keys() {
        // Byte 8 falls inside the two-byte UTF-8 sequence for 'é'; must not panic.
        let non_ascii = HashMap::from([("abcdefgé".to_string(), "v".to_string())]);
        assert!(!has_custom_headers_or_proxy(&non_ascii));

        let mixed_case_header = HashMap::from([("HeAdErS.x-custom".to_string(), "1".to_string())]);
        assert!(has_custom_headers_or_proxy(&mixed_case_header));
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn test_aws_physical_store_id_routing_and_guards() {
        let make_s3 = |uri: &str, opts: HashMap<String, String>| {
            let uri = uri.to_string();
            async move {
                let reg = Arc::new(StorageRegistry::default());
                let params = StorageParams {
                    storage_options_accessor: Some(Arc::new(
                        StorageOptionsAccessor::with_static_options(opts),
                    )),
                    ..Default::default()
                };
                Storage::from_uri_and_params(reg, &uri, &params)
                    .await
                    .unwrap()
                    .0
            }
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
        vh_opts.insert(
            "virtual_hosted_style_request".to_string(),
            "true".to_string(),
        );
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

        // URI-only distinct buckets (no explicit aws_bucket option) -> distinct PhysicalStoreId
        let s_other_bucket = make_s3(
            "s3://other-bucket/idx",
            base_opts("http://127.0.0.1:9000", "AK1", "TOK1"),
        )
        .await;
        assert!(s_other_bucket.physical_store_id().is_some());
        assert_ne!(s1.physical_store_id(), s_other_bucket.physical_store_id());

        // Matching explicit aws_bucket -> identical PhysicalStoreId; conflicting -> None
        let mut match_bucket_opts = base_opts("http://127.0.0.1:9000", "AK1", "TOK1");
        match_bucket_opts.insert("aws_bucket".to_string(), "shared-bucket".to_string());
        assert_eq!(
            make_s3("s3://shared-bucket/idx", match_bucket_opts)
                .await
                .physical_store_id(),
            s1.physical_store_id()
        );
        let mut conflict_bucket_opts = base_opts("http://127.0.0.1:9000", "AK1", "TOK1");
        conflict_bucket_opts.insert("aws_bucket".to_string(), "other-bucket".to_string());
        assert!(
            make_s3("s3://shared-bucket/idx", conflict_bucket_opts)
                .await
                .physical_store_id()
                .is_none()
        );

        // Dual-stack endpoint sensitivity
        let mut ds_opts = base_opts("http://127.0.0.1:9000", "AK1", "TOK1");
        ds_opts.insert("use_dualstack_endpoint".to_string(), "true".to_string());
        let s1_ds = make_s3("s3://shared-bucket/idx", ds_opts).await;
        assert_ne!(s1.physical_store_id(), s1_ds.physical_store_id());

        // PrefixWrapper clears identity
        let reg = Arc::new(StorageRegistry::default());
        let params = StorageParams {
            backend_wrappers: vec![Arc::new(crate::storage::test_utils::prefix::PrefixWrapper)],
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                base_opts("http://127.0.0.1:9000", "AK1", "TOK1"),
            ))),
            ..Default::default()
        };
        let (wrapped, _) = Storage::from_uri_and_params(reg, "s3://shared-bucket/idx", &params)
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

        // Pure-auth SAS with rotated sig/se -> identical PhysicalStoreId (URI-only container)
        let sas1 = "sv=2022-11-02&ss=b&srt=o&sp=r&se=2027-01-01T00:00:00Z&sig=AAA";
        let sas2 = "sv=2022-11-02&ss=b&srt=o&sp=r&se=2028-01-01T00:00:00Z&sig=BBB";
        let id1 = azure_physical_store_id(
            &base,
            None,
            Some("acct"),
            false,
            None,
            &make_opts(sas1),
            &HashMap::new(),
            false,
        );
        let id2 = azure_physical_store_id(
            &base,
            None,
            Some("acct"),
            false,
            None,
            &make_opts(sas2),
            &HashMap::new(),
            false,
        );
        assert!(id1.is_some());
        assert_eq!(id1, id2);

        // Distinct URI-only containers with no explicit container option -> distinct IDs
        let other_container = Url::parse("az://other-container/path").unwrap();
        let id_other_container = azure_physical_store_id(
            &other_container,
            None,
            Some("acct"),
            false,
            None,
            &make_opts(sas1),
            &HashMap::new(),
            false,
        );
        assert!(id_other_container.is_some());
        assert_ne!(id1, id_other_container);

        // Conflicting explicit container or account vs URL -> None (fail closed)
        assert!(
            azure_physical_store_id(
                &base,
                Some("other-container"),
                Some("acct"),
                false,
                None,
                &make_opts(sas1),
                &HashMap::new(),
                false,
            )
            .is_none()
        );
        let abfss_url = Url::parse("abfss://c@acct.dfs.core.windows.net/p").unwrap();
        assert!(
            azure_physical_store_id(
                &abfss_url,
                None,
                Some("different-acct"),
                false,
                None,
                &HashMap::new(),
                &HashMap::new(),
                false,
            )
            .is_none()
        );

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
                None,
                Some("acct"),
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
                None,
                Some("acct"),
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
                None,
                Some("acct"),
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
                None,
                Some("acct"),
                false,
                None,
                &emu,
                &HashMap::new(),
                false,
            )
            .is_none()
        );

        // Distinct authority hosts (Fabric vs Blob) -> distinct IDs (derived from URL alone)
        let blob_url = Url::parse("az://c@acct.blob.core.windows.net/p").unwrap();
        let fabric_url = Url::parse("abfss://c@onelake.dfs.fabric.microsoft.com/p").unwrap();
        let blob_id = azure_physical_store_id(
            &blob_url,
            None,
            None,
            false,
            None,
            &HashMap::new(),
            &HashMap::new(),
            false,
        );
        let fabric_id = azure_physical_store_id(
            &fabric_url,
            None,
            None,
            false,
            None,
            &HashMap::new(),
            &HashMap::new(),
            false,
        );
        assert!(blob_id.is_some());
        assert!(fabric_id.is_some());
        assert_ne!(blob_id, fabric_id);
    }

    #[cfg(feature = "azure")]
    #[tokio::test]
    async fn test_azure_provider_uri_only_and_conflicting_options() {
        let make_az = |uri: &str, opts: HashMap<String, String>| {
            let uri = uri.to_string();
            async move {
                let reg = Arc::new(StorageRegistry::default());
                let params = StorageParams {
                    storage_options_accessor: Some(Arc::new(
                        StorageOptionsAccessor::with_static_options(opts),
                    )),
                    ..Default::default()
                };
                Storage::from_uri_and_params(reg, &uri, &params)
                    .await
                    .unwrap()
                    .0
            }
        };

        let base_opts = |key: &str| {
            HashMap::from([
                ("azure_storage_account_name".to_string(), "acct".to_string()),
                ("azure_storage_account_key".to_string(), key.to_string()),
            ])
        };

        let a1 = make_az("az://container-a/idx", base_opts("a2V5MQ==")).await;
        let a1_rot = make_az("az://container-a/idx", base_opts("a2V5Mg==")).await;
        let a2 = make_az("az://container-b/idx", base_opts("a2V5MQ==")).await;
        assert!(a1.physical_store_id().is_some());
        assert_eq!(a1.physical_store_id(), a1_rot.physical_store_id());
        assert_ne!(a1.physical_store_id(), a2.physical_store_id());

        let mut conflict = base_opts("a2V5MQ==");
        conflict.insert(
            "azure_container_name".to_string(),
            "container-b".to_string(),
        );
        assert!(
            make_az("az://container-a/idx", conflict)
                .await
                .physical_store_id()
                .is_none()
        );
    }

    #[cfg(feature = "gcp")]
    #[test]
    fn test_gcs_physical_store_id_base_url_and_service_account_resolution() {
        let id_default = gcs_physical_store_id("bucket", &HashMap::new(), &HashMap::new());
        let id_explicit_default = gcs_physical_store_id(
            "bucket",
            &HashMap::from([(
                GoogleConfigKey::BaseUrl,
                "HTTPS://STORAGE.GOOGLEAPIS.COM:443".to_string(),
            )]),
            &HashMap::new(),
        );
        let id_default_trailing_slash = gcs_physical_store_id(
            "bucket",
            &HashMap::from([(
                GoogleConfigKey::BaseUrl,
                "https://storage.googleapis.com/".to_string(),
            )]),
            &HashMap::new(),
        );
        assert!(id_default.is_some());
        assert_eq!(id_default, id_explicit_default);
        assert_ne!(id_default, id_default_trailing_slash);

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
        assert_ne!(id_a, id_default);

        // Ordinary service-account JSON (no gcs_base_url / null) resolves to default GCS endpoint
        let sa_default_1 = HashMap::from([(
            GoogleConfigKey::ServiceAccountKey,
            r#"{"client_email":"sa1@example.iam.gserviceaccount.com","private_key":"k1","private_key_id":"1"}"#
                .to_string(),
        )]);
        let sa_default_2 = HashMap::from([(
            GoogleConfigKey::ServiceAccountKey,
            r#"{"client_email":"sa2@example.iam.gserviceaccount.com","private_key":"k2","private_key_id":"2","gcs_base_url":null}"#
                .to_string(),
        )]);
        assert_eq!(
            gcs_physical_store_id("bucket", &sa_default_1, &HashMap::new()),
            id_default
        );
        assert_eq!(
            gcs_physical_store_id("bucket", &sa_default_2, &HashMap::new()),
            id_default
        );

        // Service-account JSON with gcs_base_url matches explicit BaseUrl
        let sa_custom_a = HashMap::from([(
            GoogleConfigKey::ServiceAccountKey,
            r#"{"client_email":"sa1@example.iam.gserviceaccount.com","private_key":"k1","private_key_id":"1","gcs_base_url":"https://gcs-a.example.com"}"#
                .to_string(),
        )]);
        assert_eq!(
            gcs_physical_store_id("bucket", &sa_custom_a, &HashMap::new()),
            id_a
        );

        // Un-snapshotted ServiceAccount file path fails closed in gcs_physical_store_id
        // directly (GcsStoreProvider snapshots it once into ServiceAccountKey before
        // building both the backend and PhysicalStoreId to prevent TOCTOU).
        let temp_dir = tempfile::tempdir().unwrap();
        let sa_default_path = temp_dir.path().join("sa-default.json");
        std::fs::write(
            &sa_default_path,
            r#"{"client_email":"sa@example.iam.gserviceaccount.com","private_key":"k","private_key_id":"1"}"#,
        )
        .unwrap();
        assert!(
            gcs_physical_store_id(
                "bucket",
                &HashMap::from([(
                    GoogleConfigKey::ServiceAccount,
                    sa_default_path.to_string_lossy().into_owned(),
                )]),
                &HashMap::new(),
            )
            .is_none()
        );

        // Explicit BaseUrl overrides service-account JSON gcs_base_url
        let sa_with_base = HashMap::from([
            (
                GoogleConfigKey::BaseUrl,
                "https://gcs-a.example.com".to_string(),
            ),
            (
                GoogleConfigKey::ServiceAccountKey,
                r#"{"gcs_base_url":"https://gcs-b.example.com"}"#.to_string(),
            ),
        ]);
        assert_eq!(
            gcs_physical_store_id("bucket", &sa_with_base, &HashMap::new()),
            id_a
        );

        // ADC path never overrides the GCS object endpoint in object_store 0.14.3
        let adc_path = temp_dir.path().join("adc.json");
        std::fs::write(
            &adc_path,
            r#"{"type":"authorized_user","client_id":"cid","client_secret":"csec","refresh_token":"rtok"}"#,
        )
        .unwrap();
        assert_eq!(
            gcs_physical_store_id(
                "bucket",
                &HashMap::from([(
                    GoogleConfigKey::ApplicationCredentials,
                    adc_path.to_string_lossy().into_owned(),
                )]),
                &HashMap::new(),
            ),
            id_default
        );

        // Fail-closed cases: malformed JSON, non-object JSON (including arrays `[]`),
        // invalid/empty gcs_base_url, conflicting path+key, empty BaseUrl, conflicting Bucket.
        for bad_sa_key in [
            "not-json",
            "[]",
            "null",
            "123",
            r#""string""#,
            r#"{"gcs_base_url":123}"#,
            r#"{"gcs_base_url":true}"#,
            r#"{"gcs_base_url":""}"#,
            r#"{"gcs_base_url":"https://user:pass@gcs.example.com"}"#,
        ] {
            let opts =
                HashMap::from([(GoogleConfigKey::ServiceAccountKey, bad_sa_key.to_string())]);
            assert!(
                gcs_physical_store_id("bucket", &opts, &HashMap::new()).is_none(),
                "expected None for bad service account key: {bad_sa_key}"
            );
        }
        assert!(
            gcs_physical_store_id(
                "bucket",
                &HashMap::from([(
                    GoogleConfigKey::ServiceAccount,
                    temp_dir
                        .path()
                        .join("missing.json")
                        .to_string_lossy()
                        .into_owned(),
                )]),
                &HashMap::new(),
            )
            .is_none()
        );
        assert!(
            gcs_physical_store_id(
                "bucket",
                &HashMap::from([
                    (
                        GoogleConfigKey::ServiceAccount,
                        sa_default_path.to_string_lossy().into_owned(),
                    ),
                    (GoogleConfigKey::ServiceAccountKey, "{}".to_string()),
                ]),
                &HashMap::new(),
            )
            .is_none()
        );
        assert!(
            gcs_physical_store_id(
                "bucket",
                &HashMap::from([
                    (
                        GoogleConfigKey::BaseUrl,
                        "https://gcs-a.example.com".to_string(),
                    ),
                    (
                        GoogleConfigKey::ServiceAccount,
                        sa_default_path.to_string_lossy().into_owned(),
                    ),
                    (GoogleConfigKey::ServiceAccountKey, "{}".to_string()),
                ]),
                &HashMap::new(),
            )
            .is_none()
        );
        assert!(
            gcs_physical_store_id(
                "bucket",
                &HashMap::from([(GoogleConfigKey::BaseUrl, String::new())]),
                &HashMap::new(),
            )
            .is_none()
        );
        assert!(
            gcs_physical_store_id(
                "bucket",
                &HashMap::from([(GoogleConfigKey::Bucket, "other-bucket".to_string())]),
                &HashMap::new(),
            )
            .is_none()
        );
    }

    #[cfg(feature = "gcp")]
    #[test]
    fn test_gcs_provider_physical_store_id_credentials_and_overrides() {
        // Other tests concurrently read the process environment, so run the
        // provider assertions in an isolated child process with GCS env vars
        // removed instead of mutating process-wide environment state.
        const CHILD_ENV: &str = "LANCE_TEST_GCS_PHYSICAL_STORE_ID_CHILD";
        if std::env::var_os(CHILD_ENV).is_none() {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "--exact",
                std::thread::current().name().unwrap(),
                "--nocapture",
            ])
            .env(CHILD_ENV, "1");
            for (k, _) in std::env::vars_os() {
                if k.to_str().is_some_and(|s| {
                    let lower = s.to_ascii_lowercase();
                    lower == "google_storage_token"
                        || lower.parse::<GoogleConfigKey>().is_ok()
                        || lower.starts_with("headers.")
                }) {
                    cmd.env_remove(k);
                }
            }
            let output = cmd.output().unwrap();
            assert!(
                output.status.success(),
                "child test failed: {}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
            return;
        }

        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let make_gcs = |uri: &str, opts: HashMap<String, String>| {
            let uri = uri.to_string();
            async move {
                let reg = Arc::new(StorageRegistry::default());
                let params = StorageParams {
                    storage_options_accessor: Some(Arc::new(
                        StorageOptionsAccessor::with_static_options(opts),
                    )),
                    ..Default::default()
                };
                Storage::from_uri_and_params(reg, &uri, &params)
                    .await
                    .unwrap()
                    .0
            }
        };

        let tok1 = make_gcs(
            "gs://shared-bucket/idx",
            HashMap::from([("google_storage_token".to_string(), "tok1".to_string())]),
        )
        .await;
        let tok2 = make_gcs(
            "gs://shared-bucket/idx",
            HashMap::from([("google_storage_token".to_string(), "tok2".to_string())]),
        )
        .await;
        assert!(tok1.physical_store_id().is_some());
        assert_eq!(tok1.physical_store_id(), tok2.physical_store_id());

        // Ordinary service-account key JSON (no gcs_base_url) + rotated key
        let sa_key_1 = make_gcs(
            "gs://shared-bucket/idx",
            HashMap::from([(
                "google_service_account_key".to_string(),
                r#"{"private_key":"pk1","private_key_id":"kid1","client_email":"sa1@example.iam.gserviceaccount.com","disable_oauth":true}"#
                    .to_string(),
            )]),
        )
        .await;
        let sa_key_2 = make_gcs(
            "gs://shared-bucket/idx",
            HashMap::from([(
                "google_service_account_key".to_string(),
                r#"{"private_key":"pk2","private_key_id":"kid2","client_email":"sa2@example.iam.gserviceaccount.com","disable_oauth":true}"#
                    .to_string(),
            )]),
        )
        .await;
        assert_eq!(sa_key_1.physical_store_id(), tok1.physical_store_id());
        assert_eq!(sa_key_2.physical_store_id(), tok1.physical_store_id());

        // Service-account file path (default and custom gcs_base_url)
        let temp_dir = tempfile::tempdir().unwrap();
        let sa_default_path = temp_dir.path().join("sa-default.json");
        std::fs::write(
            &sa_default_path,
            r#"{"private_key":"pk","private_key_id":"kid","client_email":"sa@example.iam.gserviceaccount.com","disable_oauth":true}"#,
        )
        .unwrap();
        let sa_custom_path = temp_dir.path().join("sa-custom.json");
        std::fs::write(
            &sa_custom_path,
            r#"{"private_key":"pk","private_key_id":"kid","client_email":"sa@example.iam.gserviceaccount.com","disable_oauth":true,"gcs_base_url":"https://gcs-a.example.com"}"#,
        )
        .unwrap();

        let sa_file_default = make_gcs(
            "gs://shared-bucket/idx",
            HashMap::from([(
                "google_service_account".to_string(),
                sa_default_path.to_string_lossy().into_owned(),
            )]),
        )
        .await;
        assert_eq!(
            sa_file_default.physical_store_id(),
            tok1.physical_store_id()
        );

        let sa_file_custom = make_gcs(
            "gs://shared-bucket/idx",
            HashMap::from([(
                "google_service_account".to_string(),
                sa_custom_path.to_string_lossy().into_owned(),
            )]),
        )
        .await;
        let explicit_custom = make_gcs(
            "gs://shared-bucket/idx",
            HashMap::from([
                (
                    "google_base_url".to_string(),
                    "https://gcs-a.example.com".to_string(),
                ),
                ("google_storage_token".to_string(), "tok1".to_string()),
            ]),
        )
        .await;
        let overridden_custom = make_gcs(
            "gs://shared-bucket/idx",
            HashMap::from([
                (
                    "google_base_url".to_string(),
                    "https://gcs-a.example.com".to_string(),
                ),
                (
                    "google_service_account_key".to_string(),
                    r#"{"private_key":"pk","private_key_id":"kid","client_email":"sa@example.iam.gserviceaccount.com","disable_oauth":true,"gcs_base_url":"https://gcs-b.example.com"}"#
                        .to_string(),
                ),
            ]),
        )
        .await;
        assert!(sa_file_custom.physical_store_id().is_some());
        assert_ne!(sa_file_custom.physical_store_id(), tok1.physical_store_id());
        assert_eq!(
            sa_file_custom.physical_store_id(),
            explicit_custom.physical_store_id()
        );
        assert_eq!(
            overridden_custom.physical_store_id(),
            explicit_custom.physical_store_id()
        );

        // ADC authorized_user and external_account workload-identity files
        let adc_user_path = temp_dir.path().join("adc-user.json");
        std::fs::write(
            &adc_user_path,
            r#"{"type":"authorized_user","client_id":"cid","client_secret":"csec","refresh_token":"rtok"}"#,
        )
        .unwrap();
        let adc_user = make_gcs(
            "gs://shared-bucket/idx",
            HashMap::from([(
                "google_application_credentials".to_string(),
                adc_user_path.to_string_lossy().into_owned(),
            )]),
        )
        .await;
        assert_eq!(adc_user.physical_store_id(), tok1.physical_store_id());

        let oidc_token_path = temp_dir.path().join("oidc-token");
        std::fs::write(&oidc_token_path, "oidc-jwt").unwrap();
        let adc_ext_path = temp_dir.path().join("adc-external.json");
        std::fs::write(
            &adc_ext_path,
            serde_json::to_vec(&serde_json::json!({
                "type": "external_account",
                "audience": "test-audience",
                "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "token_url": "https://sts.googleapis.com/v1/token",
                "credential_source": {
                    "file": oidc_token_path.to_string_lossy(),
                    "format": { "type": "text" }
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let adc_ext = make_gcs(
            "gs://shared-bucket/idx",
            HashMap::from([(
                "google_application_credentials".to_string(),
                adc_ext_path.to_string_lossy().into_owned(),
            )]),
        )
        .await;
        assert_eq!(adc_ext.physical_store_id(), tok1.physical_store_id());

        // Distinct bucket -> distinct PhysicalStoreId
        let other_bucket = make_gcs(
            "gs://other-bucket/idx",
            HashMap::from([("google_storage_token".to_string(), "tok1".to_string())]),
        )
        .await;
        assert_ne!(tok1.physical_store_id(), other_bucket.physical_store_id());

        // Headers and use_opendal -> None
        let with_headers = make_gcs(
            "gs://shared-bucket/idx",
            HashMap::from([
                ("google_storage_token".to_string(), "tok1".to_string()),
                ("headers.x-tenant".to_string(), "a".to_string()),
            ]),
        )
        .await;
        assert!(with_headers.physical_store_id().is_none());

        let with_opendal = make_gcs(
            "gs://shared-bucket/idx",
            HashMap::from([
                ("use_opendal".to_string(), "true".to_string()),
                ("token".to_string(), "tok1".to_string()),
                ("disable_config_load".to_string(), "true".to_string()),
                ("disable_vm_metadata".to_string(), "true".to_string()),
            ]),
        )
        .await;
        assert!(with_opendal.physical_store_id().is_none());
            });
    }

    #[cfg(any(feature = "oss", feature = "tencent", feature = "tos"))]
    #[test]
    fn test_opendal_physical_store_id_allowlist_and_oss_addressing_style() {
        let base = |style: Option<&str>| {
            let mut m = HashMap::from([
                ("bucket".to_string(), "b".to_string()),
                (
                    "endpoint".to_string(),
                    "https://oss.example.com".to_string(),
                ),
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
