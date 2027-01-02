// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! REST implementation of Lance Namespace

mod tls;

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use crate::OpsMetrics;
use crate::merge_insert_on_columns;
use tls::{ReloadableClient, TlsConfig};

use bytes::Bytes;
use lance_derive::async_trait;
use reqwest::Method;
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};

use crate::context::{DynamicContextProvider, OperationInfo};

use lance_namespace::apis::urlencode;
use lance_namespace::models::{
    AlterTableAddColumnsRequest, AlterTableAddColumnsResponse, AlterTableAlterColumnsRequest,
    AlterTableAlterColumnsResponse, AlterTableBackfillColumnsRequest,
    AlterTableBackfillColumnsResponse, AlterTableDropColumnsRequest, AlterTableDropColumnsResponse,
    AlterTransactionRequest, AlterTransactionResponse, AnalyzeTableQueryPlanRequest,
    BatchCommitTablesRequest, BatchCommitTablesResponse, BatchCreateTableVersionsRequest,
    BatchCreateTableVersionsResponse, BatchDeleteTableVersionsRequest,
    BatchDeleteTableVersionsResponse, CountTableRowsRequest, CreateMaterializedViewRequest,
    CreateMaterializedViewResponse, CreateNamespaceRequest, CreateNamespaceResponse,
    CreateTableBranchRequest, CreateTableBranchResponse, CreateTableIndexRequest,
    CreateTableIndexResponse, CreateTableRequest, CreateTableResponse,
    CreateTableScalarIndexResponse, CreateTableTagRequest, CreateTableTagResponse,
    CreateTableVersionRequest, CreateTableVersionResponse, DeclareTableRequest,
    DeclareTableResponse, DeleteFromTableRequest, DeleteFromTableResponse,
    DeleteTableBranchRequest, DeleteTableBranchResponse, DeleteTableTagRequest,
    DeleteTableTagResponse, DeregisterTableRequest, DeregisterTableResponse,
    DescribeNamespaceRequest, DescribeNamespaceResponse, DescribeTableIndexStatsRequest,
    DescribeTableIndexStatsResponse, DescribeTableRequest, DescribeTableResponse,
    DescribeTableVersionRequest, DescribeTableVersionResponse, DescribeTransactionRequest,
    DescribeTransactionResponse, DropNamespaceRequest, DropNamespaceResponse,
    DropTableIndexRequest, DropTableIndexResponse, DropTableRequest, DropTableResponse,
    ErrorResponse, ExplainTableQueryPlanRequest, GetTableStatsRequest, GetTableStatsResponse,
    GetTableTagVersionRequest, GetTableTagVersionResponse, InsertIntoTableRequest,
    InsertIntoTableResponse, ListNamespacesRequest, ListNamespacesResponse,
    ListTableBranchesRequest, ListTableBranchesResponse, ListTableIndicesRequest,
    ListTableIndicesResponse, ListTableTagsRequest, ListTableTagsResponse,
    ListTableVersionsRequest, ListTableVersionsResponse, ListTablesRequest, ListTablesResponse,
    MergeInsertIntoTableRequest, MergeInsertIntoTableResponse, NamespaceExistsRequest,
    QueryTableRequest, RefreshMaterializedViewRequest, RefreshMaterializedViewResponse,
    RegisterTableRequest, RegisterTableResponse, RenameTableRequest, RenameTableResponse,
    RestoreTableRequest, RestoreTableResponse, TableExistsRequest, UpdateFieldMetadataRequest,
    UpdateFieldMetadataResponse, UpdateTableRequest, UpdateTableResponse,
    UpdateTableSchemaMetadataRequest, UpdateTableSchemaMetadataResponse, UpdateTableTagRequest,
    UpdateTableTagResponse,
};
use serde::{Serialize, de::DeserializeOwned};

use lance_core::utils::parse::str_to_bool;
use lance_core::{Error, Result};

use lance_namespace::LanceNamespace;
use lance_namespace::error::{ErrorCode, NamespaceError};

/// HTTP client wrapper that supports per-request header injection.
///
/// This client applies dynamic headers to each request without recreating the
/// client. This is more efficient than creating a new client per request when
/// using a `DynamicContextProvider`.
///
/// The design follows lancedb's `RestfulLanceDbClient` pattern where headers
/// are applied to the built request using `headers_mut()` before execution.
///
/// The underlying `reqwest::Client` is only recreated when the TLS material it
/// presents is rotated on disk, see [`ReloadableClient`].
#[derive(Clone)]
struct RestClient {
    client: Arc<ReloadableClient>,
    base_path: String,
    base_headers: HashMap<String, String>,
    context_provider: Option<Arc<dyn DynamicContextProvider>>,
}

impl std::fmt::Debug for RestClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RestClient")
            .field("base_path", &self.base_path)
            .field("base_headers", &self.base_headers)
            .field(
                "context_provider",
                &self.context_provider.as_ref().map(|_| "Some(...)"),
            )
            .finish()
    }
}

impl RestClient {
    /// Apply base headers and dynamic context headers to a request.
    ///
    /// This method mutates the request's headers directly, which is more efficient
    /// than creating a new client with default_headers for each request.
    fn apply_headers(&self, request: &mut reqwest::Request, operation: &str, object_id: &str) {
        let request_headers = request.headers_mut();

        // First apply base headers
        for (key, value) in &self.base_headers {
            if let (Ok(header_name), Ok(header_value)) =
                (HeaderName::from_str(key), HeaderValue::from_str(value))
            {
                request_headers.insert(header_name, header_value);
            }
        }

        // Then apply context headers (override base headers if conflict)
        if let Some(provider) = &self.context_provider {
            let info = OperationInfo::new(operation, object_id);
            let context = provider.provide_context(&info);

            const HEADERS_PREFIX: &str = "headers.";
            for (key, value) in context {
                if let Some(header_name) = key.strip_prefix(HEADERS_PREFIX)
                    && let (Ok(header_name), Ok(header_value)) = (
                        HeaderName::from_str(header_name),
                        HeaderValue::from_str(&value),
                    )
                {
                    request_headers.insert(header_name, header_value);
                }
            }
        }
    }

    /// Execute a request with dynamic headers applied.
    ///
    /// This method builds the request, applies headers, and executes it.
    /// `request_headers` come from the operation request and win over the
    /// configured headers.
    async fn execute(
        &self,
        req_builder: reqwest::RequestBuilder,
        request_headers: HeaderMap,
        operation: &str,
        object_id: &str,
    ) -> std::result::Result<reqwest::Response, reqwest::Error> {
        let mut request = req_builder.build()?;
        self.apply_headers(&mut request, operation, object_id);
        request.headers_mut().extend(request_headers);
        self.client().execute(request).await
    }

    /// Get the base path URL
    fn base_path(&self) -> &str {
        &self.base_path
    }

    /// Get the reqwest client to use for the next request.
    ///
    /// Returned by value because the client is replaced when the TLS material it presents
    /// is rotated on disk. Cloning it is cheap: `reqwest::Client` is a handle around an `Arc`.
    fn client(&self) -> reqwest::Client {
        self.client.current()
    }
}

/// Builder for creating a RestNamespace.
///
/// This builder provides a fluent API for configuring and establishing
/// connections to REST-based Lance namespaces.
///
/// # Examples
///
/// ```no_run
/// # use lance_namespace_impls::RestNamespaceBuilder;
/// # fn example() -> Result<(), Box<dyn std::error::Error>> {
/// // Create a REST namespace
/// let namespace = RestNamespaceBuilder::new("http://localhost:8080")
///     .delimiter(".")
///     .header("Authorization", "Bearer token")
///     .build();
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct RestNamespaceBuilder {
    uri: String,
    delimiter: String,
    headers: HashMap<String, String>,
    cert_file: Option<String>,
    key_file: Option<String>,
    ssl_ca_cert: Option<String>,
    assert_hostname: bool,
    /// How often the TLS files are checked for rotation, in seconds. 0 disables reloading.
    reload_interval_seconds: u64,
    context_provider: Option<Arc<dyn DynamicContextProvider>>,
    /// When true, tracks operation metrics. Default: false.
    ops_metrics_enabled: bool,
}

impl std::fmt::Debug for RestNamespaceBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RestNamespaceBuilder")
            .field("uri", &self.uri)
            .field("delimiter", &self.delimiter)
            .field("headers", &self.headers)
            .field("cert_file", &self.cert_file)
            .field("key_file", &self.key_file)
            .field("ssl_ca_cert", &self.ssl_ca_cert)
            .field("assert_hostname", &self.assert_hostname)
            .field("reload_interval_seconds", &self.reload_interval_seconds)
            .field(
                "context_provider",
                &self.context_provider.as_ref().map(|_| "Some(...)"),
            )
            .field("ops_metrics_enabled", &self.ops_metrics_enabled)
            .finish()
    }
}

impl RestNamespaceBuilder {
    /// Default delimiter for object identifiers
    const DEFAULT_DELIMITER: &'static str = "$";

    /// Default interval between two checks for rotated TLS material, in seconds.
    ///
    /// Certificate agents typically re-mint short-lived certificates hours before they expire,
    /// so a few minutes of staleness is harmless while keeping the cost of the check negligible.
    const DEFAULT_RELOAD_INTERVAL_SECONDS: u64 = 300;

    /// Create a new RestNamespaceBuilder with the specified URI.
    ///
    /// # Arguments
    ///
    /// * `uri` - Base URI for the REST API
    pub fn new(uri: impl Into<String>) -> Self {
        Self {
            uri: uri.into(),
            delimiter: Self::DEFAULT_DELIMITER.to_string(),
            headers: HashMap::new(),
            cert_file: None,
            key_file: None,
            ssl_ca_cert: None,
            assert_hostname: true,
            reload_interval_seconds: Self::DEFAULT_RELOAD_INTERVAL_SECONDS,
            context_provider: None,
            ops_metrics_enabled: false,
        }
    }

    /// Create a RestNamespaceBuilder from properties HashMap.
    ///
    /// This method parses a properties map into builder configuration.
    /// It expects:
    /// - `uri`: The base URI for the REST API (required)
    /// - `delimiter`: Delimiter for object identifiers (optional, defaults to ".")
    /// - `header.*` / `headers.*`: Additional headers (optional, prefix will be stripped)
    /// - `tls.cert_file`: Path to client certificate file (optional)
    /// - `tls.key_file`: Path to client private key file (optional)
    /// - `tls.ssl_ca_cert`: Path to CA certificate file (optional)
    /// - `tls.assert_hostname`: Whether to verify hostname (optional, defaults to true). Setting
    ///   it to `false` requires `tls.ssl_ca_cert` and trusts only that CA
    /// - `tls.reload_interval_seconds`: How often the TLS files above are checked for rotation
    ///   (optional, defaults to 300, `0` disables reloading)
    ///
    /// # Arguments
    ///
    /// * `properties` - Configuration properties
    ///
    /// # Returns
    ///
    /// Returns a `RestNamespaceBuilder` instance.
    ///
    /// # Errors
    ///
    /// Returns an error if the `uri` property is missing.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use lance_namespace_impls::RestNamespaceBuilder;
    /// # use std::collections::HashMap;
    /// # fn example() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut properties = HashMap::new();
    /// properties.insert("uri".to_string(), "http://localhost:8080".to_string());
    /// properties.insert("delimiter".to_string(), "/".to_string());
    /// properties.insert("header.Authorization".to_string(), "Bearer token".to_string());
    ///
    /// let namespace = RestNamespaceBuilder::from_properties(properties)?
    ///     .build();
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_properties(properties: HashMap<String, String>) -> Result<Self> {
        // Extract URI (required)
        let uri = properties.get("uri").cloned().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Missing required property 'uri' for REST namespace".to_string(),
            })
        })?;

        // Extract delimiter (optional)
        let delimiter = properties
            .get("delimiter")
            .cloned()
            .unwrap_or_else(|| Self::DEFAULT_DELIMITER.to_string());

        // Extract headers (properties prefixed with "header." or "headers.")
        let mut headers = HashMap::new();
        for (key, value) in &properties {
            if let Some(header_name) = key
                .strip_prefix("header.")
                .or_else(|| key.strip_prefix("headers."))
            {
                headers.insert(header_name.to_string(), value.clone());
            }
        }

        // Extract TLS options
        let cert_file = properties.get("tls.cert_file").cloned();
        let key_file = properties.get("tls.key_file").cloned();
        let ssl_ca_cert = properties.get("tls.ssl_ca_cert").cloned();
        let assert_hostname = properties
            .get("tls.assert_hostname")
            .and_then(|v| str_to_bool(v))
            .unwrap_or(true);
        // reqwest only allows skipping hostname verification when the supplied CA is the sole
        // trust root, so the option is meaningless without one.
        if !assert_hostname && ssl_ca_cert.is_none() {
            return Err(NamespaceError::InvalidInput {
                message: "'tls.assert_hostname=false' requires 'tls.ssl_ca_cert': it trusts only \
                          the given CA and disables the system roots. Provide a CA certificate \
                          or leave hostname verification enabled"
                    .to_string(),
            }
            .into());
        }
        let reload_interval_seconds = match properties.get("tls.reload_interval_seconds") {
            Some(value) => value.parse::<u64>().map_err(|e| {
                lance_core::Error::from(NamespaceError::InvalidInput {
                    message: format!(
                        "Invalid value '{value}' for property 'tls.reload_interval_seconds', \
                         expected a number of seconds: {e}"
                    ),
                })
            })?,
            None => Self::DEFAULT_RELOAD_INTERVAL_SECONDS,
        };

        // Extract ops_metrics_enabled (default: false)
        let ops_metrics_enabled = properties
            .get("ops_metrics_enabled")
            .and_then(|v| str_to_bool(v))
            .unwrap_or(false);

        Ok(Self {
            uri,
            delimiter,
            headers,
            cert_file,
            key_file,
            ssl_ca_cert,
            assert_hostname,
            reload_interval_seconds,
            context_provider: None,
            ops_metrics_enabled,
        })
    }

    /// Set the delimiter for object identifiers.
    ///
    /// # Arguments
    ///
    /// * `delimiter` - Delimiter string (e.g., ".", "/")
    pub fn delimiter(mut self, delimiter: impl Into<String>) -> Self {
        self.delimiter = delimiter.into();
        self
    }

    /// Add a custom header to the HTTP requests.
    ///
    /// # Arguments
    ///
    /// * `name` - Header name
    /// * `value` - Header value
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }

    /// Add multiple custom headers to the HTTP requests.
    ///
    /// # Arguments
    ///
    /// * `headers` - HashMap of headers to add
    pub fn headers(mut self, headers: HashMap<String, String>) -> Self {
        self.headers.extend(headers);
        self
    }

    /// Set the client certificate file for mTLS.
    ///
    /// # Arguments
    ///
    /// * `cert_file` - Path to the certificate file (PEM format)
    pub fn cert_file(mut self, cert_file: impl Into<String>) -> Self {
        self.cert_file = Some(cert_file.into());
        self
    }

    /// Set the client private key file for mTLS.
    ///
    /// # Arguments
    ///
    /// * `key_file` - Path to the private key file (PEM format)
    pub fn key_file(mut self, key_file: impl Into<String>) -> Self {
        self.key_file = Some(key_file.into());
        self
    }

    /// Set the CA certificate file for server verification.
    ///
    /// # Arguments
    ///
    /// * `ssl_ca_cert` - Path to the CA certificate file (PEM format)
    pub fn ssl_ca_cert(mut self, ssl_ca_cert: impl Into<String>) -> Self {
        self.ssl_ca_cert = Some(ssl_ca_cert.into());
        self
    }

    /// Set whether to verify the hostname in the server's certificate.
    ///
    /// # Arguments
    ///
    /// * `assert_hostname` - Whether to verify hostname
    pub fn assert_hostname(mut self, assert_hostname: bool) -> Self {
        self.assert_hostname = assert_hostname;
        self
    }

    /// Set how often the TLS files are checked for rotation.
    ///
    /// Client certificates are commonly short-lived and re-minted onto the same paths while the
    /// process runs. Once the interval has elapsed, the next request re-reads the configured
    /// certificate, key and CA files, and rebuilds the HTTP client if their content changed.
    /// Unchanged content leaves the client, and therefore its connection pool, untouched.
    ///
    /// Defaults to 300 seconds.
    ///
    /// # Arguments
    ///
    /// * `reload_interval_seconds` - Interval between checks in seconds, `0` to never reload
    pub fn reload_interval_seconds(mut self, reload_interval_seconds: u64) -> Self {
        self.reload_interval_seconds = reload_interval_seconds;
        self
    }

    /// Set a dynamic context provider for per-request context.
    ///
    /// The provider will be called before each HTTP request to generate
    /// additional context. Context keys that start with `headers.` are converted
    /// to HTTP headers by stripping the prefix. For example, `headers.Authorization`
    /// becomes the `Authorization` header. Keys without the `headers.` prefix are ignored.
    ///
    /// # Arguments
    ///
    /// * `provider` - The context provider implementation
    ///
    /// # Examples
    ///
    /// ```ignore
    /// use lance_namespace_impls::{RestNamespaceBuilder, DynamicContextProvider, OperationInfo};
    /// use std::collections::HashMap;
    /// use std::sync::Arc;
    ///
    /// #[derive(Debug)]
    /// struct MyProvider;
    ///
    /// impl DynamicContextProvider for MyProvider {
    ///     fn provide_context(&self, info: &OperationInfo) -> HashMap<String, String> {
    ///         let mut ctx = HashMap::new();
    ///         ctx.insert("auth-token".to_string(), "my-token".to_string());
    ///         ctx
    ///     }
    /// }
    ///
    /// let namespace = RestNamespaceBuilder::new("http://localhost:8080")
    ///     .context_provider(Arc::new(MyProvider))
    ///     .build();
    /// ```
    pub fn context_provider(mut self, provider: Arc<dyn DynamicContextProvider>) -> Self {
        self.context_provider = Some(provider);
        self
    }

    /// Enable or disable operation metrics tracking.
    ///
    /// When enabled, the namespace will track how many times each API operation
    /// is called. Use `retrieve_ops_metrics()` on the built namespace to get
    /// the current counts.
    ///
    /// Default is false.
    pub fn ops_metrics_enabled(mut self, enabled: bool) -> Self {
        self.ops_metrics_enabled = enabled;
        self
    }

    /// Build the RestNamespace.
    ///
    /// # Returns
    ///
    /// Returns a `RestNamespace` instance.
    pub fn build(self) -> RestNamespace {
        RestNamespace::from_builder(self)
    }
}

/// Convert an object identifier (list of strings) to a delimited string
fn object_id_str(id: &Option<Vec<String>>, delimiter: &str) -> Result<String> {
    match id {
        Some(id_parts) if !id_parts.is_empty() => {
            if !delimiter.is_empty() {
                for (index, part) in id_parts.iter().enumerate() {
                    if part.is_empty() {
                        return Err(NamespaceError::InvalidInput {
                            message: format!("Object ID part at index {index} must not be empty"),
                        }
                        .into());
                    }
                    // A part that contains the delimiter would be split into more parts
                    // by the server, so the request would address a different object.
                    if part.contains(delimiter) {
                        return Err(NamespaceError::InvalidInput {
                            message: format!(
                                "Object ID part '{part}' at index {index} must not contain delimiter '{delimiter}'; configure a different 'delimiter' property"
                            ),
                        }
                        .into());
                    }
                }
            }
            let joined = id_parts.join(delimiter);
            // Multi-character delimiters can match earlier across part boundaries
            // (for example ["sales_", "daily"] with "__" joins to "sales___daily"
            // and splits back as ["sales", "_daily"]).
            if !delimiter.is_empty()
                && !joined
                    .split(delimiter)
                    .eq(id_parts.iter().map(String::as_str))
            {
                return Err(NamespaceError::InvalidInput {
                    message: format!(
                        "Object ID {id_parts:?} cannot be encoded unambiguously with delimiter '{delimiter}'; configure a different 'delimiter' property"
                    ),
                }
                .into());
            }
            Ok(joined)
        }
        Some(_) => Ok(delimiter.to_string()),
        None => Err(NamespaceError::InvalidInput {
            message: "Object ID is required".to_string(),
        }
        .into()),
    }
}

/// Percent-encode `segment` for use as a single URL path segment.
///
/// `urlencode` applies form encoding, which writes a space as `+`. In a path a
/// `+` is a literal plus sign, so servers would decode `my table` as
/// `my+table`. A literal `+` is already escaped as `%2B`, so every `+` left in
/// the output stands for a space.
fn encode_path_segment(segment: &str) -> String {
    urlencode(segment).replace('+', "%20")
}

const ARROW_STREAM: &str = "application/vnd.apache.arrow.stream";

/// The HTTP body of a request.
enum Body {
    Empty,
    /// The operation request, as JSON.
    Request,
    Json(serde_json::Value),
    Arrow(Bytes),
}

/// The headers the REST spec maps from a request: `identity` becomes
/// `x-api-key` and a bearer `Authorization`, and each `header.<name>` context
/// entry becomes a `<name>` header.
fn request_headers(request: &serde_json::Value) -> HeaderMap {
    let mut headers = HeaderMap::new();
    let mut insert = |name: &str, value: &str| {
        if let (Ok(name), Ok(value)) = (HeaderName::from_str(name), HeaderValue::from_str(value)) {
            headers.insert(name, value);
        }
    };
    if let Some(api_key) = request["identity"]["api_key"].as_str() {
        insert("x-api-key", api_key);
    }
    if let Some(token) = request["identity"]["auth_token"].as_str() {
        insert("authorization", &format!("Bearer {}", token));
    }
    for (key, value) in request["context"].as_object().into_iter().flatten() {
        if let (Some(name), Some(value)) = (key.strip_prefix("header."), value.as_str()) {
            insert(name, value);
        }
    }
    headers
}

/// The context the REST spec maps from response headers: each header becomes
/// a `header.<name>` entry.
fn response_context(headers: &HeaderMap) -> HashMap<String, String> {
    headers
        .iter()
        .filter_map(|(name, value)| Some((format!("header.{}", name), value.to_str().ok()?.into())))
        .collect()
}

fn parse_error(e: serde_json::Error) -> Error {
    NamespaceError::Internal {
        message: format!("Failed to parse response: {:?}", e),
    }
    .into()
}

/// Parses the `Retry-After` response header into a duration.
///
/// Only the delay-seconds form defined by RFC 9110 is supported. The
/// HTTP-date form is ignored, since callers cannot act on an absolute
/// timestamp without trusting the server's clock.
fn parse_retry_after(headers: &HeaderMap) -> Option<Duration> {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map(Duration::from_secs)
}

/// Parses a JSON response. Every object response is a model with a context
/// field, which we fill from the response headers.
fn parse_response<R: DeserializeOwned>(headers: &HeaderMap, body: &[u8]) -> Result<R> {
    let mut response: serde_json::Value = serde_json::from_slice(body).map_err(parse_error)?;
    if let Some(response) = response.as_object_mut() {
        let context = response.entry("context").or_insert(serde_json::Value::Null);
        if context.is_null() {
            *context = serde_json::json!({});
        }
        if let Some(context) = context.as_object_mut() {
            for (key, value) in response_context(headers) {
                context.entry(key).or_insert(value.into());
            }
        }
    }
    serde_json::from_value(response).map_err(parse_error)
}

/// REST implementation of Lance Namespace
///
/// # Examples
///
/// ```no_run
/// # use lance_namespace_impls::RestNamespaceBuilder;
/// # fn example() -> Result<(), Box<dyn std::error::Error>> {
/// // Use the builder to create a namespace
/// let namespace = RestNamespaceBuilder::new("http://localhost:8080")
///     .build();
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct RestNamespace {
    delimiter: String,
    /// REST client that handles per-request header injection efficiently.
    rest_client: RestClient,
    /// Operation metrics tracker, created when ops_metrics_enabled is true.
    ops_metrics: Option<Arc<OpsMetrics>>,
}

impl std::fmt::Debug for RestNamespace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.namespace_id())
    }
}

impl std::fmt::Display for RestNamespace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.namespace_id())
    }
}

impl RestNamespace {
    /// Create a new REST namespace from builder
    pub(crate) fn from_builder(builder: RestNamespaceBuilder) -> Self {
        let tls = TlsConfig {
            cert_file: builder.cert_file,
            key_file: builder.key_file,
            ssl_ca_cert: builder.ssl_ca_cert,
            assert_hostname: builder.assert_hostname,
        };
        let reload_interval = (builder.reload_interval_seconds > 0)
            .then(|| Duration::from_secs(builder.reload_interval_seconds));

        // Create the RestClient that handles per-request header injection
        let rest_client = RestClient {
            client: Arc::new(ReloadableClient::new(tls, reload_interval)),
            base_path: builder.uri,
            base_headers: builder.headers,
            context_provider: builder.context_provider,
        };

        let ops_metrics = if builder.ops_metrics_enabled {
            Some(Arc::new(OpsMetrics::default()))
        } else {
            None
        };

        Self {
            delimiter: builder.delimiter,
            rest_client,
            ops_metrics,
        }
    }

    /// Map a reqwest::Error to the appropriate NamespaceError variant.
    ///
    /// Timeout and connection errors are mapped to `ServiceUnavailable`,
    /// while other errors are mapped to `Internal`.
    fn request_error(e: reqwest::Error) -> lance_core::Error {
        let message = format!("Failed to execute request: {:?}", e);
        if e.is_timeout() || e.is_connect() {
            NamespaceError::ServiceUnavailable { message }.into()
        } else {
            NamespaceError::Internal { message }.into()
        }
    }

    /// Parse an error response body and return the appropriate NamespaceError.
    ///
    /// Deserializes the response as an `ErrorResponse` model (the spec-defined
    /// flat JSON format with a required numeric `code` field). The error code is
    /// the sole source of truth for error classification. When deserialization
    /// fails, returns Internal with the raw response as context. Throttling
    /// errors additionally carry the normalized `Retry-After` header, when the
    /// server sent one.
    fn parse_error_response(
        status: reqwest::StatusCode,
        headers: &HeaderMap,
        content: &str,
    ) -> lance_core::Error {
        match serde_json::from_str::<ErrorResponse>(content) {
            Ok(err_resp) => {
                let message = err_resp.error.as_deref().unwrap_or(content);
                if err_resp.code == ErrorCode::Throttling.as_u32() as i32 {
                    NamespaceError::Throttling {
                        message: message.to_string(),
                        retry_after: parse_retry_after(headers),
                    }
                    .into()
                } else {
                    NamespaceError::from_code(err_resp.code as u32, message).into()
                }
            }
            Err(e) => NamespaceError::Internal {
                message: format!(
                    "Failed to parse error response: status={}, body={}, error={:?}",
                    status, content, e
                ),
            }
            .into(),
        }
    }

    /// Sends a request for `operation` and returns the response headers and
    /// body, or the error the response carries.
    #[allow(clippy::too_many_arguments)]
    async fn send<T: Serialize>(
        &self,
        method: Method,
        path: &str,
        query: &[(&str, &str)],
        request: &T,
        body: Body,
        operation: &str,
        object_id: &str,
    ) -> Result<(HeaderMap, Bytes)> {
        let request = serde_json::to_value(request).map_err(|e| {
            Error::from(NamespaceError::Internal {
                message: format!("Failed to serialize request: {:?}", e),
            })
        })?;
        let url = format!("{}{}", self.rest_client.base_path(), path);
        let req_builder = self.rest_client.client().request(method, &url).query(query);
        let req_builder = match body {
            Body::Empty => req_builder,
            Body::Request => req_builder.json(&request),
            Body::Json(body) => req_builder.json(&body),
            Body::Arrow(data) => req_builder.header(CONTENT_TYPE, ARROW_STREAM).body(data),
        };

        let resp = self
            .rest_client
            .execute(req_builder, request_headers(&request), operation, object_id)
            .await
            .map_err(Self::request_error)?;

        let status = resp.status();
        let headers = resp.headers().clone();
        let content = resp.bytes().await.map_err(|e| {
            Error::from(NamespaceError::Internal {
                message: format!("Failed to read response body: {:?}", e),
            })
        })?;
        if status.is_success() {
            Ok((headers, content))
        } else {
            Err(Self::parse_error_response(
                status,
                &headers,
                &String::from_utf8_lossy(&content),
            ))
        }
    }

    /// Execute a GET request and parse JSON response.
    async fn get_json<T: Serialize, R: DeserializeOwned>(
        &self,
        path: &str,
        query: &[(&str, &str)],
        request: &T,
        operation: &str,
        object_id: &str,
    ) -> Result<R> {
        let (headers, content) = self
            .send(
                Method::GET,
                path,
                query,
                request,
                Body::Empty,
                operation,
                object_id,
            )
            .await?;
        parse_response(&headers, &content)
    }

    /// Execute a POST request with the request as the JSON body and parse
    /// JSON response.
    async fn post_json<T: Serialize, R: DeserializeOwned>(
        &self,
        path: &str,
        query: &[(&str, &str)],
        request: &T,
        operation: &str,
        object_id: &str,
    ) -> Result<R> {
        let (headers, content) = self
            .send(
                Method::POST,
                path,
                query,
                request,
                Body::Request,
                operation,
                object_id,
            )
            .await?;
        parse_response(&headers, &content)
    }

    /// Execute a POST request without a body and parse JSON response. The
    /// request travels in the path and query.
    async fn post_json_no_body<T: Serialize, R: DeserializeOwned>(
        &self,
        path: &str,
        query: &[(&str, &str)],
        request: &T,
        operation: &str,
        object_id: &str,
    ) -> Result<R> {
        let (headers, content) = self
            .send(
                Method::POST,
                path,
                query,
                request,
                Body::Empty,
                operation,
                object_id,
            )
            .await?;
        parse_response(&headers, &content)
    }

    /// Execute a POST request that returns no body.
    async fn post_json_no_content<T: Serialize>(
        &self,
        path: &str,
        query: &[(&str, &str)],
        request: &T,
        operation: &str,
        object_id: &str,
    ) -> Result<()> {
        self.send(
            Method::POST,
            path,
            query,
            request,
            Body::Request,
            operation,
            object_id,
        )
        .await?;
        Ok(())
    }

    /// Execute a POST request with an Arrow IPC stream body and parse JSON
    /// response.
    async fn post_binary_json<T: Serialize, R: DeserializeOwned>(
        &self,
        path: &str,
        query: &[(&str, &str)],
        request: &T,
        data: Bytes,
        operation: &str,
        object_id: &str,
    ) -> Result<R> {
        let body = Body::Arrow(data);
        let (headers, content) = self
            .send(
                Method::POST,
                path,
                query,
                request,
                body,
                operation,
                object_id,
            )
            .await?;
        parse_response(&headers, &content)
    }

    /// Get the base endpoint URL for this namespace
    pub fn endpoint(&self) -> &str {
        self.rest_client.base_path()
    }

    /// Retrieve a snapshot of operation metrics.
    ///
    /// Returns a HashMap where keys are operation names (e.g., "list_tables", "describe_table")
    /// and values are the number of times each operation was called.
    ///
    /// Returns an empty HashMap if `ops_metrics_enabled` was false when building the namespace.
    pub fn retrieve_ops_metrics(&self) -> HashMap<String, u64> {
        self.ops_metrics
            .as_ref()
            .map(|m| m.retrieve())
            .unwrap_or_default()
    }

    /// Reset all operation metrics counters to zero.
    ///
    /// Does nothing if `ops_metrics_enabled` was false when building the namespace.
    pub fn reset_ops_metrics(&self) {
        if let Some(ref metrics) = self.ops_metrics {
            metrics.reset();
        }
    }

    /// Increment the counter for an operation.
    fn record_op(&self, operation: &str) {
        if let Some(ref metrics) = self.ops_metrics {
            metrics.increment(operation);
        }
    }

    /// Merge `extra` scalar entries into `request`'s JSON serialization,
    /// without clobbering any field the typed request already sets. Returns
    /// the plain typed request when `extra` is empty, so the common case
    /// pays no serialization cost.
    fn merge_extra_options<T: Serialize>(
        request: &T,
        extra: serde_json::Map<String, serde_json::Value>,
    ) -> Result<serde_json::Value> {
        let mut body = serde_json::to_value(request).map_err(|e| {
            Error::from(NamespaceError::Internal {
                message: format!("Failed to serialize request: {:?}", e),
            })
        })?;
        if let serde_json::Value::Object(map) = &mut body {
            for (key, value) in extra {
                map.entry(key).or_insert(value);
            }
        }
        Ok(body)
    }

    /// Like [`LanceNamespace::alter_table_backfill_columns`], but also
    /// forwards `extra` -- opaque scalar options the generated
    /// `AlterTableBackfillColumnsRequest` doesn't declare a field for.
    ///
    /// The generated request model only knows the fields that existed in
    /// the `lance-namespace` spec when it was last regenerated, so a caller
    /// building a request from a dynamically-typed source (e.g. a language
    /// binding depythonizing a caller-supplied object) can hold a knob the
    /// model has no slot for. Merging it into the JSON body here forwards it
    /// anyway, the same way Phalanx's REST handler already accepts an
    /// opaque `options` bag on the receiving end -- so a knob doesn't need a
    /// schema bump on both sides just to reach the server.
    pub async fn alter_table_backfill_columns_with_extra(
        &self,
        request: AlterTableBackfillColumnsRequest,
        extra: serde_json::Map<String, serde_json::Value>,
    ) -> Result<AlterTableBackfillColumnsResponse> {
        self.record_op("alter_table_backfill_columns");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/backfill_column", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        if extra.is_empty() {
            return self
                .post_json(&path, &query, &request, "alter_table_backfill_columns", &id)
                .await;
        }
        let body = Self::merge_extra_options(&request, extra)?;
        self.post_json(&path, &query, &body, "alter_table_backfill_columns", &id)
            .await
    }

    /// See [`Self::alter_table_backfill_columns_with_extra`] -- same idea,
    /// for `refresh_materialized_view`.
    pub async fn refresh_materialized_view_with_extra(
        &self,
        request: RefreshMaterializedViewRequest,
        extra: serde_json::Map<String, serde_json::Value>,
    ) -> Result<RefreshMaterializedViewResponse> {
        self.record_op("refresh_materialized_view");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/materialized_view/{}/refresh", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        if extra.is_empty() {
            return self
                .post_json(&path, &query, &request, "refresh_materialized_view", &id)
                .await;
        }
        let body = Self::merge_extra_options(&request, extra)?;
        self.post_json(&path, &query, &body, "refresh_materialized_view", &id)
            .await
    }
}

#[async_trait]
impl LanceNamespace for RestNamespace {
    async fn list_namespaces(
        &self,
        request: ListNamespacesRequest,
    ) -> Result<ListNamespacesResponse> {
        self.record_op("list_namespaces");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/namespace/{}/list", encoded_id);
        let mut query = vec![("delimiter", self.delimiter.as_str())];
        let page_token_str;
        if let Some(ref pt) = request.page_token {
            page_token_str = pt.clone();
            query.push(("page_token", page_token_str.as_str()));
        }
        let limit_str;
        if let Some(limit) = request.limit {
            limit_str = limit.to_string();
            query.push(("limit", limit_str.as_str()));
        }
        self.get_json(&path, &query, &request, "list_namespaces", &id)
            .await
    }

    async fn describe_namespace(
        &self,
        request: DescribeNamespaceRequest,
    ) -> Result<DescribeNamespaceResponse> {
        self.record_op("describe_namespace");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/namespace/{}/describe", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "describe_namespace", &id)
            .await
    }

    async fn create_namespace(
        &self,
        request: CreateNamespaceRequest,
    ) -> Result<CreateNamespaceResponse> {
        self.record_op("create_namespace");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/namespace/{}/create", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "create_namespace", &id)
            .await
    }

    async fn drop_namespace(&self, request: DropNamespaceRequest) -> Result<DropNamespaceResponse> {
        self.record_op("drop_namespace");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/namespace/{}/drop", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "drop_namespace", &id)
            .await
    }

    async fn namespace_exists(&self, request: NamespaceExistsRequest) -> Result<()> {
        self.record_op("namespace_exists");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/namespace/{}/exists", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json_no_content(&path, &query, &request, "namespace_exists", &id)
            .await
    }

    async fn list_tables(&self, request: ListTablesRequest) -> Result<ListTablesResponse> {
        self.record_op("list_tables");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/namespace/{}/table/list", encoded_id);
        let mut query = vec![("delimiter", self.delimiter.as_str())];
        let page_token_str;
        if let Some(ref pt) = request.page_token {
            page_token_str = pt.clone();
            query.push(("page_token", page_token_str.as_str()));
        }
        let limit_str;
        if let Some(limit) = request.limit {
            limit_str = limit.to_string();
            query.push(("limit", limit_str.as_str()));
        }
        let include_declared_str;
        if let Some(include_declared) = request.include_declared {
            include_declared_str = include_declared.to_string();
            query.push(("include_declared", include_declared_str.as_str()));
        }
        self.get_json(&path, &query, &request, "list_tables", &id)
            .await
    }

    async fn describe_table(&self, request: DescribeTableRequest) -> Result<DescribeTableResponse> {
        self.record_op("describe_table");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/describe", encoded_id);
        let mut query = vec![("delimiter", self.delimiter.as_str())];
        let with_uri_str;
        if let Some(with_uri) = request.with_table_uri {
            with_uri_str = with_uri.to_string();
            query.push(("with_table_uri", with_uri_str.as_str()));
        }
        let detailed_str;
        if let Some(detailed) = request.load_detailed_metadata {
            detailed_str = detailed.to_string();
            query.push(("load_detailed_metadata", detailed_str.as_str()));
        }
        let check_declared_str;
        if let Some(check_declared) = request.check_declared {
            check_declared_str = check_declared.to_string();
            query.push(("check_declared", check_declared_str.as_str()));
        }
        self.post_json(&path, &query, &request, "describe_table", &id)
            .await
    }

    async fn register_table(&self, request: RegisterTableRequest) -> Result<RegisterTableResponse> {
        self.record_op("register_table");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/register", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "register_table", &id)
            .await
    }

    async fn table_exists(&self, request: TableExistsRequest) -> Result<()> {
        self.record_op("table_exists");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/exists", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json_no_content(&path, &query, &request, "table_exists", &id)
            .await
    }

    async fn drop_table(&self, request: DropTableRequest) -> Result<DropTableResponse> {
        self.record_op("drop_table");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/drop", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json_no_body(&path, &query, &request, "drop_table", &id)
            .await
    }

    async fn deregister_table(
        &self,
        request: DeregisterTableRequest,
    ) -> Result<DeregisterTableResponse> {
        self.record_op("deregister_table");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/deregister", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "deregister_table", &id)
            .await
    }

    async fn count_table_rows(&self, request: CountTableRowsRequest) -> Result<i64> {
        self.record_op("count_table_rows");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/count_rows", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "count_table_rows", &id)
            .await
    }

    async fn create_table(
        &self,
        request: CreateTableRequest,
        request_data: Bytes,
    ) -> Result<CreateTableResponse> {
        self.record_op("create_table");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/create", encoded_id);
        let mut query = vec![("delimiter", self.delimiter.as_str())];
        let mode_str;
        if let Some(ref mode) = request.mode {
            mode_str = mode.clone();
            query.push(("mode", mode_str.as_str()));
        }
        // The REST spec maps create_table metadata onto query parameters because the request body
        // is already reserved for the Arrow IPC stream.
        let properties_str;
        if let Some(ref properties) = request.properties {
            properties_str = serde_json::to_string(properties).map_err(|e| {
                Error::from(NamespaceError::InvalidInput {
                    message: format!(
                        "Failed to serialize create_table properties as JSON query parameter: {}",
                        e
                    ),
                })
            })?;
            query.push(("properties", properties_str.as_str()));
        }
        let storage_options_str;
        if let Some(ref storage_options) = request.storage_options {
            storage_options_str = serde_json::to_string(storage_options).map_err(|e| {
                Error::from(NamespaceError::InvalidInput {
                    message: format!(
                        "Failed to serialize create_table storage_options as JSON query parameter: {}",
                        e
                    ),
                })
            })?;
            query.push(("storage_options", storage_options_str.as_str()));
        }
        self.post_binary_json(&path, &query, &request, request_data, "create_table", &id)
            .await
    }

    async fn declare_table(&self, request: DeclareTableRequest) -> Result<DeclareTableResponse> {
        self.record_op("declare_table");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/declare", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "declare_table", &id)
            .await
    }

    async fn insert_into_table(
        &self,
        request: InsertIntoTableRequest,
        request_data: Bytes,
    ) -> Result<InsertIntoTableResponse> {
        self.record_op("insert_into_table");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/insert", encoded_id);
        let mut query = vec![("delimiter", self.delimiter.as_str())];
        if let Some(ref branch) = request.branch {
            query.push(("branch", branch.as_str()));
        }
        if let Some(ref mode) = request.mode {
            query.push(("mode", mode.as_str()));
        }
        self.post_binary_json(
            &path,
            &query,
            &request,
            request_data,
            "insert_into_table",
            &id,
        )
        .await
    }

    async fn merge_insert_into_table(
        &self,
        request: MergeInsertIntoTableRequest,
        request_data: Bytes,
    ) -> Result<MergeInsertIntoTableResponse> {
        self.record_op("merge_insert_into_table");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);

        let on = merge_insert_on_columns(request.on.as_deref(), "merge_insert_into_table")?;

        let path = format!("/v1/table/{}/merge_insert", encoded_id);
        // The `on` query parameter uses `style: form, explode: true`, so a composite key
        // repeats the parameter once per column.
        let mut query = vec![("delimiter", self.delimiter.as_str())];
        query.extend(on.iter().map(|column| ("on", column.as_str())));
        if let Some(ref branch) = request.branch {
            query.push(("branch", branch.as_str()));
        }

        let when_matched_update_all_str;
        if let Some(v) = request.when_matched_update_all {
            when_matched_update_all_str = v.to_string();
            query.push((
                "when_matched_update_all",
                when_matched_update_all_str.as_str(),
            ));
        }
        if let Some(ref v) = request.when_matched_update_all_filt {
            query.push(("when_matched_update_all_filt", v.as_str()));
        }
        let when_not_matched_insert_all_str;
        if let Some(v) = request.when_not_matched_insert_all {
            when_not_matched_insert_all_str = v.to_string();
            query.push((
                "when_not_matched_insert_all",
                when_not_matched_insert_all_str.as_str(),
            ));
        }
        let when_not_matched_by_source_delete_str;
        if let Some(v) = request.when_not_matched_by_source_delete {
            when_not_matched_by_source_delete_str = v.to_string();
            query.push((
                "when_not_matched_by_source_delete",
                when_not_matched_by_source_delete_str.as_str(),
            ));
        }
        if let Some(ref v) = request.when_not_matched_by_source_delete_filt {
            query.push(("when_not_matched_by_source_delete_filt", v.as_str()));
        }
        if let Some(ref v) = request.timeout {
            query.push(("timeout", v.as_str()));
        }
        let use_index_str;
        if let Some(v) = request.use_index {
            use_index_str = v.to_string();
            query.push(("use_index", use_index_str.as_str()));
        }

        self.post_binary_json(
            &path,
            &query,
            &request,
            request_data,
            "merge_insert_into_table",
            &id,
        )
        .await
    }

    async fn update_table(&self, request: UpdateTableRequest) -> Result<UpdateTableResponse> {
        self.record_op("update_table");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/update", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "update_table", &id)
            .await
    }

    async fn delete_from_table(
        &self,
        request: DeleteFromTableRequest,
    ) -> Result<DeleteFromTableResponse> {
        self.record_op("delete_from_table");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/delete", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "delete_from_table", &id)
            .await
    }

    async fn query_table(&self, request: QueryTableRequest) -> Result<Bytes> {
        self.record_op("query_table");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/query", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        let (_, content) = self
            .send(
                Method::POST,
                &path,
                &query,
                &request,
                Body::Request,
                "query_table",
                &id,
            )
            .await?;
        Ok(content)
    }

    async fn create_table_index(
        &self,
        request: CreateTableIndexRequest,
    ) -> Result<CreateTableIndexResponse> {
        self.record_op("create_table_index");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/create_index", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "create_table_index", &id)
            .await
    }

    async fn list_table_indices(
        &self,
        request: ListTableIndicesRequest,
    ) -> Result<ListTableIndicesResponse> {
        self.record_op("list_table_indices");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/index/list", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "list_table_indices", &id)
            .await
    }

    async fn describe_table_index_stats(
        &self,
        request: DescribeTableIndexStatsRequest,
    ) -> Result<DescribeTableIndexStatsResponse> {
        self.record_op("describe_table_index_stats");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let index_name = request.index_name.as_deref().unwrap_or("");
        let path = format!(
            "/v1/table/{}/index/{}/stats",
            encoded_id,
            encode_path_segment(index_name)
        );
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "describe_table_index_stats", &id)
            .await
    }

    async fn describe_transaction(
        &self,
        request: DescribeTransactionRequest,
    ) -> Result<DescribeTransactionResponse> {
        self.record_op("describe_transaction");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/transaction/{}/describe", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "describe_transaction", &id)
            .await
    }

    async fn alter_transaction(
        &self,
        request: AlterTransactionRequest,
    ) -> Result<AlterTransactionResponse> {
        self.record_op("alter_transaction");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/transaction/{}/alter", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "alter_transaction", &id)
            .await
    }

    async fn create_table_scalar_index(
        &self,
        request: CreateTableIndexRequest,
    ) -> Result<CreateTableScalarIndexResponse> {
        self.record_op("create_table_scalar_index");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/create_scalar_index", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "create_table_scalar_index", &id)
            .await
    }

    async fn drop_table_index(
        &self,
        request: DropTableIndexRequest,
    ) -> Result<DropTableIndexResponse> {
        self.record_op("drop_table_index");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let index_name = request.index_name.as_deref().unwrap_or("");
        let path = format!(
            "/v1/table/{}/index/{}/drop",
            encoded_id,
            encode_path_segment(index_name)
        );
        let mut query = vec![("delimiter", self.delimiter.as_str())];
        if let Some(ref branch) = request.branch {
            query.push(("branch", branch.as_str()));
        }
        self.post_json_no_body(&path, &query, &request, "drop_table_index", &id)
            .await
    }

    async fn list_all_tables(&self, request: ListTablesRequest) -> Result<ListTablesResponse> {
        self.record_op("list_all_tables");
        let path = "/v1/table";
        let mut query = vec![("delimiter", self.delimiter.as_str())];
        let page_token_str;
        if let Some(ref pt) = request.page_token {
            page_token_str = pt.clone();
            query.push(("page_token", page_token_str.as_str()));
        }
        let limit_str;
        if let Some(limit) = request.limit {
            limit_str = limit.to_string();
            query.push(("limit", limit_str.as_str()));
        }
        let include_declared_str;
        if let Some(include_declared) = request.include_declared {
            include_declared_str = include_declared.to_string();
            query.push(("include_declared", include_declared_str.as_str()));
        }
        self.get_json(path, &query, &request, "list_all_tables", "")
            .await
    }

    async fn restore_table(&self, request: RestoreTableRequest) -> Result<RestoreTableResponse> {
        self.record_op("restore_table");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/restore", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "restore_table", &id)
            .await
    }

    async fn rename_table(&self, request: RenameTableRequest) -> Result<RenameTableResponse> {
        self.record_op("rename_table");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/rename", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "rename_table", &id)
            .await
    }

    async fn list_table_versions(
        &self,
        request: ListTableVersionsRequest,
    ) -> Result<ListTableVersionsResponse> {
        self.record_op("list_table_versions");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/version/list", encoded_id);
        let mut query = vec![("delimiter", self.delimiter.as_str())];
        let page_token_str;
        if let Some(ref pt) = request.page_token {
            page_token_str = pt.clone();
            query.push(("page_token", page_token_str.as_str()));
        }
        let limit_str;
        if let Some(limit) = request.limit {
            limit_str = limit.to_string();
            query.push(("limit", limit_str.as_str()));
        }
        let descending_str;
        if let Some(descending) = request.descending {
            descending_str = descending.to_string();
            query.push(("descending", descending_str.as_str()));
        }
        // Forward branch as a query param (this op sends no body).
        // describe_table_version differs: branch rides its body, already serialized.
        let branch_str;
        if let Some(ref branch) = request.branch {
            branch_str = branch.clone();
            query.push(("branch", branch_str.as_str()));
        }
        self.post_json_no_body(&path, &query, &request, "list_table_versions", &id)
            .await
    }

    async fn create_table_version(
        &self,
        request: CreateTableVersionRequest,
    ) -> Result<CreateTableVersionResponse> {
        self.record_op("create_table_version");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/version/create", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "create_table_version", &id)
            .await
    }

    async fn describe_table_version(
        &self,
        request: DescribeTableVersionRequest,
    ) -> Result<DescribeTableVersionResponse> {
        self.record_op("describe_table_version");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/version/describe", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "describe_table_version", &id)
            .await
    }

    async fn batch_delete_table_versions(
        &self,
        request: BatchDeleteTableVersionsRequest,
    ) -> Result<BatchDeleteTableVersionsResponse> {
        self.record_op("batch_delete_table_versions");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/version/delete", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "batch_delete_table_versions", &id)
            .await
    }

    async fn batch_create_table_versions(
        &self,
        request: BatchCreateTableVersionsRequest,
    ) -> Result<BatchCreateTableVersionsResponse> {
        self.record_op("batch_create_table_versions");
        let path = "/v1/table/version/batch-create";
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(path, &query, &request, "batch_create_table_versions", "")
            .await
    }

    async fn batch_commit_tables(
        &self,
        request: BatchCommitTablesRequest,
    ) -> Result<BatchCommitTablesResponse> {
        self.record_op("batch_commit_tables");
        let path = "/v1/table/batch-commit";
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(path, &query, &request, "batch_commit_tables", "")
            .await
    }

    async fn update_table_schema_metadata(
        &self,
        request: UpdateTableSchemaMetadataRequest,
    ) -> Result<UpdateTableSchemaMetadataResponse> {
        self.record_op("update_table_schema_metadata");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/schema_metadata/update", encoded_id);
        let mut query = vec![("delimiter", self.delimiter.as_str())];
        if let Some(ref branch) = request.branch {
            query.push(("branch", branch.as_str()));
        }
        // The REST spec sends and returns the bare metadata map.
        let body = Body::Json(serde_json::json!(
            request.metadata.clone().unwrap_or_default()
        ));
        let operation = "update_table_schema_metadata";
        let (headers, content) = self
            .send(Method::POST, &path, &query, &request, body, operation, &id)
            .await?;
        let metadata = serde_json::from_slice(&content).map_err(parse_error)?;
        Ok(UpdateTableSchemaMetadataResponse {
            metadata: Some(metadata),
            context: Some(response_context(&headers)),
            ..Default::default()
        })
    }

    async fn update_field_metadata(
        &self,
        request: UpdateFieldMetadataRequest,
    ) -> Result<UpdateFieldMetadataResponse> {
        self.record_op("update_field_metadata");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/update_field_metadata", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "update_field_metadata", &id)
            .await
    }

    async fn get_table_stats(
        &self,
        request: GetTableStatsRequest,
    ) -> Result<GetTableStatsResponse> {
        self.record_op("get_table_stats");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/stats", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "get_table_stats", &id)
            .await
    }

    async fn explain_table_query_plan(
        &self,
        request: ExplainTableQueryPlanRequest,
    ) -> Result<String> {
        self.record_op("explain_table_query_plan");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/explain_plan", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "explain_table_query_plan", &id)
            .await
    }

    async fn analyze_table_query_plan(
        &self,
        request: AnalyzeTableQueryPlanRequest,
    ) -> Result<String> {
        self.record_op("analyze_table_query_plan");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/analyze_plan", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "analyze_table_query_plan", &id)
            .await
    }

    async fn alter_table_add_columns(
        &self,
        request: AlterTableAddColumnsRequest,
    ) -> Result<AlterTableAddColumnsResponse> {
        self.record_op("alter_table_add_columns");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/add_columns", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "alter_table_add_columns", &id)
            .await
    }

    async fn alter_table_alter_columns(
        &self,
        request: AlterTableAlterColumnsRequest,
    ) -> Result<AlterTableAlterColumnsResponse> {
        self.record_op("alter_table_alter_columns");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/alter_columns", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "alter_table_alter_columns", &id)
            .await
    }

    async fn alter_table_drop_columns(
        &self,
        request: AlterTableDropColumnsRequest,
    ) -> Result<AlterTableDropColumnsResponse> {
        self.record_op("alter_table_drop_columns");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/drop_columns", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "alter_table_drop_columns", &id)
            .await
    }

    async fn alter_table_backfill_columns(
        &self,
        request: AlterTableBackfillColumnsRequest,
    ) -> Result<AlterTableBackfillColumnsResponse> {
        self.alter_table_backfill_columns_with_extra(request, serde_json::Map::new())
            .await
    }

    async fn refresh_materialized_view(
        &self,
        request: RefreshMaterializedViewRequest,
    ) -> Result<RefreshMaterializedViewResponse> {
        self.refresh_materialized_view_with_extra(request, serde_json::Map::new())
            .await
    }

    async fn create_materialized_view(
        &self,
        request: CreateMaterializedViewRequest,
    ) -> Result<CreateMaterializedViewResponse> {
        self.record_op("create_materialized_view");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/materialized_view/{}/create", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "create_materialized_view", &id)
            .await
    }

    async fn list_table_tags(
        &self,
        request: ListTableTagsRequest,
    ) -> Result<ListTableTagsResponse> {
        self.record_op("list_table_tags");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/tags/list", encoded_id);
        let mut query = vec![("delimiter", self.delimiter.as_str())];
        let page_token_str;
        if let Some(ref pt) = request.page_token {
            page_token_str = pt.clone();
            query.push(("page_token", page_token_str.as_str()));
        }
        let limit_str;
        if let Some(limit) = request.limit {
            limit_str = limit.to_string();
            query.push(("limit", limit_str.as_str()));
        }
        self.post_json_no_body(&path, &query, &request, "list_table_tags", &id)
            .await
    }

    async fn get_table_tag_version(
        &self,
        request: GetTableTagVersionRequest,
    ) -> Result<GetTableTagVersionResponse> {
        self.record_op("get_table_tag_version");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/tags/version", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "get_table_tag_version", &id)
            .await
    }

    async fn create_table_tag(
        &self,
        request: CreateTableTagRequest,
    ) -> Result<CreateTableTagResponse> {
        self.record_op("create_table_tag");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/tags/create", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "create_table_tag", &id)
            .await
    }

    async fn delete_table_tag(
        &self,
        request: DeleteTableTagRequest,
    ) -> Result<DeleteTableTagResponse> {
        self.record_op("delete_table_tag");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/tags/delete", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "delete_table_tag", &id)
            .await
    }

    async fn update_table_tag(
        &self,
        request: UpdateTableTagRequest,
    ) -> Result<UpdateTableTagResponse> {
        self.record_op("update_table_tag");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/tags/update", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "update_table_tag", &id)
            .await
    }

    async fn create_table_branch(
        &self,
        request: CreateTableBranchRequest,
    ) -> Result<CreateTableBranchResponse> {
        self.record_op("create_table_branch");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/branches/create", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "create_table_branch", &id)
            .await
    }

    async fn list_table_branches(
        &self,
        request: ListTableBranchesRequest,
    ) -> Result<ListTableBranchesResponse> {
        self.record_op("list_table_branches");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/branches/list", encoded_id);
        let mut query = vec![("delimiter", self.delimiter.as_str())];
        let page_token_str;
        if let Some(ref pt) = request.page_token {
            page_token_str = pt.clone();
            query.push(("page_token", page_token_str.as_str()));
        }
        let limit_str;
        if let Some(limit) = request.limit {
            limit_str = limit.to_string();
            query.push(("limit", limit_str.as_str()));
        }
        self.post_json_no_body(&path, &query, &request, "list_table_branches", &id)
            .await
    }

    async fn delete_table_branch(
        &self,
        request: DeleteTableBranchRequest,
    ) -> Result<DeleteTableBranchResponse> {
        self.record_op("delete_table_branch");
        let id = object_id_str(&request.id, &self.delimiter)?;
        let encoded_id = encode_path_segment(&id);
        let path = format!("/v1/table/{}/branches/delete", encoded_id);
        let query = [("delimiter", self.delimiter.as_str())];
        self.post_json(&path, &query, &request, "delete_table_branch", &id)
            .await
    }

    fn namespace_id(&self) -> String {
        format!(
            "RestNamespace {{ endpoint: {:?}, delimiter: {:?} }}",
            self.rest_client.base_path(),
            self.delimiter
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use rstest::rstest;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn test_rest_namespace_creation() {
        let mut properties = HashMap::new();
        properties.insert("uri".to_string(), "http://example.com".to_string());
        properties.insert("delimiter".to_string(), "/".to_string());
        properties.insert(
            "header.Authorization".to_string(),
            "Bearer token".to_string(),
        );
        properties.insert("header.X-Custom".to_string(), "value".to_string());

        let _namespace = RestNamespaceBuilder::from_properties(properties)
            .expect("Failed to create namespace builder")
            .build();

        // Successfully created the namespace - test passes if no panic
    }

    #[test]
    fn test_rest_namespace_creation_with_headers_prefix() {
        let mut properties = HashMap::new();
        properties.insert("uri".to_string(), "http://example.com".to_string());
        properties.insert(
            "headers.Authorization".to_string(),
            "Bearer token".to_string(),
        );
        properties.insert("headers.X-Custom".to_string(), "value".to_string());

        let _namespace = RestNamespaceBuilder::from_properties(properties)
            .expect("Failed to create namespace builder")
            .build();
    }

    #[tokio::test]
    async fn test_custom_headers_are_sent() {
        // Start a mock server
        let mock_server = MockServer::start().await;

        // Create mock that expects custom headers
        Mock::given(method("GET"))
            .and(path("/v1/namespace/test/list"))
            .and(wiremock::matchers::header(
                "Authorization",
                "Bearer test-token",
            ))
            .and(wiremock::matchers::header(
                "X-Custom-Header",
                "custom-value",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "namespaces": []
            })))
            .mount(&mock_server)
            .await;

        // Create namespace with custom headers
        let mut properties = HashMap::new();
        properties.insert("uri".to_string(), mock_server.uri());
        properties.insert(
            "header.Authorization".to_string(),
            "Bearer test-token".to_string(),
        );
        properties.insert(
            "header.X-Custom-Header".to_string(),
            "custom-value".to_string(),
        );

        let namespace = RestNamespaceBuilder::from_properties(properties)
            .expect("Failed to create namespace builder")
            .build();

        let request = ListNamespacesRequest {
            id: Some(vec!["test".to_string()]),
            ..Default::default()
        };

        let result = namespace.list_namespaces(request).await;

        // Should succeed, meaning headers were sent correctly
        assert!(result.is_ok());
    }

    #[test]
    fn test_default_configuration() {
        let mut properties = HashMap::new();
        properties.insert("uri".to_string(), "http://localhost:8080".to_string());
        let _namespace = RestNamespaceBuilder::from_properties(properties)
            .expect("Failed to create namespace builder")
            .build();

        // The default delimiter should be "$" - test passes if no panic
    }

    #[test]
    fn test_with_custom_uri() {
        let mut properties = HashMap::new();
        properties.insert("uri".to_string(), "https://api.example.com/v1".to_string());

        let _namespace = RestNamespaceBuilder::from_properties(properties)
            .expect("Failed to create namespace builder")
            .build();
        // Test passes if no panic
    }

    #[test]
    fn test_tls_config_parsing() {
        let mut properties = HashMap::new();
        properties.insert("uri".to_string(), "https://api.example.com".to_string());
        properties.insert("tls.cert_file".to_string(), "/path/to/cert.pem".to_string());
        properties.insert("tls.key_file".to_string(), "/path/to/key.pem".to_string());
        properties.insert("tls.ssl_ca_cert".to_string(), "/path/to/ca.pem".to_string());
        properties.insert("tls.assert_hostname".to_string(), "true".to_string());

        let builder = RestNamespaceBuilder::from_properties(properties)
            .expect("Failed to create namespace builder");
        assert_eq!(builder.cert_file, Some("/path/to/cert.pem".to_string()));
        assert_eq!(builder.key_file, Some("/path/to/key.pem".to_string()));
        assert_eq!(builder.ssl_ca_cert, Some("/path/to/ca.pem".to_string()));
        assert!(builder.assert_hostname);
        assert_eq!(
            builder.reload_interval_seconds,
            RestNamespaceBuilder::DEFAULT_RELOAD_INTERVAL_SECONDS
        );
    }

    #[test]
    fn test_tls_reload_interval_parsing() {
        let mut properties = HashMap::new();
        properties.insert("uri".to_string(), "https://api.example.com".to_string());
        properties.insert("tls.reload_interval_seconds".to_string(), "60".to_string());

        let builder = RestNamespaceBuilder::from_properties(properties)
            .expect("Failed to create namespace builder");
        assert_eq!(builder.reload_interval_seconds, 60);
    }

    #[test]
    fn test_tls_reload_disabled_by_zero_interval() {
        let mut properties = HashMap::new();
        properties.insert("uri".to_string(), "https://api.example.com".to_string());
        properties.insert("tls.reload_interval_seconds".to_string(), "0".to_string());

        let builder = RestNamespaceBuilder::from_properties(properties)
            .expect("Failed to create namespace builder");
        assert_eq!(builder.reload_interval_seconds, 0);
    }

    #[test]
    fn test_tls_reload_interval_reaches_the_client() {
        let namespace = RestNamespaceBuilder::new("https://api.example.com")
            .cert_file("/path/to/cert.pem")
            .key_file("/path/to/key.pem")
            .build();
        assert_eq!(
            namespace.rest_client.client.reload_interval(),
            Some(Duration::from_secs(
                RestNamespaceBuilder::DEFAULT_RELOAD_INTERVAL_SECONDS
            ))
        );

        let namespace = RestNamespaceBuilder::new("https://api.example.com")
            .cert_file("/path/to/cert.pem")
            .key_file("/path/to/key.pem")
            .reload_interval_seconds(0)
            .build();
        assert_eq!(
            namespace.rest_client.client.reload_interval(),
            None,
            "an interval of 0 should disable reloading"
        );
    }

    #[test]
    fn test_tls_reload_interval_rejects_invalid_value() {
        let mut properties = HashMap::new();
        properties.insert("uri".to_string(), "https://api.example.com".to_string());
        properties.insert(
            "tls.reload_interval_seconds".to_string(),
            "5 minutes".to_string(),
        );

        let error = RestNamespaceBuilder::from_properties(properties)
            .expect_err("an unparsable interval should be rejected")
            .to_string();
        assert!(
            error.contains("tls.reload_interval_seconds") && error.contains("5 minutes"),
            "the error should name the property and its value: {error}"
        );
    }

    #[test]
    fn test_tls_config_default_assert_hostname() {
        let mut properties = HashMap::new();
        properties.insert("uri".to_string(), "https://api.example.com".to_string());
        properties.insert("tls.cert_file".to_string(), "/path/to/cert.pem".to_string());
        properties.insert("tls.key_file".to_string(), "/path/to/key.pem".to_string());

        let builder = RestNamespaceBuilder::from_properties(properties)
            .expect("Failed to create namespace builder");
        // Default should be true
        assert!(builder.assert_hostname);
    }

    #[test]
    fn test_tls_config_disable_hostname_verification() {
        let mut properties = HashMap::new();
        properties.insert("uri".to_string(), "https://api.example.com".to_string());
        properties.insert("tls.cert_file".to_string(), "/path/to/cert.pem".to_string());
        properties.insert("tls.key_file".to_string(), "/path/to/key.pem".to_string());
        properties.insert("tls.ssl_ca_cert".to_string(), "/path/to/ca.pem".to_string());
        properties.insert("tls.assert_hostname".to_string(), "false".to_string());

        let builder = RestNamespaceBuilder::from_properties(properties)
            .expect("Failed to create namespace builder");
        assert!(!builder.assert_hostname);
    }

    #[test]
    fn test_disable_hostname_verification_requires_ca_cert() {
        let mut properties = HashMap::new();
        properties.insert("uri".to_string(), "https://api.example.com".to_string());
        properties.insert("tls.assert_hostname".to_string(), "false".to_string());

        let error = RestNamespaceBuilder::from_properties(properties)
            .expect_err("hostname opt-out without a CA should be rejected")
            .to_string();
        assert!(error.contains("tls.ssl_ca_cert"), "{error}");
    }

    #[test]
    fn test_namespace_creation_with_tls_config() {
        let mut properties = HashMap::new();
        properties.insert("uri".to_string(), "https://api.example.com".to_string());
        properties.insert(
            "tls.cert_file".to_string(),
            "/nonexistent/cert.pem".to_string(),
        );
        properties.insert(
            "tls.key_file".to_string(),
            "/nonexistent/key.pem".to_string(),
        );
        properties.insert(
            "tls.ssl_ca_cert".to_string(),
            "/nonexistent/ca.pem".to_string(),
        );

        // Should not panic even with nonexistent files (they're just ignored)
        let _namespace = RestNamespaceBuilder::from_properties(properties)
            .expect("Failed to create namespace builder")
            .build();
    }

    #[tokio::test]
    async fn test_list_namespaces_success() {
        // Start a mock server
        let mock_server = MockServer::start().await;

        // Create mock response
        Mock::given(method("GET"))
            .and(path("/v1/namespace/test/list"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "namespaces": [
                    "namespace1",
                    "namespace2"
                ]
            })))
            .mount(&mock_server)
            .await;

        // Create namespace with mock server URL
        let namespace = RestNamespaceBuilder::new(mock_server.uri()).build();

        let request = ListNamespacesRequest {
            id: Some(vec!["test".to_string()]),
            limit: Some(10),
            ..Default::default()
        };

        let result = namespace.list_namespaces(request).await;

        // Should succeed with mock server
        assert!(result.is_ok());
        let response = result.unwrap();
        assert_eq!(response.namespaces.len(), 2);
        assert_eq!(response.namespaces[0], "namespace1");
        assert_eq!(response.namespaces[1], "namespace2");
    }

    #[tokio::test]
    async fn test_list_namespaces_error() {
        // Start a mock server
        let mock_server = MockServer::start().await;

        // Create mock error response
        Mock::given(method("GET"))
            .and(path("/v1/namespace/test/list"))
            .respond_with(ResponseTemplate::new(404).set_body_json(serde_json::json!({
                "error": {
                    "message": "Namespace not found",
                    "type": "NamespaceNotFoundException"
                }
            })))
            .mount(&mock_server)
            .await;

        // Create namespace with mock server URL
        let namespace = RestNamespaceBuilder::new(mock_server.uri()).build();

        let request = ListNamespacesRequest {
            id: Some(vec!["test".to_string()]),
            limit: Some(10),
            ..Default::default()
        };

        let result = namespace.list_namespaces(request).await;

        // Should return an error
        assert!(result.is_err());
    }

    /// Without a CA certificate, a hostname opt-out cannot be applied, so that case covers the
    /// client that is built when the TLS configuration has to be dropped.
    #[rstest]
    #[case::configured_client(true)]
    #[case::fallback_client(false)]
    #[tokio::test]
    async fn test_cross_origin_redirect_is_an_error(#[case] assert_hostname: bool) {
        let configured = MockServer::start().await;
        let other = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(307).insert_header(
                "Location",
                format!("{}/v1/namespace/test/list", other.uri()),
            ))
            .mount(&configured)
            .await;
        Mock::given(method("GET"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"namespaces": []})),
            )
            .mount(&other)
            .await;

        let namespace = RestNamespaceBuilder::new(configured.uri())
            .header("x-api-key", "test-key")
            .assert_hostname(assert_hostname)
            .build();
        let result = namespace
            .list_namespaces(ListNamespacesRequest {
                id: Some(vec!["test".to_string()]),
                ..Default::default()
            })
            .await;

        assert_eq!(configured.received_requests().await.unwrap().len(), 1);
        let other_requests = other.received_requests().await.unwrap();
        assert!(
            other_requests.is_empty(),
            "the redirect was followed to a different origin: {other_requests:?}"
        );
        let error = result.unwrap_err();
        assert!(
            matches!(
                &error,
                Error::Namespace { source, .. }
                    if matches!(source.downcast_ref(), Some(NamespaceError::Internal { .. }))
            ),
            "expected NamespaceError::Internal, got: {error:?}"
        );
        let message = error.to_string();
        assert!(
            message.contains("configure the client with the final endpoint URL"),
            "{message}"
        );
    }

    #[tokio::test]
    async fn test_same_origin_redirect_is_followed_with_headers() {
        let mock_server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/namespace/test/list"))
            .respond_with(ResponseTemplate::new(307).insert_header("Location", "/moved"))
            .mount(&mock_server)
            .await;
        Mock::given(method("GET"))
            .and(path("/moved"))
            .and(wiremock::matchers::header("x-api-key", "test-key"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"namespaces": ["namespace1"]})),
            )
            .mount(&mock_server)
            .await;

        let namespace = RestNamespaceBuilder::new(mock_server.uri())
            .header("x-api-key", "test-key")
            .build();
        let response = namespace
            .list_namespaces(ListNamespacesRequest {
                id: Some(vec!["test".to_string()]),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(response.namespaces, ["namespace1"]);
    }

    async fn throttling_error_with_retry_after(retry_after: Option<&str>) -> lance_core::Error {
        let mock_server = MockServer::start().await;
        let mut response = ResponseTemplate::new(429).set_body_json(serde_json::json!({
            "code": 21,
            "error": "Too many requests",
        }));
        if let Some(retry_after) = retry_after {
            response = response.insert_header("Retry-After", retry_after);
        }
        Mock::given(method("GET"))
            .and(path("/v1/namespace/test/list"))
            .respond_with(response)
            .mount(&mock_server)
            .await;

        let namespace = RestNamespaceBuilder::new(mock_server.uri()).build();
        let request = ListNamespacesRequest {
            id: Some(vec!["test".to_string()]),
            ..Default::default()
        };
        namespace
            .list_namespaces(request)
            .await
            .expect_err("throttling response should fail")
    }

    #[tokio::test]
    async fn test_throttling_error_preserves_retry_after() {
        let err = throttling_error_with_retry_after(Some("2")).await;
        let Error::Namespace { source, .. } = err else {
            panic!("expected namespace error, got {err:?}");
        };
        let ns_err = source
            .downcast_ref::<NamespaceError>()
            .expect("expected NamespaceError source");
        assert_eq!(ns_err.code(), ErrorCode::Throttling);
        assert_eq!(ns_err.retry_after(), Some(Duration::from_secs(2)));
    }

    #[tokio::test]
    async fn test_throttling_error_without_retry_after() {
        let err = throttling_error_with_retry_after(None).await;
        let Error::Namespace { source, .. } = err else {
            panic!("expected namespace error, got {err:?}");
        };
        let ns_err = source
            .downcast_ref::<NamespaceError>()
            .expect("expected NamespaceError source");
        assert_eq!(ns_err.code(), ErrorCode::Throttling);
        assert_eq!(ns_err.retry_after(), None);
    }

    #[tokio::test]
    async fn test_create_namespace_success() {
        // Start a mock server
        let mock_server = MockServer::start().await;

        // Create mock response
        let path_str = "/v1/namespace/test$newnamespace/create".replace("$", "%24");
        Mock::given(method("POST"))
            .and(path(path_str.as_str()))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({
                "namespace": {
                    "identifier": ["test", "newnamespace"],
                    "properties": {}
                }
            })))
            .mount(&mock_server)
            .await;

        // Create namespace with mock server URL
        let namespace = RestNamespaceBuilder::new(mock_server.uri()).build();

        let request = CreateNamespaceRequest {
            id: Some(vec!["test".to_string(), "newnamespace".to_string()]),
            ..Default::default()
        };

        let result = namespace.create_namespace(request).await;

        // Should succeed with mock server
        assert!(result.is_ok(), "Failed: {:?}", result.err());
    }

    #[tokio::test]
    async fn test_create_table_success() {
        // Start a mock server
        let mock_server = MockServer::start().await;

        // Create mock response
        let path_str = "/v1/table/test$namespace$table/create".replace("$", "%24");
        Mock::given(method("POST"))
            .and(path(path_str.as_str()))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({
                "table": {
                    "identifier": ["test", "namespace", "table"],
                    "location": "/path/to/table",
                    "version": 1
                }
            })))
            .mount(&mock_server)
            .await;

        // Create namespace with mock server URL
        let namespace = RestNamespaceBuilder::new(mock_server.uri()).build();

        let request = CreateTableRequest {
            id: Some(vec![
                "test".to_string(),
                "namespace".to_string(),
                "table".to_string(),
            ]),
            mode: Some("Create".to_string()),
            ..Default::default()
        };

        let data = Bytes::from("arrow data here");
        let result = namespace.create_table(request, data).await;

        // Should succeed with mock server
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_create_table_sends_properties_and_storage_options_query_params() {
        use std::collections::HashMap;

        let mock_server = MockServer::start().await;

        let path_str = "/v1/table/test$namespace$table/create".replace("$", "%24");
        Mock::given(method("POST"))
            .and(path(path_str.as_str()))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({
                "location": "/path/to/table",
                "version": 1,
                "properties": {
                    "owner": "alice",
                    "team": "eng"
                }
            })))
            .mount(&mock_server)
            .await;

        let namespace = RestNamespaceBuilder::new(mock_server.uri()).build();

        let request = CreateTableRequest {
            id: Some(vec![
                "test".to_string(),
                "namespace".to_string(),
                "table".to_string(),
            ]),
            mode: Some("Create".to_string()),
            properties: Some(HashMap::from([
                ("owner".to_string(), "alice".to_string()),
                ("team".to_string(), "eng".to_string()),
            ])),
            storage_options: Some(HashMap::from([
                ("aws_region".to_string(), "us-east-1".to_string()),
                ("timeout".to_string(), "30s".to_string()),
            ])),
            ..Default::default()
        };

        let result = namespace
            .create_table(request, Bytes::from("arrow data here"))
            .await;

        assert!(result.is_ok(), "Failed: {:?}", result.err());

        let requests = mock_server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        let request = &requests[0];

        let query_params: HashMap<String, String> =
            request.url.query_pairs().into_owned().collect();
        assert_eq!(query_params.get("mode"), Some(&"Create".to_string()));

        let properties: serde_json::Value =
            serde_json::from_str(query_params.get("properties").unwrap()).unwrap();
        assert_eq!(
            properties,
            serde_json::json!({"owner": "alice", "team": "eng"})
        );

        let storage_options: serde_json::Value =
            serde_json::from_str(query_params.get("storage_options").unwrap()).unwrap();
        assert_eq!(
            storage_options,
            serde_json::json!({"aws_region": "us-east-1", "timeout": "30s"})
        );
    }

    #[tokio::test]
    async fn test_insert_into_table_success() {
        // Start a mock server
        let mock_server = MockServer::start().await;

        // Create mock response
        let path_str = "/v1/table/test$namespace$table/insert".replace("$", "%24");
        Mock::given(method("POST"))
            .and(path(path_str.as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "transaction_id": "txn-123",
                "num_inserted_rows": 2,
                "version": 5
            })))
            .mount(&mock_server)
            .await;

        // Create namespace with mock server URL
        let namespace = RestNamespaceBuilder::new(mock_server.uri()).build();

        let request = InsertIntoTableRequest {
            id: Some(vec![
                "test".to_string(),
                "namespace".to_string(),
                "table".to_string(),
            ]),
            mode: Some("Append".to_string()),
            ..Default::default()
        };

        let data = Bytes::from("arrow data here");
        let result = namespace.insert_into_table(request, data).await;

        // Should succeed with mock server
        assert!(result.is_ok());
        let response = result.unwrap();
        assert_eq!(response.transaction_id, Some("txn-123".to_string()));
        assert_eq!(response.num_inserted_rows, Some(2));
        assert_eq!(response.version, Some(5));
    }

    // Integration tests for DynamicContextProvider

    #[derive(Debug)]
    struct TestContextProvider {
        headers: HashMap<String, String>,
    }

    impl DynamicContextProvider for TestContextProvider {
        fn provide_context(&self, _info: &OperationInfo) -> HashMap<String, String> {
            self.headers.clone()
        }
    }

    #[tokio::test]
    async fn test_context_provider_headers_sent() {
        let mock_server = MockServer::start().await;

        // Mock expects the context header
        Mock::given(method("GET"))
            .and(path("/v1/namespace/test/list"))
            .and(wiremock::matchers::header(
                "X-Context-Token",
                "dynamic-token",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "namespaces": []
            })))
            .mount(&mock_server)
            .await;

        // Create context provider
        let mut context_headers = HashMap::new();
        context_headers.insert(
            "headers.X-Context-Token".to_string(),
            "dynamic-token".to_string(),
        );
        let provider = Arc::new(TestContextProvider {
            headers: context_headers,
        });

        let namespace = RestNamespaceBuilder::new(mock_server.uri())
            .context_provider(provider)
            .build();

        let request = ListNamespacesRequest {
            id: Some(vec!["test".to_string()]),
            ..Default::default()
        };

        let result = namespace.list_namespaces(request).await;
        assert!(result.is_ok(), "Failed: {:?}", result.err());
    }

    #[tokio::test]
    async fn test_base_headers_merged_with_context_headers() {
        let mock_server = MockServer::start().await;

        // Mock expects BOTH base header AND context header
        Mock::given(method("GET"))
            .and(path("/v1/namespace/test/list"))
            .and(wiremock::matchers::header(
                "Authorization",
                "Bearer base-token",
            ))
            .and(wiremock::matchers::header(
                "X-Context-Token",
                "dynamic-token",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "namespaces": []
            })))
            .mount(&mock_server)
            .await;

        // Create context provider
        let mut context_headers = HashMap::new();
        context_headers.insert(
            "headers.X-Context-Token".to_string(),
            "dynamic-token".to_string(),
        );
        let provider = Arc::new(TestContextProvider {
            headers: context_headers,
        });

        // Create namespace with base header AND context provider
        let namespace = RestNamespaceBuilder::new(mock_server.uri())
            .header("Authorization", "Bearer base-token")
            .context_provider(provider)
            .build();

        let request = ListNamespacesRequest {
            id: Some(vec!["test".to_string()]),
            ..Default::default()
        };

        let result = namespace.list_namespaces(request).await;
        assert!(result.is_ok(), "Failed: {:?}", result.err());
    }

    #[tokio::test]
    async fn test_context_headers_override_base_headers() {
        let mock_server = MockServer::start().await;

        // Mock expects the CONTEXT header value (not base)
        Mock::given(method("GET"))
            .and(path("/v1/namespace/test/list"))
            .and(wiremock::matchers::header(
                "Authorization",
                "Bearer context-override-token",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "namespaces": []
            })))
            .mount(&mock_server)
            .await;

        // Context provider that overrides Authorization header
        let mut context_headers = HashMap::new();
        context_headers.insert(
            "headers.Authorization".to_string(),
            "Bearer context-override-token".to_string(),
        );
        let provider = Arc::new(TestContextProvider {
            headers: context_headers,
        });

        // Create namespace with base header that will be overridden
        let namespace = RestNamespaceBuilder::new(mock_server.uri())
            .header("Authorization", "Bearer base-token")
            .context_provider(provider)
            .build();

        let request = ListNamespacesRequest {
            id: Some(vec!["test".to_string()]),
            ..Default::default()
        };

        let result = namespace.list_namespaces(request).await;
        assert!(result.is_ok(), "Failed: {:?}", result.err());
    }

    #[tokio::test]
    async fn test_no_context_provider_uses_base_headers_only() {
        let mock_server = MockServer::start().await;

        // Mock expects only the base header
        Mock::given(method("GET"))
            .and(path("/v1/namespace/test/list"))
            .and(wiremock::matchers::header(
                "Authorization",
                "Bearer base-only",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "namespaces": []
            })))
            .mount(&mock_server)
            .await;

        // Create namespace WITHOUT context provider, only base headers
        let namespace = RestNamespaceBuilder::new(mock_server.uri())
            .header("Authorization", "Bearer base-only")
            .build();

        let request = ListNamespacesRequest {
            id: Some(vec!["test".to_string()]),
            ..Default::default()
        };

        let result = namespace.list_namespaces(request).await;
        assert!(result.is_ok(), "Failed: {:?}", result.err());
    }

    #[tokio::test]
    async fn test_alter_table_backfill_columns_with_extra_forwards_unknown_fields() {
        let mock_server = MockServer::start().await;

        let path_str = "/v1/table/test$namespace$table/backfill_column".replace("$", "%24");
        Mock::given(method("POST"))
            .and(path(path_str.as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "job_id": "job-123"
            })))
            .mount(&mock_server)
            .await;

        let namespace = RestNamespaceBuilder::new(mock_server.uri()).build();

        let request = AlterTableBackfillColumnsRequest {
            id: Some(vec![
                "test".to_string(),
                "namespace".to_string(),
                "table".to_string(),
            ]),
            column: "embedding".to_string(),
            concurrency: Some(Some(4)),
            ..Default::default()
        };
        let mut extra = serde_json::Map::new();
        extra.insert("use_cpu_only_pool".to_string(), serde_json::json!(true));
        extra.insert("task_size".to_string(), serde_json::json!(65536));

        let result = namespace
            .alter_table_backfill_columns_with_extra(request, extra)
            .await;
        assert!(result.is_ok(), "Failed: {:?}", result.err());
        assert_eq!(result.unwrap().job_id, "job-123");

        let requests = mock_server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        let body: serde_json::Value = requests[0].body_json().unwrap();

        // Fields the typed request declares are still there, untouched.
        assert_eq!(body["column"], serde_json::json!("embedding"));
        assert_eq!(body["concurrency"], serde_json::json!(4));
        // Fields the typed request has no slot for made it through anyway.
        assert_eq!(body["use_cpu_only_pool"], serde_json::json!(true));
        assert_eq!(body["task_size"], serde_json::json!(65536));
    }

    #[tokio::test]
    async fn test_alter_table_backfill_columns_with_extra_empty_matches_plain_request() {
        // With no extras, the two call styles should be indistinguishable.
        let mock_server = MockServer::start().await;

        let path_str = "/v1/table/test$namespace$table/backfill_column".replace("$", "%24");
        Mock::given(method("POST"))
            .and(path(path_str.as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "job_id": "job-456"
            })))
            .mount(&mock_server)
            .await;

        let namespace = RestNamespaceBuilder::new(mock_server.uri()).build();

        let request = AlterTableBackfillColumnsRequest {
            id: Some(vec![
                "test".to_string(),
                "namespace".to_string(),
                "table".to_string(),
            ]),
            column: "embedding".to_string(),
            ..Default::default()
        };

        let result = namespace.alter_table_backfill_columns(request).await;
        assert!(result.is_ok(), "Failed: {:?}", result.err());

        let requests = mock_server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        let body: serde_json::Value = requests[0].body_json().unwrap();
        assert!(body.get("use_cpu_only_pool").is_none());
    }

    #[tokio::test]
    async fn test_refresh_materialized_view_with_extra_forwards_unknown_fields() {
        let mock_server = MockServer::start().await;

        let path_str = "/v1/materialized_view/test$namespace$view/refresh".replace("$", "%24");
        Mock::given(method("POST"))
            .and(path(path_str.as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "job_id": "job-789"
            })))
            .mount(&mock_server)
            .await;

        let namespace = RestNamespaceBuilder::new(mock_server.uri()).build();

        let request = RefreshMaterializedViewRequest {
            id: Some(vec![
                "test".to_string(),
                "namespace".to_string(),
                "view".to_string(),
            ]),
            ..Default::default()
        };
        let mut extra = serde_json::Map::new();
        extra.insert("max_rows_per_fragment".to_string(), serde_json::json!(1000));

        let result = namespace
            .refresh_materialized_view_with_extra(request, extra)
            .await;
        assert!(result.is_ok(), "Failed: {:?}", result.err());

        let requests = mock_server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        let body: serde_json::Value = requests[0].body_json().unwrap();
        assert_eq!(body["max_rows_per_fragment"], serde_json::json!(1000));
    }

    fn assert_invalid_id_error(error: &lance_core::Error, expected: &[&str]) {
        assert!(
            matches!(
                error,
                lance_core::Error::Namespace { source, .. }
                    if matches!(source.downcast_ref(), Some(NamespaceError::InvalidInput { .. }))
            ),
            "expected NamespaceError::InvalidInput, got: {error:?}"
        );
        let message = error.to_string();
        for needle in expected {
            assert!(
                message.contains(needle),
                "expected error message to contain {needle:?}, got: {message}"
            );
        }
    }

    #[rstest]
    #[case::drop_table("drop_table")]
    #[case::drop_table_index("drop_table_index")]
    #[case::list_table_versions("list_table_versions")]
    #[case::list_table_tags("list_table_tags")]
    #[case::list_table_branches("list_table_branches")]
    #[case::list_namespaces("list_namespaces")]
    #[case::list_tables("list_tables")]
    #[tokio::test]
    async fn test_bodyless_ops_reject_invalid_id_parts(#[case] op: &str) {
        let mock_server = MockServer::start().await;
        let namespace = RestNamespaceBuilder::new(mock_server.uri()).build();

        let cases: &[(&[&str], &[&str])] =
            &[(&["a$b"], &["a$b", "$"]), (&["a", "b$c"], &["b$c", "$"])];

        for (raw_id, expected) in cases {
            let id = Some(raw_id.iter().map(|part| (*part).to_string()).collect());
            let error = match op {
                "drop_table" => namespace
                    .drop_table(DropTableRequest {
                        id,
                        ..Default::default()
                    })
                    .await
                    .unwrap_err(),
                "drop_table_index" => namespace
                    .drop_table_index(DropTableIndexRequest {
                        id,
                        index_name: Some("idx".to_string()),
                        ..Default::default()
                    })
                    .await
                    .unwrap_err(),
                "list_table_versions" => namespace
                    .list_table_versions(ListTableVersionsRequest {
                        id,
                        ..Default::default()
                    })
                    .await
                    .unwrap_err(),
                "list_table_tags" => namespace
                    .list_table_tags(ListTableTagsRequest {
                        id,
                        ..Default::default()
                    })
                    .await
                    .unwrap_err(),
                "list_table_branches" => namespace
                    .list_table_branches(ListTableBranchesRequest {
                        id,
                        ..Default::default()
                    })
                    .await
                    .unwrap_err(),
                "list_namespaces" => namespace
                    .list_namespaces(ListNamespacesRequest {
                        id,
                        ..Default::default()
                    })
                    .await
                    .unwrap_err(),
                "list_tables" => namespace
                    .list_tables(ListTablesRequest {
                        id,
                        ..Default::default()
                    })
                    .await
                    .unwrap_err(),
                other => unreachable!("unexpected operation: {other}"),
            };
            assert_invalid_id_error(&error, expected);
        }

        assert!(
            mock_server.received_requests().await.unwrap().is_empty(),
            "invalid IDs must be rejected before sending HTTP requests"
        );
    }

    #[tokio::test]
    async fn test_custom_delimiter_validates_id_parts() {
        let mock_server = MockServer::start().await;
        let namespace = RestNamespaceBuilder::new(mock_server.uri())
            .delimiter(":")
            .build();

        let err = namespace
            .drop_table(DropTableRequest {
                id: Some(vec!["a:b".to_string()]),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_invalid_id_error(&err, &["a:b", ":"]);

        assert!(mock_server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_multi_char_delimiter_boundary_and_empty_parts() {
        let mock_server = MockServer::start().await;
        let dunder = RestNamespaceBuilder::new(mock_server.uri())
            .delimiter("__")
            .build();
        let aba = RestNamespaceBuilder::new(mock_server.uri())
            .delimiter("aba")
            .build();
        let default = RestNamespaceBuilder::new(mock_server.uri()).build();

        for (client, parts, expected) in [
            (&dunder, &["sales_", "daily"][..], &["__"][..]),
            (&dunder, &["sales_", "_daily"][..], &["__"][..]),
            (
                &dunder,
                &["a", "b__c"][..],
                &["b__c", "at index 1", "__"][..],
            ),
            (&aba, &["ab", "c"][..], &["aba"][..]),
            (&default, &[""][..], &["at index 0", "empty"][..]),
            (&default, &["a", ""][..], &["at index 1", "empty"][..]),
            (&default, &["", "a"][..], &["at index 0", "empty"][..]),
            (&default, &["", ""][..], &["at index 0", "empty"][..]),
        ] {
            let err = client
                .drop_table(DropTableRequest {
                    id: Some(parts.iter().map(|s| (*s).to_string()).collect()),
                    ..Default::default()
                })
                .await
                .unwrap_err();
            assert_invalid_id_error(&err, expected);
        }
        assert!(mock_server.received_requests().await.unwrap().is_empty());

        assert_eq!(
            object_id_str(&Some(vec!["sales".into(), "_daily".into()]), "__").unwrap(),
            "sales___daily"
        );
        assert_eq!(
            object_id_str(&Some(vec!["sales".into(), "daily_".into()]), "__").unwrap(),
            "sales__daily_"
        );
        assert_eq!(
            object_id_str(&Some(vec!["a".into(), "b".into()]), "").unwrap(),
            "ab"
        );
    }
}
