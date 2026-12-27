// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
use std::{collections::HashMap, sync::Arc, time::Duration};

use super::refs::{Branches, Ref, Refs, check_valid_branch, normalize_branch, standardize_branch};
use crate::branch_location::BranchLocation;
use crate::manifest::{get_manifest_projected, load_root_manifest};
use crate::namespace_manifest::LanceNamespaceExternalManifestStore;
use crate::table::ManifestSource;
use crate::{Table, TableSession, TableStorage};
use futures::{FutureExt, TryStreamExt};
use lance_core::utils::tracing::{DATASET_LOADING_EVENT, TRACE_DATASET_EVENTS};
use lance_core::{Error, Result};
use lance_file::reader::FileReaderOptions;
use lance_file::version::ConcreteFileVersion;
use lance_io::scheduler::PayloadReadBudget;
use lance_io::storage::Path;
use lance_io::storage::{
    LanceNamespaceStorageOptionsProvider, Storage, StorageOptionsAccessor, StorageParams,
};
use lance_namespace::LanceNamespace;
use lance_namespace::models::DescribeTableRequest;
use lance_table::{
    feature_flags::ensure_can_read_manifest,
    format::{
        Manifest, populate_manifest_schema_dictionaries,
        storage_contract::check_manifest_storage_version,
    },
    io::commit::external_manifest::ExternalManifestCommitHandler,
    io::commit::{
        CommitHandler, ManifestLocation, ManifestNamingScheme, commit_handler_from_url_and_store,
    },
};
use prost::Message;
use tracing::{info, instrument};
use url::Url;

/// Heap-pinned future paired with its pre-allocated budget lease.
///
/// Rust drops struct fields in declaration order, freeing `inner` before
/// releasing `_memory` on both completion and cancellation.
struct AdmittedBoxFuture<'a, T> {
    inner: futures::future::BoxFuture<'a, T>,
    _memory: Box<dyn Send + Sync>,
}

impl<T> std::future::Future for AdmittedBoxFuture<'_, T> {
    type Output = T;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        self.inner.as_mut().poll(cx)
    }
}

/// Configure and open a [`Table`] snapshot.
#[derive(Clone)]
pub struct TableBuilder {
    /// Optional pre-loaded manifest to avoid loading it again.
    manifest: Option<Manifest>,
    /// Naming scheme of the pre-loaded manifest's file. When set, its location
    /// is built from the base path instead of asking the commit handler.
    manifest_naming_scheme: Option<ManifestNamingScheme>,
    session: Option<Arc<TableSession>>,
    commit_handler: Option<Arc<dyn CommitHandler>>,
    options: StorageParams,
    version: Option<Ref>,
    table_uri: String,
    file_reader_options: Option<FileReaderOptions>,
    /// Storage options that override user-provided options (e.g., from namespace client)
    storage_options_override: Option<HashMap<String, String>>,
    /// Runtime-only object store bindings keyed by base path URI or URI prefix.
    base_store_params: HashMap<String, StorageParams>,
    /// Allow reading unregistered External Blobs (`base_id = 0`) and ungranted
    /// cross-store registered bases for trusted legacy tables.
    allow_external_blob_outside_bases: bool,
    /// Namespace-managed table info `(client, table_id)`, set by `from_namespace`
    /// when the table uses managed versioning. The commit handler is built in
    /// `build_storage`, rooted at the resolved table path; the branch a
    /// namespace request targets is derived per call from the base path the
    /// handler is handed.
    namespace_managed: Option<(Arc<dyn LanceNamespace>, Vec<String>)>,
    /// When set, load only the column groups needed by these top-level fields.
    column_projection: Option<Vec<String>>,
    /// When set, read only the root manifest and defer group loading.
    defer_column_groups: bool,
}

impl std::fmt::Debug for TableBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TableBuilder")
            .field("manifest", &self.manifest.is_some())
            .field("manifest_naming_scheme", &self.manifest_naming_scheme)
            .field("session", &self.session.is_some())
            .field("commit_handler", &self.commit_handler.is_some())
            .field("version", &self.version)
            .field("table_uri", &self.table_uri)
            .field("file_reader_options", &self.file_reader_options)
            .field(
                "storage_options_override",
                &self.storage_options_override.is_some(),
            )
            .field("base_store_params", &!self.base_store_params.is_empty())
            .field(
                "allow_external_blob_outside_bases",
                &self.allow_external_blob_outside_bases,
            )
            .field("namespace_managed", &self.namespace_managed.is_some())
            .field("column_projection", &self.column_projection.is_some())
            .field("defer_column_groups", &self.defer_column_groups)
            .finish()
    }
}

impl TableBuilder {
    /// Build an opener for a Lance table URI or local path.
    pub fn from_uri<T: AsRef<str>>(table_uri: T) -> Self {
        Self {
            table_uri: table_uri.as_ref().to_string(),
            options: StorageParams::default(),
            commit_handler: None,
            session: None,
            version: None,
            manifest: None,
            manifest_naming_scheme: None,
            file_reader_options: None,
            storage_options_override: None,
            base_store_params: HashMap::new(),
            allow_external_blob_outside_bases: false,
            namespace_managed: None,
            column_projection: None,
            defer_column_groups: false,
        }
    }

    /// Load only the column groups needed for `columns` (top-level field names).
    ///
    /// The resulting table is projection-scoped: its manifest only contains data
    /// files for those fields. Use the embedding crate's projection-scoped
    /// dataset view rather than running arbitrary reads or writes on it.
    pub fn with_column_projection(mut self, columns: Vec<String>) -> Self {
        self.column_projection = Some(columns);
        self
    }

    /// Read only the root manifest and defer group loading to the caller.
    ///
    /// The returned table is not a complete snapshot: grouped files are missing
    /// from its fragments. Use it through the lazy dataset view, which
    /// reassembles each projection at scan time.
    pub fn with_defer_column_groups(mut self) -> Self {
        self.defer_column_groups = true;
        self
    }

    /// Create a TableBuilder from a LanceNamespace client
    ///
    /// This will automatically fetch the table location and storage options from the namespace
    /// client via `describe_table()`.
    ///
    /// Storage options from the namespace client will override any user-provided storage options
    /// set via `.with_storage_options()`. This ensures the namespace client is always the source
    /// of truth for storage options.
    ///
    /// # Arguments
    /// * `namespace_client` - The namespace client implementation to fetch table info from
    /// * `table_id` - The table identifier (e.g., vec!["my_table"])
    ///
    #[allow(deprecated)]
    pub async fn from_namespace(
        namespace_client: Arc<dyn LanceNamespace>,
        table_id: Vec<String>,
    ) -> Result<Self> {
        let request = DescribeTableRequest {
            id: Some(table_id.clone()),
            vend_credentials: Some(true),
            ..Default::default()
        };

        let response = namespace_client
            .describe_table(request)
            .await
            .map_err(|e| Error::namespace_source(Box::new(e)))?;

        let table_uri = response.location.ok_or_else(|| {
            Error::namespace_source(Box::new(std::io::Error::other(
                "Table location not found in namespace response",
            )))
        })?;

        let mut builder = Self::from_uri(&table_uri);

        // Defer building the commit handler to load(): the manifest store is
        // rooted at the resolved table path, which is only known once the
        // object store is built.
        if response.managed_versioning == Some(true) {
            builder.namespace_managed = Some((namespace_client.clone(), table_id.clone()));
        }

        // Use namespace storage options if available
        let namespace_storage_options = response.storage_options;

        builder.storage_options_override = namespace_storage_options.clone();

        if let Some(initial_opts) = namespace_storage_options {
            let provider: Arc<dyn lance_io::storage::StorageOptionsProvider> = Arc::new(
                LanceNamespaceStorageOptionsProvider::new(namespace_client, table_id),
            );
            builder.options.storage_options_accessor = Some(Arc::new(
                StorageOptionsAccessor::with_initial_and_provider(initial_opts, provider),
            ));
        }

        Ok(builder)
    }
}

// Much of this builder is directly inspired from the to delta-rs table builder implementation
// https://github.com/delta-io/delta-rs/main/crates/deltalake-core/src/table/builder.rs
impl TableBuilder {
    /// The block size passed to the underlying Object Store reader.
    ///
    /// This is used to control the minimal request size.
    /// Defaults to 4KB for local files and 64KB for others
    pub fn with_block_size(mut self, block_size: usize) -> Self {
        self.options.block_size = Some(block_size);
        self
    }

    /// Sets `version` for the builder using a version number
    pub fn with_version(mut self, version: u64) -> Self {
        self.version = Some(Ref::from(version));
        self
    }

    /// Sets `version` for the builder using a branch and optional version number
    /// If version_number is null, checkout the latest version
    pub fn with_branch(mut self, branch: &str, version_number: Option<u64>) -> Self {
        self.version = Some(Ref::from((branch, version_number)));
        self
    }

    /// Sets `version` for the builder using a tag
    pub fn with_tag(mut self, tag: &str) -> Self {
        self.version = Some(Ref::from(tag));
        self
    }

    pub fn with_commit_handler(mut self, commit_handler: Arc<dyn CommitHandler>) -> Self {
        self.commit_handler = Some(commit_handler);
        self
    }

    /// Sets the s3 credentials refresh.
    /// This only applies to s3 storage.
    pub fn with_s3_credentials_refresh_offset(mut self, offset: Duration) -> Self {
        self.options.s3_credentials_refresh_offset = offset;
        self
    }

    /// Use a serialized manifest instead of loading it from the object store.
    ///
    /// This is common when transferring a dataset across IPC boundaries.
    pub fn with_serialized_manifest(mut self, manifest: &[u8]) -> Result<Self> {
        let manifest = Manifest::try_from(lance_table::format::pb::Manifest::decode(manifest)?)?;
        if !manifest.column_manifests.is_empty() {
            return Err(Error::not_supported_source(
                "a serialized column-group manifest must be reassembled with its group objects before it can be passed by bytes".into(),
            ));
        }
        self.manifest = Some(manifest);
        self.manifest_naming_scheme = None;
        Ok(self)
    }

    /// Use a serialized manifest as in [`Self::with_serialized_manifest`], whose
    /// file is named by `naming_scheme` under the opened base path.
    ///
    /// The open sends no request for the manifest file, so its location has no
    /// size or ETag and nothing checks that the file exists.
    #[doc(hidden)]
    pub fn with_serialized_manifest_naming_scheme(
        mut self,
        manifest: &[u8],
        naming_scheme: ManifestNamingScheme,
    ) -> Result<Self> {
        self = self.with_serialized_manifest(manifest)?;
        self.manifest_naming_scheme = Some(naming_scheme);
        Ok(self)
    }

    /// Set options used to initialize storage backend
    ///
    /// Options may be passed in the HashMap or set as environment variables. See documentation of
    /// underlying object store implementation for details.
    ///
    /// - [Azure options](https://docs.rs/object_store/latest/object_store/azure/enum.AzureConfigKey.html#variants)
    /// - [S3 options](https://docs.rs/object_store/latest/object_store/aws/enum.AmazonS3ConfigKey.html#variants)
    /// - [Google options](https://docs.rs/object_store/latest/object_store/gcp/enum.GoogleConfigKey.html#variants)
    ///
    /// Set `scheduler_error_mode` to `fail_fast` to return the first observed
    /// scheduler error and cancel the remaining physical reads in the same
    /// logical request. The default is `best_effort`.
    ///
    /// Unscoped options apply to the primary store and registered bases
    /// within the same storage authority. A `base_<id>.<key>` entry overrides
    /// `<key>` for the base with that manifest ID within that authority. Use
    /// [`Self::with_base_store_params`] to give a base independent options,
    /// including when it uses a different storage authority.
    pub fn with_storage_options(mut self, storage_options: HashMap<String, String>) -> Self {
        // Merge with existing options if accessor exists, otherwise create new static accessor
        if let Some(existing) = self.options.storage_options_accessor.take() {
            let mut merged = existing
                .initial_storage_options()
                .cloned()
                .unwrap_or_default();
            merged.extend(storage_options);
            if let Some(provider) = existing.provider().cloned() {
                self.options.storage_options_accessor = Some(Arc::new(
                    StorageOptionsAccessor::with_initial_and_provider(merged, provider),
                ));
            } else {
                self.options.storage_options_accessor = Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(merged),
                ));
            }
        } else {
            self.options.storage_options_accessor = Some(Arc::new(
                StorageOptionsAccessor::with_static_options(storage_options),
            ));
        }
        self
    }

    /// Set a single option used to initialize storage backend
    ///
    /// ```
    /// use lance_table_runtime::TableBuilder;
    /// let builder = TableBuilder::from_uri("s3://bucket/path")
    ///     .with_storage_option("region", "us-east-1");
    /// ```
    pub fn with_storage_option(mut self, key: impl AsRef<str>, value: impl AsRef<str>) -> Self {
        let mut storage_options = self.options.storage_options().cloned().unwrap_or_default();
        storage_options.insert(key.as_ref().to_string(), value.as_ref().to_string());

        // Merge with existing accessor if present
        if let Some(existing) = self.options.storage_options_accessor.take() {
            if let Some(provider) = existing.provider().cloned() {
                self.options.storage_options_accessor = Some(Arc::new(
                    StorageOptionsAccessor::with_initial_and_provider(storage_options, provider),
                ));
            } else {
                self.options.storage_options_accessor = Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(storage_options),
                ));
            }
        } else {
            self.options.storage_options_accessor = Some(Arc::new(
                StorageOptionsAccessor::with_static_options(storage_options),
            ));
        }
        self
    }

    /// Enable credential vending from a LanceNamespace client
    ///
    /// Credentials will be automatically refreshed from the namespace client
    /// before they expire. The namespace client should return `expires_at_millis`
    /// in the storage_options from `describe_table()`.
    ///
    /// Use `with_s3_credentials_refresh_offset()` to configure how early
    /// credentials should be refreshed before they expire (default is 5 minutes).
    ///
    /// # Arguments
    /// * `provider` - The storage options provider to fetch credentials from
    ///
    ///
    /// // With custom refresh offset (refresh 10 minutes before expiration)
    /// let dataset = TableBuilder::from_uri("s3://bucket/table.lance")
    ///     .with_storage_options_provider(provider.clone())
    ///     .with_s3_credentials_refresh_offset(Duration::from_secs(600))
    ///     .load()
    ///     .await?;
    pub fn with_storage_options_provider(
        mut self,
        provider: Arc<dyn lance_io::storage::StorageOptionsProvider>,
    ) -> Self {
        // Preserve existing storage options if any
        if let Some(existing) = self.options.storage_options_accessor.take() {
            if let Some(initial) = existing.initial_storage_options().cloned() {
                self.options.storage_options_accessor = Some(Arc::new(
                    StorageOptionsAccessor::with_initial_and_provider(initial, provider),
                ));
            } else {
                self.options.storage_options_accessor =
                    Some(Arc::new(StorageOptionsAccessor::with_provider(provider)));
            }
        } else {
            self.options.storage_options_accessor =
                Some(Arc::new(StorageOptionsAccessor::with_provider(provider)));
        }
        self
    }

    /// Set a unified storage options accessor for credential management
    ///
    /// The accessor bundles static storage options with an optional dynamic provider,
    /// handling all caching and refresh logic internally.
    ///
    /// # Arguments
    /// * `accessor` - The storage options accessor
    ///
    pub fn with_storage_options_accessor(mut self, accessor: Arc<StorageOptionsAccessor>) -> Self {
        self.options.storage_options_accessor = Some(accessor);
        self
    }

    /// Set runtime-only object store params for a registered base path or URI prefix.
    ///
    /// These params are not persisted in the manifest. They are matched by
    /// exact URI or longest matching URI prefix (within the same canonical
    /// scheme and storage authority) whenever the dataset resolves a base
    /// store, taking precedence over primary store reuse and `base_<id>.<key>`
    /// storage options. If prefixes normalize to the same path, the longer
    /// spelling wins, followed by the lexicographically greater spelling.
    pub fn with_base_store_params(
        mut self,
        base_path: impl AsRef<str>,
        store_params: StorageParams,
    ) -> Self {
        self.base_store_params
            .insert(base_path.as_ref().to_string(), store_params);
        self
    }

    /// Allow reading unregistered External Blobs (`base_id = 0`) and ungranted
    /// cross-store registered bases for trusted legacy tables.
    ///
    /// Defaults to `false`. Even when enabled, remote datasets cannot read
    /// local storage, cross-store reads never inherit primary credentials, and
    /// a session-level `UnregisteredExternalBlobPolicy::Deny` overrides this
    /// option for `base_id = 0` blobs.
    pub fn with_allow_external_blob_outside_bases(mut self, allow: bool) -> Self {
        self.allow_external_blob_outside_bases = allow;
        self
    }

    /// Share registry and metadata caches with other tables.
    pub fn with_session(mut self, session: Arc<TableSession>) -> Self {
        self.session = Some(session);
        self
    }

    /// Set the file reader defaults carried by the opened snapshot.
    pub fn with_file_reader_options(mut self, options: FileReaderOptions) -> Self {
        self.file_reader_options = Some(options);
        self
    }

    /// Set exact object store params used as the dataset-level default binding.
    pub fn with_store_params(mut self, store_params: StorageParams) -> Self {
        self.options = store_params;
        self
    }

    /// Build a lance object store for the given config
    pub async fn build_storage(mut self) -> Result<(Arc<Storage>, Path, Arc<dyn CommitHandler>)> {
        let namespace_options = self.storage_options_override.take().unwrap_or_default();
        self.resolve_storage(&namespace_options).await
    }

    async fn resolve_storage(
        &mut self,
        namespace_options: &HashMap<String, String>,
    ) -> Result<(Arc<Storage>, Path, Arc<dyn CommitHandler>)> {
        let store_registry = self
            .session
            .as_ref()
            .map(|s| s.store_registry())
            .unwrap_or_default();

        let (storage, base_path) = Storage::from_uri_and_params_for_authorized_read(
            store_registry,
            &self.table_uri,
            &self.options,
        )
        .await?;

        // A managed open must retain access to the catalog's tags, even when
        // the caller supplies a commit handler through read parameters.
        let commit_handler: Arc<dyn CommitHandler> =
            if let Some((namespace_client, table_id)) = self.namespace_managed.take() {
                let mut catalog = LanceNamespaceExternalManifestStore::new(
                    namespace_client,
                    table_id,
                    base_path.clone(),
                );
                // Preserve caller-only settings when checking a later catalog
                // response. Never store another copy of credential values.
                if let Some(options) = self.options.storage_options() {
                    catalog = catalog.with_caller_option_keys(
                        options
                            .keys()
                            .filter(|key| !namespace_options.contains_key(*key))
                            .cloned()
                            .collect(),
                    );
                }
                if let Some(handler) = self.commit_handler.take() {
                    crate::table::validate_commit_handler(&catalog, handler.as_ref())?;
                    handler
                } else {
                    Arc::new(ExternalManifestCommitHandler {
                        external_manifest_store: Arc::new(catalog),
                    })
                }
            } else if let Some(commit_handler) = self.commit_handler.take() {
                commit_handler
            } else {
                commit_handler_from_url_and_store(
                    &self.table_uri,
                    &Some(self.options.clone()),
                    &storage,
                )
                .await?
            };

        Ok((storage, base_path, commit_handler))
    }

    /// List manifest locations without reading the manifest contents.
    ///
    /// The returned locations are not guaranteed to be ordered. This operation may list and
    /// materialize the full manifest history. Explicit version, branch, and tag targets are not
    /// supported. Custom commit handlers and externally managed version stores are also not
    /// supported because listing physical manifest objects may omit committed versions whose
    /// authoritative locations are held outside the object store.
    pub async fn list_manifest_locations(mut self) -> Result<Vec<ManifestLocation>> {
        if self.version.is_some() {
            return Err(Error::invalid_input(
                "list_manifest_locations does not support an explicit version, branch, or tag",
            ));
        }
        let uses_external_or_custom_commit_handler = self.commit_handler.is_some()
            || self.namespace_managed.is_some()
            || Url::parse(&self.table_uri).is_ok_and(|url| url.scheme() == "s3+ddb");
        if uses_external_or_custom_commit_handler {
            return Err(Error::not_supported(
                "list_manifest_locations does not support external or custom commit handlers; \
                 object-store listing may omit committed manifest locations",
            ));
        }
        self.apply_storage_options_override();
        let (storage, base_path, commit_handler) = self.build_storage().await?;
        commit_handler
            .list_manifest_locations(&base_path, storage.as_ref(), false)
            .try_collect()
            .await
    }

    /// Open the configured snapshot, resolving the latest version by default.
    pub async fn load(self) -> Result<Table> {
        let session = self.session.clone().unwrap_or_default();
        self.load_with_session(session).await
    }

    /// Open with a session supplied by the embedding builder. Only an explicit
    /// builder session is used to resolve stores during build_storage.
    #[doc(hidden)]
    #[instrument(skip_all)]
    pub async fn load_with_session(self, session: Arc<TableSession>) -> Result<Table> {
        let uri = self.table_uri.clone();
        let target_ref = self.version.clone();
        match self.load_impl(session).boxed().await {
            Ok(table) => {
                info!(target: TRACE_DATASET_EVENTS, event=DATASET_LOADING_EVENT, uri=uri, target_ref = ?target_ref, version=table.manifest.version, status="success");
                Ok(table)
            }
            Err(e) => {
                info!(target: TRACE_DATASET_EVENTS, event=DATASET_LOADING_EVENT, uri=uri, target_ref = ?target_ref, status="error");
                Err(e)
            }
        }
    }

    /// Cold-open an explicit main-branch generation for admitted cursor work.
    /// The table binding retains its construction lease.
    #[doc(hidden)]
    pub async fn load_admitted_fts_snapshot(
        self,
        session: Arc<TableSession>,
        expected_etag: &str,
        budget: &dyn PayloadReadBudget,
    ) -> Result<Table> {
        if self
            .version
            .as_ref()
            .is_none_or(|version| !matches!(version, Ref::VersionNumber(_)))
        {
            return Err(Error::invalid_input(
                "admitted FTS requires an explicit snapshot version",
            ));
        }
        self.load_admitted_fts_query_snapshot(session, Some(expected_etag), budget)
            .await
    }

    /// Resolve and open the first page's strong generation under admission.
    /// Subordinate workers use the explicit version and ETag entry point.
    #[doc(hidden)]
    pub async fn load_admitted_fts_query_snapshot(
        self,
        session: Arc<TableSession>,
        expected_etag: Option<&str>,
        budget: &dyn PayloadReadBudget,
    ) -> Result<Table> {
        self.prepare_admitted_fts_query_snapshot(session, expected_etag, budget)?
            .await
    }

    fn prepare_admitted_fts_query_snapshot<'a>(
        mut self,
        session: Arc<TableSession>,
        expected_etag: Option<&'a str>,
        budget: &'a dyn PayloadReadBudget,
    ) -> Result<AdmittedBoxFuture<'a, Result<Table>>> {
        let version = match self.version.take() {
            Some(Ref::VersionNumber(version)) => Some(version),
            None => None,
            _ => {
                return Err(Error::backpressure(
                    "admitted FTS requires a main-branch snapshot",
                ));
            }
        };
        if self.manifest.is_some()
            || self.namespace_managed.is_some()
            || self.commit_handler.is_some()
            || self.table_uri.starts_with("s3+ddb:")
            || !self.base_store_params.is_empty()
            || expected_etag.is_some_and(|etag| !lance_io::storage::strong_etag(etag))
        {
            return Err(Error::backpressure(
                "admitted FTS requires a committed snapshot and a strong manifest generation",
            ));
        }
        let storage_bytes = self
            .options
            .storage_options()
            .into_iter()
            .flatten()
            .chain(self.storage_options_override.as_ref().into_iter().flatten())
            .try_fold(0_u64, |bytes, (key, value)| {
                bytes
                    .checked_add(key.len() as u64)?
                    .checked_add(value.len() as u64)?
                    .checked_add(256)
            });
        let workspace = storage_bytes
            .and_then(|bytes| bytes.checked_add(self.table_uri.len() as u64))
            .and_then(|bytes| bytes.checked_add(expected_etag.map_or(0, str::len) as u64))
            .and_then(|bytes| bytes.checked_mul(16))
            .and_then(|bytes| bytes.checked_add(64 * 1024))
            .ok_or_else(|| {
                Error::backpressure("admitted FTS store binding exceeds its size bound")
            })?;
        let store_memory = budget.reserve(workspace)?;
        let load = self.load_admitted_fts_query_snapshot_impl(
            version,
            session,
            expected_etag,
            budget,
            store_memory,
        );
        let future_bytes = u64::try_from(std::mem::size_of_val(&load))
            .ok()
            .and_then(|bytes| bytes.checked_add(64))
            .ok_or_else(|| {
                Error::backpressure("admitted FTS snapshot future exceeds its size bound")
            })?;
        let memory = budget.reserve(future_bytes)?;
        Ok(AdmittedBoxFuture {
            inner: Box::pin(load),
            _memory: memory,
        })
    }

    async fn load_admitted_fts_query_snapshot_impl(
        mut self,
        version: Option<u64>,
        session: Arc<TableSession>,
        expected_etag: Option<&str>,
        budget: &dyn PayloadReadBudget,
        store_memory: Box<dyn Send + Sync>,
    ) -> Result<Table> {
        self.session = Some(session.clone());
        let namespace_options = self.apply_storage_options_override();
        let (storage, base_path, commit_handler) = self.resolve_storage(&namespace_options).await?;
        let mut location = if let Some(version) = version {
            commit_handler
                .resolve_version_location(&base_path, version, &storage)
                .await?
        } else {
            if storage.scheme() != "s3" || !storage.list_is_lexically_ordered {
                return Err(Error::backpressure(
                    "admitted FTS latest snapshot discovery requires ordered S3 listing",
                ));
            }
            // The ordered v2 probe reads at most two keys on the first page.
            // The SDK's fallback listing retains one S3 page (1,000 keys)
            // and its XML body while converting it to object metadata.
            let listing = budget.reserve(4 << 20)?;
            let location = commit_handler
                .resolve_latest_location(&base_path, &storage)
                .await?;
            drop(listing);
            location
        };
        if location.size.is_none() || location.e_tag.is_none() {
            let meta = storage.stat(&location.path).await?;
            location.size = Some(meta.size);
            location.e_tag = meta.e_tag;
        }
        if version.is_some_and(|version| location.version != version)
            || expected_etag.is_some_and(|etag| location.e_tag.as_deref() != Some(etag))
        {
            return Err(Error::RefConflict {
                message: "FTS snapshot manifest generation changed".into(),
            });
        }
        if location
            .e_tag
            .as_deref()
            .is_none_or(|etag| !lance_io::storage::strong_etag(etag))
        {
            return Err(Error::backpressure(
                "FTS snapshot requires a strong manifest generation",
            ));
        }
        let (mut manifest, manifest_memory) =
            crate::manifest::read_admitted_manifest(&storage, &location, budget).await?;
        ensure_can_read_manifest(&manifest)?;
        check_manifest_storage_version(&mut manifest)?;
        let mut table = Table::checkout_manifest(
            storage,
            base_path,
            self.table_uri,
            Arc::new(manifest),
            location,
            session,
            commit_handler,
            self.file_reader_options,
            Some(self.options),
            None,
            self.allow_external_blob_outside_bases,
        )
        .await?;
        table.state._admitted_snapshot = Some(Arc::new((store_memory, manifest_memory)));
        Ok(table)
    }

    // Runtime per-base overrides are supplied as storage options, but the dataset
    // ultimately resolves object stores from StorageParams. Normalize once in
    // the builder so reads only need to look up the prepared params by base path.
    fn merge_store_params_with_storage_options(
        params: &StorageParams,
        override_options: &HashMap<String, String>,
    ) -> StorageParams {
        if override_options.is_empty() {
            return params.clone();
        }

        let mut merged_params = params.clone();
        let mut merged_options = merged_params.storage_options().cloned().unwrap_or_default();
        merged_options.extend(override_options.clone());

        let storage_options_accessor = match merged_params
            .storage_options_accessor
            .as_ref()
            .and_then(|accessor| accessor.provider().cloned())
        {
            Some(provider) => Arc::new(StorageOptionsAccessor::with_initial_and_provider(
                merged_options,
                provider,
            )),
            None => Arc::new(StorageOptionsAccessor::with_static_options(merged_options)),
        };
        merged_params.storage_options_accessor = Some(storage_options_accessor);
        merged_params
    }

    fn apply_storage_options_override(&mut self) -> HashMap<String, String> {
        let override_options = self.storage_options_override.take().unwrap_or_default();
        if !override_options.is_empty() {
            self.options =
                Self::merge_store_params_with_storage_options(&self.options, &override_options);
        }
        override_options
    }

    async fn load_tag(
        self,
        name: &str,
        managed: bool,
        session: Arc<TableSession>,
        storage: Arc<Storage>,
        base_path: Path,
        commit_handler: Arc<dyn CommitHandler>,
    ) -> Result<Table> {
        let mut attachment = BranchLocation {
            path: base_path.clone(),
            uri: self.table_uri.clone(),
            branch: None,
        };
        let mut refs = Refs::new(storage.clone(), commit_handler.clone(), attachment.clone());
        // Resolve column groups on registered bases through this builder's
        // storage bindings rather than a bare URI store.
        let mut builder_storage =
            TableStorage::simple(storage.clone(), base_path.clone(), self.table_uri.clone())
                .with_store_registry(session.store_registry())
                .with_metadata_cache(Arc::new(
                    session.metadata_cache().for_dataset(&self.table_uri),
                ))
                .with_store_params(self.options.clone());
        if !self.base_store_params.is_empty() {
            builder_storage =
                builder_storage.with_base_store_params(self.base_store_params.clone());
        }
        builder_storage = builder_storage
            .with_allow_external_blob_outside_bases(self.allow_external_blob_outside_bases);
        let mut target = refs.tags().get(name).await;
        let load = async |base: &BranchLocation, version: u64| {
            let mut location = commit_handler
                .resolve_version_location(&base.path, version, &storage)
                .await?;
            // A tag may point at another branch. Rebase the storage on that
            // target location so manifest loads/caches and group resolution
            // read the requested snapshot, not the handle's own branch.
            let mut tag_storage = builder_storage.clone();
            tag_storage.base = base.path.clone();
            tag_storage.uri = base.uri.clone();
            tag_storage = tag_storage
                .with_metadata_cache(Arc::new(session.metadata_cache().for_dataset(&base.uri)));
            let (manifest, transaction) = if base.branch.is_some() {
                Table::load_tagged_manifest(&tag_storage, &mut location, &session).await?
            } else {
                (
                    Table::get_manifest(&tag_storage, &location, &session).await?,
                    None,
                )
            };
            if manifest.branch != base.branch
                || manifest.version != version
                || location.version != version
            {
                return Err(Error::corrupt_file(
                    location.path.clone(),
                    format!(
                        "tag '{name}' requested {}@{}, resolved {}@{} with manifest version {}",
                        normalize_branch(base.branch.as_deref()),
                        version,
                        normalize_branch(manifest.branch.as_deref()),
                        location.version,
                        manifest.version
                    ),
                ));
            }
            Ok((location, manifest, transaction))
        };
        let mut selected = None;
        if !managed {
            // A tag stored at a branch URI can shadow the real tag at its root.
            // A main manifest at the requested version proves this is the root
            // and lets the common main-tag open complete in one manifest read.
            if let Ok(tag) = &target
                && tag.branch.is_none()
            {
                selected = load(&attachment, tag.version).await.ok();
            }
            if selected.is_none() {
                let head = commit_handler
                    .resolve_latest_location(&attachment.path, &storage)
                    .await
                    .map_err(|error| match error {
                        Error::NotFound { .. } => {
                            Error::dataset_not_found(attachment.path.to_string(), Box::new(error))
                        }
                        error => error,
                    })?;
                // The attached head supplies only the branch name. Its reader
                // feature flags do not govern opening the tagged version.
                let header =
                    lance_table::io::manifest::read_manifest_proto(&storage, &head.path, head.size)
                        .await?;
                if header.version == 0 || header.version != head.version {
                    return Err(Error::corrupt_file(
                        head.path,
                        format!(
                            "expected attachment version {}, found {}",
                            head.version, header.version
                        ),
                    ));
                }
                if header.branch.is_some() {
                    attachment.branch = header.branch;
                    refs = Refs::new(storage.clone(), commit_handler.clone(), attachment.clone());
                    target = refs.tags().get(name).await;
                }
            }
        }
        let target = target?;
        let source_identifier = refs
            .branches()
            .get_identifier(attachment.branch.as_deref())
            .await?;
        let identifier = if target.branch == attachment.branch {
            source_identifier
        } else {
            refs.branches()
                .get_identifier(target.branch.as_deref())
                .await?
        };
        let base = attachment.find_branch(target.branch.as_deref())?;
        let (location, manifest, sections) = match selected {
            Some(selected) => selected,
            None => load(&base, target.version).await?,
        };
        let mut table = Table::checkout_manifest(
            storage,
            base.path,
            base.uri,
            manifest,
            location,
            session,
            commit_handler,
            self.file_reader_options,
            Some(self.options),
            (!self.base_store_params.is_empty()).then(|| Arc::new(self.base_store_params)),
            self.allow_external_blob_outside_bases,
        )
        .await?;
        table.verify_branch_checkout(&identifier)?;
        if target.branch.is_some() {
            refs.tags().confirm_checkout(name, &target).await?;
        }
        table.state.tagged_manifest = sections.map(Arc::new);
        Ok(table)
    }

    async fn load_impl(mut self, session: Arc<TableSession>) -> Result<Table> {
        let namespace_options = self.apply_storage_options_override();
        let managed_store_active = self.namespace_managed.is_some();
        let (storage, base_path, commit_handler) = self.resolve_storage(&namespace_options).await?;
        let (branch, version_number) = match self.version.take() {
            Some(Ref::Tag(name)) => {
                return self
                    .load_tag(
                        &name,
                        managed_store_active,
                        session,
                        storage,
                        base_path,
                        commit_handler,
                    )
                    .await;
            }
            Some(Ref::Version(branch, version)) => (branch, version),
            Some(Ref::VersionNumber(version)) => (None, Some(version)),
            None => (None, None),
        };
        let need_delay_checkout = branch.is_some() && !managed_store_active;
        let manifest = self.manifest.take();
        let column_projection = self.column_projection.take();
        let defer_column_groups = self.defer_column_groups;
        let table_uri = self.table_uri;

        // Reject malformed branch names at the boundary (mirroring the branch
        // CRUD paths) so they fail as InvalidRef instead of resolving oddly
        if let Some(branch_name) = branch.as_deref()
            && !Branches::is_main_branch(Some(branch_name))
        {
            check_valid_branch(branch_name)?;
        }

        // For a managed table the branch is known before loading; point the base
        // path and uri at the branch chain so the loaded dataset is rooted there
        // (data placement, refs and the path-derived store branch all follow the
        // base path).
        let (base_path, table_uri) = if managed_store_active && branch.is_some() {
            let branch_location = BranchLocation {
                path: base_path,
                uri: table_uri,
                branch: None,
            }
            .find_branch(branch.as_deref())?;
            (branch_location.path, branch_location.uri)
        } else {
            (base_path, table_uri)
        };

        // A delayed checkout resolves (branch, version) against the right chain
        // afterwards, so the uri's chain only needs its latest version here: the
        // requested version number may not exist on that chain at all.
        let load_version = if need_delay_checkout {
            None
        } else {
            version_number
        };
        let table = Self::load_by_uri_impl(
            session,
            manifest,
            self.manifest_naming_scheme,
            column_projection,
            defer_column_groups,
            self.file_reader_options,
            table_uri,
            load_version,
            storage,
            base_path,
            commit_handler,
            Some(self.options),
            (!self.base_store_params.is_empty()).then(|| Arc::new(self.base_store_params)),
            self.allow_external_blob_outside_bases,
        )
        .await?;

        if managed_store_active {
            // The base path was qualified above, so the loaded manifest must
            // already be on the requested branch; a mismatch means the namespace
            // resolved another chain.
            let requested_branch = branch.as_deref().and_then(standardize_branch);
            if table.manifest.branch.as_deref() != requested_branch.as_deref() {
                return Err(Error::internal(format!(
                    "open of branch '{}' resolved a manifest belonging to branch '{}'",
                    normalize_branch(branch.as_deref()),
                    normalize_branch(table.manifest.branch.as_deref()),
                )));
            }
        }

        if need_delay_checkout {
            let branch_differs = branch.as_deref() != table.manifest.branch.as_deref();
            let version_differs =
                version_number.is_some() && version_number != Some(table.manifest.version);
            if branch_differs || version_differs {
                return table
                    .checkout_version((branch.as_deref(), version_number))
                    .await;
            }
        }
        if let Some(version_number) = version_number
            && version_number != table.manifest.version
        {
            return Err(Error::VersionNotFound {
                message: format!("version {} not found", version_number),
            });
        }
        Ok(table)
    }

    /// Open a snapshot using an already resolved store and commit handler.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub async fn load_by_uri(
        session: Arc<TableSession>,
        manifest: Option<Manifest>,
        column_projection: Option<Vec<String>>,
        defer_column_groups: bool,
        file_reader_options: Option<FileReaderOptions>,
        table_uri: String,
        version_number: Option<u64>,
        storage: Arc<Storage>,
        base_path: Path,
        commit_handler: Arc<dyn CommitHandler>,
        store_params: Option<StorageParams>,
        base_store_params: Option<Arc<HashMap<String, StorageParams>>>,
        allow_external_blob_outside_bases: bool,
    ) -> Result<Table> {
        Self::load_by_uri_impl(
            session,
            manifest,
            None,
            column_projection,
            defer_column_groups,
            file_reader_options,
            table_uri,
            version_number,
            storage,
            base_path,
            commit_handler,
            store_params,
            base_store_params,
            allow_external_blob_outside_bases,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn load_by_uri_impl(
        session: Arc<TableSession>,
        manifest: Option<Manifest>,
        manifest_naming_scheme: Option<ManifestNamingScheme>,
        column_projection: Option<Vec<String>>,
        defer_column_groups: bool,
        file_reader_options: Option<FileReaderOptions>,
        table_uri: String,
        version_number: Option<u64>,
        storage: Arc<Storage>,
        base_path: Path,
        commit_handler: Arc<dyn CommitHandler>,
        store_params: Option<StorageParams>,
        base_store_params: Option<Arc<HashMap<String, StorageParams>>>,
        allow_external_blob_outside_bases: bool,
    ) -> Result<Table> {
        let projected = column_projection.is_some();
        if defer_column_groups && (projected || manifest.is_some()) {
            return Err(Error::invalid_input(
                "deferring column groups cannot be combined with a projection or preloaded manifest",
            ));
        }
        let skip_full_manifest = projected || defer_column_groups;
        let pre_open_index_cache_epoch = session.index_cache().clear_epoch();
        let supplied = manifest.is_some();
        let (manifest, location, prefetched_indices) = if let Some(mut manifest) = manifest {
            if projected {
                return Err(Error::invalid_input(
                    "a column projection cannot be combined with a preloaded manifest",
                ));
            }
            ensure_can_read_manifest(&manifest)?;
            check_manifest_storage_version(&mut manifest)?;
            let location = match manifest_naming_scheme {
                Some(naming_scheme) => ManifestLocation {
                    version: manifest.version,
                    path: naming_scheme.manifest_path(&base_path, manifest.version),
                    size: None,
                    naming_scheme,
                    e_tag: None,
                    identity: None,
                    last_modified: None,
                },
                None => {
                    commit_handler
                        .resolve_version_location(&base_path, manifest.version, &storage)
                        .await?
                }
            };
            // Only legacy (V1) storage reads schema dictionaries from the manifest file.
            if manifest.data_storage_format.version == ConcreteFileVersion::V1
                && manifest.schema.has_dictionary_types()
            {
                let reader = storage.open(&location.path).await?;
                populate_manifest_schema_dictionaries(&mut manifest, reader.as_ref()).await?;
            }
            (Arc::new(manifest), location, None)
        } else {
            let should_fetch_tail = |version: u64| {
                !skip_full_manifest
                    && !session.require_manifest_etag
                    && session.should_fuse_manifest_tail(&table_uri, version)
            };
            let (mut manifest_location, prefetched_tail) = match version_number {
                Some(version) => {
                    let target_manifest_result = commit_handler
                        .resolve_version_location_with_tail(
                            &base_path,
                            version,
                            &storage,
                            should_fetch_tail(version),
                        )
                        .await;
                    // This may fail due to the uri is not the right branch
                    // In this case we should try to load the latest version and checkout the right branch and version_number
                    match target_manifest_result {
                        Ok(resolved) => resolved,
                        Err(e) => {
                            if let Error::VersionNotFound { message: _ } = e {
                                // If the version is not found, we need to try to load the latest version.
                                commit_handler
                                    .resolve_latest_location_with_tail(
                                        &base_path,
                                        &storage,
                                        &should_fetch_tail,
                                    )
                                    .await?
                            } else {
                                return Err(e);
                            }
                        }
                    }
                }
                None => commit_handler
                    .resolve_latest_location_with_tail(&base_path, &storage, &should_fetch_tail)
                    .await
                    .map_err(|e| match &e {
                        Error::NotFound { .. } => {
                            Error::dataset_not_found(base_path.to_string(), Box::new(e))
                        }
                        _ => e,
                    })?,
            };

            // Group manifests on registered bases must be read through this
            // table's authorized storage bindings, not a bare URI store.
            let mut table_storage =
                TableStorage::simple(storage.clone(), base_path.clone(), table_uri.clone())
                    .with_store_registry(session.store_registry())
                    .with_metadata_cache(Arc::new(
                        session.metadata_cache().for_dataset(&table_uri),
                    ));
            if let Some(params) = &store_params {
                table_storage = table_storage.with_store_params(params.clone());
            }
            if let Some(params) = base_store_params.as_deref()
                && !params.is_empty()
            {
                table_storage = table_storage.with_base_store_params(params.clone());
            }
            table_storage = table_storage
                .with_allow_external_blob_outside_bases(allow_external_blob_outside_bases);

            let (manifest, prefetched_indices) = if defer_column_groups {
                (
                    Arc::new(
                        load_root_manifest(
                            &storage,
                            &manifest_location,
                            &table_uri,
                            session.as_ref(),
                        )
                        .await?,
                    ),
                    None,
                )
            } else if let Some(columns) = column_projection {
                (
                    get_manifest_projected(
                        &table_storage,
                        &manifest_location,
                        session.as_ref(),
                        &columns,
                    )
                    .await?,
                    None,
                )
            } else {
                Table::get_manifest_with_tail(
                    &table_storage,
                    &mut manifest_location,
                    session.as_ref(),
                    prefetched_tail,
                    || {},
                )
                .await?
            };
            (manifest, manifest_location, prefetched_indices)
        };

        let mut table = Table::checkout_manifest(
            storage,
            base_path,
            table_uri,
            manifest,
            location,
            session,
            commit_handler,
            file_reader_options,
            store_params,
            base_store_params,
            allow_external_blob_outside_bases,
        )
        .await?;
        if supplied {
            // A transferred manifest's location has no ETag or the current
            // object's, and the sender may have read a previous generation at
            // the same path. Keep cache reuse local to this handle and its clones.
            table.state.manifest_source = ManifestSource::Supplied;
        } else if projected || defer_column_groups {
            // A projection-scoped or root-only manifest is a derived view of the
            // stored snapshot, not the complete manifest at its location: keep
            // it out of location/ETag cache reuse and tag-target verification.
            table.state.manifest_source = ManifestSource::View;
        }
        if let Some(indices) = prefetched_indices {
            table
                .state
                .store_loaded_index_metadata(indices, pre_open_index_cache_epoch);
        }
        Ok(table)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZero;

    use arrow_array::record_batch;
    use lance_core::cache::LanceCache;
    use lance_core::datatypes::Schema;
    use lance_file::{version::ConcreteFileVersion, versions::v2_1::Writer};
    use lance_table::format::{DataFile, DataStorageFormat, Fragment, IndexMetadata};
    use lance_table::io::commit::{ManifestNamingScheme, write_manifest_file_to_path};
    use lance_table::transaction::{Operation, Transaction};
    use prost_types::Any;
    use uuid::Uuid;

    use crate::caches::{IndexMetadataKey, ManifestTransactionKey};
    use crate::paths::DATA_DIR;
    use crate::{CommitBuilder, InsertBuilder, WriteMode, WriteParams};

    use lance_derive::async_trait;
    use lance_io::storage::providers::memory::MemoryStoreProvider;
    use lance_io::storage::{
        CommitHandlerType, StorageOptionsProvider, StorageProvider, StorageRegistry,
    };
    use lance_table::io::commit::UnsafeCommitHandler;

    use super::*;
    use lance_namespace::models::DescribeTableResponse;
    use std::sync::Mutex;

    #[tokio::test]
    async fn opens_and_checks_out_table_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let builder = TableBuilder::from_uri(uri);
        let (store, base, _) = builder.clone().build_storage().await.unwrap();

        let batch = record_batch!(("id", Int32, [10, 20])).unwrap();
        let schema = Schema::try_from(batch.schema().as_ref()).unwrap();
        let file_version = ConcreteFileVersion::V2_1;
        let file_name = "part.lance";
        let file = store
            .create(&base.clone().join(DATA_DIR).join(file_name))
            .await
            .unwrap();
        let mut writer = Writer::try_new(file, schema.clone(), Default::default()).unwrap();
        writer.write_batch(&batch).await.unwrap();
        let summary = writer.finish().await.unwrap();
        let data_file = DataFile::new(
            file_name,
            schema.field_ids(),
            vec![0],
            file_version,
            NonZero::new(summary.size_bytes),
            None,
        );
        let fragment = Fragment {
            files: vec![data_file],
            physical_rows: Some(summary.num_rows as usize),
            ..Fragment::new(0)
        };
        let mut first = Manifest::new(
            schema,
            Arc::new(vec![fragment]),
            DataStorageFormat::new(file_version),
            HashMap::new(),
        );
        let naming = ManifestNamingScheme::V2;
        write_manifest_file_to_path(
            &store,
            &mut first,
            None,
            &naming.manifest_path(&base, 1),
            None,
        )
        .await
        .unwrap();

        let second_file = "other.lance";
        store
            .copy(
                &base.clone().join(DATA_DIR).join(file_name),
                &base.clone().join(DATA_DIR).join(second_file),
            )
            .await
            .unwrap();
        let mut second_fragment = first.fragments[0].clone();
        second_fragment.id = 1;
        second_fragment.files[0].path = second_file.into();
        let transaction = Transaction::new(
            1,
            Operation::Append {
                fragments: vec![second_fragment.clone()],
            },
            None,
        );
        let mut second = Manifest::new_from_previous(
            &first,
            first.schema.clone(),
            Arc::new(vec![first.fragments[0].clone(), second_fragment]),
        );
        second.timestamp_nanos = 2_000_000_000;
        let index = IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "opaque_index".into(),
            fields: vec![0],
            covering_fields: vec![],
            dataset_version: 2,
            fragment_bitmap: None,
            index_details: Some(Arc::new(Any {
                type_url: "type.googleapis.com/example.OpaqueIndex".into(),
                value: vec![1, 2, 3],
            })),
            index_version: 1,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: HashMap::new(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
            column_group_id: None,
            content_digest: None,
        };
        write_manifest_file_to_path(
            &store,
            &mut second,
            Some(vec![index.clone()]),
            &naming.manifest_path(&base, 2),
            Some((&transaction).try_into().unwrap()),
        )
        .await
        .unwrap();

        let mut table = builder.with_version(1).load().await.unwrap();
        assert_eq!(table.version_id(), 1);
        assert_eq!(table.schema().fields[0].name, "id");
        assert_eq!(table.count_fragments(), 1);
        assert_eq!(table.fragments()[0].files[0].path, file_name);
        assert_eq!(table.fragments()[0].physical_rows, Some(2));
        assert!(table.fragment_bitmap().contains(0));
        assert_eq!(table.latest_version_id().await.unwrap(), 2);
        let versions = table.versions().await.unwrap();
        assert_eq!(
            versions
                .iter()
                .map(|version| version.version)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert!(
            versions
                .iter()
                .all(|version| version.manifest_size.is_some())
        );

        let session = table.session();
        let metadata_cache = session.metadata_cache().for_dataset(uri);
        let store = table.storage(None).await.unwrap();
        let location = table
            .state
            .commit_handler
            .resolve_version_location(&table.state.base, 2, &store)
            .await
            .unwrap();
        let transaction_key = ManifestTransactionKey::new(&store, &location).unwrap();
        let record = table.read_version_transaction(2).await.unwrap();
        assert_eq!(record.timestamp.timestamp(), 2);
        assert_eq!(record.transaction, Some(transaction.clone()));
        assert!(
            metadata_cache
                .get_with_key(&transaction_key)
                .await
                .is_none()
        );

        table.checkout_latest().await.unwrap();
        assert_eq!(table.manifest().version, 2);
        assert_eq!(table.count_fragments(), 2);
        assert!(table.fragment_bitmap().contains(1));
        assert_eq!(
            table.read_transaction().await.unwrap(),
            Some(transaction.clone())
        );
        assert_eq!(
            table.get_transactions(2).await.unwrap(),
            [Some(transaction), None]
        );
        let index_key = IndexMetadataKey {
            version: 2,
            store_identity: &store.store_prefix,
            e_tag: table.manifest_location().e_tag.as_deref(),
        };
        let cached_indices = session
            .index_cache()
            .with_key_prefix(uri)
            .get_with_key(&index_key)
            .await
            .unwrap();
        assert_eq!(cached_indices.as_slice(), [index]);
    }

    #[derive(Debug)]
    struct TestStorageOptionsProvider;

    #[derive(Debug)]
    struct TestNamespace;

    #[async_trait]
    impl LanceNamespace for TestNamespace {
        fn namespace_id(&self) -> String {
            "test-namespace".to_string()
        }
    }

    #[async_trait]
    impl StorageOptionsProvider for TestStorageOptionsProvider {
        async fn fetch_storage_options(&self) -> Result<Option<HashMap<String, String>>> {
            Ok(None)
        }

        fn provider_id(&self) -> String {
            "test-storage-options-provider".to_string()
        }
    }

    #[test]
    fn test_storage_options_override_wins_and_preserves_provider() {
        let caller_options = HashMap::from([
            ("endpoint".to_string(), "caller".to_string()),
            ("caller-only".to_string(), "caller-value".to_string()),
        ]);
        let provider: Arc<dyn StorageOptionsProvider> = Arc::new(TestStorageOptionsProvider);
        let options = StorageParams {
            storage_options_accessor: Some(Arc::new(
                StorageOptionsAccessor::with_initial_and_provider(caller_options, provider),
            )),
            ..Default::default()
        };
        let mut builder = TableBuilder::from_uri("memory://table").with_store_params(options);
        builder.storage_options_override = Some(HashMap::from([
            ("endpoint".to_string(), "namespace".to_string()),
            ("namespace-only".to_string(), "namespace-value".to_string()),
        ]));

        builder.apply_storage_options_override();

        let merged = builder.options.storage_options().unwrap();
        assert_eq!(merged.get("endpoint").unwrap(), "namespace");
        assert_eq!(merged.get("caller-only").unwrap(), "caller-value");
        assert_eq!(merged.get("namespace-only").unwrap(), "namespace-value");
        assert_eq!(
            builder
                .options
                .get_accessor()
                .unwrap()
                .provider()
                .unwrap()
                .provider_id(),
            "test-storage-options-provider"
        );
        assert!(builder.storage_options_override.is_none());
    }

    #[tokio::test]
    async fn test_list_manifest_locations_rejects_external_and_custom_commit_handlers() {
        let mut namespace_builder = TableBuilder::from_uri("memory://namespace-table");
        namespace_builder.namespace_managed =
            Some((Arc::new(TestNamespace), vec!["namespace-table".to_string()]));

        let builders = [
            TableBuilder::from_uri("memory://custom-handler-table")
                .with_commit_handler(Arc::new(UnsafeCommitHandler)),
            TableBuilder::from_uri("s3+ddb://bucket/table.lance?ddbTableName=manifest-table"),
            namespace_builder,
        ];

        for builder in builders {
            let err = builder.list_manifest_locations().await.unwrap_err();
            assert!(matches!(err, Error::NotSupported { .. }));
            assert!(
                err.to_string()
                    .contains("does not support external or custom commit handlers")
            );
        }
    }

    #[derive(Debug)]
    struct CommitPolicyMemoryProvider(Option<CommitHandlerType>);

    #[async_trait]
    impl StorageProvider for CommitPolicyMemoryProvider {
        async fn new_backend(
            &self,
            uri: url::Url,
            params: &StorageParams,
        ) -> Result<lance_io::storage::BackendConfig> {
            MemoryStoreProvider.new_backend(uri, params).await
        }

        fn commit_handler(&self) -> Option<CommitHandlerType> {
            self.0
        }
    }

    #[rstest::rstest]
    #[case::custom_scheme("custom", Some(CommitHandlerType::Unsafe), "UnsafeCommitHandler")]
    #[case::file_replacement(
        "file-object-store",
        Some(CommitHandlerType::Unsafe),
        "UnsafeCommitHandler"
    )]
    #[case::cos_replacement("cos", None, "ConditionalPutCommitHandler")]
    #[tokio::test]
    async fn test_registered_provider_commit_policy(
        #[case] scheme: &str,
        #[case] policy: Option<CommitHandlerType>,
        #[case] expected_handler: &str,
    ) {
        let registry = Arc::new(StorageRegistry::default());
        registry.insert(scheme, Arc::new(CommitPolicyMemoryProvider(policy)));
        let session = Arc::new(TableSession::with_caches(
            LanceCache::no_cache(),
            LanceCache::no_cache(),
            registry,
        ));
        let uri = format!("{scheme}://bucket/table");
        let mut params = WriteParams {
            session: Some(session.clone()),
            ..Default::default()
        };
        let batch = record_batch!(("id", Int32, [1])).unwrap();
        let created = InsertBuilder::new(uri.as_str())
            .with_params(&params)
            .execute(vec![batch.clone()])
            .await
            .unwrap();
        assert_eq!(format!("{:?}", created.commit_handler()), expected_handler);

        let builder = TableBuilder::from_uri(&uri).with_session(session.clone());
        let reopened = builder.clone().load().await.unwrap();
        assert_eq!(format!("{:?}", reopened.commit_handler()), expected_handler);
        assert_eq!(reopened.version_id(), 1);

        let explicit: Arc<dyn CommitHandler> = Arc::new(UnsafeCommitHandler);
        let table = builder
            .clone()
            .with_commit_handler(explicit.clone())
            .load()
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&table.commit_handler(), &explicit));

        params.mode = WriteMode::Append;
        let append = InsertBuilder::new(reopened)
            .with_params(&params)
            .execute_uncommitted(vec![batch])
            .await
            .unwrap();
        let committed = CommitBuilder::new(uri.as_str())
            .with_session(session)
            .execute(append)
            .await
            .unwrap();
        assert_eq!(
            format!("{:?}", committed.commit_handler()),
            expected_handler
        );
        let latest = builder.load().await.unwrap();
        assert_eq!(latest.version_id(), 2);
        assert_eq!(latest.count_fragments(), 2);
    }

    /// Mock namespace that records the describe request and vends storage
    /// options only when explicitly asked -- the behavior of a fail-closed
    /// server.
    #[derive(Debug, Default)]
    struct FailClosedNamespace {
        seen: Mutex<Option<DescribeTableRequest>>,
    }

    #[async_trait]
    impl LanceNamespace for FailClosedNamespace {
        fn namespace_id(&self) -> String {
            "fail-closed-mock".to_string()
        }

        async fn describe_table(
            &self,
            request: DescribeTableRequest,
        ) -> lance_namespace::Result<DescribeTableResponse> {
            let vend = request.vend_credentials == Some(true);
            *self.seen.lock().unwrap() = Some(request);
            Ok(DescribeTableResponse {
                location: Some("memory://ns-table".to_string()),
                storage_options: vend
                    .then(|| HashMap::from([("vended".to_string(), "true".to_string())])),
                ..Default::default()
            })
        }
    }

    /// The initial namespace describe must opt into credential vending
    /// explicitly: a fail-closed server returns no storage options for an
    /// unset flag, and the refresh provider is only installed when this first
    /// response already carries them (ENT-2008).
    #[tokio::test]
    async fn test_from_namespace_requests_vended_credentials() {
        let namespace = Arc::new(FailClosedNamespace::default());
        let builder = TableBuilder::from_namespace(namespace.clone(), vec!["t".to_string()])
            .await
            .unwrap();

        let seen = namespace.seen.lock().unwrap().take().unwrap();
        assert_eq!(seen.vend_credentials, Some(true));
        assert_eq!(seen.id, Some(vec!["t".to_string()]));
        // The vended options made it onto the builder, so the refresh
        // provider path (installed only when the first response carries
        // options) is reachable.
        assert_eq!(
            builder
                .storage_options_override
                .as_ref()
                .and_then(|o| o.get("vended"))
                .map(String::as_str),
            Some("true")
        );
    }
}
