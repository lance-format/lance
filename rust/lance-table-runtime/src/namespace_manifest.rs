// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_derive::async_trait;
use lance_io::storage::Path;
use lance_io::storage::{
    EXPIRES_AT_MILLIS_KEY, REFRESH_OFFSET_MILLIS_KEY, STORAGE_CACHE_PRUNE_THRESHOLD_OPTION,
    Storage, StorageParams, StorageRegistry, parse_base_scoped_key, uri_to_url,
};
use lance_namespace::LanceNamespace;
use lance_namespace::models::{
    CreateTableVersionRequest, DescribeTableRequest, DescribeTableVersionRequest,
    ListTableTagsRequest, ListTableVersionsRequest, TableVersion,
};
use lance_table::io::commit::external_manifest::ExternalManifestStore;
use lance_table::io::commit::{
    ManifestLocation, ManifestNamingScheme, RegisteredManifest, RegisteredManifestPages,
    VersionTagResolver, VersionTags, VersionTimestamps,
};
use lance_table::io::manifest::{read_manifest, read_manifest_with_size};
use url::{Position, Url};

use lance_namespace::error::NamespaceError;

use crate::branch_location::BranchLocation;
use crate::refs::MAIN_BRANCH;

/// Whether `e` says the requested chain (table or branch) does not exist, as
/// opposed to a failure talking to the namespace.
fn is_chain_not_found(e: &lance_core::Error) -> bool {
    if let lance_core::Error::Namespace { source, .. } = e
        && let Some(ns_err) = source.downcast_ref::<NamespaceError>()
    {
        return matches!(
            ns_err,
            NamespaceError::TableNotFound { .. } | NamespaceError::TableBranchNotFound { .. }
        );
    }
    false
}

/// Whether `e` says the requested table version has no namespace record.
fn is_version_not_found(e: &lance_core::Error) -> bool {
    if let lance_core::Error::Namespace { source, .. } = e
        && let Some(ns_err) = source.downcast_ref::<NamespaceError>()
    {
        return matches!(ns_err, NamespaceError::TableVersionNotFound { .. });
    }
    false
}

/// Whether a namespace `TableVersion.version` (`i64`) encodes a detached
/// manifest version (bit 63 set in `u64`, excluding `STAGED_VERSION = u64::MAX`,
/// which maps to `-1` in `i64`).
fn is_detached_table_version(version: i64) -> bool {
    let raw = version as u64;
    lance_table::format::is_detached_version(raw) && raw != lance_table::format::STAGED_VERSION
}

#[derive(Debug)]
pub struct LanceNamespaceExternalManifestStore {
    namespace_client: Arc<dyn LanceNamespace>,
    table_id: Vec<String>,
    /// Object-store path of the table root (the main branch). The base path the
    /// trait methods receive is resolved against this to derive which branch a
    /// request targets, so a single store serves every branch of the table.
    table_root: Path,
    caller_option_keys: HashSet<String>,
}

impl LanceNamespaceExternalManifestStore {
    pub fn new(
        namespace_client: Arc<dyn LanceNamespace>,
        table_id: Vec<String>,
        table_root: Path,
    ) -> Self {
        Self {
            namespace_client,
            table_id,
            table_root,
            caller_option_keys: HashSet::new(),
        }
    }

    /// Build a store for the table rooted at `table_uri`, resolving the root
    /// path from the uri without initializing an object store.
    pub fn for_table_uri(
        namespace_client: Arc<dyn LanceNamespace>,
        table_id: Vec<String>,
        table_uri: &str,
    ) -> Result<Self> {
        let table_root = lance_io::storage::Storage::extract_path_from_uri(
            Arc::new(lance_io::storage::StorageRegistry::default()),
            table_uri,
        )?;
        Ok(Self::new(namespace_client, table_id, table_root))
    }

    /// Record keys supplied only by the caller before merging namespace options.
    /// Timestamp reads can then preserve them while checking for a moved table.
    ///
    /// ```
    /// # use lance_table_runtime::namespace_manifest::LanceNamespaceExternalManifestStore;
    /// # fn example(store: LanceNamespaceExternalManifestStore) {
    /// let store = store.with_caller_option_keys(["endpoint".to_owned()].into());
    /// # }
    /// ```
    #[doc(hidden)]
    pub fn with_caller_option_keys(mut self, keys: HashSet<String>) -> Self {
        self.caller_option_keys = keys;
        self
    }

    /// Derive the branch targeted by `base` (the table root for main, or a
    /// branch chain produced by `BranchLocation::find_branch`). The branch
    /// path layout is owned by [`BranchLocation`]; this store never parses or
    /// constructs it directly.
    fn branch_for_base(&self, base: &str) -> Result<Option<String>> {
        BranchLocation::branch_of(self.table_root.as_ref(), base)
    }

    async fn describe_version(&self, base_uri: &str, version: u64) -> Result<TableVersion> {
        let request = DescribeTableVersionRequest {
            id: Some(self.table_id.clone()),
            version: Some(version as i64),
            branch: self.branch_for_base(base_uri)?,
            ..Default::default()
        };

        let response = match self.namespace_client.describe_table_version(request).await {
            Ok(response) => response,
            // ExternalManifestCommitHandler reads Error::NotFound from `get`
            // as "no record" (version_exists, is_manifest_path_authoritative,
            // the resolve_version_location fallback). Other errors pass
            // through so an outage is not read as a missing record.
            Err(e) if is_chain_not_found(&e) || is_version_not_found(&e) => {
                return Err(lance_core::Error::not_found(e.to_string()));
            }
            Err(e) => return Err(e),
        };

        Ok(*response.version)
    }

    async fn latest_version(&self, base_uri: &str) -> Result<Option<TableVersion>> {
        let mut request = ListTableVersionsRequest {
            id: Some(self.table_id.clone()),
            descending: Some(true),
            limit: Some(1),
            branch: self.branch_for_base(base_uri)?,
            ..Default::default()
        };
        let mut seen = HashSet::new();
        loop {
            let is_first_page = request.page_token.is_none();
            let response = match self
                .namespace_client
                .list_table_versions(request.clone())
                .await
            {
                Ok(response) => response,
                // A chain that does not exist yet (e.g. probing a branch location
                // before the branch is created) has no latest version; the
                // ExternalManifestStore contract reports that as None, not an
                // error, so existence checks can treat it as a missing dataset.
                Err(e) if is_first_page && is_chain_not_found(&e) => return Ok(None),
                Err(e) => return Err(e),
            };
            for record in response.versions {
                if is_detached_table_version(record.version) {
                    continue;
                }
                if record.version <= 0 {
                    return Err(Error::invalid_input(format!(
                        "Expected positive version number for {base_uri}, got version {}",
                        record.version
                    )));
                }
                return Ok(Some(record));
            }
            let Some(next) = response.page_token.filter(|token| !token.is_empty()) else {
                return Ok(None);
            };
            if !seen.insert(next.clone()) {
                return Err(Error::invalid_input(format!(
                    "Version page did not advance while looking up latest version for {base_uri}"
                )));
            }
            request.page_token = Some(next);
            request.limit = Some(16);
        }
    }

    fn manifest_location(version: u64, record: TableVersion) -> Result<ManifestLocation> {
        let mut location = ManifestLocation::from_external_path(version, &record.manifest_path)?;
        // Staged paths still use the finalizer's live source observation.
        if location.path.extension() == Some("manifest")
            && let Some(size) = record.manifest_size
        {
            location.size = Some(u64::try_from(size).map_err(|_| {
                lance_core::Error::invalid_input(format!(
                    "Namespace returned negative manifest size {size} for version {version} at {}",
                    location.path
                ))
            })?);
        }
        Ok(location)
    }

    async fn check_table_location(
        &self,
        table_uri: &str,
        storage: &Storage,
        registry: &StorageRegistry,
        store_params: Option<&StorageParams>,
        caller_keys: Option<&HashSet<String>>,
    ) -> Result<()> {
        let table = self
            .namespace_client
            .describe_table(DescribeTableRequest {
                id: Some(self.table_id.clone()),
                vend_credentials: Some(true),
                ..Default::default()
            })
            .await?;
        let location = table.location.ok_or_else(|| {
            Error::invalid_input(format!(
                "Namespace returned no location for table {:?}",
                self.table_id
            ))
        })?;
        let url = uri_to_url(&location)?;
        let provider = registry.get_provider(url.scheme()).ok_or_else(|| {
            Error::invalid_input(format!(
                "Cannot verify namespace table location for scheme {}",
                url.scheme()
            ))
        })?;
        let opened_options = store_params.and_then(StorageParams::storage_options);
        let mut storage_options = table.storage_options;
        if let (Some(keys), Some(opened)) = (caller_keys, opened_options) {
            for (key, value) in opened {
                if keys.contains(key) || is_client_tuning(key, storage) {
                    storage_options
                        .get_or_insert_with(HashMap::new)
                        .entry(key.clone())
                        .or_insert_with(|| value.clone());
                }
            }
        }
        let current = storage_options.as_ref();
        let empty = HashMap::new();
        if retention_location(&url) != retention_location(&uri_to_url(table_uri)?)
            || provider.extract_path(&url)? != self.table_root
            || !retention_options_match(
                url.scheme(),
                opened_options.unwrap_or(&empty),
                current.unwrap_or(&empty),
            )
            || provider.calculate_storage_prefix(&url, current)? != storage.store_prefix
        {
            return Err(Error::invalid_input(format!(
                "Namespace table {:?} no longer refers to the opened location",
                self.table_id
            )));
        }
        Ok(())
    }

    async fn registered_manifest(
        &self,
        base: &Path,
        branch: Option<&str>,
        store: &Storage,
        record: TableVersion,
    ) -> Result<(ManifestLocation, lance_table::format::Manifest)> {
        let version = record.version as u64;
        let mut location = Self::manifest_location(version, record)?;
        // Outside the table root the path alone cannot tie this object to the
        // opened table. Confirm it against the branch's exact registration.
        if !location.path.prefix_matches(&self.table_root) {
            let exact = self.describe_version(base.as_ref(), version).await?;
            if exact.version as u64 != version
                || Path::parse(&exact.manifest_path)? != location.path
            {
                return Err(Error::invalid_input(format!(
                    "Listed manifest {} does not match version {version} for {base}",
                    location.path
                )));
            }
        }
        if location.path.extension() != Some("manifest") {
            return Err(Error::invalid_input(format!(
                "Expected a committed manifest for version {version} on {base}, got {}",
                location.path
            )));
        }
        // History is read-only. Never run the staged-manifest finalizer. Only a
        // canonical key can move to its counterpart during a naming migration.
        let (manifest, size) =
            match read_manifest_with_size(store, &location.path, location.size).await {
                Err(e) if e.is_not_found() => {
                    let alternate = match location.naming_scheme {
                        ManifestNamingScheme::V1 => ManifestNamingScheme::V2,
                        ManifestNamingScheme::V2 => ManifestNamingScheme::V1,
                    };
                    if location.path != location.naming_scheme.manifest_path(base, version) {
                        return Err(e);
                    }
                    location.path = alternate.manifest_path(base, version);
                    read_manifest_with_size(store, &location.path, location.size).await?
                }
                result => result?,
            };
        if manifest.version != version
            || manifest.branch.as_deref() != branch
            || location.size.is_some_and(|expected| expected != size)
        {
            return Err(Error::invalid_input(format!(
                "Expected version {version} on branch {branch:?} with size {:?} at {}, found version {} on branch {:?} with size {size}",
                location.size, location.path, manifest.version, manifest.branch
            )));
        }
        location.size = Some(size);
        Ok((location, manifest))
    }

    async fn tagged_manifest(
        &self,
        root: &BranchLocation,
        branch: Option<&str>,
        version: i64,
        catalog_tag: bool,
        store: &Storage,
    ) -> Result<Option<ManifestLocation>> {
        if matches!(version, -1 | 0) {
            return Err(Error::invalid_input(format!(
                "Namespace tag has an invalid zero or negative version {version}"
            )));
        }
        if let Some(branch) = branch {
            crate::refs::check_valid_branch(branch)?;
        }
        let base = root.find_branch(branch)?;
        let record = match self
            .describe_version(base.path.as_ref(), version as u64)
            .await
        {
            Ok(record) => record,
            // A storage tag can predate onboarding. A detached ID corroborated
            // by storage can likewise exist only in the native version directory.
            Err(Error::NotFound { .. }) if !catalog_tag || version < -1 => return Ok(None),
            Err(error) => return Err(error),
        };
        if record.version != version {
            return Err(Error::invalid_input(format!(
                "Namespace returned version {} for tagged version {version}",
                record.version
            )));
        }
        let mut location = Self::manifest_location(version as u64, record)?;
        let meta = store.stat(&location.path).await?;
        if let Some(size) = location.size
            && size != meta.size
        {
            return Err(Error::invalid_input(format!(
                "Catalog manifest {} has size {size}, storage reports {}",
                location.path, meta.size
            )));
        }
        location.size = Some(meta.size);
        location.last_modified = Some(meta.last_modified);
        // Noncanonical files are not identified by the storage layout. Check the
        // selected snapshot before any branch can start deleting files.
        if location.path != ManifestNamingScheme::V1.manifest_path(&base.path, location.version)
            && location.path != ManifestNamingScheme::V2.manifest_path(&base.path, location.version)
        {
            let manifest = read_manifest(store, &location.path, location.size).await?;
            if manifest.version != location.version || manifest.branch != base.branch {
                return Err(Error::invalid_input(format!(
                    "Catalog tag expected {:?} version {version} at {}, found {:?} version {}",
                    base.branch, location.path, manifest.branch, manifest.version
                )));
            }
        }
        Ok(Some(location))
    }
}

// Branch paths may lose a trailing slash. Preserve the escaped path otherwise:
// OpenDAL can use it verbatim as the root, so decoding can conflate two stores.
fn retention_location(url: &Url) -> (&str, &str, &str) {
    (
        &url[..Position::BeforePath],
        url.path().strip_suffix('/').unwrap_or(url.path()),
        &url[Position::AfterPath..],
    )
}

// Explicit handlers can receive an already merged map from a binding. Without
// provenance, only restore tuning that cannot select a different store. In
// particular, a missing endpoint, proxy or provider option may be a withdrawal.
fn is_client_tuning(key: &str, store: &Storage) -> bool {
    let key = key.to_ascii_lowercase();
    if matches!(
        key.as_str(),
        "local_fsync" | "local_writer_thread" | "local_tag_external_coordination"
    ) {
        return store.is_local();
    }
    matches!(
        key.as_str(),
        "scheduler_error_mode"
            | "download_retry_count"
            | "client_max_retries"
            | "client_retry_timeout"
            | "client_backoff_init_ms"
            | "client_backoff_max_ms"
            | "client_backoff_base"
            | STORAGE_CACHE_PRUNE_THRESHOLD_OPTION
            | REFRESH_OFFSET_MILLIS_KEY
            | "block_size"
            | "default_content_type"
            | "user_agent"
            | "connect_timeout"
            | "read_timeout"
            | "timeout"
            | "pool_idle_timeout"
            | "pool_max_idle_per_host"
            | "http1_only"
            | "http2_only"
            | "http2_keep_alive_interval"
            | "http2_keep_alive_timeout"
            | "http2_keep_alive_while_idle"
            | "http2_max_frame_size"
    )
}

// The URI and store prefix omit provider-specific routing options. Before
// deletion, require an exact match for the primary store except for credentials
// that the namespace can rotate. Merging options would hide withdrawals.
fn retention_options_match(
    scheme: &str,
    opened: &HashMap<String, String>,
    current: &HashMap<String, String>,
) -> bool {
    let credentials: &[&str] = match scheme {
        "s3" | "s3+ddb" => &[
            "aws_access_key_id",
            "aws_secret_access_key",
            "aws_session_token",
        ],
        "az" | "abfss" => &[
            "azure_storage_sas_token",
            "azure_storage_account_key",
            "account_key",
        ],
        "gs" => &["google_storage_token"],
        "hf" => &["hf_token"],
        "oss" => &[
            "oss_access_key_id",
            "oss_secret_access_key",
            "oss_security_token",
        ],
        "cos" | "cosn" => &["cos_secret_id", "cos_secret_key", "cos_security_token"],
        "tos" => &[
            "tos_access_key_id",
            "tos_secret_access_key",
            "tos_security_token",
        ],
        _ => &[],
    };
    opened.keys().chain(current.keys()).all(|key| {
        opened.get(key) == current.get(key)
            || parse_base_scoped_key(key).is_some()
            || key == EXPIRES_AT_MILLIS_KEY
            || credentials.contains(&key.as_str())
    })
}

#[async_trait]
impl VersionTagResolver for LanceNamespaceExternalManifestStore {
    fn table_identity(&self) -> (String, &[String], &Path) {
        (
            self.namespace_client.namespace_id(),
            &self.table_id,
            &self.table_root,
        )
    }

    fn versions_derived_from_storage(&self) -> bool {
        self.namespace_client.versions_derived_from_storage()
    }

    fn registered_pages<'a>(
        &'a self,
        base: &'a Path,
        uri: &'a str,
        store: &'a Storage,
        registry: Arc<StorageRegistry>,
        params: Option<&'a StorageParams>,
    ) -> Option<RegisteredManifestPages<'a>> {
        if self.versions_derived_from_storage() {
            return None;
        }
        const PAGE_SIZE: usize = 16;
        let start = (None::<String>, None, HashSet::<String>::new());
        let pages = stream::try_unfold(Some(start), move |cursor| {
            let registry = registry.clone();
            async move {
                let Some((token, mut previous, mut skipped)) = cursor else {
                    return Ok::<_, Error>(None);
                };
                let branch = self.branch_for_base(base.as_ref())?;
                let request = ListTableVersionsRequest {
                    id: Some(self.table_id.clone()),
                    branch: branch.clone(),
                    descending: Some(true),
                    limit: Some(PAGE_SIZE as i32),
                    page_token: token.clone(),
                    ..Default::default()
                };
                let mut page = match self.namespace_client.list_table_versions(request).await {
                    Ok(page) => page,
                    // Match latest and numbered checkout for a physical branch
                    // that predates registration. Losing a live cursor is fatal.
                    Err(e) if token.is_none() && is_chain_not_found(&e) => Default::default(),
                    Err(e) => return Err(e),
                };
                // Validate the binding after each page, including the page
                // that supplies the selected version.
                let root = BranchLocation::root_uri(uri, branch.as_deref())?;
                self.check_table_location(
                    &root,
                    store,
                    &registry,
                    params,
                    Some(&self.caller_option_keys),
                )
                .await?;
                let next = page.page_token.filter(|t| !t.is_empty());
                if next.as_ref().is_some_and(|t| {
                    Some(t) == token.as_ref() || skipped.contains(t) || page.versions.is_empty()
                }) {
                    return Err(Error::invalid_input(format!(
                        "Version page did not advance for {base}"
                    )));
                }
                page.versions.retain(|record| {
                    !lance_table::format::is_detached_version(record.version as u64)
                });
                for record in &page.versions {
                    if record.version <= 0 || previous.is_some_and(|v| record.version >= v) {
                        return Err(Error::invalid_input(format!(
                            "Expected descending version history for {base}, got version {} after {previous:?}",
                            record.version
                        )));
                    }
                    previous = Some(record.version);
                }
                // Pages with no attached records cannot rely on version order for progress.
                if page.versions.is_empty() {
                    skipped.extend(token);
                } else {
                    skipped.clear();
                }
                let continuation = next.map(|token| (Some(token), previous, skipped));
                let reads = stream::iter(page.versions).map(move |record| {
                    let branch = branch.clone();
                    let version = record.version as u64;
                    let read: RegisteredManifest<'a> = Box::pin(async move {
                        self.registered_manifest(base, branch.as_deref(), store, record)
                            .await
                    });
                    Ok::<_, Error>((version, read))
                });
                Ok(Some((reads.boxed(), continuation)))
            }
        });
        Some(pages.boxed())
    }

    fn registered_timestamps<'a>(
        &'a self,
        base: &'a Path,
        uri: &'a str,
        store: &'a Storage,
        registry: Arc<StorageRegistry>,
        params: Option<&'a StorageParams>,
    ) -> Option<VersionTimestamps<'a>> {
        let pages = self.registered_pages(base, uri, store, registry, params)?;
        // Prefetch timestamps within one catalog page. A match must not
        // request the continuation or surface an error from a later page.
        Some(
            pages
                .map_ok(move |page| {
                    page.map(|entry| async move {
                        let (version, read) = entry?;
                        Ok((
                            version,
                            read.await.map(|(_, manifest)| manifest.timestamp()),
                        ))
                    })
                    .buffered(store.io_parallelism().min(16))
                })
                .try_flatten()
                .boxed(),
        )
    }

    async fn resolve_version_tags(
        &self,
        table_uri: &str,
        storage: &Storage,
        registry: &StorageRegistry,
        store_params: Option<&StorageParams>,
        tags: &mut VersionTags,
    ) -> Result<Vec<(String, ManifestLocation)>> {
        self.check_table_location(table_uri, storage, registry, store_params, None)
            .await?;

        // A storage tag may predate catalog registration. Only a catalog pin
        // requires a corresponding version record.
        let mut targets = HashMap::new();
        for (branch, versions) in tags.iter() {
            targets.extend(versions.keys().map(|&v| ((branch.clone(), v), false)));
        }
        let mut page_token = None;
        let mut seen = HashSet::new();
        loop {
            let page = self
                .namespace_client
                .list_table_tags(ListTableTagsRequest {
                    id: Some(self.table_id.clone()),
                    page_token,
                    ..Default::default()
                })
                .await
                .map_err(|err| {
                    let context = || {
                        format!(
                            "list_table_tags (listTableTags in Java) failed for table {:?}: {err}",
                            self.table_id
                        )
                    };
                    match err {
                        Error::NotSupported { .. } => Error::not_supported(context()),
                        Error::IO { .. } => Error::io(context()),
                        // Keep typed namespace errors available for downcasting.
                        other => other,
                    }
                })?;
            for (name, tag) in page.tags {
                let branch = tag.branch.unwrap_or_else(|| MAIN_BRANCH.into());
                let version = tag.version as u64;
                let names = tags
                    .entry(branch.clone())
                    .or_default()
                    .entry(version)
                    .or_default();
                if tag.version < -1 && !names.contains(&name) {
                    return Err(Error::invalid_input(format!(
                        "Namespace tag {name:?} has an unverified negative version {}",
                        tag.version
                    )));
                }
                names.insert(name);
                targets.insert((branch, version), true);
            }
            let Some(next) = page.page_token.filter(|token| !token.is_empty()) else {
                break;
            };
            if !seen.insert(next.clone()) {
                return Err(Error::invalid_input(format!(
                    "Namespace repeated a page token while listing retention tags for table {:?}",
                    self.table_id
                )));
            }
            page_token = Some(next);
        }
        let root = BranchLocation {
            path: self.table_root.clone(),
            uri: table_uri.into(),
            branch: None,
        };
        stream::iter(targets)
            .map(|((branch, version), in_catalog)| {
                let root = &root;
                async move {
                    let name = (branch != MAIN_BRANCH).then_some(branch.as_str());
                    let manifest = self
                        .tagged_manifest(root, name, version as i64, in_catalog, storage)
                        .await?;
                    Ok(manifest.map(|location| (branch, location)))
                }
            })
            .buffer_unordered(storage.io_parallelism())
            .try_filter_map(|manifest| std::future::ready(Ok(manifest)))
            .try_collect()
            .await
    }
}

#[async_trait]
impl ExternalManifestStore for LanceNamespaceExternalManifestStore {
    fn version_tag_resolver(&self) -> Option<&dyn VersionTagResolver> {
        Some(self)
    }

    async fn get(&self, base_uri: &str, version: u64) -> Result<String> {
        Ok(self
            .describe_version(base_uri, version)
            .await?
            .manifest_path)
    }

    async fn get_manifest_location(
        &self,
        base_uri: &str,
        version: u64,
    ) -> Result<ManifestLocation> {
        Self::manifest_location(version, self.describe_version(base_uri, version).await?)
    }

    async fn get_latest_version(&self, base_uri: &str) -> Result<Option<(u64, String)>> {
        Ok(self
            .latest_version(base_uri)
            .await?
            .map(|v| (v.version as u64, v.manifest_path)))
    }

    async fn get_latest_manifest_location(
        &self,
        base_uri: &str,
    ) -> Result<Option<ManifestLocation>> {
        self.latest_version(base_uri)
            .await?
            .map(|v| Self::manifest_location(v.version as u64, v))
            .transpose()
    }

    async fn list_versions(
        &self,
        base_uri: &str,
        since: Option<u64>,
    ) -> Result<Option<Vec<ManifestLocation>>> {
        // Full inventory must still see physical files for storage maintenance.
        // Timestamp lookup uses a separate, read-only catalog cursor.
        let Some(since) = since else {
            return Ok(None);
        };
        let mut request = ListTableVersionsRequest {
            id: Some(self.table_id.clone()),
            branch: self.branch_for_base(base_uri)?,
            descending: Some(true),
            // An up-to-date V2 writer needs only the head.
            limit: Some(1),
            ..Default::default()
        };
        let mut seen = HashSet::new();
        let mut locations = Vec::new();
        let mut previous = None;
        loop {
            let page = self
                .namespace_client
                .list_table_versions(request.clone())
                .await?;
            for record in page.versions {
                if is_detached_table_version(record.version) {
                    continue;
                }
                if record.version <= 0 || previous.is_some_and(|p| record.version >= p) {
                    return Err(Error::invalid_input(format!(
                        "Expected descending version history for {base_uri}, got version {} after {previous:?}",
                        record.version
                    )));
                }
                let version = record.version as u64;
                if previous.is_none() && version < since {
                    return Err(Error::invalid_input(format!(
                        "Managed head {version} for {base_uri} is behind version {since}"
                    )));
                }
                let head = previous.is_none();
                previous = Some(record.version);
                if !head && version <= since {
                    continue;
                }
                let location = Self::manifest_location(version, record)?;
                if !location.path.prefix_matches(&self.table_root)
                    || location.path.extension() != Some("manifest")
                {
                    return Err(Error::invalid_input(format!(
                        "Expected a committed manifest under {} for version {version}, got {}",
                        self.table_root, location.path
                    )));
                }
                if version > since {
                    locations.push(location);
                }
            }
            if previous.is_some_and(|v| v as u64 <= since.saturating_add(1)) {
                break;
            }
            let Some(next) = page.page_token.filter(|token| !token.is_empty()) else {
                break;
            };
            if !seen.insert(next.clone()) {
                return Err(Error::invalid_input(format!(
                    "Repeated version page token for {base_uri}"
                )));
            }
            request.page_token = Some(next);
            // Directory namespaces restart the listing on each page. Request
            // the remaining window at once, honoring any server-side cap.
            if let Some(last) = previous {
                request.limit = Some(i32::try_from(last as u64 - since - 1).unwrap_or(i32::MAX));
            } else {
                request.limit = Some(16);
            }
        }
        if previous.is_none() {
            return Err(Error::invalid_input(format!(
                "No registered versions for {base_uri} while checking commits since version {since}"
            )));
        }
        Ok(Some(locations))
    }

    /// Put the manifest to the namespace store.
    async fn put(
        &self,
        base_path: &Path,
        version: u64,
        staging_path: &Path,
        size: u64,
        e_tag: Option<String>,
        _storage: &Storage,
        naming_scheme: ManifestNamingScheme,
    ) -> Result<ManifestLocation> {
        // create_table_version reads staging manifest and writes to final location
        let naming_scheme_str = match naming_scheme {
            ManifestNamingScheme::V1 => "V1",
            ManifestNamingScheme::V2 => "V2",
        };

        let request = CreateTableVersionRequest {
            id: Some(self.table_id.clone()),
            version: version as i64,
            manifest_path: staging_path.to_string(),
            manifest_size: Some(size as i64),
            e_tag: e_tag.clone(),
            naming_scheme: Some(naming_scheme_str.to_string()),
            branch: self.branch_for_base(base_path.as_ref())?,
            ..Default::default()
        };

        let response = self.namespace_client.create_table_version(request).await?;

        // Get version info from response
        let version_info = response.version.ok_or_else(|| {
            lance_core::Error::internal(
                "create_table_version response missing version info".to_string(),
            )
        })?;

        // Detached versions preserve their bit pattern through the signed wire type.
        if version_info.version as u64 != version {
            return Err(Error::invalid_input(format!(
                "Namespace returned version {} instead of requested version {version} for table {:?}",
                version_info.version, self.table_id
            )));
        }
        let path = Path::parse(&version_info.manifest_path).map_err(|e| {
            Error::invalid_input(format!(
                "Invalid manifest path '{}': {}",
                version_info.manifest_path, e
            ))
        })?;
        if path.filename().is_none() {
            return Err(Error::invalid_input(format!(
                "Invalid manifest path '{}' for version {version}: expected a filename",
                version_info.manifest_path
            )));
        }
        let size = version_info
            .manifest_size
            .map(|size| {
                u64::try_from(size).map_err(|_| {
                    Error::invalid_input(format!(
                        "Namespace returned negative manifest size {size} for version {version} at {path}"
                    ))
                })
            })
            .transpose()?;

        Ok(ManifestLocation {
            version,
            path,
            size,
            naming_scheme,
            e_tag: version_info.e_tag,
            identity: None,
            // The namespace response carries no object write time.
            last_modified: None,
        })
    }

    async fn put_if_not_exists(
        &self,
        _base_uri: &str,
        _version: u64,
        _path: &str,
        _size: u64,
        _e_tag: Option<String>,
    ) -> Result<()> {
        Err(lance_core::Error::not_supported_source(
            "put_if_not_exists is not supported for namespace-backed stores".into(),
        ))
    }

    async fn put_if_exists(
        &self,
        _base_uri: &str,
        _version: u64,
        _path: &str,
        _size: u64,
        _e_tag: Option<String>,
    ) -> Result<()> {
        Err(lance_core::Error::not_supported_source(
            "put_if_exists is not supported for namespace-backed stores".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_namespace::models::{
        CreateTableVersionResponse, DescribeTableVersionResponse, ListTableVersionsResponse,
    };

    #[derive(Debug)]
    struct CreateVersionNamespace {
        requested_version: u64,
        record: TableVersion,
    }

    #[async_trait]
    impl LanceNamespace for CreateVersionNamespace {
        fn namespace_id(&self) -> String {
            "create-version".into()
        }

        async fn create_table_version(
            &self,
            request: CreateTableVersionRequest,
        ) -> Result<CreateTableVersionResponse> {
            assert_eq!(request.id, Some(vec!["t".to_string()]));
            assert_eq!(request.version as u64, self.requested_version);
            Ok(CreateTableVersionResponse {
                version: Some(Box::new(self.record.clone())),
                ..Default::default()
            })
        }
    }

    #[rstest::rstest]
    #[case::zero_version(
        1,
        0,
        "1.manifest",
        Some(128),
        ManifestNamingScheme::V1,
        Some("version 0")
    )]
    #[case::other_version(
        1,
        999,
        "1.manifest",
        Some(128),
        ManifestNamingScheme::V1,
        Some("version 999")
    )]
    #[case::unexpected_detached(1, -2, "1.manifest", Some(128), ManifestNamingScheme::V1, Some("version -2"))]
    #[case::empty_path(
        1,
        1,
        "",
        Some(128),
        ManifestNamingScheme::V1,
        Some("Invalid manifest path")
    )]
    #[case::root_path(
        1,
        1,
        "/",
        Some(128),
        ManifestNamingScheme::V1,
        Some("Invalid manifest path")
    )]
    #[case::negative_size(1, 1, "1.manifest", Some(-1), ManifestNamingScheme::V1, Some("negative manifest size -1"))]
    #[case::negative_staging_size(1, 1, "1.manifest-temp", Some(-1), ManifestNamingScheme::V1, Some("negative manifest size -1"))]
    #[case::unknown_size(1, 1, "1.manifest", None, ManifestNamingScheme::V1, None)]
    #[case::zero_size(1, 1, "1.manifest", Some(0), ManifestNamingScheme::V1, None)]
    #[case::v1(1, 1, "1.manifest", Some(128), ManifestNamingScheme::V1, None)]
    #[case::v2(
        1,
        1,
        "18446744073709551614.manifest",
        Some(128),
        ManifestNamingScheme::V2,
        None
    )]
    #[case::detached(u64::MAX - 1, -2, "d18446744073709551614.manifest", Some(i64::MAX), ManifestNamingScheme::V2, None)]
    #[tokio::test]
    async fn put_validates_namespace_response(
        #[case] version: u64,
        #[case] returned_version: i64,
        #[case] manifest_path: &str,
        #[case] manifest_size: Option<i64>,
        #[case] naming_scheme: ManifestNamingScheme,
        #[case] expected_error: Option<&str>,
    ) {
        let mut record = TableVersion::new(returned_version, manifest_path.into());
        record.manifest_size = manifest_size;
        record.e_tag = Some("committed-etag".into());
        let base = Path::from("data/t.lance");
        let store = LanceNamespaceExternalManifestStore::new(
            Arc::new(CreateVersionNamespace {
                requested_version: version,
                record,
            }),
            vec!["t".into()],
            base.clone(),
        );
        let result = store
            .put(
                &base,
                version,
                &base.child("staging.manifest-temp"),
                128,
                Some("staging-etag".into()),
                &Storage::memory(),
                naming_scheme,
            )
            .await;
        if let Some(message) = expected_error {
            let err = result.unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains(message), "{err}");
        } else {
            let location = result.unwrap();
            assert_eq!(location.version, version);
            assert_eq!(location.path, Path::parse(manifest_path).unwrap());
            assert_eq!(location.size, manifest_size.map(|size| size as u64));
            assert_eq!(location.naming_scheme, naming_scheme);
            assert_eq!(location.e_tag.as_deref(), Some("committed-etag"));
            assert!(location.identity.is_none());
            assert!(location.last_modified.is_none());
        }
    }

    #[rstest::rstest]
    #[case::s3("s3", "root", "aws_session_token")]
    #[case::s3_endpoint("s3", "aws_endpoint", "aws_secret_access_key")]
    #[case::s3_service("s3", "aws_endpoint_url_s3", "aws_access_key_id")]
    #[case::s3_profile("s3", "aws_profile", "aws_session_token")]
    #[case::s3_adapter("s3", "use_opendal", "aws_session_token")]
    #[case::s3_addressing("s3", "virtual_hosted_style_request", "aws_session_token")]
    #[case::azure("az", "root", "azure_storage_sas_token")]
    #[case::azure_account("az", "account_name", "account_key")]
    #[case::azure_endpoint("az", "endpoint", "azure_storage_account_key")]
    #[case::azure_emulator("az", "use_emulator", "account_key")]
    #[case::azure_fabric("az", "use_fabric_endpoint", "account_key")]
    #[case::oss("oss", "oss_endpoint", "oss_security_token")]
    #[case::cos("cos", "cos_endpoint", "cos_security_token")]
    #[case::tos("tos", "tos_endpoint", "tos_security_token")]
    #[case::gs("gs", "endpoint", "google_storage_token")]
    #[case::gs_root("gs", "root", "google_storage_token")]
    #[case::hf("hf", "hf_root", "hf_token")]
    #[case::unknown("custom", "aws_session_token", "base_2.root")]
    fn retention_checks_the_namespace_options(
        #[case] scheme: &str,
        #[case] route: &str,
        #[case] rotatable: &str,
    ) {
        let opened = HashMap::from([
            (route.into(), "first".into()),
            (rotatable.into(), "old".into()),
        ]);
        let mut current = opened.clone();
        current.insert(rotatable.into(), "new".into());
        current.insert(EXPIRES_AT_MILLIS_KEY.into(), "123".into());
        assert!(retention_options_match(scheme, &opened, &current));
        current.insert(route.into(), "second".into());
        assert!(!retention_options_match(scheme, &opened, &current));
        current.remove(route);
        assert!(!retention_options_match(scheme, &opened, &current));
        assert!(!retention_options_match(scheme, &current, &opened));
    }

    #[test]
    fn retention_checks_the_namespace_location() {
        let url = |path: &str| Url::parse(&format!("az://tables/{path}")).unwrap();
        let opened = url("history");
        assert_eq!(
            retention_location(&opened),
            retention_location(&url("history/"))
        );
        for moved in ["%68istory", "history?revision=other", "history//"] {
            assert_ne!(retention_location(&opened), retention_location(&url(moved)));
        }
    }

    /// A namespace whose list_table_versions and describe_table_version always
    /// fail with the configured error, to pin how the store classifies
    /// failures.
    #[derive(Debug)]
    struct FailingNamespace {
        error: fn() -> lance_core::Error,
    }

    #[async_trait]
    impl LanceNamespace for FailingNamespace {
        fn namespace_id(&self) -> String {
            "failing".to_string()
        }

        async fn list_table_versions(
            &self,
            _request: ListTableVersionsRequest,
        ) -> Result<ListTableVersionsResponse> {
            Err((self.error)())
        }

        async fn describe_table_version(
            &self,
            _request: DescribeTableVersionRequest,
        ) -> Result<DescribeTableVersionResponse> {
            Err((self.error)())
        }
    }

    fn store_with(error: fn() -> lance_core::Error) -> LanceNamespaceExternalManifestStore {
        LanceNamespaceExternalManifestStore::new(
            Arc::new(FailingNamespace { error }),
            vec!["t".to_string()],
            Path::parse("data/t.lance").unwrap(),
        )
    }

    mod as_of;

    #[derive(Debug)]
    struct History {
        pages: std::sync::Mutex<std::collections::VecDeque<ListTableVersionsResponse>>,
    }

    #[async_trait]
    impl LanceNamespace for History {
        fn namespace_id(&self) -> String {
            "history".into()
        }

        async fn list_table_versions(
            &self,
            request: ListTableVersionsRequest,
        ) -> Result<ListTableVersionsResponse> {
            assert_eq!(request.id, Some(vec!["t".to_string()]));
            assert_eq!(request.branch.as_deref(), Some("dev"));
            assert_eq!(request.descending, Some(true));
            let mut pages = self.pages.lock().unwrap();
            if request.page_token.is_none() {
                assert_eq!(request.limit, Some(1));
            } else {
                assert_eq!(request.page_token.as_deref(), Some("cursor"));
                assert_eq!(request.limit, Some(2));
            }
            Ok(pages.pop_front().unwrap())
        }
    }

    #[rstest::rstest]
    #[case::pruned(5, None, None)]
    #[case::at_bound(4, Some("unused"), None)]
    #[case::cycle(6, Some("cursor"), Some("page token"))]
    #[case::duplicate(7, None, Some("descending"))]
    #[case::ascending(8, None, Some("descending"))]
    #[case::invalid(-1, None, Some("version -1"))]
    #[tokio::test]
    async fn managed_commit_window(
        #[case] older: i64,
        #[case] token: Option<&str>,
        #[case] error: Option<&str>,
    ) {
        let version = |n| TableVersion::new(n, format!("data/t.lance/registered/{n}.manifest"));
        let mut first = ListTableVersionsResponse::new(vec![version(7)]);
        first.page_token = Some("cursor".into());
        let mut second = ListTableVersionsResponse::new(vec![version(older)]);
        second.page_token = token.map(str::to_string);
        let catalog = Arc::new(History {
            pages: std::sync::Mutex::new([first, second].into()),
        });
        let store = LanceNamespaceExternalManifestStore::new(
            catalog.clone(),
            vec!["t".into()],
            Path::from("data/t.lance"),
        );
        let branch = "data/t.lance/tree/dev";
        assert!(store.list_versions(branch, None).await.unwrap().is_none());
        let result = store.list_versions(branch, Some(4)).await;
        assert!(catalog.pages.lock().unwrap().is_empty());
        if let Some(message) = error {
            let err = result.unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains(message), "{err}");
        } else {
            let versions = result.unwrap().unwrap();
            let expected = if older == 4 { vec![7] } else { vec![7, 5] };
            assert_eq!(
                versions.iter().map(|v| v.version).collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[rstest::rstest]
    #[case::empty(None, "No registered versions")]
    #[case::regressed(Some((3, "data/t.lance/3.manifest")), "behind version 4")]
    #[case::sibling(Some((4, "data/t.lance.other/4.manifest")), "under data/t.lance")]
    #[case::staging(Some((5, "data/t.lance/5.manifest-temp")), "committed manifest")]
    #[tokio::test]
    async fn managed_commit_rejects_invalid_head(
        #[case] record: Option<(i64, &str)>,
        #[case] message: &str,
    ) {
        let versions = record
            .into_iter()
            .map(|(v, path)| TableVersion::new(v, path.into()))
            .collect();
        let catalog = Arc::new(History {
            pages: std::sync::Mutex::new([ListTableVersionsResponse::new(versions)].into()),
        });
        let store = LanceNamespaceExternalManifestStore::new(
            catalog,
            vec!["t".into()],
            Path::from("data/t.lance"),
        );
        let err = store
            .list_versions("data/t.lance/tree/dev", Some(4))
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains(message), "{err}");
    }

    /// A chain that does not exist (missing table or branch) has no latest
    /// version and no record of any version, and a missing version has no
    /// record. Everything else is a real failure and must propagate so an
    /// outage is never mistaken for an absent dataset or version.
    #[tokio::test]
    async fn test_error_classification() {
        let missing_chain = [
            store_with(|| {
                NamespaceError::TableNotFound {
                    message: "missing table".to_string(),
                }
                .into()
            }),
            store_with(|| {
                NamespaceError::TableBranchNotFound {
                    message: "missing branch".to_string(),
                }
                .into()
            }),
        ];
        for store in missing_chain {
            let latest = store.get_latest_version("data/t.lance/tree/dev").await;
            assert!(
                matches!(latest, Ok(None)),
                "a missing chain must read as no latest version, got: {:?}",
                latest
            );
            let record = store.get("data/t.lance/tree/dev", 42).await;
            assert!(
                matches!(record, Err(lance_core::Error::NotFound { .. })),
                "a missing chain must read as a missing record, got: {:?}",
                record
            );
        }

        let missing_version = store_with(|| {
            NamespaceError::TableVersionNotFound {
                message: "missing version".to_string(),
            }
            .into()
        });
        let record = missing_version.get("data/t.lance", 42).await;
        assert!(
            matches!(record, Err(lance_core::Error::NotFound { .. })),
            "a missing version must read as a missing record, got: {:?}",
            record
        );

        let is_namespace: fn(&lance_core::Error) -> bool =
            |e| matches!(e, lance_core::Error::Namespace { .. });
        let failures = [
            (
                store_with(|| {
                    NamespaceError::Internal {
                        message: "server error".to_string(),
                    }
                    .into()
                }),
                is_namespace,
            ),
            (
                store_with(|| {
                    NamespaceError::Throttling {
                        message: "slow down".to_string(),
                        retry_after: None,
                    }
                    .into()
                }),
                is_namespace,
            ),
            (
                store_with(|| lance_core::Error::io("connection reset".to_string())),
                |e| matches!(e, lance_core::Error::IO { .. }),
            ),
        ];
        for (store, is_expected_error) in failures {
            let history = store.list_versions("data/t.lance", Some(42)).await;
            assert!(
                history.as_ref().is_err_and(is_expected_error),
                "{history:?}"
            );
            let latest = store.get_latest_version("data/t.lance/tree/dev").await;
            assert!(
                latest.as_ref().is_err_and(is_expected_error),
                "a real failure must propagate, got: {:?}",
                latest
            );
            let record = store.get("data/t.lance", 42).await;
            assert!(
                record.as_ref().is_err_and(is_expected_error),
                "a real failure must propagate, got: {:?}",
                record
            );
        }
    }

    #[derive(Debug)]
    struct ScriptedPages {
        pages: std::sync::Mutex<std::collections::VecDeque<ListTableVersionsResponse>>,
        limits: std::sync::Mutex<Vec<Option<i32>>>,
    }

    #[async_trait]
    impl LanceNamespace for ScriptedPages {
        fn namespace_id(&self) -> String {
            "scripted".into()
        }

        async fn list_table_versions(
            &self,
            request: ListTableVersionsRequest,
        ) -> Result<ListTableVersionsResponse> {
            self.limits.lock().unwrap().push(request.limit);
            Ok(self.pages.lock().unwrap().pop_front().unwrap())
        }
    }

    #[rstest::rstest]
    #[case::leading_detached(
        vec![(vec![-2], Some("p2")), (vec![-5, 7], None)],
        Ok(Some(7)),
        vec![Some(1), Some(16)],
    )]
    #[case::detached_only(
        vec![(vec![-2], None)],
        Ok(None),
        vec![Some(1)],
    )]
    #[case::detached_cycle(
        vec![(vec![-2], Some("p1")), (vec![-3], Some("p1"))],
        Err("did not advance"),
        vec![Some(1), Some(16)],
    )]
    #[case::empty_with_token(
        vec![(vec![], Some("p1")), (vec![7], None)],
        Ok(Some(7)),
        vec![Some(1), Some(16)],
    )]
    #[case::staged_sentinel(
        vec![(vec![-1], None)],
        Err("version -1"),
        vec![Some(1)],
    )]
    #[case::zero_version(
        vec![(vec![0], None)],
        Err("version 0"),
        vec![Some(1)],
    )]
    #[tokio::test]
    async fn latest_version_skips_detached_pages_and_rejects_invalid_versions(
        #[case] raw_pages: Vec<(Vec<i64>, Option<&str>)>,
        #[case] expected: std::result::Result<Option<u64>, &str>,
        #[case] expected_limits: Vec<Option<i32>>,
    ) {
        let ver = |n| TableVersion::new(n, format!("data/t.lance/registered/{n}.manifest"));
        let pages = raw_pages
            .into_iter()
            .map(|(vs, token)| {
                let mut resp = ListTableVersionsResponse::new(vs.into_iter().map(ver).collect());
                resp.page_token = token.map(str::to_string);
                resp
            })
            .collect();
        let catalog = Arc::new(ScriptedPages {
            pages: std::sync::Mutex::new(pages),
            limits: std::sync::Mutex::new(Vec::new()),
        });
        let store = LanceNamespaceExternalManifestStore::new(
            catalog.clone(),
            vec!["t".into()],
            Path::from("data/t.lance"),
        );
        let actual = store.get_latest_version("data/t.lance").await;
        match expected {
            Ok(want) => assert_eq!(actual.unwrap().map(|(v, _)| v), want),
            Err(needle) => {
                let err = actual.unwrap_err();
                assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
                assert!(err.to_string().contains(needle), "{err}");
            }
        }
        assert_eq!(*catalog.limits.lock().unwrap(), expected_limits);
    }

    #[rstest::rstest]
    #[case::leading_detached(
        vec![(vec![-2], Some("p2")), (vec![-9, 7, 5], None)],
        Ok(vec![7, 5]),
    )]
    #[case::filtered_page(
        vec![(vec![7], Some("p2")), (vec![], Some("p3")), (vec![6, 5], None)],
        Ok(vec![7, 6, 5]),
    )]
    #[case::empty_cycle(
        vec![(vec![7], Some("p2")), (vec![], Some("p3")), (vec![], Some("p2"))],
        Err("Repeated version page token"),
    )]
    #[case::interleaved_detached(
        vec![(vec![7], Some("p2")), (vec![6, -42, 5], None)],
        Ok(vec![7, 6, 5]),
    )]
    #[case::trailing_detached(
        vec![(vec![3], Some("p2")), (vec![2, -2], None)],
        Ok(vec![3, 2]),
    )]
    #[case::detached_only(
        vec![(vec![-2], None)],
        Err("No registered versions"),
    )]
    #[case::detached_cycle(
        vec![(vec![-2], Some("p1")), (vec![-3], Some("p1"))],
        Err("Repeated version page token"),
    )]
    #[tokio::test]
    async fn managed_commit_window_skips_detached_versions(
        #[case] raw_pages: Vec<(Vec<i64>, Option<&str>)>,
        #[case] expected: std::result::Result<Vec<u64>, &str>,
    ) {
        let ver = |n| TableVersion::new(n, format!("data/t.lance/registered/{n}.manifest"));
        let since = if raw_pages[0].0 == [3] { 0 } else { 4 };
        let pages = raw_pages
            .into_iter()
            .map(|(vs, token)| {
                let mut resp = ListTableVersionsResponse::new(vs.into_iter().map(ver).collect());
                resp.page_token = token.map(str::to_string);
                resp
            })
            .collect();
        let catalog = Arc::new(ScriptedPages {
            pages: std::sync::Mutex::new(pages),
            limits: std::sync::Mutex::new(Vec::new()),
        });
        let store = LanceNamespaceExternalManifestStore::new(
            catalog,
            vec!["t".into()],
            Path::from("data/t.lance"),
        );
        let actual = store.list_versions("data/t.lance", Some(since)).await;
        match expected {
            Ok(want) => {
                let got = actual
                    .unwrap()
                    .unwrap()
                    .into_iter()
                    .map(|l| l.version)
                    .collect::<Vec<_>>();
                assert_eq!(got, want);
            }
            Err(needle) => {
                let err = actual.unwrap_err();
                assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
                assert!(err.to_string().contains(needle), "{err}");
            }
        }
    }
}
