// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_derive::async_trait;
use lance_io::object_store::{
    ObjectStore, ObjectStoreParams, ObjectStoreRegistry, normalized_storage_location, uri_to_url,
};
use lance_namespace::LanceNamespace;
use lance_namespace::models::{
    CreateTableVersionRequest, DescribeTableRequest, DescribeTableVersionRequest,
    ListTableTagsRequest, ListTableVersionsRequest, TableVersion,
};
use lance_table::io::commit::external_manifest::ExternalManifestStore;
use lance_table::io::commit::{
    ManifestLocation, ManifestNamingScheme, RetentionInventory, RetentionStorage,
    RetentionStorageChanges, VersionTag,
};
use lance_table::io::manifest::read_manifest;
use object_store::path::Path;
use object_store::{ObjectStore as OSObjectStore, ObjectStoreExt};

use lance_namespace::error::NamespaceError;

use crate::branch_location::BranchLocation;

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

/// Origin of the storage options bound to a managed handle. Only option names
/// are needed to detect withdrawal, so this also fits in serialized handles.
#[derive(Debug, Default)]
pub enum NamespaceStorageOptions {
    /// Older handles and custom constructors with no recorded option origin.
    #[default]
    Unknown,
    /// Keys whose values the namespace supplied or changed at open.
    Overrides(HashSet<String>),
    /// The caller explicitly disabled namespace storage options for this open.
    Ignored,
}

impl NamespaceStorageOptions {
    /// Restore provenance recorded by a language binding at namespace resolution.
    pub fn from_override_keys(keys: Option<Vec<String>>) -> Self {
        keys.map_or(Self::Unknown, |keys| {
            Self::Overrides(keys.into_iter().collect())
        })
    }

    /// Record keys that would have a different value on an open without the
    /// catalog override. Equal caller defaults survive a later withdrawal.
    pub fn from_open(
        caller: Option<&HashMap<String, String>>,
        namespace: Option<&HashMap<String, String>>,
    ) -> Self {
        Self::Overrides(
            namespace
                .into_iter()
                .flatten()
                .filter(|(key, value)| caller.and_then(|options| options.get(*key)) != Some(*value))
                .map(|(key, _)| key.clone())
                .collect(),
        )
    }

    fn may_be_withdrawn(&self, key: &str) -> bool {
        match self {
            Self::Unknown => true,
            Self::Overrides(keys) => keys.contains(key),
            Self::Ignored => false,
        }
    }
}

#[derive(Debug)]
pub struct LanceNamespaceExternalManifestStore {
    namespace_client: Arc<dyn LanceNamespace>,
    table_id: Vec<String>,
    storage_options: NamespaceStorageOptions,
    /// Object-store path of the table root (the main branch). The base path the
    /// trait methods receive is resolved against this to derive which branch a
    /// request targets, so a single store serves every branch of the table.
    table_root: Path,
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
            storage_options: NamespaceStorageOptions::Unknown,
        }
    }

    /// Bind the storage option origins observed when opening this registration.
    pub fn with_storage_options_origin(mut self, origin: NamespaceStorageOptions) -> Self {
        self.storage_options = origin;
        self
    }

    /// Build a store for the table rooted at `table_uri`, resolving the root
    /// path from the uri without initializing an object store.
    pub fn for_table_uri(
        namespace_client: Arc<dyn LanceNamespace>,
        table_id: Vec<String>,
        table_uri: &str,
    ) -> Result<Self> {
        let table_root = ObjectStore::extract_path_from_uri(
            Arc::new(ObjectStoreRegistry::default()),
            table_uri,
        )?;
        Ok(Self::new(namespace_client, table_id, table_root))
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
        let request = ListTableVersionsRequest {
            id: Some(self.table_id.clone()),
            descending: Some(true),
            limit: Some(1),
            branch: self.branch_for_base(base_uri)?,
            ..Default::default()
        };

        let response = match self.namespace_client.list_table_versions(request).await {
            Ok(response) => response,
            // A chain that does not exist yet (e.g. probing a branch location
            // before the branch is created) has no latest version; the
            // ExternalManifestStore contract reports that as None, not an
            // error, so existence checks can treat it as a missing dataset.
            Err(e) if is_chain_not_found(&e) => return Ok(None),
            Err(e) => return Err(e),
        };

        Ok(response.versions.into_iter().next())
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

    async fn tagged_manifest(
        &self,
        root: &BranchLocation,
        branch: Option<&str>,
        version: i64,
        catalog_tag: bool,
        store: &ObjectStore,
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
        let meta = store.inner.head(&location.path).await?;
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

#[async_trait]
impl ExternalManifestStore for LanceNamespaceExternalManifestStore {
    fn manages_version_tags(&self) -> bool {
        true
    }

    async fn resolve_version_tags(
        &self,
        storage: &RetentionStorage<'_>,
        storage_tags: Vec<VersionTag>,
    ) -> Result<RetentionInventory> {
        let table_uri = storage.table_uri;
        let object_store = storage.store;
        object_store.require_fixed_route()?;
        let registry = storage.registry;
        // Reject a visible relocation before consulting the catalog for retention roots.
        let vend_credentials = !matches!(self.storage_options, NamespaceStorageOptions::Ignored);
        let table = self
            .namespace_client
            .describe_table(DescribeTableRequest {
                id: Some(self.table_id.clone()),
                vend_credentials: Some(vend_credentials),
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
        // Namespace options override caller options, just as they do at open.
        let opened_options = storage.params.and_then(ObjectStoreParams::storage_options);
        let mut effective_options = opened_options.cloned().unwrap_or_default();
        let updates = if vend_credentials {
            table.storage_options.unwrap_or_default()
        } else {
            HashMap::new()
        };
        effective_options.retain(|key, _| !self.storage_options.may_be_withdrawn(key));
        effective_options.extend(updates);
        if provider.extract_path(&url)? != self.table_root
            || provider.calculate_object_store_prefix(&url, Some(&effective_options))?
                != object_store.store_prefix
            || normalized_storage_location(&location, Some(&effective_options))?
                != normalized_storage_location(table_uri, opened_options)?
        {
            return Err(Error::invalid_input(format!(
                "Cannot resolve retention tags: table {:?} no longer refers to the opened location or its storage options changed; reopen the table before maintenance",
                self.table_id
            )));
        }

        let storage_changes = if opened_options.map_or(!effective_options.is_empty(), |opts| {
            opts != &effective_options
        }) {
            let changes = RetentionStorageChanges::new(
                opened_options.cloned().unwrap_or_default(),
                effective_options,
            );
            changes.verify(registry, &location, None)?;
            changes
                .for_registered_bases(provider.as_ref())
                .map(Arc::new)
        } else {
            None
        };
        if let Some(changes) = &storage_changes {
            for base in storage.bases.values() {
                changes.verify_base(registry, base, (storage.base_grant)(base)?)?;
            }
        }
        let mut targets = HashMap::<_, (HashSet<String>, bool)>::new();
        for tag in storage_tags {
            let branch = tag.branch.filter(|b| b != crate::refs::MAIN_BRANCH);
            targets
                .entry((branch, tag.version as i64))
                .or_default()
                .0
                .insert(tag.name);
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
                .await?;
            for (name, tag) in page.tags {
                let branch = tag
                    .branch
                    .filter(|branch| branch != crate::refs::MAIN_BRANCH);
                let target = targets.entry((branch, tag.version)).or_default();
                if tag.version < -1 && !target.0.contains(&name) {
                    return Err(Error::invalid_input(format!(
                        "Namespace tag {name:?} has an unverified negative version {}",
                        tag.version
                    )));
                }
                target.0.insert(name);
                target.1 = true;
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
        let mut resolved = stream::iter(targets)
            .map(|((branch, version), (names, catalog_tag))| {
                let root = &root;
                async move {
                    let location = self
                        .tagged_manifest(
                            root,
                            branch.as_deref(),
                            version,
                            catalog_tag,
                            object_store,
                        )
                        .await?;
                    Ok::<_, Error>((branch, version as u64, names, location))
                }
            })
            .buffer_unordered(object_store.io_parallelism());
        let mut tags = Vec::new();
        while let Some((branch, version, names, manifest)) = resolved.try_next().await? {
            tags.extend(names.into_iter().map(|name| VersionTag {
                name,
                branch: branch.clone(),
                version,
                manifest: manifest.clone(),
            }));
        }
        Ok(RetentionInventory {
            tags,
            storage_changes,
        })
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

    /// Put the manifest to the namespace store.
    async fn put(
        &self,
        base_path: &Path,
        version: u64,
        staging_path: &Path,
        size: u64,
        e_tag: Option<String>,
        _object_store: &dyn OSObjectStore,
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

        Ok(ManifestLocation {
            version: version_info.version as u64,
            path: Path::parse(&version_info.manifest_path).map_err(|e| {
                lance_core::Error::invalid_input(format!(
                    "Invalid manifest path '{}': {}",
                    version_info.manifest_path, e
                ))
            })?,
            size: version_info.manifest_size.map(|s| s as u64),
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
    use lance_namespace::models::{DescribeTableVersionResponse, ListTableVersionsResponse};

    #[cfg(feature = "azure")]
    #[tokio::test]
    async fn retention_checks_the_namespace_storage_account() {
        check_namespace_route(
            "az://tables/history",
            &[
                ("azure_storage_account_name", "first"),
                ("account_key", "b2xk"),
            ],
            &[],
            None,
            ("account_key", "bmV3"),
            "account_name",
            [(None, true), (Some("first"), true), (Some("second"), false)],
        )
        .await;
    }

    #[cfg(feature = "azure")]
    #[rstest::rstest]
    #[case::native("false")]
    #[case::opendal("true")]
    #[tokio::test]
    async fn retention_checks_the_namespace_azure_endpoint(#[case] use_opendal: &str) {
        check_namespace_route(
            "az://tables/history",
            &[
                ("azure_storage_account_name", "first"),
                ("account_key", "b2xk"),
                ("azure_storage_endpoint", "https://first.example"),
                ("use_opendal", use_opendal),
            ],
            &[],
            None,
            ("account_key", "bmV3"),
            "azure_storage_endpoint",
            [
                (None, true),
                (Some("https://first.example"), true),
                (Some("https://second.example"), false),
            ],
        )
        .await;
    }

    #[cfg(feature = "aws")]
    #[rstest::rstest]
    #[case::explicit(Some(("aws_endpoint", "https://first.example")), "endpoint", "https://first.example", "https://second.example")]
    #[case::default(
        None,
        "aws_endpoint",
        "https://first.example",
        "https://second.example"
    )]
    #[case::new_profile(None, "aws_profile", "first", "second")]
    #[tokio::test]
    async fn retention_checks_the_namespace_s3_route(
        #[case] opened_route: Option<(&str, &str)>,
        #[case] update_key: &str,
        #[case] first: &str,
        #[case] second: &str,
    ) {
        let mut opened = vec![
            ("aws_region", "us-east-1"),
            ("aws_access_key_id", "id"),
            ("aws_secret_access_key", "old"),
        ];
        if let Some(route) = opened_route {
            opened.push(route);
        }
        check_namespace_route(
            "s3://tables/history",
            &opened,
            &[],
            None,
            ("aws_secret_access_key", "new"),
            update_key,
            [
                (None, true),
                (Some(first), opened_route.is_some()),
                (Some(second), false),
            ],
        )
        .await;
    }

    #[cfg(feature = "aws")]
    #[rstest::rstest]
    #[case::catalog_only(None, false)]
    #[case::overrode_caller(Some("https://caller.example"), false)]
    #[case::same_as_caller(Some("https://catalog.example"), true)]
    #[tokio::test]
    async fn retention_checks_withdrawn_namespace_endpoint(
        #[case] caller_endpoint: Option<&str>,
        #[case] may_withdraw: bool,
    ) {
        let mut caller = vec![
            ("aws_region", "us-east-1"),
            ("aws_access_key_id", "id"),
            ("aws_secret_access_key", "old"),
        ];
        caller.extend(caller_endpoint.map(|value| ("aws_endpoint", value)));
        check_namespace_route(
            "s3://tables/history",
            &caller,
            &[("aws_endpoint", "https://catalog.example")],
            None,
            ("aws_secret_access_key", "new"),
            "aws_endpoint",
            [
                (Some("https://catalog.example"), true),
                (None, may_withdraw),
                (Some("https://other.example"), false),
            ],
        )
        .await;
    }

    #[cfg(feature = "azure")]
    #[rstest::rstest]
    #[case::credentials("base_1.account_key", [(Some("bmV3"), true), (Some("bmV4dA=="), true), (None, true)])]
    #[case::route("base_1.azure_storage_endpoint", [(None, true), (Some("https://first.example"), true), (Some("https://second.example"), false)])]
    #[tokio::test]
    async fn retention_checks_registered_base_options(
        #[case] key: &str,
        #[case] updates: [(Option<&str>, bool); 3],
    ) {
        check_namespace_route(
            "memory:///tables/history",
            &[("base_1.azure_storage_endpoint", "https://first.example")],
            &[("base_1.account_key", "b2xk")],
            Some("az://tables/secondary"),
            ("base_1.expires_at_millis", "2000000000000"),
            key,
            updates,
        )
        .await;
    }

    #[cfg(feature = "azure")]
    #[tokio::test]
    async fn retention_checks_shared_aliases_on_registered_bases() {
        check_namespace_route(
            "az://tables/history",
            &[
                ("account_name", "first"),
                ("account_key", "b2xk"),
                ("base_1.account_name", "second"),
            ],
            &[],
            Some("az://tables/secondary"),
            ("account_key", "bmV3"),
            "azure_storage_account_name",
            [
                (None, true),
                (Some("first"), false),
                (Some("second"), false),
            ],
        )
        .await;
    }

    #[cfg(all(feature = "aws", feature = "azure"))]
    #[tokio::test]
    async fn retention_checks_mixed_provider_credentials_in_their_own_scope() {
        check_namespace_route(
            "az://tables/history",
            &[
                ("account_name", "first"),
                ("base_1.aws_endpoint", "https://first.example"),
            ],
            &[("azure_storage_sas_token", "sig=old")],
            Some("s3://secondary/history"),
            ("azure_storage_sas_token", "sig=new"),
            "base_1.aws_endpoint",
            [
                (None, true),
                (Some("https://first.example"), true),
                (Some("https://second.example"), false),
            ],
        )
        .await;
    }

    #[cfg(feature = "azure")]
    #[test]
    fn retention_checks_historical_bases_that_reuse_an_id() {
        let changes = RetentionStorageChanges::new(
            HashMap::from([("base_1.account_key".into(), "first".into())]),
            HashMap::from([("base_1.account_key".into(), "second".into())]),
        );
        let registry = ObjectStoreRegistry::default();
        changes
            .verify(&registry, "az://tables/current", Some(1))
            .unwrap();
        assert!(
            changes
                .verify(&registry, "memory:///tables/historical", Some(1))
                .is_err()
        );
    }

    #[cfg(any(feature = "aws", feature = "azure"))]
    async fn check_namespace_route(
        uri: &str,
        caller: &[(&str, &str)],
        namespace: &[(&str, &str)],
        base_uri: Option<&str>,
        credential: (&str, &str),
        route_key: &str,
        updates: [(Option<&str>, bool); 3],
    ) {
        use lance_io::object_store::StorageOptionsAccessor;
        use lance_io::object_store::storage_options::EXPIRES_AT_MILLIS_KEY;
        use lance_namespace::models::{DescribeTableResponse, ListTableTagsResponse};
        use lance_table::format::BasePath;
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct Catalog {
            uri: String,
            options: Mutex<HashMap<String, String>>,
            lists: AtomicUsize,
        }
        #[async_trait]
        impl LanceNamespace for Catalog {
            fn namespace_id(&self) -> String {
                "test".into()
            }
            async fn describe_table(
                &self,
                request: DescribeTableRequest,
            ) -> Result<DescribeTableResponse> {
                assert_eq!(request.vend_credentials, Some(true));
                Ok(DescribeTableResponse {
                    location: Some(self.uri.clone()),
                    storage_options: Some(self.options.lock().unwrap().clone()),
                    ..Default::default()
                })
            }
            async fn list_table_tags(
                &self,
                _: ListTableTagsRequest,
            ) -> Result<ListTableTagsResponse> {
                self.lists.fetch_add(1, Ordering::Relaxed);
                Ok(ListTableTagsResponse::new(HashMap::new()))
            }
        }
        let to_map = |pairs: &[(&str, &str)]| {
            pairs
                .iter()
                .map(|&(k, v)| (k.to_owned(), v.to_owned()))
                .collect::<HashMap<_, _>>()
        };
        let mut opened = to_map(caller);
        let namespace = to_map(namespace);
        let origin = NamespaceStorageOptions::from_open(Some(&opened), Some(&namespace));
        opened.extend(namespace);
        let registry = Arc::new(ObjectStoreRegistry::default());
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                opened,
            ))),
            ..Default::default()
        };
        let (opened_store, root) =
            ObjectStore::from_uri_and_params_for_table(registry.clone(), uri, &params)
                .await
                .unwrap();
        let catalog = Arc::new(Catalog {
            uri: uri.to_owned(),
            options: Mutex::default(),
            lists: AtomicUsize::new(0),
        });
        let store =
            LanceNamespaceExternalManifestStore::new(catalog.clone(), vec!["history".into()], root)
                .with_storage_options_origin(origin);
        let bases = base_uri
            .map(|uri| (1, BasePath::new(1, uri.to_owned(), None, false)))
            .into_iter()
            .collect();
        let storage = RetentionStorage {
            table_uri: uri,
            store: &opened_store,
            registry: &registry,
            params: Some(&params),
            bases: &bases,
            base_grant: &|_| Ok(lance_io::object_store::storage_options::BaseGrantOrigin::Unknown),
        };
        for (route, can_list_tags) in updates {
            let mut options = HashMap::from([
                (credential.0.to_owned(), credential.1.to_owned()),
                (EXPIRES_AT_MILLIS_KEY.to_owned(), "2000000000000".to_owned()),
            ]);
            if let Some(route) = route {
                options.insert(route_key.to_owned(), route.to_owned());
            }
            *catalog.options.lock().unwrap() = options;
            catalog.lists.store(0, Ordering::Relaxed);
            let result = store.resolve_version_tags(&storage, vec![]).await;
            if can_list_tags {
                assert!(result.unwrap().tags.is_empty());
                assert_eq!(catalog.lists.load(Ordering::Relaxed), 1);
            } else {
                assert!(
                    result
                        .unwrap_err()
                        .to_string()
                        .contains("no longer refers to the opened location")
                );
                assert_eq!(catalog.lists.load(Ordering::Relaxed), 0);
            }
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
}
