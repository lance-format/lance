// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use futures::TryStreamExt;
use lance_core::{Error, Result};
use lance_io::object_store::{
    ChainedWrappingObjectStore, ObjectStore, ObjectStoreParams, ObjectStoreRegistry,
    StorageOptions, StorageOptionsAccessor, WrappingObjectStore, is_local_storage_uri,
    is_same_registered_base_authority, is_same_storage_authority, parse_base_scoped_key,
    storage_prefix_match, uri_to_url,
};
use lance_table::format::{BasePath, DataFile, DeletionFile, IndexMetadata, Manifest};
use lance_table::io::{commit::VERSIONS_DIR, deletion::DELETIONS_DIR};
use object_store::path::Path;
use tokio::sync::OnceCell;

use crate::caches::DSMetadataCache;
use crate::paths::{DATA_DIR, INDICES_DIR, TRANSACTIONS_DIR};
use crate::refs::Refs;
use crate::{Table, TableState, TableView};

/// Coalesces concurrent first resolutions into one store build. Keyed by
/// `(base_id, base_path)` so views rebinding the same `base_id` to a different
/// URI cannot share an object store.
pub(crate) type BaseObjectStores =
    Arc<Mutex<HashMap<(u32, String), Arc<OnceCell<Arc<ObjectStore>>>>>>;

/// Storage bindings, base-path store resolution, and file/deletion metadata
/// cache shared across readers of a table.
///
/// Carries no commit authority (`CommitHandler`), branch/tag `Refs`,
/// `TableSession`, `FileReaderOptions`, or manifest version state.
pub struct TableStorage {
    pub object_store: Arc<ObjectStore>,
    pub uri: String,
    pub base: Path,
    pub metadata_cache: Arc<DSMetadataCache>,
    store_registry: Arc<ObjectStoreRegistry>,
    store_params: Option<Box<ObjectStoreParams>>,
    base_store_params: Option<Arc<HashMap<String, ObjectStoreParams>>>,
    allow_external_blob_outside_bases: bool,
    base_object_stores: BaseObjectStores,
}

impl Clone for TableStorage {
    fn clone(&self) -> Self {
        Self {
            object_store: self.object_store.clone(),
            uri: self.uri.clone(),
            base: self.base.clone(),
            metadata_cache: self.metadata_cache.clone(),
            store_registry: self.store_registry.clone(),
            store_params: self.store_params.clone(),
            base_store_params: self.base_store_params.clone(),
            allow_external_blob_outside_bases: self.allow_external_blob_outside_bases,
            // Copy-on-write clones always isolate resolved base stores so a
            // handle rebinding wrappers or params cannot leak across scopes.
            base_object_stores: Default::default(),
        }
    }
}

impl std::fmt::Debug for TableStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TableStorage")
            .field("uri", &self.uri)
            .field("base", &self.base)
            .finish()
    }
}

impl TableStorage {
    /// Create standalone storage bindings with a default store registry and
    /// uncached metadata cache, requiring no `TableSession` or `CommitHandler`.
    pub fn simple(object_store: Arc<ObjectStore>, base: Path, uri: impl Into<String>) -> Self {
        Self {
            object_store,
            uri: uri.into(),
            base,
            metadata_cache: Arc::new(DSMetadataCache::no_cache()),
            store_registry: Arc::new(ObjectStoreRegistry::default()),
            store_params: None,
            base_store_params: None,
            allow_external_blob_outside_bases: false,
            base_object_stores: Default::default(),
        }
    }

    pub fn with_metadata_cache(mut self, metadata_cache: Arc<DSMetadataCache>) -> Self {
        self.metadata_cache = metadata_cache;
        self
    }

    pub fn with_store_registry(mut self, store_registry: Arc<ObjectStoreRegistry>) -> Self {
        self.store_registry = store_registry;
        self.clear_base_object_stores();
        self
    }

    pub fn with_store_params(mut self, store_params: ObjectStoreParams) -> Self {
        self.store_params = Some(Box::new(store_params));
        self.clear_base_object_stores();
        self
    }

    pub fn with_base_store_params(
        mut self,
        base_store_params: HashMap<String, ObjectStoreParams>,
    ) -> Self {
        self.base_store_params = Some(Arc::new(base_store_params));
        self.clear_base_object_stores();
        self
    }

    pub fn with_allow_external_blob_outside_bases(mut self, allow: bool) -> Self {
        self.allow_external_blob_outside_bases = allow;
        self.clear_base_object_stores();
        self
    }

    fn clear_base_object_stores(&mut self) {
        self.base_object_stores = Default::default();
    }

    fn initial_storage_options(&self) -> Option<&HashMap<String, String>> {
        self.store_params
            .as_ref()
            .and_then(|params| params.storage_options())
    }

    fn resolve_base_binding(&self, base_path: &BasePath) -> Result<BaseBinding> {
        if !is_local_storage_uri(&self.uri)? && is_local_storage_uri(&base_path.path)? {
            return Err(Error::invalid_input(format!(
                "Remote dataset '{}' cannot read local storage base '{}'",
                self.uri, base_path.path
            )));
        }

        if let Some(params) =
            matching_base_params(&base_path.path, self.base_store_params.as_deref())?
        {
            return Ok(BaseBinding::Open(Box::new(params)));
        }

        if is_same_registered_base_authority(
            &self.uri,
            self.initial_storage_options(),
            &base_path.path,
        )? {
            let default_params = self.store_params.as_deref().cloned().unwrap_or_default();
            let scoped = default_params.scoped_to_base(Some(base_path.id));
            if matches!(scoped, Cow::Borrowed(_))
                && (base_path.path == self.uri || self.shares_primary_store(base_path)?)
            {
                return Ok(BaseBinding::Primary);
            }
            return Ok(BaseBinding::Open(Box::new(scoped.into_owned())));
        }

        if self.allow_external_blob_outside_bases {
            return Ok(BaseBinding::Open(Box::new(
                independent_external_store_params(self.store_params.as_deref()),
            )));
        }

        Err(Error::invalid_input(format!(
            "Registered storage base '{}' is outside the dataset's storage authority '{}'. \
             Authorize it via `base_store_params` with independent storage options, or set \
             `allow_external_blob_outside_bases=true` for trusted legacy tables.",
            base_path.path, self.uri
        )))
    }

    /// Whether a same-authority base with no base-specific parameters lies in
    /// the primary store: the same bucket, container or file system, by the
    /// store identity the registry caches stores under. Such a base reads
    /// through the primary store, so any number of bases share one client,
    /// credential provider and connection pool, and every wrapper of this
    /// handle sees their requests. A table that keeps one base per MemWAL
    /// generation would otherwise build all of these once per base.
    ///
    /// Such a base has exactly the primary store's isolation. Each wrapper scope
    /// keeps its own wrapped primary store, but, as for the primary store, the
    /// scopes share the provider's client below the wrappers, including
    /// provider-local state such as a GCS AIMD limiter for the bucket. A base
    /// with parameters of its own, explicit or scoped to it, keeps a store of
    /// its own, wrapped and cached per scope. So does every base of a table
    /// whose options scope any base, or whose options come from a refreshing
    /// provider, since the provider may scope options to a base at any refresh;
    /// such bases share the provider's cached options but not a client.
    fn shares_primary_store(&self, base_path: &BasePath) -> Result<bool> {
        let mut url = uri_to_url(&base_path.path)?;
        // A Hugging Face store pins the revision its URI resolved to.
        if url.scheme() == "hf" {
            return Ok(false);
        }
        // `s3+ddb` differs from `s3` only in how commits are made; both read
        // the bucket through the same store.
        let primary_scheme = self.object_store.scheme();
        if matches!(
            (url.scheme(), primary_scheme),
            ("s3", "s3+ddb") | ("s3+ddb", "s3")
        ) && url.set_scheme(primary_scheme).is_err()
        {
            return Ok(false);
        }
        // A scheme this process cannot open fails only reads of that base.
        Ok(self
            .store_registry
            .calculate_object_store_prefix(url.as_str(), self.initial_storage_options())
            .is_ok_and(|prefix| prefix == self.object_store.store_prefix))
    }

    pub(crate) async fn nested_managed_base_error(
        &self,
        base: &BasePath,
    ) -> Result<Option<String>> {
        Ok(self
            .nested_managed_base(base)
            .await?
            .map(|(_, reason)| reason))
    }

    // A nested base necessarily has the primary store's identity.
    pub(crate) async fn nested_managed_base(
        &self,
        base: &BasePath,
    ) -> Result<Option<(Path, String)>> {
        // An independent provider need not be installed when a base is registered.
        // Compare schemes before asking the registry to extract its path.
        let scheme = crate::blob::managed::storage_scheme(self.object_store.scheme());
        let mut url = uri_to_url(&base.path)?;
        if scheme != crate::blob::managed::storage_scheme(url.scheme()) {
            return Ok(None);
        }
        // The built-in Azure provider is registered for az and abfss. Resolve
        // aliases only for this comparison, retaining the original URI for grants.
        if matches!(url.scheme(), "abfs" | "azure") {
            url.set_scheme("az")
                .map_err(|_| Error::invalid_input(format!("Invalid Azure base {}", base.path)))?;
        }
        let path = ObjectStore::extract_path_from_uri(self.store_registry.clone(), url.as_str())?;
        if path == self.base || (!path.prefix_matches(&self.base) && scheme != "file") {
            return Ok(None);
        }
        // A new table can register an independent authority before the
        // caller supplies read credentials for it. Comparing locations
        // does not require opening or authorizing a read of that store.
        let explicit = matching_base_params(&base.path, self.base_store_params.as_deref())?;
        let scoped = if let Some(params) = &explicit {
            // The registry strips scoped directives from explicit per-URI bindings.
            Some(params.scoped_to_base(None))
        } else if is_same_registered_base_authority(
            &self.uri,
            self.initial_storage_options(),
            &base.path,
        )? || scheme == "az"
        {
            // Only the prefix is computed. Never inherit a read grant across authorities.
            self.store_params
                .as_deref()
                .map(|params| params.scoped_to_base(Some(base.id)))
        } else {
            return Ok(None);
        };
        let options = scoped.as_ref().and_then(|params| params.storage_options());
        let prefix = self
            .store_registry
            .calculate_object_store_prefix(url.as_str(), options)?;
        crate::blob::managed::nested_base_error(
            &self.object_store,
            &self.base,
            base,
            &prefix,
            &path,
        )
        .await
        .map(|reason| reason.map(|reason| (path, reason)))
    }

    pub(crate) fn validate_base_paths(&self, base_paths: &HashMap<u32, BasePath>) -> Result<()> {
        for base_path in base_paths.values() {
            self.resolve_base_binding(base_path)?;
        }
        Ok(())
    }

    fn data_dir(&self) -> Path {
        self.base.clone().join(DATA_DIR)
    }

    fn indices_dir(&self) -> Path {
        self.base.clone().join(INDICES_DIR)
    }

    #[doc(hidden)]
    pub fn blob_base_path(
        &self,
        base_id: Option<u32>,
        base_paths: &HashMap<u32, BasePath>,
    ) -> Result<Path> {
        match base_id {
            Some(id) => base_paths
                .get(&id)
                .ok_or_else(|| {
                    Error::invalid_input(format!("Blob references unknown base_id {id}"))
                })?
                .extract_path(self.store_registry.clone()),
            None => Ok(self.base.clone()),
        }
    }

    pub(crate) async fn unregistered_blob_target(
        &self,
        uri: &str,
    ) -> Result<(Arc<ObjectStore>, Path)> {
        if !is_local_storage_uri(&self.uri)? && is_local_storage_uri(uri)? {
            return Err(Error::invalid_input(format!(
                "Remote dataset '{}' cannot read local external blob '{}'",
                self.uri, uri
            )));
        }
        let params =
            if let Some(params) = matching_base_params(uri, self.base_store_params.as_deref())? {
                params
            } else if is_same_storage_authority(&self.uri, self.initial_storage_options(), uri)? {
                self.store_params.as_deref().cloned().unwrap_or_default()
            } else {
                independent_external_store_params(self.store_params.as_deref())
            };
        let (store, path) = ObjectStore::from_uri_and_params_for_authorized_read(
            self.store_registry.clone(),
            uri,
            &params,
        )
        .await?;
        Ok((store.for_external_blobs(), path))
    }

    async fn base_object_store(
        &self,
        base_id: u32,
        base_paths: &HashMap<u32, BasePath>,
    ) -> Result<Arc<ObjectStore>> {
        let base_path = base_paths.get(&base_id).ok_or_else(|| {
            Error::invalid_input(format!("Dataset base path with ID {} not found", base_id))
        })?;
        let store_params = match self.resolve_base_binding(base_path)? {
            BaseBinding::Primary => return Ok(self.object_store.clone()),
            BaseBinding::Open(params) => params,
        };

        let cell = {
            let mut stores = self.base_object_stores.lock().unwrap();
            stores
                .entry((base_id, base_path.path.clone()))
                .or_default()
                .clone()
        };
        let store = cell
            .get_or_try_init(|| async {
                // Wrappers define a request or execution scope. Keep the
                // fully resolved store in this storage handle's OnceCell, but do not
                // also put it in the global registry: provider-local state
                // such as GCS AIMD token buckets must not cross that scope.
                let (store, _) = if store_params.object_store_wrapper.is_some() {
                    ObjectStore::from_uri_and_params_for_authorized_read_uncached(
                        self.store_registry.clone(),
                        &base_path.path,
                        &store_params,
                    )
                    .await?
                } else {
                    ObjectStore::from_uri_and_params_for_authorized_read(
                        self.store_registry.clone(),
                        &base_path.path,
                        &store_params,
                    )
                    .await?
                };
                Ok::<_, Error>(store)
            })
            .await?;
        Ok(store.clone())
    }

    /// Resolve the data directory for a given base_id.
    ///
    /// If `base_id` is `None`, returns the default data directory.
    pub fn data_file_dir_for_base(
        &self,
        base_id: Option<u32>,
        base_paths: &HashMap<u32, BasePath>,
    ) -> Result<Path> {
        match base_id {
            Some(base_id) => {
                let base_path = base_paths.get(&base_id).ok_or_else(|| {
                    Error::invalid_input(format!("base_path id {} not found", base_id))
                })?;
                let path = base_path.extract_path(self.store_registry.clone())?;
                if base_path.is_dataset_root {
                    Ok(path.join(DATA_DIR))
                } else {
                    Ok(path)
                }
            }
            None => Ok(self.data_dir()),
        }
    }

    /// Resolve the data file's object store and complete key without opening it.
    #[doc(hidden)]
    pub async fn resolve_data_file_location(
        &self,
        file: &DataFile,
        base_paths: &HashMap<u32, BasePath>,
    ) -> Result<(Arc<ObjectStore>, Path)> {
        let directory = self.data_file_dir_for_base(file.base_id, base_paths)?;
        let store = self.object_store(file.base_id, base_paths).await?;
        let path = file.path_in(directory, &store);
        Ok((store, path))
    }

    pub fn dataset_dir_for_deletion(
        &self,
        deletion_file: &DeletionFile,
        base_paths: &HashMap<u32, BasePath>,
    ) -> Result<Path> {
        match deletion_base(base_paths, deletion_file)? {
            Some(base_path) => base_path.extract_path(self.store_registry.clone()),
            None => Ok(self.base.clone()),
        }
    }

    /// Get the indices directory for a specific index, considering its base_id.
    pub fn indice_files_dir(
        &self,
        index: &IndexMetadata,
        base_paths: &HashMap<u32, BasePath>,
    ) -> Result<Path> {
        match index.base_id.as_ref() {
            Some(base_id) => {
                let base_path = base_paths.get(base_id).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "base_path id {} not found for index {}",
                        base_id, index.uuid
                    ))
                })?;
                let path = base_path.extract_path(self.store_registry.clone())?;
                if base_path.is_dataset_root {
                    Ok(path.join(INDICES_DIR))
                } else {
                    // For non-dataset-root base paths, we assume the path already points to the indices directory
                    Ok(path)
                }
            }
            None => Ok(self.indices_dir()),
        }
    }

    /// Resolve the object store for the primary dataset or an additional base.
    ///
    /// Pass `None` to get the primary dataset object store. Pass `Some(base_id)`
    /// when resolving a file whose metadata references an additional base.
    pub async fn object_store(
        &self,
        base_id: Option<u32>,
        base_paths: &HashMap<u32, BasePath>,
    ) -> Result<Arc<ObjectStore>> {
        match base_id {
            Some(base_id) => self.base_object_store(base_id, base_paths).await,
            None => Ok(self.object_store.clone()),
        }
    }

    /// Return the current authorized storage binding if it has already been resolved.
    /// The primary store is available immediately. This lookup performs no provider I/O.
    pub fn resolved_object_store(
        &self,
        base_id: Option<u32>,
        base_paths: &HashMap<u32, BasePath>,
    ) -> Option<Arc<ObjectStore>> {
        let Some(base_id) = base_id else {
            return Some(self.object_store.clone());
        };
        let base_path = base_paths.get(&base_id)?;
        if matches!(
            self.resolve_base_binding(base_path),
            Ok(BaseBinding::Primary)
        ) {
            return Some(self.object_store.clone());
        }
        self.base_object_stores
            .lock()
            .ok()?
            .get(&(base_id, base_path.path.clone()))?
            .get()
            .cloned()
    }
}

pub(crate) fn deletion_base<'a>(
    base_paths: &'a HashMap<u32, BasePath>,
    deletion_file: &DeletionFile,
) -> Result<Option<&'a BasePath>> {
    match deletion_file.base_id {
        Some(base_id) if deletion_file.inline.is_none() => {
            let base_path = base_paths.get(&base_id).ok_or_else(|| {
                Error::invalid_input(format!(
                    "base_path id {} not found for deletion_file {:?}",
                    base_id, deletion_file
                ))
            })?;
            if !base_path.is_dataset_root {
                return Err(Error::internal(format!(
                    "base_path id {} is not a dataset root for deletion_file {:?}",
                    base_id, deletion_file
                )));
            }
            Ok(Some(base_path))
        }
        _ => Ok(None),
    }
}
pub(crate) enum BaseBinding {
    /// In the primary dataset's store with no base-specific override: reuse
    /// `TableState::object_store` directly.
    Primary,
    /// Open an object store for this base using the resolved params.
    /// Cross-store bases never inherit primary credentials.
    Open(Box<ObjectStoreParams>),
}

pub(crate) fn matching_base_params(
    uri: &str,
    base_store_params: Option<&HashMap<String, ObjectStoreParams>>,
) -> Result<Option<ObjectStoreParams>> {
    let Some(base_store_params) = base_store_params else {
        return Ok(None);
    };
    if let Some(exact) = base_store_params.get(uri) {
        return Ok(Some(exact.clone()));
    }
    // Aliases can normalize to the same path. Prefer the longer spelling,
    // then lexicographically greater spelling so map iteration cannot pick the grant.
    let mut best: Option<(usize, usize, &str, &ObjectStoreParams)> = None;
    for (prefix, params) in base_store_params {
        if let Some(specificity) = storage_prefix_match(prefix, uri)? {
            let candidate = (specificity, prefix.len(), prefix.as_str(), params);
            if best.is_none_or(|current| {
                (candidate.0, candidate.1, candidate.2) > (current.0, current.1, current.2)
            }) {
                best = Some(candidate);
            }
        }
    }
    Ok(best.map(|(_, _, _, params)| params.clone()))
}

impl TableState {
    /// Extract commit-free, ref-free [`TableStorage`] bindings sharing this
    /// state's resolved base store cache and metadata cache.
    pub fn to_storage(&self) -> TableStorage {
        TableStorage {
            object_store: self.object_store.clone(),
            uri: self.uri.clone(),
            base: self.base.clone(),
            metadata_cache: self.metadata_cache.clone(),
            store_registry: self.session.store_registry(),
            store_params: self.store_params.clone(),
            base_store_params: self.base_store_params.clone(),
            allow_external_blob_outside_bases: self.allow_external_blob_outside_bases,
            base_object_stores: self.base_object_stores.clone(),
        }
    }

    /// Validate that every registered base path in the manifest stays within the
    /// caller-authorized storage boundary.
    pub fn validate_base_paths(&self, manifest: &Manifest) -> Result<()> {
        self.to_storage().validate_base_paths(&manifest.base_paths)
    }

    pub fn store_params_for_base(&self, base_path: Option<&BasePath>) -> ObjectStoreParams {
        if let Some(bp) = base_path {
            if let Ok(Some(params)) =
                matching_base_params(&bp.path, self.base_store_params.as_deref())
            {
                return params;
            }
            if is_same_registered_base_authority(
                &self.uri,
                self.initial_storage_options(),
                &bp.path,
            )
            .unwrap_or(false)
            {
                let default_params = self.store_params.as_deref().cloned().unwrap_or_default();
                return match default_params.scoped_to_base(Some(bp.id)) {
                    Cow::Owned(scoped_params) => scoped_params,
                    Cow::Borrowed(_) => default_params,
                };
            }
            return independent_external_store_params(self.store_params.as_deref());
        }
        let default_params = self.store_params.as_deref().cloned().unwrap_or_default();
        match default_params.scoped_to_base(None) {
            Cow::Owned(scoped_params) => scoped_params,
            Cow::Borrowed(_) => default_params,
        }
    }

    /// Returns the initial storage options without triggering any refresh.
    ///
    /// For the latest refreshed options, use [`Self::latest_storage_options`].
    pub fn initial_storage_options(&self) -> Option<&HashMap<String, String>> {
        self.store_params
            .as_ref()
            .and_then(|params| params.storage_options())
    }

    /// Returns the storage options provider used when opening this dataset, if any.
    pub fn storage_options_provider(
        &self,
    ) -> Option<Arc<dyn lance_io::object_store::StorageOptionsProvider>> {
        self.store_params
            .as_ref()
            .and_then(|params| params.storage_options_accessor.as_ref())
            .and_then(|accessor| accessor.provider().cloned())
    }

    /// Returns the unified storage options accessor for this dataset, if any.
    ///
    /// The accessor handles both static and dynamic storage options with automatic
    /// caching and refresh. Use [`StorageOptionsAccessor::get_storage_options`] to
    /// get the latest options.
    pub fn storage_options_accessor(&self) -> Option<Arc<StorageOptionsAccessor>> {
        self.store_params
            .as_ref()
            .and_then(|params| params.get_accessor())
    }

    /// Returns the latest (possibly refreshed) storage options.
    ///
    /// If a dynamic storage options provider is configured, this will return
    /// the cached options if still valid, or fetch fresh options if expired.
    ///
    /// For the initial static options without refresh, use [`Self::initial_storage_options`].
    ///
    /// # Returns
    ///
    /// - `Ok(Some(options))` - Storage options are available (static or refreshed)
    /// - `Ok(None)` - No storage options were configured for this dataset
    /// - `Err(...)` - Error occurred while fetching/refreshing options from provider
    pub async fn latest_storage_options(&self) -> Result<Option<StorageOptions>> {
        // First check if we have an accessor (handles both static and dynamic options)
        if let Some(accessor) = self.storage_options_accessor() {
            let options = accessor.get_storage_options().await?;
            return Ok(Some(options));
        }

        // Fallback to initial storage options if no accessor
        Ok(self.initial_storage_options().cloned().map(StorageOptions))
    }

    pub fn data_dir(&self) -> Path {
        self.base.clone().join(DATA_DIR)
    }

    pub fn indices_dir(&self) -> Path {
        self.base.clone().join(INDICES_DIR)
    }

    pub fn transactions_dir(&self) -> Path {
        self.base.clone().join(TRANSACTIONS_DIR)
    }

    pub fn deletions_dir(&self) -> Path {
        self.base.clone().join(DELETIONS_DIR)
    }

    pub fn versions_dir(&self) -> Path {
        self.base.clone().join(VERSIONS_DIR)
    }

    /// Replace the primary store and discard base stores derived from the previous binding.
    pub fn set_object_store(
        &mut self,
        object_store: Arc<ObjectStore>,
        store_params: Option<ObjectStoreParams>,
    ) {
        self.object_store = object_store;
        self.clear_base_object_stores();
        self.clear_loaded_index_metadata();
        if let Some(store_params) = store_params {
            self.store_params = Some(Box::new(store_params));
        }
    }

    /// Discard resolved additional stores when their scope or bindings change.
    pub fn clear_base_object_stores(&mut self) {
        self.base_object_stores = Default::default();
    }
}

impl TableView<'_> {
    /// Extract commit-free, ref-free [`TableStorage`] bindings for this view.
    pub fn storage(&self) -> TableStorage {
        self.state.to_storage()
    }

    pub(crate) async fn unregistered_blob_target(
        &self,
        uri: &str,
    ) -> Result<(Arc<ObjectStore>, Path)> {
        self.storage().unregistered_blob_target(uri).await
    }

    #[doc(hidden)]
    pub fn blob_base_path(&self, base_id: Option<u32>) -> Result<Path> {
        self.storage()
            .blob_base_path(base_id, &self.manifest.base_paths)
    }

    /// Resolve the data directory for a given base_id.
    ///
    /// If `base_id` is `None`, returns the default data directory.
    pub fn data_file_dir_for_base(&self, base_id: Option<u32>) -> Result<Path> {
        self.storage()
            .data_file_dir_for_base(base_id, &self.manifest.base_paths)
    }

    /// Resolve the data file's object store and complete key without opening it.
    #[doc(hidden)]
    pub async fn resolve_data_file_location(
        &self,
        file: &DataFile,
    ) -> Result<(Arc<ObjectStore>, Path)> {
        self.storage()
            .resolve_data_file_location(file, &self.manifest.base_paths)
            .await
    }

    pub fn dataset_dir_for_deletion(&self, deletion_file: &DeletionFile) -> Result<Path> {
        self.storage()
            .dataset_dir_for_deletion(deletion_file, &self.manifest.base_paths)
    }

    /// Get the indices directory for a specific index, considering its base_id
    pub fn indice_files_dir(&self, index: &IndexMetadata) -> Result<Path> {
        self.storage()
            .indice_files_dir(index, &self.manifest.base_paths)
    }

    /// Resolve the object store for the primary dataset or an additional base.
    ///
    /// Pass `None` to get the primary dataset object store. Pass `Some(base_id)`
    /// when resolving a file whose metadata references an additional base.
    pub async fn object_store(&self, base_id: Option<u32>) -> Result<Arc<ObjectStore>> {
        self.storage()
            .object_store(base_id, &self.manifest.base_paths)
            .await
    }

    /// Return the current authorized storage binding if it has already been resolved.
    /// The primary store is available immediately. This lookup performs no provider I/O.
    ///
    /// ```
    /// # use lance_table_runtime::TableView;
    /// # fn inspect(view: &TableView<'_>, base_id: u32) -> Option<usize> {
    /// let store = view.resolved_object_store(Some(base_id))?;
    /// Some(store.io_parallelism())
    /// # }
    /// ```
    pub fn resolved_object_store(&self, base_id: Option<u32>) -> Option<Arc<ObjectStore>> {
        self.storage()
            .resolved_object_store(base_id, &self.manifest.base_paths)
    }

    /// Clone this dataset with extra object store wrappers applied to all read stores.
    ///
    /// The returned dataset uses the wrappers for the already-open primary object
    /// store and appends the same wrappers to the dataset-level and base-specific
    /// object store params used when additional base stores are opened later.
    pub fn with_object_store_wrappers(
        &self,
        wrappers: impl IntoIterator<Item = Arc<dyn WrappingObjectStore>>,
    ) -> Table {
        let wrappers = wrappers.into_iter().collect::<Vec<_>>();
        if wrappers.is_empty() {
            return self.to_table();
        }

        let mut cloned = self.to_table();
        // Each wrapper application defines a new store lifetime. Keep base
        // stores alive within the derived dataset without sharing stateful
        // provider layers (such as an AIMD throttle) with other scopes.
        cloned.state.clear_base_object_stores();
        cloned.state.clear_loaded_index_metadata();
        let mut object_store = self.state.object_store.as_ref().clone();
        for wrapper in &wrappers {
            object_store.apply_wrapper(wrapper.as_ref());
        }
        cloned.state.object_store = Arc::new(object_store);
        cloned.refs = Refs::new(
            cloned.state.object_store.clone(),
            cloned.state.commit_handler.clone(),
            cloned.branch_location(),
        );

        let store_params = self
            .state
            .store_params
            .as_deref()
            .cloned()
            .unwrap_or_default();
        cloned.state.store_params = Some(Box::new(append_object_store_wrappers(
            store_params,
            &wrappers,
        )));
        cloned.state.base_store_params =
            self.state
                .base_store_params
                .as_ref()
                .map(|base_store_params| {
                    Arc::new(
                        base_store_params
                            .iter()
                            .map(|(base_path, store_params)| {
                                (
                                    base_path.clone(),
                                    append_object_store_wrappers(store_params.clone(), &wrappers),
                                )
                            })
                            .collect(),
                    )
                });
        cloned
    }
}

fn independent_external_store_params(
    store_params: Option<&ObjectStoreParams>,
) -> ObjectStoreParams {
    ObjectStoreParams {
        object_store_wrapper: store_params.and_then(|params| params.object_store_wrapper.clone()),
        ..Default::default()
    }
}

fn append_object_store_wrappers(
    mut store_params: ObjectStoreParams,
    wrappers: &[Arc<dyn WrappingObjectStore>],
) -> ObjectStoreParams {
    let mut all_wrappers = Vec::with_capacity(
        store_params.object_store_wrapper.as_ref().map_or(0, |_| 1) + wrappers.len(),
    );
    if let Some(wrapper) = store_params.object_store_wrapper.take() {
        all_wrappers.push(wrapper);
    }
    all_wrappers.extend(wrappers.iter().cloned());
    store_params.object_store_wrapper = match all_wrappers.len() {
        0 => None,
        1 => all_wrappers.pop(),
        _ => Some(Arc::new(ChainedWrappingObjectStore::new(all_wrappers))),
    };
    store_params
}

/// Log base-scoped storage options (`base_<id>.<key>`) whose id does not
/// match any registered base path. Unregistered entries are ignored during
/// resolution. The open path logs at debug, since options may legitimately be
/// vended for bases the loaded version does not register; the write path logs
/// at warn, since ids are already assigned there and an unmatched id is much
/// more likely a mistake.
pub fn log_unregistered_base_scoped_options(
    store_params: Option<&ObjectStoreParams>,
    base_paths: &HashMap<u32, BasePath>,
    level: log::Level,
) {
    if !log::log_enabled!(level) {
        return;
    }
    let Some(options) = store_params.and_then(|params| params.storage_options()) else {
        return;
    };
    let unregistered = options
        .keys()
        .filter_map(|key| parse_base_scoped_key(key).map(|(id, _)| id))
        .filter(|id| !base_paths.contains_key(id))
        .collect::<BTreeSet<_>>();
    if !unregistered.is_empty() {
        log::log!(
            level,
            "Ignoring base-scoped storage options for unregistered base path ids: {:?}",
            unregistered
        );
    }
}

/// Whether anything at all lives under `prefix`. Stops at the first entry, so this stays
/// cheap even on a storage root holding millions of objects.
pub async fn has_any_entry(object_store: &ObjectStore, prefix: &Path) -> Result<bool> {
    match object_store.list(Some(prefix.clone())).try_next().await {
        Ok(entry) => Ok(entry.is_some()),
        // Local filesystems report a missing directory as an error where object stores
        // return an empty listing. Neither has anything to protect.
        Err(e) if e.is_not_found() => Ok(false),
        Err(e) => Err(e),
    }
}

#[cfg(all(test, feature = "azure"))]
mod tests {
    use super::*;
    use rstest::rstest;

    #[cfg(feature = "aws")]
    #[rstest]
    #[case::same_bucket("s3://bucket/orders", "s3://bucket/gen_1", true)]
    #[case::ddb_table("s3+ddb://bucket/orders", "s3://bucket/gen_1", true)]
    #[case::ddb_base("s3://bucket/orders", "s3+ddb://bucket/gen_1", true)]
    #[case::other_bucket("s3+ddb://bucket/orders", "s3://other/gen_1", false)]
    #[tokio::test]
    async fn s3_bases_share_the_primary_store_across_commit_schemes(
        #[case] table: &str,
        #[case] base: &str,
        #[case] shared: bool,
    ) {
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("region".into(), "us-east-1".into()),
                    ("aws_access_key_id".into(), "key".into()),
                    ("aws_secret_access_key".into(), "secret".into()),
                ]),
            ))),
            ..Default::default()
        };
        let registry = Arc::new(ObjectStoreRegistry::default());
        let (store, root) = ObjectStore::from_uri_and_params(registry.clone(), table, &params)
            .await
            .unwrap();
        let storage = TableStorage::simple(store, root, table)
            .with_store_registry(registry)
            .with_store_params(params);
        let base = BasePath::new(1, base.into(), None, false);
        assert_eq!(storage.shares_primary_store(&base).unwrap(), shared);
    }

    #[tokio::test]
    async fn explicit_azure_base_ignores_scoped_account_override() {
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("account_name".into(), "account-a".into()),
                    ("base_7.account_name".into(), "account-b".into()),
                ]),
            ))),
            ..Default::default()
        };
        let owner = "az://container/orders";
        let registry = Arc::new(ObjectStoreRegistry::default());
        let (store, root) = ObjectStore::from_uri_and_params(registry.clone(), owner, &params)
            .await
            .unwrap();
        let storage = TableStorage::simple(store, root, owner)
            .with_store_registry(registry)
            .with_store_params(params.clone());
        let base = BasePath::new(7, "az://container/orders/_blobs".into(), None, false);
        assert!(
            storage
                .nested_managed_base_error(&base)
                .await
                .unwrap()
                .is_none()
        );

        let storage = storage.with_base_store_params(HashMap::from([(base.path.clone(), params)]));
        assert!(
            storage
                .nested_managed_base_error(&base)
                .await
                .unwrap()
                .is_some()
        );
    }

    #[rstest]
    #[case::same_account(
        "abfss://container@account.dfs.core.windows.net/orders/_blobs",
        None,
        true
    )]
    #[case::different_account(
        "abfss://container@other.dfs.core.windows.net/orders/_blobs",
        None,
        false
    )]
    #[case::abfs(
        "abfs://container@account.dfs.core.windows.net/orders/_blobs",
        None,
        true
    )]
    #[case::azure("azure://container/orders/_blobs", None, true)]
    #[case::scoped_account("az://container/orders/_blobs", Some("base_7.account_name"), false)]
    #[case::another_base("az://container/orders/_blobs", Some("base_8.account_name"), true)]
    #[tokio::test]
    async fn managed_azure_base_identity(
        #[case] uri: &str,
        #[case] override_key: Option<&str>,
        #[case] nested: bool,
    ) {
        let mut options = HashMap::from([("account_name".into(), "account".into())]);
        if let Some(key) = override_key {
            options.insert(key.into(), "other".into());
        }
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            ..Default::default()
        };
        let owner = "az://container/orders";
        let registry = Arc::new(ObjectStoreRegistry::default());
        let (store, root) = ObjectStore::from_uri_and_params(registry.clone(), owner, &params)
            .await
            .unwrap();
        let storage = TableStorage::simple(store, root, owner)
            .with_store_registry(registry)
            .with_store_params(params);
        let base = BasePath::new(7, uri.into(), None, false);
        assert_eq!(
            storage
                .nested_managed_base_error(&base)
                .await
                .unwrap()
                .is_some(),
            nested
        );
        if !uri.starts_with("az:") {
            assert!(storage.resolve_base_binding(&base).is_err());
        }
    }
}
