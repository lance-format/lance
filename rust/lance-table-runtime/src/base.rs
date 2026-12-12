// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use futures::TryStreamExt;
use lance_core::{Error, Result};
use lance_io::object_store::{
    ChainedWrappingObjectStore, ObjectStore, ObjectStoreParams, StorageOptions,
    StorageOptionsAccessor, WrappingObjectStore, is_local_storage_uri, normalized_storage_location,
    parse_base_scoped_key, storage_prefix_match,
};
use lance_table::format::{BasePath, DataFile, DeletionFile, IndexMetadata, Manifest};
use lance_table::io::{commit::VERSIONS_DIR, deletion::DELETIONS_DIR};
use object_store::path::Path;

use lance_io::object_store::storage_options::{BaseGrantOrigin, registered_base_storage_options};

use crate::paths::{DATA_DIR, INDICES_DIR, TRANSACTIONS_DIR};
use crate::refs::Refs;
use crate::{Table, TableState, TableView};

enum BaseBinding<'a> {
    Primary(Path),
    External(Option<&'a ObjectStoreParams>),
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

pub(crate) fn matching_base_params<'a>(
    uri: &str,
    bindings: Option<&'a HashMap<String, ObjectStoreParams>>,
) -> Result<Option<&'a ObjectStoreParams>> {
    let Some(bindings) = bindings else {
        return Ok(None);
    };
    let mut best = None;
    let mut ambiguous = false;
    let mut binding_error: Option<(&str, Error)> = None;
    for (prefix, params) in bindings {
        let components = match storage_prefix_match(prefix, uri, params.storage_options()) {
            Ok(Some(components)) => components,
            Ok(None) => continue,
            Err(error) => {
                // A valid grant for this target can coexist with a conflicting
                // grant for another revision. Keep the error if none applies.
                if binding_error
                    .as_ref()
                    .is_none_or(|(previous, _)| prefix.as_str() < *previous)
                {
                    binding_error = Some((prefix, error));
                }
                continue;
            }
        };
        let specificity = (components, prefix == uri);
        match best {
            Some((best_specificity, _)) if best_specificity > specificity => {}
            Some((best_specificity, _)) if best_specificity == specificity => ambiguous = true,
            _ => {
                best = Some((specificity, params));
                ambiguous = false;
            }
        }
    }
    if ambiguous {
        return Err(Error::invalid_input(format!(
            "Multiple equally specific base_store_params bindings match {uri}"
        )));
    }
    match (best, binding_error) {
        (Some((_, params)), _) => Ok(Some(params)),
        (None, Some((_, error))) => Err(error),
        (None, None) => Ok(None),
    }
}

/// Carry the static options a writer addressed to this explicitly registered
/// base. Primary credentials and refresh providers stay with the primary store.
pub(crate) fn read_params_for_registered_write_base(
    store_params: Option<&ObjectStoreParams>,
    base_id: u32,
) -> ObjectStoreParams {
    let options = store_params
        .and_then(ObjectStoreParams::storage_options)
        .map(|options| registered_base_storage_options(options, base_id))
        .unwrap_or_default();
    ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(
            StorageOptionsAccessor::with_static_options(options)
                .with_base_grant_origin(BaseGrantOrigin::Registered(base_id)),
        )),
        ..Default::default()
    }
}

impl TableState {
    fn base_binding(&self, refs: &Refs, uri: &str) -> Result<BaseBinding<'_>> {
        let root = refs.storage_root();
        if !is_local_storage_uri(&root.uri) && is_local_storage_uri(uri) {
            return Err(Error::invalid_input(format!(
                "Remote dataset {} cannot read local storage at {uri}",
                root.uri
            )));
        }
        let options = self.initial_storage_options();
        let (scheme, authority, prefix) = normalized_storage_location(&root.uri, options)?;
        if let Ok((base_scheme, base_authority, path)) = normalized_storage_location(uri, options)
            && scheme == base_scheme
            && authority == base_authority
            && let Some(suffix) = path.prefix_match(&prefix)
        {
            let path = suffix.fold(root.path.clone(), Path::join);
            return Ok(BaseBinding::Primary(path));
        }
        if let Some(params) = matching_base_params(uri, self.base_store_params.as_deref())? {
            return Ok(BaseBinding::External(Some(params)));
        }
        if self.allow_external_blob_outside_bases {
            return Ok(BaseBinding::External(None));
        }
        Err(Error::invalid_input(format!(
            "Storage base {uri} is outside dataset {}; authorize its prefix with base_store_params. \
             Starting in Lance v16, registered bases outside the table root, including shallow clone \
             sources, require an explicit prefix grant by default. \
             For physical branch paths, open the table root URI with a branch selector. \
             For trusted legacy tables, set allow_external_blob_outside_bases in the read parameters.",
            root.uri
        )))
    }

    pub(crate) fn validate_base_paths(&self, refs: &Refs, manifest: &Manifest) -> Result<()> {
        for base in manifest.base_paths.values() {
            self.base_binding(refs, &base.path)?;
        }
        Ok(())
    }

    pub fn store_params_for_base(
        &self,
        base_path: Option<&lance_table::format::BasePath>,
    ) -> ObjectStoreParams {
        // Base-specific bindings are exact ObjectStoreParams keyed by
        // `BasePath.path` and are used as-is. Otherwise the dataset-level
        // default params are resolved for the base scope: `base_<id>.<key>`
        // storage options overlay the shared defaults for that base.
        if let Some(params) = base_path.and_then(|base_path| {
            self.base_store_params
                .as_ref()
                .and_then(|params| params.get(&base_path.path))
        }) {
            return params.clone();
        }
        let default_params = self.store_params.as_deref().cloned().unwrap_or_default();
        match default_params.scoped_to_base(base_path.map(|base_path| base_path.id)) {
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
        self.set_session(self.session.clone());
        if let Some(store_params) = store_params {
            self.store_params = Some(Box::new(store_params));
        }
    }

    /// Add read grants and invalidate stores whose binding changed.
    #[doc(hidden)]
    pub fn merge_base_store_params(&mut self, params: HashMap<String, ObjectStoreParams>) {
        if !params.is_empty() {
            let mut bindings = self.base_store_params.take().unwrap_or_default();
            let previous = bindings.clone();
            Arc::make_mut(&mut bindings).extend(params);
            self.retain_memory_base_stores(|uri| {
                matches!(
                    (matching_base_params(uri, Some(&previous)), matching_base_params(uri, Some(&bindings))),
                    (Ok(Some(old)), Ok(Some(new))) if old == new
                )
            });
            self.base_store_params = Some(bindings);
        }
    }

    // Native memory stores own their data. Invalidating a cached store would
    // drop the files themselves. Access still goes through base_binding.
    pub(crate) fn retain_memory_base_stores(&mut self, keep: impl Fn(&str) -> bool) {
        let mut stores = HashMap::new();
        for (uri, cell) in self.base_object_stores.lock().unwrap().iter() {
            if cell.get().is_some_and(|store| store.is_ephemeral_memory()) && keep(uri) {
                stores.insert(uri.clone(), cell.clone());
            }
        }
        self.base_object_stores = Arc::new(std::sync::Mutex::new(stores));
    }

    /// Carry live memory stores alongside the source grants for shared files.
    #[doc(hidden)]
    pub fn inherit_memory_base_stores(
        &mut self,
        source: TableView<'_>,
        manifest: &Manifest,
    ) -> Result<()> {
        let primary = &source.state.object_store;
        let resolved = source.state.base_object_stores.lock().unwrap();
        if resolved.is_empty() && !primary.is_ephemeral_memory() {
            return Ok(());
        }
        let mut stores = HashMap::new();
        for base in manifest.base_paths.values() {
            // The source's primary directory becomes a base in a shallow clone.
            if primary.is_ephemeral_memory()
                && let BaseBinding::Primary(path) =
                    source.state.base_binding(source.refs, &base.path)?
            {
                let store = primary.clone().scoped_to(&path)?;
                stores.insert(
                    base.path.clone(),
                    Arc::new(tokio::sync::OnceCell::from(store)),
                );
            } else if let Some(cell) = resolved.get(&base.path)
                && cell.get().is_some_and(|store| store.is_ephemeral_memory())
            {
                stores.insert(base.path.clone(), cell.clone());
            }
        }
        self.base_object_stores = Arc::new(std::sync::Mutex::new(stores));
        Ok(())
    }

    /// Discard resolved additional stores when their scope or bindings change.
    pub fn clear_base_object_stores(&mut self) {
        self.base_object_stores = Default::default();
    }
}

impl TableView<'_> {
    #[doc(hidden)]
    pub fn blob_base_path(&self, base_id: Option<u32>) -> Result<Path> {
        match base_id {
            Some(id) => {
                let base = self.manifest.base_paths.get(&id).ok_or_else(|| {
                    Error::invalid_input(format!("Blob references unknown base_id {id}"))
                })?;
                self.bound_base_path(base)
            }
            None => Ok(self.state.base.clone()),
        }
    }

    /// Identify the grant a retained snapshot will use to read this base.
    #[doc(hidden)]
    pub fn retention_base_grant(&self, base: &BasePath) -> Result<BaseGrantOrigin> {
        Ok(match self.state.base_binding(self.refs, &base.path)? {
            BaseBinding::Primary(_) | BaseBinding::External(None) => BaseGrantOrigin::Explicit,
            BaseBinding::External(Some(params)) => params
                .storage_options_accessor
                .as_ref()
                .map_or(BaseGrantOrigin::Explicit, |a| a.base_grant_origin()),
        })
    }

    /// Parameters of the store selected by the base reader, including prefix grants.
    #[doc(hidden)]
    pub fn bound_base_store_params(&self, base: &BasePath) -> Result<Option<&ObjectStoreParams>> {
        Ok(match self.state.base_binding(self.refs, &base.path)? {
            BaseBinding::Primary(_) => self.state.store_params.as_deref(),
            BaseBinding::External(params) => params,
        })
    }

    /// Store parameters for files shared by a caller-requested clone.
    #[doc(hidden)]
    pub fn clone_base_store_params(&self, base: &BasePath) -> Result<ObjectStoreParams> {
        let mut params = self
            .bound_base_store_params(base)?
            .cloned()
            .unwrap_or_default();
        if let Some(accessor) = params.storage_options_accessor.as_ref()
            && accessor.base_grant_origin() != BaseGrantOrigin::Explicit
        {
            // A copied source grant is independent of the target namespace.
            let options = accessor
                .initial_storage_options()
                .cloned()
                .unwrap_or_default();
            params.storage_options_accessor = Some(Arc::new(
                StorageOptionsAccessor::with_static_options(options),
            ));
        }
        Ok(params)
    }

    fn bound_base_path(&self, base: &BasePath) -> Result<Path> {
        match self.state.base_binding(self.refs, &base.path)? {
            BaseBinding::Primary(path) => Ok(path),
            BaseBinding::External(_) => base.extract_path(self.state.session.store_registry()),
        }
    }

    pub(crate) async fn unregistered_blob_target(
        &self,
        uri: &str,
    ) -> Result<(Arc<ObjectStore>, Path)> {
        match self.state.base_binding(self.refs, uri)? {
            BaseBinding::Primary(path) => Ok((self.state.object_store.for_external_blobs(), path)),
            BaseBinding::External(params) => {
                let default_params = ObjectStoreParams::default();
                let params = params.unwrap_or(&default_params);
                let registry = self.state.session.store_registry();
                let (store, path) =
                    ObjectStore::from_uri_and_params_for_authorized_read(registry, uri, params)
                        .await?;
                Ok((store.for_external_blobs(), path))
            }
        }
    }

    pub(crate) async fn base_object_store(
        &self,
        base_id: u32,
        initial_memory_store: Option<Arc<ObjectStore>>,
    ) -> Result<Arc<ObjectStore>> {
        let base_path = self.manifest.base_paths.get(&base_id).ok_or_else(|| {
            Error::invalid_input(format!("Dataset base path with ID {} not found", base_id))
        })?;
        let store_params = match self.state.base_binding(self.refs, &base_path.path)? {
            BaseBinding::Primary(_) => return Ok(self.state.object_store.clone()),
            BaseBinding::External(params) => params.cloned().unwrap_or_default(),
        };

        let cell = {
            let mut stores = self.state.base_object_stores.lock().unwrap();
            stores.entry(base_path.path.clone()).or_default().clone()
        };
        let store = cell
            .get_or_try_init(|| async {
                // A registered grant omits the primary connection defaults.
                // On first use keep the writer's live memory files without
                // copying those defaults into the grant. Explicit grants and
                // request wrappers must resolve through their own bindings.
                if let Some(store) = initial_memory_store
                    && store_params.object_store_wrapper.is_none()
                    && matches!(
                        store_params
                            .storage_options_accessor
                            .as_ref()
                            .map(|a| a.base_grant_origin()),
                        Some(BaseGrantOrigin::Registered(_))
                    )
                {
                    return Ok(store);
                }
                // Wrappers define a request or execution scope. Keep the
                // fully resolved store in this dataset's OnceCell, but do not
                // also put it in the global registry: provider-local state
                // such as GCS AIMD token buckets must not cross that scope.
                let (store, _) = if store_params.object_store_wrapper.is_some() {
                    ObjectStore::from_uri_and_params_for_table_uncached(
                        self.state.session.store_registry(),
                        &base_path.path,
                        &store_params,
                    )
                    .await?
                } else {
                    ObjectStore::from_uri_and_params_for_table(
                        self.state.session.store_registry(),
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
    pub fn data_file_dir_for_base(&self, base_id: Option<u32>) -> Result<Path> {
        match base_id {
            Some(base_id) => {
                let base_path = self.manifest.base_paths.get(&base_id).ok_or_else(|| {
                    Error::invalid_input(format!("base_path id {} not found", base_id))
                })?;
                let path = self.bound_base_path(base_path)?;
                if base_path.is_dataset_root {
                    Ok(path.join(DATA_DIR))
                } else {
                    Ok(path)
                }
            }
            None => Ok(self.state.base.clone().join(DATA_DIR)),
        }
    }

    /// Resolve the data file's object store and complete key without opening it.
    #[doc(hidden)]
    pub async fn resolve_data_file_location(
        &self,
        file: &DataFile,
    ) -> Result<(Arc<ObjectStore>, Path)> {
        let directory = self.data_file_dir_for_base(file.base_id)?;
        let store = self.object_store(file.base_id).await?;
        let path = file.path_in(directory, &store);
        Ok((store, path))
    }

    pub fn dataset_dir_for_deletion(&self, deletion_file: &DeletionFile) -> Result<Path> {
        match deletion_base(&self.manifest.base_paths, deletion_file)? {
            Some(base_path) => self.bound_base_path(base_path),
            None => Ok(self.state.base.clone()),
        }
    }

    /// Get the indices directory for a specific index, considering its base_id
    pub fn indice_files_dir(&self, index: &IndexMetadata) -> Result<Path> {
        match index.base_id.as_ref() {
            Some(base_id) => {
                let base_paths = &self.manifest.base_paths;
                let base_path = base_paths.get(base_id).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "base_path id {} not found for index {}",
                        base_id, index.uuid
                    ))
                })?;
                let path = self.bound_base_path(base_path)?;
                if base_path.is_dataset_root {
                    Ok(path.join(INDICES_DIR))
                } else {
                    // For non-dataset-root base paths, we assume the path already points to the indices directory
                    Ok(path)
                }
            }
            None => Ok(self.state.base.clone().join(INDICES_DIR)),
        }
    }

    /// Resolve the object store for the primary dataset or an additional base.
    ///
    /// Pass `None` to get the primary dataset object store. Pass `Some(base_id)`
    /// when resolving a file whose metadata references an additional base.
    pub async fn object_store(&self, base_id: Option<u32>) -> Result<Arc<ObjectStore>> {
        match base_id {
            Some(base_id) => self.base_object_store(base_id, None).await,
            None => Ok(self.state.object_store.clone()),
        }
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
        let Some(base_id) = base_id else {
            return Some(self.state.object_store.clone());
        };
        let base_path = self.manifest.base_paths.get(&base_id)?;
        match self.state.base_binding(self.refs, &base_path.path).ok()? {
            BaseBinding::Primary(_) => Some(self.state.object_store.clone()),
            BaseBinding::External(_) => self
                .state
                .base_object_stores
                .lock()
                .ok()?
                .get(&base_path.path)?
                .get()
                .cloned(),
        }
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
        cloned.state.retain_memory_base_stores(|_| true);
        for cell in cloned.state.base_object_stores.lock().unwrap().values_mut() {
            let mut store = cell.get().unwrap().as_ref().clone();
            for wrapper in &wrappers {
                store.apply_wrapper(wrapper.as_ref());
            }
            *cell = Arc::new(tokio::sync::OnceCell::from(Arc::new(store)));
        }
        cloned.state.clear_loaded_index_metadata();
        let mut object_store = self.state.object_store.as_ref().clone();
        for wrapper in &wrappers {
            object_store.apply_wrapper(wrapper.as_ref());
        }
        cloned.state.object_store = Arc::new(object_store);
        cloned.refs.rebind(
            cloned.state.object_store.clone(),
            cloned.state.commit_handler.clone(),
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
