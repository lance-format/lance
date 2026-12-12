// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    borrow::Cow,
    collections::HashMap,
    sync::{
        Arc, Mutex, RwLock, Weak,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

use object_store::path::Path;
use url::Url;

use crate::object_store::WrappingObjectStore;
use crate::object_store::uri_to_url;
use crate::scheduler::SchedulerErrorMode;

use super::{ObjectStore, ObjectStoreParams, StorageOptions, tracing::ObjectStoreTracingExt};
use lance_core::error::{Error, LanceOptionExt, Result};

#[cfg(feature = "aws")]
pub mod aws;
#[cfg(feature = "azure")]
pub mod azure;
#[cfg(feature = "gcp")]
pub mod gcp;
#[cfg(feature = "goosefs")]
pub mod goosefs;
#[cfg(feature = "huggingface")]
pub mod huggingface;
pub mod local;
pub mod memory;
#[cfg(any(
    feature = "aws",
    feature = "azure",
    feature = "gcp",
    feature = "goosefs",
    feature = "huggingface",
    feature = "oss",
    feature = "tencent",
    feature = "tos"
))]
pub(in crate::object_store) mod opendal;
#[cfg(feature = "oss")]
pub mod oss;
pub mod shared_memory;
#[cfg(feature = "tencent")]
pub mod tencent;
#[cfg(feature = "tos")]
pub mod tos;

/// Store policy for publishing new manifest versions.
///
/// See [`ObjectStoreProvider::commit_handler`] to select a policy at registration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CommitHandlerType {
    /// Create the manifest atomically only if the version does not exist.
    #[default]
    ConditionalPut,
    /// Publish the staged manifest with an atomic rename only if the version
    /// does not exist. Used by the Windows filesystem provider.
    Rename,
    /// Refuse uncoordinated writes to Tencent COS, where conditional creation
    /// depends on the bucket's versioning history.
    TencentCos,
    /// Overwrite the manifest without a concurrency check. The deployment must
    /// enforce a single writer across all clients to avoid losing updates.
    Unsafe,
}

#[lance_derive::async_trait]
pub trait ObjectStoreProvider: std::fmt::Debug + Sync + Send {
    async fn new_store(&self, base_path: Url, params: &ObjectStoreParams) -> Result<ObjectStore>;

    /// Build a store for an authorized table or base read.
    ///
    /// Providers whose resolved target can drift across credential refreshes
    /// (such as unpinned Hugging Face stores) can override this to pin the
    /// initial revision.
    async fn new_store_for_authorized_read(
        &self,
        base_path: Url,
        params: &ObjectStoreParams,
    ) -> Result<ObjectStore> {
        self.new_store(base_path, params).await
    }

    /// Override the default commit policy for stores built by this provider.
    ///
    /// `None` keeps the policy of the constructed store, or uses
    /// [`CommitHandlerType::ConditionalPut`] when it has none. An explicit
    /// caller-supplied commit handler or external coordinator takes precedence.
    /// Providers may return `Some(CommitHandlerType::Unsafe)` for a backend
    /// without atomic publication when all writes are externally serialized.
    fn commit_handler(&self) -> Option<CommitHandlerType> {
        None
    }

    /// Extract the path relative to the base of the store.
    ///
    /// For example, in S3 the path is relative to the bucket. So a URL of
    /// `s3://bucket/path/to/file` would return `path/to/file`.
    ///
    /// Meanwhile, for a file store, the path is relative to the filesystem root.
    /// So a URL of `file:///path/to/file` would return `/path/to/file`.
    fn extract_path(&self, url: &Url) -> Result<Path> {
        // url.path() returns a percent-encoded string (per the WHATWG URL spec).
        // Path::from_url_path decodes it first so the Path internal representation
        // holds the raw UTF-8 string. This prevents double-encoding when the
        // object store client later percent-encodes the path for HTTP requests.
        Path::from_url_path(url.path()).map_err(|e| {
            Error::invalid_input(format!("Invalid path in URL '{}': {}", url.path(), e))
        })
    }

    /// Calculate the unique prefix that should be used for this object store.
    ///
    /// For object stores that don't have the concept of buckets, this will just be something like
    /// 'file' or 'memory'.
    ///
    /// In object stores where all bucket names are unique, like s3, this will be
    /// simply 's3$my_bucket_name' or similar.
    ///
    /// In Azure, only the combination of (account name, container name) is unique, so
    /// this will be something like 'az$account_name@container'
    ///
    /// Providers should override this if they have special requirements like Azure's.
    fn calculate_object_store_prefix(
        &self,
        url: &Url,
        _storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        Ok(format!("{}${}", url.scheme(), url.authority()))
    }

    /// Calculate the prefix used to decide whether an absolute URI belongs to a
    /// store configured with the given storage options.
    ///
    /// Unlike [`Self::calculate_object_store_prefix`], options that describe a
    /// different scope of the same store return `Ok(None)` instead of an error.
    /// This lets a base search skip unrelated bases, such as a different pinned
    /// revision, while keeping malformed URIs and genuinely invalid
    /// configurations as errors.
    fn calculate_object_store_prefix_for_match(
        &self,
        url: &Url,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<Option<String>> {
        self.calculate_object_store_prefix(url, storage_options)
            .map(Some)
    }

    /// Compare the destination selected by two configurations for the same URL.
    /// Providers that select the destination from storage options must include
    /// those choices here before an authorized read can inherit credentials.
    #[doc(hidden)]
    fn has_same_read_authority(
        &self,
        url: &Url,
        primary: &HashMap<String, String>,
        scoped: &HashMap<String, String>,
    ) -> Result<bool> {
        let primary = self.calculate_object_store_prefix_for_match(url, Some(primary))?;
        let scoped = self.calculate_object_store_prefix_for_match(url, Some(scoped))?;
        Ok(primary.is_some() && primary == scoped)
    }

    /// Whether refreshed options can change the destination of an open store.
    #[doc(hidden)]
    fn refreshes_read_authority(&self) -> bool {
        false
    }
}

#[derive(Debug)]
pub(super) struct InheritedReadAuthority {
    provider: Arc<dyn ObjectStoreProvider>,
    url: Url,
}

impl InheritedReadAuthority {
    pub(super) fn validate(
        &self,
        base_id: u32,
        primary: &HashMap<String, String>,
        scoped: &HashMap<String, String>,
    ) -> Result<()> {
        if primary == scoped
            || self
                .provider
                .has_same_read_authority(&self.url, primary, scoped)?
        {
            return Ok(());
        }
        Err(Error::invalid_input(format!(
            "Storage options for base {base_id} at '{}' change its storage authority. \
             Supply independent options via `base_store_params`.",
            self.url,
        )))
    }
}

/// Default smallest cache size at which [`ObjectStoreRegistry::get_store()`]
/// sweeps out dead entries; see [`ObjectStoreRegistry::set_min_prune_threshold()`].
pub const DEFAULT_MIN_PRUNE_THRESHOLD: usize = 64;

/// Statistics for the object store registry cache.
#[derive(Debug, Clone, Default)]
pub struct ObjectStoreRegistryStats {
    /// Number of cache hits (store was already cached and reused).
    pub hits: u64,
    /// Number of cache misses (new store had to be created).
    pub misses: u64,
    /// Number of currently active object stores in the cache.
    pub active_stores: usize,
}

/// Serializes the builds of one cached store key.
type BuildLock = Arc<tokio::sync::Mutex<()>>;

// A weak reference keeps the provider's allocation, so a replacement cannot
// reuse its address while an old cache entry or in-flight build still holds
// the key, yet a stale key does not keep the replaced provider alive.
#[derive(Clone, Debug)]
struct ProviderIdentity(Weak<dyn ObjectStoreProvider>);

impl PartialEq for ProviderIdentity {
    fn eq(&self, other: &Self) -> bool {
        Weak::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for ProviderIdentity {}

impl std::hash::Hash for ProviderIdentity {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&self.0.as_ptr().cast::<()>(), state);
    }
}

/// Identity of one cached object store.
///
/// The storage options accessor is represented by its scoped `accessor_id()`
/// rather than by the `Arc` itself. Keeping the `Arc` here would let the maps
/// retain everything the accessor owns, including a namespace client and its
/// session, which in turn owns this registry. The full params still drive the
/// actual build; only the cache key strips the accessor.
///
/// The provider identity keeps a store built by a replaced provider from
/// serving opens that resolve to its replacement.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ObjectStoreCacheKey {
    provider: ProviderIdentity,
    cache_path: String,
    params: ObjectStoreParams,
    accessor_id: Option<String>,
    scheduler_error_mode: SchedulerErrorMode,
    pin_default_revision: bool,
}

impl ObjectStoreCacheKey {
    fn new(
        provider: &Arc<dyn ObjectStoreProvider>,
        cache_path: String,
        params: &ObjectStoreParams,
        scheduler_error_mode: SchedulerErrorMode,
        pin_default_revision: bool,
    ) -> Self {
        let mut params = params.clone();
        let accessor_id = params
            .storage_options_accessor
            .take()
            .map(|accessor| accessor.accessor_id());
        Self {
            provider: ProviderIdentity(Arc::downgrade(provider)),
            cache_path,
            params,
            accessor_id,
            scheduler_error_mode,
            pin_default_revision,
        }
    }
}

/// A registry of object store providers.
///
/// Use [`Self::default()`] to create one with the available default providers.
/// This includes (depending on features enabled):
/// - `memory`: An in-memory object store.
/// - `file`: A local file object store, with optimized code paths.
/// - `file-object-store`: A local file object store that uses the ObjectStore API,
///   for all operations. Used for testing with ObjectStore wrappers.
/// - `file+uring`: A local file object store using io_uring (Linux only).
/// - `file+direct` is **not** registered by default. It is a local file object store
///   that reads with `O_DIRECT`, bypassing the page cache (Linux only); opt in with
///   `registry.insert("file+direct", Arc::new(local::FileStoreProvider))`.
/// - `s3`: An S3 object store.
/// - `s3+ddb`: An S3 object store with DynamoDB for metadata.
/// - `az`: An Azure Blob Storage object store.
/// - `gs`: A Google Cloud Storage object store.
/// - `tos`: A Volcengine TOS object store.
///
/// Use [`Self::empty()`] to create an empty registry, with no providers registered.
///
/// The registry also caches object stores that are currently in use. It holds
/// weak references to the object stores, so they are not held onto. Entries
/// whose object store is no longer in use are removed by
/// [`Self::active_stores()`], when [`Self::get_store()`] looks up the same key
/// again, and in bulk once the cache outgrows its live entries (see
/// [`Self::get_store()`]), so a long-lived registry that sees many distinct
/// keys (e.g. one per namespace table) stays bounded.
#[derive(Debug)]
pub struct ObjectStoreRegistry {
    providers: RwLock<HashMap<String, Arc<dyn ObjectStoreProvider>>>,
    // Cache of object stores currently in use. We use a weak reference so the
    // cache itself doesn't keep them alive if no object store is actually using
    // it.
    active_stores: RwLock<HashMap<ObjectStoreCacheKey, Weak<ObjectStore>>>,
    // Held by `get_store` while it builds the store for a key, so concurrent
    // cold calls for that key wait for one build instead of each making one.
    building: Mutex<HashMap<ObjectStoreCacheKey, BuildLock>>,
    // Floor for `prune_threshold`; 0 disables the sweep.
    min_prune_threshold: AtomicUsize,
    // Cache size at which `get_store` sweeps out dead entries before inserting.
    prune_threshold: AtomicUsize,
    // Cache statistics
    hits: AtomicU64,
    misses: AtomicU64,
}

impl ObjectStoreRegistry {
    /// Create a new registry with no providers registered.
    ///
    /// Typically, you want to use [`Self::default()`] instead, so you get the
    /// default providers.
    pub fn empty() -> Self {
        Self {
            providers: RwLock::new(HashMap::new()),
            active_stores: RwLock::new(HashMap::new()),
            building: Mutex::new(HashMap::new()),
            min_prune_threshold: AtomicUsize::new(DEFAULT_MIN_PRUNE_THRESHOLD),
            prune_threshold: AtomicUsize::new(DEFAULT_MIN_PRUNE_THRESHOLD),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Remove providers before sharing this registry with a session.
    ///
    /// Consuming `self` prevents races with in-flight store creation. All cached
    /// store bindings are discarded so re-registering a scheme cannot resurrect
    /// an earlier provider's store, even when schemes share a cache prefix.
    /// Existing store handles held by callers remain usable; this is a
    /// construction-time restriction, not revocation of issued handles.
    /// Unknown schemes are ignored. Returns an error if a registry lock is poisoned.
    ///
    /// ```
    /// use lance_io::object_store::ObjectStoreRegistry;
    /// # fn configured() -> lance_core::Result<()> {
    /// let registry = ObjectStoreRegistry::default()
    ///     .without_providers(["file", "file-object-store", "file+uring"])?;
    /// assert!(registry.get_provider("file").is_none());
    /// assert!(registry.get_provider("memory").is_some());
    /// # Ok(())
    /// # }
    /// ```
    pub fn without_providers(
        mut self,
        schemes: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> Result<Self> {
        let providers = self.providers.get_mut().ok().expect_ok()?;
        for scheme in schemes {
            providers.remove(scheme.as_ref());
        }
        self.active_stores.get_mut().ok().expect_ok()?.clear();
        self.building.get_mut().ok().expect_ok()?.clear();
        Ok(self)
    }

    /// Set the smallest cache size at which [`Self::get_store()`] sweeps out
    /// dead entries (default [`DEFAULT_MIN_PRUNE_THRESHOLD`]); `0` disables the
    /// sweep. Applies to the whole registry, i.e. to every dataset sharing the
    /// session. Also settable per call through the
    /// [`OBJECT_STORE_CACHE_PRUNE_THRESHOLD_OPTION`] storage option, e.g. from
    /// the storage options a namespace returns in `describe_table`.
    ///
    /// [`OBJECT_STORE_CACHE_PRUNE_THRESHOLD_OPTION`]: crate::object_store::OBJECT_STORE_CACHE_PRUNE_THRESHOLD_OPTION
    pub fn set_min_prune_threshold(&self, threshold: usize) {
        self.min_prune_threshold.store(threshold, Ordering::Relaxed);
        self.prune_threshold.store(threshold, Ordering::Relaxed);
    }

    /// Get the object store provider for a given scheme.
    pub fn get_provider(&self, scheme: &str) -> Option<Arc<dyn ObjectStoreProvider>> {
        self.providers
            .read()
            .expect("ObjectStoreRegistry lock poisoned")
            .get(scheme)
            .cloned()
    }

    /// Get a list of all active object stores.
    ///
    /// Calling this will also clean up any weak references to object stores that
    /// are no longer valid.
    pub fn active_stores(&self) -> Vec<Arc<ObjectStore>> {
        let mut found_inactive = false;
        let output = self
            .active_stores
            .read()
            .expect("ObjectStoreRegistry lock poisoned")
            .values()
            .filter_map(|weak| match weak.upgrade() {
                Some(store) => Some(store),
                None => {
                    found_inactive = true;
                    None
                }
            })
            .collect();

        if found_inactive {
            // Clean up the cache by removing any weak references that are no longer valid
            let mut cache_lock = self
                .active_stores
                .write()
                .expect("ObjectStoreRegistry lock poisoned");
            cache_lock.retain(|_, weak| weak.upgrade().is_some());
        }
        output
    }

    /// Get cache statistics for monitoring and debugging.
    ///
    /// Returns the number of cache hits, misses, and currently active stores.
    /// This is useful for detecting configuration issues that cause excessive
    /// cache misses (e.g., storage options that vary per-request).
    pub fn stats(&self) -> ObjectStoreRegistryStats {
        let active_stores = self
            .active_stores
            .read()
            .map(|s| s.values().filter(|w| w.strong_count() > 0).count())
            .unwrap_or(0);
        ObjectStoreRegistryStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            active_stores,
        }
    }

    fn scheme_not_found_error(&self, scheme: &str) -> Error {
        let mut message = format!("No object store provider found for scheme: '{}'", scheme);
        if let Ok(providers) = self.providers.read() {
            let valid_schemes = providers.keys().cloned().collect::<Vec<_>>().join(", ");
            message.push_str(&format!("\nValid schemes: {}", valid_schemes));
        }
        Error::invalid_input(message)
    }

    async fn build_store(
        &self,
        provider: Arc<dyn ObjectStoreProvider>,
        base_path: Url,
        params: &ObjectStoreParams,
        metrics_base: &str,
        scheduler_error_mode: SchedulerErrorMode,
        authorized_read: bool,
    ) -> Result<Arc<ObjectStore>> {
        let mut store = if authorized_read {
            provider
                .new_store_for_authorized_read(base_path, params)
                .await?
        } else {
            provider.new_store(base_path, params).await?
        };
        let mutation_backend = store.selected_mutation_backend();
        let uses_opendal_path_encoding = store.uses_opendal_path_encoding();
        let native_s3_lister_backend = store.has_native_s3_lister();
        // Providers only know the explicit parameter; the storage option is
        // applied here so every store honours it the same way.
        if let Some(block_size) = params.resolved_block_size()? {
            store.block_size = block_size;
            store.has_explicit_block_size = true;
        }
        // Also apply the option to out-of-tree providers that construct a store
        // without consulting these params. Built-in providers already set it.
        if let Some(io_parallelism) = params.io_parallelism
            && store.io_parallelism.configured.get() != Some(&Some(io_parallelism))
        {
            store = store.with_io_parallelism(io_parallelism)?;
        }
        // Providers construct the physical store, while the registry owns policies
        // that affect how the shared store is consumed. Applying the validated mode
        // here covers built-in and out-of-tree providers uniformly.
        store.scheduler_error_mode = scheduler_error_mode;

        let commit_handler_type = provider
            .commit_handler()
            .or_else(|| store.commit_handler_type())
            .unwrap_or_default();

        let mut directory_store = store.selected_directory_store().map(|store| store.traced());
        store.inner = store.inner.traced();

        // Label metrics by the store's unique prefix (e.g. `s3$bucket`,
        // `az$container@account`) so multiple stores on one cloud differ, or by
        // the dataset URI when the label mode asks for it.
        crate::object_store::meter_store(&mut store.inner, &mut store.io_tracker, metrics_base);

        if let Some(directory_store) = &mut directory_store {
            crate::object_store::meter_store(directory_store, &mut store.io_tracker, metrics_base);
        }
        store.set_directory_store(directory_store);

        if let Some(wrapper) = &params.object_store_wrapper {
            store.apply_wrapper(wrapper.as_ref());
        }

        // Always wrap with IO tracking
        if let Some(external) = &mut store.external_blob_inner {
            external.inner = store.io_tracker.wrap("", external.inner.clone());
        }
        let directory_store = store
            .selected_directory_store()
            .map(|inner| store.io_tracker.wrap("", inner));
        store.inner = store.io_tracker.wrap("", store.inner);
        store.set_directory_store(directory_store);
        store.set_opendal_path_encoding(uses_opendal_path_encoding);
        store.commit_handler_type = Some((commit_handler_type, Arc::downgrade(&store.inner)));
        store.set_native_s3_lister(native_s3_lister_backend && store.paginated_lister.is_some());
        if let Some(kind) = mutation_backend
            && !store.has_wrapper()
        {
            store.mutation_backend = Some((kind, Arc::downgrade(&store.inner)));
        }

        Ok(Arc::new(store))
    }

    /// Build a fresh object store without consulting or populating the cache.
    ///
    /// Callers should retain the returned [`Arc`] for as long as they want to
    /// reuse provider-local state such as HTTP clients and rate limiters.
    #[doc(hidden)]
    pub async fn new_store(
        &self,
        base_path: Url,
        params: &ObjectStoreParams,
    ) -> Result<Arc<ObjectStore>> {
        self.new_store_impl(base_path, params, false).await
    }

    #[doc(hidden)]
    pub async fn new_store_for_authorized_read(
        &self,
        base_path: Url,
        params: &ObjectStoreParams,
    ) -> Result<Arc<ObjectStore>> {
        self.new_store_impl(base_path, params, true).await
    }

    async fn new_store_impl(
        &self,
        base_path: Url,
        params: &ObjectStoreParams,
        authorized_read: bool,
    ) -> Result<Arc<ObjectStore>> {
        // Base-scoped storage options (`base_<id>.<key>`) are directives for
        // other registered base paths; resolve them away before building a
        // store for this location.
        let params = params.scoped_to_base(None);
        let params = params.as_ref();
        let scheduler_error_mode = params.scheduler_error_mode()?;
        let scheme = base_path.scheme();
        let Some(provider) = self.get_provider(scheme) else {
            return Err(self.scheme_not_found_error(scheme));
        };
        let store_prefix =
            provider.calculate_object_store_prefix(&base_path, params.storage_options())?;
        let metrics_base = crate::object_store::metrics_base(&store_prefix, &base_path);

        self.build_store(
            provider,
            base_path,
            params,
            &metrics_base,
            scheduler_error_mode,
            authorized_read,
        )
        .await
    }

    /// Get an object store for a given base path and parameters.
    ///
    /// If the object store is already in use, it will return a strong reference
    /// to the object store. If the object store is not in use, it will create a
    /// new object store and return a strong reference to it. Concurrent calls
    /// for the same key build it once; the others wait and reuse it.
    ///
    /// A dead entry is only found again if the same key is looked up, which
    /// never happens when every key is distinct (each namespace table gets its
    /// own storage options provider, hence its own key). So before inserting,
    /// once the cache reaches twice its live size (and at least the minimum
    /// prune threshold), all dead entries are swept out; this keeps the cache
    /// bounded at amortized O(1) cost per insert.
    ///
    /// If `params` carry the `object_store_cache_prune_threshold` storage
    /// option, it is applied first via [`Self::set_min_prune_threshold()`].
    pub async fn get_store(
        &self,
        base_path: Url,
        params: &ObjectStoreParams,
    ) -> Result<Arc<ObjectStore>> {
        self.get_store_impl(base_path, params, false).await
    }

    #[doc(hidden)]
    pub async fn get_store_for_authorized_read(
        &self,
        base_path: Url,
        params: &ObjectStoreParams,
    ) -> Result<Arc<ObjectStore>> {
        self.get_store_impl(base_path, params, true).await
    }

    async fn get_store_impl(
        &self,
        base_path: Url,
        params: &ObjectStoreParams,
        authorized_read: bool,
    ) -> Result<Arc<ObjectStore>> {
        // Base-scoped storage options (`base_<id>.<key>`) are directives for
        // other registered base paths; resolve them away before building or
        // caching a store for this location. Params already resolved for a
        // base contain no scoped entries, so this is a no-op for them.
        let params = params.scoped_to_base(None);
        let params = params.as_ref();
        // Validate before cache lookup so a cached store cannot hide an invalid
        // value. The normalized mode also forms part of the cache identity.
        let scheduler_error_mode = params.scheduler_error_mode()?;
        let scheme = base_path.scheme();
        let Some(provider) = self.get_provider(scheme) else {
            return Err(self.scheme_not_found_error(scheme));
        };
        if let Some(options) = params.storage_options()
            && let Some(threshold) =
                StorageOptions(options.clone()).object_store_cache_prune_threshold()?
            && threshold != self.min_prune_threshold.load(Ordering::Relaxed)
        {
            self.set_min_prune_threshold(threshold);
        }

        // Keyed by the metrics identity rather than the bare prefix: in
        // `dataset` label mode that is the dataset URI, so datasets sharing a
        // bucket get separate stores and their metrics stay attributed.
        let store_prefix =
            provider.calculate_object_store_prefix(&base_path, params.storage_options())?;
        let cache_path = crate::object_store::metrics_base(&store_prefix, &base_path);
        #[cfg(feature = "huggingface")]
        let pin_default_revision =
            authorized_read && huggingface::needs_default_revision_pin(&base_path, params)?;
        #[cfg(not(feature = "huggingface"))]
        let pin_default_revision = false;
        let cache_key = ObjectStoreCacheKey::new(
            &provider,
            cache_path.clone(),
            params,
            scheduler_error_mode,
            pin_default_revision,
        );

        // Check if we have a cached store for this base path and params
        {
            let maybe_store = self
                .active_stores
                .read()
                .ok()
                .expect_ok()?
                .get(&cache_key)
                .cloned();
            if let Some(store) = maybe_store {
                if let Some(store) = store.upgrade() {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(store);
                } else {
                    // Remove the weak reference if it is no longer valid
                    let mut cache_lock = self
                        .active_stores
                        .write()
                        .expect("ObjectStoreRegistry lock poisoned");
                    if let Some(store) = cache_lock.get(&cache_key)
                        && store.upgrade().is_none()
                    {
                        // Remove the weak reference if it is no longer valid
                        cache_lock.remove(&cache_key);
                    }
                }
            }
        }

        // Locks that no call holds any more are swept first, so the map only
        // grows with the builds in flight.
        let build_lock = {
            let mut building = self.building.lock().ok().expect_ok()?;
            building.retain(|_, lock| Arc::strong_count(lock) > 1);
            building.entry(cache_key.clone()).or_default().clone()
        };
        let _build_guard = match build_lock.try_lock() {
            Ok(guard) => Some(guard),
            // Wait for the build in flight without then holding the lock, so if
            // that build failed, the calls that waited retry together rather
            // than one after another.
            Err(_) => {
                drop(build_lock.lock().await);
                None
            }
        };
        // Another call may have built the store while this one waited.
        let maybe_store = self
            .active_stores
            .read()
            .ok()
            .expect_ok()?
            .get(&cache_key)
            .and_then(Weak::upgrade);
        if let Some(store) = maybe_store {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(store);
        }

        self.misses.fetch_add(1, Ordering::Relaxed);

        let store = self
            .build_store(
                provider,
                base_path,
                params,
                &cache_path,
                scheduler_error_mode,
                authorized_read,
            )
            .await?;

        {
            // Insert the store into the cache
            let mut cache_lock = self.active_stores.write().ok().expect_ok()?;
            let min_threshold = self.min_prune_threshold.load(Ordering::Relaxed);
            if min_threshold > 0 && cache_lock.len() >= self.prune_threshold.load(Ordering::Relaxed)
            {
                cache_lock.retain(|_, weak| weak.strong_count() > 0);
                self.prune_threshold
                    .store((cache_lock.len() * 2).max(min_threshold), Ordering::Relaxed);
            }
            cache_lock.insert(cache_key, Arc::downgrade(&store));
        }

        Ok(store)
    }

    /// Resolve base-scoped read options after checking that they can inherit
    /// the primary store's configuration. The caller checks URI authority first.
    #[doc(hidden)]
    pub fn inherited_read_params<'a>(
        &self,
        uri: &str,
        base_id: u32,
        params: &'a ObjectStoreParams,
    ) -> Result<Cow<'a, ObjectStoreParams>> {
        let Cow::Owned(mut scoped) = params.scoped_to_base(Some(base_id)) else {
            return Ok(Cow::Borrowed(params));
        };
        let url = uri_to_url(uri)?;
        let provider = self
            .get_provider(url.scheme())
            .ok_or_else(|| self.scheme_not_found_error(url.scheme()))?;
        let refreshes_authority = provider.refreshes_read_authority();
        let authority = InheritedReadAuthority { provider, url };
        let empty = HashMap::new();
        authority.validate(
            base_id,
            params
                .scoped_to_base(None)
                .storage_options()
                .unwrap_or(&empty),
            scoped.storage_options().unwrap_or(&empty),
        )?;
        if refreshes_authority
            && let Some(accessor) = params
                .get_accessor()
                .filter(|accessor| accessor.has_provider())
        {
            scoped.storage_options_accessor =
                Some(accessor.scoped_to_inherited_read_base(base_id, authority));
        }
        Ok(Cow::Owned(scoped))
    }

    /// Calculate the datastore prefix based on the URI and the storage options.
    /// The data store prefix should uniquely identify the datastore.
    pub fn calculate_object_store_prefix(
        &self,
        uri: &str,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        let url = uri_to_url(uri)?;
        match self.get_provider(url.scheme()) {
            None => {
                if url.scheme() == "file" || url.scheme().len() == 1 {
                    Ok("file".to_string())
                } else {
                    Err(self.scheme_not_found_error(url.scheme()))
                }
            }
            Some(provider) => provider.calculate_object_store_prefix(&url, storage_options),
        }
    }
}

impl Default for ObjectStoreRegistry {
    fn default() -> Self {
        let mut providers: HashMap<String, Arc<dyn ObjectStoreProvider>> = HashMap::new();

        providers.insert("memory".into(), Arc::new(memory::MemoryStoreProvider));
        providers.insert(
            "shared-memory".into(),
            Arc::new(shared_memory::SharedMemoryStoreProvider::default()),
        );
        providers.insert("file".into(), Arc::new(local::FileStoreProvider));
        // The "file" scheme has special optimized code paths that bypass
        // the ObjectStore API for better performance. However, this can make it
        // hard to test when using ObjectStore wrappers, such as IOTrackingStore.
        // So we provide a "file-object-store" scheme that uses the ObjectStore API.
        // The specialized code paths are differentiated by the scheme name.
        providers.insert(
            "file-object-store".into(),
            Arc::new(local::FileStoreProvider),
        );
        #[cfg(target_os = "linux")]
        providers.insert("file+uring".into(), Arc::new(local::FileStoreProvider));

        #[cfg(feature = "aws")]
        {
            let aws = Arc::new(aws::AwsStoreProvider);
            providers.insert("s3".into(), aws.clone());
            providers.insert("s3+ddb".into(), aws);
        }
        #[cfg(feature = "azure")]
        {
            let azure = Arc::new(azure::AzureBlobStoreProvider);
            providers.insert("az".into(), azure.clone());
            providers.insert("abfss".into(), azure);
        }
        #[cfg(feature = "gcp")]
        providers.insert("gs".into(), Arc::new(gcp::GcsStoreProvider));
        #[cfg(feature = "goosefs")]
        providers.insert("goosefs".into(), Arc::new(goosefs::GooseFsStoreProvider));
        #[cfg(feature = "oss")]
        providers.insert("oss".into(), Arc::new(oss::OssStoreProvider));
        #[cfg(feature = "tencent")]
        providers.insert("cos".into(), Arc::new(tencent::TencentStoreProvider));
        #[cfg(feature = "tencent")]
        providers.insert("cosn".into(), Arc::new(tencent::TencentStoreProvider));
        #[cfg(feature = "huggingface")]
        providers.insert("hf".into(), Arc::new(huggingface::HuggingfaceStoreProvider));
        #[cfg(feature = "tos")]
        providers.insert("tos".into(), Arc::new(tos::TosStoreProvider));
        Self {
            providers: RwLock::new(providers),
            active_stores: RwLock::new(HashMap::new()),
            building: Mutex::new(HashMap::new()),
            min_prune_threshold: AtomicUsize::new(DEFAULT_MIN_PRUNE_THRESHOLD),
            prune_threshold: AtomicUsize::new(DEFAULT_MIN_PRUNE_THRESHOLD),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }
}

impl ObjectStoreRegistry {
    /// Add a new object store provider to the registry. The provider will be used
    /// in [`Self::get_store()`] when a URL is passed with a matching scheme.
    pub fn insert(&self, scheme: &str, provider: Arc<dyn ObjectStoreProvider>) {
        self.providers
            .write()
            .expect("ObjectStoreRegistry lock poisoned")
            .insert(scheme.into(), provider);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::time::Duration;

    use super::*;
    use crate::object_store::OBJECT_STORE_CACHE_PRUNE_THRESHOLD_OPTION;
    use object_store::ObjectStore as OSObjectStore;

    use crate::object_store::providers::memory::MemoryStoreProvider;
    use crate::object_store::{StorageOptionsAccessor, StorageOptionsProvider};
    use crate::scheduler::SCHEDULER_ERROR_MODE_STORAGE_OPTION;
    use object_store::list::{PaginatedListOptions, PaginatedListResult, PaginatedListStore};
    use rstest::rstest;

    /// `file+direct` bypasses the page cache and must never be reachable unless the
    /// embedder registers it, so restricting local access via `without_providers`
    /// of the other local schemes leaves no local provider behind.
    #[test]
    fn test_file_direct_requires_explicit_registration() {
        let registry = ObjectStoreRegistry::default();
        assert!(registry.get_provider("file+direct").is_none());
        let registry = registry
            .without_providers(["file", "file-object-store", "file+uring"])
            .unwrap();
        for scheme in ["file", "file-object-store", "file+uring", "file+direct"] {
            assert!(registry.get_provider(scheme).is_none(), "{scheme}");
        }
        registry.insert("file+direct", Arc::new(local::FileStoreProvider));
        assert!(registry.get_provider("file+direct").is_some());
    }

    #[tokio::test]
    async fn test_without_providers_discards_cached_bindings() {
        let registry = ObjectStoreRegistry::default();
        let params = ObjectStoreParams::default();
        let memory_uri = Url::parse("memory://").unwrap();
        let memory = registry
            .get_store(memory_uri.clone(), &params)
            .await
            .unwrap();
        let file_uri = Url::parse("file-object-store:///tmp").unwrap();
        let file = registry.get_store(file_uri.clone(), &params).await.unwrap();
        let registry = registry
            .without_providers(["file", "file-object-store", "file+uring", "absent"])
            .unwrap();
        assert!(registry.active_stores().is_empty());
        for scheme in ["file", "file-object-store", "file+uring"] {
            assert!(registry.get_provider(scheme).is_none());
            let uri = Url::parse(&format!("{scheme}:///tmp")).unwrap();
            let error = registry.get_store(uri.clone(), &params).await.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("No object store provider found"));
            let error = registry.new_store(uri, &params).await.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("No object store provider found"));
        }
        // Re-registering cannot revive a binding created by the old provider.
        registry.insert(
            "file-object-store",
            Arc::new(SchedulerModeIgnoringStoreProvider),
        );
        let replacement = registry.get_store(file_uri, &params).await.unwrap();
        assert!(!Arc::ptr_eq(&file, &replacement));
        let reopened = registry.get_store(memory_uri, &params).await.unwrap();
        assert!(!Arc::ptr_eq(&memory, &reopened));
        assert_eq!(reopened.scheme(), "memory");
    }

    #[cfg(feature = "azure")]
    #[rstest]
    #[case::credential("account_key", "fixture-base-key", true)]
    #[case::same_account_alias("azure_storage_account_name", "fixture-primary", true)]
    #[case::other_account("azure_storage_account_name", "fixture-other", false)]
    #[case::other_endpoint("azure_storage_endpoint", "https://fixture-other.invalid", false)]
    fn inherited_azure_read_params_require_the_same_account_and_endpoint(
        #[case] key: &str,
        #[case] value: &str,
        #[case] allowed: bool,
    ) {
        let registry = ObjectStoreRegistry::default();
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("account_name".into(), "fixture-primary".into()),
                    ("account_key".into(), "fixture-primary-key".into()),
                    (
                        "azure_storage_endpoint".into(),
                        "https://fixture-primary.invalid".into(),
                    ),
                    (format!("base_1.{key}"), value.into()),
                ]),
            ))),
            ..Default::default()
        };
        let scoped = registry.inherited_read_params("az://container/shared", 1, &params);
        if allowed {
            let scoped = scoped.unwrap();
            assert_eq!(scoped.storage_options().unwrap().get(key).unwrap(), value);
        } else {
            let error = scoped.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(
                error.to_string().contains("change its storage authority"),
                "{error}"
            );
            assert!(error.to_string().contains("base_store_params"), "{error}");
        }
    }

    #[cfg(feature = "azure")]
    #[rstest]
    #[case::same_account("az://container/shared", "account_key", "fixture-base-key", true)]
    #[case::opendal_account("az://container/shared", "account_name", "fixture-other", false)]
    #[case::case_variant("az://container/shared", "ACCOUNT_NAME", "fixture-other", false)]
    #[case::uri_endpoint(
        "abfss://container@fixture-primary.dfs.core.windows.net/shared",
        "azure_storage_endpoint",
        "https://ignored.invalid",
        true
    )]
    fn inherited_azure_opendal_read_params_follow_the_adapter(
        #[case] uri: &str,
        #[case] key: &str,
        #[case] value: &str,
        #[case] allowed: bool,
    ) {
        let registry = ObjectStoreRegistry::default();
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("use_opendal".into(), "true".into()),
                    ("ACCOUNT_NAME".into(), "fixture-primary".into()),
                    (
                        "azure_storage_account_name".into(),
                        "fixture-primary".into(),
                    ),
                    ("account_key".into(), "fixture-primary-key".into()),
                    (
                        "azure_storage_endpoint".into(),
                        "https://fixture-primary.invalid".into(),
                    ),
                    (format!("base_1.{key}"), value.into()),
                ]),
            ))),
            ..Default::default()
        };
        let scoped = registry.inherited_read_params(uri, 1, &params);
        if allowed {
            assert_eq!(scoped.unwrap().storage_options().unwrap()[key], value);
        } else {
            let error = scoped.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(error.to_string().contains("base_store_params"), "{error}");
        }
    }

    #[cfg(feature = "tencent")]
    #[derive(Debug)]
    struct RefreshedCosOptions(HashMap<String, String>);

    #[cfg(feature = "tencent")]
    #[lance_derive::async_trait]
    impl StorageOptionsProvider for RefreshedCosOptions {
        async fn fetch_storage_options(&self) -> Result<Option<HashMap<String, String>>> {
            Ok(Some(self.0.clone()))
        }

        fn provider_id(&self) -> String {
            "fixture-cos-refresh".to_owned()
        }
    }

    #[cfg(feature = "tencent")]
    #[rstest]
    #[case::rotated_credentials(false)]
    #[case::changed_endpoint(true)]
    #[tokio::test]
    async fn inherited_cos_read_options_validate_the_refreshed_authority(#[case] redirect: bool) {
        let registry = ObjectStoreRegistry::default();
        let mut refreshed = HashMap::from([
            (
                "cos_endpoint".into(),
                "https://fixture-primary.invalid".into(),
            ),
            (
                "base_1.cos_security_token".into(),
                "fixture-new-token".into(),
            ),
        ]);
        if redirect {
            refreshed.insert(
                "base_1.cos_endpoint".into(),
                "https://fixture-other.invalid".into(),
            );
        }
        let accessor = Arc::new(StorageOptionsAccessor::with_initial_and_provider(
            HashMap::from([
                (
                    "cos_endpoint".into(),
                    "https://fixture-primary.invalid".into(),
                ),
                ("expires_at_millis".into(), "0".into()),
            ]),
            Arc::new(RefreshedCosOptions(refreshed)),
        ));
        let params = ObjectStoreParams {
            storage_options_accessor: Some(accessor.clone()),
            ..Default::default()
        };
        let scoped = registry
            .inherited_read_params("cos://fixture-bucket/shared", 1, &params)
            .unwrap();
        let refreshed = scoped.get_accessor().unwrap().get_storage_options().await;
        if redirect {
            let error = refreshed.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(error.to_string().contains("base_store_params"), "{error}");
        } else {
            assert_eq!(
                refreshed.unwrap().0["cos_security_token"],
                "fixture-new-token"
            );
        }
        let primary = accessor
            .scoped_to_base(None)
            .get_storage_options()
            .await
            .unwrap();
        assert_eq!(primary.0["cos_endpoint"], "https://fixture-primary.invalid");
    }

    #[derive(Debug)]
    struct DummyProvider;

    #[lance_derive::async_trait]
    impl ObjectStoreProvider for DummyProvider {
        async fn new_store(
            &self,
            _base_path: Url,
            _params: &ObjectStoreParams,
        ) -> Result<ObjectStore> {
            unreachable!("This test doesn't create stores")
        }
    }

    #[derive(Debug)]
    struct StableStorageOptionsProvider;

    #[lance_derive::async_trait]
    impl StorageOptionsProvider for StableStorageOptionsProvider {
        async fn fetch_storage_options(&self) -> Result<Option<HashMap<String, String>>> {
            Ok(None)
        }

        fn provider_id(&self) -> String {
            "stable-scheduler-mode-provider".to_string()
        }
    }

    #[derive(Debug)]
    struct SchedulerModeIgnoringStoreProvider;

    #[lance_derive::async_trait]
    impl ObjectStoreProvider for SchedulerModeIgnoringStoreProvider {
        async fn new_store(
            &self,
            _base_path: Url,
            _params: &ObjectStoreParams,
        ) -> Result<ObjectStore> {
            Ok(ObjectStore::memory())
        }
    }

    /// A lister that exists only to be handed to a wrapper.
    struct StubLister;

    #[lance_derive::async_trait]
    impl PaginatedListStore for StubLister {
        async fn list_paginated(
            &self,
            _prefix: Option<&str>,
            _opts: PaginatedListOptions,
        ) -> object_store::Result<PaginatedListResult> {
            unimplemented!("this lister exists to be wrapped, not to list")
        }
    }

    /// A provider whose stores come with a paginated lister, which the memory store does not.
    #[derive(Debug)]
    struct PaginatedProvider;

    #[lance_derive::async_trait]
    impl ObjectStoreProvider for PaginatedProvider {
        async fn new_store(
            &self,
            base_path: Url,
            params: &ObjectStoreParams,
        ) -> Result<ObjectStore> {
            let mut store = MemoryStoreProvider.new_store(base_path, params).await?;
            store.paginated_lister = Some(Arc::new(StubLister));
            Ok(store)
        }

        fn calculate_object_store_prefix(
            &self,
            _url: &Url,
            _storage_options: Option<&HashMap<String, String>>,
        ) -> Result<String> {
            Ok("memory".to_string())
        }
    }

    /// Swaps the store out for an empty one, the way a wrapper enforcing visibility would, and
    /// records the prefix each call was labelled with. `keep_pushdown` is what it answers when
    /// asked about the lister.
    #[derive(Debug)]
    struct RecordingWrapper {
        keep_pushdown: bool,
        prefixes: Mutex<Vec<String>>,
    }

    impl WrappingObjectStore for RecordingWrapper {
        fn wrap(
            &self,
            store_prefix: &str,
            _original: Arc<dyn OSObjectStore>,
        ) -> Arc<dyn OSObjectStore> {
            self.prefixes
                .lock()
                .unwrap()
                .push(format!("wrap@{store_prefix}"));
            Arc::new(object_store::memory::InMemory::new())
        }

        fn wrap_paginated(
            &self,
            store_prefix: &str,
            original: Arc<dyn PaginatedListStore>,
        ) -> Option<Arc<dyn PaginatedListStore>> {
            self.prefixes
                .lock()
                .unwrap()
                .push(format!("wrap_paginated@{store_prefix}"));
            self.keep_pushdown.then_some(original)
        }
    }

    /// A decorator supplied through [`ObjectStoreParams`] has to reach the paginated lister
    /// too, or `read_dir_page` would talk to the backend behind its back — and a decorator
    /// that gives the pushdown up gets a store with no lister, so its listings go through the
    /// wrapped `inner` and see what the wrapper allows rather than what the backend holds.
    #[rstest]
    #[case::keeps_the_pushdown(true)]
    #[case::gives_up_the_pushdown(false)]
    #[tokio::test]
    async fn test_the_registry_hands_the_lister_to_the_wrapper(#[case] keep_pushdown: bool) {
        let wrapper = Arc::new(RecordingWrapper {
            keep_pushdown,
            prefixes: Mutex::new(Vec::new()),
        });
        let registry = ObjectStoreRegistry::default();
        registry.insert("pagmem", Arc::new(PaginatedProvider));

        let store = registry
            .get_store(
                Url::parse("pagmem:///").unwrap(),
                &ObjectStoreParams {
                    object_store_wrapper: Some(wrapper.clone()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        assert_eq!(store.paginated_lister.is_some(), keep_pushdown);
        // Both halves of the store are labelled with the same prefix.
        assert_eq!(
            *wrapper.prefixes.lock().unwrap(),
            vec!["wrap@memory", "wrap_paginated@memory"]
        );
        if !keep_pushdown {
            // `StubLister` panics if it is ever asked to list, so reaching a page at all is
            // the other half of the assertion.
            let page = store
                .read_dir_page(Path::from(""), Default::default())
                .await
                .unwrap();
            assert!(page.result.common_prefixes.is_empty());
            assert!(page.result.objects.is_empty());
        }
    }

    #[test]
    fn test_calculate_object_store_prefix() {
        let provider = DummyProvider;
        let url = Url::parse("dummy://blah/path").unwrap();
        assert_eq!(
            "dummy$blah",
            provider.calculate_object_store_prefix(&url, None).unwrap()
        );
    }

    #[tokio::test]
    async fn test_get_store_resolves_base_scoped_options() {
        let registry = ObjectStoreRegistry::default();
        let url = Url::parse("memory://test").unwrap();

        let with_scoped = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("shared".to_string(), "value".to_string()),
                    ("base_1.account_key".to_string(), "base1-key".to_string()),
                ]),
            ))),
            ..Default::default()
        };
        let without_scoped = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([("shared".to_string(), "value".to_string())]),
            ))),
            ..Default::default()
        };

        // Base-scoped entries are resolved away before the store is built and
        // cached, so params with and without them yield the same cached store.
        let store_scoped = registry.get_store(url.clone(), &with_scoped).await.unwrap();
        let store_plain = registry.get_store(url, &without_scoped).await.unwrap();
        assert!(Arc::ptr_eq(&store_scoped, &store_plain));
    }

    #[tokio::test]
    async fn test_provider_cache_separates_and_validates_scheduler_error_mode() {
        let registry = ObjectStoreRegistry::default();
        let url = Url::parse("memory:///table").unwrap();
        let storage_options_provider = Arc::new(StableStorageOptionsProvider);
        let params_for = |value: &str| ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(
                StorageOptionsAccessor::with_initial_and_provider(
                    HashMap::from([(
                        SCHEDULER_ERROR_MODE_STORAGE_OPTION.to_string(),
                        value.to_string(),
                    )]),
                    storage_options_provider.clone(),
                ),
            )),
            ..Default::default()
        };

        let best_effort = registry
            .get_store(url.clone(), &params_for("best_effort"))
            .await
            .unwrap();
        let fail_fast = registry
            .get_store(url.clone(), &params_for("fail_fast"))
            .await
            .unwrap();
        let best_effort_again = registry
            .get_store(url.clone(), &params_for("best_effort"))
            .await
            .unwrap();

        assert_eq!(
            best_effort.scheduler_error_mode(),
            SchedulerErrorMode::BestEffort
        );
        assert_eq!(
            fail_fast.scheduler_error_mode(),
            SchedulerErrorMode::FailFast
        );
        assert!(!Arc::ptr_eq(&best_effort, &fail_fast));
        assert!(Arc::ptr_eq(&best_effort, &best_effort_again));

        let error = registry
            .get_store(url, &params_for("invalid"))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(
            "Invalid scheduler_error_mode value 'invalid'. Valid values are: best_effort, fail_fast"
        ));

        let stats = registry.stats();
        assert_eq!((stats.hits, stats.misses, stats.active_stores), (1, 2, 2));
    }

    #[tokio::test]
    async fn test_registry_applies_options_to_custom_provider_store() {
        let registry = ObjectStoreRegistry::empty();
        registry.insert(
            "custom-memory",
            Arc::new(SchedulerModeIgnoringStoreProvider),
        );
        let params = ObjectStoreParams {
            io_parallelism: Some(3),
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([(
                    SCHEDULER_ERROR_MODE_STORAGE_OPTION.to_string(),
                    "fail_fast".to_string(),
                )]),
            ))),
            ..Default::default()
        };

        let store = registry
            .get_store(Url::parse("custom-memory:///table").unwrap(), &params)
            .await
            .unwrap();

        assert_eq!(store.scheduler_error_mode(), SchedulerErrorMode::FailFast);
        assert_eq!(store.io_parallelism(), 3);
    }

    #[test]
    fn test_calculate_object_store_scheme_not_found() {
        let registry = ObjectStoreRegistry::empty();
        registry.insert("dummy", Arc::new(DummyProvider));
        let s = "Invalid user input: No object store provider found for scheme: 'dummy2'\nValid schemes: dummy";
        let result = registry
            .calculate_object_store_prefix("dummy2://mybucket/my/long/path", None)
            .expect_err("expected error")
            .to_string();
        assert_eq!(s, &result[..s.len()]);
    }

    // Test that paths without a scheme get treated as local paths.
    #[test]
    fn test_calculate_object_store_prefix_for_local() {
        let registry = ObjectStoreRegistry::empty();
        assert_eq!(
            "file",
            registry
                .calculate_object_store_prefix("/tmp/foobar", None)
                .unwrap()
        );
    }

    // Test that paths with a single-letter scheme that is not registered for anything get treated as local paths.
    #[test]
    fn test_calculate_object_store_prefix_for_local_windows_path() {
        let registry = ObjectStoreRegistry::empty();
        assert_eq!(
            "file",
            registry
                .calculate_object_store_prefix("c://dos/path", None)
                .unwrap()
        );
    }

    // Test that paths with a given scheme get mapped to that storage provider.
    #[test]
    fn test_calculate_object_store_prefix_for_dummy_path() {
        let registry = ObjectStoreRegistry::empty();
        registry.insert("dummy", Arc::new(DummyProvider));
        assert_eq!(
            "dummy$mybucket",
            registry
                .calculate_object_store_prefix("dummy://mybucket/my/long/path", None)
                .unwrap()
        );
    }

    #[tokio::test]
    async fn test_stats_hit_miss_tracking() {
        let registry = ObjectStoreRegistry::default();
        let url = Url::parse("memory://test").unwrap();

        let params1 = ObjectStoreParams::default();
        let params2 = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([("k".into(), "v".into())]),
            ))),
            ..Default::default()
        };

        // (hits, misses, active)
        let cases: &[(&ObjectStoreParams, (u64, u64, usize))] = &[
            (&params1, (0, 1, 1)), // miss: new params
            (&params1, (1, 1, 1)), // hit: same params
            (&params2, (1, 2, 2)), // miss: different storage_options
        ];

        let mut stores = vec![]; // retain the stores
        for (params, (hits, misses, active)) in cases {
            stores.push(registry.get_store(url.clone(), params).await.unwrap());
            let s = registry.stats();
            assert_eq!(
                (s.hits, s.misses, s.active_stores),
                (*hits, *misses, *active)
            );
        }

        // Same params returns same instance
        assert!(Arc::ptr_eq(&stores[0], &stores[1]));
    }

    /// A memory store provider whose builds are slow enough to overlap.
    #[derive(Debug, Default)]
    struct SlowProvider {
        builds: AtomicUsize,
        fail: bool,
    }

    #[lance_derive::async_trait]
    impl ObjectStoreProvider for SlowProvider {
        async fn new_store(
            &self,
            base_path: Url,
            params: &ObjectStoreParams,
        ) -> Result<ObjectStore> {
            self.builds.fetch_add(1, Ordering::Relaxed);
            tokio::time::sleep(Duration::from_millis(100)).await;
            if self.fail {
                return Err(Error::io("build failed"));
            }
            MemoryStoreProvider.new_store(base_path, params).await
        }
    }

    #[tokio::test(start_paused = true)]
    async fn test_concurrent_get_store_builds_once() {
        let provider = Arc::new(SlowProvider::default());
        let registry = ObjectStoreRegistry::empty();
        registry.insert("slowmem", provider.clone());
        let url = Url::parse("slowmem:///").unwrap();
        let params = ObjectStoreParams::default();

        let stores =
            futures::future::try_join_all((0..8).map(|_| registry.get_store(url.clone(), &params)))
                .await
                .unwrap();

        assert_eq!(provider.builds.load(Ordering::Relaxed), 1);
        assert!(stores.iter().all(|store| Arc::ptr_eq(store, &stores[0])));
        let stats = registry.stats();
        assert_eq!((stats.hits, stats.misses), (7, 1));
    }

    #[rstest]
    #[case::cached(false)]
    #[case::building(true)]
    #[tokio::test(start_paused = true)]
    async fn test_replacing_provider_uses_new_store(#[case] is_building: bool) {
        let registry = Arc::new(ObjectStoreRegistry::empty());
        let original = Arc::new(SlowProvider::default());
        let observer = Arc::downgrade(&original);
        registry.insert("slowmem", original.clone());
        let url = Url::parse("slowmem:///").unwrap();
        let params = ObjectStoreParams::default();
        let old_registry = registry.clone();
        let old_url = url.clone();
        let old_params = params.clone();
        let old_open =
            tokio::spawn(
                async move { old_registry.get_store(old_url, &old_params).await.unwrap() },
            );
        tokio::task::yield_now().await;
        assert_eq!(original.builds.load(Ordering::Relaxed), 1);
        if !is_building {
            // The completed task retains the store and its live cache entry.
            tokio::time::sleep(Duration::from_millis(101)).await;
            assert!(old_open.is_finished());
        }
        registry.insert("slowmem", Arc::new(SchedulerModeIgnoringStoreProvider));
        let new_store = registry.get_store(url.clone(), &params).await.unwrap();
        if is_building {
            assert!(!old_open.is_finished());
        }
        let old_store = old_open.await.unwrap();
        assert!(!Arc::ptr_eq(&old_store, &new_store));
        let reopened = registry.get_store(url, &params).await.unwrap();
        assert!(Arc::ptr_eq(&new_store, &reopened));

        let path = Path::from("data");
        old_store.put(&path, b"old").await.unwrap();
        new_store.put(&path, b"new").await.unwrap();
        assert_eq!(
            old_store.read_one_all(&path).await.unwrap().as_ref(),
            b"old"
        );
        assert_eq!(reopened.read_one_all(&path).await.unwrap().as_ref(), b"new");

        // The old provider's cache entry is still present, but it must not keep
        // that provider alive once callers drop it.
        drop((original, old_store));
        assert_eq!(registry.active_stores.read().unwrap().len(), 2);
        assert!(observer.upgrade().is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn test_concurrent_get_store_failures_retry_together() {
        let provider = Arc::new(SlowProvider {
            fail: true,
            ..Default::default()
        });
        let registry = ObjectStoreRegistry::empty();
        registry.insert("slowmem", provider.clone());
        let url = Url::parse("slowmem:///").unwrap();
        let params = ObjectStoreParams::default();

        let start = tokio::time::Instant::now();
        let results =
            futures::future::join_all((0..8).map(|_| registry.get_store(url.clone(), &params)))
                .await;

        for result in &results {
            let Err(error) = result else {
                panic!("expected the failed build's error");
            };
            assert!(matches!(error, Error::IO { .. }), "{error:?}");
            assert!(error.to_string().contains("build failed"), "{error}");
        }
        // The first build fails, then the seven calls that waited retry at once.
        assert_eq!(provider.builds.load(Ordering::Relaxed), 8);
        let elapsed = start.elapsed();
        assert!(elapsed < Duration::from_millis(300), "took {elapsed:?}");
    }

    #[tokio::test]
    async fn test_get_store_prunes_dead_entries_with_distinct_keys() {
        use crate::object_store::StorageOptionsAccessor;
        let registry = ObjectStoreRegistry::default();
        let url = Url::parse("memory://test").unwrap();
        let params_for = |i: usize| ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([("table".into(), i.to_string())]),
            ))),
            ..Default::default()
        };
        let cache_len = || registry.active_stores.read().unwrap().len();

        // Every 10th store stays alive; the rest are dropped right away, like
        // datasets opened once per sample, each on a different table.
        let n = 10 * DEFAULT_MIN_PRUNE_THRESHOLD;
        let mut alive = vec![];
        for i in 0..n {
            let store = registry
                .get_store(url.clone(), &params_for(i))
                .await
                .unwrap();
            if i % 10 == 0 {
                alive.push((i, store));
            }
        }
        // Without pruning this would be `n`.
        assert!(cache_len() <= 2 * alive.len() + DEFAULT_MIN_PRUNE_THRESHOLD);
        assert_eq!(registry.stats().active_stores, alive.len());

        // Live entries survive pruning and are still reused.
        for (i, store) in &alive {
            let again = registry
                .get_store(url.clone(), &params_for(*i))
                .await
                .unwrap();
            assert!(Arc::ptr_eq(store, &again));
        }
        assert_eq!(registry.stats().hits, alive.len() as u64);
    }

    /// Opens `n` stores with distinct keys, each carrying `extra` storage
    /// options, drops them all, and returns the resulting cache size.
    async fn cache_len_after_distinct_dropped_stores(
        registry: &ObjectStoreRegistry,
        n: usize,
        extra: &[(&str, &str)],
    ) -> usize {
        use crate::object_store::StorageOptionsAccessor;
        let url = Url::parse("memory://test").unwrap();
        for i in 0..n {
            let mut options = HashMap::from([("table".to_string(), i.to_string())]);
            options.extend(extra.iter().map(|(k, v)| (k.to_string(), v.to_string())));
            let params = ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(options),
                )),
                ..Default::default()
            };
            registry.get_store(url.clone(), &params).await.unwrap();
        }
        registry.active_stores.read().unwrap().len()
    }

    #[rstest]
    #[case::disabled("0", 200, 200)]
    #[case::custom("8", 200, 8)]
    #[tokio::test]
    async fn test_prune_threshold_from_storage_option(
        #[case] threshold: &str,
        #[case] n: usize,
        #[case] max_cache_len: usize,
    ) {
        // A namespace configures this through the storage options it returns
        // from `describe_table`.
        let registry = ObjectStoreRegistry::default();
        let extra = [(OBJECT_STORE_CACHE_PRUNE_THRESHOLD_OPTION, threshold)];
        let len = cache_len_after_distinct_dropped_stores(&registry, n, &extra).await;
        assert!(len <= max_cache_len, "cache has {len} entries");
        assert_eq!(registry.stats().active_stores, 0);
    }

    #[tokio::test]
    async fn test_set_min_prune_threshold() {
        let registry = ObjectStoreRegistry::default();
        registry.set_min_prune_threshold(0);
        assert_eq!(
            cache_len_after_distinct_dropped_stores(&registry, 200, &[]).await,
            200
        );
        // Re-enabling sweeps on the next insert.
        registry.set_min_prune_threshold(16);
        assert!(cache_len_after_distinct_dropped_stores(&registry, 1, &[]).await <= 16);
    }

    #[tokio::test]
    async fn test_invalid_prune_threshold_option() {
        use crate::object_store::StorageOptionsAccessor;
        let registry = ObjectStoreRegistry::default();
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([(
                    OBJECT_STORE_CACHE_PRUNE_THRESHOLD_OPTION.to_string(),
                    "lots".to_string(),
                )]),
            ))),
            ..Default::default()
        };
        let err = registry
            .get_store(Url::parse("memory://test").unwrap(), &params)
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains(OBJECT_STORE_CACHE_PRUNE_THRESHOLD_OPTION),
            "{err}"
        );
    }

    #[tokio::test]
    async fn test_cache_does_not_retain_storage_options_provider() {
        /// Holds the registry like a namespace client held by a real provider.
        #[derive(Debug)]
        struct RegistryHoldingStorageOptionsProvider {
            // The accessor owns this provider, and this provider owns the
            // registry. A cache key that retained the accessor closes the cycle.
            _registry: Arc<ObjectStoreRegistry>,
        }

        #[lance_derive::async_trait]
        impl StorageOptionsProvider for RegistryHoldingStorageOptionsProvider {
            async fn fetch_storage_options(&self) -> Result<Option<HashMap<String, String>>> {
                Ok(None)
            }

            fn provider_id(&self) -> String {
                "registry-holding-provider".to_string()
            }
        }

        let registry = Arc::new(ObjectStoreRegistry::default());
        let provider = Arc::new(RegistryHoldingStorageOptionsProvider {
            _registry: registry.clone(),
        });
        let accessor = Arc::new(StorageOptionsAccessor::with_provider(provider.clone()));
        let params = ObjectStoreParams {
            storage_options_accessor: Some(accessor.clone()),
            ..Default::default()
        };
        let store = registry
            .get_store(Url::parse("file:///tmp").unwrap(), &params)
            .await
            .unwrap();
        assert_eq!(store.scheme(), "file");
        let provider_weak = Arc::downgrade(&provider);

        drop(store);
        drop(params);
        drop(accessor);
        drop(provider);
        drop(registry);

        assert!(
            provider_weak.upgrade().is_none(),
            "the object store cache retained the storage options provider"
        );
    }

    #[tokio::test]
    async fn test_new_store_bypasses_cache() {
        let registry = ObjectStoreRegistry::default();
        let url = Url::parse("memory://test").unwrap();
        let params = ObjectStoreParams::default();

        let first = registry.new_store(url.clone(), &params).await.unwrap();
        let second = registry.new_store(url, &params).await.unwrap();

        assert!(!Arc::ptr_eq(&first, &second));
        let stats = registry.stats();
        assert_eq!((stats.hits, stats.misses, stats.active_stores), (0, 0, 0));
    }

    /// A provider that builds a working in-memory store yet declares it can
    /// only offer unsafe commits, used to prove the declared capability is
    /// stamped onto the store the registry builds even for a known scheme.
    #[derive(Debug)]
    struct UnsafeMemoryProvider;

    #[lance_derive::async_trait]
    impl ObjectStoreProvider for UnsafeMemoryProvider {
        async fn new_store(
            &self,
            base_path: Url,
            params: &ObjectStoreParams,
        ) -> Result<ObjectStore> {
            MemoryStoreProvider.new_store(base_path, params).await
        }

        fn commit_handler(&self) -> Option<CommitHandlerType> {
            Some(CommitHandlerType::Unsafe)
        }

        fn calculate_object_store_prefix(
            &self,
            url: &Url,
            storage_options: Option<&HashMap<String, String>>,
        ) -> Result<String> {
            MemoryStoreProvider.calculate_object_store_prefix(url, storage_options)
        }
    }

    #[tokio::test]
    async fn test_provider_commit_handler_travels_with_store() {
        let url = Url::parse("memory://").unwrap();
        let params = ObjectStoreParams::default();
        let registry = ObjectStoreRegistry::default();
        registry.insert("memory", Arc::new(UnsafeMemoryProvider));

        let original = registry.get_store(url.clone(), &params).await.unwrap();
        let cached = registry.get_store(url.clone(), &params).await.unwrap();
        assert!(Arc::ptr_eq(&original, &cached));
        assert_eq!(
            cached.commit_handler_type(),
            Some(CommitHandlerType::Unsafe)
        );

        registry.insert("memory", Arc::new(MemoryStoreProvider));
        // An uncached build selects the new provider. The cached handle's
        // policy must still belong to the original store.
        let replacement = registry.new_store(url, &params).await.unwrap();
        assert_eq!(
            replacement.commit_handler_type(),
            Some(CommitHandlerType::ConditionalPut)
        );
        assert_eq!(
            cached.commit_handler_type(),
            Some(CommitHandlerType::Unsafe)
        );

        let mut rebound = cached.as_ref().clone();
        rebound.inner = replacement.inner.clone();
        assert_eq!(rebound.commit_handler_type(), None);
    }

    #[cfg(feature = "tencent")]
    #[tokio::test]
    async fn test_tencent_provider_commit_policy_follows_backend_under_alias() {
        let registry = ObjectStoreRegistry::default();
        registry.insert("tencent-test", Arc::new(tencent::TencentStoreProvider));
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(
                crate::object_store::StorageOptionsAccessor::with_static_options(HashMap::from([
                    (
                        "cos_endpoint".to_string(),
                        "https://cos.ap-shanghai.myqcloud.com".to_string(),
                    ),
                ])),
            )),
            ..Default::default()
        };
        let url = Url::parse("tencent-test://example-bucket/manifest").unwrap();
        let store = registry.new_store(url, &params).await.unwrap();
        assert_eq!(
            store.commit_handler_type(),
            Some(CommitHandlerType::TencentCos)
        );
    }
}
