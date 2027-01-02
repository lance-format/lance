// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, RwLock, Weak,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

use crate::local::LocalObjectReader;
use crate::scheduler::SchedulerErrorMode;
use crate::storage::uri_to_url;
use crate::storage::{Path, Result as StorageResult};
use crate::traits::Reader;
use crate::utils::tracking_store::IOTracker;

use super::{
    LocalDirOperations, MutationBackend, Storage, StorageOptions, StorageParams,
    tracing::StorageBackendTracingExt,
};
use url::Url;

use lance_core::error::{Error, LanceOptionExt, Result};

/// How local filesystem reads are dispatched for a [`BackendConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LocalIo {
    /// Route reads through the configured `StorageBackend`.
    #[default]
    Backend,
    /// Buffered local file reads using standard OS calls.
    Direct,
    /// Buffered local file reads using Linux io_uring.
    Uring,
    /// Direct local file reads using `O_DIRECT` (`file+direct://`).
    DirectIo,
}

/// Physical storage backend and capability metadata returned by [`StorageProvider::new_backend`].
///
/// Providers construct an uninstrumented [`crate::storage::StorageBackend`] and declare its
/// capabilities here; the registry owns handle construction, tracing, metrics, caller wrappers,
/// and per-binding IO tracking.
#[derive(Clone)]
pub struct BackendConfig {
    /// Replacing the backend invalidates capabilities specific to the original implementation.
    pub backend: Arc<dyn crate::storage::StorageBackend>,
    capability_owner: Weak<dyn crate::storage::StorageBackend>,
    /// Optional delete-only view of directory marker keys (wrapped alongside `backend`).
    pub(crate) directory_backend: Option<Arc<dyn crate::storage::StorageBackend>>,
    /// Stable identity prefix for cache keys; defaults to the provider's calculated prefix.
    pub store_prefix: Option<String>,
    /// Preferred read block size in bytes.
    pub block_size: usize,
    pub(crate) has_explicit_block_size: bool,
    pub(crate) max_iop_size: u64,
    /// Optional custom range-reader factory for this backend.
    pub(crate) range_reader_factory: Option<Arc<dyn RangeReaderFactory>>,
    /// Whether reads should use whole-page, unchunked range reads.
    pub(crate) whole_page_reads: bool,
    /// URI scheme identifying this backend (e.g., `"s3"`, `"file"`, `"memory"`).
    pub scheme: String,
    /// Default concurrent IO limit for this backend.
    pub io_parallelism: usize,
    /// Whether multipart uploads require equal-sized non-final parts (e.g., Cloudflare R2).
    pub use_constant_size_upload_parts: bool,
    /// Whether backend listings are guaranteed to be lexically ordered.
    pub list_is_lexically_ordered: bool,
    pub(crate) local_dir_operations: Option<Arc<dyn LocalDirOperations>>,
    pub(crate) local_fsync: bool,
    /// Whether local writers hand buffers to a dedicated thread (`local_writer_thread` option).
    pub(crate) local_writer_thread: bool,
    pub(crate) direct_local_io: bool,
    pub(crate) local_io: LocalIo,
    pub(crate) native_local_writer: bool,
    /// Whether this backend exposes local directory semantics.
    pub is_local: bool,
    /// Whether this backend uses remote/cloud IO policies.
    pub is_remote: bool,
    pub(crate) prefers_lite_scheduler: bool,
    /// Largest single-request server-side copy supported; `None` means no known limit.
    pub max_single_copy_size: Option<u64>,
    pub(crate) commit_handler_type: Option<CommitHandlerType>,
    pub(in crate::storage) mutation_backend: Option<MutationBackend>,
    pub(crate) opendal_path_encoding: bool,
    pub(crate) native_s3_lister_backend: bool,
    pub(crate) builtin_physical_store: Option<BuiltinPhysicalStoreKind>,
    pub(crate) physical_store_id: Option<super::PhysicalStoreId>,
    pub(crate) physical_store_provenance: Option<BuiltinPhysicalProviderKind>,
}

impl BackendConfig {
    /// Describe a backend with conservative defaults and a 64 KiB read block.
    /// Native filesystem access is reserved for the built-in file provider.
    pub fn new(
        backend: Arc<dyn crate::storage::StorageBackend>,
        scheme: impl Into<String>,
    ) -> Self {
        Self {
            capability_owner: Arc::downgrade(&backend),
            backend,
            directory_backend: None,
            store_prefix: None,
            block_size: 64 * 1024,
            has_explicit_block_size: false,
            max_iop_size: *super::DEFAULT_MAX_IOP_SIZE,
            range_reader_factory: None,
            whole_page_reads: false,
            scheme: scheme.into(),
            io_parallelism: super::DEFAULT_CLOUD_IO_PARALLELISM,
            use_constant_size_upload_parts: false,
            list_is_lexically_ordered: false,
            local_dir_operations: None,
            local_fsync: false,
            local_writer_thread: false,
            direct_local_io: false,
            local_io: LocalIo::Backend,
            native_local_writer: false,
            is_local: false,
            is_remote: true,
            prefers_lite_scheduler: false,
            max_single_copy_size: None,
            commit_handler_type: None,
            mutation_backend: None,
            opendal_path_encoding: false,
            native_s3_lister_backend: false,
            builtin_physical_store: None,
            physical_store_id: None,
            physical_store_provenance: None,
        }
    }

    /// Set an explicit block size on this backend configuration.
    pub fn with_block_size(mut self, block_size: usize) -> Self {
        self.block_size = block_size;
        self.has_explicit_block_size = true;
        self
    }

    /// Install a custom range-reader factory for this backend.
    pub fn with_range_reader_factory(mut self, factory: Arc<dyn RangeReaderFactory>) -> Self {
        self.range_reader_factory = Some(factory);
        self
    }

    /// Set whether this backend uses remote/cloud I/O policies.
    ///
    /// This only controls `is_remote`; local directory semantics (`is_local`) are
    /// independent and must be configured by the provider.
    pub fn with_is_remote(mut self, is_remote: bool) -> Self {
        self.is_remote = is_remote;
        self
    }

    /// Set the largest single range read issued by this backend.
    pub fn with_max_iop_size(mut self, max_iop_size: u64) -> Self {
        self.max_iop_size = max_iop_size;
        self
    }

    /// Set whether this backend supports whole-page reads without the default
    /// 8 MiB chunk split and tail parallel-read split.
    pub fn with_whole_page_reads(mut self, whole_page_reads: bool) -> Self {
        self.whole_page_reads = whole_page_reads;
        self
    }

    /// Set whether this backend prefers the lite scheduler.
    pub fn with_prefers_lite_scheduler(mut self, prefers_lite: bool) -> Self {
        self.prefers_lite_scheduler = prefers_lite;
        self
    }
}

impl std::fmt::Debug for BackendConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackendConfig")
            .field("backend", &self.backend)
            .field("scheme", &self.scheme)
            .field(
                "has_range_reader_factory",
                &self.range_reader_factory.is_some(),
            )
            .field("whole_page_reads", &self.whole_page_reads)
            .finish_non_exhaustive()
    }
}

/// Read-only runtime context passed to a [`RangeReaderFactory`].
///
/// The context deliberately does not expose a `&Storage` reference, which
/// makes recursive calls back into `Storage::open_range_reader` impossible at
/// compile time.
#[derive(Debug, Clone)]
pub struct ReaderOpenContext<'a> {
    scheme: &'a str,
    store_prefix: &'a str,
    path: &'a Path,
    known_size: Option<u64>,
    expected_etag: Option<&'a str>,
    block_size: usize,
    effective_io_parallelism: usize,
    io_parallelism_override: Option<usize>,
    io_tracker: Arc<IOTracker>,
}

impl<'a> ReaderOpenContext<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        scheme: &'a str,
        store_prefix: &'a str,
        path: &'a Path,
        known_size: Option<u64>,
        expected_etag: Option<&'a str>,
        block_size: usize,
        effective_io_parallelism: usize,
        io_parallelism_override: Option<usize>,
        io_tracker: Arc<IOTracker>,
    ) -> Self {
        Self {
            scheme,
            store_prefix,
            path,
            known_size,
            expected_etag,
            block_size,
            effective_io_parallelism,
            io_parallelism_override,
            io_tracker,
        }
    }

    pub fn scheme(&self) -> &'a str {
        self.scheme
    }

    pub fn store_prefix(&self) -> &'a str {
        self.store_prefix
    }

    pub fn path(&self) -> &'a Path {
        self.path
    }

    pub fn known_size(&self) -> Option<u64> {
        self.known_size
    }

    /// Expected generation tag supplied by
    /// [`Storage::open_with_expected_generation`](super::Storage::open_with_expected_generation).
    ///
    /// When this is `Some(etag)`, a [`RangeReaderFactory`] that returns
    /// `Ok(Some(reader))` MUST verify that the opened object still matches both
    /// this etag and [`Self::known_size`] (for example by delegating to
    /// [`Self::open_local_fallback`] or by validating backend metadata). On a
    /// mismatch it must return [`Error::Precondition`](super::Error::Precondition).
    /// If the backend cannot validate generations, it MUST return `Ok(None)` so
    /// that `Storage` falls back to its built-in generation-checked reader.
    /// Factories must never silently ignore `expected_etag`.
    pub fn expected_etag(&self) -> Option<&'a str> {
        self.expected_etag
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Effective I/O parallelism after applying `StorageParams` and
    /// environment overrides (always at least 1).
    pub fn io_parallelism(&self) -> usize {
        self.effective_io_parallelism
    }

    /// Explicit I/O parallelism override, or `None` when the provider default
    /// should be used.
    pub fn io_parallelism_override(&self) -> Option<usize> {
        self.io_parallelism_override
    }

    pub fn io_tracker(&self) -> &Arc<IOTracker> {
        &self.io_tracker
    }

    /// Open a local `LocalObjectReader` with IOTracker accounting, generation
    /// checking and `RWF_NOWAIT` probing, using `local_fs_path` for the physical
    /// file and `self.path` as the logical path exposed by the reader.
    pub async fn open_local_fallback(
        &self,
        local_fs_path: &std::path::Path,
    ) -> StorageResult<Box<dyn Reader>> {
        if !local_fs_path.is_absolute() {
            return Err(crate::storage::Error::InvalidInput {
                source: Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "local_fs_path must be absolute",
                )),
            });
        }
        LocalObjectReader::open_at_local_path_with_tracker(
            self.path,
            local_fs_path,
            self.block_size,
            self.known_size,
            Arc::clone(&self.io_tracker),
            self.effective_io_parallelism,
            self.expected_etag,
        )
        .await
        .map_err(super::local_storage_error)
    }
}

/// Factory that can provide a custom [`Reader`] for a storage backend.
///
/// Returning `Ok(None)` falls back to the storage backend's built-in reader.
///
/// # Generation consistency
///
/// When [`ReaderOpenContext::expected_etag`] is `Some(etag)` (passed by
/// [`Storage::open_with_expected_generation`](super::Storage::open_with_expected_generation)),
/// a factory that returns `Ok(Some(reader))` MUST ensure the opened object
/// still matches both `etag` and [`ReaderOpenContext::known_size`] (for example
/// via [`ReaderOpenContext::open_local_fallback`] or equivalent backend
/// metadata validation), returning
/// [`Error::Precondition`](super::Error::Precondition) on mismatch. A backend
/// that cannot validate generations MUST return `Ok(None)` so that `Storage`
/// falls back to its built-in generation-checked reader; it must never silently
/// ignore `expected_etag`.
///
/// # I/O accounting
///
/// Custom readers bypass the `StorageBackend` wrapper. To keep
/// [`Storage::io_stats_incremental`](super::Storage::io_stats_incremental)
/// accurate, readers MUST report successful reads with actual transferred byte
/// counts through [`ReaderOpenContext::io_tracker`]'s
/// [`IOTracker::record_read`](crate::utils::tracking_store::IOTracker::record_read).
/// Calling `io_tracker.begin_io("get")` and `IoMetricsGuard::record` is optional
/// and only publishes transport metrics when the `metrics` feature is enabled;
/// it does not update `io_stats_incremental()`. Failed or short reads must not
/// report successful bytes.
#[lance_derive::async_trait]
pub trait RangeReaderFactory: std::fmt::Debug + Send + Sync {
    async fn open_range_reader(
        &self,
        ctx: ReaderOpenContext<'_>,
    ) -> StorageResult<Option<Box<dyn Reader>>>;
}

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
pub(in crate::storage) mod opendal;
#[cfg(feature = "oss")]
pub mod oss;
pub mod shared_memory;
#[cfg(feature = "tencent")]
pub mod tencent;
#[cfg(feature = "tos")]
pub mod tos;

/// Store policy for publishing new manifest versions.
///
/// See [`StorageProvider::commit_handler`] to select a policy at registration.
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

/// Built-in physical backend provenance tag for [`Storage`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinPhysicalStoreKind {
    Local,
    Aws,
    Azure,
    Gcp,
    GooseFs,
    Oss,
    Tencent,
    Tos,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BuiltinPhysicalProviderKind {
    Physical(BuiltinPhysicalStoreKind),
    Memory,
    SharedMemory,
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuiltinPhysicalProviderToken(BuiltinPhysicalProviderKind);

impl BuiltinPhysicalProviderToken {
    pub(crate) const fn new(kind: BuiltinPhysicalStoreKind) -> Self {
        Self(BuiltinPhysicalProviderKind::Physical(kind))
    }

    pub(crate) const fn memory() -> Self {
        Self(BuiltinPhysicalProviderKind::Memory)
    }

    pub(crate) const fn shared_memory() -> Self {
        Self(BuiltinPhysicalProviderKind::SharedMemory)
    }

    pub(crate) const fn kind(self) -> Option<BuiltinPhysicalStoreKind> {
        match self.0 {
            BuiltinPhysicalProviderKind::Physical(kind) => Some(kind),
            BuiltinPhysicalProviderKind::Memory | BuiltinPhysicalProviderKind::SharedMemory => None,
        }
    }

    pub(crate) const fn provenance(self) -> BuiltinPhysicalProviderKind {
        self.0
    }
}

#[lance_derive::async_trait]
pub trait StorageProvider: std::fmt::Debug + Sync + Send {
    /// Construct the physical [`crate::storage::StorageBackend`] and its capability metadata
    /// without installing caller wrappers or IO tracking.
    async fn new_backend(&self, base_path: Url, params: &StorageParams) -> Result<BackendConfig>;

    /// Build a backend for an authorized table or base read.
    ///
    /// Providers whose resolved target can drift across credential refreshes
    /// (such as unpinned Hugging Face stores) can override this to pin the
    /// initial revision.
    async fn new_backend_for_authorized_read(
        &self,
        base_path: Url,
        params: &StorageParams,
    ) -> Result<BackendConfig> {
        self.new_backend(base_path, params).await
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
        Path::from_url_path(url.path()).map_err(|e| Error::invalid_input_source(Box::new(e)))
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
    fn calculate_storage_prefix(
        &self,
        url: &Url,
        _storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        Ok(format!("{}${}", url.scheme(), url.authority()))
    }

    /// Calculate the prefix used to decide whether an absolute URI belongs to a
    /// store configured with the given storage options.
    ///
    /// Unlike [`Self::calculate_storage_prefix`], options that describe a
    /// different scope of the same store return `Ok(None)` instead of an error.
    /// This lets a base search skip unrelated bases, such as a different pinned
    /// revision, while keeping malformed URIs and genuinely invalid
    /// configurations as errors.
    fn calculate_storage_prefix_for_match(
        &self,
        url: &Url,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<Option<String>> {
        self.calculate_storage_prefix(url, storage_options)
            .map(Some)
    }

    #[doc(hidden)]
    fn builtin_physical_provider_token(&self) -> Option<BuiltinPhysicalProviderToken> {
        None
    }
}

/// Default smallest cache size at which [`StorageRegistry::get_store()`]
/// sweeps out dead entries; see [`StorageRegistry::set_min_prune_threshold()`].
pub const DEFAULT_MIN_PRUNE_THRESHOLD: usize = 64;

/// Statistics for the object store registry cache.
#[derive(Debug, Clone, Default)]
pub struct StorageRegistryStats {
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
struct ProviderIdentity(Weak<dyn StorageProvider>);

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
struct StorageCacheKey {
    provider: ProviderIdentity,
    metrics_base: String,
    #[cfg(feature = "huggingface")]
    hf_authority: Option<String>,
    params: StorageParams,
    accessor_id: Option<String>,
    local_io: LocalIo,
    scheduler_error_mode: SchedulerErrorMode,
    pin_default_revision: bool,
}

impl StorageCacheKey {
    fn new(
        provider: &Arc<dyn StorageProvider>,
        metrics_base: String,
        #[cfg(feature = "huggingface")] hf_authority: Option<String>,
        params: &StorageParams,
        local_io: LocalIo,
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
            metrics_base,
            #[cfg(feature = "huggingface")]
            hf_authority,
            params,
            accessor_id,
            local_io,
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
/// - `file-object-store`: A local file object store that uses the Storage API,
///   for all operations. Used for testing with Storage wrappers.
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
pub struct StorageRegistry {
    providers: RwLock<HashMap<String, Arc<dyn StorageProvider>>>,
    // Cache of object stores currently in use. We use a weak reference so the
    // cache itself doesn't keep them alive if no object store is actually using
    // it.
    active_stores: RwLock<HashMap<StorageCacheKey, Weak<Storage>>>,
    // Held by `get_store` while it builds the store for a key, so concurrent
    // cold calls for that key wait for one build instead of each making one.
    building: Mutex<HashMap<StorageCacheKey, BuildLock>>,
    // Floor for `prune_threshold`; 0 disables the sweep.
    min_prune_threshold: AtomicUsize,
    // Cache size at which `get_store` sweeps out dead entries before inserting.
    prune_threshold: AtomicUsize,
    // Cache statistics
    hits: AtomicU64,
    misses: AtomicU64,
}

impl StorageRegistry {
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
    /// use lance_io::storage::StorageRegistry;
    /// # fn configured() -> lance_core::Result<()> {
    /// let registry = StorageRegistry::default()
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
    /// [`STORAGE_CACHE_PRUNE_THRESHOLD_OPTION`] storage option, e.g. from
    /// the storage options a namespace returns in `describe_table`.
    ///
    /// [`STORAGE_CACHE_PRUNE_THRESHOLD_OPTION`]: crate::storage::STORAGE_CACHE_PRUNE_THRESHOLD_OPTION
    pub fn set_min_prune_threshold(&self, threshold: usize) {
        self.min_prune_threshold.store(threshold, Ordering::Relaxed);
        self.prune_threshold.store(threshold, Ordering::Relaxed);
    }

    /// Get the object store provider for a given scheme.
    pub fn get_provider(&self, scheme: &str) -> Option<Arc<dyn StorageProvider>> {
        self.providers
            .read()
            .expect("StorageRegistry lock poisoned")
            .get(scheme)
            .cloned()
    }

    /// Get a list of all active object stores.
    ///
    /// Calling this will also clean up any weak references to object stores that
    /// are no longer valid.
    pub fn active_stores(&self) -> Vec<Arc<Storage>> {
        let mut found_inactive = false;
        let output = self
            .active_stores
            .read()
            .expect("StorageRegistry lock poisoned")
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
                .expect("StorageRegistry lock poisoned");
            cache_lock.retain(|_, weak| weak.upgrade().is_some());
        }
        output
    }

    /// Get cache statistics for monitoring and debugging.
    ///
    /// Returns the number of cache hits, misses, and currently active stores.
    /// This is useful for detecting configuration issues that cause excessive
    /// cache misses (e.g., storage options that vary per-request).
    pub fn stats(&self) -> StorageRegistryStats {
        let active_stores = self
            .active_stores
            .read()
            .map(|s| s.values().filter(|w| w.strong_count() > 0).count())
            .unwrap_or(0);
        StorageRegistryStats {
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
        provider: Arc<dyn StorageProvider>,
        base_path: Url,
        params: &StorageParams,
        metrics_base: &str,
        store_prefix: &str,
        scheduler_error_mode: SchedulerErrorMode,
        authorized_read: bool,
    ) -> Result<Arc<Storage>> {
        let mut config = if authorized_read {
            provider
                .new_backend_for_authorized_read(base_path, params)
                .await?
        } else {
            provider.new_backend(base_path, params).await?
        };
        // A custom provider can delegate construction to a built-in and then
        // substitute its own backend. Never bypass that backend via native I/O
        // or assume it shares the original provider's publication and listing rules.
        if !config
            .capability_owner
            .ptr_eq(&Arc::downgrade(&config.backend))
        {
            config.local_io = LocalIo::Backend;
            config.direct_local_io = false;
            config.local_dir_operations = None;
            config.directory_backend = None;
            config.mutation_backend = None;
            config.commit_handler_type = None;
            config.native_s3_lister_backend = false;
            config.builtin_physical_store = None;
            config.physical_store_id = None;
            config.physical_store_provenance = None;
            config.opendal_path_encoding = false;
            // A replacement backend may enforce its own read policy. A factory
            // installed for the delegated backend must not bypass it.
            config.range_reader_factory = None;
        }
        let provider_token = provider.builtin_physical_provider_token();
        let builtin_physical_store = provider_token
            .and_then(BuiltinPhysicalProviderToken::kind)
            .filter(|kind| config.builtin_physical_store == Some(*kind));
        let provenance_matches = provider_token
            .map(BuiltinPhysicalProviderToken::provenance)
            .is_some_and(|provenance| config.physical_store_provenance == Some(provenance));
        if !provenance_matches {
            config.physical_store_id = None;
        }
        let commit_handler_type = provider
            .commit_handler()
            .or(config.commit_handler_type)
            .unwrap_or_default();

        let mut store = Self::assemble(config, params, store_prefix, scheduler_error_mode)?;
        // Providers only know the explicit parameter; the storage option is
        // applied here so every store honours it the same way.
        if let Some(block_size) = params.resolved_block_size()? {
            store.block_size = block_size;
            store.has_explicit_block_size = true;
        }
        store.commit_handler_type = Some(commit_handler_type);
        store.builtin_physical_store = builtin_physical_store;

        store.inner = store.inner.traced();
        if let Some(directory_backend) = store.directory_backend.take() {
            store.directory_backend = Some(directory_backend.traced());
        }

        // Label metrics by the store's unique prefix (e.g. `s3$bucket`,
        // `az$container@account`) so multiple stores on one cloud differ, or by
        // the dataset URI when the label mode asks for it.
        crate::storage::meter_store(&mut store.inner, &mut store.io_tracker, metrics_base);
        if let Some(directory_backend) = &mut store.directory_backend {
            crate::storage::meter_store(directory_backend, &mut store.io_tracker, metrics_base);
        }

        for wrapper in &params.backend_wrappers {
            store.apply_wrapper(wrapper.as_ref());
        }

        // Always wrap with IO tracking
        store.track_io();

        Ok(Arc::new(store))
    }

    // Both asynchronous providers and infallible built-ins finish through this path.
    pub(crate) fn assemble(
        config: BackendConfig,
        params: &StorageParams,
        store_prefix: &str,
        scheduler_error_mode: SchedulerErrorMode,
    ) -> Result<Storage> {
        super::validate_io_parallelism(config.io_parallelism)?;
        if config.max_iop_size == 0 {
            return Err(Error::invalid_input("max_iop_size must be greater than 0"));
        }
        let io_parallelism = params.resolved_io_parallelism(config.io_parallelism)?;
        let download_retry_count =
            StorageOptions::new(params.storage_options().cloned().unwrap_or_default())
                .download_retry_count();
        let physical_store_id = if params.has_http_client_wrapper()
            || config.range_reader_factory.is_some()
            || params
                .storage_options()
                .is_some_and(super::physical_id::has_custom_headers_or_proxy)
        {
            None
        } else {
            config.physical_store_id
        };
        Ok(Storage {
            inner: config.backend,
            external_blob_inner: None,
            _external_blob_origin: None,
            mutation_backend: config.mutation_backend,
            opendal_path_encoding: config.opendal_path_encoding,
            commit_handler_type: config.commit_handler_type,
            native_s3_lister_backend: config.native_s3_lister_backend,
            builtin_physical_store: config.builtin_physical_store,
            physical_store_id,
            local_dir_operations: config.local_dir_operations,
            directory_backend: config.directory_backend,
            local_fsync: config.local_fsync,
            local_writer_thread: config.local_writer_thread,
            direct_local_io: config.direct_local_io,
            local_io: config.local_io,
            native_local_writer: config.native_local_writer,
            is_local: config.is_local,
            is_remote: config.is_remote,
            prefers_lite_scheduler: config.prefers_lite_scheduler,
            max_single_copy_size: config.max_single_copy_size,
            scheme: config.scheme,
            block_size: config.block_size,
            has_explicit_block_size: config.has_explicit_block_size,
            max_iop_size: config.max_iop_size,
            range_reader_factory: config.range_reader_factory,
            whole_page_reads: config.whole_page_reads,
            has_backend_wrapper: false,
            use_constant_size_upload_parts: config.use_constant_size_upload_parts,
            list_is_lexically_ordered: config.list_is_lexically_ordered,
            io_parallelism,
            download_retry_count,
            scheduler_error_mode,
            io_tracker: Default::default(),
            store_prefix: config
                .store_prefix
                .unwrap_or_else(|| store_prefix.to_owned()),
        })
    }

    pub(super) fn local() -> Storage {
        Self::builtin(local::FileStoreProvider::default_backend())
    }

    pub(super) fn memory() -> Storage {
        Self::builtin(memory::MemoryStoreProvider::default_backend())
    }

    fn builtin(config: BackendConfig) -> Storage {
        let prefix = config.scheme.clone();
        Self::assemble(
            config,
            &StorageParams::default(),
            &prefix,
            SchedulerErrorMode::default(),
        )
        .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Build a fresh object store without consulting or populating the cache.
    ///
    /// Callers should retain the returned [`Arc`] for as long as they want to
    /// reuse provider-local state such as HTTP clients and rate limiters.
    #[doc(hidden)]
    pub async fn new_store(&self, base_path: Url, params: &StorageParams) -> Result<Arc<Storage>> {
        self.new_store_impl(base_path, params, false).await
    }

    #[doc(hidden)]
    pub async fn new_store_for_authorized_read(
        &self,
        base_path: Url,
        params: &StorageParams,
    ) -> Result<Arc<Storage>> {
        self.new_store_impl(base_path, params, true).await
    }

    async fn new_store_impl(
        &self,
        base_path: Url,
        params: &StorageParams,
        authorized_read: bool,
    ) -> Result<Arc<Storage>> {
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
            provider.calculate_storage_prefix(&base_path, params.storage_options())?;
        let metrics_base = crate::storage::metrics_base(&store_prefix, &base_path);

        Self::build_store(
            provider,
            base_path,
            params,
            &metrics_base,
            &store_prefix,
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
    pub async fn get_store(&self, base_path: Url, params: &StorageParams) -> Result<Arc<Storage>> {
        self.get_store_impl(base_path, params, false).await
    }

    #[doc(hidden)]
    pub async fn get_store_for_authorized_read(
        &self,
        base_path: Url,
        params: &StorageParams,
    ) -> Result<Arc<Storage>> {
        self.get_store_impl(base_path, params, true).await
    }

    async fn get_store_impl(
        &self,
        base_path: Url,
        params: &StorageParams,
        authorized_read: bool,
    ) -> Result<Arc<Storage>> {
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
                StorageOptions(options.clone()).storage_cache_prune_threshold()?
            && threshold != self.min_prune_threshold.load(Ordering::Relaxed)
        {
            self.set_min_prune_threshold(threshold);
        }

        // Dataset metrics labels require separate metered stores per dataset.
        let store_prefix =
            provider.calculate_storage_prefix(&base_path, params.storage_options())?;
        let metrics_base = crate::storage::metrics_base(&store_prefix, &base_path);
        // Legacy HF prefixes can be shared by distinct repositories. Include
        // the full authority independently of the label attached to the store.
        #[cfg(feature = "huggingface")]
        let hf_authority = if scheme == "hf" {
            Some(super::hf_storage_authority(
                &super::parse_hf_url(&base_path)?,
                params.storage_options(),
            )?)
        } else {
            None
        };
        #[cfg(feature = "huggingface")]
        let pin_default_revision =
            authorized_read && huggingface::needs_default_revision_pin(&base_path, params)?;
        #[cfg(not(feature = "huggingface"))]
        let pin_default_revision = false;
        // A dynamic accessor can share its ID across different initial read options.
        let local_io = match provider
            .builtin_physical_provider_token()
            .and_then(BuiltinPhysicalProviderToken::kind)
        {
            Some(BuiltinPhysicalStoreKind::Local) => local::local_reader(scheme, params)?,
            _ => LocalIo::Backend,
        };
        let cache_key = StorageCacheKey::new(
            &provider,
            metrics_base.clone(),
            #[cfg(feature = "huggingface")]
            hf_authority,
            params,
            local_io,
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
                        .expect("StorageRegistry lock poisoned");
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

        let store = Self::build_store(
            provider,
            base_path,
            params,
            &metrics_base,
            &store_prefix,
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

    /// Calculate the datastore prefix based on the URI and the storage options.
    /// The data store prefix should uniquely identify the datastore.
    pub fn calculate_storage_prefix(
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
            Some(provider) => provider.calculate_storage_prefix(&url, storage_options),
        }
    }
}

impl Default for StorageRegistry {
    fn default() -> Self {
        let mut providers: HashMap<String, Arc<dyn StorageProvider>> = HashMap::new();

        providers.insert("memory".into(), Arc::new(memory::MemoryStoreProvider));
        providers.insert(
            "shared-memory".into(),
            Arc::new(shared_memory::SharedMemoryStoreProvider::default()),
        );
        providers.insert("file".into(), Arc::new(local::FileStoreProvider));
        // The "file" scheme has special optimized code paths that bypass
        // the Storage API for better performance. However, this can make it
        // hard to test when using backend wrappers, such as IOTracker.
        // So we provide a "file-object-store" scheme that uses the Storage API.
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

impl StorageRegistry {
    /// Add a new object store provider to the registry. The provider will be used
    /// in [`Self::get_store()`] when a URL is passed with a matching scheme.
    pub fn insert(&self, scheme: &str, provider: Arc<dyn StorageProvider>) {
        self.providers
            .write()
            .expect("StorageRegistry lock poisoned")
            .insert(scheme.into(), provider);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::time::Duration;

    use super::*;
    use crate::scheduler::SCHEDULER_ERROR_MODE_STORAGE_OPTION;
    use crate::storage::STORAGE_CACHE_PRUNE_THRESHOLD_OPTION;
    use crate::storage::providers::memory::MemoryStoreProvider;
    use crate::storage::{BackendWrapper, StorageBackend};
    use crate::storage::{StorageOptionsAccessor, StorageOptionsProvider};
    use rstest::rstest;

    /// Local read options cannot enable a scheme removed by the embedder.
    #[tokio::test]
    async fn test_file_direct_requires_explicit_registration() {
        let registry = StorageRegistry::default();
        assert!(registry.get_provider("file+direct").is_none());
        let registry = registry
            .without_providers(["file", "file-object-store", "file+uring"])
            .unwrap();
        for scheme in ["file", "file-object-store", "file+uring", "file+direct"] {
            assert!(registry.get_provider(scheme).is_none(), "{scheme}");
        }
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([("local_read_mode".into(), "direct".into())]),
            ))),
            ..Default::default()
        };
        let error = registry
            .get_store(Url::parse("file:///tmp/a").unwrap(), &params)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("No object store provider found"));
        registry.insert("file+direct", Arc::new(local::FileStoreProvider));
        assert!(registry.get_provider("file+direct").is_some());
    }

    #[tokio::test]
    async fn test_replaced_local_backend_cannot_bypass_the_provider() {
        let dir = lance_core::utils::tempfile::TempStdDir::default();
        let url = Url::from_directory_path(&dir).unwrap();
        let params = StorageParams::default();
        let mut config = local::FileStoreProvider
            .new_backend(url.clone(), &params)
            .await
            .unwrap();
        config.backend = crate::utils::testing::memory_backend();
        let store = crate::utils::testing::TestStorageProvider(config).build(url, &params);
        let path = Path::from_absolute_path(dir.join("data")).unwrap();
        store.put_payload(&path, "in memory".into()).await.unwrap();
        std::fs::write(dir.join("data"), b"on disk").unwrap();

        assert_eq!(store.read_one_all(&path).await.unwrap(), "in memory");
        assert!(store.native_initial_manifest_fsync().is_none());
    }

    #[tokio::test]
    async fn test_without_providers_discards_cached_bindings() {
        let registry = StorageRegistry::default();
        let params = StorageParams::default();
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

    #[derive(Debug)]
    struct DummyProvider;

    #[lance_derive::async_trait]
    impl StorageProvider for DummyProvider {
        async fn new_backend(
            &self,
            _base_path: Url,
            _params: &StorageParams,
        ) -> Result<BackendConfig> {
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
    impl StorageProvider for SchedulerModeIgnoringStoreProvider {
        async fn new_backend(
            &self,
            _base_path: Url,
            _params: &StorageParams,
        ) -> Result<BackendConfig> {
            Ok(MemoryStoreProvider::default_backend())
        }
    }

    /// A failed page request must never be retried as a full listing.
    struct DeniedLister;

    #[lance_derive::async_trait]
    impl object_store::list::PaginatedListStore for DeniedLister {
        async fn list_paginated(
            &self,
            _prefix: Option<&str>,
            _opts: object_store::list::PaginatedListOptions,
        ) -> object_store::Result<object_store::list::PaginatedListResult> {
            Err(object_store::Error::PermissionDenied {
                path: "protected".into(),
                source: "page access denied".into(),
            })
        }
    }

    /// A provider whose backend supports paginated listing, which the memory store does not.
    #[derive(Debug)]
    struct PaginatedProvider;

    #[lance_derive::async_trait]
    impl StorageProvider for PaginatedProvider {
        async fn new_backend(
            &self,
            _base_path: Url,
            _params: &StorageParams,
        ) -> Result<BackendConfig> {
            let mem = Arc::new(object_store::memory::InMemory::new());
            let backend = crate::storage::backend::object_store::from_object_store_with_pagination(
                mem,
                Arc::new(DeniedLister),
            );
            let mut config = BackendConfig::new(backend, "memory");
            config.store_prefix = Some("memory".to_string());
            Ok(config)
        }

        fn calculate_storage_prefix(
            &self,
            _url: &Url,
            _storage_options: Option<&HashMap<String, String>>,
        ) -> Result<String> {
            Ok("memory".to_string())
        }
    }

    /// Swaps the backend out for an empty one (giving up pushdown) or keeps the original
    /// (retaining pushdown), recording the prefix each call was labelled with.
    #[derive(Debug)]
    struct RecordingWrapper {
        keep_pushdown: bool,
        prefixes: Mutex<Vec<String>>,
    }

    impl BackendWrapper for RecordingWrapper {
        fn wrap(
            &self,
            store_prefix: &str,
            original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            self.prefixes
                .lock()
                .unwrap()
                .push(format!("wrap@{store_prefix}"));
            if self.keep_pushdown {
                original
            } else {
                crate::storage::backend::object_store::from_object_store(Arc::new(
                    object_store::memory::InMemory::new(),
                ))
            }
        }
    }

    /// A decorator supplied through [`StorageParams`] wraps the backend directly so
    /// `read_dir_page` always passes through it — when the wrapper replaces the backend
    /// without implementing `list_paginated`, listings fall back to full listing through
    /// the wrapped backend rather than bypassing it.
    #[rstest]
    #[case::keeps_the_pushdown(true)]
    #[case::gives_up_the_pushdown(false)]
    #[tokio::test]
    async fn test_pagination_falls_back_only_when_the_wrapped_backend_lacks_support(
        #[case] keep_pushdown: bool,
    ) {
        let wrapper = Arc::new(RecordingWrapper {
            keep_pushdown,
            prefixes: Mutex::new(Vec::new()),
        });
        let registry = StorageRegistry::default();
        registry.insert("pagmem", Arc::new(PaginatedProvider));

        let store = registry
            .get_store(
                Url::parse("pagmem:///").unwrap(),
                &StorageParams {
                    backend_wrappers: vec![wrapper.clone()],
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        assert_eq!(*wrapper.prefixes.lock().unwrap(), vec!["wrap@memory"]);
        let page = store
            .read_dir_page(Path::from(""), Default::default())
            .await;
        if keep_pushdown {
            let error = page.unwrap_err();
            assert!(
                matches!(error, crate::storage::Error::PermissionDenied { .. }),
                "{error}"
            );
            assert!(error.to_string().contains("page access denied"), "{error}");
        } else {
            let page = page.unwrap();
            assert!(page.result.common_prefixes.is_empty());
            assert!(page.result.objects.is_empty());
        }
    }

    #[test]
    fn test_calculate_storage_prefix() {
        let provider = DummyProvider;
        let url = Url::parse("dummy://blah/path").unwrap();
        assert_eq!(
            "dummy$blah",
            provider.calculate_storage_prefix(&url, None).unwrap()
        );
    }

    #[tokio::test]
    async fn test_get_store_resolves_base_scoped_options() {
        let registry = StorageRegistry::default();
        let url = Url::parse("memory://test").unwrap();

        let with_scoped = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("shared".to_string(), "value".to_string()),
                    ("base_1.account_key".to_string(), "base1-key".to_string()),
                ]),
            ))),
            ..Default::default()
        };
        let without_scoped = StorageParams {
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

    #[rstest]
    #[case::direct("local_read_mode", "direct")]
    #[case::uring("local_read_engine", "io_uring")]
    #[tokio::test]
    async fn test_local_read_requires_native_reader(#[case] key: &str, #[case] value: &str) {
        let registry = StorageRegistry::default();
        let url = Url::parse("file:///tmp/a").unwrap();
        let mut params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([(key.into(), value.into())]),
            ))),
            ..Default::default()
        };
        if !cfg!(target_os = "linux") {
            let error = registry.get_store(url.clone(), &params).await.unwrap_err();
            assert!(error.to_string().contains("requires Linux"), "{error}");
        }
        params.backend_wrappers.push(Arc::new(RecordingWrapper {
            keep_pushdown: false,
            prefixes: Mutex::default(),
        }));
        let error = registry.new_store(url, &params).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("unwrapped native local file reader"),
            "{error}"
        );
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn test_local_read_options_with_shared_accessor_id() {
        let registry = StorageRegistry::default();
        let url = Url::parse("file:///tmp/a").unwrap();
        let provider = Arc::new(StableStorageOptionsProvider);
        let params_for = |key: &str, value: &str| StorageParams {
            storage_options_accessor: Some(Arc::new(
                StorageOptionsAccessor::with_initial_and_provider(
                    HashMap::from([(key.to_owned(), value.to_owned())]),
                    provider.clone(),
                ),
            )),
            ..Default::default()
        };
        let buffered = registry
            .get_store(url.clone(), &params_for("local_read_mode", "buffered"))
            .await
            .unwrap();
        let direct = registry
            .get_store(url.clone(), &params_for("LOCAL_READ_MODE", " Direct "))
            .await
            .unwrap();
        let uring = registry
            .get_store(url.clone(), &params_for("local_read_engine", "io_uring"))
            .await
            .unwrap();
        assert_eq!(buffered.local_io, LocalIo::Direct);
        assert!(direct.is_direct_io());
        assert!(direct.supports_whole_page_reads());
        assert!(direct.max_iop_size() >= crate::storage::DIRECT_IO_MIN_IOP_SIZE);
        assert!(uring.prefers_lite_scheduler());
        let physical_id = buffered.physical_store_id().unwrap();
        for store in [buffered, direct, uring] {
            assert_eq!(store.physical_store_id(), Some(physical_id));
            assert_eq!(store.scheme(), "file");
            assert!(store.uses_native_local_writer());
        }
        assert_eq!(registry.stats().misses, 3);
    }

    #[tokio::test]
    async fn test_provider_cache_separates_and_validates_scheduler_error_mode() {
        let registry = StorageRegistry::default();
        let url = Url::parse("memory:///table").unwrap();
        let storage_options_provider = Arc::new(StableStorageOptionsProvider);
        let params_for = |value: &str| StorageParams {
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
        let registry = StorageRegistry::empty();
        registry.insert(
            "custom-memory",
            Arc::new(SchedulerModeIgnoringStoreProvider),
        );
        let params = StorageParams {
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
    fn test_calculate_storage_scheme_not_found() {
        let registry = StorageRegistry::empty();
        registry.insert("dummy", Arc::new(DummyProvider));
        let s = "Invalid user input: No object store provider found for scheme: 'dummy2'\nValid schemes: dummy";
        let result = registry
            .calculate_storage_prefix("dummy2://mybucket/my/long/path", None)
            .expect_err("expected error")
            .to_string();
        assert_eq!(s, &result[..s.len()]);
    }

    // Test that paths without a scheme get treated as local paths.
    #[test]
    fn test_calculate_storage_prefix_for_local() {
        let registry = StorageRegistry::empty();
        assert_eq!(
            "file",
            registry
                .calculate_storage_prefix("/tmp/foobar", None)
                .unwrap()
        );
    }

    // Test that paths with a single-letter scheme that is not registered for anything get treated as local paths.
    #[test]
    fn test_calculate_storage_prefix_for_local_windows_path() {
        let registry = StorageRegistry::empty();
        assert_eq!(
            "file",
            registry
                .calculate_storage_prefix("c://dos/path", None)
                .unwrap()
        );
    }

    // Test that paths with a given scheme get mapped to that storage provider.
    #[test]
    fn test_calculate_storage_prefix_for_dummy_path() {
        let registry = StorageRegistry::empty();
        registry.insert("dummy", Arc::new(DummyProvider));
        assert_eq!(
            "dummy$mybucket",
            registry
                .calculate_storage_prefix("dummy://mybucket/my/long/path", None)
                .unwrap()
        );
    }

    #[tokio::test]
    async fn test_stats_hit_miss_tracking() {
        let registry = StorageRegistry::default();
        let url = Url::parse("memory://test").unwrap();

        let params1 = StorageParams::default();
        let params2 = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([("k".into(), "v".into())]),
            ))),
            ..Default::default()
        };

        // (hits, misses, active)
        let cases: &[(&StorageParams, (u64, u64, usize))] = &[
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
    impl StorageProvider for SlowProvider {
        async fn new_backend(
            &self,
            base_path: Url,
            params: &StorageParams,
        ) -> Result<BackendConfig> {
            self.builds.fetch_add(1, Ordering::Relaxed);
            tokio::time::sleep(Duration::from_millis(100)).await;
            if self.fail {
                return Err(Error::io("build failed"));
            }
            MemoryStoreProvider.new_backend(base_path, params).await
        }
    }

    #[tokio::test(start_paused = true)]
    async fn test_concurrent_get_store_builds_once() {
        let provider = Arc::new(SlowProvider::default());
        let registry = StorageRegistry::empty();
        registry.insert("slowmem", provider.clone());
        let url = Url::parse("slowmem:///").unwrap();
        let params = StorageParams::default();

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
        let registry = Arc::new(StorageRegistry::empty());
        let original = Arc::new(SlowProvider::default());
        let observer = Arc::downgrade(&original);
        registry.insert("slowmem", original.clone());
        let url = Url::parse("slowmem:///").unwrap();
        let params = StorageParams::default();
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
        let registry = StorageRegistry::empty();
        registry.insert("slowmem", provider.clone());
        let url = Url::parse("slowmem:///").unwrap();
        let params = StorageParams::default();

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
        use crate::storage::StorageOptionsAccessor;
        let registry = StorageRegistry::default();
        let url = Url::parse("memory://test").unwrap();
        let params_for = |i: usize| StorageParams {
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
        registry: &StorageRegistry,
        n: usize,
        extra: &[(&str, &str)],
    ) -> usize {
        use crate::storage::StorageOptionsAccessor;
        let url = Url::parse("memory://test").unwrap();
        for i in 0..n {
            let mut options = HashMap::from([("table".to_string(), i.to_string())]);
            options.extend(extra.iter().map(|(k, v)| (k.to_string(), v.to_string())));
            let params = StorageParams {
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
        let registry = StorageRegistry::default();
        let extra = [(STORAGE_CACHE_PRUNE_THRESHOLD_OPTION, threshold)];
        let len = cache_len_after_distinct_dropped_stores(&registry, n, &extra).await;
        assert!(len <= max_cache_len, "cache has {len} entries");
        assert_eq!(registry.stats().active_stores, 0);
    }

    #[tokio::test]
    async fn test_set_min_prune_threshold() {
        let registry = StorageRegistry::default();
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
        use crate::storage::StorageOptionsAccessor;
        let registry = StorageRegistry::default();
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([(
                    STORAGE_CACHE_PRUNE_THRESHOLD_OPTION.to_string(),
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
                .contains(STORAGE_CACHE_PRUNE_THRESHOLD_OPTION),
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
            _registry: Arc<StorageRegistry>,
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

        let registry = Arc::new(StorageRegistry::default());
        let provider = Arc::new(RegistryHoldingStorageOptionsProvider {
            _registry: registry.clone(),
        });
        let accessor = Arc::new(StorageOptionsAccessor::with_provider(provider.clone()));
        let params = StorageParams {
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
        let registry = StorageRegistry::default();
        let url = Url::parse("memory://test").unwrap();
        let params = StorageParams::default();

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
    impl StorageProvider for UnsafeMemoryProvider {
        async fn new_backend(
            &self,
            base_path: Url,
            params: &StorageParams,
        ) -> Result<BackendConfig> {
            MemoryStoreProvider.new_backend(base_path, params).await
        }

        fn commit_handler(&self) -> Option<CommitHandlerType> {
            Some(CommitHandlerType::Unsafe)
        }

        fn calculate_storage_prefix(
            &self,
            url: &Url,
            storage_options: Option<&HashMap<String, String>>,
        ) -> Result<String> {
            MemoryStoreProvider.calculate_storage_prefix(url, storage_options)
        }
    }

    #[tokio::test]
    async fn test_provider_commit_handler_travels_with_store() {
        let url = Url::parse("memory://").unwrap();
        let params = StorageParams::default();
        let registry = StorageRegistry::default();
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
    }

    #[cfg(feature = "tencent")]
    #[tokio::test]
    async fn test_tencent_provider_commit_policy_follows_backend_under_alias() {
        let registry = StorageRegistry::default();
        registry.insert("tencent-test", Arc::new(tencent::TencentStoreProvider));
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(
                crate::storage::StorageOptionsAccessor::with_static_options(HashMap::from([(
                    "cos_endpoint".to_string(),
                    "https://cos.ap-shanghai.myqcloud.com".to_string(),
                )])),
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

    #[cfg(feature = "tencent")]
    #[tokio::test]
    async fn test_tencent_new_backend_sets_commit_handler_and_opendal_flags() {
        let provider = super::tencent::TencentStoreProvider;
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(
                crate::storage::StorageOptionsAccessor::with_static_options(HashMap::from([
                    ("cos_secret_id".to_string(), "test-id".to_string()),
                    ("cos_secret_key".to_string(), "test-key".to_string()),
                    (
                        "cos_endpoint".to_string(),
                        "https://cos.ap-shanghai.myqcloud.com".to_string(),
                    ),
                ])),
            )),
            ..Default::default()
        };
        let config = provider
            .new_backend(
                Url::parse("cos://example-bucket/manifest").unwrap(),
                &params,
            )
            .await
            .unwrap();
        assert_eq!(config.scheme, "cos");
        assert_eq!(
            config.commit_handler_type,
            Some(CommitHandlerType::TencentCos)
        );
        assert!(config.opendal_path_encoding);
        assert!(config.directory_backend.is_some());
    }
}
