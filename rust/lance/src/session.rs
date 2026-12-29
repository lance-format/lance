// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::any::Any;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, atomic::AtomicUsize};

use datafusion::execution::context::SessionContext;

use lance_core::cache::{
    CacheBackend, CacheDiagnostics, CacheMetricsKind, CacheSnapshotMode, LanceCache,
    QuickCacheBackend,
};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use lance_index::IndexType;
use lance_io::read_budget::ReadMemoryBudget;
use lance_io::spill::SpillStore;
use lance_io::storage::StorageRegistry;

pub use lance_core::utils::request_planner::{
    RequestPlannerConfig, RequestTimeModel, RequestTimeSegment,
};
pub use lance_index::vector::storage::{OriginLatencyClass, ResidentColumnsSetting};

use crate::index::vector::ivf::v2::rabit_scan::RabitScanFactory;

use crate::dataset::{DEFAULT_INDEX_CACHE_SIZE, DEFAULT_METADATA_CACHE_SIZE};
use crate::index::optimize::ZoneMapMaintenance;
use crate::session::caches::GlobalMetadataCache;
use crate::session::index_caches::GlobalIndexCache;
use lance_table_runtime::TableSession;

use self::index_extension::IndexExtension;

pub(crate) use lance_table_runtime::caches;
pub mod index_caches;
pub(crate) mod index_extension;

/// Cache selection for one session cache tier.
#[derive(Clone, Debug)]
pub enum CacheSpec {
    /// Use the Lance-level default capacity for the tier.
    Default,
    /// Use the default in-memory backend with this weighted-entry capacity.
    ///
    /// This is not an RSS limit: active queries and in-progress loaders can
    /// retain memory in addition to resident cache entries.
    Size(usize),
    /// Use an already constructed backend.
    Backend(Arc<dyn CacheBackend>),
}

/// Sampled lifetime diagnostics for both session cache tiers.
///
/// Activity belongs to each tier's wrapper state. Backends with equal
/// [`CacheBackendDiagnostics::pool_id`](lance_core::cache::CacheBackendDiagnostics::pool_id)
/// share occupancy and lifecycle counters; do not sum their physical bytes twice.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SessionCacheDiagnostics {
    /// Opened indices and index payloads.
    pub index: CacheDiagnostics,
    /// Dataset and file metadata.
    pub metadata: CacheDiagnostics,
}

pub use lance_table_runtime::session::UnregisteredExternalBlobPolicy;

/// A user session holds the runtime state for a [`crate::Dataset`]
///
/// A session will be created automatically when a Dataset is opened.  However, you
/// can manually create the session and provide it to the Dataset builder in order
/// to share runtime state between multiple datasets.
///
/// This can be used to share caches between multiple datasets, increasing the hit
/// rate and reducing the amount of memory used.
///
/// A session contains two different caches:
///  - The index cache is used to cache opened indices and will cache index data
///  - The metadata cache is used to cache a variety of dataset metadata (more
///    details can be found in the [performance guide](https://lance.org/guide/performance/)
#[derive(Clone)]
pub struct Session {
    /// Global cache for opened indices.
    ///
    /// Sub-caches are created from this cache for each dataset by adding the
    /// URI and index UUID as a key prefix. If there is a fragment re-use index,
    /// that is also in the key prefix. This prevents collisions between different
    /// datasets and indices.
    pub(crate) index_cache: GlobalIndexCache,
    pub(crate) vector_index_opens: Arc<crate::index::loading::VectorIndexOpens>,

    /// Speculative document column reads across all FTS queries sharing this session.
    /// Resident payloads are charged separately to the existing index cache.
    pub(crate) fts_covering_fill_bytes: Arc<AtomicUsize>,

    pub(crate) table_session: Arc<TableSession>,

    pub(crate) row_id_fragment_registry: Arc<crate::dataset::rowids::cache::RowIdFragmentRegistry>,

    pub(crate) index_extensions: HashMap<(IndexType, String), Arc<dyn IndexExtension>>,

    /// The origin latency class the process declares for the IVF_RQ indexes
    /// this session opens; see [`Self::with_index_origin_latency`]. `None`
    /// leaves each index the class of its object store.
    index_origin_latency: Option<OriginLatencyClass>,

    /// Whether the IVF_RQ indexes this session opens keep their small columns
    /// resident; see [`Self::with_index_resident_columns`].
    index_resident_columns: ResidentColumnsSetting,

    /// How the IVF indexes this session opens plan the reads of the
    /// partitions a search probes; see [`Self::with_ivf_request_planner`].
    /// `None` reads each partition on its own.
    ivf_request_planner: Option<RequestPlannerConfig>,

    /// Optional runtime strategy, rebound for each opened index.
    pub(crate) rabit_scan_factory: Option<Arc<dyn RabitScanFactory>>,

    /// See [`Self::with_datafusion_session`]. Held type-erased so that proving
    /// `Session: Send + Sync` does not walk DataFusion's plan types.
    datafusion_session: Option<Arc<dyn Any + Send + Sync>>,

    /// The optional policy and the single automatic pass shared by session clones.
    pub(crate) zone_map_maintenance: Option<Arc<tokio::sync::Mutex<ZoneMapMaintenance>>>,

    /// Independent admission limiter for multi-segment ZoneMap statistics calls
    /// when this session has an explicit `read_budget()`. Lazily initialized so
    /// concurrent statistics calls share one dedicated `ReadMemoryBudget` and
    /// `BudgetReader` without ever waiting on a paused scan's session overdraft.
    pub(crate) zonemap_stats_limiter:
        Arc<OnceLock<Arc<crate::dataset::statistics::ZoneMapStatsLimiter>>>,
}

impl DeepSizeOf for Session {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        let mut size = 0;
        // Measure the actual cache contents through the wrapper types
        size += self.index_cache.deep_size_of_children(context);
        size += self.metadata_cache().deep_size_of_children(context);
        size += self.row_id_fragment_registry.deep_size_of_children(context);
        for ext in self.index_extensions.values() {
            size += ext.deep_size_of_children(context);
        }
        size
    }
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field(
                "index_cache",
                &format!("IndexCache(items={})", self.index_cache.0.approx_size(),),
            )
            .field(
                "file_metadata_cache",
                &format!(
                    "LanceCache(items={})",
                    self.file_metadata_cache().approx_size(),
                ),
            )
            .field(
                "index_extensions",
                &self.index_extensions.keys().collect::<Vec<_>>(),
            )
            .field(
                "unregistered_external_blob_policy",
                &self.unregistered_external_blob_policy(),
            )
            .field("index_origin_latency", &self.index_origin_latency)
            .field("index_resident_columns", &self.index_resident_columns)
            .field("ivf_request_planner", &self.ivf_request_planner)
            .field("has_rabit_scan_factory", &self.rabit_scan_factory.is_some())
            .field("has_datafusion_session", &self.datafusion_session.is_some())
            .finish()
    }
}

impl Session {
    /// Enable bounded ZoneMap maintenance for appends in this session.
    ///
    /// By default, appending data leaves index maintenance to the caller.
    /// [`Dataset::append`](crate::Dataset::append) and committed appends via
    /// [`InsertBuilder`](crate::dataset::InsertBuilder) wait for at most one
    /// pass and return the data commit. Call [`Dataset::checkout_latest`](crate::Dataset::checkout_latest)
    /// to see a subsequent index commit. An active pass in this session skips
    /// a concurrent trigger. Maintenance errors are logged and a later append
    /// can try again. See [`ZoneMapMaintenance::run`] for explicit execution.
    ///
    /// ```
    /// use lance::index::optimize::ZoneMapMaintenance;
    /// use lance::session::Session;
    /// let session = Session::default().with_zone_map_maintenance(ZoneMapMaintenance::default());
    /// ```
    pub fn with_zone_map_maintenance(mut self, policy: ZoneMapMaintenance) -> Self {
        self.zone_map_maintenance = Some(Arc::new(tokio::sync::Mutex::new(policy)));
        self
    }

    /// Create a new session.
    ///
    /// Parameters:
    ///
    /// - ***index_cache_size***: the weighted-entry budget of the index cache,
    ///   backed by a sharded [`QuickCacheBackend`]. The budget is shared
    ///   by all indices in the session and is not a process RSS limit.
    /// - ***metadata_cache_size***: the size of the metadata cache, backed by
    ///   [`QuickCacheBackend`].
    /// - ***store_registry***: the object store registry to use when opening
    ///   datasets. This determines which schemes are available, and also allows
    ///   re-using object stores.
    pub fn new(
        index_cache_size: usize,
        metadata_cache_size: usize,
        store_registry: Arc<StorageRegistry>,
    ) -> Self {
        Self::with_cache_backends(
            CacheSpec::Size(index_cache_size),
            CacheSpec::Size(metadata_cache_size),
            store_registry,
        )
    }

    /// Create a session with a custom index cache backend.
    ///
    /// The provided backend will be used for caching index data. The metadata
    /// cache uses a [`QuickCacheBackend`] with the given capacity.
    pub fn with_index_cache_backend(
        index_cache_backend: Arc<dyn CacheBackend>,
        metadata_cache_size: usize,
        store_registry: Arc<StorageRegistry>,
    ) -> Self {
        Self::with_cache_backends(
            CacheSpec::Backend(index_cache_backend),
            CacheSpec::Size(metadata_cache_size),
            store_registry,
        )
    }

    /// Set the policy for external blobs without a registered storage base.
    ///
    /// The default is [`UnregisteredExternalBlobPolicy::Allow`] for embedded use.
    /// Servers should use [`UnregisteredExternalBlobPolicy::Deny`] before opening
    /// datasets, including datasets written by other clients. This does not
    /// restrict registered bases or remove file providers from the registry.
    ///
    /// ```
    /// use lance::session::{Session, UnregisteredExternalBlobPolicy};
    /// let session = Session::default()
    ///     .with_unregistered_external_blob_policy(UnregisteredExternalBlobPolicy::Deny);
    /// assert_eq!(session.unregistered_external_blob_policy(), UnregisteredExternalBlobPolicy::Deny);
    /// ```
    pub fn with_unregistered_external_blob_policy(
        mut self,
        policy: UnregisteredExternalBlobPolicy,
    ) -> Self {
        self.table_session = Arc::new(
            self.table_session
                .as_ref()
                .clone()
                .with_unregistered_external_blob_policy(policy),
        );
        self
    }

    /// The policy applied before resolving an unregistered external blob URI.
    ///
    /// When rebuilding a session with different caches, pass this value to
    /// [`Self::with_unregistered_external_blob_policy`] on the replacement.
    /// New sessions default to allowing unregistered references.
    pub fn unregistered_external_blob_policy(&self) -> UnregisteredExternalBlobPolicy {
        self.table_session.unregistered_external_blob_policy()
    }

    /// Replace the spill store used by this session.
    ///
    /// This is a builder-style method that consumes and returns `self`, making
    /// it easy to chain during session construction:
    ///
    /// ```rust,no_run
    /// # use lance::session::Session;
    /// # use lance_io::spill::LocalSpillStore;
    /// # use std::sync::Arc;
    /// let session = Session::default()
    ///     .with_spill_store(Arc::new(LocalSpillStore::with_cap(1 << 30).unwrap()));
    /// ```
    pub fn with_spill_store(mut self, store: Arc<dyn SpillStore>) -> Self {
        Arc::make_mut(&mut self.table_session).set_spill_store(store);
        self
    }

    /// Declare the origin latency class of the IVF_RQ indexes this session
    /// opens: how slow reads are that no Lance cache tier serves. `None` (the
    /// default) leaves each index the class of its object store, high for a
    /// cloud object store and low for local files and memory.
    ///
    /// Declare it when the object store is wrapped in something the store's
    /// scheme does not show, such as a local page cache that also caches index
    /// files in front of a cloud object store (declare
    /// [`OriginLatencyClass::Low`]). The class sets reader policies that trade
    /// bytes or background work for fewer origin requests; results do not
    /// depend on it. Other index types ignore it, and `LANCE_RQ_ORIGIN_LATENCY`
    /// set to `low` or `high` overrides it.
    ///
    /// ```rust,no_run
    /// # use lance::session::{OriginLatencyClass, Session};
    /// let session =
    ///     Session::default().with_index_origin_latency(Some(OriginLatencyClass::Low));
    /// assert_eq!(session.index_origin_latency(), Some(OriginLatencyClass::Low));
    /// ```
    pub fn with_index_origin_latency(mut self, class: Option<OriginLatencyClass>) -> Self {
        self.index_origin_latency = class;
        self
    }

    /// The origin latency class this session declares for the IVF_RQ indexes
    /// it opens, `None` when it declares none; see
    /// [`Self::with_index_origin_latency`].
    pub fn index_origin_latency(&self) -> Option<OriginLatencyClass> {
        self.index_origin_latency
    }

    /// Set whether the IVF_RQ indexes this session opens keep the small
    /// columns of their storage files (row ids and factors) resident in a
    /// store charged in the index cache, so that reads fetch only the code
    /// columns from the files. [`ResidentColumnsSetting::Auto`] (the default)
    /// requires the store's charge to fit the cache entry limit. For remote
    /// native plane scans, Auto may instead read the small columns with
    /// each partition when the file groups its pages by partition and
    /// loading just the small columns would require many separate reads.
    /// [`ResidentColumnsSetting::On`] keeps them always and
    /// [`ResidentColumnsSetting::Off`] never. Each index resolves the setting
    /// when it opens; results do not depend on it. Other index types ignore
    /// it, and `LANCE_RQ_RESIDENT_COLUMNS` set to `on` or `off` overrides it.
    ///
    /// ```rust,no_run
    /// # use lance::session::{ResidentColumnsSetting, Session};
    /// let session =
    ///     Session::default().with_index_resident_columns(ResidentColumnsSetting::Off);
    /// assert_eq!(session.index_resident_columns(), ResidentColumnsSetting::Off);
    /// ```
    pub fn with_index_resident_columns(mut self, setting: ResidentColumnsSetting) -> Self {
        self.index_resident_columns = setting;
        self
    }

    /// Whether the IVF_RQ indexes this session opens keep their small
    /// columns resident, [`ResidentColumnsSetting::Auto`] unless set; see
    /// [`Self::with_index_resident_columns`].
    pub fn index_resident_columns(&self) -> ResidentColumnsSetting {
        self.index_resident_columns
    }

    /// Plan the object-store reads of IVF searches with WaRP (see
    /// [`lance_core::utils::request_planner`]). A search that scores every
    /// partition it probes then reads all of the uncached ones in one request,
    /// whose byte ranges the planner groups into range reads, instead of
    /// reading each partition on its own. Results do not depend on it; only
    /// the number and size of the reads change. `None` (the default) reads
    /// each partition on its own.
    ///
    /// It applies to IVF indexes with a flat sub-index other than IVF_RQ
    /// (e.g. IVF_PQ, IVF_SQ and IVF_FLAT), opened after it is set.
    /// `LANCE_IVF_REQUEST_PLANNER` set to `off` or `warp` overrides it.
    /// `ANNIvfSubIndexExec` with a finite or unknown task memory limit loads
    /// each partition after reservation, which can issue more I/O requests.
    ///
    /// Scoring waits until the planned read finishes, and that read holds all
    /// of a search's uncached partitions in memory at once. Concurrent
    /// searches that miss the same partitions each read them, where loading
    /// partitions one at a time shares one in-flight read per partition.
    ///
    /// ```rust
    /// # use lance::session::{RequestPlannerConfig, Session};
    /// let session = Session::default().with_ivf_request_planner(Some(RequestPlannerConfig {
    ///     parallelism: 16.0,
    ///     ..Default::default()
    /// }));
    /// assert_eq!(session.ivf_request_planner().unwrap().parallelism, 16.0);
    /// ```
    pub fn with_ivf_request_planner(mut self, config: Option<RequestPlannerConfig>) -> Self {
        self.ivf_request_planner = config;
        self
    }

    /// The request planner configuration of the IVF indexes this session
    /// opens, `None` when it reads each partition on its own; see
    /// [`Self::with_ivf_request_planner`].
    pub fn ivf_request_planner(&self) -> Option<&RequestPlannerConfig> {
        self.ivf_request_planner.as_ref()
    }

    /// Install a runtime scan strategy for native RaBitQ indices
    /// with current plane storage, including reconstruction from cached metadata.
    /// Without a factory, queries use Lance's built-in full scan.
    ///
    /// `ANNIvfSubIndexExec` with a finite or unknown task memory limit reserves
    /// memory per partition. It calls a strategy's search methods only when
    /// [`RabitScan::prepares_admitted_probes`] returns `true`; otherwise it
    /// uses the built-in scorer, which can lose sparse reads and promotion.
    /// Index opening still creates the strategy and resolves its cache layout.
    ///
    /// [`RabitScan::prepares_admitted_probes`]: crate::index::vector::ivf::v2::rabit_scan::RabitScan::prepares_admitted_probes
    ///
    /// ```
    /// use std::sync::Arc;
    /// use lance::session::Session;
    /// use lance::index::vector::ivf::v2::rabit_scan::RabitScanFactory;
    /// fn configured(factory: Arc<dyn RabitScanFactory>) -> Session {
    ///     Session::default().with_rabit_scan_factory(factory)
    /// }
    /// ```
    pub fn with_rabit_scan_factory(mut self, factory: Arc<dyn RabitScanFactory>) -> Self {
        self.rabit_scan_factory = Some(factory);
        self
    }

    /// The runtime RaBitQ strategy to rebind when opening an index.
    ///
    /// Callers rebuilding a session with isolated caches or object-store access
    /// can retain its execution policy without sharing those resources. `None`
    /// selects Lance's built-in full scan.
    ///
    /// ```
    /// # use lance::session::Session;
    /// fn retain_strategy(original: &Session, mut scoped: Session) -> Session {
    ///     if let Some(factory) = original.rabit_scan_factory() {
    ///         scoped = scoped.with_rabit_scan_factory(factory);
    ///     }
    ///     scoped
    /// }
    /// ```
    pub fn rabit_scan_factory(&self) -> Option<Arc<dyn RabitScanFactory>> {
        self.rabit_scan_factory.clone()
    }

    /// Attach a DataFusion session for planning expressions over this
    /// session's datasets, e.g. with
    /// [`lance_datafusion::planner::Planner::new_with_session`].
    pub fn with_datafusion_session(mut self, session: SessionContext) -> Self {
        self.datafusion_session = Some(Arc::new(session));
        self
    }

    /// The session set by [`Self::with_datafusion_session`], if any.
    pub fn datafusion_session(&self) -> Option<&SessionContext> {
        self.datafusion_session
            .as_ref()
            .and_then(|session| session.downcast_ref())
    }

    /// Bounds the memory that reads of this session's datasets hold to
    /// `limit_bytes`. The index and metadata caches are bounded by their own
    /// capacities and are not counted.
    ///
    /// Each read reserves the bytes it is about to load and waits while read
    /// ahead would exceed the limit. A read that holds nothing still proceeds
    /// when its next unit does not fit, one query at a time, so the limit can
    /// be exceeded by what that query needs at once. [`Dataset::take`] is
    /// charged without waiting, since its caller may hold a paused scan.
    ///
    /// Budgeted scan units charge variable-width FullZip row indices before
    /// allocation and release them with the page decoder. Like extra page
    /// bytes discovered after admission, these bytes can exceed the limit
    /// and count against subsequent read-ahead.
    ///
    /// Readers belong to the query whose DataFusion task context they run
    /// with, and the readers of one query share its permission to go over the
    /// limit, so give each execution its own task context.
    ///
    /// Supported query-time index loads reserve their estimated size for entries
    /// not already resident in RAM. If the cache does not retain the data in RAM,
    /// the query holds the read reservation while using it. IVF partitions and
    /// full-text posting lists release the read reservation after loading when
    /// the task pool already accounts for them during scoring.
    ///
    /// It limits what reads admit, not the process's memory. It does not
    /// count operators after the scan such as sorts and joins, or output a
    /// read has handed on. Datasets share one limit when they are
    /// opened with the same session:
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance::dataset::builder::DatasetBuilder;
    /// # use lance::session::Session;
    /// # async fn open(first: &str, second: &str) -> lance::Result<()> {
    /// let session = Arc::new(Session::default().with_read_memory_limit(2 << 30));
    /// let first = DatasetBuilder::from_uri(first)
    ///     .with_session(session.clone())
    ///     .load()
    ///     .await?;
    /// let second = DatasetBuilder::from_uri(second)
    ///     .with_session(session)
    ///     .load()
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// [`Dataset::take`]: crate::Dataset::take
    pub fn with_read_memory_limit(self, limit_bytes: u64) -> Self {
        self.with_read_memory_budget(ReadMemoryBudget::new(limit_bytes))
    }

    /// [`Self::with_read_memory_limit`] with a budget configured beyond its
    /// limit, such as how many units it splits reads into, or with a budget
    /// another session already uses, so the reads of both share one limit.
    pub fn with_read_memory_budget(mut self, budget: impl Into<Arc<ReadMemoryBudget>>) -> Self {
        self.table_session = Arc::new(
            self.table_session
                .as_ref()
                .clone()
                .with_read_budget(budget.into()),
        );
        self.zonemap_stats_limiter = Arc::new(OnceLock::new());
        self
    }

    /// The budget bounding the memory of this session's reads, if any.
    pub fn read_budget(&self) -> Option<&Arc<ReadMemoryBudget>> {
        self.table_session.read_budget()
    }

    /// Return a reference to the session's spill store.
    ///
    /// Callers use this to obtain reclaimable scratch space for intermediate
    /// state that overflows memory (e.g. index builders).
    pub fn spill_store(&self) -> &dyn SpillStore {
        self.table_session.spill_store()
    }

    /// Share the configured scratch store with a resource-owned operation.
    ///
    /// ```
    /// # fn example(session: &lance::session::Session) {
    /// let scratch = session.shared_spill_store();
    /// # }
    /// ```
    pub fn shared_spill_store(&self) -> Arc<dyn SpillStore> {
        self.table_session.shared_spill_store()
    }

    /// Create a session with custom backends for both caches.
    ///
    /// Each [`CacheSpec`] controls one tier. [`CacheSpec::Default`] uses that
    /// tier's Lance-level default capacity, [`CacheSpec::Size`] uses the
    /// default in-memory backend with an explicit weighted-entry budget, and
    /// [`CacheSpec::Backend`] uses a caller-provided backend. This keeps size
    /// and backend selection mutually exclusive.
    ///
    /// This is the recommended constructor when a caller has already resolved
    /// backend selection through
    /// [`build_from_config`](lance_core::cache::build_from_config) or
    /// [`build_from_uri`](lance_core::cache::build_from_uri) — the resulting
    /// `Arc<dyn CacheBackend>` can be plugged in for either or both caches.
    ///
    /// # Examples
    ///
    /// ```
    /// # use lance::session::{CacheSpec, Session};
    /// # use lance_core::cache::build_from_uri;
    /// # fn example() -> lance_core::Result<()> {
    /// let index_backend = build_from_uri("moka://?capacity=1048576")?;
    /// let session = Session::with_cache_backends(
    ///     CacheSpec::Backend(index_backend),
    ///     CacheSpec::Default,
    ///     Default::default(),
    /// );
    /// # let _ = session;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_cache_backends(
        index_cache: CacheSpec,
        metadata_cache: CacheSpec,
        store_registry: Arc<StorageRegistry>,
    ) -> Self {
        let metadata_cache_is_shared = matches!(metadata_cache, CacheSpec::Backend(_));
        let index_cache = Self::build_cache(
            index_cache,
            DEFAULT_INDEX_CACHE_SIZE,
            QuickCacheBackend::with_shared_capacity,
            CacheMetricsKind::Index,
        );
        let metadata_cache = Self::build_cache(
            metadata_cache,
            DEFAULT_METADATA_CACHE_SIZE,
            QuickCacheBackend::with_shared_capacity,
            CacheMetricsKind::Metadata,
        );
        let index_cache = GlobalIndexCache(index_cache);
        let mut table_session =
            TableSession::with_caches(index_cache.0.clone(), metadata_cache, store_registry)
                .with_index_metadata_observer(
                    crate::index::loading::warn_about_unsupported_indices,
                );
        if !metadata_cache_is_shared {
            table_session = table_session.with_private_metadata_cache();
        }
        Self {
            index_cache,
            vector_index_opens: Default::default(),
            fts_covering_fill_bytes: Arc::default(),
            table_session: Arc::new(table_session),
            row_id_fragment_registry: Default::default(),
            index_extensions: HashMap::new(),
            index_origin_latency: None,
            index_resident_columns: ResidentColumnsSetting::Auto,
            ivf_request_planner: None,
            rabit_scan_factory: None,
            datafusion_session: None,
            zone_map_maintenance: None,
            zonemap_stats_limiter: Arc::new(OnceLock::new()),
        }
    }

    fn build_cache(
        spec: CacheSpec,
        default_size: usize,
        make_backend: fn(usize) -> QuickCacheBackend,
        cache_kind: CacheMetricsKind,
    ) -> LanceCache {
        let backend: Arc<dyn CacheBackend> = match spec {
            CacheSpec::Default => Arc::new(make_backend(default_size)),
            CacheSpec::Size(size) => Arc::new(make_backend(size)),
            CacheSpec::Backend(backend) => backend,
        };
        LanceCache::with_backend_and_metrics_kind(backend, cache_kind)
    }

    /// Register a new index extension.
    ///
    /// A name can only be registered once per type of index extension.
    ///
    /// Parameters:
    ///
    /// - ***name***: the name of the extension.
    /// - ***extension***: the extension to register.
    pub fn register_index_extension(
        &mut self,
        name: String,
        extension: Arc<dyn IndexExtension>,
    ) -> Result<()> {
        match extension.index_type() {
            IndexType::Vector => {
                if self
                    .index_extensions
                    .contains_key(&(IndexType::Vector, name.clone()))
                {
                    return Err(Error::invalid_input(format!(
                        "{name} is already registered"
                    )));
                }

                if let Some(ext) = extension.to_vector() {
                    self.index_extensions
                        .insert((IndexType::Vector, name), ext.to_generic());
                } else {
                    return Err(Error::invalid_input(format!(
                        "{name} is not a vector index extension"
                    )));
                }
            }
            _ => {
                return Err(Error::invalid_input(format!(
                    "scalar index extension is not support yet: {}",
                    extension.index_type()
                )));
            }
        }

        Ok(())
    }

    /// Return the current size of the session in bytes
    ///
    /// Keep in mind that this is not trivial to compute, as we will need to walk the caches
    pub fn size_bytes(&self) -> u64 {
        // We re-expose deep_size_of here so that users don't
        // need the deepsize crate themselves (e.g. to use deep_size_of)
        self.deep_size_of() as u64
    }

    /// Get the approximate number of items in the session.
    ///
    /// This is a rough estimate of the number of items in the session.  It is not
    /// exact and is not guaranteed to be accurate.
    pub fn approx_num_items(&self) -> usize {
        self.index_cache.0.approx_size()
            + self.file_metadata_cache().approx_size()
            + self.index_extensions.len()
    }

    /// Get the object store registry.
    pub fn store_registry(&self) -> Arc<StorageRegistry> {
        self.table_session.store_registry()
    }

    /// Derive a session with a different [`StorageRegistry`] and the same cache handles.
    ///
    /// This keeps weak cache references in cached indices valid while the parent
    /// session lives. The registry must resolve each URI to the same logical
    /// dataset. For unrelated stores, use separate sessions or scope the caches
    /// with [`Self::with_cache_identity`].
    ///
    /// ```
    /// use std::sync::Arc;
    /// use lance::session::Session;
    /// use lance_io::storage::StorageRegistry;
    ///
    /// let parent = Session::default();
    /// let registry = Arc::new(StorageRegistry::default());
    /// let child = parent.with_store_registry(registry.clone());
    /// assert!(Arc::ptr_eq(&child.store_registry(), &registry));
    /// ```
    pub fn with_store_registry(&self, store_registry: Arc<StorageRegistry>) -> Self {
        Self {
            table_session: Arc::new(self.table_session.with_store_registry(store_registry)),
            ..self.clone()
        }
    }

    pub(crate) fn metadata_cache(&self) -> &GlobalMetadataCache {
        self.table_session.metadata_cache()
    }

    /// Clone this session with caches and row ID preparation scoped to a snapshot identity.
    ///
    /// A known identity extends the current namespace and shares its cache
    /// capacity. Handles derived with the same identity from the same scope
    /// reuse entries and active row ID preparation for a dataset. Scoped
    /// manifest reads require an ETag because a branch can republish a version.
    ///
    /// An unknown identity creates fresh disabled caches and an independent
    /// preparation registry. Clones of that handle can share active preparation
    /// within a dataset, and child scopes inherit the disabled caches.
    /// All handles retain the original providers and runtime settings.
    ///
    /// ```
    /// use lance::session::Session;
    ///
    /// let session = Session::default();
    /// let scoped = session.with_cache_identity(Some("generation-1"));
    /// assert!(std::sync::Arc::ptr_eq(&session.store_registry(), &scoped.store_registry()));
    /// ```
    pub fn with_cache_identity(&self, identity: Option<&str>) -> Self {
        let table_session = self.table_session.with_cache_identity(identity);
        let mut session = self.clone();
        session.index_cache = GlobalIndexCache(table_session.index_cache().clone());
        session.table_session = Arc::new(table_session);
        if identity.is_none() {
            // Disabled caches start at the root namespace on a fresh backend.
            session.row_id_fragment_registry = Arc::default();
        }
        session
    }

    /// Get a reference to the raw metadata cache (for use in index reconstruction).
    pub fn file_metadata_cache(&self) -> &LanceCache {
        self.metadata_cache().cache()
    }

    /// Fetch statistics for the metadata cache
    pub async fn metadata_cache_stats(&self) -> lance_core::cache::CacheStats {
        self.file_metadata_cache().stats().await
    }

    /// Fetch statistics for the index cache
    pub async fn index_cache_stats(&self) -> lance_core::cache::CacheStats {
        self.index_cache.0.stats().await
    }

    /// Inspect both caches without entry traversal or a metrics recorder.
    /// Counts are lifetime cumulative, while existing stats reset on clear.
    ///
    /// ```
    /// use lance::session::Session;
    /// let snapshot = Session::default().cache_diagnostics();
    /// assert_eq!(snapshot.index.activity.loads_in_flight, 0);
    /// ```
    pub fn cache_diagnostics(&self) -> SessionCacheDiagnostics {
        SessionCacheDiagnostics {
            index: self.index_cache.0.diagnostics(),
            metadata: self.file_metadata_cache().diagnostics(),
        }
    }

    /// Request refreshed backend accounting when needed. Fields are sampled
    /// separately and can change concurrently; this does not lock the session.
    pub async fn cache_diagnostics_with_mode(
        &self,
        mode: CacheSnapshotMode,
    ) -> SessionCacheDiagnostics {
        let (index, metadata) = futures::join!(
            self.index_cache.0.diagnostics_with_mode(mode),
            self.file_metadata_cache().diagnostics_with_mode(mode),
        );
        SessionCacheDiagnostics { index, metadata }
    }

    /// Collect bounded activity and scanned occupancy by stable cache key type.
    ///
    /// This is an explicit, potentially linear-time diagnostic request. The
    /// default [`Session::cache_diagnostics`] and
    /// [`Session::cache_diagnostics_with_mode`] remain constant cost.
    ///
    /// ```
    /// # async fn example() {
    /// use lance::session::Session;
    /// use lance_core::cache::CacheSnapshotMode;
    /// let snapshot = Session::default()
    ///     .cache_diagnostics_by_type(CacheSnapshotMode::Approximate)
    ///     .await;
    /// assert!(snapshot.index.by_type.is_some());
    /// # }
    /// ```
    pub async fn cache_diagnostics_by_type(
        &self,
        mode: CacheSnapshotMode,
    ) -> SessionCacheDiagnostics {
        let (index, metadata) = futures::join!(
            self.index_cache.0.diagnostics_by_type(mode),
            self.file_metadata_cache().diagnostics_by_type(mode),
        );
        SessionCacheDiagnostics { index, metadata }
    }

    /// Resize the index cache, evicting entries as needed to fit the new
    /// weighted capacity.
    ///
    /// This lets a caller that manages several sessions bound their combined
    /// memory without dropping or recreating them. Growing the capacity only
    /// raises the budget; evicted entries are reloaded on demand. Clones of
    /// this session share the cache, so they all observe the new capacity.
    ///
    /// Returns an error when the index cache backend cannot resize after
    /// construction.
    pub fn set_index_cache_capacity(&self, capacity: usize) -> Result<()> {
        self.index_cache.0.set_capacity(capacity)
    }

    /// Resize the metadata cache, evicting entries as needed to fit the new
    /// weighted capacity; see [`Self::set_index_cache_capacity`].
    pub fn set_metadata_cache_capacity(&self, capacity: usize) -> Result<()> {
        self.file_metadata_cache().set_capacity(capacity)
    }
}

impl AsRef<TableSession> for Session {
    fn as_ref(&self) -> &TableSession {
        &self.table_session
    }
}

impl Default for Session {
    fn default() -> Self {
        Self::new(
            DEFAULT_INDEX_CACHE_SIZE,
            DEFAULT_METADATA_CACHE_SIZE,
            Arc::new(StorageRegistry::default()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_core::cache::{CacheKey, UnsizedCacheKey, WeakLanceCache};
    use lance_core::deepsize::Context;
    use lance_index::vector::VectorIndex;
    #[cfg(feature = "metrics")]
    use metrics_util::debugging::{DebugValue, DebuggingRecorder};
    use std::borrow::Cow;
    #[cfg(feature = "metrics")]
    use std::process::Command;
    use tokio::io::AsyncWriteExt;

    struct TestKey(&'static str);
    impl CacheKey for TestKey {
        type ValueType = Vec<i32>;

        fn key(&self) -> Cow<'_, str> {
            Cow::Borrowed(self.0)
        }

        fn type_name() -> &'static str {
            "Test"
        }
    }

    #[tokio::test]
    async fn with_store_registry_preserves_weak_caches() {
        let parent = Session::default().with_cache_identity(Some("snapshot"));
        let original = parent.store_registry();
        let registry = Arc::new(StorageRegistry::default());
        let child = parent.with_store_registry(registry.clone());
        assert!(Arc::ptr_eq(&child.store_registry(), &registry));
        assert!(Arc::ptr_eq(&parent.store_registry(), &original));

        let index = WeakLanceCache::from(&child.index_cache.0);
        let metadata = WeakLanceCache::from(child.file_metadata_cache());
        drop(child);

        for (weak, cache) in [
            (index, parent.table_session.index_cache()),
            (metadata, parent.file_metadata_cache()),
        ] {
            let key = TestKey("entry");
            let value = Arc::new(vec![1, 2, 3]);
            cache.insert_with_key(&key, value.clone()).await;
            assert_eq!(weak.get_with_key(&key).await, Some(value));
        }
    }

    #[tokio::test]
    async fn test_cache_diagnostics_both_tiers_and_shared_namespaces() {
        let session = Session::new(4096, 0, Default::default());
        let first = session.with_cache_identity(Some("first-dataset"));
        let second = session.with_cache_identity(Some("second-dataset"));
        first
            .table_session
            .index_cache()
            .get_or_insert_with_key(TestKey("entry"), || async { Ok(vec![1, 2, 3]) })
            .await
            .unwrap();
        assert!(
            second
                .index_cache
                .get_with_key(&TestKey("entry"))
                .await
                .is_none()
        );
        let same = session.with_cache_identity(Some("first-dataset"));
        assert!(
            same.index_cache
                .get_with_key(&TestKey("entry"))
                .await
                .is_some()
        );
        let snapshot = session.cache_diagnostics();
        assert_eq!(
            (snapshot.index.activity.hits, snapshot.index.activity.misses),
            (1, 2)
        );
        assert_eq!(snapshot.index.backend.capacity_bytes, Some(4096));
        assert_eq!(snapshot.metadata.backend.capacity_bytes, Some(0));
        assert_eq!(snapshot.metadata.backend.enabled, Some(false));
        assert_eq!(snapshot.metadata.utilization, None);
        assert_eq!(snapshot.metadata.activity.loads_started, 0);
        let refreshed = session
            .cache_diagnostics_with_mode(CacheSnapshotMode::Refreshed)
            .await;
        assert_eq!(refreshed.index.backend.num_entries, Some(1));
        let by_type = session
            .cache_diagnostics_by_type(CacheSnapshotMode::Refreshed)
            .await;
        let index_by_type = by_type.index.by_type.unwrap();
        assert_eq!(index_by_type.activity[0].type_name, "Test");
        assert_eq!(index_by_type.occupancy.unwrap().types[0].num_entries, 1);
        let legacy = session.index_cache_stats().await;
        assert_eq!((legacy.hits, legacy.misses, legacy.num_entries), (1, 2, 1));
        let unknown = session.with_cache_identity(None).cache_diagnostics();
        assert_eq!(unknown.index.backend.enabled, Some(false));
        assert_eq!(unknown.metadata.backend.enabled, Some(false));
    }

    #[cfg(feature = "metrics")]
    #[test]
    fn test_session_cache_metric_labels_have_exact_cache_role() {
        const NAME: &str = "session::tests::test_session_cache_metric_labels_have_exact_cache_role";
        if std::env::var("LANCE_SESSION_METRICS_TEST").as_deref() != Ok(NAME) {
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME, "--nocapture"])
                .env("LANCE_SESSION_METRICS_TEST", NAME)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        metrics::with_local_recorder(&recorder, || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            let session = Session::new(4096, 4096, Default::default());
            runtime.block_on(async {
                for session in [&session, &session.with_cache_identity(None)] {
                    assert!(
                        session
                            .index_cache
                            .0
                            .get_with_key(&TestKey("metrics-index"))
                            .await
                            .is_none()
                    );
                    assert!(
                        session
                            .file_metadata_cache()
                            .get_with_key(&TestKey("metrics-metadata"))
                            .await
                            .is_none()
                    );
                }
            });
        });

        let snapshot = snapshotter.snapshot().into_vec();
        for cache in ["index", "metadata"] {
            assert!(
                snapshot.iter().any(|(key, _, _, value)| {
                    let key = key.key();
                    let labels = key
                        .labels()
                        .map(|label| (label.key(), label.value()))
                        .collect::<Vec<_>>();
                    key.name() == lance_core::cache::telemetry::METRIC_LOOKUPS
                        && labels.len() == 4
                        && labels.contains(&("cache", cache))
                        && labels.contains(&("backend", "quick"))
                        && labels.contains(&("type", "Test"))
                        && labels.contains(&("outcome", "miss"))
                        && matches!(value, DebugValue::Counter(2))
                }),
                "missing exact activity labels for {cache}"
            );
        }
    }

    struct TestUnsizedKey(&'static str);
    impl UnsizedCacheKey for TestUnsizedKey {
        type ValueType = dyn VectorIndex;
        fn key(&self) -> Cow<'_, str> {
            Cow::Borrowed(self.0)
        }

        fn type_name() -> &'static str {
            "TestUnsized"
        }
    }

    struct DeclaredWeight(usize);

    impl DeepSizeOf for DeclaredWeight {
        fn deep_size_of_children(&self, _context: &mut Context) -> usize {
            self.0
        }
    }

    struct WeightedKey(u64);

    impl CacheKey for WeightedKey {
        type ValueType = DeclaredWeight;

        fn key(&self) -> Cow<'_, str> {
            self.0.to_string().into()
        }

        fn type_name() -> &'static str {
            "DeclaredWeight"
        }
    }

    async fn assert_fitting_working_set_is_resident(session: &Session, gibibytes: &[usize]) {
        for (index, gibibytes) in gibibytes.iter().copied().enumerate() {
            session
                .index_cache
                .insert_with_key(
                    &WeightedKey(index as u64),
                    Arc::new(DeclaredWeight(gibibytes << 30)),
                )
                .await;
        }
        for index in 0..gibibytes.len() {
            assert!(
                session
                    .index_cache
                    .get_with_key(&WeightedKey(index as u64))
                    .await
                    .is_some(),
                "entry {index} should remain resident"
            );
        }
    }

    #[tokio::test]
    async fn test_disable_index_cache() {
        let no_cache = Session::new(0, 0, Default::default());
        assert!(
            no_cache
                .index_cache
                .get_unsized_with_key(&TestUnsizedKey("abc"))
                .await
                .is_none()
        );
    }

    #[tokio::test]
    async fn automatic_index_caches_use_one_shared_weight_budget() {
        let session = Session::new(8 << 30, 0, Default::default());
        assert_fitting_working_set_is_resident(&session, &[3, 2, 2]).await;

        let session = Session::with_cache_backends(
            CacheSpec::Size(8 << 30),
            CacheSpec::Size(0),
            Default::default(),
        );
        assert_fitting_working_set_is_resident(&session, &[3, 2, 2]).await;

        let session = Session::with_cache_backends(
            CacheSpec::Default,
            CacheSpec::Size(0),
            Default::default(),
        );
        assert_fitting_working_set_is_resident(&session, &[2, 1, 1]).await;

        let session = Session::default();
        let shared_session = session.clone();
        session
            .index_cache
            .insert_with_key(&TestKey("shared-session"), Arc::new(vec![7]))
            .await;
        assert!(
            shared_session
                .index_cache
                .get_with_key(&TestKey("shared-session"))
                .await
                .is_some()
        );
    }

    #[tokio::test]
    async fn automatic_metadata_caches_use_one_shared_weight_budget() {
        let session = Session::new(0, 8 << 30, Default::default());
        for (index, gibibytes) in [3usize, 2, 2].into_iter().enumerate() {
            session
                .file_metadata_cache()
                .insert_with_key(
                    &WeightedKey(index as u64),
                    Arc::new(DeclaredWeight(gibibytes << 30)),
                )
                .await;
        }
        for index in 0..3u64 {
            assert!(
                session
                    .file_metadata_cache()
                    .get_with_key(&WeightedKey(index))
                    .await
                    .is_some(),
                "metadata entry {index} should remain resident under shared budget"
            );
        }

        let default_session = Session::default();
        assert_eq!(
            default_session.file_metadata_cache().capacity_bytes(),
            Some(DEFAULT_METADATA_CACHE_SIZE)
        );
    }

    /// `with_cache_backends` should honor whichever tier the caller
    /// provided a backend for and fall back to that tier's default on the
    /// other tier.
    #[tokio::test]
    async fn test_with_cache_backends_uses_provided_and_default() {
        use lance_core::cache::build_from_uri;

        let index_backend = build_from_uri("moka://?capacity=1048576").unwrap();
        let session = Session::with_cache_backends(
            CacheSpec::Backend(index_backend),
            CacheSpec::Default,
            Default::default(),
        );

        let value = Arc::new(vec![1, 2, 3]);
        session
            .index_cache
            .insert_with_key(&TestKey("injected-index-backend"), value.clone())
            .await;
        assert_eq!(
            session
                .index_cache
                .get_with_key(&TestKey("injected-index-backend"))
                .await
                .as_deref(),
            Some(value.as_ref())
        );
        // Metadata cache fell back to a size-based default. We can only
        // sanity-check that the session was constructed without panicking.
        let stats = session.file_metadata_cache().stats().await;
        assert_eq!(stats.num_entries, 0);
    }

    #[tokio::test]
    async fn test_with_cache_backends_uses_explicit_size() {
        let session = Session::with_cache_backends(
            CacheSpec::Size(0),
            CacheSpec::Size(2048),
            Default::default(),
        );

        session
            .index_cache
            .insert_with_key(&TestKey("disabled-index-cache"), Arc::new(vec![1, 2, 3]))
            .await;
        assert!(
            session
                .index_cache
                .get_with_key(&TestKey("disabled-index-cache"))
                .await
                .is_none()
        );

        session
            .file_metadata_cache()
            .insert_with_key(&TestKey("metadata-cache"), Arc::new(vec![4, 5, 6]))
            .await;
        assert!(
            session
                .file_metadata_cache()
                .get_with_key(&TestKey("metadata-cache"))
                .await
                .is_some()
        );
    }

    #[tokio::test]
    async fn test_default_session_has_spill_store() {
        let session = Session::default();
        // Should be able to allocate a spill and write to it without error.
        let (mut writer, _spill) = session.spill_store().new_spill().await.unwrap();
        writer.write_all(b"scratch").await.unwrap();
        lance_io::traits::Writer::shutdown(writer.as_mut())
            .await
            .unwrap();
    }

    /// A session declares no origin latency class unless built with one,
    /// whichever constructor built it; its clones keep the class, and its
    /// debug output shows it.
    #[test]
    fn test_index_origin_latency_hint() {
        let sessions = [
            Session::default(),
            Session::new(0, 0, Default::default()),
            Session::with_index_cache_backend(
                Arc::new(QuickCacheBackend::with_capacity(0)),
                0,
                Default::default(),
            ),
            Session::with_cache_backends(
                CacheSpec::Default,
                CacheSpec::Default,
                Default::default(),
            ),
        ];
        for session in sessions {
            assert_eq!(session.index_origin_latency(), None);
            assert!(
                format!("{session:?}").contains("index_origin_latency: None"),
                "{session:?}"
            );
            for class in [OriginLatencyClass::Low, OriginLatencyClass::High] {
                let hinted = session.clone().with_index_origin_latency(Some(class));
                assert_eq!(hinted.index_origin_latency(), Some(class));
                assert_eq!(hinted.clone().index_origin_latency(), Some(class));
                assert!(
                    format!("{hinted:?}")
                        .contains(&format!("index_origin_latency: Some({class:?})")),
                    "{hinted:?}"
                );
                let cleared = hinted.with_index_origin_latency(None);
                assert_eq!(cleared.index_origin_latency(), None);
            }
        }
    }

    /// A session leaves IVF_RQ residency to `auto` unless built with a
    /// setting, whichever constructor built it; its clones keep the
    /// setting, and its debug output shows it.
    #[test]
    fn test_index_resident_columns_setting() {
        let sessions = [
            Session::default(),
            Session::new(0, 0, Default::default()),
            Session::with_index_cache_backend(
                Arc::new(QuickCacheBackend::with_capacity(0)),
                0,
                Default::default(),
            ),
            Session::with_cache_backends(
                CacheSpec::Default,
                CacheSpec::Default,
                Default::default(),
            ),
        ];
        for session in sessions {
            assert_eq!(
                session.index_resident_columns(),
                ResidentColumnsSetting::Auto
            );
            assert!(
                format!("{session:?}").contains("index_resident_columns: Auto"),
                "{session:?}"
            );
            for setting in [
                ResidentColumnsSetting::On,
                ResidentColumnsSetting::Off,
                ResidentColumnsSetting::Auto,
            ] {
                let set = session.clone().with_index_resident_columns(setting);
                assert_eq!(set.index_resident_columns(), setting);
                assert_eq!(set.clone().index_resident_columns(), setting);
                assert!(
                    format!("{set:?}").contains(&format!("index_resident_columns: {setting:?}")),
                    "{set:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn set_cache_capacity_resizes_both_caches() {
        let session = Session::new(1 << 20, 1 << 20, Default::default());
        for index in 0..4u64 {
            session
                .index_cache
                .insert_with_key(&WeightedKey(index), Arc::new(DeclaredWeight(40)))
                .await;
            session
                .file_metadata_cache()
                .insert_with_key(&WeightedKey(index), Arc::new(DeclaredWeight(40)))
                .await;
        }
        let entry_bytes = session.index_cache.size_bytes().await / 4;
        assert!(entry_bytes > 0);
        assert_eq!(
            session.file_metadata_cache().size_bytes().await,
            4 * entry_bytes
        );

        // Clones share the cache, so every handle observes the new capacity.
        let clone = session.clone();
        session.set_index_cache_capacity(2 * entry_bytes).unwrap();
        session
            .set_metadata_cache_capacity(2 * entry_bytes)
            .unwrap();
        for cache in [&session.index_cache, &clone.index_cache] {
            assert_eq!(cache.capacity_bytes(), Some(2 * entry_bytes));
            assert!(cache.size_bytes().await <= 2 * entry_bytes);
            assert!(cache.size().await <= 2);
        }
        assert_eq!(
            session.file_metadata_cache().capacity_bytes(),
            Some(2 * entry_bytes)
        );
        assert!(session.file_metadata_cache().size_bytes().await <= 2 * entry_bytes);
    }

    #[tokio::test]
    async fn set_cache_capacity_reports_unsupported_backends() {
        use lance_core::cache::build_from_uri;

        let backend = build_from_uri("moka://?capacity=1048576").unwrap();
        let session = Session::with_cache_backends(
            CacheSpec::Backend(backend),
            CacheSpec::Default,
            Default::default(),
        );
        let err = session.set_index_cache_capacity(1024).unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");

        // The default metadata backend supports resizing.
        session.set_metadata_cache_capacity(1024).unwrap();
        assert_eq!(session.file_metadata_cache().capacity_bytes(), Some(1024));
    }

    #[tokio::test]
    async fn test_custom_spill_store_injected() {
        let capped = Arc::new(lance_io::spill::LocalSpillStore::with_cap(50).unwrap());
        let session = Session::default().with_spill_store(capped);

        let (mut writer, _spill) = session.spill_store().new_spill().await.unwrap();
        // Writing 51 bytes exceeds the 50-byte cap; the typed error is wrapped
        // in an io::Error by the writer and recovered on conversion.
        let io_err = writer.write_all(&[0u8; 51]).await.unwrap_err();
        let err: lance_core::Error = io_err.into();
        assert!(
            matches!(
                err,
                lance_core::Error::DiskCapExceeded { cap_bytes: 50, .. }
            ),
            "expected DiskCapExceeded, got {err}"
        );
    }

    #[test]
    fn test_datafusion_session_is_shared_with_clones() {
        assert!(Session::default().datafusion_session().is_none());

        let datafusion_session = SessionContext::new();
        let session = Session::default().with_datafusion_session(datafusion_session.clone());
        for session in [&session, &session.clone()] {
            assert_eq!(
                session.datafusion_session().unwrap().session_id(),
                datafusion_session.session_id()
            );
        }
    }
}
