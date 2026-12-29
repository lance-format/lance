// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use lance_core::cache::{CacheMetricsKind, LanceCache, QuickCacheBackend, QuickCacheShardPolicy};
use lance_io::read_budget::ReadMemoryBudget;
use lance_io::spill::{LocalSpillStore, SpillStore};
use lance_io::storage::StorageRegistry;
use lance_table::format::{IndexMetadata, Manifest};

use crate::caches::GlobalMetadataCache;
use crate::manifest::loads::ManifestLoads;

/// Access policy for external blob descriptors that do not name a registered base.
///
/// This policy also prevents dataset writers from accepting unregistered URI
/// references and gives controlled services an error without local opt-in advice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UnregisteredExternalBlobPolicy {
    /// Resolve absolute URIs using this session's providers and credentials.
    #[default]
    Allow,
    /// Reject `base_id == 0` before parsing its URI or accessing storage.
    /// Registered bases remain available under their configured credentials.
    Deny,
}

const RECENT_MANIFEST_VERSIONS_CAP: usize = 1024;

#[derive(Default)]
struct RecentManifestVersions {
    clear_epoch: (u64, Option<u64>),
    entries: HashMap<String, HashSet<u64>>,
    count: usize,
    saturated: bool,
}

/// Shared caches and object store providers for table metadata operations.
///
/// Pass the same session to multiple [builders](crate::TableBuilder) to reuse
/// metadata and store providers across opened snapshots.
#[derive(Clone)]
pub struct TableSession {
    pub(crate) manifest_loads: ManifestLoads,
    metadata_cache: GlobalMetadataCache,
    metadata_cache_is_shared: bool,
    recent_manifest_versions: Arc<Mutex<RecentManifestVersions>>,
    index_cache: LanceCache,
    store_registry: Arc<StorageRegistry>,
    spill_store: Arc<dyn SpillStore>,
    pub(crate) require_manifest_etag: bool,
    // A handle rebound to another backend keeps its URI. Reapply its cache
    // scope when the caller replaces the session, including after checkout.
    storage_scope: Option<Arc<str>>,
    unregistered_external_blob_policy: UnregisteredExternalBlobPolicy,
    index_metadata_observer: Option<fn(&Manifest, &[IndexMetadata])>,
    /// Bounds the memory that reads of this session's tables hold.
    read_budget: Option<Arc<ReadMemoryBudget>>,
}

impl TableSession {
    /// Use existing cache handles and object store providers.
    ///
    /// Both caches are scoped by table URI when a table opens. Embedders can
    /// supply the cache used by their index readers so it shares entries and
    /// accounting with manifest prefetch.
    pub fn with_caches(
        index_cache: LanceCache,
        metadata_cache: LanceCache,
        store_registry: Arc<StorageRegistry>,
    ) -> Self {
        let initial_epoch = metadata_cache.clear_epoch();
        Self {
            manifest_loads: Default::default(),
            metadata_cache: GlobalMetadataCache(metadata_cache),
            metadata_cache_is_shared: true,
            recent_manifest_versions: Arc::new(Mutex::new(RecentManifestVersions {
                clear_epoch: initial_epoch,
                ..Default::default()
            })),
            index_cache,
            store_registry,
            spill_store: Arc::new(LocalSpillStore::default()),
            require_manifest_etag: false,
            storage_scope: None,
            unregistered_external_blob_policy: UnregisteredExternalBlobPolicy::Allow,
            read_budget: None,
            index_metadata_observer: None,
        }
    }

    /// Mark this session's metadata cache as exclusively owned by this session
    /// (not externally supplied or shared across independent sessions).
    #[doc(hidden)]
    pub fn with_private_metadata_cache(mut self) -> Self {
        self.manifest_loads = ManifestLoads::default();
        self.metadata_cache_is_shared = false;
        self
    }

    /// Whether a cold manifest open may fuse metadata lookup and tail fetch
    /// into a single suffix `GET`.
    ///
    /// `metadata_cache_is_shared` is checked first: any externally shared
    /// metadata backend (even one reporting `capacity_bytes() == Some(0)`)
    /// always keeps the existing `HEAD` + cache lookup path.
    pub(crate) fn should_fuse_manifest_tail(&self, uri: &str, version: u64) -> bool {
        if self.metadata_cache_is_shared {
            return false;
        }
        let cache = self.metadata_cache.cache();
        if cache.capacity_bytes() == Some(0) {
            return true;
        }
        let epoch = cache.clear_epoch();
        let mut recent = self
            .recent_manifest_versions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if recent.clear_epoch != epoch {
            recent.entries.clear();
            recent.count = 0;
            recent.saturated = false;
            recent.clear_epoch = epoch;
        }
        if recent.saturated {
            return false;
        }
        !recent
            .entries
            .get(uri)
            .is_some_and(|versions| versions.contains(&version))
    }

    pub(crate) fn record_cached_manifest_version(&self, uri: &str, version: u64) {
        if self.metadata_cache_is_shared {
            return;
        }
        let cache = self.metadata_cache.cache();
        if cache.capacity_bytes() == Some(0) {
            return;
        }
        let epoch = cache.clear_epoch();
        let mut recent = self
            .recent_manifest_versions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if recent.clear_epoch != epoch {
            recent.entries.clear();
            recent.count = 0;
            recent.saturated = false;
            recent.clear_epoch = epoch;
        }
        if recent.saturated {
            return;
        }
        if recent
            .entries
            .get(uri)
            .is_some_and(|versions| versions.contains(&version))
        {
            return;
        }
        if recent.count >= RECENT_MANIFEST_VERSIONS_CAP {
            recent.saturated = true;
            recent.entries.clear();
            return;
        }
        if recent
            .entries
            .entry(uri.to_string())
            .or_default()
            .insert(version)
        {
            recent.count += 1;
        }
    }

    pub(crate) fn with_storage_scope(&self, scope: Arc<str>) -> Arc<Self> {
        let mut scoped = self.with_cache_identity(Some(&scope));
        scoped.storage_scope = Some(scope);
        Arc::new(scoped)
    }

    pub(crate) fn preserve_storage_scope(&self, session: Arc<Self>) -> Arc<Self> {
        match &self.storage_scope {
            Some(scope) if session.storage_scope.as_ref() != Some(scope) => {
                session.with_storage_scope(scope.clone())
            }
            _ => session,
        }
    }

    /// Scope both caches to a snapshot identity. An unknown identity disables
    /// caching for this handle, so discovery cannot evict reusable entries.
    /// A scoped manifest read also needs an ETag to distinguish two commits
    /// when a namespace deletes and republishes the same version.
    ///
    /// ```
    /// use lance_table_runtime::session::TableSession;
    /// let session = TableSession::default();
    /// let branch = session.with_cache_identity(Some("generation-1"));
    /// assert!(std::sync::Arc::ptr_eq(&session.store_registry(), &branch.store_registry()));
    /// ```
    pub fn with_cache_identity(&self, identity: Option<&str>) -> Self {
        let scope = |cache: &LanceCache, role| match identity {
            Some(key) => cache.with_key_prefix(key),
            None => LanceCache::with_backend_and_metrics_kind(
                Arc::new(QuickCacheBackend::with_capacity(0)),
                role,
            ),
        };
        let metadata_cache = scope(self.metadata_cache.cache(), CacheMetricsKind::Metadata);
        let initial_epoch = metadata_cache.clear_epoch();
        Self {
            require_manifest_etag: identity.is_some(),
            metadata_cache_is_shared: identity.is_some(),
            recent_manifest_versions: Arc::new(Mutex::new(RecentManifestVersions {
                clear_epoch: initial_epoch,
                ..Default::default()
            })),
            manifest_loads: Default::default(),
            metadata_cache: GlobalMetadataCache(metadata_cache),
            index_cache: scope(&self.index_cache, CacheMetricsKind::Index),
            ..self.clone()
        }
    }

    /// Receive the manifest and its raw index metadata when reading the index
    /// section. The runtime treats each index's implementation details as opaque.
    #[doc(hidden)]
    pub fn with_index_metadata_observer(
        mut self,
        observer: fn(&Manifest, &[IndexMetadata]),
    ) -> Self {
        self.manifest_loads = ManifestLoads::default();
        self.index_metadata_observer = Some(observer);
        self
    }

    pub(crate) async fn cache_index_metadata(
        &self,
        uri: &str,
        key: &crate::caches::IndexMetadataKey<'_>,
        manifest: &Manifest,
        indices: Arc<Vec<IndexMetadata>>,
    ) {
        self.observe_index_metadata(manifest, &indices);
        self.index_cache
            .with_key_prefix(uri)
            .insert_with_key(key, indices)
            .await;
    }

    pub(crate) fn observe_index_metadata(&self, manifest: &Manifest, indices: &[IndexMetadata]) {
        if let Some(observer) = self.index_metadata_observer {
            observer(manifest, indices);
        }
    }

    /// The shared cache for table and file metadata.
    pub fn metadata_cache(&self) -> &GlobalMetadataCache {
        &self.metadata_cache
    }

    /// The cache for opaque index metadata and row-id lookups.
    pub fn index_cache(&self) -> &LanceCache {
        &self.index_cache
    }

    /// The registry used to resolve primary and additional object stores.
    pub fn store_registry(&self) -> Arc<StorageRegistry> {
        self.store_registry.clone()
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
    /// use lance_table_runtime::session::TableSession;
    /// use lance_io::storage::StorageRegistry;
    ///
    /// let parent = TableSession::default();
    /// let registry = Arc::new(StorageRegistry::default());
    /// let child = parent.with_store_registry(registry.clone());
    /// assert!(Arc::ptr_eq(&child.store_registry(), &registry));
    /// ```
    pub fn with_store_registry(&self, store_registry: Arc<StorageRegistry>) -> Self {
        Self {
            store_registry,
            ..self.clone()
        }
    }

    /// Supply the temporary storage used for operations requiring an immutable snapshot.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use lance_io::spill::LocalSpillStore;
    /// use lance_table_runtime::session::TableSession;
    /// let mut session = TableSession::default();
    /// session.set_spill_store(Arc::new(LocalSpillStore::with_cap(1 << 20).unwrap()));
    /// ```
    pub fn set_spill_store(&mut self, store: Arc<dyn SpillStore>) {
        self.manifest_loads = ManifestLoads::default();
        self.spill_store = store;
    }

    /// Borrow the shared spill store configured by [Self::set_spill_store].
    pub fn spill_store(&self) -> &dyn SpillStore {
        self.spill_store.as_ref()
    }

    /// Share the configured scratch store with a resource-owned operation.
    ///
    /// ```
    /// # fn example(session: &lance_table_runtime::session::TableSession) {
    /// let scratch = session.shared_spill_store();
    /// # }
    /// ```
    pub fn shared_spill_store(&self) -> Arc<dyn SpillStore> {
        self.spill_store.clone()
    }

    /// Set the policy for external blob descriptors without a registered base.
    pub fn with_unregistered_external_blob_policy(
        mut self,
        policy: UnregisteredExternalBlobPolicy,
    ) -> Self {
        self.manifest_loads = ManifestLoads::default();
        self.unregistered_external_blob_policy = policy;
        self
    }

    /// Bounds the memory that reads of this session's tables hold.
    pub fn with_read_budget(mut self, budget: Arc<ReadMemoryBudget>) -> Self {
        self.manifest_loads = ManifestLoads::default();
        self.read_budget = Some(budget);
        self
    }

    /// The budget bounding the memory of this session's reads, if any.
    pub fn read_budget(&self) -> Option<&Arc<ReadMemoryBudget>> {
        self.read_budget.as_ref()
    }

    /// The policy for external blob descriptors without a registered base.
    pub fn unregistered_external_blob_policy(&self) -> UnregisteredExternalBlobPolicy {
        self.unregistered_external_blob_policy
    }
}

impl std::fmt::Debug for TableSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TableSession")
            .field(
                "unregistered_external_blob_policy",
                &self.unregistered_external_blob_policy,
            )
            .field("read_budget", &self.read_budget)
            .finish_non_exhaustive()
    }
}

impl AsRef<Self> for TableSession {
    fn as_ref(&self) -> &Self {
        self
    }
}

impl Default for TableSession {
    fn default() -> Self {
        Self::with_caches(
            LanceCache::with_backend_and_metrics_kind(
                Arc::new(QuickCacheBackend::with_shard_policy(
                    DEFAULT_INDEX_METADATA_CACHE_SIZE,
                    QuickCacheShardPolicy::Single,
                )),
                CacheMetricsKind::Index,
            ),
            LanceCache::with_backend_and_metrics_kind(
                Arc::new(QuickCacheBackend::with_shared_capacity(
                    DEFAULT_METADATA_CACHE_SIZE,
                )),
                CacheMetricsKind::Metadata,
            ),
            Arc::default(),
        )
        .with_private_metadata_cache()
    }
}

/// Default budget for manifest, transaction, and file metadata caching.
pub const DEFAULT_METADATA_CACHE_SIZE: usize = 1024 * 1024 * 1024;
const DEFAULT_INDEX_METADATA_CACHE_SIZE: usize = 64 * 1024 * 1024;
