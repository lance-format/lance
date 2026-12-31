// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lance cache system.
//!
//! ## For cache users
//!
//! Use [`LanceCache`] (or [`WeakLanceCache`]) to store and retrieve typed
//! values. Define a [`CacheKey`] (or [`UnsizedCacheKey`] for trait objects) to
//! describe what you're caching and its type.
//!
//! To make a value type serializable (so persistent backends can store it),
//! implement [`CacheCodecImpl`] on the type, then override [`CacheKey::codec`]:
//!
//! ```ignore
//! impl CacheCodecImpl for MyData {
//!     fn serialize(&self, w: &mut dyn Write) -> Result<()> { /* ... */ }
//!     fn deserialize(data: &Bytes) -> Result<Self> { /* ... */ }
//! }
//!
//! impl CacheKey for MyDataKey {
//!     type ValueType = MyData;
//!     fn key(&self) -> Cow<'_, str> { /* ... */ }
//!     fn type_name() -> &'static str { "MyData" }
//!     fn codec() -> Option<CacheCodec> {
//!         Some(CacheCodec::from_impl::<MyData>())
//!     }
//! }
//! ```
//!
//! ## For backend implementors
//!
//! Implement [`CacheBackend`] to provide a custom storage layer (disk, Redis,
//! etc.). Backends receive opaque, fixed-size [`InternalCacheKey`] values and
//! type-erased [`CacheEntry`] values. The typed wrapping is handled by
//! [`LanceCache`]. See the [`backend`] module for migration details.
//!
//! ## Serialization flow
//!
//! When a [`CacheKey`] provides a codec via [`CacheKey::codec`]:
//!
//! 1. [`LanceCache`] wraps the [`CacheCodec`] and passes it to the backend
//!    alongside the entry on `insert` and `get` calls.
//! 2. In-memory backends (like [`MokaCacheBackend`]) ignore the codec.
//! 3. Persistent backends use `codec.serialize(entry, writer)` on insert and
//!    `codec.deserialize(reader)` on get to persist entries across restarts.

pub mod backend;
mod backend_metrics;
mod backend_uri;
pub mod codec;
mod diagnostics;
mod entry_io;
mod key;
mod moka;
mod prewarm;
mod priority;
mod quick;
pub use priority::PriorityEntries;
mod registry;
pub mod telemetry;

pub use backend::{
    CacheBackend, CacheEntry, CacheLoader, CacheTier, HolderProbe, ImmediateCacheRead,
};
pub use backend_uri::{build_from_uri, parse_backend_uri};
pub use codec::{
    CacheCodec, CacheCodecImpl, CacheDecode, CacheMissReason, CacheRangeReader, MAGIC,
    has_cache_envelope,
};
use diagnostics::EntryProbe;
pub use diagnostics::{
    CacheActivity, CacheBackendDiagnostics, CacheBackendKind, CacheByTypeDiagnostics,
    CacheDiagnostics, CacheLoadOrigin, CacheLoadOutcome, CacheMetricsKind, CacheOccupancyByType,
    CacheOperationContext, CacheSnapshotMode, CacheTypeActivity, CacheTypeOccupancy,
    CacheWarmActivity, MAX_CACHE_TYPE_SERIES,
};
pub use entry_io::{CacheEntryReader, CacheEntryWriter};
pub use key::{CACHE_KEY_FORMAT, CacheKeySchema, CacheNamespace, InternalCacheKey, KeyBuilder};
pub use moka::{MokaCacheBackend, MokaCacheBackendBuilder};
pub use prewarm::{CacheEntryOwner, CachePrewarmPolicy, IndexFileRegistration};
use prewarm::{PREWARM, ScopedPrewarm};
pub use quick::{QuickCacheBackend, QuickCacheShardPolicy, recommended_cache_shards};
pub use registry::{BackendBuildFn, BackendConfig, build_from_config, register_backend};
#[cfg(feature = "metrics")]
pub use telemetry::{describe_metrics, histogram_bounds, refresh_metrics};

use std::any::TypeId;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{
    Arc, LazyLock, RwLock, Weak,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

use futures::Future;

use crate::{Error, Result};

pub use crate::deepsize::{Context, DeepSizeOf};

// ---------------------------------------------------------------------------
// CacheKey / UnsizedCacheKey — typed key traits for cache users
// ---------------------------------------------------------------------------

/// Typed cache key for sized value types.
///
/// Existing implementations can continue returning a logical string from
/// [`key`](Self::key). Performance-sensitive implementations should also
/// provide a stable schema and stream typed fields through
/// [`write_key`](Self::write_key), avoiding construction of that string.
///
/// # Example
///
/// ```ignore
/// struct MyKey { id: u64 }
///
/// impl CacheKey for MyKey {
///     type ValueType = MyData;
///     fn key(&self) -> Cow<'_, str> { self.id.to_string().into() }
///     fn type_name() -> &'static str { "MyData" }
/// }
/// ```
pub trait CacheKey {
    type ValueType: 'static;

    fn key(&self) -> Cow<'_, str>;

    /// Short, stable string identifying this value type.
    ///
    /// Two `CacheKey` impls that store different `ValueType`s **must** return
    /// different type names.
    ///
    /// Use a short literal (e.g. `"Vec<IndexMetadata>"`), not
    /// `std::any::type_name` — the latter is not guaranteed stable across
    /// compiler versions or build configurations.
    fn type_name() -> &'static str;

    /// Stable identity included in the physical key.
    ///
    /// The compatibility default preserves existing implementations by using
    /// their author-assigned [`type_name`](Self::type_name).
    fn stable_type_id() -> &'static str {
        Self::type_name()
    }

    /// Versioned schema for the logical key fields.
    fn schema() -> CacheKeySchema {
        CacheKeySchema::LEGACY_TEXT
    }

    /// Stream the logical key fields into the canonical key builder.
    ///
    /// The compatibility default hashes the existing string key. In-tree hot
    /// paths override this with typed, allocation-free field encoding.
    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_str(self.key().as_ref());
    }

    /// Reuse a canonical key already computed for this namespace.
    ///
    /// Most keys should keep the default and use [`LanceCache::prepare_key`]
    /// when repeated reads justify retaining the digest. A returned key must
    /// match this key's schema, fields, value type, and the supplied namespace.
    fn precomputed_key(&self, _namespace: CacheNamespace) -> Option<InternalCacheKey> {
        None
    }

    /// Per-key cache policy, defaulting to the value type's codec.
    fn codec_for_key(&self) -> Option<CacheCodec> {
        Self::codec()
    }

    /// Optional codec for serializing/deserializing this key's value type.
    ///
    /// Returns `None` by default. Cache backends that support persistence
    /// (e.g. disk-backed caches) use this to serialize entries on insert and
    /// deserialize on get. Types without a codec will only be stored in-memory.
    ///
    /// [`CacheCodec`] is `Copy` (two plain function pointers), so returning it
    /// by value is cheap — no allocation needed.
    fn codec() -> Option<CacheCodec> {
        None
    }
}

/// A typed key with its canonical digest prepared for one cache namespace.
///
/// Use [`LanceCache::prepare_key`] or [`WeakLanceCache::prepare_key`] to create
/// one. It retains neither the cache nor its value, so eviction and weak-cache
/// lifetimes are unchanged. Using it in another namespace safely recomputes
/// the digest from the original logical key.
/// The logical key's identity must remain immutable after preparation.
#[derive(Clone, Debug)]
pub struct PreparedCacheKey<K> {
    logical: K,
    namespace: CacheNamespace,
    physical: InternalCacheKey,
}

impl<K: CacheKey> PreparedCacheKey<K> {
    fn new(namespace: CacheNamespace, logical: K) -> Self {
        let mut builder = KeyBuilder::new(namespace, K::stable_type_id(), K::schema());
        logical.write_key(&mut builder);
        Self {
            logical,
            namespace,
            physical: builder.finish(),
        }
    }
}

impl<K: CacheKey> CacheKey for PreparedCacheKey<K> {
    type ValueType = K::ValueType;

    fn key(&self) -> Cow<'_, str> {
        self.logical.key()
    }

    fn type_name() -> &'static str {
        K::type_name()
    }

    fn stable_type_id() -> &'static str {
        K::stable_type_id()
    }

    fn schema() -> CacheKeySchema {
        K::schema()
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        self.logical.write_key(builder);
    }

    fn precomputed_key(&self, namespace: CacheNamespace) -> Option<InternalCacheKey> {
        (namespace == self.namespace).then_some(self.physical)
    }

    fn codec_for_key(&self) -> Option<CacheCodec> {
        self.logical.codec_for_key()
    }

    fn codec() -> Option<CacheCodec> {
        K::codec()
    }
}

/// Like [`CacheKey`] but for unsized value types (e.g. `dyn Trait`).
///
/// The cache wraps values in an extra `Arc` layer internally; callers pass
/// and receive `Arc<T>` where `T: ?Sized`.
///
/// Unsized cache entries are always in-memory only (no serialization codec).
/// For serializable entries, use a sized [`CacheKey`] instead.
pub trait UnsizedCacheKey {
    type ValueType: 'static + ?Sized;

    fn key(&self) -> Cow<'_, str>;

    /// Short, stable string identifying this value type.
    /// See [`CacheKey::type_name`] for requirements.
    fn type_name() -> &'static str;

    /// Stable identity included in the physical key.
    fn stable_type_id() -> &'static str {
        Self::type_name()
    }

    /// Versioned schema for the logical key fields.
    fn schema() -> CacheKeySchema {
        CacheKeySchema::LEGACY_TEXT
    }

    /// Stream the logical key fields into the canonical key builder.
    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_str(self.key().as_ref());
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Size of a cached `Arc<T>`, accounting for the Arc overhead (two atomic counters).
fn cache_entry_size<T: DeepSizeOf + ?Sized>(value: &T) -> usize {
    value.deep_size_of() + std::mem::size_of::<std::sync::atomic::AtomicUsize>() * 2
}

/// Probes the inner `Arc` of an unsized entry, which is the one readers get.
fn unsized_holder_probe<T: ?Sized + Send + Sync + 'static>(
    entry: &CacheEntry,
) -> Option<HolderProbe> {
    entry.downcast_ref::<Arc<T>>().map(HolderProbe::of)
}

type CacheEntrySizeAccessor = fn(&CacheEntry, &mut Context) -> Option<usize>;

fn cache_entry_size_with_context<T>(entry: &CacheEntry, context: &mut Context) -> Option<usize>
where
    T: DeepSizeOf + Send + Sync + 'static,
{
    let value = entry.downcast_ref::<T>()?;
    let entry_ptr = Arc::as_ptr(entry) as *const () as usize;
    if !context.mark_seen(entry_ptr) {
        return Some(0);
    }
    Some(
        std::mem::size_of_val(value)
            + value.deep_size_of_children(context)
            + std::mem::size_of::<std::sync::atomic::AtomicUsize>() * 2,
    )
}

#[repr(align(64))]
#[derive(Debug, Default)]
pub(super) struct CachePadded<T>(pub(super) T);

static DEFAULT_COUNTER_STRIPES: LazyLock<usize> = LazyLock::new(|| {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, 64)
        .next_power_of_two()
});

static NEXT_COUNTER_STRIPE: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static THREAD_COUNTER_STRIPE: usize =
        NEXT_COUNTER_STRIPE.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(super) fn counter_stripe_index(stripe_mask: usize) -> usize {
    if stripe_mask == 0 {
        return 0;
    }
    THREAD_COUNTER_STRIPE.try_with(|&id| id).unwrap_or(0) & stripe_mask
}

#[derive(Debug, Default)]
struct CacheStateStripe {
    hits: AtomicU64,
    misses: AtomicU64,
    native_hits: AtomicU64,
    native_misses: AtomicU64,
}

#[derive(Debug)]
struct ColdCacheState {
    hits_at_clear: AtomicU64,
    misses_at_clear: AtomicU64,
    clear_epoch: AtomicU64,
    activity: diagnostics::ActivityCounters,
    entry_size_accessors: RwLock<HashMap<TypeId, CacheEntrySizeAccessor>>,
}

/// Shared state backing a [`LanceCache`].
///
/// Aligned to a cache line so `ArcInner.{strong, weak}` does not false-share
/// with the read-mostly handle fields (`backend`, `counter_stripes`), while
/// mutable cold fields live in their own padded tail struct.
#[repr(align(64))]
#[derive(Debug)]
struct CacheState {
    backend: Arc<dyn CacheBackend>,
    counter_stripes: Box<[CachePadded<CacheStateStripe>]>,
    counter_stripe_mask: usize,
    #[cfg(feature = "metrics")]
    cache_kind: CacheMetricsKind,
    #[cfg(feature = "metrics")]
    backend_kind: CacheBackendKind,
    type_activity: diagnostics::TypeActivityRegistry,
    cold: CachePadded<ColdCacheState>,
}

impl CacheState {
    fn new(backend: Arc<dyn CacheBackend>, cache_kind: CacheMetricsKind) -> Self {
        let diag = backend.diagnostics();
        let backend_kind = diag.kind;
        // Disabled Moka caches (e.g. `LanceCache::no_cache()`) cannot be
        // resized later, so keep their counter footprint to a single stripe.
        // Resizable zero-capacity backends (e.g. QuickCacheBackend::with_capacity(0))
        // keep full striping.
        let stripe_count = if diag.enabled == Some(false) && backend_kind == CacheBackendKind::Moka
        {
            1
        } else {
            *DEFAULT_COUNTER_STRIPES
        };
        debug_assert!(stripe_count.is_power_of_two());
        telemetry::register_backend(&backend);
        Self {
            backend,
            counter_stripes: (0..stripe_count).map(|_| CachePadded::default()).collect(),
            counter_stripe_mask: stripe_count - 1,
            #[cfg(feature = "metrics")]
            cache_kind,
            #[cfg(feature = "metrics")]
            backend_kind,
            type_activity: diagnostics::TypeActivityRegistry::new(
                cache_kind,
                backend_kind,
                stripe_count,
            ),
            cold: CachePadded(ColdCacheState {
                hits_at_clear: AtomicU64::new(0),
                misses_at_clear: AtomicU64::new(0),
                clear_epoch: AtomicU64::new(0),
                activity: Default::default(),
                entry_size_accessors: RwLock::new(HashMap::new()),
            }),
        }
    }

    fn total_hits(&self) -> u64 {
        self.counter_stripes
            .iter()
            .map(|stripe| stripe.0.hits.load(Ordering::Relaxed))
            .sum()
    }

    fn total_misses(&self) -> u64 {
        self.counter_stripes
            .iter()
            .map(|stripe| stripe.0.misses.load(Ordering::Relaxed))
            .sum()
    }

    fn total_native_hits(&self) -> u64 {
        self.counter_stripes
            .iter()
            .map(|stripe| stripe.0.native_hits.load(Ordering::Relaxed))
            .sum()
    }

    fn total_native_misses(&self) -> u64 {
        self.counter_stripes
            .iter()
            .map(|stripe| stripe.0.native_misses.load(Ordering::Relaxed))
            .sum()
    }

    #[inline]
    fn record_hit(&self, by_type: diagnostics::TypeActivityHandle) {
        let stripe_idx = counter_stripe_index(self.counter_stripe_mask);
        self.counter_stripes[stripe_idx]
            .0
            .hits
            .fetch_add(1, Ordering::Relaxed);
        self.record_native_hit_at(by_type, stripe_idx);
    }

    #[inline]
    fn record_native_hit(&self, by_type: diagnostics::TypeActivityHandle) {
        let stripe_idx = counter_stripe_index(self.counter_stripe_mask);
        self.record_native_hit_at(by_type, stripe_idx);
    }

    #[inline]
    fn record_native_hit_at(&self, by_type: diagnostics::TypeActivityHandle, stripe_idx: usize) {
        self.counter_stripes[stripe_idx]
            .0
            .native_hits
            .fetch_add(1, Ordering::Relaxed);
        self.type_activity.record_hit(by_type, stripe_idx);
        #[cfg(feature = "metrics")]
        {
            self.type_activity
                .note_event(by_type, self.cache_kind, self.backend_kind);
            let type_key = self.type_activity.lookup_metric_key(by_type, true);
            telemetry::lookup(type_key);
        }
    }

    #[inline]
    fn record_miss(&self, by_type: diagnostics::TypeActivityHandle) {
        let stripe_idx = counter_stripe_index(self.counter_stripe_mask);
        self.counter_stripes[stripe_idx]
            .0
            .misses
            .fetch_add(1, Ordering::Relaxed);
        self.record_native_miss_at(by_type, stripe_idx);
    }

    #[inline]
    fn record_native_miss(&self, by_type: diagnostics::TypeActivityHandle) {
        let stripe_idx = counter_stripe_index(self.counter_stripe_mask);
        self.record_native_miss_at(by_type, stripe_idx);
    }

    #[inline]
    fn record_native_miss_at(&self, by_type: diagnostics::TypeActivityHandle, stripe_idx: usize) {
        self.counter_stripes[stripe_idx]
            .0
            .native_misses
            .fetch_add(1, Ordering::Relaxed);
        self.type_activity.record_miss(by_type, stripe_idx);
        #[cfg(feature = "metrics")]
        {
            self.type_activity
                .note_event(by_type, self.cache_kind, self.backend_kind);
            let type_key = self.type_activity.lookup_metric_key(by_type, false);
            telemetry::lookup(type_key);
        }
    }

    #[inline]
    fn record_lookup_error(
        &self,
        by_type: diagnostics::TypeActivityHandle,
        reason: &'static str,
        origin: CacheLoadOrigin,
    ) {
        self.cold
            .0
            .activity
            .lookup_errors
            .fetch_add(1, Ordering::Relaxed);
        self.type_activity.record_lookup_error(by_type);
        if origin == CacheLoadOrigin::Warm {
            self.cold.0.activity.record_warm_error(
                self.type_activity.activity(by_type),
                self.type_activity.event_metric_keys(by_type),
            );
        }
        #[cfg(feature = "metrics")]
        {
            self.type_activity
                .note_event(by_type, self.cache_kind, self.backend_kind);
            self.type_activity
                .event_metric_keys(by_type)
                .lookup_error(reason);
        }
        #[cfg(not(feature = "metrics"))]
        let _ = reason;
    }

    #[inline]
    fn record_type_mismatch(
        &self,
        by_type: diagnostics::TypeActivityHandle,
        origin: CacheLoadOrigin,
    ) {
        self.cold
            .0
            .activity
            .type_mismatches
            .fetch_add(1, Ordering::Relaxed);
        self.type_activity.record_type_mismatch(by_type);
        self.record_lookup_error(by_type, "type_mismatch", origin);
    }

    fn record_warm_attempt(
        &self,
        by_type: diagnostics::TypeActivityHandle,
        origin: CacheLoadOrigin,
    ) {
        if origin != CacheLoadOrigin::Warm {
            return;
        }
        #[cfg(feature = "metrics")]
        self.type_activity
            .note_event(by_type, self.cache_kind, self.backend_kind);
        self.cold.0.activity.record_warm_attempt(
            self.type_activity.activity(by_type),
            self.type_activity.event_metric_keys(by_type),
        );
    }

    fn record_warm_hit(&self, by_type: diagnostics::TypeActivityHandle, origin: CacheLoadOrigin) {
        if origin == CacheLoadOrigin::Warm {
            self.cold.0.activity.record_warm_hit(
                self.type_activity.activity(by_type),
                self.type_activity.event_metric_keys(by_type),
            );
        }
    }

    fn record_warm_insert(
        &self,
        by_type: diagnostics::TypeActivityHandle,
        origin: CacheLoadOrigin,
        size_bytes: usize,
    ) {
        if origin == CacheLoadOrigin::Warm {
            self.cold.0.activity.record_warm_insert(
                self.type_activity.activity(by_type),
                self.type_activity.event_metric_keys(by_type),
                size_bytes.try_into().unwrap_or(u64::MAX),
            );
        }
    }

    fn record_clear(&self, hits: u64, misses: u64) {
        // Concurrent clears can publish samples in a different order. An older
        // sample must not restore activity excluded by a more recent clear.
        self.cold.0.hits_at_clear.fetch_max(hits, Ordering::Relaxed);
        self.cold
            .0
            .misses_at_clear
            .fetch_max(misses, Ordering::Relaxed);
    }

    fn entry_size<T>(&self, value: &T) -> usize
    where
        T: DeepSizeOf + Send + Sync + 'static,
    {
        if !self.backend.uses_entry_sizes() {
            // The backend drops entries without accounting them, so a
            // deep-size traversal per load would be discarded work.
            return 0;
        }
        let type_id = TypeId::of::<T>();
        let is_registered = self
            .cold
            .0
            .entry_size_accessors
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains_key(&type_id);
        if !is_registered {
            self.cold
                .0
                .entry_size_accessors
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .entry(type_id)
                .or_insert(cache_entry_size_with_context::<T>);
        }
        cache_entry_size(value)
    }
}

// ---------------------------------------------------------------------------
// LanceCache — typed wrapper around dyn CacheBackend
// ---------------------------------------------------------------------------

/// Typed cache wrapper that handles key construction and type safety.
///
/// Internally delegates to a [`CacheBackend`]. The default backend is
/// [`MokaCacheBackend`]; pass a custom backend via [`LanceCache::with_backend`].
#[derive(Clone)]
pub struct LanceCache {
    state: Arc<CacheState>,
    namespace: key::CacheNamespace,
    origin: CacheLoadOrigin,
    owner: Option<CacheEntryOwner>,
    index_file: Option<Arc<IndexFileRegistration>>,
}

impl std::fmt::Debug for LanceCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LanceCache")
            .field("backend", &self.state.backend)
            .finish_non_exhaustive()
    }
}

impl DeepSizeOf for LanceCache {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        let state_ptr = Arc::as_ptr(&self.state) as usize;
        if !context.mark_seen(state_ptr) {
            return 0;
        }

        let accessors = self
            .state
            .cold
            .0
            .entry_size_accessors
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        self.state
            .backend
            .deep_size_of_entries(context, &|entry, context| {
                accessors
                    .get(&entry.as_ref().type_id())
                    .and_then(|size_of_entry| size_of_entry(entry, context))
            })
            .unwrap_or_else(|| self.state.backend.approx_size_bytes())
    }
}

struct NonAdmittingBackends {
    backend: Arc<dyn CacheBackend>,
    parent: Option<Arc<Self>>,
}

impl NonAdmittingBackends {
    fn contains(&self, backend: &Arc<dyn CacheBackend>) -> bool {
        if Arc::ptr_eq(&self.backend, backend) {
            return true;
        }
        let mut parent = self.parent.as_deref();
        while let Some(node) = parent {
            if Arc::ptr_eq(&node.backend, backend) {
                return true;
            }
            parent = node.parent.as_deref();
        }
        false
    }
}

tokio::task_local! {
    static NON_ADMITTING_CACHE: Arc<NonAdmittingBackends>;
}

/// Wraps `future` so it keeps the current task's admission policies
/// ([`LanceCache::without_admission`], scoped prewarm) when spawned elsewhere.
#[doc(hidden)]
pub fn with_current_admission<F: Future>(future: F) -> impl Future<Output = F::Output> {
    let non_admitting = NON_ADMITTING_CACHE.try_with(Arc::clone).ok();
    let prewarm = PREWARM.try_with(Arc::clone).ok();
    async move {
        let future = async move {
            match prewarm {
                Some(prewarm) => PREWARM.scope(prewarm, future).await,
                None => future.await,
            }
        };
        match non_admitting {
            Some(backends) => NON_ADMITTING_CACHE.scope(backends, future).await,
            None => future.await,
        }
    }
}

/// Result of a synchronous in-memory cache probe.
#[derive(Debug)]
pub enum ImmediateCacheLookup<T> {
    /// Entry was found synchronously in memory.
    Hit(Arc<T>),
    /// Backend confirmed synchronously that the entry is absent.
    Miss,
    /// Backend requires an asynchronous lookup (for example Moka or a tiered disk cache).
    Deferred,
}

impl LanceCache {
    /// Reuse existing hits and load misses without admitting new entries to this backend.
    /// The operation must await its cache work in the current task, or carry
    /// this policy into a spawned task with [`with_current_admission`].
    pub async fn without_admission<T>(&self, operation: impl Future<Output = T>) -> T {
        let parent = NON_ADMITTING_CACHE.try_with(Arc::clone).ok();
        let next = Arc::new(NonAdmittingBackends {
            backend: self.state.backend.clone(),
            parent,
        });
        NON_ADMITTING_CACHE.scope(next, operation).await
    }

    /// During scoped prewarm, read dependencies without admitting them to the
    /// index cache. Ordinary readers retain their normal admission behavior.
    #[doc(hidden)]
    pub async fn without_admission_during_prewarm<T>(
        &self,
        operation: impl Future<Output = T>,
    ) -> T {
        if ScopedPrewarm::is_active(&self.state.backend) {
            self.without_admission(operation).await
        } else {
            operation.await
        }
    }

    fn admission_disabled(&self) -> bool {
        NON_ADMITTING_CACHE
            .try_with(|backends| backends.contains(&self.state.backend))
            .unwrap_or(false)
    }

    /// Prepare a typed key for repeated operations in this cache namespace.
    ///
    /// This avoids recomputing its digest on each read without retaining the
    /// cached value. Prepared and original keys address the same entry.
    ///
    /// ```
    /// # use std::{borrow::Cow, sync::Arc};
    /// # use lance_core::cache::{CacheKey, LanceCache};
    /// # struct Page(u32);
    /// # impl CacheKey for Page {
    /// #     type ValueType = Vec<u32>;
    /// #     fn key(&self) -> Cow<'_, str> { self.0.to_string().into() }
    /// #     fn type_name() -> &'static str { "example.Page" }
    /// # }
    /// # async fn example() {
    /// let cache = LanceCache::with_capacity(1024);
    /// let page = cache.prepare_key(Page(7));
    /// cache.insert_with_key(&Page(7), Arc::new(vec![1, 2])).await;
    /// assert_eq!(cache.get_with_key(&page).await.as_deref(), Some(&vec![1, 2]));
    /// # }
    /// ```
    pub fn prepare_key<K: CacheKey>(&self, key: K) -> PreparedCacheKey<K> {
        PreparedCacheKey::new(self.namespace, key)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_backend(Arc::new(MokaCacheBackend::with_capacity(capacity)))
    }

    /// Create a cache backed by a custom [`CacheBackend`].
    pub fn with_backend(backend: Arc<dyn CacheBackend>) -> Self {
        Self::with_backend_and_metrics_kind(backend, CacheMetricsKind::Other)
    }

    /// Create a cache with a bounded logical classification for exported metrics.
    ///
    /// This classification affects only wrapper activity labels. Physical
    /// backend metrics omit it because one backend may be shared by caches with
    /// different logical roles.
    pub fn with_backend_and_metrics_kind(
        backend: Arc<dyn CacheBackend>,
        cache_kind: CacheMetricsKind,
    ) -> Self {
        Self {
            state: Arc::new(CacheState::new(backend, cache_kind)),
            namespace: key::CacheNamespace::root(),
            origin: CacheLoadOrigin::Demand,
            owner: None,
            index_file: None,
        }
    }

    pub fn no_cache() -> Self {
        Self::with_backend(Arc::new(MokaCacheBackend::no_cache()))
    }

    /// Return the canonical namespace used to build keys for this handle.
    /// Independent backends can use the same namespace.
    #[doc(hidden)]
    pub fn namespace(&self) -> CacheNamespace {
        self.namespace
    }

    /// Return whether `self` matches `parent.with_key_prefix(prefix)` in cache
    /// state and handle metadata without allocating a child handle.
    pub fn matches_child_handle(&self, parent: &Self, prefix: &str) -> bool {
        Arc::ptr_eq(&self.state, &parent.state)
            && self.namespace == parent.namespace.child(prefix)
            && self.origin == parent.origin
            && self.owner == parent.owner
            && match (&self.index_file, &parent.index_file) {
                (None, None) => true,
                (Some(left), Some(right)) => Arc::ptr_eq(left, right),
                _ => false,
            }
    }

    /// Derive a child namespace for all keys in the returned cache handle.
    ///
    /// Each call adds one framed hierarchy segment. Consequently,
    /// `cache.with_key_prefix("a").with_key_prefix("b")` is deliberately
    /// distinct from `cache.with_key_prefix("a/b")`.
    pub fn with_key_prefix(&self, prefix: &str) -> Self {
        Self {
            state: self.state.clone(),
            namespace: self.namespace.child(prefix),
            origin: self.origin,
            owner: self.owner,
            index_file: self.index_file.clone(),
        }
    }

    /// Return a handle that attributes its cache operations to `origin`.
    ///
    /// The returned handle shares keys, entries, and diagnostics with `self`.
    /// The origin is carried by the handle so it remains correct across async
    /// task boundaries without thread-local state.
    ///
    /// ```
    /// use lance_core::cache::{CacheLoadOrigin, LanceCache};
    /// let cache = LanceCache::with_capacity(1024);
    /// let warm = cache.with_load_origin(CacheLoadOrigin::Warm);
    /// assert_eq!(warm.diagnostics().activity.warm.attempts, 0);
    /// ```
    pub fn with_load_origin(&self, origin: CacheLoadOrigin) -> Self {
        Self {
            state: self.state.clone(),
            namespace: self.namespace,
            origin,
            owner: self.owner,
            index_file: self.index_file.clone(),
        }
    }

    /// Tag future admissions in this namespace with the index segment owner.
    pub fn with_index_owner(&self, owner: CacheEntryOwner) -> Self {
        Self {
            owner: Some(owner),
            ..self.clone()
        }
    }

    /// Tag admissions for one physical index file without changing the cache
    /// namespace. A shallow-clone reference passes no owner, protecting its
    /// file's resident entries when the clone opens it in the same cache.
    #[doc(hidden)]
    pub fn with_index_file_owner(
        mut self,
        store_prefix: &str,
        file_path: &str,
        owner: Option<CacheEntryOwner>,
    ) -> Self {
        let key = self
            .with_key_prefix(store_prefix)
            .with_key_prefix(file_path)
            .index_collection("physical-index-file");
        self.index_file = self
            .state
            .backend
            .register_index_file(key, owner.map(|owner| owner.collection));
        self.owner = owner.filter(|_| self.index_file.is_some());
        self
    }

    /// Derive an opaque identity for a logical index in this namespace.
    pub fn index_collection(&self, index_name: &str) -> InternalCacheKey {
        KeyBuilder::new(
            self.namespace.child(index_name),
            "IndexCacheCollection",
            CacheKeySchema::new("lance.index.cache-collection", 1),
        )
        .finish()
    }

    /// Whether this cache supports limiting eviction during explicit prewarm.
    pub fn supports_scoped_prewarm(&self) -> bool {
        self.state.backend.supports_scoped_prewarm()
    }

    /// Apply a scoped admission policy to a prewarm future and verify its
    /// observed entries before returning. The prewarm must await its loaders
    /// within this future so they run under the same admission policy.
    pub async fn with_scoped_prewarm<T>(
        &self,
        policy: CachePrewarmPolicy,
        warm: impl Future<Output = Result<T>>,
    ) -> Result<T> {
        let scope = Arc::new(ScopedPrewarm::new(self.state.backend.clone(), policy));
        let result = PREWARM.scope(scope.clone(), warm).await;
        scope.check_error()?;
        let result = result?;
        scope.verify().await?;
        Ok(result)
    }

    fn operation_context(&self, type_name: &'static str) -> CacheOperationContext {
        let mut context = CacheOperationContext::new(type_name, self.origin);
        context.owner = self.owner;
        context.index_file = self.index_file.as_ref().map(|file| file.key);
        context
    }

    async fn insert_entry(
        &self,
        key: &InternalCacheKey,
        value: CacheEntry,
        size: usize,
        codec: Option<CacheCodec>,
        type_name: &'static str,
        holder_probe: Option<EntryProbe>,
    ) -> bool {
        if self.admission_disabled() {
            return false;
        }
        let mut context = self.operation_context(type_name);
        if let Some(holder_probe) = holder_probe {
            context = context.with_holder_probe(holder_probe);
        }
        if let Some(scope) = ScopedPrewarm::current(&self.state.backend) {
            if scope.check_error().is_err() {
                return false;
            }
            match self
                .state
                .backend
                .admit_prewarm(key, value, size, codec, context, &scope.policy)
                .await
            {
                Ok(_) => scope.record_resident(*key),
                Err(error) => {
                    scope.record_error(error);
                    return false;
                }
            }
        } else {
            self.state
                .backend
                .insert_with_context(key, value, size, codec, context)
                .await;
        }
        true
    }

    fn source_loader<'a>(
        &'a self,
        key: InternalCacheKey,
        loader: impl Future<Output = Result<(CacheEntry, usize)>> + Send + 'a,
        context: CacheOperationContext,
    ) -> CacheLoader<'a> {
        // Erase the typed loader before the caller awaits cache lookup. The
        // hook and the second box are needed only if this loader runs.
        Box::pin(async move {
            self.state
                .backend
                .load_with_context(&key, Box::pin(loader), context)
                .await
        })
    }

    fn try_get_immediate_hit(
        &self,
        key: &InternalCacheKey,
        codec: Option<CacheCodec>,
    ) -> Option<CacheEntry> {
        if self.admission_disabled() || ScopedPrewarm::is_active(&self.state.backend) {
            return None;
        }
        match self.state.backend.get_immediate(key, codec) {
            ImmediateCacheRead::Ready(Some(entry)) => Some(entry),
            ImmediateCacheRead::Ready(None) | ImmediateCacheRead::Deferred => None,
        }
    }

    async fn load_entry(
        &self,
        key: &InternalCacheKey,
        load: CacheLoader<'_>,
        codec: Option<CacheCodec>,
        context: CacheOperationContext,
    ) -> Result<(CacheEntry, CacheLoadOutcome)> {
        if self.admission_disabled() {
            let deferred = match self.state.backend.get_resident_immediate(key) {
                ImmediateCacheRead::Ready(Some(value)) => {
                    return Ok((value, CacheLoadOutcome::ResidentHit));
                }
                ImmediateCacheRead::Ready(None) => false,
                ImmediateCacheRead::Deferred => true,
            };
            if deferred && let Some(value) = self.state.backend.get_resident(key).await {
                return Ok((value, CacheLoadOutcome::ResidentHit));
            }
            return load
                .await
                .map(|(value, _)| (value, CacheLoadOutcome::Loaded));
        }
        if let Some(scope) = ScopedPrewarm::current(&self.state.backend) {
            scope.check_error()?;
            let deferred = match self.state.backend.get_resident_immediate(key) {
                ImmediateCacheRead::Ready(Some(value)) => {
                    scope.record_resident(*key);
                    return Ok((value, CacheLoadOutcome::ResidentHit));
                }
                ImmediateCacheRead::Ready(None) => false,
                ImmediateCacheRead::Deferred => true,
            };
            if deferred && let Some(value) = self.state.backend.get_resident(key).await {
                scope.record_resident(*key);
                return Ok((value, CacheLoadOutcome::ResidentHit));
            }
            let (value, size) = load.await?;
            let value = self
                .state
                .backend
                .admit_prewarm(key, value, size, codec, context, &scope.policy)
                .await?;
            scope.record_resident(*key);
            Ok((value, CacheLoadOutcome::Loaded))
        } else {
            self.state
                .backend
                .get_or_insert_with_context_outcome(key, load, codec, context)
                .await
        }
    }

    fn record_prewarm_hit(&self, key: InternalCacheKey, resident: bool) {
        if resident
            && let Some(scope) = ScopedPrewarm::current(&self.state.backend)
            && !self.admission_disabled()
        {
            scope.record_resident(key);
        }
    }

    pub async fn size(&self) -> usize {
        self.state.backend.num_entries().await
    }

    pub fn approx_size(&self) -> usize {
        self.state.backend.approx_num_entries()
    }

    pub async fn size_bytes(&self) -> usize {
        self.state.backend.size_bytes().await
    }

    /// Weighted capacity in bytes, if the backend reports one.
    pub fn capacity_bytes(&self) -> Option<usize> {
        self.state.backend.capacity_bytes()
    }

    /// Change the backend's weighted capacity, evicting entries as needed.
    ///
    /// Backends that cannot resize after construction return an error.
    pub fn set_capacity(&self, capacity: usize) -> Result<()> {
        self.state.backend.set_capacity(capacity)
    }

    /// Largest admissible RAM entry, if reported by the backend. An admitted
    /// entry remains subject to ordinary cache eviction.
    ///
    /// ```
    /// use lance_core::cache::LanceCache;
    /// let cache = LanceCache::with_capacity(1024);
    /// assert_eq!(cache.max_entry_bytes(), Some(1024));
    /// ```
    pub fn max_entry_bytes(&self) -> Option<u64> {
        self.state.backend.max_entry_bytes()
    }

    // -- Stats / clear --------------------------------------------------------

    pub async fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self
                .state
                .total_hits()
                .saturating_sub(self.state.cold.0.hits_at_clear.load(Ordering::Relaxed)),
            misses: self
                .state
                .total_misses()
                .saturating_sub(self.state.cold.0.misses_at_clear.load(Ordering::Relaxed)),
            num_entries: self.state.backend.num_entries().await,
            size_bytes: self.state.backend.size_bytes().await,
        }
    }

    pub async fn clear(&self) {
        self.state.backend.clear().await;
        self.state.cold.0.clear_epoch.fetch_add(1, Ordering::AcqRel);
        // Reset the legacy view using watermarks so hot lookups still need
        // only one atomic increment for both lifetime and resettable stats.
        self.state
            .record_clear(self.state.total_hits(), self.state.total_misses());
    }

    /// Monotonic epoch incremented each time [`clear`](Self::clear) is called
    /// on this wrapper (or any of its clones / child namespaces).
    pub fn wrapper_clear_epoch(&self) -> u64 {
        self.state.cold.0.clear_epoch.load(Ordering::Acquire)
    }

    /// Underlying backend clear epoch, if the backend tracks clears across
    /// distinct wrappers sharing the same backend.
    pub fn backend_clear_epoch(&self) -> Option<u64> {
        self.state.backend.clear_epoch()
    }

    /// Combined `(wrapper_clear_epoch, backend_clear_epoch)` snapshot.
    pub fn clear_epoch(&self) -> (u64, Option<u64>) {
        (self.wrapper_clear_epoch(), self.backend_clear_epoch())
    }

    /// Cheap lifetime diagnostics, shared with clones and child namespaces.
    /// No entry traversal, maintenance, or installed recorder is required.
    /// See [`CacheDiagnostics`] for byte accounting and absence semantics.
    pub fn diagnostics(&self) -> CacheDiagnostics {
        CacheDiagnostics::new(self.activity_snapshot(), self.state.backend.diagnostics())
    }

    /// Collect diagnostics with optionally refreshed backend accounting.
    ///
    /// ```
    /// # async fn example() {
    /// use lance_core::cache::{CacheSnapshotMode, LanceCache};
    /// let cache = LanceCache::with_capacity(1024);
    /// let snapshot = cache.diagnostics_with_mode(CacheSnapshotMode::Refreshed).await;
    /// assert_eq!(snapshot.backend.size_bytes, Some(0));
    /// # }
    /// ```
    pub async fn diagnostics_with_mode(&self, mode: CacheSnapshotMode) -> CacheDiagnostics {
        let backend = self.state.backend.diagnostics_with_mode(mode).await;
        CacheDiagnostics::new(self.activity_snapshot(), backend)
    }

    /// Scan backend records and collect explicit per-type diagnostics.
    ///
    /// Activity remains bounded and constant-cost to update. Occupancy requires
    /// an entry scan and is approximate under concurrent mutation. Custom
    /// backends report occupancy as unavailable unless they override the
    /// context-aware diagnostic method.
    ///
    /// ```
    /// # async fn example() {
    /// use lance_core::cache::{CacheSnapshotMode, LanceCache};
    /// let cache = LanceCache::with_capacity(1024);
    /// let snapshot = cache
    ///     .diagnostics_by_type(CacheSnapshotMode::Approximate)
    ///     .await;
    /// assert!(snapshot.by_type.is_some());
    /// # }
    /// ```
    pub async fn diagnostics_by_type(&self, mode: CacheSnapshotMode) -> CacheDiagnostics {
        let (backend, occupancy) = self.state.backend.diagnostics_with_types(mode).await;
        let aggregate = self.activity_snapshot();
        let (activity, type_label_overflow_events) = self.state.type_activity.snapshot();
        CacheDiagnostics::with_by_type(
            aggregate,
            backend,
            CacheByTypeDiagnostics {
                activity,
                occupancy,
                type_label_overflow_events,
            },
        )
    }

    fn activity_snapshot(&self) -> CacheActivity {
        self.state.cold.0.activity.snapshot(
            self.state.total_native_hits(),
            self.state.total_native_misses(),
        )
    }

    // -- CacheKey-based methods -----------------------------------------------

    pub async fn insert_with_key<K>(&self, cache_key: &K, metadata: Arc<K::ValueType>)
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        let by_type = if self.origin == CacheLoadOrigin::Warm {
            let by_type = self.state.type_activity.get(K::stable_type_id());
            self.state.record_warm_attempt(by_type, self.origin);
            Some(by_type)
        } else {
            None
        };
        let size = self.state.entry_size(metadata.as_ref());
        let key = self.sized_key(cache_key);
        if !self
            .insert_entry(
                &key,
                metadata,
                size,
                cache_key.codec_for_key(),
                K::stable_type_id(),
                None,
            )
            .await
        {
            return;
        }
        if let Some(by_type) = by_type {
            self.state.record_warm_insert(by_type, self.origin, size);
        }
    }

    /// Read a resident entry without loading its disk copy.
    pub async fn get_resident_with_key<K>(&self, cache_key: &K) -> Option<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        let by_type = self.state.type_activity.get(K::stable_type_id());
        self.state.record_warm_attempt(by_type, self.origin);
        let key = self.sized_key(cache_key);
        if let ImmediateCacheRead::Ready(entry) = self.state.backend.get_resident_immediate(&key) {
            self.record_prewarm_hit(key, entry.is_some());
            return self.lookup_result(entry, by_type, K::stable_type_id(), false);
        }
        let entry = self.state.backend.get_resident(&key).await;
        self.record_prewarm_hit(key, entry.is_some());
        self.lookup_result(entry, by_type, K::stable_type_id(), false)
    }

    /// Report whether an entry is resident without counting as an access.
    pub async fn peek_resident_with_key<K: CacheKey>(&self, cache_key: &K) -> bool {
        let key = self.sized_key(cache_key);
        let resident = self.state.backend.peek_resident(&key).await;
        self.record_prewarm_hit(key, resident);
        resident
    }

    /// Predict which tier would serve a read of the entry, without reading it
    /// or counting as an access; see [`CacheBackend::peek_tier`].
    pub async fn peek_tier_with_key<K: CacheKey>(&self, cache_key: &K) -> CacheTier {
        let key = self.sized_key(cache_key);
        self.state.backend.peek_tier(&key).await
    }

    /// Whether lower layered planes gate RAM admission on a resident sign plane.
    pub fn plane_admission_gated(&self) -> bool {
        self.state.backend.plane_admission_gated()
    }

    /// Whether every serving tier supports reads without RAM promotion.
    ///
    /// ```
    /// use lance_core::cache::LanceCache;
    /// let cache = LanceCache::with_capacity(1024);
    /// let _supports_all_tiers = cache.supports_non_promoting_reads();
    /// ```
    pub fn supports_non_promoting_reads(&self) -> bool {
        self.state.backend.supports_non_promoting_reads()
    }

    /// Read memory or persistent storage without promoting a persistent hit.
    pub async fn get_without_promotion_with_key<K>(
        &self,
        cache_key: &K,
    ) -> Option<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        let by_type = self.state.type_activity.get(K::stable_type_id());
        self.state.record_warm_attempt(by_type, self.origin);
        let key = self.sized_key(cache_key);
        let entry = self
            .state
            .backend
            .get_without_promotion(&key, cache_key.codec_for_key())
            .await;
        self.lookup_result(entry, by_type, K::stable_type_id(), false)
    }

    /// Read selected rows from a persistent entry without memory admission.
    pub async fn get_rows_with_key<K>(
        &self,
        cache_key: &K,
        rows: &[u32],
    ) -> Option<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        let by_type = self.state.type_activity.get(K::stable_type_id());
        self.state.record_warm_attempt(by_type, self.origin);
        let entry = self
            .state
            .backend
            .get_rows(&self.sized_key(cache_key), rows, cache_key.codec_for_key())
            .await;
        self.lookup_result(entry, by_type, K::stable_type_id(), false)
    }

    /// Synchronous fast-path lookup for an in-memory cache hit.
    ///
    /// Returns `Some(value)` only when the backend resolves the entry immediately
    /// without async I/O. Returns `None` on a miss or when the backend requires an
    /// async lookup, without recording miss metrics so callers can fall through to
    /// the async load path.
    pub fn try_get_immediate_with_key<K>(&self, cache_key: &K) -> Option<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        match self.probe_immediate_with_key_inner(cache_key, false) {
            ImmediateCacheLookup::Hit(value) => Some(value),
            ImmediateCacheLookup::Miss | ImmediateCacheLookup::Deferred => None,
        }
    }

    /// Synchronous cache probe that distinguishes a confirmed in-memory miss
    /// from an async-only backend ([`ImmediateCacheLookup::Deferred`]).
    ///
    /// Records miss telemetry on confirmed synchronous misses so callers that
    /// bypass `get_with_key` on `Miss` preserve cache hit/miss accounting.
    pub fn probe_immediate_with_key<K>(&self, cache_key: &K) -> ImmediateCacheLookup<K::ValueType>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        self.probe_immediate_with_key_inner(cache_key, true)
    }

    fn probe_immediate_with_key_inner<K>(
        &self,
        cache_key: &K,
        record_miss: bool,
    ) -> ImmediateCacheLookup<K::ValueType>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        let key = self.sized_key(cache_key);
        let codec = cache_key.codec_for_key();
        match self.state.backend.get_immediate(&key, codec) {
            ImmediateCacheRead::Ready(Some(entry)) => {
                let by_type = self.state.type_activity.get(K::stable_type_id());
                self.state.record_warm_attempt(by_type, self.origin);
                self.record_prewarm_hit(key, true);
                match self.lookup_result(Some(entry), by_type, K::stable_type_id(), true) {
                    Some(value) => ImmediateCacheLookup::Hit(value),
                    None => ImmediateCacheLookup::Miss,
                }
            }
            ImmediateCacheRead::Ready(None) => {
                if record_miss {
                    let by_type = self.state.type_activity.get(K::stable_type_id());
                    self.state.record_warm_attempt(by_type, self.origin);
                    self.record_prewarm_hit(key, false);
                    let _ = self.lookup_result::<K::ValueType>(
                        None,
                        by_type,
                        K::stable_type_id(),
                        true,
                    );
                }
                ImmediateCacheLookup::Miss
            }
            ImmediateCacheRead::Deferred => ImmediateCacheLookup::Deferred,
        }
    }

    pub async fn get_with_key<K>(&self, cache_key: &K) -> Option<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        let by_type = self.state.type_activity.get(K::stable_type_id());
        self.state.record_warm_attempt(by_type, self.origin);
        let entry = self.read_entry(cache_key).await;
        self.lookup_result(entry, by_type, K::stable_type_id(), true)
    }

    /// Return a cached value without recording a miss for an absent key.
    ///
    /// Check here before reserving resources for a load. This reads the entry
    /// even when the backend provides no residency hints. On absence, a later
    /// [`Self::get_or_insert_with_key`] records the outcome of its own lookup.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_core::Result;
    /// # use lance_core::cache::{CacheKey, LanceCache};
    /// # use lance_core::deepsize::DeepSizeOf;
    /// # async fn get<K>(cache: &LanceCache, key: K, value: K::ValueType) -> Result<Arc<K::ValueType>>
    /// # where
    /// #     K: CacheKey,
    /// #     K::ValueType: DeepSizeOf + Send + Sync + 'static,
    /// # {
    /// if let Some(entry) = cache.get_if_present_with_key(&key).await {
    ///     return Ok(entry);
    /// }
    /// // Reserve memory for the load here.
    /// cache.get_or_insert_with_key(key, || async { Ok(value) }).await
    /// # }
    /// ```
    pub async fn get_if_present_with_key<K>(&self, cache_key: &K) -> Option<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        let entry = self.read_entry(cache_key).await?;
        let by_type = self.state.type_activity.get(K::stable_type_id());
        self.state.record_warm_attempt(by_type, self.origin);
        self.lookup_result(Some(entry), by_type, K::stable_type_id(), true)
    }

    async fn read_entry<K: CacheKey>(&self, cache_key: &K) -> Option<CacheEntry> {
        let key = self.sized_key(cache_key);
        let codec = cache_key.codec_for_key();
        let context = CacheOperationContext::new(K::stable_type_id(), self.origin);
        let entry = match self.state.backend.get_immediate(&key, codec) {
            ImmediateCacheRead::Ready(entry) => entry,
            ImmediateCacheRead::Deferred => {
                self.state
                    .backend
                    .get_with_context(&key, codec, context)
                    .await
            }
        };
        self.record_prewarm_hit(key, entry.is_some());
        entry
    }

    fn lookup_result<T: Send + Sync + 'static>(
        &self,
        entry: Option<CacheEntry>,
        by_type: diagnostics::TypeActivityHandle,
        type_name: &'static str,
        count_legacy: bool,
    ) -> Option<Arc<T>> {
        let Some(entry) = entry else {
            if count_legacy {
                self.state.record_miss(by_type);
            } else {
                self.state.record_native_miss(by_type);
            }
            return None;
        };
        match entry.downcast::<T>() {
            Ok(value) => {
                if count_legacy {
                    self.state.record_hit(by_type);
                } else {
                    self.state.record_native_hit(by_type);
                }
                self.state.record_warm_hit(by_type, self.origin);
                Some(value)
            }
            Err(_) => {
                // Type mismatch: the backend returned a different concrete
                // type than expected (e.g. a disk cache may store
                // intermediate state). Treat as a miss.
                log::warn!(
                    "cache backend returned a value with the wrong concrete type for key type {:?}",
                    type_name
                );
                if count_legacy {
                    self.state.record_miss(by_type);
                } else {
                    self.state.record_native_miss(by_type);
                }
                self.state.record_type_mismatch(by_type, self.origin);
                None
            }
        }
    }

    pub async fn get_or_insert_with_key<K, F, Fut>(
        &self,
        cache_key: K,
        loader: F,
    ) -> Result<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
        F: FnOnce() -> Fut + Send,
        Fut: Future<Output = Result<K::ValueType>> + Send,
    {
        self.get_or_insert_with_key_outcome(cache_key, loader)
            .await
            .map(|(value, _)| value)
    }

    /// Get or load an entry with an advisory estimate for the source loader.
    ///
    /// Pass `None` if the estimate is unavailable. Backends that weigh entries
    /// for admission receive the measured weight separately. Hits and coalesced
    /// callers skip the source loader and its accounting hook.
    pub async fn get_or_insert_with_key_and_size<K, F, Fut>(
        &self,
        cache_key: K,
        expected_size_bytes: Option<usize>,
        loader: F,
    ) -> Result<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
        F: FnOnce() -> Fut + Send,
        Fut: Future<Output = Result<K::ValueType>> + Send,
    {
        let by_type = self.state.type_activity.get(K::stable_type_id());
        self.state.record_warm_attempt(by_type, self.origin);
        let key = self.sized_key(&cache_key);
        let codec = cache_key.codec_for_key();
        drop(cache_key);
        if let Some(entry) = self.try_get_immediate_hit(&key, codec) {
            return self
                .finish_sized_lookup::<K>(Ok((entry, CacheLoadOutcome::ResidentHit)), by_type)
                .map(|(value, _)| value);
        }
        let result = {
            let mut context = self.operation_context(K::stable_type_id());
            context.expected_size_bytes = expected_size_bytes;
            let load = self.source_loader(key, self.load_sized_value(by_type, loader), context);
            self.load_entry(&key, load, codec, context)
        }
        .await;
        self.finish_sized_lookup::<K>(result, by_type)
            .map(|(value, _)| value)
    }

    /// Run a source loader through the backend's accounting hook without
    /// looking up or admitting a cache entry.
    ///
    /// Use this when another object owns the loaded value, for example a
    /// dictionary held by its index. The caller owns the returned value and
    /// any deduplication. `None` means unknown, and `Some(0)` is a known zero
    /// estimate. The hook covers the load phase. Accounting for the value
    /// after this call belongs to its owner.
    ///
    /// ```
    /// # use std::borrow::Cow;
    /// # use lance_core::cache::{CacheKey, LanceCache};
    /// # struct Dictionary;
    /// # impl CacheKey for Dictionary {
    /// #     type ValueType = Vec<u8>;
    /// #     fn key(&self) -> Cow<'_, str> { Cow::Borrowed("tokens") }
    /// #     fn type_name() -> &'static str { "example.Dictionary" }
    /// # }
    /// # async fn example() -> lance_core::Result<()> {
    /// let cache = LanceCache::with_capacity(1024);
    /// let dictionary = cache
    ///     .load_without_admission_with_key(Dictionary, Some(3), || async { Ok(vec![1, 2, 3]) })
    ///     .await?;
    /// assert_eq!(&*dictionary, &[1, 2, 3]);
    /// assert_eq!(cache.size().await, 0);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn load_without_admission_with_key<K, F, Fut>(
        &self,
        cache_key: K,
        expected_size_bytes: Option<usize>,
        loader: F,
    ) -> Result<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
        F: FnOnce() -> Fut + Send,
        Fut: Future<Output = Result<K::ValueType>> + Send,
    {
        let by_type = self.state.type_activity.get(K::stable_type_id());
        self.state.record_warm_attempt(by_type, self.origin);
        let key = self.sized_key(&cache_key);
        let mut context = self.operation_context(K::stable_type_id());
        context.expected_size_bytes = expected_size_bytes;
        let (entry, _) = self
            .state
            .backend
            .load_with_context(
                &key,
                Box::pin(self.load_sized_value(by_type, loader)),
                context,
            )
            .await?;
        entry.downcast::<K::ValueType>().map_err(|_| {
            self.state.record_type_mismatch(by_type, self.origin);
            Error::io(format!(
                "cache backend returned a value with the wrong concrete type for key type {:?}",
                K::stable_type_id()
            ))
        })
    }

    /// Get or load an entry and report how the backend obtained its value.
    ///
    /// Built-in backends report every distinction their synchronization
    /// primitive can prove. Moka reports [`CacheLoadOutcome::LoaderSkippedUnknown`]
    /// when its loader was skipped, because the public Moka API cannot distinguish
    /// a resident hit from a shared concurrent load. Custom backends retain source
    /// compatibility and may report the same outcome.
    pub async fn get_or_insert_with_key_outcome<K, F, Fut>(
        &self,
        cache_key: K,
        loader: F,
    ) -> Result<(Arc<K::ValueType>, CacheLoadOutcome)>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
        F: FnOnce() -> Fut + Send,
        Fut: Future<Output = Result<K::ValueType>> + Send,
    {
        let by_type = self.state.type_activity.get(K::stable_type_id());
        self.state.record_warm_attempt(by_type, self.origin);
        let key = self.sized_key(&cache_key);
        let codec = cache_key.codec_for_key();
        drop(cache_key);
        if let Some(entry) = self.try_get_immediate_hit(&key, codec) {
            return self
                .finish_sized_lookup::<K>(Ok((entry, CacheLoadOutcome::ResidentHit)), by_type);
        }
        let result = {
            let context = self.operation_context(K::stable_type_id());
            let load = self.source_loader(key, self.load_sized_value(by_type, loader), context);
            self.load_entry(&key, load, codec, context)
        }
        .await;
        self.finish_sized_lookup::<K>(result, by_type)
    }

    fn finish_sized_lookup<K>(
        &self,
        result: Result<(CacheEntry, CacheLoadOutcome)>,
        by_type: diagnostics::TypeActivityHandle,
    ) -> Result<(Arc<K::ValueType>, CacheLoadOutcome)>
    where
        K: CacheKey,
        K::ValueType: Send + Sync + 'static,
    {
        let (entry, outcome) = result.inspect_err(|_| {
            self.state.record_lookup_error(by_type, "load", self.origin);
        })?;
        let entry = entry.downcast::<K::ValueType>().map_err(|_| {
            self.state.record_miss(by_type);
            self.state.record_type_mismatch(by_type, self.origin);
            Error::io(format!(
                "cache backend returned a value with the wrong concrete type for key type {:?}",
                K::stable_type_id()
            ))
        })?;
        if outcome.was_loader_skipped() {
            self.state.record_hit(by_type);
            self.state.record_warm_hit(by_type, self.origin);
        } else {
            self.state.record_miss(by_type);
        }
        Ok((entry, outcome))
    }

    async fn load_sized_value<T, F, Fut>(
        &self,
        by_type: diagnostics::TypeActivityHandle,
        loader: F,
    ) -> Result<(CacheEntry, usize)>
    where
        T: DeepSizeOf + Send + Sync + 'static,
        F: FnOnce() -> Fut + Send,
        Fut: Future<Output = Result<T>> + Send,
    {
        let state = &self.state;
        let origin = self.origin;
        #[cfg(feature = "metrics")]
        state
            .type_activity
            .note_event(by_type, state.cache_kind, state.backend_kind);
        let guard = state.cold.0.activity.start_load(
            state.type_activity.activity(by_type),
            state.type_activity.event_metric_keys(by_type),
            origin,
        );
        let result = loader().await;
        guard.finish(result.is_ok());
        let value = Arc::new(result?);
        let size = state.entry_size(value.as_ref());
        if origin == CacheLoadOrigin::Warm {
            state.cold.0.activity.record_warm_load_bytes(
                state.type_activity.activity(by_type),
                state.type_activity.event_metric_keys(by_type),
                size.try_into().unwrap_or(u64::MAX),
            );
        }
        Ok((value as CacheEntry, size))
    }

    /// Same as [`get_or_insert_with_key`](Self::get_or_insert_with_key), but
    /// also returns a boolean indicating whether the loader was skipped for
    /// this call.
    ///
    /// - `true` means this call did **not** execute the loader. That covers
    ///   both a true cache hit on an already-populated entry and a coalesced
    ///   concurrent load where an in-flight loader started by a different
    ///   caller produced the value.
    /// - `false` means the loader ran on this call (a real cache miss).
    ///
    /// Callers that need to distinguish resident hits from shared loads should
    /// use [`get_or_insert_with_key_outcome`](Self::get_or_insert_with_key_outcome).
    /// Prefer this method over rolling a caller-side `Arc<AtomicBool>` when only
    /// the legacy loader-skipped bit is needed.
    pub async fn get_or_insert_with_key_hit<K, F, Fut>(
        &self,
        cache_key: K,
        loader: F,
    ) -> Result<(Arc<K::ValueType>, bool)>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
        F: FnOnce() -> Fut + Send,
        Fut: Future<Output = Result<K::ValueType>> + Send,
    {
        self.get_or_insert_with_key_outcome(cache_key, loader)
            .await
            .map(|(entry, outcome)| (entry, outcome.was_loader_skipped()))
    }

    pub async fn insert_unsized_with_key<K>(&self, cache_key: &K, metadata: Arc<K::ValueType>)
    where
        K: UnsizedCacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        let by_type = if self.origin == CacheLoadOrigin::Warm {
            let by_type = self.state.type_activity.get(K::stable_type_id());
            self.state.record_warm_attempt(by_type, self.origin);
            Some(by_type)
        } else {
            None
        };
        let metadata = Arc::new(metadata);
        let size = self.state.entry_size(metadata.as_ref());
        let key = self.unsized_key(cache_key);
        if !self
            .insert_entry(
                &key,
                metadata,
                size,
                None,
                K::stable_type_id(),
                Some(unsized_holder_probe::<K::ValueType>),
            )
            .await
        {
            return;
        }
        if let Some(by_type) = by_type {
            self.state.record_warm_insert(by_type, self.origin, size);
        }
    }

    pub async fn get_or_insert_unsized_with_key<K, F, Fut>(
        &self,
        cache_key: K,
        loader: F,
    ) -> Result<Arc<K::ValueType>>
    where
        K: UnsizedCacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
        F: FnOnce() -> Fut + Send,
        Fut: Future<Output = Result<Arc<K::ValueType>>> + Send,
    {
        self.get_or_insert_unsized_with_key_outcome(cache_key, loader)
            .await
            .map(|(value, _)| value)
    }

    /// Get or load an unsized entry and report how the backend obtained it.
    pub async fn get_or_insert_unsized_with_key_outcome<K, F, Fut>(
        &self,
        cache_key: K,
        loader: F,
    ) -> Result<(Arc<K::ValueType>, CacheLoadOutcome)>
    where
        K: UnsizedCacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
        F: FnOnce() -> Fut + Send,
        Fut: Future<Output = Result<Arc<K::ValueType>>> + Send,
    {
        let by_type = self.state.type_activity.get(K::stable_type_id());
        self.state.record_warm_attempt(by_type, self.origin);
        let key = self.unsized_key(&cache_key);
        drop(cache_key);
        if let Some(entry) = self.try_get_immediate_hit(&key, None) {
            return self
                .finish_unsized_lookup::<K>(Ok((entry, CacheLoadOutcome::ResidentHit)), by_type);
        }
        let result = {
            let state = &self.state;
            let origin = self.origin;
            let typed_loader = async move {
                #[cfg(feature = "metrics")]
                state
                    .type_activity
                    .note_event(by_type, state.cache_kind, state.backend_kind);
                let guard = state.cold.0.activity.start_load(
                    state.type_activity.activity(by_type),
                    state.type_activity.event_metric_keys(by_type),
                    origin,
                );
                let result = loader().await;
                guard.finish(result.is_ok());
                let value = result?;
                let size = state.entry_size(&value);
                if origin == CacheLoadOrigin::Warm {
                    state.cold.0.activity.record_warm_load_bytes(
                        state.type_activity.activity(by_type),
                        state.type_activity.event_metric_keys(by_type),
                        size.try_into().unwrap_or(u64::MAX),
                    );
                }
                Ok((Arc::new(value) as CacheEntry, size))
            };

            let context = self
                .operation_context(K::stable_type_id())
                .with_holder_probe(unsized_holder_probe::<K::ValueType>);
            let load = self.source_loader(key, typed_loader, context);
            self.load_entry(&key, load, None, context)
        }
        .await;
        self.finish_unsized_lookup::<K>(result, by_type)
    }

    fn finish_unsized_lookup<K>(
        &self,
        result: Result<(CacheEntry, CacheLoadOutcome)>,
        by_type: diagnostics::TypeActivityHandle,
    ) -> Result<(Arc<K::ValueType>, CacheLoadOutcome)>
    where
        K: UnsizedCacheKey,
        K::ValueType: Send + Sync + 'static,
    {
        let (entry, outcome) = result.inspect_err(|_| {
            self.state.record_lookup_error(by_type, "load", self.origin);
        })?;
        let entry = entry.downcast::<Arc<K::ValueType>>().map_err(|_| {
            self.state.record_miss(by_type);
            self.state.record_type_mismatch(by_type, self.origin);
            Error::io(format!(
                "cache backend returned a value with the wrong concrete type for unsized key type {:?}",
                K::stable_type_id()
            ))
        })?;
        if outcome.was_loader_skipped() {
            self.state.record_hit(by_type);
            self.state.record_warm_hit(by_type, self.origin);
        } else {
            self.state.record_miss(by_type);
        }
        Ok((entry.as_ref().clone(), outcome))
    }

    fn finish_unsized_get<K>(
        &self,
        key: InternalCacheKey,
        entry: Option<CacheEntry>,
        by_type: diagnostics::TypeActivityHandle,
    ) -> Option<Arc<K::ValueType>>
    where
        K: UnsizedCacheKey,
        K::ValueType: Send + Sync + 'static,
    {
        let Some(entry) = entry else {
            self.state.record_miss(by_type);
            return None;
        };
        self.record_prewarm_hit(key, true);
        match entry.downcast::<Arc<K::ValueType>>() {
            Ok(value) => {
                self.state.record_hit(by_type);
                self.state.record_warm_hit(by_type, self.origin);
                Some(value.as_ref().clone())
            }
            Err(_) => {
                // Type mismatch: the backend returned a different concrete
                // type than expected (e.g. a disk cache may store
                // intermediate state). Treat as a miss.
                log::warn!(
                    "cache backend returned a value with the wrong concrete type for unsized key type {:?}",
                    K::stable_type_id()
                );
                self.state.record_miss(by_type);
                self.state.record_type_mismatch(by_type, self.origin);
                None
            }
        }
    }

    pub async fn get_unsized_with_key<K>(&self, cache_key: &K) -> Option<Arc<K::ValueType>>
    where
        K: UnsizedCacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        let by_type = self.state.type_activity.get(K::stable_type_id());
        self.state.record_warm_attempt(by_type, self.origin);
        let key = self.unsized_key(cache_key);
        if let ImmediateCacheRead::Ready(entry) = self.state.backend.get_immediate(&key, None) {
            return self.finish_unsized_get::<K>(key, entry, by_type);
        }
        let entry = self
            .state
            .backend
            .get_with_context(
                &key,
                None,
                CacheOperationContext::new(K::stable_type_id(), self.origin)
                    .with_holder_probe(unsized_holder_probe::<K::ValueType>),
            )
            .await;
        self.finish_unsized_get::<K>(key, entry, by_type)
    }

    /// Remove a single entry from the cache by its exact logical key.
    ///
    /// The physical key is rebuilt exactly as it was for the original
    /// [`insert_with_key`](Self::insert_with_key) or read call, so this never
    /// matches by prefix and never touches unrelated entries. Use it when a
    /// specific logical entry is known to have become stale — for example,
    /// dataset cleanup invalidating the manifest entry of a version whose
    /// files it just deleted.
    ///
    /// Removal is only as supported as the backend allows: a backend leaving
    /// [`CacheBackend::invalidate`]
    /// defaulted keeps its entries until capacity-based eviction retires them.
    ///
    /// # Examples
    ///
    /// ```
    /// # use std::borrow::Cow;
    /// # use std::sync::Arc;
    /// # use lance_core::cache::{CacheKey, LanceCache};
    /// # struct ManifestKey(u64);
    /// # impl CacheKey for ManifestKey {
    /// #     type ValueType = Vec<i32>;
    /// #     fn key(&self) -> Cow<'_, str> { format!("manifest/{}", self.0).into() }
    /// #     fn type_name() -> &'static str { "Manifest" }
    /// # }
    /// # async fn example() {
    /// let cache = LanceCache::with_capacity(1024);
    /// cache.insert_with_key(&ManifestKey(5), Arc::new(vec![1])).await;
    /// cache.invalidate_with_key(&ManifestKey(5)).await;
    /// assert!(cache.get_with_key(&ManifestKey(5)).await.is_none());
    /// # }
    /// ```
    pub async fn invalidate_with_key<K: CacheKey>(&self, cache_key: &K) {
        let key = self.sized_key(cache_key);
        self.state.backend.invalidate(&key).await;
    }

    fn sized_key<K: CacheKey>(&self, cache_key: &K) -> InternalCacheKey {
        if let Some(key) = cache_key.precomputed_key(self.namespace) {
            return key;
        }
        let mut builder = KeyBuilder::new(self.namespace, K::stable_type_id(), K::schema());
        cache_key.write_key(&mut builder);
        builder.finish()
    }

    fn unsized_key<K: UnsizedCacheKey>(&self, cache_key: &K) -> InternalCacheKey {
        let mut builder = KeyBuilder::new(self.namespace, K::stable_type_id(), K::schema());
        cache_key.write_key(&mut builder);
        builder.finish()
    }
}

// ---------------------------------------------------------------------------
// WeakLanceCache
// ---------------------------------------------------------------------------

/// A weak reference to a LanceCache, used by indices to avoid circular references.
/// When the original cache is dropped, operations on this will gracefully no-op.
#[derive(Clone, Debug)]
pub struct WeakLanceCache {
    state: Weak<CacheState>,
    namespace: key::CacheNamespace,
    origin: CacheLoadOrigin,
    owner: Option<CacheEntryOwner>,
    index_file: Option<Arc<IndexFileRegistration>>,
}

impl WeakLanceCache {
    /// Prepare a key without retaining the cache or any cached value.
    ///
    /// See [`LanceCache::prepare_key`] for an example. The key remains safe to
    /// reuse with another namespace, and a dropped weak cache still misses.
    pub fn prepare_key<K: CacheKey>(&self, key: K) -> PreparedCacheKey<K> {
        PreparedCacheKey::new(self.namespace, key)
    }

    pub fn from(cache: &LanceCache) -> Self {
        Self {
            state: Arc::downgrade(&cache.state),
            namespace: cache.namespace,
            origin: cache.origin,
            owner: cache.owner,
            index_file: cache.index_file.clone(),
        }
    }

    pub fn with_key_prefix(&self, prefix: &str) -> Self {
        Self {
            state: self.state.clone(),
            namespace: self.namespace.child(prefix),
            origin: self.origin,
            owner: self.owner,
            index_file: self.index_file.clone(),
        }
    }

    /// Return whether this weak handle refers to the exact same cache wrapper
    /// state and handle metadata (namespace, origin, owner, index file) as
    /// `other`.
    ///
    /// Performs no atomic refcount RMW: `Weak::as_ptr` is compared directly
    /// against `Arc::as_ptr(&other.state)`, which is ABA-safe because `self`
    /// keeps its `ArcInner` allocation reserved while `other` holds a live
    /// strong reference to `other.state`.
    pub fn same_handle(&self, other: &LanceCache) -> bool {
        std::ptr::eq(self.state.as_ptr(), Arc::as_ptr(&other.state))
            && self.namespace == other.namespace
            && self.origin == other.origin
            && self.owner == other.owner
            && match (&self.index_file, &other.index_file) {
                (None, None) => true,
                (Some(left), Some(right)) => Arc::ptr_eq(left, right),
                _ => false,
            }
    }

    /// Return whether this weak handle refers to the same cache state or backend
    /// as `other`.
    ///
    /// Callers caching objects that retain a strong reference to `other` can use
    /// this check to avoid forming an `Arc` reference cycle.
    pub fn shares_backend_with(&self, other: &LanceCache) -> bool {
        self.state.upgrade().is_some_and(|state| {
            Arc::ptr_eq(&state, &other.state)
                || std::ptr::eq(
                    Arc::as_ptr(&state.backend) as *const (),
                    Arc::as_ptr(&other.state.backend) as *const (),
                )
        })
    }

    /// Return a weak handle that attributes its operations to `origin`.
    ///
    /// ```
    /// use lance_core::cache::{CacheLoadOrigin, LanceCache};
    /// let cache = LanceCache::with_capacity(1024);
    /// let warm = lance_core::cache::WeakLanceCache::from(&cache)
    ///     .with_load_origin(CacheLoadOrigin::Warm);
    /// ```
    pub fn with_load_origin(&self, origin: CacheLoadOrigin) -> Self {
        Self {
            state: self.state.clone(),
            namespace: self.namespace,
            origin,
            owner: self.owner,
            index_file: self.index_file.clone(),
        }
    }

    /// Read RAM only, avoiding whole-entry promotion for candidate range reads.
    pub async fn get_resident_with_key<K>(&self, cache_key: &K) -> Option<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        self.upgrade_read_only()?
            .get_resident_with_key(cache_key)
            .await
    }

    /// Report residency without counting as an access; a dropped cache holds nothing.
    pub async fn peek_resident_with_key<K: CacheKey>(&self, cache_key: &K) -> bool {
        match self.upgrade_read_only() {
            Some(cache) => cache.peek_resident_with_key(cache_key).await,
            None => false,
        }
    }

    /// Predict the serving tier without counting as an access; a dropped
    /// cache holds nothing.
    pub async fn peek_tier_with_key<K: CacheKey>(&self, cache_key: &K) -> CacheTier {
        match self.upgrade_read_only() {
            Some(cache) => cache.peek_tier_with_key(cache_key).await,
            None => CacheTier::Absent,
        }
    }

    /// Whether lower layered planes gate RAM admission; a dropped cache keeps the default.
    pub fn plane_admission_gated(&self) -> bool {
        self.upgrade_read_only()
            .is_none_or(|cache| cache.plane_admission_gated())
    }

    /// Whether all serving tiers support non-promoting reads; a dropped cache
    /// has no backend that can provide this capability.
    ///
    /// ```
    /// use lance_core::cache::{LanceCache, WeakLanceCache};
    /// let cache = LanceCache::with_capacity(1024);
    /// let weak = WeakLanceCache::from(&cache);
    /// assert_eq!(weak.supports_non_promoting_reads(), cache.supports_non_promoting_reads());
    /// drop(cache);
    /// assert!(!weak.supports_non_promoting_reads());
    /// ```
    pub fn supports_non_promoting_reads(&self) -> bool {
        self.upgrade_read_only()
            .is_some_and(|cache| cache.supports_non_promoting_reads())
    }

    /// Read a cached candidate plane without whole-entry RAM admission.
    pub async fn get_without_promotion_with_key<K>(
        &self,
        cache_key: &K,
    ) -> Option<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        self.upgrade_read_only()?
            .get_without_promotion_with_key(cache_key)
            .await
    }

    /// Read selected cached rows without promoting a whole plane.
    pub async fn get_rows_with_key<K>(
        &self,
        cache_key: &K,
        rows: &[u32],
    ) -> Option<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        self.upgrade_read_only()?
            .get_rows_with_key(cache_key, rows)
            .await
    }

    /// Weighted capacity in bytes, if the cache is alive and its backend
    /// reports one.
    pub fn capacity_bytes(&self) -> Option<usize> {
        self.upgrade_read_only()?.capacity_bytes()
    }

    /// Whether the cache is live and can retain entries. A backend with
    /// unreported capacity is treated as enabled.
    ///
    /// ```
    /// use lance_core::cache::{LanceCache, WeakLanceCache};
    /// let cache = LanceCache::with_capacity(4096);
    /// assert!(WeakLanceCache::from(&cache).is_enabled());
    /// assert!(!WeakLanceCache::from(&LanceCache::no_cache()).is_enabled());
    /// ```
    pub fn is_enabled(&self) -> bool {
        self.upgrade_read_only()
            .is_some_and(|cache| cache.capacity_bytes() != Some(0))
    }

    pub fn try_get_immediate_with_key<K>(&self, cache_key: &K) -> Option<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        self.upgrade_read_only()?
            .try_get_immediate_with_key(cache_key)
    }

    /// Synchronous cache probe; returns [`ImmediateCacheLookup::Miss`] if the
    /// underlying cache has already been dropped.
    pub fn probe_immediate_with_key<K>(&self, cache_key: &K) -> ImmediateCacheLookup<K::ValueType>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        match self.upgrade_read_only() {
            Some(cache) => cache.probe_immediate_with_key(cache_key),
            None => ImmediateCacheLookup::Miss,
        }
    }

    pub async fn get_with_key<K>(&self, cache_key: &K) -> Option<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        self.upgrade_read_only()?.get_with_key(cache_key).await
    }

    pub async fn insert_with_key<K>(&self, cache_key: &K, value: Arc<K::ValueType>) -> bool
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        let Some(cache) = self.upgrade() else {
            log::warn!("WeakLanceCache: cache no longer available, unable to insert item");
            return false;
        };
        cache.insert_with_key(cache_key, value).await;
        true
    }

    /// Get or insert an item, computing it if necessary.
    ///
    /// Deduplication of concurrent loads is handled by the backend.
    pub async fn get_or_insert_with_key<K, F, Fut>(
        &self,
        cache_key: K,
        loader: F,
    ) -> Result<Arc<K::ValueType>>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
        F: FnOnce() -> Fut + Send,
        Fut: Future<Output = Result<K::ValueType>> + Send,
    {
        self.get_or_insert_with_key_outcome(cache_key, loader)
            .await
            .map(|(value, _)| value)
    }

    /// Get or load an item and report how the live backend obtained it.
    pub async fn get_or_insert_with_key_outcome<K, F, Fut>(
        &self,
        cache_key: K,
        loader: F,
    ) -> Result<(Arc<K::ValueType>, CacheLoadOutcome)>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
        F: FnOnce() -> Fut + Send,
        Fut: Future<Output = Result<K::ValueType>> + Send,
    {
        let Some(mut cache) = self.upgrade_read_only() else {
            log::warn!("WeakLanceCache: cache no longer available, computing without caching");
            return loader()
                .await
                .map(|value| (Arc::new(value), CacheLoadOutcome::Loaded));
        };
        let by_type = cache.state.type_activity.get(K::stable_type_id());
        cache.state.record_warm_attempt(by_type, cache.origin);
        let key = cache.sized_key(&cache_key);
        let codec = cache_key.codec_for_key();
        drop(cache_key);
        if let Some(entry) = cache.try_get_immediate_hit(&key, codec) {
            return cache
                .finish_sized_lookup::<K>(Ok((entry, CacheLoadOutcome::ResidentHit)), by_type);
        }
        cache.index_file = self.index_file.clone();
        let result = {
            let context = cache.operation_context(K::stable_type_id());
            let load = cache.source_loader(key, cache.load_sized_value(by_type, loader), context);
            cache.load_entry(&key, load, codec, context)
        }
        .await;
        cache.finish_sized_lookup::<K>(result, by_type)
    }

    /// Same as [`get_or_insert_with_key`](Self::get_or_insert_with_key), but
    /// also returns a boolean indicating whether the loader was skipped for
    /// this call. See [`LanceCache::get_or_insert_with_key_hit`] for the
    /// coalesced-load caveat.
    pub async fn get_or_insert_with_key_hit<K, F, Fut>(
        &self,
        cache_key: K,
        loader: F,
    ) -> Result<(Arc<K::ValueType>, bool)>
    where
        K: CacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
        F: FnOnce() -> Fut + Send,
        Fut: Future<Output = Result<K::ValueType>> + Send,
    {
        self.get_or_insert_with_key_outcome(cache_key, loader)
            .await
            .map(|(value, outcome)| (value, outcome.was_loader_skipped()))
    }

    pub async fn get_unsized_with_key<K>(&self, cache_key: &K) -> Option<Arc<K::ValueType>>
    where
        K: UnsizedCacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        self.upgrade_read_only()?
            .get_unsized_with_key(cache_key)
            .await
    }

    pub async fn insert_unsized_with_key<K>(&self, cache_key: &K, value: Arc<K::ValueType>)
    where
        K: UnsizedCacheKey,
        K::ValueType: DeepSizeOf + Send + Sync + 'static,
    {
        let Some(cache) = self.upgrade() else {
            log::warn!("WeakLanceCache: cache no longer available, unable to insert unsized item");
            return;
        };
        cache.insert_unsized_with_key(cache_key, value).await;
    }

    fn upgrade(&self) -> Option<LanceCache> {
        Some(LanceCache {
            state: self.state.upgrade()?,
            namespace: self.namespace,
            origin: self.origin,
            owner: self.owner,
            index_file: self.index_file.clone(),
        })
    }

    /// Upgrade without cloning `index_file`, avoiding shared `Arc` refcount
    /// churn on read-only lookups and immediate hits that never admit entries.
    fn upgrade_read_only(&self) -> Option<LanceCache> {
        Some(LanceCache {
            state: self.state.upgrade()?,
            namespace: self.namespace,
            origin: self.origin,
            owner: self.owner,
            index_file: None,
        })
    }
}

// ---------------------------------------------------------------------------
// CacheStats
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CacheStats {
    /// Number of times `get`, `get_unsized`, or `get_or_insert` found an item in the cache.
    pub hits: u64,
    /// Number of times `get`, `get_unsized`, or `get_or_insert` did not find an item in the cache.
    pub misses: u64,
    /// Number of entries currently in the cache.
    pub num_entries: usize,
    /// Total size in bytes of all entries in the cache.
    pub size_bytes: usize,
}

impl CacheStats {
    pub fn hit_ratio(&self) -> f32 {
        if self.hits + self.misses == 0 {
            0.0
        } else {
            self.hits as f32 / (self.hits + self.misses) as f32
        }
    }

    pub fn miss_ratio(&self) -> f32 {
        if self.hits + self.misses == 0 {
            0.0
        } else {
            self.misses as f32 / (self.hits + self.misses) as f32
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::pin::Pin;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    };
    use std::task::Poll;
    use std::thread;
    use std::time::Duration;

    use super::*;

    async fn report_first_pending<F>(
        future: F,
        parked: tokio::sync::oneshot::Sender<()>,
    ) -> F::Output
    where
        F: Future,
    {
        tokio::pin!(future);
        let mut parked = Some(parked);
        futures::future::poll_fn(|cx| match future.as_mut().poll(cx) {
            Poll::Pending => {
                if let Some(parked) = parked.take() {
                    let _ = parked.send(());
                }
                Poll::Pending
            }
            Poll::Ready(output) => Poll::Ready(output),
        })
        .await
    }

    /// Counts its own deep-size traversals. The counter lives in the value so
    /// that two tests using this type cannot disturb each other's count.
    struct CountingSizeValue(Arc<AtomicUsize>);

    impl DeepSizeOf for CountingSizeValue {
        fn deep_size_of_children(&self, _context: &mut Context) -> usize {
            self.0.fetch_add(1, Ordering::Relaxed);
            0
        }
    }

    struct CountingSizeKey(u64);

    impl CacheKey for CountingSizeKey {
        type ValueType = CountingSizeValue;

        fn key(&self) -> Cow<'_, str> {
            self.0.to_string().into()
        }

        fn type_name() -> &'static str {
            "test.CountingSize"
        }

        fn schema() -> CacheKeySchema {
            CacheKeySchema::new("test.counting-size", 1)
        }

        fn write_key(&self, builder: &mut KeyBuilder) {
            builder.write_u64(self.0);
        }
    }

    /// A backend that discards entries without accounting them, so a deep-size
    /// traversal per load would be charged and then thrown away. Each phase
    /// gets its own counter; the assertion is the traversal count, not a
    /// cumulative total.
    #[tokio::test]
    async fn backends_that_ignore_entry_sizes_skip_the_traversal() {
        async fn traversals(cache: LanceCache) -> usize {
            let counter = Arc::new(AtomicUsize::new(0));
            cache
                .get_or_insert_with_key_hit(CountingSizeKey(1), || async {
                    Ok(CountingSizeValue(counter.clone()))
                })
                .await
                .unwrap();
            counter.load(Ordering::Relaxed)
        }

        assert_eq!(traversals(LanceCache::no_cache()).await, 0);
        assert_eq!(traversals(LanceCache::with_capacity(1024)).await, 1);
        // The session caches use the quick backend, so it needs the same gate.
        let quick = |capacity| {
            LanceCache::with_backend(Arc::new(quick::QuickCacheBackend::with_capacity(capacity)))
        };
        assert_eq!(traversals(quick(0)).await, 0);
        assert_eq!(traversals(quick(1024)).await, 1);
    }

    #[derive(Clone)]
    struct VersionedTestKey<const SCHEMA_VERSION: u32> {
        id: u64,
    }

    type TestKey = VersionedTestKey<1>;
    type TestKeyV2 = VersionedTestKey<2>;

    impl<const SCHEMA_VERSION: u32> VersionedTestKey<SCHEMA_VERSION> {
        fn new(id: u64) -> Self {
            Self { id }
        }
    }

    impl<const SCHEMA_VERSION: u32> CacheKey for VersionedTestKey<SCHEMA_VERSION> {
        type ValueType = Vec<u32>;

        fn key(&self) -> Cow<'_, str> {
            self.id.to_string().into()
        }

        fn type_name() -> &'static str {
            "test.VecU32"
        }

        fn schema() -> CacheKeySchema {
            CacheKeySchema::new("test.vec-u32-key", SCHEMA_VERSION)
        }

        fn write_key(&self, builder: &mut KeyBuilder) {
            builder.write_u64(self.id);
        }
    }

    struct FirstTypedKey(u64);

    impl CacheKey for FirstTypedKey {
        type ValueType = Vec<u32>;

        fn key(&self) -> Cow<'_, str> {
            self.0.to_string().into()
        }

        fn type_name() -> &'static str {
            "test.FirstVecU32"
        }
    }

    struct SecondTypedKey(u64);

    impl CacheKey for SecondTypedKey {
        type ValueType = Vec<u32>;

        fn key(&self) -> Cow<'_, str> {
            self.0.to_string().into()
        }

        fn type_name() -> &'static str {
            "test.SecondVecU32"
        }
    }

    struct SharedTestValue {
        data: Arc<Vec<u8>>,
    }

    impl DeepSizeOf for SharedTestValue {
        fn deep_size_of_children(&self, context: &mut Context) -> usize {
            self.data.deep_size_of_children(context)
        }
    }

    struct SharedTestKey(u64);

    impl CacheKey for SharedTestKey {
        type ValueType = SharedTestValue;

        fn key(&self) -> Cow<'_, str> {
            self.0.to_string().into()
        }

        fn type_name() -> &'static str {
            "test.SharedValue"
        }

        fn schema() -> CacheKeySchema {
            CacheKeySchema::new("test.shared-value-key", 1)
        }

        fn write_key(&self, builder: &mut KeyBuilder) {
            builder.write_u64(self.0);
        }
    }

    struct ReentrantValue(LanceCache);

    impl DeepSizeOf for ReentrantValue {
        fn deep_size_of_children(&self, context: &mut Context) -> usize {
            self.0.deep_size_of_children(context)
        }
    }

    struct ReentrantKey;

    impl CacheKey for ReentrantKey {
        type ValueType = ReentrantValue;

        fn key(&self) -> Cow<'_, str> {
            Cow::Borrowed("reentrant")
        }

        fn type_name() -> &'static str {
            "test.ReentrantValue"
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum TestBackendKind {
        Moka,
        Quick,
    }

    impl TestBackendKind {
        fn cache(self, capacity: usize) -> LanceCache {
            LanceCache::with_backend(self.backend(capacity))
        }

        fn backend(self, capacity: usize) -> Arc<dyn CacheBackend> {
            match self {
                Self::Moka => Arc::new(MokaCacheBackend::with_capacity(capacity)),
                Self::Quick => Arc::new(QuickCacheBackend::with_capacity(capacity)),
            }
        }
    }

    #[derive(Debug)]
    struct AccountingBackend {
        inner: Arc<dyn CacheBackend>,
        estimates: std::sync::Mutex<Vec<Option<usize>>>,
        active_loads: AtomicUsize,
    }

    impl AccountingBackend {
        fn new(kind: TestBackendKind) -> Self {
            Self {
                inner: kind.backend(4096),
                estimates: Default::default(),
                active_loads: Default::default(),
            }
        }
    }

    #[lance_derive::async_trait]
    impl CacheBackend for AccountingBackend {
        async fn get_resident(&self, key: &InternalCacheKey) -> Option<CacheEntry> {
            self.inner.get_resident(key).await
        }

        async fn get(
            &self,
            key: &InternalCacheKey,
            codec: Option<CacheCodec>,
        ) -> Option<CacheEntry> {
            self.inner.get(key, codec).await
        }

        async fn insert(
            &self,
            key: &InternalCacheKey,
            entry: CacheEntry,
            size_bytes: usize,
            codec: Option<CacheCodec>,
        ) {
            self.inner.insert(key, entry, size_bytes, codec).await;
        }

        async fn get_or_insert<'a>(
            &self,
            key: &InternalCacheKey,
            loader: CacheLoader<'a>,
            codec: Option<CacheCodec>,
        ) -> Result<(CacheEntry, bool)> {
            self.inner.get_or_insert(key, loader, codec).await
        }

        async fn load_with_context<'a>(
            &self,
            _key: &InternalCacheKey,
            loader: CacheLoader<'a>,
            context: CacheOperationContext,
        ) -> Result<(CacheEntry, usize)> {
            struct Reservation<'a>(&'a AtomicUsize);

            impl Drop for Reservation<'_> {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::Relaxed);
                }
            }

            self.estimates
                .lock()
                .unwrap()
                .push(context.expected_size_bytes());
            self.active_loads.fetch_add(1, Ordering::Relaxed);
            let _reservation = Reservation(&self.active_loads);
            loader.await
        }

        async fn clear(&self) {
            self.inner.clear().await;
        }

        async fn num_entries(&self) -> usize {
            self.inner.num_entries().await
        }

        async fn size_bytes(&self) -> usize {
            self.inner.size_bytes().await
        }
    }

    struct LegacyBridgeKey(&'static str);

    impl CacheKey for LegacyBridgeKey {
        type ValueType = Vec<u32>;

        fn key(&self) -> Cow<'_, str> {
            Cow::Borrowed(self.0)
        }

        fn type_name() -> &'static str {
            "test.LegacyBridge"
        }
    }

    struct ExplicitBridgeKey(&'static str);

    impl CacheKey for ExplicitBridgeKey {
        type ValueType = Vec<u32>;

        fn key(&self) -> Cow<'_, str> {
            Cow::Borrowed(self.0)
        }

        fn type_name() -> &'static str {
            "test.LegacyBridge"
        }

        fn write_key(&self, builder: &mut KeyBuilder) {
            builder.write_str(self.0);
        }
    }

    trait TestDynValue: DeepSizeOf + Send + Sync {
        fn values(&self) -> &[u32];
    }

    impl TestDynValue for Vec<u32> {
        fn values(&self) -> &[u32] {
            self
        }
    }

    #[derive(Clone, Copy)]
    struct LegacyUnsizedBridgeKey(&'static str);

    impl UnsizedCacheKey for LegacyUnsizedBridgeKey {
        type ValueType = dyn TestDynValue;

        fn key(&self) -> Cow<'_, str> {
            Cow::Borrowed(self.0)
        }

        fn type_name() -> &'static str {
            "test.LegacyUnsizedBridge"
        }
    }

    struct ExplicitUnsizedBridgeKey(&'static str);

    impl UnsizedCacheKey for ExplicitUnsizedBridgeKey {
        type ValueType = dyn TestDynValue;

        fn key(&self) -> Cow<'_, str> {
            Cow::Borrowed(self.0)
        }

        fn type_name() -> &'static str {
            "test.LegacyUnsizedBridge"
        }

        fn write_key(&self, builder: &mut KeyBuilder) {
            builder.write_str(self.0);
        }
    }

    #[derive(Debug, Default)]
    struct HashMapBackend {
        entries: tokio::sync::Mutex<HashMap<InternalCacheKey, (CacheEntry, usize)>>,
        lookup_contexts: tokio::sync::Mutex<Vec<CacheOperationContext>>,
        probes: std::sync::Mutex<Vec<HolderProbe>>,
    }

    impl HashMapBackend {
        fn take_probes<const N: usize>(&self) -> [HolderProbe; N] {
            std::mem::take(&mut *self.probes.lock().unwrap())
                .try_into()
                .unwrap()
        }
    }

    #[lance_derive::async_trait]
    impl CacheBackend for HashMapBackend {
        async fn insert_with_context(
            &self,
            key: &InternalCacheKey,
            entry: CacheEntry,
            size_bytes: usize,
            codec: Option<CacheCodec>,
            context: CacheOperationContext,
        ) {
            let probe = context.holder_probe(&entry);
            self.probes.lock().unwrap().push(probe);
            self.insert(key, entry, size_bytes, codec).await;
            // Let the test read the published entry before the insert returns.
            tokio::task::yield_now().await;
        }

        async fn get_with_context(
            &self,
            key: &InternalCacheKey,
            codec: Option<CacheCodec>,
            context: CacheOperationContext,
        ) -> Option<CacheEntry> {
            self.lookup_contexts.lock().await.push(context);
            let entry = self.get(key, codec).await?;
            self.probes
                .lock()
                .unwrap()
                .push(context.holder_probe(&entry));
            Some(entry)
        }

        async fn get(
            &self,
            key: &InternalCacheKey,
            _codec: Option<CacheCodec>,
        ) -> Option<CacheEntry> {
            self.entries
                .lock()
                .await
                .get(key)
                .map(|(entry, _)| entry.clone())
        }

        async fn insert(
            &self,
            key: &InternalCacheKey,
            entry: CacheEntry,
            size_bytes: usize,
            _codec: Option<CacheCodec>,
        ) {
            self.entries.lock().await.insert(*key, (entry, size_bytes));
        }

        async fn get_or_insert<'a>(
            &self,
            key: &InternalCacheKey,
            loader: CacheLoader<'a>,
            codec: Option<CacheCodec>,
        ) -> Result<(CacheEntry, bool)> {
            self.get_or_insert_with_context(key, loader, codec, CacheOperationContext::default())
                .await
        }

        async fn get_or_insert_with_context<'a>(
            &self,
            key: &InternalCacheKey,
            loader: CacheLoader<'a>,
            codec: Option<CacheCodec>,
            context: CacheOperationContext,
        ) -> Result<(CacheEntry, bool)> {
            if let Some(entry) = self.get(key, codec).await {
                return Ok((entry, true));
            }
            let (entry, size_bytes) = loader.await?;
            self.insert_with_context(key, entry.clone(), size_bytes, codec, context)
                .await;
            Ok((entry, false))
        }

        async fn invalidate(&self, key: &InternalCacheKey) {
            self.entries.lock().await.remove(key);
        }

        async fn clear(&self) {
            self.entries.lock().await.clear();
        }

        async fn num_entries(&self) -> usize {
            self.entries.lock().await.len()
        }

        async fn size_bytes(&self) -> usize {
            self.entries
                .lock()
                .await
                .values()
                .map(|(_, size_bytes)| size_bytes)
                .sum()
        }
    }

    #[derive(Debug)]
    struct WrongTypeBackend;

    #[lance_derive::async_trait]
    impl CacheBackend for WrongTypeBackend {
        async fn get(
            &self,
            _key: &InternalCacheKey,
            _codec: Option<CacheCodec>,
        ) -> Option<CacheEntry> {
            Some(Arc::new(String::from("wrong type")))
        }

        async fn insert(
            &self,
            _key: &InternalCacheKey,
            _entry: CacheEntry,
            _size_bytes: usize,
            _codec: Option<CacheCodec>,
        ) {
        }

        async fn get_or_insert<'a>(
            &self,
            _key: &InternalCacheKey,
            _loader: Pin<Box<dyn Future<Output = Result<(CacheEntry, usize)>> + Send + 'a>>,
            _codec: Option<CacheCodec>,
        ) -> Result<(CacheEntry, bool)> {
            Ok((Arc::new(String::from("wrong type")), true))
        }

        async fn invalidate(&self, _key: &InternalCacheKey) {}

        async fn clear(&self) {}

        async fn num_entries(&self) -> usize {
            0
        }

        async fn size_bytes(&self) -> usize {
            0
        }
    }

    #[rstest::rstest]
    #[case::asynchronous(false)]
    #[case::immediate(true)]
    #[tokio::test]
    async fn typed_roundtrip_stats_clear_and_namespace_isolation(#[case] immediate: bool) {
        let cache = if immediate {
            LanceCache::with_backend(Arc::new(QuickCacheBackend::with_capacity(4096)))
        } else {
            LanceCache::with_capacity(4096)
        };
        let left = cache.with_key_prefix("left");
        let right = cache.with_key_prefix("right");
        left.insert_with_key(&TestKey::new(7), Arc::new(vec![1, 2, 3]))
            .await;

        assert_eq!(
            left.get_with_key(&TestKey::new(7)).await.as_deref(),
            Some(&vec![1, 2, 3])
        );
        assert!(right.get_with_key(&TestKey::new(7)).await.is_none());
        let stats = cache.stats().await;
        assert_eq!((stats.hits, stats.misses, stats.num_entries), (1, 1, 1));

        cache.clear().await;
        let stats = left.stats().await;
        assert_eq!((stats.hits, stats.misses, stats.num_entries), (0, 0, 0));

        let prepared = left.prepare_key(TestKey::new(7));
        left.insert_with_key(&prepared, Arc::new(vec![11])).await;
        right
            .insert_with_key(&TestKey::new(7), Arc::new(vec![22]))
            .await;
        assert_eq!(
            left.get_with_key(&TestKey::new(7)).await.as_deref(),
            Some(&vec![11])
        );
        assert_eq!(
            left.get_with_key(&prepared).await.as_deref(),
            Some(&vec![11])
        );
        // A prepared digest must never bypass the destination's namespace.
        assert_eq!(
            right.get_with_key(&prepared).await.as_deref(),
            Some(&vec![22])
        );
        let other_schema = left.prepare_key(TestKeyV2::new(7));
        assert!(left.get_with_key(&other_schema).await.is_none());
        left.clear().await;
        assert!(left.get_with_key(&prepared).await.is_none());
    }

    #[tokio::test]
    async fn strong_and_weak_handles_share_state_and_namespace() {
        let cache = LanceCache::with_capacity(4096);
        let child = cache.with_key_prefix("child");
        let weak = WeakLanceCache::from(&child);
        let prepared = weak.prepare_key(TestKey::new(1));

        assert!(weak.insert_with_key(&prepared, Arc::new(vec![1])).await);
        assert_eq!(
            child.get_with_key(&TestKey::new(1)).await.as_deref(),
            Some(&vec![1])
        );
        child
            .insert_with_key(&TestKey::new(2), Arc::new(vec![2]))
            .await;
        assert_eq!(
            weak.get_with_key(&TestKey::new(2)).await.as_deref(),
            Some(&vec![2])
        );
        assert_eq!((cache.stats().await.hits, cache.size().await), (2, 2));
        drop(child);
        drop(cache);
        assert!(weak.get_with_key(&prepared).await.is_none());
    }

    #[test]
    fn plane_admission_gating_passes_through() {
        let cache = LanceCache::with_capacity(4096);
        let weak = WeakLanceCache::from(&cache);
        assert!(cache.plane_admission_gated() && weak.plane_admission_gated());

        drop(cache);
        assert!(weak.plane_admission_gated());
    }

    #[tokio::test]
    async fn residency_peek_passes_through() {
        let cache = LanceCache::with_capacity(4096);
        let weak = WeakLanceCache::from(&cache);
        assert!(!cache.peek_resident_with_key(&TestKey::new(1)).await);
        cache
            .insert_with_key(&TestKey::new(1), Arc::new(vec![1]))
            .await;
        assert!(cache.peek_resident_with_key(&TestKey::new(1)).await);
        assert!(weak.peek_resident_with_key(&TestKey::new(1)).await);
        assert!(!weak.peek_resident_with_key(&TestKey::new(2)).await);

        drop(cache);
        assert!(!weak.peek_resident_with_key(&TestKey::new(1)).await);
    }

    /// Lance's in-memory backends have no tier below RAM, so the default tier
    /// peek reports resident entries and nothing else as held. Peeks are not
    /// accesses: they count neither hits nor misses.
    #[tokio::test]
    async fn tier_peek_defaults_to_residency_without_access() {
        for kind in [TestBackendKind::Moka, TestBackendKind::Quick] {
            let cache = kind.cache(4096);
            let weak = WeakLanceCache::from(&cache);
            assert_eq!(
                cache.peek_tier_with_key(&TestKey::new(1)).await,
                CacheTier::Absent,
                "{kind:?}"
            );
            cache
                .insert_with_key(&TestKey::new(1), Arc::new(vec![1]))
                .await;
            assert_eq!(
                cache.peek_tier_with_key(&TestKey::new(1)).await,
                CacheTier::Resident,
                "{kind:?}"
            );
            assert_eq!(
                weak.peek_tier_with_key(&TestKey::new(1)).await,
                CacheTier::Resident,
                "{kind:?}"
            );
            assert_eq!(
                weak.peek_tier_with_key(&TestKey::new(2)).await,
                CacheTier::Absent,
                "{kind:?}"
            );
            let stats = cache.stats().await;
            assert_eq!((stats.hits, stats.misses), (0, 0), "{kind:?}");

            cache.clear().await;
            assert_eq!(
                weak.peek_tier_with_key(&TestKey::new(1)).await,
                CacheTier::Absent,
                "{kind:?}"
            );
            cache
                .insert_with_key(&TestKey::new(1), Arc::new(vec![1]))
                .await;
            drop(cache);
            assert_eq!(
                weak.peek_tier_with_key(&TestKey::new(1)).await,
                CacheTier::Absent,
                "{kind:?}"
            );
        }
    }

    #[tokio::test]
    async fn nested_namespace_segments_do_not_alias_combined_segments() {
        let cache = LanceCache::with_capacity(4096);
        let nested = cache.with_key_prefix("a").with_key_prefix("b");
        let combined = cache.with_key_prefix("a/b");
        nested
            .insert_with_key(&TestKey::new(1), Arc::new(vec![10]))
            .await;
        assert!(combined.get_with_key(&TestKey::new(1)).await.is_none());
    }

    #[tokio::test]
    async fn schema_change_produces_a_cold_miss() {
        let cache = LanceCache::with_capacity(4096);
        cache
            .insert_with_key(&TestKey::new(1), Arc::new(vec![10]))
            .await;
        assert!(cache.get_with_key(&TestKeyV2::new(1)).await.is_none());
    }

    #[tokio::test]
    async fn get_if_present_finds_unreported_entries_and_counts_only_hits() {
        // HashMapBackend keeps the default residency methods.
        let cache = LanceCache::with_backend(Arc::new(HashMapBackend::default()));
        let key = TestKey::new(1);
        assert!(cache.get_if_present_with_key(&key).await.is_none());
        let stats = cache.stats().await;
        assert_eq!((stats.hits, stats.misses), (0, 0));

        cache.insert_with_key(&key, Arc::new(vec![1])).await;
        assert_eq!(cache.peek_tier_with_key(&key).await, CacheTier::Absent);
        let entry = cache.get_if_present_with_key(&key).await.unwrap();
        assert_eq!(*entry, [1]);
        let stats = cache.stats().await;
        assert_eq!((stats.hits, stats.misses), (1, 0));
    }

    #[tokio::test]
    async fn get_or_insert_with_key_hit_reports_loader_execution() {
        let cache = LanceCache::with_capacity(4096);

        // Cold: loader runs, was_cached = false.
        let (value, was_cached) = cache
            .get_or_insert_with_key_hit(TestKey::new(1), || async { Ok(vec![1, 2, 3]) })
            .await
            .unwrap();
        assert_eq!(*value, vec![1, 2, 3]);
        assert!(!was_cached);

        // Warm: loader must not run and was_cached = true.
        let (value, was_cached) = cache
            .get_or_insert_with_key_hit(TestKey::new(1), || async {
                panic!("should not be called")
            })
            .await
            .unwrap();
        assert_eq!(*value, vec![1, 2, 3]);
        assert!(was_cached);
    }

    #[rstest::rstest]
    #[case::moka(TestBackendKind::Moka)]
    #[case::quick(TestBackendKind::Quick)]
    #[tokio::test]
    async fn get_or_insert_reports_loaded_and_skipped_outcomes(#[case] kind: TestBackendKind) {
        let cache = kind.cache(4096);

        let (value, outcome) = cache
            .get_or_insert_with_key_outcome(TestKey::new(1), || async { Ok(vec![1, 2, 3]) })
            .await
            .unwrap();
        assert_eq!(value.as_slice(), &[1, 2, 3]);
        assert_eq!(outcome, CacheLoadOutcome::Loaded);

        let (_, outcome) = cache
            .get_or_insert_with_key_outcome(TestKey::new(1), || async {
                panic!("resident loader must not run")
            })
            .await
            .unwrap();
        assert_eq!(
            outcome,
            match kind {
                TestBackendKind::Moka => CacheLoadOutcome::LoaderSkippedUnknown,
                TestBackendKind::Quick => CacheLoadOutcome::ResidentHit,
            }
        );
    }

    #[tokio::test]
    async fn custom_backend_reports_unknown_skipped_loader_outcome() {
        let cache = LanceCache::with_backend(Arc::new(HashMapBackend::default()));

        let (_, cold) = cache
            .get_or_insert_with_key_outcome(TestKey::new(1), || async { Ok(vec![1]) })
            .await
            .unwrap();
        let (_, warm) = cache
            .get_or_insert_with_key_outcome(TestKey::new(1), || async {
                panic!("resident loader must not run")
            })
            .await
            .unwrap();

        assert_eq!(cold, CacheLoadOutcome::Loaded);
        assert_eq!(warm, CacheLoadOutcome::LoaderSkippedUnknown);
    }

    #[tokio::test]
    async fn default_string_bridge_matches_explicit_legacy_encoding() {
        let cache = LanceCache::with_capacity(4096);
        cache
            .insert_with_key(&LegacyBridgeKey("same"), Arc::new(vec![10]))
            .await;
        assert_eq!(
            cache
                .get_with_key(&ExplicitBridgeKey("same"))
                .await
                .as_deref(),
            Some(&vec![10])
        );
    }

    #[tokio::test]
    async fn unsized_default_string_bridge_matches_explicit_legacy_encoding() {
        let cache = LanceCache::with_capacity(4096);
        let value: Arc<dyn TestDynValue> = Arc::new(vec![10, 20]);
        cache
            .insert_unsized_with_key(&LegacyUnsizedBridgeKey("same"), value)
            .await;

        let cached = cache
            .get_unsized_with_key(&ExplicitUnsizedBridgeKey("same"))
            .await
            .unwrap();
        assert_eq!(cached.values(), &[10, 20]);
    }

    #[rstest::rstest]
    #[case::completed(false)]
    #[case::cancelled(true)]
    #[tokio::test]
    async fn unsized_probes_follow_each_reader_across_replacement(#[case] cancel: bool) {
        let backend = Arc::new(HashMapBackend::default());
        let cache = LanceCache::with_backend(backend.clone());
        let key = LegacyUnsizedBridgeKey("same");
        let original = cache
            .get_or_insert_unsized_with_key(key, || async {
                Ok(Arc::new(vec![1_u32]) as Arc<dyn TestDynValue>)
            })
            .await
            .unwrap();

        let mut replace = Box::pin(cache.insert_unsized_with_key(&key, Arc::new(vec![2_u32])));
        if cancel {
            assert!(futures::poll!(&mut replace).is_pending());
        } else {
            replace.as_mut().await;
        }
        let [load, insert] = backend.take_probes();
        let reader = cache.get_unsized_with_key(&key).await.unwrap();
        drop(replace);
        let [lookup] = backend.take_probes();

        assert_eq!(original.values(), &[1]);
        assert_eq!(reader.values(), &[2]);
        assert_eq!(load.id(), Arc::as_ptr(&original) as *const () as usize);
        assert_eq!(insert.id(), Arc::as_ptr(&reader) as *const () as usize);
        assert_eq!(lookup.id(), insert.id());
        cache.clear().await;
        assert!(insert.is_held() && lookup.is_held() && load.is_held());
        drop(reader);
        assert!(!insert.is_held() && !lookup.is_held());
        assert!(load.is_held());
        drop(original);
        assert!(!load.is_held());
    }

    #[tokio::test]
    async fn custom_backend_receives_opaque_keys_and_shared_clear() {
        let backend = Arc::new(HashMapBackend::default());
        let cache = LanceCache::with_backend(backend.clone());
        let child = cache.with_key_prefix("child");
        let value = Arc::new(vec![1, 2, 3]);
        let value_size = cache_entry_size(value.as_ref());

        child.insert_with_key(&TestKey::new(7), value).await;
        let reader = child.get_with_key(&TestKey::new(7)).await.unwrap();
        assert_eq!(*reader, [1, 2, 3]);
        let [insert, lookup] = backend.take_probes();
        assert_eq!(insert.id(), Arc::as_ptr(&reader) as usize);
        assert_eq!(lookup.id(), insert.id());
        assert_eq!(backend.entries.lock().await.len(), 1);
        assert_eq!(cache.size_bytes().await, value_size);

        cache.clear().await;
        assert!(backend.entries.lock().await.is_empty());
        assert_eq!(child.stats().await.hits, 0);
        assert!(insert.is_held());
        drop(reader);
        assert!(!insert.is_held());
    }

    #[tokio::test]
    async fn backend_type_collisions_are_contextual_misses_or_errors() {
        let cache = LanceCache::with_backend(Arc::new(WrongTypeBackend));

        assert!(cache.get_with_key(&TestKey::new(1)).await.is_none());
        let error = cache
            .get_or_insert_with_key(TestKey::new(2), || async { Ok(vec![2]) })
            .await
            .unwrap_err();
        assert!(error.to_string().contains("test.VecU32"));
        let stats = cache.stats().await;
        assert_eq!((stats.hits, stats.misses), (0, 2));
        let activity = cache.diagnostics().activity;
        assert_eq!((activity.lookup_errors, activity.type_mismatches), (2, 2));
        assert_eq!(activity.loads_started, 0);
    }

    #[rstest::rstest]
    #[case::moka(TestBackendKind::Moka)]
    #[case::quick(TestBackendKind::Quick)]
    #[tokio::test]
    async fn diagnostics_share_lifetime_activity_and_preserve_legacy_clear(
        #[case] kind: TestBackendKind,
    ) {
        let cache = kind.cache(4096);
        let child = cache.with_key_prefix("child");
        let weak = WeakLanceCache::from(&child);
        assert!(child.get_with_key(&TestKey::new(1)).await.is_none());
        child
            .get_or_insert_with_key(TestKey::new(1), || async { Ok(vec![1]) })
            .await
            .unwrap();
        assert!(weak.get_with_key(&TestKey::new(1)).await.is_some());
        child
            .get_or_insert_with_key_hit(TestKey::new(1), || async { panic!("resident loader") })
            .await
            .unwrap();
        let error = child
            .get_or_insert_with_key(TestKey::new(2), || async {
                Err(Error::timeout("diagnostic loader failure"))
            })
            .await
            .unwrap_err();
        assert!(matches!(error.find_root(), Error::Timeout { .. }));
        assert!(error.to_string().contains("diagnostic loader failure"));
        let before = cache.diagnostics().activity;
        assert_eq!(
            (before.hits, before.misses, before.lookup_errors),
            (2, 2, 1)
        );
        assert_eq!(
            (
                before.loads_started,
                before.loads_succeeded,
                before.loads_failed
            ),
            (2, 1, 1)
        );
        assert_eq!((before.loads_cancelled, before.loads_in_flight), (0, 0));
        cache.clear().await;
        let legacy = child.stats().await;
        assert_eq!((legacy.hits, legacy.misses), (0, 0));
        let after = cache.diagnostics().activity;
        assert_eq!((after.hits, after.misses, after.lookup_errors), (2, 2, 1));
        assert!(weak.get_with_key(&TestKey::new(1)).await.is_none());
        assert_eq!(cache.diagnostics().activity.misses, 3);
        assert_eq!(cache.stats().await.misses, 1);
        drop(child);
        let state = Arc::downgrade(&cache.state);
        drop(cache);
        assert!(state.upgrade().is_none());
        assert!(weak.get_with_key(&TestKey::new(1)).await.is_none());
    }

    #[rstest::rstest]
    #[case::moka(TestBackendKind::Moka)]
    #[case::quick(TestBackendKind::Quick)]
    #[tokio::test]
    async fn specialized_reads_extend_diagnostics_without_changing_legacy_stats(
        #[case] kind: TestBackendKind,
    ) {
        let cache = kind.cache(4096);
        let key = TestKey::new(1);
        cache.insert_with_key(&key, Arc::new(vec![1])).await;
        let legacy_before = cache.stats().await;
        let native_before = cache.diagnostics().activity;

        assert!(cache.get_resident_with_key(&key).await.is_some());
        assert!(cache.get_without_promotion_with_key(&key).await.is_some());
        assert!(cache.get_rows_with_key(&key, &[0]).await.is_none());

        let legacy_after = cache.stats().await;
        let native_after = cache.diagnostics().activity;
        assert_eq!(
            (legacy_after.hits, legacy_after.misses),
            (legacy_before.hits, legacy_before.misses)
        );
        assert_eq!(
            (native_after.hits, native_after.misses),
            (native_before.hits + 2, native_before.misses + 1)
        );
    }

    #[tokio::test]
    async fn typed_lookups_forward_context_to_custom_backends() {
        let backend = Arc::new(HashMapBackend::default());
        let cache = LanceCache::with_backend(backend.clone());
        let warm = cache.with_load_origin(CacheLoadOrigin::Warm);
        assert!(cache.get_with_key(&TestKey::new(1)).await.is_none());
        assert!(
            warm.get_unsized_with_key(&LegacyUnsizedBridgeKey("missing"))
                .await
                .is_none()
        );

        let contexts = backend.lookup_contexts.lock().await;
        assert_eq!(contexts.len(), 2);
        assert_eq!(contexts[0].type_name(), Some(TestKey::stable_type_id()));
        assert_eq!(contexts[0].origin(), CacheLoadOrigin::Demand);
        assert_eq!(
            contexts[1].type_name(),
            Some(LegacyUnsizedBridgeKey::stable_type_id())
        );
        assert_eq!(contexts[1].origin(), CacheLoadOrigin::Warm);
    }

    #[rstest::rstest]
    #[case::moka(TestBackendKind::Moka)]
    #[case::quick(TestBackendKind::Quick)]
    #[tokio::test]
    async fn legacy_clear_watermarks_ignore_older_samples(#[case] kind: TestBackendKind) {
        let cache = kind.cache(4096);
        for _ in 0..2 {
            assert!(cache.get_with_key(&TestKey::new(1)).await.is_none());
        }
        let older = cache.diagnostics().activity;
        cache
            .insert_with_key(&TestKey::new(1), Arc::new(vec![1]))
            .await;
        for _ in 0..2 {
            assert!(cache.get_with_key(&TestKey::new(1)).await.is_some());
            assert!(cache.get_with_key(&TestKey::new(2)).await.is_none());
        }
        let newer = cache.diagnostics().activity;
        // Model an earlier clear publishing its sample after another clear.
        // Using real lookups also verifies that lifetime counters do not reset.
        cache.state.record_clear(newer.hits, newer.misses);
        cache.state.record_clear(older.hits, older.misses);
        let stats = cache.stats().await;
        assert_eq!((stats.hits, stats.misses), (0, 0));
        assert!(cache.get_with_key(&TestKey::new(1)).await.is_some());
        let stats = cache.stats().await;
        assert_eq!((stats.hits, stats.misses), (1, 0));
        cache.clear().await;
        let stats = cache.stats().await;
        assert_eq!((stats.hits, stats.misses), (0, 0));
        let activity = cache.diagnostics().activity;
        assert_eq!((activity.hits, activity.misses), (3, 4));
    }

    #[rstest::rstest]
    #[case::moka_demand(TestBackendKind::Moka, CacheLoadOrigin::Demand)]
    #[case::quick_demand(TestBackendKind::Quick, CacheLoadOrigin::Demand)]
    #[case::moka_warm(TestBackendKind::Moka, CacheLoadOrigin::Warm)]
    #[case::quick_warm(TestBackendKind::Quick, CacheLoadOrigin::Warm)]
    #[tokio::test]
    async fn diagnostics_cancel_only_executing_loaders(
        #[case] kind: TestBackendKind,
        #[case] origin: CacheLoadOrigin,
    ) {
        let cache = kind.cache(4096).with_load_origin(origin);
        let mut load = Box::pin(cache.get_or_insert_with_key(TestKey::new(1), || async {
            futures::future::pending::<Result<Vec<u32>>>().await
        }));
        assert!(futures::poll!(load.as_mut()).is_pending());
        let during = cache.diagnostics().activity;
        assert_eq!((during.loads_started, during.loads_in_flight), (1, 1));
        let mut waiter =
            Box::pin(cache.get_or_insert_with_key(TestKey::new(1), || async { Ok(vec![2]) }));
        assert!(futures::poll!(waiter.as_mut()).is_pending());
        drop(waiter);
        assert_eq!(cache.diagnostics().activity.loads_cancelled, 0);
        drop(load);
        let after = cache.diagnostics().activity;
        assert_eq!(
            (
                after.loads_started,
                after.loads_cancelled,
                after.loads_in_flight
            ),
            (1, 1, 0)
        );
        assert_eq!((after.hits, after.misses, after.lookup_errors), (0, 0, 0));
        assert_eq!(
            (after.warm.loads_started, after.warm.loads_cancelled),
            if origin == CacheLoadOrigin::Warm {
                (1, 1)
            } else {
                (0, 0)
            }
        );
        let unpolled = cache.get_or_insert_with_key(TestKey::new(2), || async { Ok(vec![3]) });
        drop(unpolled);
        assert_eq!(cache.diagnostics().activity.loads_started, 1);
    }

    #[rstest::rstest]
    #[case::moka(TestBackendKind::Moka)]
    #[case::quick(TestBackendKind::Quick)]
    #[tokio::test]
    async fn diagnostics_instrument_unsized_values(#[case] kind: TestBackendKind) {
        let cache = kind.cache(4096);
        let value: Arc<dyn TestDynValue> = Arc::new(vec![1_u32]);
        let (_, loaded) = cache
            .get_or_insert_unsized_with_key_outcome(LegacyUnsizedBridgeKey("loaded"), || async {
                Ok(value)
            })
            .await
            .unwrap();
        assert_eq!(loaded, CacheLoadOutcome::Loaded);
        let (_, resident) = cache
            .get_or_insert_unsized_with_key_outcome(LegacyUnsizedBridgeKey("loaded"), || async {
                panic!("resident unsized loader must not run")
            })
            .await
            .unwrap();
        assert_eq!(
            resident,
            match kind {
                TestBackendKind::Moka => CacheLoadOutcome::LoaderSkippedUnknown,
                TestBackendKind::Quick => CacheLoadOutcome::ResidentHit,
            }
        );
        let error = cache
            .get_or_insert_unsized_with_key(LegacyUnsizedBridgeKey("failed"), || async {
                Err(Error::timeout("unsized loader failure"))
            })
            .await
            .err()
            .unwrap();
        assert!(matches!(error.find_root(), Error::Timeout { .. }));
        assert!(error.to_string().contains("unsized loader failure"));
        let activity = cache.diagnostics().activity;
        assert_eq!(
            (activity.hits, activity.misses, activity.lookup_errors),
            (1, 1, 1)
        );
        assert_eq!(
            (
                activity.loads_started,
                activity.loads_succeeded,
                activity.loads_failed
            ),
            (2, 1, 1)
        );
    }

    #[tokio::test]
    async fn custom_backend_diagnostics_default_to_unsupported() {
        let cache = LanceCache::with_backend(Arc::new(HashMapBackend::default()));
        let backend = cache.diagnostics().backend;
        assert_eq!(backend.kind, CacheBackendKind::Custom);
        assert_eq!((backend.capacity_bytes, backend.enabled), (None, None));
        assert_eq!(
            (
                backend.size_bytes,
                backend.num_entries,
                backend.write_attempts
            ),
            (None, None, None)
        );
        let refreshed = cache
            .diagnostics_with_mode(CacheSnapshotMode::Refreshed)
            .await;
        assert_eq!(
            (refreshed.backend.size_bytes, refreshed.backend.num_entries),
            (Some(0), Some(0))
        );
        assert_eq!(refreshed.utilization, None);
        let by_type = cache
            .diagnostics_by_type(CacheSnapshotMode::Refreshed)
            .await
            .by_type
            .unwrap();
        assert!(by_type.occupancy.is_none());
    }

    #[rstest::rstest]
    #[case::moka(TestBackendKind::Moka)]
    #[case::quick(TestBackendKind::Quick)]
    #[tokio::test]
    async fn diagnostics_by_type_distinguish_keys_and_track_occupancy(
        #[case] kind: TestBackendKind,
    ) {
        let backend = kind.backend(4096);
        let cache = LanceCache::with_backend(backend.clone());

        cache
            .get_or_insert_with_key(FirstTypedKey(1), || async { Ok(vec![1, 2]) })
            .await
            .unwrap();
        assert!(cache.get_with_key(&FirstTypedKey(1)).await.is_some());
        cache
            .insert_with_key(&SecondTypedKey(1), Arc::new(vec![3, 4, 5]))
            .await;
        assert!(cache.get_with_key(&SecondTypedKey(1)).await.is_some());

        // Calls made directly against the compatibility API remain visible as
        // untagged occupancy.
        backend
            .insert(
                &InternalCacheKey::from_bytes([9; 16]),
                Arc::new(9_u64),
                8,
                None,
            )
            .await;

        let snapshot = cache
            .diagnostics_by_type(CacheSnapshotMode::Refreshed)
            .await;
        let by_type = snapshot.by_type.unwrap();
        assert_eq!(by_type.activity.len(), 2);
        let first = by_type
            .activity
            .iter()
            .find(|activity| activity.type_name == "test.FirstVecU32")
            .unwrap();
        let second = by_type
            .activity
            .iter()
            .find(|activity| activity.type_name == "test.SecondVecU32")
            .unwrap();
        assert_eq!(
            (
                first.activity.hits,
                first.activity.misses,
                first.activity.loads_started,
                first.activity.loads_succeeded,
            ),
            (1, 1, 1, 1)
        );
        assert_eq!(
            (
                second.activity.hits,
                second.activity.misses,
                second.activity.loads_started,
            ),
            (1, 0, 0)
        );
        assert_eq!(
            (
                first.activity.hits + second.activity.hits,
                first.activity.misses + second.activity.misses,
                first.activity.loads_started + second.activity.loads_started,
                first.activity.loads_succeeded + second.activity.loads_succeeded,
            ),
            (
                snapshot.activity.hits,
                snapshot.activity.misses,
                snapshot.activity.loads_started,
                snapshot.activity.loads_succeeded,
            )
        );

        let occupancy = by_type.occupancy.unwrap();
        assert_eq!(occupancy.types.len(), 2);
        assert_eq!(occupancy.untagged_num_entries, 1);
        assert_eq!(occupancy.untagged_size_bytes, 24);
        let typed_size = occupancy
            .types
            .iter()
            .map(|occupancy| occupancy.size_bytes)
            .sum::<u64>();
        let typed_entries = occupancy
            .types
            .iter()
            .map(|occupancy| occupancy.num_entries)
            .sum::<u64>();
        assert_eq!(
            typed_size + occupancy.untagged_size_bytes,
            snapshot.backend.size_bytes.unwrap()
        );
        assert_eq!(
            typed_entries + occupancy.untagged_num_entries,
            snapshot.backend.num_entries.unwrap()
        );

        cache
            .insert_with_key(&FirstTypedKey(1), Arc::new(vec![6]))
            .await;
        let replaced = cache
            .diagnostics_by_type(CacheSnapshotMode::Refreshed)
            .await;
        let replaced_occupancy = replaced.by_type.unwrap().occupancy.unwrap();
        assert_eq!(
            replaced_occupancy
                .types
                .iter()
                .map(|occupancy| occupancy.num_entries)
                .sum::<u64>(),
            2
        );

        cache.clear().await;
        let cleared = cache
            .diagnostics_by_type(CacheSnapshotMode::Refreshed)
            .await;
        let cleared_by_type = cleared.by_type.unwrap();
        assert!(cleared_by_type.occupancy.unwrap().types.is_empty());
        assert_eq!((cleared.activity.hits, cleared.activity.misses), (2, 1));
    }

    #[rstest::rstest]
    #[case::moka(TestBackendKind::Moka)]
    #[case::quick(TestBackendKind::Quick)]
    #[tokio::test]
    async fn warm_origin_tracks_actual_work_separately_from_demand(#[case] kind: TestBackendKind) {
        let cache = LanceCache::with_backend(kind.backend(4096));
        let warm = cache.with_load_origin(CacheLoadOrigin::Warm);
        warm.get_or_insert_with_key(FirstTypedKey(1), || async { Ok(vec![1, 2]) })
            .await
            .unwrap();
        warm.get_or_insert_with_key(FirstTypedKey(1), || async {
            panic!("resident warm lookup must skip loader")
        })
        .await
        .unwrap();
        warm.insert_with_key(&SecondTypedKey(1), Arc::new(vec![3]))
            .await;
        assert!(cache.get_with_key(&SecondTypedKey(1)).await.is_some());

        let error = warm
            .get_or_insert_with_key(FirstTypedKey(2), || async {
                Err::<Vec<u32>, _>(Error::timeout("warm load failed"))
            })
            .await
            .unwrap_err();
        assert!(matches!(error.find_root(), Error::Timeout { .. }));
        assert!(error.to_string().contains("warm load failed"));

        let snapshot = cache
            .diagnostics_by_type(CacheSnapshotMode::Refreshed)
            .await;
        let warm_activity = &snapshot.activity.warm;
        assert_eq!(warm_activity.attempts, 4);
        assert_eq!(warm_activity.hits, 1);
        assert_eq!(warm_activity.loads_started, 3);
        assert_eq!(warm_activity.loads_succeeded, 2);
        assert_eq!(warm_activity.loads_failed, 1);
        assert_eq!(warm_activity.errors, 1);
        assert!(warm_activity.load_bytes > 0);
        let by_type = snapshot.by_type.unwrap();
        let second = &by_type
            .activity
            .iter()
            .find(|row| row.type_name == "test.SecondVecU32")
            .unwrap()
            .activity
            .warm;
        assert_eq!(second.attempts, 1);
        assert_eq!(second.loads_started, 1);
        assert_eq!(second.loads_succeeded, 1);
        assert_eq!(second.load_bytes, cache_entry_size(&vec![3_u32]) as u64);
        assert_eq!(
            by_type
                .activity
                .iter()
                .map(|row| row.activity.warm.attempts)
                .sum::<u64>(),
            warm_activity.attempts
        );
        assert_eq!(
            by_type
                .activity
                .iter()
                .map(|row| row.activity.warm.load_bytes)
                .sum::<u64>(),
            warm_activity.load_bytes
        );
    }

    #[rstest::rstest]
    #[case::moka(TestBackendKind::Moka)]
    #[case::quick(TestBackendKind::Quick)]
    #[tokio::test]
    async fn backend_diagnostics_writes_replacement_clear_and_oversize(
        #[case] kind: TestBackendKind,
    ) {
        let backend = kind.backend(256);
        let key = InternalCacheKey::from_bytes([0; 16]);
        let entry: CacheEntry = Arc::new(());
        backend.insert(&key, entry.clone(), 48, None).await;
        let cold = backend
            .diagnostics_with_mode(CacheSnapshotMode::Refreshed)
            .await;
        assert_eq!((cold.write_attempts, cold.write_bytes), (Some(1), Some(64)));
        assert_eq!((cold.num_entries, cold.size_bytes), (Some(1), Some(64)));
        assert_eq!(
            cold.size_removals,
            (kind == TestBackendKind::Quick).then_some(0)
        );
        assert!(cold.pool_id.is_some());
        assert_eq!((cold.admissions, cold.resident_evictions), (None, None));
        assert_eq!(cold.coalesced_loads, None);
        assert!(!cold.write_rejections_complete);

        backend.insert(&key, entry.clone(), 80, None).await;
        let (_, was_cached) = backend
            .get_or_insert(
                &key,
                Box::pin(async { panic!("resident lookup must not submit a write") }),
                None,
            )
            .await
            .unwrap();
        assert!(was_cached);
        let replacement = backend
            .diagnostics_with_mode(CacheSnapshotMode::Refreshed)
            .await;
        assert_eq!(
            (replacement.write_attempts, replacement.write_bytes),
            (Some(2), Some(160))
        );
        assert_eq!(
            (replacement.num_entries, replacement.size_bytes),
            (Some(1), Some(96))
        );
        assert_eq!(
            replacement.size_removals,
            (kind == TestBackendKind::Quick).then_some(0)
        );

        // Reusing the same value Arc still replaces the previous submission.
        backend.insert(&key, entry.clone(), 80, None).await;
        assert_eq!(
            backend.diagnostics().size_removals,
            (kind == TestBackendKind::Quick).then_some(0)
        );

        let loader_key = InternalCacheKey::from_bytes([1; 16]);
        let value = entry.clone();
        backend
            .get_or_insert(&loader_key, Box::pin(async move { Ok((value, 8)) }), None)
            .await
            .unwrap();
        let error_key = InternalCacheKey::from_bytes([2; 16]);
        let error = backend
            .get_or_insert(
                &error_key,
                Box::pin(async { Err(Error::timeout("backend loader failure")) }),
                None,
            )
            .await
            .unwrap_err();
        assert!(matches!(error.find_root(), Error::Timeout { .. }));
        assert!(error.to_string().contains("backend loader failure"));
        backend.clear().await;
        let cleared = backend
            .diagnostics_with_mode(CacheSnapshotMode::Refreshed)
            .await;
        assert_eq!(
            (cleared.write_attempts, cleared.write_bytes),
            (Some(4), Some(280))
        );
        assert_eq!(
            (cleared.num_entries, cleared.size_bytes),
            (Some(0), Some(0))
        );
        assert_eq!(
            cleared.size_removals,
            (kind == TestBackendKind::Quick).then_some(0)
        );

        backend.insert(&key, entry, 1024, None).await;
        let oversized = backend
            .diagnostics_with_mode(CacheSnapshotMode::Refreshed)
            .await;
        assert_eq!(
            (oversized.num_entries, oversized.size_bytes),
            (Some(0), Some(0))
        );
        assert_eq!(
            (oversized.size_removals, oversized.size_removed_bytes),
            if kind == TestBackendKind::Quick {
                (Some(1), Some(1040))
            } else {
                (None, None)
            }
        );
        assert_eq!(oversized.write_attempts, Some(5));
        assert_eq!(oversized.pool_id, cold.pool_id);
        assert_eq!(oversized.resident_evictions, None);
    }

    #[rstest::rstest]
    #[case::moka(TestBackendKind::Moka)]
    #[case::quick(TestBackendKind::Quick)]
    #[tokio::test]
    async fn backend_diagnostics_size_pressure(#[case] kind: TestBackendKind) {
        let backend = kind.backend(256);
        let entry: CacheEntry = Arc::new(());
        for id in 0..8 {
            backend
                .insert(
                    &InternalCacheKey::from_bytes([id; 16]),
                    entry.clone(),
                    48,
                    None,
                )
                .await;
        }
        let snapshot = backend
            .diagnostics_with_mode(CacheSnapshotMode::Refreshed)
            .await;
        assert_eq!(snapshot.write_attempts, Some(8));
        if kind == TestBackendKind::Quick {
            assert!(snapshot.size_removals.unwrap() > 0);
            assert_eq!(
                snapshot.size_removed_bytes.unwrap(),
                snapshot.size_removals.unwrap() * 64
            );
        } else {
            assert_eq!(
                (snapshot.size_removals, snapshot.size_removed_bytes),
                (None, None)
            );
        }
        assert!(snapshot.size_bytes.unwrap() <= 256);
        assert_eq!(snapshot.resident_evictions, None);
    }

    #[rstest::rstest]
    #[case::moka(TestBackendKind::Moka, 1, 1)]
    #[case::quick(TestBackendKind::Quick, 2, 0)]
    #[tokio::test]
    async fn backend_diagnostics_disabled_submissions_and_bypasses(
        #[case] kind: TestBackendKind,
        #[case] writes: u64,
        #[case] bypasses: u64,
    ) {
        let backend = kind.backend(0);
        let cache = LanceCache::with_backend(backend);
        cache
            .insert_with_key(&TestKey::new(1), Arc::new(vec![1]))
            .await;
        cache
            .get_or_insert_with_key(TestKey::new(2), || async { Ok(vec![2]) })
            .await
            .unwrap();
        let snapshot = cache
            .diagnostics_with_mode(CacheSnapshotMode::Refreshed)
            .await;
        assert_eq!(snapshot.backend.enabled, Some(false));
        assert_eq!(snapshot.utilization, None);
        assert_eq!(snapshot.backend.write_attempts, Some(writes));
        assert_eq!(snapshot.backend.disabled_write_rejections, Some(writes));
        assert_eq!(snapshot.backend.disabled_bypasses, Some(bypasses));
        assert_eq!(snapshot.backend.num_entries, Some(0));
        assert_eq!(
            (
                snapshot.activity.loads_started,
                snapshot.activity.loads_succeeded
            ),
            (1, 1)
        );
    }

    #[tokio::test]
    async fn backend_diagnostics_shared_pool_has_separate_wrapper_activity() {
        let backend = Arc::new(QuickCacheBackend::with_capacity(4096));
        let first = LanceCache::with_backend(backend.clone());
        let second = LanceCache::with_backend(backend);
        first
            .insert_with_key(&TestKey::new(1), Arc::new(vec![1]))
            .await;
        assert!(second.get_with_key(&TestKey::new(1)).await.is_some());
        let first = first.diagnostics();
        let second = second.diagnostics();
        assert!(first.backend.pool_id.is_some());
        assert_eq!(first.backend.pool_id, second.backend.pool_id);
        assert_eq!(first.backend.write_attempts, second.backend.write_attempts);
        assert_eq!((first.activity.hits, second.activity.hits), (0, 1));
        assert_eq!(first.backend.num_entries, Some(1));
    }

    #[tokio::test]
    async fn moka_weight_includes_the_fixed_physical_key() {
        let value = Arc::new(vec![0_u32; 3]);
        let expected = cache_entry_size(value.as_ref())
            .checked_add(std::mem::size_of::<InternalCacheKey>())
            .unwrap();
        let cache = LanceCache::with_capacity(expected * 2);
        cache.insert_with_key(&TestKey::new(1), value).await;
        assert_eq!(cache.size_bytes().await, expected);
    }

    #[rstest::rstest]
    #[case::moka(TestBackendKind::Moka)]
    #[case::quick(TestBackendKind::Quick)]
    #[tokio::test]
    async fn deep_size_deduplicates_shared_entry_allocations(
        #[case] backend_kind: TestBackendKind,
    ) {
        let cache = backend_kind.cache(1 << 20);
        let shared_data = Arc::new(vec![0_u8; 1024]);

        for id in 0..2 {
            let data = shared_data.clone();
            cache
                .get_or_insert_with_key(SharedTestKey(id), || async move {
                    Ok(SharedTestValue { data })
                })
                .await
                .unwrap();
        }

        let arc_overhead = std::mem::size_of::<AtomicUsize>() * 2;
        let shared_allocation = std::mem::size_of::<Vec<u8>>() + shared_data.capacity();
        let expected_entries = 2 * std::mem::size_of::<InternalCacheKey>()
            + 2 * (std::mem::size_of::<SharedTestValue>() + arc_overhead)
            + shared_allocation;

        let weighted_size = cache.size_bytes().await;
        assert_eq!(weighted_size, expected_entries + shared_allocation);
        assert_eq!(
            cache.deep_size_of(),
            std::mem::size_of::<LanceCache>() + expected_entries
        );

        let mut context = Context::new();
        assert_eq!(cache.deep_size_of_children(&mut context), expected_entries);
        assert_eq!(
            cache
                .with_key_prefix("another-handle")
                .deep_size_of_children(&mut context),
            0
        );
    }

    #[test]
    fn sizing_can_reenter_the_same_cache() {
        let (done_tx, done_rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async move {
                let cache = LanceCache::with_capacity(4096);
                cache
                    .insert_with_key(&ReentrantKey, Arc::new(ReentrantValue(cache.clone())))
                    .await;
                done_tx.send(()).unwrap();
            });
        });

        done_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("cache insertion deadlocked during sizing");
        worker.join().unwrap();
    }

    #[tokio::test]
    async fn no_cache_computes_each_time() {
        let cache = LanceCache::no_cache();
        let loads = Arc::new(AtomicUsize::new(0));
        for _ in 0..2 {
            let loads = loads.clone();
            let value = cache
                .get_or_insert_with_key(TestKey::new(1), move || async move {
                    loads.fetch_add(1, Ordering::SeqCst);
                    Ok(vec![42])
                })
                .await
                .unwrap();
            assert_eq!(value.as_slice(), &[42]);
        }
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        assert_eq!(cache.size().await, 0);
    }

    #[test]
    fn cache_lookup_erases_the_source_future() {
        const SOURCE_BUFFER_BYTES: usize = 64 * 1024;
        let cache = LanceCache::with_capacity(4096);
        let lookup = cache.get_or_insert_with_key_outcome(TestKey::new(1), || async {
            let buffer = [42u8; SOURCE_BUFFER_BYTES];
            tokio::task::yield_now().await;
            Ok(vec![u32::from(std::hint::black_box(&buffer)[0])])
        });
        // The source buffer lives across suspension in the loader. The
        // caller's future should carry a pointer to it, independent of size.
        assert!(std::mem::size_of_val(&lookup) < SOURCE_BUFFER_BYTES);
    }

    #[rstest::rstest]
    #[case::moka(TestBackendKind::Moka)]
    #[case::quick(TestBackendKind::Quick)]
    #[tokio::test]
    async fn estimates_reach_only_the_source_loader(#[case] kind: TestBackendKind) {
        let backend = Arc::new(AccountingBackend::new(kind));
        let cache = LanceCache::with_backend(backend.clone());
        let (release, wait) = tokio::sync::oneshot::channel();
        let mut owner = std::pin::pin!(cache.get_or_insert_with_key_and_size(
            TestKey::new(1),
            Some(13),
            || async {
                assert_eq!(*backend.estimates.lock().unwrap(), vec![Some(13)]);
                assert_eq!(backend.active_loads.load(Ordering::Relaxed), 1);
                wait.await.unwrap();
                Ok(vec![42])
            },
        ));
        assert!(futures::poll!(owner.as_mut()).is_pending());
        let mut waiter = std::pin::pin!(cache.get_or_insert_with_key_and_size(
            TestKey::new(1),
            Some(987),
            || async { panic!("the waiter must share the first load") },
        ));
        assert!(futures::poll!(waiter.as_mut()).is_pending());
        release.send(()).unwrap();
        let owner_value = owner.await.unwrap();
        assert_eq!(*waiter.await.unwrap(), *owner_value);
        let resident = cache
            .get_or_insert_with_key_and_size(TestKey::new(1), None, || async {
                panic!("a resident lookup must skip the loader")
            })
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&resident, &owner_value));
        assert_eq!(*backend.estimates.lock().unwrap(), vec![Some(13)]);
        assert_eq!(backend.active_loads.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn loads_without_admission_release_accounting_and_remain_retryable() {
        let backend = Arc::new(AccountingBackend::new(TestBackendKind::Quick));
        let cache = LanceCache::with_backend(backend.clone());
        let mut load = Box::pin(
            cache.without_admission(cache.get_or_insert_with_key_and_size(
                TestKey::new(1),
                Some(0),
                || async {
                    assert_eq!(backend.active_loads.load(Ordering::Relaxed), 1);
                    std::future::pending::<Result<Vec<u32>>>().await
                },
            )),
        );
        assert!(futures::poll!(load.as_mut()).is_pending());
        drop(load);
        assert_eq!(backend.active_loads.load(Ordering::Relaxed), 0);

        let error = cache
            .load_without_admission_with_key(TestKey::new(1), None, || async {
                assert_eq!(backend.active_loads.load(Ordering::Relaxed), 1);
                Err(Error::timeout("uncached source timed out"))
            })
            .await
            .unwrap_err();
        assert!(matches!(error.find_root(), Error::Timeout { .. }));
        assert!(error.to_string().contains("uncached source timed out"));
        assert_eq!(backend.active_loads.load(Ordering::Relaxed), 0);
        assert_eq!(cache.size().await, 0);

        let value = cache
            .get_or_insert_with_key(TestKey::new(1), || async { Ok(vec![42]) })
            .await
            .unwrap();
        let bypassed = cache
            .load_without_admission_with_key(TestKey::new(1), Some(50), || async { Ok(vec![99]) })
            .await
            .unwrap();
        assert_eq!(bypassed.as_slice(), &[99]);
        assert!(Arc::ptr_eq(
            &cache.get_with_key(&TestKey::new(1)).await.unwrap(),
            &value
        ));
        assert_eq!(
            *backend.estimates.lock().unwrap(),
            vec![Some(0), None, None, Some(50)]
        );
        assert_eq!(backend.active_loads.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn nested_without_admission_composes_across_distinct_backends() {
        let index_cache = LanceCache::with_capacity(1024);
        let metadata_cache = LanceCache::with_capacity(1024);

        index_cache
            .insert_with_key(&TestKey::new(10), Arc::new(vec![10]))
            .await;
        metadata_cache
            .insert_with_key(&TestKey::new(20), Arc::new(vec![20]))
            .await;

        index_cache
            .without_admission(metadata_cache.without_admission(async {
                assert!(index_cache.admission_disabled());
                assert!(metadata_cache.admission_disabled());

                // Existing resident entries remain readable.
                assert_eq!(
                    index_cache
                        .get_or_insert_with_key(TestKey::new(10), || async { Ok(vec![999]) })
                        .await
                        .unwrap()
                        .as_slice(),
                    &[10]
                );
                assert_eq!(
                    metadata_cache
                        .get_or_insert_with_key(TestKey::new(20), || async { Ok(vec![999]) })
                        .await
                        .unwrap()
                        .as_slice(),
                    &[20]
                );

                // Cold misses load without admitting to either backend.
                assert_eq!(
                    index_cache
                        .get_or_insert_with_key(TestKey::new(11), || async { Ok(vec![11]) })
                        .await
                        .unwrap()
                        .as_slice(),
                    &[11]
                );
                assert_eq!(
                    metadata_cache
                        .get_or_insert_with_key(TestKey::new(21), || async { Ok(vec![21]) })
                        .await
                        .unwrap()
                        .as_slice(),
                    &[21]
                );

                // Spawned tasks wrapped with `with_current_admission` preserve both backends.
                let idx = index_cache.clone();
                let meta = metadata_cache.clone();
                tokio::spawn(with_current_admission(async move {
                    assert!(idx.admission_disabled());
                    assert!(meta.admission_disabled());
                    idx.get_or_insert_with_key(TestKey::new(12), || async { Ok(vec![12]) })
                        .await
                        .unwrap();
                    meta.get_or_insert_with_key(TestKey::new(22), || async { Ok(vec![22]) })
                        .await
                        .unwrap();
                }))
                .await
                .unwrap();
            }))
            .await;

        assert!(!index_cache.admission_disabled());
        assert!(!metadata_cache.admission_disabled());
        assert!(index_cache.get_with_key(&TestKey::new(11)).await.is_none());
        assert!(index_cache.get_with_key(&TestKey::new(12)).await.is_none());
        assert!(
            metadata_cache
                .get_with_key(&TestKey::new(21))
                .await
                .is_none()
        );
        assert!(
            metadata_cache
                .get_with_key(&TestKey::new(22))
                .await
                .is_none()
        );
        assert_eq!(index_cache.size().await, 1);
        assert_eq!(metadata_cache.size().await, 1);
    }

    #[rstest::rstest]
    #[case::moka(TestBackendKind::Moka)]
    #[case::quick(TestBackendKind::Quick)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn single_flight_coalesces_success_after_contenders_are_parked(
        #[case] kind: TestBackendKind,
    ) {
        const CONTENDERS: usize = 4;

        let cache = Arc::new(kind.cache(4096));
        let loader_calls = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(tokio::sync::Notify::new());
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();

        let owner = {
            let cache = cache.clone();
            let loader_calls = loader_calls.clone();
            let release = release.clone();
            tokio::spawn(async move {
                cache
                    .get_or_insert_with_key_outcome(TestKey::new(10), move || async move {
                        loader_calls.fetch_add(1, Ordering::SeqCst);
                        let _ = started_tx.send(());
                        release.notified().await;
                        Ok(vec![10])
                    })
                    .await
            })
        };
        started_rx.await.unwrap();

        let mut contenders = Vec::new();
        let mut parked = Vec::new();
        for _ in 0..CONTENDERS {
            let cache = cache.clone();
            let loader_calls = loader_calls.clone();
            let (parked_tx, parked_rx) = tokio::sync::oneshot::channel();
            parked.push(parked_rx);
            contenders.push(tokio::spawn(async move {
                report_first_pending(
                    cache.get_or_insert_with_key_outcome(TestKey::new(10), move || async move {
                        loader_calls.fetch_add(1, Ordering::SeqCst);
                        Ok(vec![99])
                    }),
                    parked_tx,
                )
                .await
            }));
        }
        for parked in parked {
            parked
                .await
                .expect("contender completed instead of parking behind owner");
        }
        assert_eq!(loader_calls.load(Ordering::SeqCst), 1);
        assert!(contenders.iter().all(|handle| !handle.is_finished()));

        release.notify_one();
        let (owner_value, owner_outcome) = owner.await.unwrap().unwrap();
        assert_eq!(owner_value.as_slice(), &[10]);
        assert_eq!(owner_outcome, CacheLoadOutcome::Loaded);
        for contender in contenders {
            let (value, outcome) = contender.await.unwrap().unwrap();
            assert_eq!(value.as_slice(), &[10]);
            assert_eq!(outcome, CacheLoadOutcome::LoaderSkippedUnknown);
        }
        let (resident, outcome) = cache
            .get_or_insert_with_key_outcome(TestKey::new(10), || async {
                panic!("a resident lookup must skip its loader")
            })
            .await
            .unwrap();
        assert_eq!(resident.as_slice(), &[10]);
        assert_eq!(
            outcome,
            match kind {
                TestBackendKind::Moka => CacheLoadOutcome::LoaderSkippedUnknown,
                TestBackendKind::Quick => CacheLoadOutcome::ResidentHit,
            }
        );
        let stats = cache.stats().await;
        assert_eq!((stats.hits, stats.misses), (CONTENDERS as u64 + 1, 1));
        let activity = cache.diagnostics().activity;
        assert_eq!(
            (
                activity.loads_started,
                activity.loads_succeeded,
                activity.loads_in_flight
            ),
            (1, 1, 0)
        );
        assert_eq!(cache.diagnostics().backend.coalesced_loads, None);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn single_flight_coalesces_errors_after_contenders_are_parked() {
        const CONTENDERS: usize = 4;

        let cache = Arc::new(LanceCache::with_capacity(4096));
        let loader_calls = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(tokio::sync::Notify::new());
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();

        let owner = {
            let cache = cache.clone();
            let loader_calls = loader_calls.clone();
            let release = release.clone();
            tokio::spawn(async move {
                cache
                    .get_or_insert_with_key(TestKey::new(20), move || async move {
                        loader_calls.fetch_add(1, Ordering::SeqCst);
                        let _ = started_tx.send(());
                        release.notified().await;
                        Err(Error::timeout("owner loader timed out"))
                    })
                    .await
            })
        };
        started_rx.await.unwrap();

        let mut contenders = Vec::new();
        let mut parked = Vec::new();
        for _ in 0..CONTENDERS {
            let cache = cache.clone();
            let loader_calls = loader_calls.clone();
            let (parked_tx, parked_rx) = tokio::sync::oneshot::channel();
            parked.push(parked_rx);
            contenders.push(tokio::spawn(async move {
                report_first_pending(
                    cache.get_or_insert_with_key(TestKey::new(20), move || async move {
                        loader_calls.fetch_add(1, Ordering::SeqCst);
                        Err(Error::timeout("contender loader timed out"))
                    }),
                    parked_tx,
                )
                .await
            }));
        }
        for parked in parked {
            parked
                .await
                .expect("contender completed instead of parking behind owner");
        }
        assert_eq!(loader_calls.load(Ordering::SeqCst), 1);
        assert!(contenders.iter().all(|handle| !handle.is_finished()));

        release.notify_one();
        // The loader error is shared across every waiter, so it comes back
        // wrapped in `Error::Shared`; `find_root` recovers the timeout.
        let owner_err = owner.await.unwrap().expect_err("owner must see the error");
        assert!(matches!(owner_err.find_root(), Error::Timeout { .. }));
        for contender in contenders {
            let err = contender
                .await
                .unwrap()
                .expect_err("contender must see the error");
            assert!(matches!(err.find_root(), Error::Timeout { .. }));
        }
        assert_eq!(loader_calls.load(Ordering::SeqCst), 1);
        let activity = cache.diagnostics().activity;
        assert_eq!(
            (
                activity.loads_started,
                activity.loads_failed,
                activity.loads_in_flight
            ),
            (1, 1, 0)
        );
        assert_eq!(activity.lookup_errors, CONTENDERS as u64 + 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn single_flight_retries_after_the_owner_is_cancelled() {
        let cache = Arc::new(LanceCache::with_capacity(4096));
        let loader_calls = Arc::new(AtomicUsize::new(0));
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();

        let owner = {
            let cache = cache.clone();
            let loader_calls = loader_calls.clone();
            tokio::spawn(async move {
                cache
                    .get_or_insert_with_key(TestKey::new(30), move || async move {
                        loader_calls.fetch_add(1, Ordering::SeqCst);
                        let _ = started_tx.send(());
                        std::future::pending::<()>().await;
                        Ok(vec![30])
                    })
                    .await
            })
        };
        started_rx.await.unwrap();

        let (parked_tx, parked_rx) = tokio::sync::oneshot::channel();
        let contender = {
            let cache = cache.clone();
            let loader_calls = loader_calls.clone();
            tokio::spawn(async move {
                report_first_pending(
                    cache.get_or_insert_with_key(TestKey::new(30), move || async move {
                        loader_calls.fetch_add(1, Ordering::SeqCst);
                        Ok(vec![31])
                    }),
                    parked_tx,
                )
                .await
            })
        };
        parked_rx
            .await
            .expect("contender completed instead of parking behind owner");
        assert_eq!(loader_calls.load(Ordering::SeqCst), 1);
        assert!(!contender.is_finished());

        owner.abort();
        assert!(owner.await.unwrap_err().is_cancelled());
        let value = tokio::time::timeout(std::time::Duration::from_secs(5), contender)
            .await
            .expect("contender remained parked after owner cancellation")
            .unwrap()
            .unwrap();
        assert_eq!(value.as_slice(), &[31]);
        assert_eq!(loader_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn expired_weak_cache_degrades_without_retaining_state() {
        let cache = LanceCache::with_capacity(4096);
        let weak = WeakLanceCache::from(&cache);
        drop(cache);

        assert!(weak.get_with_key(&TestKey::new(1)).await.is_none());
        assert!(
            !weak
                .insert_with_key(&TestKey::new(1), Arc::new(vec![1]))
                .await
        );
        let value = weak
            .get_or_insert_with_key(TestKey::new(1), || async { Ok(vec![7]) })
            .await
            .unwrap();
        assert_eq!(value.as_slice(), &[7]);
    }

    #[tokio::test]
    async fn clear_epoch_tracks_builtin_shared_and_custom_backends() {
        for backend in [
            Arc::new(MokaCacheBackend::with_capacity(4096)) as Arc<dyn CacheBackend>,
            Arc::new(MokaCacheBackend::no_cache()) as Arc<dyn CacheBackend>,
            Arc::new(QuickCacheBackend::with_capacity(4096)) as Arc<dyn CacheBackend>,
            Arc::new(QuickCacheBackend::with_capacity(0)) as Arc<dyn CacheBackend>,
        ] {
            let wrapper_a = LanceCache::with_backend(backend.clone());
            let wrapper_b = LanceCache::with_backend(backend.clone());
            assert_eq!(wrapper_a.wrapper_clear_epoch(), 0);
            assert_eq!(wrapper_a.backend_clear_epoch(), Some(0));
            assert_eq!(wrapper_b.backend_clear_epoch(), Some(0));

            wrapper_b.clear().await;
            assert_eq!(wrapper_b.wrapper_clear_epoch(), 1);
            assert_eq!(wrapper_a.wrapper_clear_epoch(), 0);
            assert_eq!(wrapper_b.backend_clear_epoch(), Some(1));
            assert_eq!(wrapper_a.backend_clear_epoch(), Some(1));
        }

        let custom: Arc<dyn CacheBackend> = Arc::new(HashMapBackend::default());
        let wrapper_a = LanceCache::with_backend(custom.clone());
        let wrapper_b = LanceCache::with_backend(custom);
        assert_eq!(wrapper_a.backend_clear_epoch(), None);
        wrapper_b.clear().await;
        assert_eq!(wrapper_b.wrapper_clear_epoch(), 1);
        assert_eq!(wrapper_a.wrapper_clear_epoch(), 0);
        assert_eq!(wrapper_a.backend_clear_epoch(), None);
    }

    #[derive(Debug, Default)]
    struct ImmediateTrackingBackend {
        entries: std::sync::Mutex<HashMap<InternalCacheKey, (CacheEntry, usize)>>,
        immediate_enabled: std::sync::atomic::AtomicBool,
        wrong_type_immediate: std::sync::atomic::AtomicBool,
        fail_prewarm: std::sync::atomic::AtomicBool,
        get_immediate_calls: AtomicUsize,
        get_resident_immediate_calls: AtomicUsize,
        get_resident_calls: AtomicUsize,
        peek_resident_calls: AtomicUsize,
        get_with_context_calls: AtomicUsize,
        get_or_insert_calls: AtomicUsize,
        last_immediate_priority: std::sync::atomic::AtomicU8,
    }

    impl ImmediateTrackingBackend {
        fn new(immediate_enabled: bool) -> Self {
            Self {
                immediate_enabled: std::sync::atomic::AtomicBool::new(immediate_enabled),
                ..Self::default()
            }
        }

        fn reset_counts(&self) {
            self.get_immediate_calls.store(0, Ordering::SeqCst);
            self.get_resident_immediate_calls.store(0, Ordering::SeqCst);
            self.get_resident_calls.store(0, Ordering::SeqCst);
            self.peek_resident_calls.store(0, Ordering::SeqCst);
            self.get_with_context_calls.store(0, Ordering::SeqCst);
            self.get_or_insert_calls.store(0, Ordering::SeqCst);
            self.last_immediate_priority.store(0, Ordering::SeqCst);
        }
    }

    #[lance_derive::async_trait]
    impl CacheBackend for ImmediateTrackingBackend {
        fn get_immediate(
            &self,
            key: &InternalCacheKey,
            codec: Option<CacheCodec>,
        ) -> ImmediateCacheRead {
            self.get_immediate_calls.fetch_add(1, Ordering::SeqCst);
            self.last_immediate_priority.store(
                codec.map(|c| c.memory_priority()).unwrap_or(0),
                Ordering::SeqCst,
            );
            if !self.immediate_enabled.load(Ordering::SeqCst) {
                return ImmediateCacheRead::Deferred;
            }
            if self.wrong_type_immediate.load(Ordering::SeqCst) {
                return ImmediateCacheRead::Ready(Some(Arc::new(String::from("wrong type"))));
            }
            let entry = self
                .entries
                .lock()
                .unwrap()
                .get(key)
                .map(|(entry, _)| entry.clone());
            ImmediateCacheRead::Ready(entry)
        }

        fn get_resident_immediate(&self, key: &InternalCacheKey) -> ImmediateCacheRead {
            self.get_resident_immediate_calls
                .fetch_add(1, Ordering::SeqCst);
            if !self.immediate_enabled.load(Ordering::SeqCst) {
                return ImmediateCacheRead::Deferred;
            }
            let entry = self
                .entries
                .lock()
                .unwrap()
                .get(key)
                .map(|(entry, _)| entry.clone());
            ImmediateCacheRead::Ready(entry)
        }

        async fn get_resident(&self, key: &InternalCacheKey) -> Option<CacheEntry> {
            self.get_resident_calls.fetch_add(1, Ordering::SeqCst);
            self.entries
                .lock()
                .unwrap()
                .get(key)
                .map(|(entry, _)| entry.clone())
        }

        async fn peek_resident(&self, key: &InternalCacheKey) -> bool {
            self.peek_resident_calls.fetch_add(1, Ordering::SeqCst);
            self.entries.lock().unwrap().contains_key(key)
        }

        async fn get(
            &self,
            key: &InternalCacheKey,
            _codec: Option<CacheCodec>,
        ) -> Option<CacheEntry> {
            self.entries
                .lock()
                .unwrap()
                .get(key)
                .map(|(entry, _)| entry.clone())
        }

        async fn get_with_context(
            &self,
            key: &InternalCacheKey,
            codec: Option<CacheCodec>,
            _context: CacheOperationContext,
        ) -> Option<CacheEntry> {
            self.get_with_context_calls.fetch_add(1, Ordering::SeqCst);
            self.get(key, codec).await
        }

        async fn insert(
            &self,
            key: &InternalCacheKey,
            entry: CacheEntry,
            size_bytes: usize,
            _codec: Option<CacheCodec>,
        ) {
            self.entries
                .lock()
                .unwrap()
                .insert(*key, (entry, size_bytes));
        }

        async fn get_or_insert<'a>(
            &self,
            key: &InternalCacheKey,
            loader: CacheLoader<'a>,
            codec: Option<CacheCodec>,
        ) -> Result<(CacheEntry, bool)> {
            let (entry, outcome) = self
                .get_or_insert_with_context_outcome(
                    key,
                    loader,
                    codec,
                    CacheOperationContext::default(),
                )
                .await?;
            Ok((entry, outcome.was_loader_skipped()))
        }

        async fn get_or_insert_with_context_outcome<'a>(
            &self,
            key: &InternalCacheKey,
            loader: CacheLoader<'a>,
            codec: Option<CacheCodec>,
            _context: CacheOperationContext,
        ) -> Result<(CacheEntry, CacheLoadOutcome)> {
            self.get_or_insert_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(entry) = self.get(key, codec).await {
                return Ok((entry, CacheLoadOutcome::ResidentHit));
            }
            let (entry, size_bytes) = loader.await?;
            self.insert(key, entry.clone(), size_bytes, codec).await;
            Ok((entry, CacheLoadOutcome::Loaded))
        }

        fn supports_scoped_prewarm(&self) -> bool {
            true
        }

        async fn admit_prewarm(
            &self,
            key: &InternalCacheKey,
            entry: CacheEntry,
            size_bytes: usize,
            _codec: Option<CacheCodec>,
            _context: CacheOperationContext,
            _policy: &CachePrewarmPolicy,
        ) -> Result<CacheEntry> {
            if self.fail_prewarm.load(Ordering::SeqCst) {
                return Err(Error::invalid_input("prewarm admission rejected"));
            }
            self.entries
                .lock()
                .unwrap()
                .insert(*key, (entry.clone(), size_bytes));
            Ok(entry)
        }

        async fn invalidate(&self, key: &InternalCacheKey) {
            self.entries.lock().unwrap().remove(key);
        }

        async fn clear(&self) {
            self.entries.lock().unwrap().clear();
        }

        async fn num_entries(&self) -> usize {
            self.entries.lock().unwrap().len()
        }

        async fn size_bytes(&self) -> usize {
            self.entries
                .lock()
                .unwrap()
                .values()
                .map(|(_, size_bytes)| size_bytes)
                .sum()
        }
    }

    #[derive(Clone, Debug)]
    struct PriorityKey(u64);

    impl CacheKey for PriorityKey {
        type ValueType = Vec<u32>;

        fn key(&self) -> Cow<'_, str> {
            Cow::Owned(self.0.to_string())
        }

        fn type_name() -> &'static str {
            "test.PriorityKey"
        }

        fn codec_for_key(&self) -> Option<CacheCodec> {
            Some(
                CacheCodec::new("test.priority", 1, |_, _| Ok(()), |_| unreachable!())
                    .with_memory_priority(7),
            )
        }
    }

    #[tokio::test]
    async fn immediate_fast_paths_cover_get_or_insert_unsized_and_resident_lookups() {
        let backend = Arc::new(ImmediateTrackingBackend::new(true));
        let cache = LanceCache::with_backend(backend.clone());
        let warm = cache.with_load_origin(CacheLoadOrigin::Warm);

        // 1. Cold miss on sized get_or_insert_with_key_outcome forwards codec and falls through.
        let (val, outcome) = cache
            .get_or_insert_with_key_outcome(PriorityKey(1), || async { Ok(vec![10, 20]) })
            .await
            .unwrap();
        assert_eq!(val.as_slice(), &[10, 20]);
        assert_eq!(outcome, CacheLoadOutcome::Loaded);
        assert_eq!(backend.get_immediate_calls.load(Ordering::SeqCst), 1);
        assert_eq!(backend.get_or_insert_calls.load(Ordering::SeqCst), 1);
        assert_eq!(backend.last_immediate_priority.load(Ordering::SeqCst), 7);

        // 2. Warm hit on Demand origin takes get_immediate fast path and preserves Demand telemetry.
        backend.reset_counts();
        let before = cache.diagnostics().activity;
        let (val, outcome) = cache
            .get_or_insert_with_key_outcome(PriorityKey(1), || async {
                panic!("resident loader must not run")
            })
            .await
            .unwrap();
        assert_eq!(val.as_slice(), &[10, 20]);
        assert_eq!(outcome, CacheLoadOutcome::ResidentHit);
        assert_eq!(backend.get_immediate_calls.load(Ordering::SeqCst), 1);
        assert_eq!(backend.get_or_insert_calls.load(Ordering::SeqCst), 0);
        assert_eq!(backend.last_immediate_priority.load(Ordering::SeqCst), 7);
        let after = cache.diagnostics().activity;
        assert_eq!(after.hits, before.hits + 1);
        assert_eq!(after.loads_started, before.loads_started);
        assert_eq!(after.warm.attempts, before.warm.attempts);
        assert_eq!(after.warm.hits, before.warm.hits);

        // 3. Warm hit on Warm origin increments warm.attempts and warm.hits.
        backend.reset_counts();
        let before = cache.diagnostics().activity;
        let val = warm
            .get_or_insert_with_key_and_size(PriorityKey(1), Some(64), || async {
                panic!("resident loader must not run")
            })
            .await
            .unwrap();
        assert_eq!(val.as_slice(), &[10, 20]);
        assert_eq!(backend.get_immediate_calls.load(Ordering::SeqCst), 1);
        assert_eq!(backend.get_or_insert_calls.load(Ordering::SeqCst), 0);
        assert_eq!(backend.last_immediate_priority.load(Ordering::SeqCst), 7);
        let after = cache.diagnostics().activity;
        assert_eq!(after.hits, before.hits + 1);
        assert_eq!(after.warm.attempts, before.warm.attempts + 1);
        assert_eq!(after.warm.hits, before.warm.hits + 1);

        // 4. Unsized get_or_insert_unsized_with_key_outcome + get_unsized_with_key fast paths.
        backend.reset_counts();
        let missing_before = cache.diagnostics().activity;
        assert!(
            cache
                .get_unsized_with_key(&LegacyUnsizedBridgeKey("missing"))
                .await
                .is_none()
        );
        assert_eq!(backend.get_immediate_calls.load(Ordering::SeqCst), 1);
        assert_eq!(backend.get_with_context_calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            cache.diagnostics().activity.misses,
            missing_before.misses + 1
        );

        backend.reset_counts();
        let (unsized_val, outcome) = cache
            .get_or_insert_unsized_with_key_outcome(LegacyUnsizedBridgeKey("u1"), || async {
                Ok(Arc::new(vec![7_u32, 8]) as Arc<dyn TestDynValue>)
            })
            .await
            .unwrap();
        assert_eq!(unsized_val.values(), &[7, 8]);
        assert_eq!(outcome, CacheLoadOutcome::Loaded);
        assert_eq!(backend.get_immediate_calls.load(Ordering::SeqCst), 1);
        assert_eq!(backend.get_or_insert_calls.load(Ordering::SeqCst), 1);

        backend.reset_counts();
        let (unsized_hit, outcome) = cache
            .get_or_insert_unsized_with_key_outcome(LegacyUnsizedBridgeKey("u1"), || async {
                panic!("resident unsized loader must not run")
            })
            .await
            .unwrap();
        assert_eq!(unsized_hit.values(), &[7, 8]);
        assert_eq!(outcome, CacheLoadOutcome::ResidentHit);
        assert_eq!(backend.get_immediate_calls.load(Ordering::SeqCst), 1);
        assert_eq!(backend.get_or_insert_calls.load(Ordering::SeqCst), 0);

        backend.reset_counts();
        let unsized_read = cache
            .get_unsized_with_key(&LegacyUnsizedBridgeKey("u1"))
            .await
            .unwrap();
        assert_eq!(unsized_read.values(), &[7, 8]);
        assert_eq!(backend.get_immediate_calls.load(Ordering::SeqCst), 1);
        assert_eq!(backend.get_with_context_calls.load(Ordering::SeqCst), 0);

        // 5. get_resident_with_key uses get_resident_immediate on both misses and hits.
        backend.reset_counts();
        let legacy_before = cache.stats().await;
        let native_before = cache.diagnostics().activity;
        assert!(
            cache
                .get_resident_with_key(&PriorityKey(999))
                .await
                .is_none()
        );
        assert_eq!(
            backend.get_resident_immediate_calls.load(Ordering::SeqCst),
            1
        );
        assert_eq!(backend.get_resident_calls.load(Ordering::SeqCst), 0);
        assert_eq!(cache.stats().await.misses, legacy_before.misses);
        assert_eq!(
            cache.diagnostics().activity.misses,
            native_before.misses + 1
        );

        backend.reset_counts();
        let res_hit = cache.get_resident_with_key(&PriorityKey(1)).await.unwrap();
        assert_eq!(res_hit.as_slice(), &[10, 20]);
        assert_eq!(
            backend.get_resident_immediate_calls.load(Ordering::SeqCst),
            1
        );
        assert_eq!(backend.get_resident_calls.load(Ordering::SeqCst), 0);

        // 6. without_admission bypasses get_immediate and uses get_resident_immediate
        //    on both resident hits and misses (loading without admitting on miss).
        backend.reset_counts();
        let (val, outcome) = cache
            .without_admission(
                cache.get_or_insert_with_key_outcome(PriorityKey(1), || async {
                    panic!("resident loader must not run under without_admission")
                }),
            )
            .await
            .unwrap();
        assert_eq!(val.as_slice(), &[10, 20]);
        assert_eq!(outcome, CacheLoadOutcome::ResidentHit);
        let (loaded, outcome) = cache
            .without_admission(
                cache.get_or_insert_with_key_outcome(PriorityKey(888), || async { Ok(vec![88]) }),
            )
            .await
            .unwrap();
        assert_eq!(loaded.as_slice(), &[88]);
        assert_eq!(outcome, CacheLoadOutcome::Loaded);
        assert_eq!(backend.get_immediate_calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            backend.get_resident_immediate_calls.load(Ordering::SeqCst),
            2
        );
        assert_eq!(backend.get_resident_calls.load(Ordering::SeqCst), 0);
        assert!(
            cache
                .get_resident_with_key(&PriorityKey(888))
                .await
                .is_none()
        );

        // 7. with_scoped_prewarm bypasses get_immediate on the scoped backend, records
        //    resident keys for verify(), keeps unrelated backends on the immediate path,
        //    and surfaces prior errors before checking residency.
        let policy = || CachePrewarmPolicy {
            collection: InternalCacheKey::from_bytes([1; 16]),
            reclaim_before: None,
            protected_segments: std::collections::HashSet::new(),
        };
        let other_backend = Arc::new(ImmediateTrackingBackend::new(true));
        let other_cache = LanceCache::with_backend(other_backend.clone());
        other_cache
            .insert_with_key(&PriorityKey(1), Arc::new(vec![42]))
            .await;
        other_backend.reset_counts();

        backend.reset_counts();
        cache
            .with_scoped_prewarm(policy(), async {
                let (hit, outcome) = cache
                    .get_or_insert_with_key_outcome(PriorityKey(1), || async {
                        panic!("resident loader must not run during prewarm")
                    })
                    .await?;
                assert_eq!(hit.as_slice(), &[10, 20]);
                assert_eq!(outcome, CacheLoadOutcome::ResidentHit);
                let (loaded, outcome) = cache
                    .get_or_insert_with_key_outcome(PriorityKey(2), || async { Ok(vec![30]) })
                    .await?;
                assert_eq!(loaded.as_slice(), &[30]);
                assert_eq!(outcome, CacheLoadOutcome::Loaded);
                // Unrelated backend inside the same task must still use get_immediate.
                let (other_hit, other_outcome) = other_cache
                    .get_or_insert_with_key_outcome(PriorityKey(1), || async {
                        panic!("other cache resident loader must not run")
                    })
                    .await?;
                assert_eq!(other_hit.as_slice(), &[42]);
                assert_eq!(other_outcome, CacheLoadOutcome::ResidentHit);
                Ok(())
            })
            .await
            .unwrap();
        assert_eq!(backend.get_immediate_calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            backend.get_resident_immediate_calls.load(Ordering::SeqCst),
            2
        );
        assert_eq!(backend.get_resident_calls.load(Ordering::SeqCst), 0);
        assert_eq!(backend.peek_resident_calls.load(Ordering::SeqCst), 2);
        assert_eq!(other_backend.get_immediate_calls.load(Ordering::SeqCst), 1);
        assert_eq!(other_backend.get_or_insert_calls.load(Ordering::SeqCst), 0);

        // Inject a prior scoped-prewarm error via insert_with_key and ensure a subsequent
        // get_or_insert on an already-resident key short-circuits inside load_entry
        // before probing residency (check_error not bypassed).
        backend.fail_prewarm.store(true, Ordering::SeqCst);
        backend.reset_counts();
        let prewarm_err = cache
            .with_scoped_prewarm(policy(), async {
                cache
                    .insert_with_key(&PriorityKey(3), Arc::new(vec![99]))
                    .await;
                let err = cache
                    .get_or_insert_with_key_outcome(PriorityKey(1), || async {
                        panic!("loader must not run after prior prewarm error")
                    })
                    .await
                    .unwrap_err();
                assert!(
                    err.to_string().contains("prewarm admission rejected"),
                    "unexpected get_or_insert error: {err}"
                );
                assert_eq!(
                    backend.get_resident_immediate_calls.load(Ordering::SeqCst),
                    0
                );
                Err::<(), _>(err)
            })
            .await
            .unwrap_err();
        assert!(
            prewarm_err
                .to_string()
                .contains("prewarm admission rejected"),
            "unexpected error: {prewarm_err}"
        );
        assert_eq!(backend.get_immediate_calls.load(Ordering::SeqCst), 0);
        backend.fail_prewarm.store(false, Ordering::SeqCst);

        // 8. Deferred immediate reads fall through cleanly to async backend methods.
        backend.immediate_enabled.store(false, Ordering::SeqCst);
        backend.reset_counts();
        let (val, outcome) = cache
            .get_or_insert_with_key_outcome(PriorityKey(1), || async {
                panic!("deferred hit should not run loader")
            })
            .await
            .unwrap();
        assert_eq!(val.as_slice(), &[10, 20]);
        assert_eq!(outcome, CacheLoadOutcome::ResidentHit);
        assert_eq!(backend.get_immediate_calls.load(Ordering::SeqCst), 1);
        assert_eq!(backend.get_or_insert_calls.load(Ordering::SeqCst), 1);

        let sized_val = cache
            .get_or_insert_with_key_and_size(PriorityKey(1), Some(64), || async {
                panic!("deferred hit should not run loader")
            })
            .await
            .unwrap();
        assert_eq!(sized_val.as_slice(), &[10, 20]);
        assert_eq!(backend.get_or_insert_calls.load(Ordering::SeqCst), 2);

        let (unsized_val, _) = cache
            .get_or_insert_unsized_with_key_outcome(LegacyUnsizedBridgeKey("u1"), || async {
                panic!("deferred unsized hit should not run loader")
            })
            .await
            .unwrap();
        assert_eq!(unsized_val.values(), &[7, 8]);
        assert_eq!(backend.get_or_insert_calls.load(Ordering::SeqCst), 3);

        assert!(
            cache
                .get_unsized_with_key(&LegacyUnsizedBridgeKey("u1"))
                .await
                .is_some()
        );
        assert_eq!(backend.get_with_context_calls.load(Ordering::SeqCst), 1);

        assert!(cache.get_resident_with_key(&PriorityKey(1)).await.is_some());
        assert_eq!(backend.get_resident_calls.load(Ordering::SeqCst), 1);
        assert_eq!(backend.get_immediate_calls.load(Ordering::SeqCst), 4);
        assert_eq!(
            backend.get_resident_immediate_calls.load(Ordering::SeqCst),
            1
        );
    }

    #[tokio::test]
    async fn immediate_fast_path_reports_type_mismatch_without_calling_loader() {
        let backend = Arc::new(ImmediateTrackingBackend::new(true));
        backend.wrong_type_immediate.store(true, Ordering::SeqCst);
        let cache = LanceCache::with_backend(backend.clone());

        let before = cache.diagnostics().activity;
        let sized_err = cache
            .get_or_insert_with_key_outcome(TestKey::new(1), || async {
                panic!("loader must not run on immediate type mismatch")
            })
            .await
            .unwrap_err();
        assert!(sized_err.to_string().contains("wrong concrete type"));

        let sized_est_err = cache
            .get_or_insert_with_key_and_size(TestKey::new(1), Some(16), || async {
                panic!("loader must not run on immediate type mismatch")
            })
            .await
            .unwrap_err();
        assert!(sized_est_err.to_string().contains("wrong concrete type"));

        let Err(unsized_err) = cache
            .get_or_insert_unsized_with_key_outcome(LegacyUnsizedBridgeKey("bad"), || async {
                panic!("unsized loader must not run on immediate type mismatch")
            })
            .await
        else {
            panic!("expected type mismatch error");
        };
        assert!(unsized_err.to_string().contains("wrong concrete type"));

        assert_eq!(backend.get_immediate_calls.load(Ordering::SeqCst), 3);
        assert_eq!(backend.get_or_insert_calls.load(Ordering::SeqCst), 0);
        let after = cache.diagnostics().activity;
        assert_eq!(after.misses, before.misses + 3);
        assert_eq!(after.type_mismatches, before.type_mismatches + 3);
    }

    #[tokio::test]
    async fn striped_counters_preserve_exact_totals_under_concurrency() {
        assert!(std::mem::align_of::<CacheState>() >= 64);

        let cache =
            LanceCache::with_backend(Arc::new(QuickCacheBackend::with_shared_capacity(1 << 20)));
        cache
            .insert_with_key(&TestKey::new(1), Arc::new(vec![42]))
            .await;

        const THREADS: usize = 16;
        const HITS_PER_THREAD: usize = 200;
        const MISSES_PER_THREAD: usize = 50;

        thread::scope(|scope| {
            for _ in 0..THREADS {
                let cache = cache.clone();
                scope.spawn(move || {
                    for _ in 0..HITS_PER_THREAD {
                        assert_eq!(
                            cache
                                .try_get_immediate_with_key(&TestKey::new(1))
                                .as_deref()
                                .map(Vec::as_slice),
                            Some(&[42][..])
                        );
                    }
                    for _ in 0..MISSES_PER_THREAD {
                        assert!(matches!(
                            cache.probe_immediate_with_key(&TestKey::new(999)),
                            ImmediateCacheLookup::Miss
                        ));
                    }
                });
            }
        });

        let expected_hits = (THREADS * HITS_PER_THREAD) as u64;
        let expected_misses = (THREADS * MISSES_PER_THREAD) as u64;

        let stats = cache.stats().await;
        assert_eq!(stats.hits, expected_hits);
        assert_eq!(stats.misses, expected_misses);

        let diag = cache
            .diagnostics_by_type(CacheSnapshotMode::Approximate)
            .await;
        assert_eq!(diag.activity.hits, expected_hits);
        assert_eq!(diag.activity.misses, expected_misses);
        let by_type = diag.by_type.unwrap();
        let entry = by_type
            .activity
            .iter()
            .find(|item| item.type_name == TestKey::stable_type_id())
            .expect("missing per-type activity row");
        assert_eq!(entry.activity.hits, expected_hits);
        assert_eq!(entry.activity.misses, expected_misses);

        // `clear` resets legacy watermarked stats while preserving lifetime diagnostics.
        cache.clear().await;
        let after_clear = cache.stats().await;
        assert_eq!(after_clear.hits, 0);
        assert_eq!(after_clear.misses, 0);
        let after_diag = cache.diagnostics().activity;
        assert_eq!(after_diag.hits, expected_hits);
        assert_eq!(after_diag.misses, expected_misses);
    }

    #[test]
    fn no_cache_uses_single_stripe_while_resizable_zero_keeps_full_stripes() {
        let disabled = LanceCache::no_cache();
        assert_eq!(disabled.state.counter_stripes.len(), 1);
        assert_eq!(disabled.state.counter_stripe_mask, 0);

        let resizable_zero =
            LanceCache::with_backend(Arc::new(QuickCacheBackend::with_capacity(0)));
        assert_eq!(
            resizable_zero.state.counter_stripes.len(),
            *DEFAULT_COUNTER_STRIPES
        );
        assert_eq!(
            resizable_zero.state.counter_stripe_mask,
            *DEFAULT_COUNTER_STRIPES - 1
        );
    }

    #[tokio::test]
    async fn weak_cache_read_only_upgrade_skips_index_file_clone_on_hits() {
        let base = LanceCache::with_backend(Arc::new(QuickCacheBackend::with_capacity(1 << 20)));
        let collection = base.index_collection("fts-idx");
        let owned = base.with_index_file_owner(
            "store",
            "idx.lance",
            Some(CacheEntryOwner {
                collection,
                segment: collection,
                version: 1,
            }),
        );
        assert!(owned.index_file.is_some());
        owned
            .insert_with_key(&TestKey::new(1), Arc::new(vec![77]))
            .await;

        let weak = WeakLanceCache::from(&owned);
        assert!(weak.upgrade_read_only().unwrap().index_file.is_none());
        assert!(weak.upgrade().unwrap().index_file.is_some());

        // Immediate hit and read-only lookups succeed without cloning `index_file`.
        assert_eq!(
            weak.try_get_immediate_with_key(&TestKey::new(1))
                .as_deref()
                .map(Vec::as_slice),
            Some(&[77][..])
        );
        assert_eq!(
            weak.get_with_key(&TestKey::new(1))
                .await
                .as_deref()
                .map(Vec::as_slice),
            Some(&[77][..])
        );
        let (hit, outcome) = weak
            .get_or_insert_with_key_outcome(TestKey::new(1), || async {
                panic!("resident entry should not execute loader")
            })
            .await
            .unwrap();
        assert_eq!(hit.as_slice(), &[77]);
        assert_eq!(outcome, CacheLoadOutcome::ResidentHit);

        // Miss path in `get_or_insert_with_key_outcome` still loads and admits cleanly.
        let (loaded, outcome) = weak
            .get_or_insert_with_key_outcome(TestKey::new(2), || async { Ok(vec![88]) })
            .await
            .unwrap();
        assert_eq!(loaded.as_slice(), &[88]);
        assert_eq!(outcome, CacheLoadOutcome::Loaded);
        assert_eq!(
            weak.try_get_immediate_with_key(&TestKey::new(2))
                .as_deref()
                .map(Vec::as_slice),
            Some(&[88][..])
        );
    }
}
