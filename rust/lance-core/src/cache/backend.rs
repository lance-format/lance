// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Backend interface for cache implementors.
//!
//! This module defines the trait that custom cache backends must implement,
//! along with the entry type they operate on. Most callers should
//! use [`LanceCache`](super::LanceCache) instead of interacting with
//! backends directly.
//!
//! # Migrating custom backends
//!
//! Cache keys are opaque 16-byte values. Store
//! [`InternalCacheKey::as_bytes`] directly instead of decomposing a logical
//! prefix, key string, and Rust type name. The physical namespace must also
//! include [`CACHE_KEY_FORMAT`](super::CACHE_KEY_FORMAT), so a future key
//! protocol produces cold misses instead of aliases. Persistent or tiered
//! backends can route serializable values with [`CacheCodec::type_id`].
//!
//! Prefix invalidation and key inventory are intentionally not part of this
//! interface: one-way digests cannot support either operation without
//! retaining the logical strings that fixed-size keys are designed to remove.
//! Callers that know which logical entries have become stale rebuild the exact
//! [`CacheKey`](crate::cache::CacheKey)s and remove them one by one through
//! [`invalidate`](CacheBackend::invalidate). Existing callers should migrate
//! removed symbols as follows:
//! - replace `with_backend_and_prefix(backend, prefix)` with
//!   [`LanceCache::with_backend`](super::LanceCache::with_backend) followed by
//!   [`LanceCache::with_key_prefix`](super::LanceCache::with_key_prefix);
//! - replace `invalidate_prefix` with per-key
//!   [`LanceCache::invalidate_with_key`](super::LanceCache::invalidate_with_key)
//!   calls
//!   for known keys, or with [`LanceCache::clear`](super::LanceCache::clear)
//!   when clearing the shared backend is acceptable;
//! - remove uses of `prefix`, `keys`, and session key-inventory methods; opaque
//!   keys have no readable or enumerable equivalent.

use std::any::Any;
use std::pin::Pin;
use std::sync::Arc;

use futures::Future;
use lance_derive::async_trait;

use crate::Result;
use crate::deepsize::Context;

use super::{
    CacheBackendDiagnostics, CacheCodec, CacheLoadOutcome, CacheOccupancyByType,
    CacheOperationContext, CachePrewarmPolicy, CacheSnapshotMode, IndexFileRegistration,
    InternalCacheKey,
};

/// A type-erased cache entry.
pub type CacheEntry = Arc<dyn Any + Send + Sync>;

/// The tier that would serve a read of an entry, as
/// [`CacheBackend::peek_tier`] predicts it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CacheTier {
    /// In RAM: a read is a memory hit.
    Resident,
    /// Not in RAM but held by a local tier below it, such as a persistent
    /// store or a buffer of recently evicted entries: a read costs local I/O
    /// at most, never the caller's loader.
    Local,
    /// Held by no tier: a read runs the caller's loader.
    Absent,
}

/// A cache read that can finish without allocating or polling a future.
pub enum ImmediateCacheRead {
    /// The complete result of a read, including a definitive cache miss.
    Ready(Option<CacheEntry>),
    /// The caller must use the corresponding asynchronous read method (such as
    /// [`CacheBackend::get`] or [`CacheBackend::get_resident`]) to finish the read.
    Deferred,
}

/// Boxed loader accepted by cache backends.
pub type CacheLoader<'a> = Pin<Box<dyn Future<Output = Result<(CacheEntry, usize)>> + Send + 'a>>;

/// Lets a backend check whether any strong references to a cached value remain after eviction.
///
/// Use [`CacheOperationContext::holder_probe`] for a type-erased entry and
/// [`HolderProbe::of`] when you already have the `Arc` readers receive.
///
/// ```
/// # use std::sync::Arc;
/// # use lance_core::cache::HolderProbe;
/// let value: Arc<str> = Arc::from("cached");
/// let probe = HolderProbe::of(&value);
/// let reader = value.clone();
/// drop(value);
/// assert!(probe.is_held());
/// assert_eq!(probe.id(), HolderProbe::of(&reader).id());
/// drop(reader);
/// assert!(!probe.is_held());
/// ```
#[doc(hidden)]
#[derive(Clone)]
pub struct HolderProbe {
    id: usize,
    held: Arc<dyn Fn() -> bool + Send + Sync>,
}

impl HolderProbe {
    /// Tracks strong references to `value` using a weak reference.
    ///
    /// While the probe exists, [`Arc::get_mut`] returns `None` for this allocation.
    /// Drop the probe once [`Self::is_held`] returns `false` so the allocation,
    /// including any inline storage such as the elements of an `Arc<[T]>`, can be freed.
    pub fn of<T: ?Sized + Send + Sync + 'static>(value: &Arc<T>) -> Self {
        let id = Arc::as_ptr(value) as *const () as usize;
        let value = Arc::downgrade(value);
        Self {
            id,
            held: Arc::new(move || value.strong_count() > 0),
        }
    }

    /// Process-local data address of the tracked `Arc`. The address can be
    /// reused after deallocation.
    pub fn id(&self) -> usize {
        self.id
    }

    /// Whether any strong references remain, including the cache's own reference.
    /// The value can outlive the last reference if a reader moves it out with
    /// [`Arc::try_unwrap`].
    pub fn is_held(&self) -> bool {
        (self.held)()
    }
}

impl std::fmt::Debug for HolderProbe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HolderProbe")
            .field("id", &self.id)
            .field("held", &self.is_held())
            .finish()
    }
}

/// Low-level pluggable cache backend.
///
/// Implementations store entries keyed by [`InternalCacheKey`] and return
/// type-erased [`CacheEntry`] values.
/// [`LanceCache`](super::LanceCache) handles key construction and type safety;
/// backend authors only need to implement storage and eviction.
#[async_trait]
pub trait CacheBackend: Send + Sync + std::fmt::Debug {
    /// Complete a read synchronously when the backend supports it.
    ///
    /// A ready result must have the same access/priority accounting as
    /// [`get`](Self::get) and bypasses [`get_with_context`](Self::get_with_context)
    /// on read-only lookups. [`LanceCache`](super::LanceCache) also uses this as
    /// a resident-hit fast path for `get_or_insert*` lookups: `Ready(Some(_))`
    /// bypasses [`get_or_insert_with_context_outcome`](Self::get_or_insert_with_context_outcome)
    /// and reports [`CacheLoadOutcome::ResidentHit`], while `Ready(None)` and
    /// `Deferred` fall through to the asynchronous load path. Return `Deferred`
    /// if reading a lower tier, recording a [`CacheOperationContext`] /
    /// [`HolderProbe`], or any asynchronous work may be necessary;
    /// `Ready(None)` is a final miss for read-only lookups.
    /// The default preserves the asynchronous path for existing backends.
    ///
    /// ```
    /// # use lance_core::cache::{CacheBackend, CacheEntry, ImmediateCacheRead, InternalCacheKey};
    /// # async fn read(backend: &dyn CacheBackend, key: &InternalCacheKey) -> Option<CacheEntry> {
    /// match backend.get_immediate(key, None) {
    ///     ImmediateCacheRead::Ready(value) => value,
    ///     ImmediateCacheRead::Deferred => backend.get(key, None).await,
    /// }
    /// # }
    /// ```
    fn get_immediate(
        &self,
        _key: &InternalCacheKey,
        _codec: Option<CacheCodec>,
    ) -> ImmediateCacheRead {
        ImmediateCacheRead::Deferred
    }

    /// Complete a RAM-resident read synchronously when the backend supports it.
    ///
    /// A ready result must have the same access/priority accounting as
    /// [`get_resident`](Self::get_resident) and must not read or promote from
    /// persistent tiers. Return `Deferred` when asynchronous work is required;
    /// `Ready(None)` is a final resident miss.
    fn get_resident_immediate(&self, _key: &InternalCacheKey) -> ImmediateCacheRead {
        ImmediateCacheRead::Deferred
    }

    /// Whether this backend consumes the entry sizes passed to
    /// [`insert`](Self::insert) and [`get_or_insert`](Self::get_or_insert)
    /// for eviction accounting. Backends that drop entries without
    /// accounting (e.g. a zero-capacity cache) return `false` so loaders can
    /// skip the deep-size traversal.
    ///
    /// Returning `false` also gives up per-entry size reporting, since the
    /// traversal that registers a type's deep-size accessor is what gets
    /// skipped. Only return `false` from a backend that retains nothing. A
    /// backend whose capacity can grow at runtime must additionally refuse
    /// insertions that carry no measured size: that size was taken while the
    /// cache was disabled, so it says nothing about the entry's footprint.
    fn uses_entry_sizes(&self) -> bool {
        true
    }

    /// Look up RAM only, without reading or promoting a persistent entry.
    /// Backends without a resident lookup return a miss safely.
    async fn get_resident(&self, _key: &InternalCacheKey) -> Option<CacheEntry> {
        None
    }

    /// Report whether `key` is resident in RAM without counting as an access,
    /// so a residency probe does not change what the backend evicts next.
    /// The default uses [`get_resident`](Self::get_resident), which backends
    /// with recency state may treat as an access.
    async fn peek_resident(&self, key: &InternalCacheKey) -> bool {
        self.get_resident(key).await.is_some()
    }

    /// Predict which tier would serve a read of `key`, without reading the
    /// entry or counting as an access, so the check changes neither what the
    /// backend evicts next nor its hit statistics. The default knows RAM only,
    /// through [`peek_resident`](Self::peek_resident), and reports every other
    /// entry as [`CacheTier::Absent`]; backends with a local tier below RAM
    /// override it.
    async fn peek_tier(&self, key: &InternalCacheKey) -> CacheTier {
        if self.peek_resident(key).await {
            CacheTier::Resident
        } else {
            CacheTier::Absent
        }
    }

    /// Whether layered index planes should gate lower-plane RAM admission on
    /// their sign plane being resident. Backends that admit plane entries
    /// through their ordinary policy return `false`, so lower planes are
    /// loaded and admitted like any other entry.
    fn plane_admission_gated(&self) -> bool {
        true
    }

    /// Whether non-promoting reads can query every tier that [`get`](Self::get)
    /// can serve. Returning true makes a non-promoting miss definitive; the
    /// default resident-only fallback does not satisfy this contract.
    fn supports_non_promoting_reads(&self) -> bool {
        false
    }

    /// Read an entry without admitting a persistent hit into RAM.
    /// Backends without this capability safely fall back to resident entries.
    async fn get_without_promotion(
        &self,
        key: &InternalCacheKey,
        _codec: Option<CacheCodec>,
    ) -> Option<CacheEntry> {
        self.get_resident(key).await
    }

    /// Gather selected rows from persistent storage, without RAM admission.
    async fn get_rows(
        &self,
        _key: &InternalCacheKey,
        _rows: &[u32],
        _codec: Option<CacheCodec>,
    ) -> Option<CacheEntry> {
        None
    }

    /// Look up an entry by its key.
    ///
    /// `codec` is provided so that persistent backends can deserialize the
    /// entry from storage. In-memory backends can ignore it. When `codec`
    /// is `None`, the entry type does not support serialization yet and
    /// must be stored in-memory.
    ///
    /// The goal is for all cache entry types to eventually have codecs,
    /// at which point the `Option` will be removed.
    async fn get(&self, key: &InternalCacheKey, codec: Option<CacheCodec>) -> Option<CacheEntry>;

    /// Context-aware lookup used by typed cache wrappers.
    ///
    /// The default delegates to [`get`](Self::get). Before publishing a decoded
    /// entry, a backend can call `context.holder_probe(&entry)` to track strong
    /// references that survive eviction.
    async fn get_with_context(
        &self,
        key: &InternalCacheKey,
        codec: Option<CacheCodec>,
        _context: CacheOperationContext,
    ) -> Option<CacheEntry> {
        self.get(key, codec).await
    }

    /// Store an entry. `size_bytes` is used for eviction accounting.
    ///
    /// See [`get`](Self::get) for codec semantics.
    async fn insert(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size_bytes: usize,
        codec: Option<CacheCodec>,
    );

    /// Context-aware insertion used by typed cache wrappers.
    ///
    /// The compatibility default delegates to [`insert`](Self::insert).
    async fn insert_with_context(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size_bytes: usize,
        codec: Option<CacheCodec>,
        _context: CacheOperationContext,
    ) {
        self.insert(key, entry, size_bytes, codec).await;
    }

    /// Get an existing entry or compute it from `loader`.
    ///
    /// Implementations should deduplicate concurrent loads for the same key
    /// so the loader runs at most once, unless caching is disabled. Disabled
    /// caches may invoke each caller's loader independently.
    ///
    /// Returns `(entry, was_cached)` where `was_cached` is `true` if the entry
    /// was already present in the cache (the loader was not invoked).
    ///
    /// See [`get`](Self::get) for codec semantics.
    async fn get_or_insert<'a>(
        &self,
        key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        codec: Option<CacheCodec>,
    ) -> Result<(CacheEntry, bool)>;

    /// Run a source loader with its cache operation context.
    ///
    /// [`LanceCache`](super::LanceCache) calls this hook from inside the
    /// loader passed to the backend, so hits and coalesced callers skip it.
    /// It also calls the hook for source loads that bypass cache admission.
    /// The default just awaits `loader`. An accounting backend can acquire a
    /// temporary reservation using [`CacheOperationContext::expected_size_bytes`]
    /// before polling `loader` and release it with an RAII guard on completion,
    /// error, or cancellation. This hook neither looks up nor publishes entries.
    ///
    /// The estimate may describe a different footprint than the final entry's
    /// eviction weight. A budget spanning publication or nested loads needs
    /// an explicit transfer to the value's owner. Backend wrappers can forward
    /// this hook to their inner backend using their normal key mapping.
    /// Return the loader's result, or an error if it could not be started.
    async fn load_with_context<'a>(
        &self,
        _key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        _context: CacheOperationContext,
    ) -> Result<(CacheEntry, usize)> {
        loader.await
    }

    /// Largest entry size the backend admits to RAM, in bytes. Defaults to
    /// the total capacity; sharded backends may report a smaller limit.
    /// `None` means the backend does not expose an admission limit.
    /// Admission never guarantees that an entry will remain cached.
    fn max_entry_bytes(&self) -> Option<u64> {
        self.capacity_bytes().map(|bytes| bytes as u64)
    }

    /// Remove a single entry by its exact physical key.
    ///
    /// This is the only per-entry invalidation operation on this trait. Cache keys are
    /// one-way digests, so backends cannot match by logical prefix; callers
    /// that know which logical entries have become stale (for example, cleanup
    /// after it deletes a version's files) rebuild the exact
    /// [`CacheKey`](crate::cache::CacheKey)s and invalidate them one by one.
    ///
    /// The default is a best-effort no-op so external implementations keep
    /// compiling without it: stale entries in such a backend age out through
    /// its capacity-based eviction instead of being removed eagerly. Backends
    /// that can remove a single entry should override it; the built-in moka
    /// and quick backends do.
    ///
    /// # Examples
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_core::cache::{InternalCacheKey, MokaCacheBackend, CacheBackend};
    /// # async fn example() {
    /// let backend = MokaCacheBackend::with_capacity(1024);
    /// let key = InternalCacheKey::from_bytes([7; 16]);
    /// backend.insert(&key, Arc::new(42_i32), 4, None).await;
    /// backend.invalidate(&key).await;
    /// assert!(backend.get(&key, None).await.is_none());
    /// # }
    /// ```
    async fn invalidate(&self, _key: &InternalCacheKey) {}

    /// Context-aware get-or-load used by typed cache wrappers.
    ///
    /// The compatibility default delegates to
    /// [`get_or_insert`](Self::get_or_insert).
    async fn get_or_insert_with_context<'a>(
        &self,
        key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        codec: Option<CacheCodec>,
        _context: CacheOperationContext,
    ) -> Result<(CacheEntry, bool)> {
        self.get_or_insert(key, loader, codec).await
    }

    /// Outcome-aware get-or-load used by typed cache wrappers.
    ///
    /// The compatibility default preserves custom backends and reports a
    /// skipped loader as [`CacheLoadOutcome::LoaderSkippedUnknown`]. Backends
    /// should override this only when their synchronization primitive can
    /// positively distinguish resident and shared results.
    async fn get_or_insert_with_context_outcome<'a>(
        &self,
        key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        codec: Option<CacheCodec>,
        context: CacheOperationContext,
    ) -> Result<(CacheEntry, CacheLoadOutcome)> {
        self.get_or_insert_with_context(key, loader, codec, context)
            .await
            .map(|(entry, was_cached)| {
                let outcome = if was_cached {
                    CacheLoadOutcome::LoaderSkippedUnknown
                } else {
                    CacheLoadOutcome::Loaded
                };
                (entry, outcome)
            })
    }

    /// Register an open of a physical index file for cache ownership tracking.
    #[doc(hidden)]
    fn register_index_file(
        &self,
        _key: InternalCacheKey,
        _collection: Option<InternalCacheKey>,
    ) -> Option<Arc<IndexFileRegistration>> {
        None
    }

    /// Whether this backend supports scoped, memory-only prewarm admission.
    fn supports_scoped_prewarm(&self) -> bool {
        false
    }

    /// Admit a prewarm entry using free space and eligible old index entries.
    /// An existing resident value for this key is reused and returned.
    async fn admit_prewarm(
        &self,
        _key: &InternalCacheKey,
        _entry: CacheEntry,
        _size_bytes: usize,
        _codec: Option<CacheCodec>,
        _context: CacheOperationContext,
        _policy: &CachePrewarmPolicy,
    ) -> Result<CacheEntry> {
        Err(crate::Error::not_supported(
            "cache backend does not support scoped prewarm",
        ))
    }

    /// Resize the backend's weighted capacity, evicting entries as needed so
    /// that the resident weight fits the new budget.
    ///
    /// Growing the capacity only raises the budget; evicted entries are
    /// reloaded on demand. Backends that cannot change capacity after
    /// construction keep the default implementation, which reports an error.
    fn set_capacity(&self, _capacity: usize) -> Result<()> {
        Err(crate::Error::not_supported(
            "this cache backend does not support resizing its capacity",
        ))
    }

    /// Remove all entries.
    async fn clear(&self);

    /// Monotonic epoch incremented whenever [`clear`](Self::clear) removes entries.
    ///
    /// Built-in backends return `Some(epoch)` so callers sharing a backend
    /// across cache wrappers can observe clears triggered from another handle.
    /// Custom backends that do not track a shared clear epoch keep the default
    /// `None`.
    fn clear_epoch(&self) -> Option<u64> {
        None
    }

    /// Number of entries currently stored (may flush pending operations).
    async fn num_entries(&self) -> usize;

    /// Total weighted size in bytes of all stored entries (may flush pending operations).
    async fn size_bytes(&self) -> usize;

    /// Approximate number of entries, callable from synchronous contexts.
    /// Backends that cannot provide this cheaply should return 0.
    fn approx_num_entries(&self) -> usize {
        0
    }

    /// Approximate weighted size in bytes, callable from synchronous contexts.
    /// Used as a `DeepSizeOf` fallback when exact entry traversal is unavailable.
    /// Backends that cannot provide this cheaply should return 0.
    ///
    /// Assumes entries do not share underlying buffers; if they do, the
    /// returned total may overcount.
    fn approx_size_bytes(&self) -> usize {
        0
    }

    /// Weighted capacity in bytes, or `None` when the backend has no fixed
    /// capacity or cannot report it. Lets callers skip loading entries that
    /// could never be retained.
    fn capacity_bytes(&self) -> Option<usize> {
        None
    }

    /// Cheap diagnostics, with conservative absence for unsupported accounting.
    /// Override this to advertise cheap occupancy and lifecycle measurements.
    /// Custom backends implementing only the original trait remain supported.
    fn diagnostics(&self) -> CacheBackendDiagnostics {
        let capacity_bytes = self.capacity_bytes().map(|capacity| capacity as u64);
        CacheBackendDiagnostics {
            capacity_bytes,
            enabled: capacity_bytes.map(|capacity| capacity > 0),
            ..Default::default()
        }
    }

    /// Request maintenance when collecting a refreshed snapshot. This does not
    /// prevent concurrent writes or make the returned fields atomic.
    async fn diagnostics_with_mode(&self, mode: CacheSnapshotMode) -> CacheBackendDiagnostics {
        if mode == CacheSnapshotMode::Approximate {
            return self.diagnostics();
        }
        let num_entries = self.num_entries().await as u64;
        let size_bytes = self.size_bytes().await as u64;
        let mut snapshot = self.diagnostics();
        snapshot.num_entries = Some(num_entries);
        snapshot.size_bytes = Some(size_bytes);
        snapshot
    }

    /// Collect aggregate diagnostics and optional per-type occupancy.
    ///
    /// The compatibility default keeps custom backends source-compatible and
    /// reports per-type occupancy as unavailable.
    async fn diagnostics_with_types(
        &self,
        mode: CacheSnapshotMode,
    ) -> (CacheBackendDiagnostics, Option<CacheOccupancyByType>) {
        (self.diagnostics_with_mode(mode).await, None)
    }

    /// Computes the size of the entries currently held in memory.
    ///
    /// `size_of_entry` threads a shared [`Context`] through each value so
    /// allocations shared by multiple entries are counted once. It returns
    /// `None` when the value's concrete type was not registered by
    /// [`LanceCache`](super::LanceCache); implementations should use the
    /// entry's declared eviction size as a fallback in that case.
    ///
    /// Backends that can enumerate their in-memory entries should include the
    /// physical key footprint in the returned total. The default returns
    /// `None`, causing `LanceCache` to use [`approx_size_bytes`](Self::approx_size_bytes).
    fn deep_size_of_entries(
        &self,
        _context: &mut Context,
        _size_of_entry: &dyn Fn(&CacheEntry, &mut Context) -> Option<usize>,
    ) -> Option<usize> {
        None
    }
}
