// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lazy zero-format-change `BloomFilter` v0 backing:
//!
//! - Lazy 3-state `IS NULL` (0 explicit `bloom_filter_data` reads for known non-empty,
//!   known empty, and legacy unknown-null indices).
//! - Dual execution path for `Equals` / `IsIn`:
//!   - **Path 1 (streaming in-place)**: when cache is disabled, undersized, or non-resident
//!     (circuit breaker tripped), streams `<= 8 MiB` batches with `batch_readahead = 1` and
//!     probes serialized SBBF bytes directly in-place (zero transpose, zero full-slab allocation).
//!   - **Path 2 (cached transposed slab)**: when the live cache capacity and max entry weight
//!     admit the actual validated payload + handle reserve, streams `<= 8 MiB` batches into one
//!     contiguous `[num_blocks][num_zones * 32]` transposed slab cached via `WeakLanceCache`
//!     with lifetime-safe `Weak<Storage>` ABA guards and graceful cross-batch fallback to
//!     row-major `Vec<BloomFilterStatistics>` for heterogeneous legacy files.

use std::borrow::Cow;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use arrow_array::{Array, BinaryArray, BooleanArray, RecordBatch, UInt64Array};
use arrow_schema::DataType;
use futures::TryStreamExt;
use lance_core::cache::{CacheKey, CacheKeySchema, KeyBuilder, LanceCache, WeakLanceCache};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::bloomfilter::sbbf::Sbbf;
use lance_core::{Error, Result};
use lance_io::storage::Storage;
use lance_select::RowAddrTreeMap;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use smallvec::SmallVec;

use super::query::{
    BloomFilterProbe, MAX_CACHED_IN_VALUES, block_bytes_match_mask, block_index_for_hash,
    block_mask_words, for_each_supported_in_item, hash_scalar_value, is_supported_in_data_type,
    probe_transposed_slice,
};
use super::{BLOOMFILTER_FILENAME, BloomFilterIndex, BloomFilterStatistics};
use crate::metrics::MetricsCollector;
use crate::scalar::lance_format::LanceIndexStore;
use crate::scalar::zoned::ZoneBound;
use crate::scalar::{BloomFilterQuery, IndexStore, SearchResult};

/// Target byte size per streamed Arrow batch (`4 MiB` with `batch_readahead = 2` => `<= 8 MiB`
/// in-flight), overlapping network decode with transpose while preventing `4096`-row batches
/// from overlapping `~384 MiB` of input buffers with the `203 MiB` slab.
const TARGET_STREAM_BATCH_BYTES: usize = 4 * 1024 * 1024;
const MAX_STREAM_BATCH_ROWS: usize = 256;
/// Coexistence headroom reserved for the lightweight `BloomFilterIndex` handle and its
/// `ScalarIndexCacheKey` entry when evaluating whether a slab fits in live cache capacity.
const HANDLE_COEXISTENCE_RESERVE_BYTES: usize = 64 * 1024;
/// Consecutive post-insert non-resident misses before tripping the streaming fallback breaker.
const NONRESIDENT_BREAKER_THRESHOLD: u32 = 2;
/// Sentinel value in `last_observed_capacity` representing `capacity_bytes() == None`.
const UNKNOWN_CAPACITY_SENTINEL: u64 = u64::MAX;
/// Internal error prefix signaling that actual payload bytes exceeded live cache admission
/// limits so the caller falls back cleanly to Path 1 streaming without failing the query.
const SLAB_NOT_ADMISSIBLE_ERR_PREFIX: &str = "BLOOMFILTER_SLAB_NOT_ADMISSIBLE:";

static NEXT_CUSTOM_STORE_SCOPE_ID: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Lifetime-Safe Storage-Binding Cache Scope & Guard
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum BloomCacheScope {
    /// Deterministic binding identity for `LanceIndexStore`, paired with a `Weak<Storage>`
    /// guard stored inside every cached value so the `ArcInner<Storage>` address cannot be
    /// reused by the allocator while the cached entry remains resident (ABA-free).
    LanceStore {
        storage_ptr: usize,
        index_dir: String,
    },
    /// Fallback unique scope for custom non-`LanceIndexStore` `dyn IndexStore` implementations.
    CustomInstance(u64),
}

impl BloomCacheScope {
    fn from_store(store: &dyn IndexStore) -> (Self, StoreGuard) {
        if let Some(lance_store) = store.as_any().downcast_ref::<LanceIndexStore>() {
            let (storage_ptr, weak_os, index_dir) = lance_store.cache_binding_identity();
            (
                Self::LanceStore {
                    storage_ptr,
                    index_dir,
                },
                StoreGuard(Some(weak_os)),
            )
        } else {
            let id = NEXT_CUSTOM_STORE_SCOPE_ID.fetch_add(1, Ordering::Relaxed);
            (Self::CustomInstance(id), StoreGuard(None))
        }
    }

    fn key_string(&self, suffix: &str) -> String {
        match self {
            Self::LanceStore {
                storage_ptr,
                index_dir,
            } => format!("bf0_{storage_ptr:x}_{index_dir}_{suffix}"),
            Self::CustomInstance(id) => format!("bf0_inst_{id}_{suffix}"),
        }
    }

    fn write_to_builder(&self, builder: &mut KeyBuilder) {
        match self {
            Self::LanceStore {
                storage_ptr,
                index_dir,
            } => {
                builder.write_u8(1);
                builder.write_u64(*storage_ptr as u64);
                builder.write_str(index_dir);
            }
            Self::CustomInstance(id) => {
                builder.write_u8(2);
                builder.write_u64(*id);
            }
        }
    }

    fn approx_key_bytes(&self) -> usize {
        match self {
            Self::LanceStore { index_dir, .. } => 64 + index_dir.len(),
            Self::CustomInstance(_) => 64,
        }
    }
}

/// Non-owning allocation guard stored inside every independently cached BloomFilter value.
///
/// Holding `Weak<Storage>` does NOT retain OS/network resources after `Storage` drops,
/// yet Rust's `Arc` guarantees `ArcInner<Storage>` is not deallocated while any `Weak` lives,
/// preventing allocator address reuse (ABA) across sequential store turnover on a shared cache.
#[derive(Clone, Default)]
struct StoreGuard(Option<Weak<Storage>>);

impl std::fmt::Debug for StoreGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("StoreGuard")
            .field(&self.0.as_ref().map(|w| w.as_ptr() as usize))
            .finish()
    }
}

impl StoreGuard {
    fn matches(&self, current: &Self) -> bool {
        match (&self.0, &current.0) {
            // Both sides reserve their allocation, so equal pointers name the
            // same store even after it was dropped.
            (Some(cached), Some(cur)) => cached.ptr_eq(cur),
            (None, None) => true,
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Cache Keys & DeepSizeOf Values
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct BloomNullBitmapCacheKey {
    scope: BloomCacheScope,
    buffer_index: u32,
}

#[derive(Debug, Clone)]
struct CachedBloomNullBitmap {
    guard: StoreGuard,
    rows: Arc<RowAddrTreeMap>,
}

impl DeepSizeOf for CachedBloomNullBitmap {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.rows.deep_size_of_children(context)
    }
}

impl CacheKey for BloomNullBitmapCacheKey {
    type ValueType = CachedBloomNullBitmap;

    fn key(&self) -> Cow<'_, str> {
        self.scope
            .key_string(&format!("null_{}", self.buffer_index))
            .into()
    }

    fn type_name() -> &'static str {
        "BloomFilterNullBitmap"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.bloomfilter.null-bitmap-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        self.scope.write_to_builder(builder);
        builder.write_u32(self.buffer_index);
    }
}

#[derive(Debug, Clone)]
struct BloomZoneMetaCacheKey {
    scope: BloomCacheScope,
}

#[derive(Debug, Clone)]
pub(super) struct CachedBloomZoneMeta {
    guard: StoreGuard,
    pub(super) bounds: Vec<ZoneBound>,
    pub(super) has_null_bits: Vec<u8>,
}

impl DeepSizeOf for CachedBloomZoneMeta {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.bounds.capacity() * std::mem::size_of::<ZoneBound>() + self.has_null_bits.capacity()
    }
}

impl CacheKey for BloomZoneMetaCacheKey {
    type ValueType = CachedBloomZoneMeta;

    fn key(&self) -> Cow<'_, str> {
        self.scope.key_string("zmeta").into()
    }

    fn type_name() -> &'static str {
        "BloomFilterZoneMeta"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.bloomfilter.zone-meta-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        self.scope.write_to_builder(builder);
    }
}

#[derive(Debug, Clone)]
struct BloomSlabCacheKey {
    scope: BloomCacheScope,
}

#[derive(Debug, Clone)]
enum BloomCachedPayload {
    /// Homogeneous transposed `[num_blocks_per_zone][num_zones * 32]` slab.
    Transposed {
        num_zones: usize,
        num_blocks_per_zone: usize,
        bounds: Vec<ZoneBound>,
        has_null_bits: Vec<u8>,
        slab: Vec<u8>,
    },
    /// Fallback for rare valid legacy files whose zones have heterogeneous SBBF lengths.
    RowMajor { zones: Vec<BloomFilterStatistics> },
}

#[derive(Debug, Clone)]
struct CachedBloomSlab {
    guard: StoreGuard,
    payload: BloomCachedPayload,
}

impl DeepSizeOf for CachedBloomSlab {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match &self.payload {
            BloomCachedPayload::Transposed {
                bounds,
                has_null_bits,
                slab,
                ..
            } => {
                bounds.capacity() * std::mem::size_of::<ZoneBound>()
                    + has_null_bits.capacity()
                    + slab.capacity()
            }
            BloomCachedPayload::RowMajor { zones } => zones.deep_size_of_children(context),
        }
    }
}

impl CacheKey for BloomSlabCacheKey {
    type ValueType = CachedBloomSlab;

    fn key(&self) -> Cow<'_, str> {
        self.scope.key_string("slab").into()
    }

    fn type_name() -> &'static str {
        "BloomFilterTransposedSlab"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.bloomfilter.transposed-slab-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        self.scope.write_to_builder(builder);
    }
}

// ---------------------------------------------------------------------------
// Shared Circuit-Breaker & Live-Resize State
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct AdmissionState {
    initial_capacity_bytes: Option<usize>,
    initial_max_entry_bytes: Option<u64>,
    last_observed_capacity: AtomicU64,
    nonresident_slab_misses: AtomicU32,
}

impl AdmissionState {
    fn new(index_cache: &LanceCache) -> Self {
        let initial_capacity_bytes = index_cache.capacity_bytes();
        let initial_max_entry_bytes = index_cache.max_entry_bytes();
        Self {
            initial_capacity_bytes,
            initial_max_entry_bytes,
            last_observed_capacity: AtomicU64::new(encode_capacity(initial_capacity_bytes)),
            nonresident_slab_misses: AtomicU32::new(0),
        }
    }

    /// Query live cache capacity from `weak_cache`, detect runtime `Session` resizes
    /// (`set_capacity`), reset the nonresident breaker on resize, and compute effective
    /// `(live_capacity, effective_max_entry_bytes)`.
    fn live_limits(&self, weak_cache: &WeakLanceCache) -> Option<(Option<usize>, Option<u64>)> {
        if !weak_cache.is_enabled() {
            return None;
        }
        let live_cap = weak_cache.capacity_bytes();
        let encoded = encode_capacity(live_cap);
        let prev = self.last_observed_capacity.swap(encoded, Ordering::Relaxed);
        if prev != encoded {
            self.nonresident_slab_misses.store(0, Ordering::Relaxed);
        }

        let effective_max = if live_cap == self.initial_capacity_bytes {
            self.initial_max_entry_bytes
        } else {
            match (
                self.initial_capacity_bytes,
                self.initial_max_entry_bytes,
                live_cap,
            ) {
                // Proportional estimate when shard count is constant across `set_capacity`;
                // integer rounding and ~3% fixed-shard admission margins are additionally
                // guarded by the post-insert residency probe + circuit breaker.
                (Some(c0), Some(m0), Some(c1)) if c0 > 0 => {
                    Some(((u128::from(m0) * (c1 as u128)) / (c0 as u128)) as u64)
                }
                (_, _, Some(c1)) => Some(c1 as u64),
                _ => None,
            }
        };

        Some((live_cap, effective_max))
    }

    fn reset_breaker(&self) {
        self.nonresident_slab_misses.store(0, Ordering::Relaxed);
    }

    fn breaker_tripped(&self) -> bool {
        self.nonresident_slab_misses.load(Ordering::Relaxed) >= NONRESIDENT_BREAKER_THRESHOLD
    }

    fn record_residency(&self, resident: bool) {
        if resident {
            self.nonresident_slab_misses.store(0, Ordering::Relaxed);
        } else {
            self.nonresident_slab_misses.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[inline]
fn encode_capacity(cap: Option<usize>) -> u64 {
    cap.map_or(UNKNOWN_CAPACITY_SENTINEL, |c| c as u64)
}

// ---------------------------------------------------------------------------
// LazyBloomFilterData
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(super) struct LazyBloomFilterData {
    store: Option<Arc<dyn IndexStore>>,
    weak_cache: WeakLanceCache,
    scope: BloomCacheScope,
    store_guard: StoreGuard,
    admission: Arc<AdmissionState>,
    null_bitmap_buf_idx: Option<u32>,
    num_zones: usize,
    expected_filter_bytes: usize,
    read_batch_size: usize,
    max_array_length: usize,
}

impl DeepSizeOf for LazyBloomFilterData {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.store
            .as_ref()
            .map_or(0, |store| store.deep_size_of_children(context))
            + match &self.scope {
                BloomCacheScope::LanceStore { index_dir, .. } => index_dir.capacity(),
                BloomCacheScope::CustomInstance(_) => 0,
            }
    }
}

impl LazyBloomFilterData {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        store: Arc<dyn IndexStore>,
        index_cache: &LanceCache,
        null_bitmap_buf_idx: Option<u32>,
        num_zones: usize,
        expected_filter_bytes: usize,
        read_batch_size: usize,
        max_array_length: usize,
    ) -> Self {
        let (scope, store_guard) = BloomCacheScope::from_store(store.as_ref());
        let admission = Arc::new(AdmissionState::new(index_cache));
        Self {
            store: Some(store),
            weak_cache: WeakLanceCache::from(index_cache),
            scope,
            store_guard,
            admission,
            null_bitmap_buf_idx,
            num_zones,
            expected_filter_bytes,
            read_batch_size,
            max_array_length,
        }
    }

    fn store(&self) -> Result<&Arc<dyn IndexStore>> {
        self.store.as_ref().ok_or_else(|| {
            Error::internal("detached BloomFilter cache snapshot must be rebound before reading")
        })
    }

    pub(super) fn num_zones(&self) -> usize {
        self.num_zones
    }

    pub(super) fn io_parallelism(&self) -> usize {
        self.store
            .as_ref()
            .map_or(1, |store| store.io_parallelism())
    }

    /// Drop the request store before storing a snapshot in the index cache so
    /// cached entries never retain a request scheduler or caller metadata cache.
    pub(super) fn detach_store(&self) -> Self {
        Self {
            store: None,
            weak_cache: self.weak_cache.clone(),
            scope: self.scope.clone(),
            store_guard: self.store_guard.clone(),
            admission: self.admission.clone(),
            null_bitmap_buf_idx: self.null_bitmap_buf_idx,
            num_zones: self.num_zones,
            expected_filter_bytes: self.expected_filter_bytes,
            read_batch_size: self.read_batch_size,
            max_array_length: self.max_array_length,
        }
    }

    /// Read through `store` from now on. The scope and guard stay those of the
    /// store that loaded the index: they identify the cached filters, which
    /// every request for this index shares.
    pub(super) fn rebind(&self, store: Arc<dyn IndexStore>, cache: Option<&LanceCache>) -> Self {
        let (weak_cache, admission) = match cache {
            Some(c) if self.weak_cache.shares_backend_with(c) => {
                (WeakLanceCache::from(c), self.admission.clone())
            }
            Some(c) => (WeakLanceCache::from(c), Arc::new(AdmissionState::new(c))),
            None => (self.weak_cache.clone(), self.admission.clone()),
        };
        Self {
            store: Some(store),
            weak_cache,
            scope: self.scope.clone(),
            store_guard: self.store_guard.clone(),
            admission,
            null_bitmap_buf_idx: self.null_bitmap_buf_idx,
            num_zones: self.num_zones,
            expected_filter_bytes: self.expected_filter_bytes,
            read_batch_size: self.read_batch_size,
            max_array_length: self.max_array_length,
        }
    }

    #[cfg(test)]
    pub(super) fn has_null_bitmap(&self) -> bool {
        self.null_bitmap_buf_idx.is_some()
    }

    #[cfg(test)]
    pub(super) fn is_breaker_tripped(&self) -> bool {
        self.admission.breaker_tripped()
    }

    #[cfg(test)]
    pub(super) fn store_for_test(&self) -> Arc<dyn IndexStore> {
        self.store
            .as_ref()
            .expect("detached BloomFilter cache snapshot has no bound store")
            .clone()
    }

    #[cfg(test)]
    pub(super) async fn is_slab_resident_for_test(&self) -> bool {
        self.get_cached_slab_if_resident().await.is_some()
    }

    /// Bounded streaming chunk size (`<= 8 MiB`, `<= 256` rows, `<= read_batch_size`).
    fn stream_batch_rows(&self) -> usize {
        (TARGET_STREAM_BATCH_BYTES / self.expected_filter_bytes.max(32))
            .clamp(1, MAX_STREAM_BATCH_ROWS)
            .min(self.read_batch_size.max(1))
    }

    /// Exact checked entry-weight admission test against live cache limits.
    fn slab_weight_fits(&self, payload_bytes: usize, num_zones: usize) -> bool {
        let Some((live_cap, effective_max)) = self.admission.live_limits(&self.weak_cache) else {
            return false;
        };
        if self.admission.breaker_tripped() {
            return false;
        }
        let Some(entry_weight) =
            compute_slab_entry_weight(payload_bytes, num_zones, self.scope.approx_key_bytes())
        else {
            return false;
        };
        if let Some(max_entry) = effective_max
            && (entry_weight as u64) > max_entry
        {
            return false;
        }
        if let Some(cap) = live_cap
            && !entry_weight
                .checked_add(HANDLE_COEXISTENCE_RESERVE_BYTES)
                .is_some_and(|total| total <= cap)
        {
            return false;
        }
        true
    }

    /// Heuristic pre-open check using `expected_filter_bytes` (actual validated payload bytes
    /// are rechecked with checked arithmetic before allocating inside `load_cached_slab`).
    fn heuristic_slab_admissible(&self) -> bool {
        if self.num_zones == 0 {
            return false;
        }
        let Some(est_payload) = self.num_zones.checked_mul(self.expected_filter_bytes) else {
            return false;
        };
        self.slab_weight_fits(est_payload, self.num_zones)
    }

    async fn get_cached_slab_if_resident(&self) -> Option<Arc<CachedBloomSlab>> {
        let key = BloomSlabCacheKey {
            scope: self.scope.clone(),
        };
        let hit = self.weak_cache.get_with_key(&key).await?;
        hit.guard.matches(&self.store_guard).then_some(hit)
    }

    // -----------------------------------------------------------------------
    // Lazy Null Bitmap (0 explicit bloom_filter_data reads)
    // -----------------------------------------------------------------------

    pub(super) async fn load_null_rows(
        &self,
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<Option<Arc<RowAddrTreeMap>>> {
        let Some(buffer_index) = self.null_bitmap_buf_idx else {
            return Ok(None);
        };
        let key = BloomNullBitmapCacheKey {
            scope: self.scope.clone(),
            buffer_index,
        };
        if let Some(hit) = self.weak_cache.get_with_key(&key).await
            && hit.guard.matches(&self.store_guard)
        {
            if let Some(m) = metrics {
                m.record_index_cache_hit();
            }
            return Ok(Some(Arc::clone(&hit.rows)));
        }

        let store = self.store()?.clone();
        let guard = self.store_guard.clone();
        let loader = || async move {
            let file = store.open_index_file(BLOOMFILTER_FILENAME).await?;
            let bytes = file.read_global_buffer(buffer_index).await?;
            let rows = Arc::new(RowAddrTreeMap::deserialize_from(bytes.as_ref())?);
            Ok(CachedBloomNullBitmap { guard, rows })
        };

        let (entry, cache_hit) = if self.weak_cache.is_enabled() {
            // If an obsolete entry with a mismatched guard sat at this key (cannot happen while
            // Weak<Storage> reserves the address, checked defensively), overwrite via direct load.
            let res = self
                .weak_cache
                .get_or_insert_with_key_hit(key.clone(), loader)
                .await?;
            if res.0.guard.matches(&self.store_guard) {
                res
            } else {
                let fresh = Arc::new(self.load_null_bitmap_uncached(buffer_index).await?);
                self.weak_cache.insert_with_key(&key, fresh.clone()).await;
                (fresh, false)
            }
        } else {
            (
                Arc::new(self.load_null_bitmap_uncached(buffer_index).await?),
                false,
            )
        };

        if let Some(m) = metrics {
            if cache_hit {
                m.record_index_cache_hit();
            } else {
                m.record_index_cache_miss();
                m.record_part_load();
            }
        }
        Ok(Some(Arc::clone(&entry.rows)))
    }

    async fn load_null_bitmap_uncached(&self, buffer_index: u32) -> Result<CachedBloomNullBitmap> {
        let file = self.store()?.open_index_file(BLOOMFILTER_FILENAME).await?;
        let bytes = file.read_global_buffer(buffer_index).await?;
        let rows = Arc::new(RowAddrTreeMap::deserialize_from(bytes.as_ref())?);
        Ok(CachedBloomNullBitmap {
            guard: self.store_guard.clone(),
            rows,
        })
    }

    // -----------------------------------------------------------------------
    // Lazy Zone Metadata Only (0 explicit bloom_filter_data reads, zero slab duplication)
    // -----------------------------------------------------------------------

    pub(super) async fn load_zone_meta(&self) -> Result<Arc<CachedBloomZoneMeta>> {
        // 1. Reuse resident slab metadata first (0 GETs, zero duplicate BloomZoneMetaCacheKey!).
        if let Some(slab) = self.get_cached_slab_if_resident().await {
            return Ok(Arc::new(zone_meta_from_cached_slab(
                &slab,
                &self.store_guard,
            )));
        }

        // 2. Check standalone zone metadata cache entry.
        let key = BloomZoneMetaCacheKey {
            scope: self.scope.clone(),
        };
        if let Some(hit) = self.weak_cache.get_with_key(&key).await
            && hit.guard.matches(&self.store_guard)
        {
            return Ok(hit);
        }

        // 3. Project ONLY zone metadata columns (never requests `bloom_filter_data`).
        if !self.weak_cache.is_enabled() {
            return Ok(Arc::new(self.read_zone_meta_uncached().await?));
        }

        let store = self.store()?.clone();
        let guard = self.store_guard.clone();
        let entry = self
            .weak_cache
            .get_or_insert_with_key(key.clone(), move || async move {
                read_zone_meta_from_store(store.as_ref(), guard).await
            })
            .await?;

        if entry.guard.matches(&self.store_guard) {
            Ok(entry)
        } else {
            let fresh = Arc::new(self.read_zone_meta_uncached().await?);
            self.weak_cache.insert_with_key(&key, fresh.clone()).await;
            Ok(fresh)
        }
    }

    async fn read_zone_meta_uncached(&self) -> Result<CachedBloomZoneMeta> {
        read_zone_meta_from_store(self.store()?.as_ref(), self.store_guard.clone()).await
    }

    // -----------------------------------------------------------------------
    // Path 2: Cached Streaming Tiled Transposed Slab (with Checked Actual-Byte Sizing
    //         and Cross-Batch Heterogeneous Row-Major Fallback)
    // -----------------------------------------------------------------------

    async fn load_cached_slab(
        &self,
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<Option<Arc<CachedBloomSlab>>> {
        let key = BloomSlabCacheKey {
            scope: self.scope.clone(),
        };
        if let Some(hit) = self.weak_cache.get_with_key(&key).await
            && hit.guard.matches(&self.store_guard)
        {
            if let Some(m) = metrics {
                m.record_index_cache_hit();
            }
            return Ok(Some(hit));
        }

        if !self.heuristic_slab_admissible() {
            return Ok(None);
        }

        let store = self.store()?.clone();
        let guard = self.store_guard.clone();
        let weak_cache = self.weak_cache.clone();
        let admission = self.admission.clone();
        let key_bytes = self.scope.approx_key_bytes();
        let num_zones = self.num_zones;
        let read_batch_size = self.read_batch_size;
        let stream_batch_rows = self.stream_batch_rows();
        let max_array_length = self.max_array_length;

        let res = self
            .weak_cache
            .get_or_insert_with_key_hit(key.clone(), move || async move {
                stream_and_transpose_slab(
                    store.as_ref(),
                    guard,
                    &weak_cache,
                    &admission,
                    key_bytes,
                    num_zones,
                    read_batch_size,
                    stream_batch_rows,
                    max_array_length,
                )
                .await
            })
            .await;

        let (slab, cache_hit) = match res {
            Ok((entry, hit)) if entry.guard.matches(&self.store_guard) => (entry, hit),
            Ok(_) => {
                // Defensive overwrite if guard mismatched.
                let fresh = match stream_and_transpose_slab(
                    self.store()?.as_ref(),
                    self.store_guard.clone(),
                    &self.weak_cache,
                    &self.admission,
                    self.scope.approx_key_bytes(),
                    self.num_zones,
                    self.read_batch_size,
                    self.stream_batch_rows(),
                    self.max_array_length,
                )
                .await
                {
                    Ok(v) => Arc::new(v),
                    Err(e) if is_slab_not_admissible_err(&e) => return Ok(None),
                    Err(e) => return Err(e),
                };
                self.weak_cache.insert_with_key(&key, fresh.clone()).await;
                (fresh, false)
            }
            Err(e) if is_slab_not_admissible_err(&e) => return Ok(None),
            Err(e) => return Err(e),
        };

        if let Some(m) = metrics {
            if cache_hit {
                m.record_index_cache_hit();
            } else {
                m.record_index_cache_miss();
                m.record_part_load();
            }
        }

        // Post-insert residency check: detects unknown-capacity backends, ~3% fixed-shard
        // QuickCache admission limits, or eviction storms so queries fall back cleanly to Path 1.
        if !cache_hit {
            let resident = self
                .weak_cache
                .get_with_key(&key)
                .await
                .is_some_and(|e| e.guard.matches(&self.store_guard));
            self.admission.record_residency(resident);
        }

        Ok(Some(slab))
    }

    // -----------------------------------------------------------------------
    // Real prewarm()
    // -----------------------------------------------------------------------

    pub(super) async fn prewarm(&self) -> Result<()> {
        if !self.weak_cache.is_enabled() {
            return Ok(());
        }
        // Explicit prewarm resets any previous nonresident breaker.
        self.admission.reset_breaker();

        let slab_loaded = if self.num_zones > 0 {
            self.load_cached_slab(None).await?.is_some()
        } else {
            false
        };
        // Only load standalone zone metadata if the slab was not admitted (avoids duplicating
        // bounds + has_null_bits already resident inside CachedBloomSlab!).
        if !slab_loaded && self.num_zones > 0 {
            let _ = self.load_zone_meta().await?;
        }
        if self.null_bitmap_buf_idx.is_some() {
            let _ = self.load_null_rows(None).await?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Search & Fragment Pruning (Path 1 Streaming + Path 2 Cached Transposed)
    // -----------------------------------------------------------------------

    pub(super) async fn search(
        &self,
        query: &BloomFilterQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        if let BloomFilterQuery::IsNull() = query {
            if let Some(null_rows) = self.load_null_rows(Some(metrics)).await? {
                return Ok(SearchResult::exact(null_rows.as_ref().clone()));
            }
            let meta = self.load_zone_meta().await?;
            metrics.record_comparisons(meta.bounds.len());
            return Ok(SearchResult::at_most(zones_from_null_bits(
                &meta.bounds,
                &meta.has_null_bits,
            )));
        }

        if self.num_zones == 0 {
            return Ok(SearchResult::at_most(RowAddrTreeMap::new()));
        }

        // Metadata-only fast paths (0 explicit bloom_filter_data reads):
        // - `Equals(NULL)`
        // - `IsIn` of `DataType::Null`
        if is_metadata_only_query(query) {
            let meta = self.load_zone_meta().await?;
            metrics.record_comparisons(meta.bounds.len());
            if let BloomFilterQuery::IsIn(values) = query
                && values.is_empty()
            {
                return Ok(SearchResult::at_most(RowAddrTreeMap::new()));
            }
            return Ok(SearchResult::at_most(zones_from_null_bits(
                &meta.bounds,
                &meta.has_null_bits,
            )));
        }

        // Path 2: Cached transposed slab (when admissible under live QuickCache/Moka limits).
        if let Some(cached) = self.load_cached_slab(Some(metrics)).await? {
            return eval_search_on_cached_slab(&cached.payload, query, metrics);
        }

        // Path 1: Zero-transpose streaming in-place probe (cold Session(0,0), undersized cache,
        // or tripped nonresident circuit breaker).
        self.search_streaming(query, metrics).await
    }

    pub(super) async fn candidate_fragment_ids(
        &self,
        query: &BloomFilterQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<RoaringBitmap> {
        if let BloomFilterQuery::IsNull() = query {
            if let Some(null_rows) = self.load_null_rows(Some(metrics)).await? {
                return Ok(null_rows.iter().map(|(&id, _)| id).collect());
            }
            let meta = self.load_zone_meta().await?;
            return fragments_from_null_bits(&meta.bounds, &meta.has_null_bits, metrics);
        }

        if self.num_zones == 0 {
            return Ok(RoaringBitmap::new());
        }

        if is_metadata_only_query(query) {
            let meta = self.load_zone_meta().await?;
            if let BloomFilterQuery::IsIn(values) = query
                && values.is_empty()
            {
                return Ok(RoaringBitmap::new());
            }
            return fragments_from_null_bits(&meta.bounds, &meta.has_null_bits, metrics);
        }

        if let Some(cached) = self.load_cached_slab(Some(metrics)).await? {
            return eval_fragments_on_cached_slab(&cached.payload, query, metrics);
        }

        self.candidate_fragment_ids_streaming(query, metrics).await
    }

    async fn search_streaming(
        &self,
        query: &BloomFilterQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        let index_file = self.store()?.open_index_file(BLOOMFILTER_FILENAME).await?;
        let total_rows = index_file.num_rows();
        let stream_rows = self.stream_batch_rows();
        let mut probe = BloomFilterProbe::new(query);
        let mut row_addrs = RowAddrTreeMap::new();
        let mut comparisons = 0usize;

        for start in (0..total_rows).step_by(self.read_batch_size) {
            let end = (start + self.read_batch_size).min(total_rows);
            let mut stream = index_file
                .read_range_stream(start..end, None, stream_rows as u64, 1)
                .await?;
            while let Some(batch) = stream.try_next().await? {
                if batch.num_rows() == 0 {
                    continue;
                }
                let cols = extract_validated_batch_columns(&batch, self.max_array_length)?;
                for row in 0..batch.num_rows() {
                    let raw = validate_raw_filter_row(cols.data, row)?;
                    comparisons += 1;
                    if probe.matches_raw(cols.has_null.value(row), raw)? {
                        let bound = ZoneBound {
                            fragment_id: cols.frag.value(row),
                            start: cols.start.value(row),
                            length: cols.len.value(row) as usize,
                        };
                        insert_zone_bound(&mut row_addrs, &bound);
                    }
                }
            }
        }
        metrics.record_comparisons(comparisons);
        Ok(SearchResult::at_most(row_addrs))
    }

    async fn candidate_fragment_ids_streaming(
        &self,
        query: &BloomFilterQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<RoaringBitmap> {
        let index_file = self.store()?.open_index_file(BLOOMFILTER_FILENAME).await?;
        let total_rows = index_file.num_rows();
        let stream_rows = self.stream_batch_rows();
        let mut probe = BloomFilterProbe::new(query);
        let mut frags = RoaringBitmap::new();
        let mut comparisons = 0usize;

        for start in (0..total_rows).step_by(self.read_batch_size) {
            let end = (start + self.read_batch_size).min(total_rows);
            let mut stream = index_file
                .read_range_stream(start..end, None, stream_rows as u64, 1)
                .await?;
            while let Some(batch) = stream.try_next().await? {
                if batch.num_rows() == 0 {
                    continue;
                }
                let cols = extract_validated_batch_columns(&batch, self.max_array_length)?;
                for row in 0..batch.num_rows() {
                    let raw = validate_raw_filter_row(cols.data, row)?;
                    let frag_u64 = cols.frag.value(row);
                    let frag_u32 = u32::try_from(frag_u64).map_err(|_| {
                        Error::invalid_input(format!("Invalid zone fragment ID {frag_u64}"))
                    })?;
                    let len = cols.len.value(row) as usize;
                    // Exact Stock fragment-level short-circuiting: once a fragment matches
                    // (or zone has length 0), skip probing that zone.
                    if len != 0 && !frags.contains(frag_u32) {
                        comparisons += 1;
                        if probe.matches_raw(cols.has_null.value(row), raw)? {
                            frags.insert(frag_u32);
                        }
                    }
                }
            }
        }
        metrics.record_comparisons(comparisons);
        Ok(frags)
    }

    // -----------------------------------------------------------------------
    // Maintenance Materialization (always materializes independent null_bitmap!)
    // -----------------------------------------------------------------------

    pub(super) async fn emit_merge_zones(
        &self,
        fragments: &roaring::RoaringBitmap,
        writer: &mut super::BloomFilterBatchWriter,
        target_batch_bytes: usize,
    ) -> Result<()> {
        let index_file = self.store()?.open_index_file(BLOOMFILTER_FILENAME).await?;
        let total_rows = index_file.num_rows();
        let stream_rows = self.stream_batch_rows();
        for start in (0..total_rows).step_by(self.read_batch_size) {
            let end = (start + self.read_batch_size).min(total_rows);
            let mut data = index_file
                .read_range_stream(start..end, None, stream_rows as u64, 1)
                .await?;
            while let Some(batch) = data.try_next().await? {
                for zone in BloomFilterIndex::try_from_serialized(batch, self.max_array_length)? {
                    if u32::try_from(zone.bound.fragment_id).is_ok_and(|f| fragments.contains(f)) {
                        writer.emit(zone).await?;
                        if writer.current_bytes >= target_batch_bytes {
                            writer.flush().await?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) async fn has_no_values(&self) -> Result<bool> {
        let file = self.store()?.open_index_file(BLOOMFILTER_FILENAME).await?;
        for start in (0..self.num_zones).step_by(self.read_batch_size) {
            let end = (start + self.read_batch_size).min(self.num_zones);
            let mut batches = file
                .read_range_stream(start..end, None, self.stream_batch_rows() as u64, 1)
                .await?;
            while let Some(batch) = batches.try_next().await? {
                for zone in BloomFilterIndex::try_from_serialized(batch, self.max_array_length)? {
                    if zone.bloom_filter.to_bytes().iter().any(|&byte| byte != 0) {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    pub(super) async fn materialize_for_maintenance(
        &self,
    ) -> Result<(Vec<BloomFilterStatistics>, Option<RowAddrTreeMap>)> {
        // Always materialize the independent null_bitmap even when the slab hits in cache.
        let null_rows = self
            .load_null_rows(None)
            .await?
            .map(|arc| arc.as_ref().clone());

        if let Some(cached) = self.get_cached_slab_if_resident().await {
            let zones = reconstruct_zones_from_cached_slab(&cached.payload)?;
            return Ok((zones, null_rows));
        }

        let index_file = self.store()?.open_index_file(BLOOMFILTER_FILENAME).await?;
        let total_rows = index_file.num_rows();
        let stream_rows = self.stream_batch_rows();
        let mut zones = Vec::with_capacity(total_rows);
        for start in (0..total_rows).step_by(self.read_batch_size) {
            let end = (start + self.read_batch_size).min(total_rows);
            let mut bloom_data = index_file
                .read_range_stream(start..end, None, stream_rows as u64, 1)
                .await?;
            while let Some(batch) = bloom_data.try_next().await? {
                zones.extend(BloomFilterIndex::try_from_serialized(
                    batch,
                    self.max_array_length,
                )?);
            }
        }
        Ok((zones, null_rows))
    }
}

// ---------------------------------------------------------------------------
// Internal Streaming Transpose & Evaluation Helpers
// ---------------------------------------------------------------------------

struct ValidatedBatchCols<'a> {
    frag: &'a UInt64Array,
    start: &'a UInt64Array,
    len: &'a UInt64Array,
    has_null: &'a BooleanArray,
    data: &'a BinaryArray,
}

fn extract_validated_batch_columns(
    batch: &RecordBatch,
    max_array_length: usize,
) -> Result<ValidatedBatchCols<'_>> {
    let frag = batch
        .column_by_name("fragment_id")
        .ok_or_else(|| Error::invalid_input("BloomFilterIndex: missing 'fragment_id' column"))?
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| {
            Error::invalid_input("BloomFilterIndex: 'fragment_id' column is not UInt64")
        })?;
    let start = batch
        .column_by_name("zone_start")
        .ok_or_else(|| Error::invalid_input("BloomFilterIndex: missing 'zone_start' column"))?
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| {
            Error::invalid_input("BloomFilterIndex: 'zone_start' column is not UInt64")
        })?;
    let len = batch
        .column_by_name("zone_length")
        .ok_or_else(|| Error::invalid_input("BloomFilterIndex: missing 'zone_length' column"))?
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| {
            Error::invalid_input("BloomFilterIndex: 'zone_length' column is not UInt64")
        })?;
    let has_null = batch
        .column_by_name("has_null")
        .ok_or_else(|| Error::invalid_input("BloomFilterIndex: missing 'has_null' column"))?
        .as_any()
        .downcast_ref::<BooleanArray>()
        .ok_or_else(|| {
            Error::invalid_input("BloomFilterIndex: 'has_null' column is not Boolean")
        })?;
    let data = batch
        .column_by_name("bloom_filter_data")
        .ok_or_else(|| {
            Error::invalid_input("BloomFilterIndex: missing 'bloom_filter_data' column")
        })?
        .as_any()
        .downcast_ref::<BinaryArray>()
        .ok_or_else(|| {
            Error::invalid_input("BloomFilterIndex: 'bloom_filter_data' column is not Binary")
        })?;

    // Enforce the i32-offset cap on read, matching Stock `try_from_serialized`.
    let offsets = data.offsets();
    let total_bytes = (offsets[data.len()] - offsets[0]) as usize;
    if total_bytes > max_array_length {
        return Err(Error::invalid_input(format!(
            "Serialized bloom filter batch size {} exceeds max supported batch bytes {}",
            total_bytes, max_array_length
        )));
    }

    Ok(ValidatedBatchCols {
        frag,
        start,
        len,
        has_null,
        data,
    })
}

#[inline]
fn validate_raw_filter_row(data: &BinaryArray, row: usize) -> Result<&[u8]> {
    if !data.is_valid(row) {
        return Err(Error::invalid_input(
            "BloomFilterIndex: bloom_filter_data contains null value",
        ));
    }
    let raw = data.value(row);
    if raw.is_empty() {
        return Err(Error::invalid_input(
            "Failed to deserialize bloom filter: Bitset must contain at least one 32-byte block",
        ));
    }
    if !raw.len().is_multiple_of(32) {
        return Err(Error::invalid_input(format!(
            "Failed to deserialize bloom filter: Bitset length must be a multiple of 32, got {}",
            raw.len()
        )));
    }
    Ok(raw)
}

fn compute_slab_entry_weight(
    payload_bytes: usize,
    num_zones: usize,
    key_bytes: usize,
) -> Option<usize> {
    let bounds_bytes = num_zones.checked_mul(std::mem::size_of::<ZoneBound>())?;
    let null_bits_bytes = num_zones.div_ceil(8);
    payload_bytes
        .checked_add(bounds_bytes)?
        .checked_add(null_bits_bytes)?
        .checked_add(std::mem::size_of::<CachedBloomSlab>())?
        .checked_add(key_bytes)
}

fn compute_row_major_entry_weight(
    cumulative_payload_bytes: usize,
    num_zones: usize,
    key_bytes: usize,
) -> Option<usize> {
    let vec_bytes = num_zones.checked_mul(std::mem::size_of::<BloomFilterStatistics>())?;
    cumulative_payload_bytes
        .checked_add(vec_bytes)?
        .checked_add(std::mem::size_of::<CachedBloomSlab>())?
        .checked_add(key_bytes)
}

fn check_entry_weight_admissible(
    actual_weight: usize,
    admission: &AdmissionState,
    weak_cache: &WeakLanceCache,
) -> Result<()> {
    let Some((live_cap, effective_max)) = admission.live_limits(weak_cache) else {
        return Err(Error::invalid_input(format!(
            "{SLAB_NOT_ADMISSIBLE_ERR_PREFIX} cache disabled"
        )));
    };
    let fits_max = effective_max.is_none_or(|m| (actual_weight as u64) <= m);
    let fits_cap = live_cap.is_none_or(|c| {
        actual_weight
            .checked_add(HANDLE_COEXISTENCE_RESERVE_BYTES)
            .is_some_and(|t| t <= c)
    });
    if !fits_max || !fits_cap {
        return Err(Error::invalid_input(format!(
            "{SLAB_NOT_ADMISSIBLE_ERR_PREFIX} actual weight {actual_weight} exceeds live cache limits"
        )));
    }
    Ok(())
}

fn is_slab_not_admissible_err(err: &Error) -> bool {
    err.to_string().contains(SLAB_NOT_ADMISSIBLE_ERR_PREFIX)
}

#[inline]
fn is_metadata_only_query(query: &BloomFilterQuery) -> bool {
    match query {
        BloomFilterQuery::IsNull() => true,
        BloomFilterQuery::Equals(target) => target.is_null(),
        BloomFilterQuery::IsIn(values) => matches!(values.data_type(), DataType::Null),
    }
}

#[allow(clippy::too_many_arguments)]
async fn stream_and_transpose_slab(
    store: &dyn IndexStore,
    guard: StoreGuard,
    weak_cache: &WeakLanceCache,
    admission: &AdmissionState,
    key_bytes: usize,
    expected_num_zones: usize,
    read_batch_size: usize,
    stream_batch_rows: usize,
    max_array_length: usize,
) -> Result<CachedBloomSlab> {
    let index_file = store.open_index_file(BLOOMFILTER_FILENAME).await?;
    let total_rows = index_file.num_rows();
    if total_rows == 0 {
        return Ok(CachedBloomSlab {
            guard,
            payload: BloomCachedPayload::Transposed {
                num_zones: 0,
                num_blocks_per_zone: 0,
                bounds: Vec::new(),
                has_null_bits: Vec::new(),
                slab: Vec::new(),
            },
        });
    }

    let capacity_zones = total_rows.max(expected_num_zones);
    let mut bounds = Vec::with_capacity(capacity_zones);
    let mut has_null_bits = vec![0_u8; capacity_zones.div_ceil(8)];
    let mut slab: Option<(usize, usize, Vec<u8>)> = None; // (filter_bytes, num_blocks, data)
    let mut row_major: Option<Vec<BloomFilterStatistics>> = None;
    let mut cumulative_row_major_bytes = 0usize;
    let mut global_z = 0usize;

    for start in (0..total_rows).step_by(read_batch_size) {
        let end = (start + read_batch_size).min(total_rows);
        let mut stream = index_file
            .read_range_stream(start..end, None, stream_batch_rows as u64, 2)
            .await?;
        while let Some(batch) = stream.try_next().await? {
            let batch_rows = batch.num_rows();
            if batch_rows == 0 {
                continue;
            }
            let cols = extract_validated_batch_columns(&batch, max_array_length)?;

            // Validate every row in this batch first (and detect first-row actual filter length,
            // exact batch payload bytes, and any heterogeneous length mismatch).
            let mut batch_homogeneous_len: Option<usize> = None;
            let mut heterogeneous_in_batch = false;
            let mut batch_payload_bytes = 0usize;
            for row in 0..batch_rows {
                let raw = validate_raw_filter_row(cols.data, row)?;
                batch_payload_bytes =
                    batch_payload_bytes.checked_add(raw.len()).ok_or_else(|| {
                        Error::invalid_input(format!(
                            "{SLAB_NOT_ADMISSIBLE_ERR_PREFIX} payload size overflow"
                        ))
                    })?;
                match batch_homogeneous_len {
                    None => batch_homogeneous_len = Some(raw.len()),
                    Some(prev) if prev != raw.len() => heterogeneous_in_batch = true,
                    Some(_) => {}
                }
            }
            let first_len = batch_homogeneous_len.unwrap();

            // Initialize slab on the very first non-empty batch using ACTUAL validated bytes
            // (never assuming metadata params match payload!), rechecking live cache admission
            // with checked arithmetic BEFORE allocating!
            if slab.is_none() && row_major.is_none() {
                if heterogeneous_in_batch {
                    let actual_weight =
                        compute_row_major_entry_weight(batch_payload_bytes, total_rows, key_bytes)
                            .ok_or_else(|| {
                                Error::invalid_input(format!(
                                    "{SLAB_NOT_ADMISSIBLE_ERR_PREFIX} weight overflow"
                                ))
                            })?;
                    check_entry_weight_admissible(actual_weight, admission, weak_cache)?;
                    row_major = Some(Vec::with_capacity(total_rows));
                } else {
                    let Some(actual_payload_bytes) = total_rows.checked_mul(first_len) else {
                        return Err(Error::invalid_input(format!(
                            "{SLAB_NOT_ADMISSIBLE_ERR_PREFIX} payload size overflow"
                        )));
                    };
                    let Some(actual_weight) =
                        compute_slab_entry_weight(actual_payload_bytes, total_rows, key_bytes)
                    else {
                        return Err(Error::invalid_input(format!(
                            "{SLAB_NOT_ADMISSIBLE_ERR_PREFIX} weight overflow"
                        )));
                    };
                    check_entry_weight_admissible(actual_weight, admission, weak_cache)?;
                    let num_blocks = first_len / 32;
                    slab = Some((first_len, num_blocks, vec![0_u8; actual_payload_bytes]));
                }
            }

            // If we already have a transposed slab, check if this batch introduces a different
            // valid filter length; if so, check cumulative actual weight BEFORE reconstructing
            // ALL 0..global_z previously transposed rows into `row_major` so oversized legacy
            // files fall back to streaming instead of bypassing cache admission!
            if let Some((expected_len, _, _)) = &slab
                && (heterogeneous_in_batch || first_len != *expected_len)
            {
                let (prev_len, prev_blocks, prev_slab) = slab.take().unwrap();
                let prev_payload_bytes = global_z.checked_mul(prev_len).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "{SLAB_NOT_ADMISSIBLE_ERR_PREFIX} payload size overflow"
                    ))
                })?;
                let next_payload_bytes = prev_payload_bytes
                    .checked_add(batch_payload_bytes)
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "{SLAB_NOT_ADMISSIBLE_ERR_PREFIX} payload size overflow"
                        ))
                    })?;
                let actual_weight =
                    compute_row_major_entry_weight(next_payload_bytes, total_rows, key_bytes)
                        .ok_or_else(|| {
                            Error::invalid_input(format!(
                                "{SLAB_NOT_ADMISSIBLE_ERR_PREFIX} weight overflow"
                            ))
                        })?;
                check_entry_weight_admissible(actual_weight, admission, weak_cache)?;
                let reconstructed = reconstruct_zones_from_transposed(
                    &bounds,
                    &has_null_bits,
                    &prev_slab,
                    total_rows,
                    global_z,
                    prev_blocks,
                )?;
                cumulative_row_major_bytes = prev_payload_bytes;
                row_major = Some(reconstructed);
            }

            if let Some(zones) = row_major.as_mut() {
                let next_payload_bytes = cumulative_row_major_bytes
                    .checked_add(batch_payload_bytes)
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "{SLAB_NOT_ADMISSIBLE_ERR_PREFIX} payload size overflow"
                        ))
                    })?;
                let actual_weight =
                    compute_row_major_entry_weight(next_payload_bytes, total_rows, key_bytes)
                        .ok_or_else(|| {
                            Error::invalid_input(format!(
                                "{SLAB_NOT_ADMISSIBLE_ERR_PREFIX} weight overflow"
                            ))
                        })?;
                check_entry_weight_admissible(actual_weight, admission, weak_cache)?;

                for row in 0..batch_rows {
                    let raw = cols.data.value(row);
                    let bloom_filter = Sbbf::new(raw).map_err(|e| {
                        Error::invalid_input(format!("Failed to deserialize bloom filter: {e}"))
                    })?;
                    zones.push(BloomFilterStatistics {
                        bound: ZoneBound {
                            fragment_id: cols.frag.value(row),
                            start: cols.start.value(row),
                            length: cols.len.value(row) as usize,
                        },
                        has_null: cols.has_null.value(row),
                        bloom_filter,
                    });
                    cumulative_row_major_bytes += raw.len();
                    global_z += 1;
                }
            } else if let Some((_, num_blocks, slab_buf)) = slab.as_mut() {
                // Record bounds & has_null bits for this batch.
                for row in 0..batch_rows {
                    let z = global_z + row;
                    bounds.push(ZoneBound {
                        fragment_id: cols.frag.value(row),
                        start: cols.start.value(row),
                        length: cols.len.value(row) as usize,
                    });
                    if cols.has_null.value(row) {
                        has_null_bits[z / 8] |= 1_u8 << (z % 8);
                    }
                }

                transpose_batch_into_slab(
                    cols.data,
                    batch_rows,
                    global_z,
                    total_rows,
                    *num_blocks,
                    slab_buf,
                );
                global_z += batch_rows;
            }
        }
    }

    if let Some(zones) = row_major {
        return Ok(CachedBloomSlab {
            guard,
            payload: BloomCachedPayload::RowMajor { zones },
        });
    }

    let (_, num_blocks_per_zone, mut slab_buf) = slab.unwrap_or((0, 0, Vec::new()));
    if global_z != total_rows {
        // Defensive compaction if file returned fewer rows than `num_rows()`.
        let mut compact = vec![0_u8; num_blocks_per_zone * global_z * 32];
        let old_slice = total_rows * 32;
        let new_slice = global_z * 32;
        for b in 0..num_blocks_per_zone {
            compact[b * new_slice..(b + 1) * new_slice]
                .copy_from_slice(&slab_buf[b * old_slice..b * old_slice + new_slice]);
        }
        slab_buf = compact;
        has_null_bits.truncate(global_z.div_ceil(8));
    }

    Ok(CachedBloomSlab {
        guard,
        payload: BloomCachedPayload::Transposed {
            num_zones: global_z,
            num_blocks_per_zone,
            bounds,
            has_null_bits,
            slab: slab_buf,
        },
    })
}

/// Cache-tiled (`8x8` block/zone L1 tile) transpose from an Arrow `BinaryArray` batch into
/// the contiguous `[num_blocks][total_rows * 32]` slab.
///
/// Splits the slab into disjoint block bands (`64` blocks per band) and executes in parallel
/// via `rayon` for large payloads (`num_blocks >= 64 && batch_rows >= 32`) so both the memory
/// copies and first-touch OS page faults scale across cores while avoiding power-of-two L1d
/// set aliasing on 32 KiB filters.
fn transpose_batch_into_slab(
    data: &BinaryArray,
    batch_rows: usize,
    global_z: usize,
    total_rows: usize,
    num_blocks: usize,
    slab_buf: &mut [u8],
) {
    if batch_rows == 0 || num_blocks == 0 {
        return;
    }
    const BLOCK_BAND: usize = 64;
    const BLOCK_TILE: usize = 8;
    const ZONE_TILE: usize = 8;

    let slice_bytes = total_rows * 32;
    let band_bytes = slice_bytes * BLOCK_BAND;

    let transpose_band = |band_idx: usize, band_buf: &mut [u8]| {
        let b_start = band_idx * BLOCK_BAND;
        let band_blocks = band_buf.len() / slice_bytes;
        let mut tile = [[0_u8; 32]; BLOCK_TILE * ZONE_TILE];

        for b_rel in (0..band_blocks).step_by(BLOCK_TILE) {
            let bt = (band_blocks - b_rel).min(BLOCK_TILE);
            let src_base = (b_start + b_rel) * 32;
            for z0 in (0..batch_rows).step_by(ZONE_TILE) {
                let zt = (batch_rows - z0).min(ZONE_TILE);
                for lz in 0..zt {
                    let src = data.value(z0 + lz);
                    for lb in 0..bt {
                        let off = src_base + lb * 32;
                        tile[lb * ZONE_TILE + lz].copy_from_slice(&src[off..off + 32]);
                    }
                }
                let dst_z_off = (global_z + z0) * 32;
                for lb in 0..bt {
                    let dst_off = (b_rel + lb) * slice_bytes + dst_z_off;
                    let dst = &mut band_buf[dst_off..dst_off + zt * 32];
                    for lz in 0..zt {
                        dst[lz * 32..lz * 32 + 32].copy_from_slice(&tile[lb * ZONE_TILE + lz]);
                    }
                }
            }
        }
    };

    if num_blocks >= BLOCK_BAND && batch_rows >= 32 {
        slab_buf
            .par_chunks_mut(band_bytes)
            .enumerate()
            .for_each(|(band_idx, band_buf)| transpose_band(band_idx, band_buf));
    } else {
        slab_buf
            .chunks_mut(band_bytes)
            .enumerate()
            .for_each(|(band_idx, band_buf)| transpose_band(band_idx, band_buf));
    }
}

async fn read_zone_meta_from_store(
    store: &dyn IndexStore,
    guard: StoreGuard,
) -> Result<CachedBloomZoneMeta> {
    let file = store.open_index_file(BLOOMFILTER_FILENAME).await?;
    let num_rows = file.num_rows();
    if num_rows == 0 {
        return Ok(CachedBloomZoneMeta {
            guard,
            bounds: Vec::new(),
            has_null_bits: Vec::new(),
        });
    }
    let batch = file
        .read_range(
            0..num_rows,
            Some(&["fragment_id", "zone_start", "zone_length", "has_null"]),
        )
        .await?;
    let frag_col = batch
        .column_by_name("fragment_id")
        .and_then(|c| c.as_any().downcast_ref::<UInt64Array>())
        .ok_or_else(|| Error::invalid_input("BloomFilterIndex: missing 'fragment_id' column"))?;
    let start_col = batch
        .column_by_name("zone_start")
        .and_then(|c| c.as_any().downcast_ref::<UInt64Array>())
        .ok_or_else(|| Error::invalid_input("BloomFilterIndex: missing 'zone_start' column"))?;
    let len_col = batch
        .column_by_name("zone_length")
        .and_then(|c| c.as_any().downcast_ref::<UInt64Array>())
        .ok_or_else(|| Error::invalid_input("BloomFilterIndex: missing 'zone_length' column"))?;
    let null_col = batch
        .column_by_name("has_null")
        .and_then(|c| c.as_any().downcast_ref::<BooleanArray>())
        .ok_or_else(|| Error::invalid_input("BloomFilterIndex: missing 'has_null' column"))?;

    let mut bounds = Vec::with_capacity(num_rows);
    let mut has_null_bits = vec![0_u8; num_rows.div_ceil(8)];
    for i in 0..num_rows {
        bounds.push(ZoneBound {
            fragment_id: frag_col.value(i),
            start: start_col.value(i),
            length: len_col.value(i) as usize,
        });
        if null_col.value(i) {
            has_null_bits[i / 8] |= 1_u8 << (i % 8);
        }
    }
    Ok(CachedBloomZoneMeta {
        guard,
        bounds,
        has_null_bits,
    })
}

fn zone_meta_from_cached_slab(slab: &CachedBloomSlab, guard: &StoreGuard) -> CachedBloomZoneMeta {
    match &slab.payload {
        BloomCachedPayload::Transposed {
            bounds,
            has_null_bits,
            ..
        } => CachedBloomZoneMeta {
            guard: guard.clone(),
            bounds: bounds.clone(),
            has_null_bits: has_null_bits.clone(),
        },
        BloomCachedPayload::RowMajor { zones } => {
            let mut bounds = Vec::with_capacity(zones.len());
            let mut has_null_bits = vec![0_u8; zones.len().div_ceil(8)];
            for (i, z) in zones.iter().enumerate() {
                bounds.push(z.bound.clone());
                if z.has_null {
                    has_null_bits[i / 8] |= 1_u8 << (i % 8);
                }
            }
            CachedBloomZoneMeta {
                guard: guard.clone(),
                bounds,
                has_null_bits,
            }
        }
    }
}

fn reconstruct_zones_from_transposed(
    bounds: &[ZoneBound],
    has_null_bits: &[u8],
    slab: &[u8],
    slab_zone_stride: usize,
    populated_zones: usize,
    num_blocks: usize,
) -> Result<Vec<BloomFilterStatistics>> {
    let slice_bytes = slab_zone_stride * 32;
    let mut zones = Vec::with_capacity(slab_zone_stride.max(populated_zones));
    let mut filter_buf = vec![0_u8; num_blocks * 32];
    for (z, bound) in bounds.iter().take(populated_zones).enumerate() {
        let z_off = z * 32;
        for b in 0..num_blocks {
            let src_off = b * slice_bytes + z_off;
            filter_buf[b * 32..b * 32 + 32].copy_from_slice(&slab[src_off..src_off + 32]);
        }
        let bloom_filter = Sbbf::new(&filter_buf).map_err(|e| {
            Error::invalid_input(format!("Failed to reconstruct bloom filter: {e}"))
        })?;
        let has_null = (has_null_bits[z / 8] & (1_u8 << (z % 8))) != 0;
        zones.push(BloomFilterStatistics {
            bound: bound.clone(),
            has_null,
            bloom_filter,
        });
    }
    Ok(zones)
}

fn reconstruct_zones_from_cached_slab(
    payload: &BloomCachedPayload,
) -> Result<Vec<BloomFilterStatistics>> {
    match payload {
        BloomCachedPayload::RowMajor { zones } => Ok(zones.clone()),
        BloomCachedPayload::Transposed {
            num_zones,
            num_blocks_per_zone,
            bounds,
            has_null_bits,
            slab,
        } => reconstruct_zones_from_transposed(
            bounds,
            has_null_bits,
            slab,
            *num_zones,
            *num_zones,
            *num_blocks_per_zone,
        ),
    }
}

fn eval_search_on_cached_slab(
    payload: &BloomCachedPayload,
    query: &BloomFilterQuery,
    metrics: &dyn MetricsCollector,
) -> Result<SearchResult> {
    match payload {
        BloomCachedPayload::RowMajor { zones } => {
            let mut probe = BloomFilterProbe::new(query);
            super::search_zones(zones, metrics, |block| probe.matches(block))
        }
        BloomCachedPayload::Transposed {
            num_zones,
            num_blocks_per_zone,
            bounds,
            has_null_bits,
            slab,
        } => {
            let z = *num_zones;
            if z == 0 {
                return Ok(SearchResult::at_most(RowAddrTreeMap::new()));
            }
            let nb = *num_blocks_per_zone;
            let slice_bytes = z * 32;
            let mut matched = vec![0_u8; z.div_ceil(8)];

            match query {
                BloomFilterQuery::IsNull() => {
                    metrics.record_comparisons(z);
                    return Ok(SearchResult::at_most(zones_from_null_bits(
                        bounds,
                        has_null_bits,
                    )));
                }
                BloomFilterQuery::Equals(target) => {
                    let Some(hash) = hash_scalar_value(target)? else {
                        metrics.record_comparisons(z);
                        return Ok(SearchResult::at_most(zones_from_null_bits(
                            bounds,
                            has_null_bits,
                        )));
                    };
                    let b = block_index_for_hash(hash, nb);
                    let mask = block_mask_words(hash as u32);
                    probe_transposed_slice(
                        &slab[b * slice_bytes..(b + 1) * slice_bytes],
                        z,
                        &[mask],
                        &mut matched,
                    );
                    metrics.record_comparisons(z);
                }
                BloomFilterQuery::IsIn(values) if is_supported_in_data_type(values.data_type()) => {
                    // Probe values lazily in encounter order across contiguous transposed slices:
                    // - High-miss queries keep full sequential slice locality (zero extra allocs).
                    // - High-hit / skewed queries stop hashing and probing immediately once every
                    //   zone has matched, and compact unmatched zone indices once <25% remain.
                    let mut remaining = z;
                    let mut nulls_applied = false;
                    let mut unmatched_zones: Option<Vec<usize>> = None;

                    for_each_supported_in_item(values, |item| {
                        match item {
                            None => {
                                if !nulls_applied {
                                    nulls_applied = true;
                                    if let Some(rem) = unmatched_zones.as_mut() {
                                        rem.retain(|&zi| {
                                            let bit = 1_u8 << (zi & 7);
                                            if (has_null_bits[zi >> 3] & bit) != 0 {
                                                matched[zi >> 3] |= bit;
                                                remaining -= 1;
                                                false
                                            } else {
                                                true
                                            }
                                        });
                                    } else {
                                        for (dst, &src) in
                                            matched.iter_mut().zip(has_null_bits.iter())
                                        {
                                            let newly = src & !*dst;
                                            if newly != 0 {
                                                *dst |= newly;
                                                remaining -= newly.count_ones() as usize;
                                            }
                                        }
                                    }
                                }
                            }
                            Some(hash) => {
                                let b = block_index_for_hash(hash, nb);
                                let mask = block_mask_words(hash as u32);
                                let slice = &slab[b * slice_bytes..(b + 1) * slice_bytes];
                                if let Some(rem) = unmatched_zones.as_mut() {
                                    rem.retain(|&zi| {
                                        let off = zi * 32;
                                        if block_bytes_match_mask(&slice[off..off + 32], &mask) {
                                            matched[zi >> 3] |= 1_u8 << (zi & 7);
                                            remaining -= 1;
                                            false
                                        } else {
                                            true
                                        }
                                    });
                                } else {
                                    for zi in 0..z {
                                        let bit = 1_u8 << (zi & 7);
                                        if (matched[zi >> 3] & bit) == 0 {
                                            let off = zi * 32;
                                            if block_bytes_match_mask(&slice[off..off + 32], &mask)
                                            {
                                                matched[zi >> 3] |= bit;
                                                remaining -= 1;
                                            }
                                        }
                                    }
                                    if remaining > 0 && remaining * 4 < z {
                                        unmatched_zones = Some(
                                            (0..z)
                                                .filter(|&zi| {
                                                    (matched[zi >> 3] & (1_u8 << (zi & 7))) == 0
                                                })
                                                .collect(),
                                        );
                                    }
                                }
                            }
                        }
                        if remaining == 0 {
                            ControlFlow::Break(())
                        } else {
                            ControlFlow::Continue(())
                        }
                    });
                    metrics.record_comparisons(z);
                }
                // Unsupported data types (e.g. Boolean, FixedSizeBinary): run exact zone-order
                // BloomFilterProbe so encounter-order validation matches Stock identically.
                BloomFilterQuery::IsIn(_) => {
                    let mut probe = BloomFilterProbe::new(query);
                    let mut row_addrs = RowAddrTreeMap::new();
                    for (zone_idx, bound) in bounds.iter().enumerate() {
                        let has_null =
                            (has_null_bits[zone_idx / 8] & (1_u8 << (zone_idx % 8))) != 0;
                        if probe.matches_transposed(has_null, slab, z, nb, zone_idx)? {
                            insert_zone_bound(&mut row_addrs, bound);
                        }
                    }
                    metrics.record_comparisons(z);
                    return Ok(SearchResult::at_most(row_addrs));
                }
            }

            Ok(SearchResult::at_most(zones_from_null_bits(
                bounds, &matched,
            )))
        }
    }
}

type TransposedProbeItem = Option<(usize, [u32; 8])>;

fn eval_fragments_on_cached_slab(
    payload: &BloomCachedPayload,
    query: &BloomFilterQuery,
    metrics: &dyn MetricsCollector,
) -> Result<RoaringBitmap> {
    match payload {
        BloomCachedPayload::RowMajor { zones } => {
            let mut probe = BloomFilterProbe::new(query);
            super::matching_zone_fragments(zones, metrics, |zone| probe.matches(zone))
        }
        BloomCachedPayload::Transposed {
            num_zones,
            num_blocks_per_zone,
            bounds,
            has_null_bits,
            slab,
        } => {
            let z = *num_zones;
            if z == 0 {
                return Ok(RoaringBitmap::new());
            }
            let nb = *num_blocks_per_zone;
            let slice_bytes = z * 32;

            match query {
                BloomFilterQuery::IsNull() => {
                    fragments_from_null_bits(bounds, has_null_bits, metrics)
                }
                BloomFilterQuery::Equals(target) => match hash_scalar_value(target) {
                    Ok(None) => fragments_from_null_bits(bounds, has_null_bits, metrics),
                    Ok(Some(hash)) => {
                        let b = block_index_for_hash(hash, nb);
                        let mask = block_mask_words(hash as u32);
                        let slice = &slab[b * slice_bytes..(b + 1) * slice_bytes];
                        let mut frags = RoaringBitmap::new();
                        let mut comparisons = 0usize;
                        for (zone_idx, bound) in bounds.iter().enumerate() {
                            let frag_u32 = u32::try_from(bound.fragment_id).map_err(|_| {
                                Error::invalid_input(format!(
                                    "Invalid zone fragment ID {}",
                                    bound.fragment_id
                                ))
                            })?;
                            if bound.length != 0 && !frags.contains(frag_u32) {
                                comparisons += 1;
                                let off = zone_idx * 32;
                                if super::query::block_bytes_match_mask(
                                    &slice[off..off + 32],
                                    &mask,
                                ) {
                                    frags.insert(frag_u32);
                                }
                            }
                        }
                        metrics.record_comparisons(comparisons);
                        Ok(frags)
                    }
                    // Unsupported scalar type: preserve exact `matching_zone_fragments`
                    // validation order (fragment ID check before probe).
                    Err(_) => {
                        let mut probe = BloomFilterProbe::new(query);
                        let mut frags = RoaringBitmap::new();
                        let mut comparisons = 0usize;
                        for (zone_idx, bound) in bounds.iter().enumerate() {
                            let frag_u32 = u32::try_from(bound.fragment_id).map_err(|_| {
                                Error::invalid_input(format!(
                                    "Invalid zone fragment ID {}",
                                    bound.fragment_id
                                ))
                            })?;
                            if bound.length != 0 && !frags.contains(frag_u32) {
                                comparisons += 1;
                                let has_null =
                                    (has_null_bits[zone_idx / 8] & (1_u8 << (zone_idx % 8))) != 0;
                                if probe.matches_transposed(has_null, slab, z, nb, zone_idx)? {
                                    frags.insert(frag_u32);
                                }
                            }
                        }
                        metrics.record_comparisons(comparisons);
                        Ok(frags)
                    }
                },
                BloomFilterQuery::IsIn(values) if is_supported_in_data_type(values.data_type()) => {
                    // Validate every zone fragment ID up front (matching `matching_zone_fragments`)
                    // and coalesce contiguous non-empty zones per fragment into runs.
                    let mut active_runs: Vec<(u32, usize, usize)> = Vec::new();
                    for (zone_idx, bound) in bounds.iter().enumerate() {
                        let frag_u32 = u32::try_from(bound.fragment_id).map_err(|_| {
                            Error::invalid_input(format!(
                                "Invalid zone fragment ID {}",
                                bound.fragment_id
                            ))
                        })?;
                        if bound.length == 0 {
                            continue;
                        }
                        if let Some(last) = active_runs.last_mut()
                            && last.0 == frag_u32
                            && last.2 == zone_idx
                        {
                            last.2 = zone_idx + 1;
                        } else {
                            active_runs.push((frag_u32, zone_idx, zone_idx + 1));
                        }
                    }
                    if active_runs.is_empty() || values.is_empty() {
                        metrics.record_comparisons(0);
                        return Ok(RoaringBitmap::new());
                    }

                    let mut frags = RoaringBitmap::new();
                    let mut comparisons = 0usize;

                    // Probe `round_runs` against a single precomputed item (`None` = NULL,
                    // `Some((block_idx, mask))` = non-null), removing matched runs in place.
                    let probe_round_item =
                        |item: TransposedProbeItem,
                         round_runs: &mut Vec<(u32, usize, usize)>,
                         frags: &mut RoaringBitmap,
                         nulls_applied: &mut bool,
                         comparisons: &mut usize| {
                            match item {
                                None => {
                                    if !*nulls_applied {
                                        *nulls_applied = true;
                                        round_runs.retain(|&(fid, z0, z1)| {
                                            if frags.contains(fid) {
                                                return false;
                                            }
                                            for zi in z0..z1 {
                                                *comparisons += 1;
                                                if (has_null_bits[zi >> 3] & (1_u8 << (zi & 7)))
                                                    != 0
                                                {
                                                    frags.insert(fid);
                                                    return false;
                                                }
                                            }
                                            true
                                        });
                                    }
                                }
                                Some((b, mask)) => {
                                    let slice = &slab[b * slice_bytes..(b + 1) * slice_bytes];
                                    round_runs.retain(|&(fid, z0, z1)| {
                                        if frags.contains(fid) {
                                            return false;
                                        }
                                        for zi in z0..z1 {
                                            *comparisons += 1;
                                            let off = zi * 32;
                                            if block_bytes_match_mask(&slice[off..off + 32], &mask)
                                            {
                                                frags.insert(fid);
                                                return false;
                                            }
                                        }
                                        true
                                    });
                                }
                            }
                        };

                    if values.len() == 1 {
                        // Single-element IN list: one contiguous pass over `active_runs` has
                        // optimal probe count and full transposed slice locality.
                        let mut nulls_applied = false;
                        for_each_supported_in_item(values, |item| {
                            let probe = item
                                .map(|h| (block_index_for_hash(h, nb), block_mask_words(h as u32)));
                            probe_round_item(
                                probe,
                                &mut active_runs,
                                &mut frags,
                                &mut nulls_applied,
                                &mut comparisons,
                            );
                            if active_runs.is_empty() {
                                ControlFlow::Break(())
                            } else {
                                ControlFlow::Continue(())
                            }
                        });
                        metrics.record_comparisons(comparisons);
                        return Ok(frags);
                    }

                    // Multi-value IN list: probe each surviving fragment in exponential zone
                    // chunks (`1, 1, 2, 4, 8, ...` zones per round) while lazily memoizing up to
                    // `MAX_CACHED_IN_VALUES` `(block_idx, mask)` pairs during Round 0.
                    //
                    // - Early or late hits in zone 0 (`d = 0`): exact 1.0x row-major probes.
                    // - Late hits in any zone offset `d >= 1`: bounded to <= 2.0x row-major
                    //   probes across arbitrary hit positions and list lengths.
                    // - High-miss queries: zero re-hashing on Rounds 1+ (within cap) and
                    //   contiguous transposed slice scans on the dominant upper rounds.
                    let mut cached_items: SmallVec<[TransposedProbeItem; 16]> = SmallVec::new();
                    let mut nulls_in_cache = false;
                    let mut raw_items_cached = 0usize;
                    let mut cache_truncated = false;
                    let mut round_runs: Vec<(u32, usize, usize)> =
                        Vec::with_capacity(active_runs.len());
                    let mut round_idx = 0usize;
                    let mut round_chunk = 1usize;

                    while !active_runs.is_empty() {
                        round_runs.clear();
                        active_runs.retain_mut(|run| {
                            let (fid, cur, end) = *run;
                            if frags.contains(fid) || cur >= end {
                                return false;
                            }
                            let z_hi = cur.saturating_add(round_chunk).min(end);
                            round_runs.push((fid, cur, z_hi));
                            run.1 = z_hi;
                            z_hi < end
                        });
                        if round_runs.is_empty() {
                            break;
                        }

                        let mut nulls_applied = false;
                        if round_idx == 0 {
                            let mut raw_idx = 0usize;
                            for_each_supported_in_item(values, |item| {
                                let probe = item.map(|h| {
                                    (block_index_for_hash(h, nb), block_mask_words(h as u32))
                                });
                                if !cache_truncated {
                                    match probe {
                                        None if nulls_in_cache => {
                                            raw_items_cached = raw_idx + 1;
                                        }
                                        None => {
                                            if cached_items.len() < MAX_CACHED_IN_VALUES {
                                                cached_items.push(None);
                                                nulls_in_cache = true;
                                                raw_items_cached = raw_idx + 1;
                                            } else {
                                                cache_truncated = true;
                                            }
                                        }
                                        Some(pair) => {
                                            if cached_items.len() < MAX_CACHED_IN_VALUES {
                                                cached_items.push(Some(pair));
                                                raw_items_cached = raw_idx + 1;
                                            } else {
                                                cache_truncated = true;
                                            }
                                        }
                                    }
                                }
                                raw_idx += 1;
                                probe_round_item(
                                    probe,
                                    &mut round_runs,
                                    &mut frags,
                                    &mut nulls_applied,
                                    &mut comparisons,
                                );
                                if round_runs.is_empty() {
                                    ControlFlow::Break(())
                                } else {
                                    ControlFlow::Continue(())
                                }
                            });
                        } else {
                            for &probe in &cached_items {
                                probe_round_item(
                                    probe,
                                    &mut round_runs,
                                    &mut frags,
                                    &mut nulls_applied,
                                    &mut comparisons,
                                );
                                if round_runs.is_empty() {
                                    break;
                                }
                            }
                            if !round_runs.is_empty() && raw_items_cached < values.len() {
                                let tail =
                                    values.slice(raw_items_cached, values.len() - raw_items_cached);
                                for_each_supported_in_item(&tail, |item| {
                                    let probe = item.map(|h| {
                                        (block_index_for_hash(h, nb), block_mask_words(h as u32))
                                    });
                                    probe_round_item(
                                        probe,
                                        &mut round_runs,
                                        &mut frags,
                                        &mut nulls_applied,
                                        &mut comparisons,
                                    );
                                    if round_runs.is_empty() {
                                        ControlFlow::Break(())
                                    } else {
                                        ControlFlow::Continue(())
                                    }
                                });
                            }
                        }

                        if round_idx >= 1 {
                            round_chunk = round_chunk.saturating_mul(2);
                        }
                        round_idx += 1;
                    }
                    metrics.record_comparisons(comparisons);
                    Ok(frags)
                }
                // Unsupported data types: exact Stock fragment-level short-circuiting & validation order.
                BloomFilterQuery::IsIn(_) => {
                    let mut probe = BloomFilterProbe::new(query);
                    let mut frags = RoaringBitmap::new();
                    let mut comparisons = 0usize;
                    for (zone_idx, bound) in bounds.iter().enumerate() {
                        let frag_u32 = u32::try_from(bound.fragment_id).map_err(|_| {
                            Error::invalid_input(format!(
                                "Invalid zone fragment ID {}",
                                bound.fragment_id
                            ))
                        })?;
                        if bound.length != 0 && !frags.contains(frag_u32) {
                            comparisons += 1;
                            let has_null =
                                (has_null_bits[zone_idx / 8] & (1_u8 << (zone_idx % 8))) != 0;
                            if probe.matches_transposed(has_null, slab, z, nb, zone_idx)? {
                                frags.insert(frag_u32);
                            }
                        }
                    }
                    metrics.record_comparisons(comparisons);
                    Ok(frags)
                }
            }
        }
    }
}

#[inline]
fn insert_zone_bound(row_addrs: &mut RowAddrTreeMap, bound: &ZoneBound) {
    if bound.length == 0 {
        return;
    }
    let start = (bound.fragment_id << 32).saturating_add(bound.start);
    let end = start.saturating_add(bound.length as u64);
    row_addrs.insert_range(start..end);
}

fn zones_from_null_bits(bounds: &[ZoneBound], bits: &[u8]) -> RowAddrTreeMap {
    let mut row_addrs = RowAddrTreeMap::new();
    for (i, bound) in bounds.iter().enumerate() {
        if (bits[i / 8] & (1_u8 << (i % 8))) != 0 {
            insert_zone_bound(&mut row_addrs, bound);
        }
    }
    row_addrs
}

fn fragments_from_null_bits(
    bounds: &[ZoneBound],
    bits: &[u8],
    metrics: &dyn MetricsCollector,
) -> Result<RoaringBitmap> {
    let mut frags = RoaringBitmap::new();
    let mut comparisons = 0usize;
    for (i, bound) in bounds.iter().enumerate() {
        let frag_u32 = u32::try_from(bound.fragment_id).map_err(|_| {
            Error::invalid_input(format!("Invalid zone fragment ID {}", bound.fragment_id))
        })?;
        if bound.length != 0 && !frags.contains(frag_u32) {
            comparisons += 1;
            if (bits[i / 8] & (1_u8 << (i % 8))) != 0 {
                frags.insert(frag_u32);
            }
        }
    }
    metrics.record_comparisons(comparisons);
    Ok(frags)
}

#[cfg(test)]
mod in_early_exit_tests {
    use super::*;
    use arrow_array::Int64Array;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingMetrics {
        comparisons: AtomicUsize,
    }

    impl CountingMetrics {
        fn new() -> Self {
            Self {
                comparisons: AtomicUsize::new(0),
            }
        }

        fn count(&self) -> usize {
            self.comparisons.load(Ordering::Relaxed)
        }
    }

    impl MetricsCollector for CountingMetrics {
        fn record_comparisons(&self, comparisons: usize) {
            self.comparisons.fetch_add(comparisons, Ordering::Relaxed);
        }

        fn record_parts_loaded(&self, _num_parts: usize) {}

        fn record_index_load(&self) {}

        fn record_index_loads(&self, _num_indexes: usize) {}
    }

    /// Regression for high-hit skewed IN predicates (`1,024` zones / `16` fragments × `64` zones,
    /// `42` present in every zone, `IN (42..298)`):
    /// - `eval_fragments_on_cached_slab` must short-circuit each fragment after its first
    ///   matching zone and stop immediately after `42` (exact `16` comparisons, not `1,024 × 256`).
    /// - `eval_search_on_cached_slab` must match all zones on `42` and stop without probing
    ///   `43..297`.
    /// - Partial hits, mid-list hits, NULL-first hits, empty IN, >256 IN, and full-miss IN
    ///   lists must all preserve exact row-major parity.
    #[test]
    fn test_transposed_in_preserves_early_exit_and_fragment_short_circuit() {
        let num_zones = 1024;
        let num_blocks = 128; // 4 KiB filters (4 MiB slab, CI-friendly)
        let mut slab = vec![0_u8; num_zones * num_blocks * 32];
        let mut zones = Vec::with_capacity(num_zones);
        let mut bounds = Vec::with_capacity(num_zones);
        let mut has_null_bits = vec![0_u8; num_zones.div_ceil(8)];
        for z in 0..num_zones {
            let mut f = Sbbf::with_log2_num_bytes(12);
            f.insert(&42_i64);
            if z < 512 {
                f.insert(&77_i64);
            } else {
                if z % 64 == 1 {
                    // Late hit at zone offset 1 of fragments 8..16 (for >256 tail test).
                    f.insert(&99_i64);
                }
                if z % 64 == 5 {
                    // Deep late hit at zone offset 5 of fragments 8..16.
                    f.insert(&88_i64);
                }
            }
            f.insert(&(100_000_i64 + z as i64));
            let raw = f.to_bytes();
            assert_eq!(raw.len(), num_blocks * 32);
            for b in 0..num_blocks {
                let off = b * num_zones * 32 + z * 32;
                slab[off..off + 32].copy_from_slice(&raw[b * 32..b * 32 + 32]);
            }
            let has_null = z % 64 == 0 && z < 512;
            if has_null {
                has_null_bits[z >> 3] |= 1_u8 << (z & 7);
            }
            let bound = ZoneBound {
                fragment_id: (z / 64) as u64,
                start: ((z % 64) * 8192) as u64,
                length: 8192,
            };
            bounds.push(bound.clone());
            zones.push(BloomFilterStatistics {
                bound,
                has_null,
                bloom_filter: f,
            });
        }
        let eager = BloomCachedPayload::RowMajor { zones };
        let transposed = BloomCachedPayload::Transposed {
            num_zones,
            num_blocks_per_zone: num_blocks,
            bounds,
            has_null_bits,
            slab,
        };

        // 1. High-hit early exit: IN (42..298)
        let q_high_hit = BloomFilterQuery::IsIn(Arc::new(Int64Array::from(
            (42..298_i64).collect::<Vec<_>>(),
        )));
        let eager_m = CountingMetrics::new();
        let trans_m = CountingMetrics::new();
        let exp_frags = eval_fragments_on_cached_slab(&eager, &q_high_hit, &eager_m).unwrap();
        let got_frags = eval_fragments_on_cached_slab(&transposed, &q_high_hit, &trans_m).unwrap();
        assert_eq!(exp_frags.len(), 16);
        assert_eq!(got_frags, exp_frags);
        assert_eq!(
            trans_m.count(),
            16,
            "high-hit candidate_fragment_ids must stop after 1 probe per fragment, got {}",
            trans_m.count()
        );
        assert_eq!(
            eval_search_on_cached_slab(&transposed, &q_high_hit, &trans_m).unwrap(),
            eval_search_on_cached_slab(&eager, &q_high_hit, &eager_m).unwrap()
        );

        // 2. Late hit in zone 0: IN (77, 254 misses, 42) — exact row-major probe count (2,056)
        let late_vals: Vec<i64> = std::iter::once(77_i64)
            .chain(9_000_000..9_000_254)
            .chain([42])
            .collect();
        let q_late_hit = BloomFilterQuery::IsIn(Arc::new(Int64Array::from(late_vals)));
        let late_m = CountingMetrics::new();
        assert_eq!(
            eval_fragments_on_cached_slab(&transposed, &q_late_hit, &late_m).unwrap(),
            eval_fragments_on_cached_slab(&eager, &q_late_hit, &eager_m).unwrap()
        );
        // 8 frags hit `77` on zone 0 (8 probes); 8 frags test zone 0 on 256 items and hit `42`
        // (8 * 256 = 2,048 probes) -> exact 2,056 probes (vs 130,576 without round-chunking).
        assert_eq!(
            late_m.count(),
            2_056,
            "late-hit zone-0 candidate query must match row-major probe count, got {}",
            late_m.count()
        );
        assert_eq!(
            eval_search_on_cached_slab(&transposed, &q_late_hit, &late_m).unwrap(),
            eval_search_on_cached_slab(&eager, &q_late_hit, &eager_m).unwrap()
        );

        // 3. Deep late hit at zone offset 5: IN (77, 254 misses, 88) — bounded <= 2x row-major
        let deep_late_vals: Vec<i64> = std::iter::once(77_i64)
            .chain(9_000_000..9_000_254)
            .chain([88])
            .collect();
        let q_deep_late = BloomFilterQuery::IsIn(Arc::new(Int64Array::from(deep_late_vals)));
        let deep_m = CountingMetrics::new();
        assert_eq!(
            eval_fragments_on_cached_slab(&transposed, &q_deep_late, &deep_m).unwrap(),
            eval_fragments_on_cached_slab(&eager, &q_deep_late, &eager_m).unwrap()
        );
        // Row-major probes: 8 * 1 + 8 * (5 * 256 + 256) = 12,296.
        // Exponential rounds [1, 1, 2, 4] probe <= 8 + 8 * (1+1+2)*256 + 8*(255*4 + 2) = 16,376
        // (~1.33x row-major, strictly < 2x).
        assert!(
            deep_m.count() <= 2 * 12_296,
            "deep late-hit candidate query must stay <= 2x row-major probes, got {}",
            deep_m.count()
        );
        assert_eq!(
            eval_search_on_cached_slab(&transposed, &q_deep_late, &deep_m).unwrap(),
            eval_search_on_cached_slab(&eager, &q_deep_late, &eager_m).unwrap()
        );

        // 4. >256 elements hitting in Round 1 tail beyond MAX_CACHED_IN_VALUES: IN (77, 300 misses, 99)
        let tail_vals: Vec<i64> = std::iter::once(77_i64)
            .chain(9_000_000..9_000_300)
            .chain([99])
            .collect();
        let q_tail_late = BloomFilterQuery::IsIn(Arc::new(Int64Array::from(tail_vals)));
        let tail_m = CountingMetrics::new();
        assert_eq!(
            eval_fragments_on_cached_slab(&transposed, &q_tail_late, &tail_m).unwrap(),
            eval_fragments_on_cached_slab(&eager, &q_tail_late, &eager_m).unwrap()
        );
        // 8 frags hit `77` in Round 0 (8 probes); 8 frags miss Round 0 (8*302) and hit `99`
        // in Round 1 tail (8*302) -> exact 8 + 16*302 = 4,840 probes (1.0x row-major).
        assert_eq!(
            tail_m.count(),
            8 + 16 * 302,
            "over-cap Round-1 late-hit candidate query must match row-major probe count, got {}",
            tail_m.count()
        );
        assert_eq!(
            eval_search_on_cached_slab(&transposed, &q_tail_late, &tail_m).unwrap(),
            eval_search_on_cached_slab(&eager, &q_tail_late, &eager_m).unwrap()
        );

        // 5. Partial hit + NULL + >256 elements (NULL hits first 8 frags, 42 hits remaining 8)
        let mut mixed_vals: Vec<Option<i64>> = vec![None, Some(77), Some(42)];
        mixed_vals.extend((500..820_i64).map(Some));
        let q_mixed = BloomFilterQuery::IsIn(Arc::new(Int64Array::from(mixed_vals)));
        let mixed_m = CountingMetrics::new();
        assert_eq!(
            eval_fragments_on_cached_slab(&transposed, &q_mixed, &mixed_m).unwrap(),
            eval_fragments_on_cached_slab(&eager, &q_mixed, &eager_m).unwrap()
        );
        assert!(
            mixed_m.count() < num_zones * 2,
            "partial-hit + NULL candidate query must short-circuit, got {} comparisons",
            mixed_m.count()
        );
        assert_eq!(
            eval_search_on_cached_slab(&transposed, &q_mixed, &mixed_m).unwrap(),
            eval_search_on_cached_slab(&eager, &q_mixed, &eager_m).unwrap()
        );

        // 6. Empty IN, single-element IN, & full-miss IN(16)
        let q_empty = BloomFilterQuery::IsIn(Arc::new(Int64Array::from(Vec::<i64>::new())));
        assert_eq!(
            eval_fragments_on_cached_slab(&transposed, &q_empty, &trans_m).unwrap(),
            RoaringBitmap::new()
        );
        assert_eq!(
            eval_search_on_cached_slab(&transposed, &q_empty, &trans_m).unwrap(),
            SearchResult::at_most(RowAddrTreeMap::new())
        );

        let q_single = BloomFilterQuery::IsIn(Arc::new(Int64Array::from(vec![42_i64])));
        let single_m = CountingMetrics::new();
        assert_eq!(
            eval_fragments_on_cached_slab(&transposed, &q_single, &single_m).unwrap(),
            eval_fragments_on_cached_slab(&eager, &q_single, &eager_m).unwrap()
        );
        assert_eq!(single_m.count(), 16);

        let q_miss = BloomFilterQuery::IsIn(Arc::new(Int64Array::from(
            (9_000_000..9_000_016_i64).collect::<Vec<_>>(),
        )));
        let miss_m = CountingMetrics::new();
        assert_eq!(
            eval_fragments_on_cached_slab(&transposed, &q_miss, &miss_m).unwrap(),
            eval_fragments_on_cached_slab(&eager, &q_miss, &eager_m).unwrap()
        );
        assert_eq!(miss_m.count(), num_zones * 16);
        assert_eq!(
            eval_search_on_cached_slab(&transposed, &q_miss, &trans_m).unwrap(),
            eval_search_on_cached_slab(&eager, &q_miss, &eager_m).unwrap()
        );
    }
}
