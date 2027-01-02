// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! [`CacheBackend`] backed by [quick_cache](https://crates.io/crates/quick_cache).
//! A hit takes a shard read lock, clones the cached value, and marks it as
//! accessed. There is no read-operation channel or inline eviction work.

mod publication;
mod shared;

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use lance_derive::async_trait;

use super::backend::{CacheBackend, CacheEntry, CacheLoader, ImmediateCacheRead};
use super::backend_metrics::BackendCounters;
use super::moka::key_footprint;
use super::{
    CacheBackendDiagnostics, CacheBackendKind, CacheCodec, CacheEntryOwner, CacheLoadOutcome,
    CacheOccupancyByType, CacheOperationContext, CachePrewarmPolicy, CacheSnapshotMode,
    CacheTypeOccupancy, IndexFileRegistration, InternalCacheKey, PriorityEntries,
};
use crate::Result;
use crate::deepsize::Context;

#[derive(Clone)]
struct QuickEntry {
    entry: CacheEntry,
    size_bytes: usize,
    submission_id: u64,
    type_name: Option<&'static str>,
    owner: Option<CacheEntryOwner>,
    index_file: Option<Arc<IndexFileRegistration>>,
}

#[derive(Clone)]
struct EntryWeighter;

impl quick_cache::Weighter<InternalCacheKey, QuickEntry> for EntryWeighter {
    fn weight(&self, key: &InternalCacheKey, value: &QuickEntry) -> u64 {
        // Same accounting as the moka backend.
        key_footprint(key).saturating_add(value.size_bytes).max(1) as u64
    }
}

#[derive(Clone)]
struct EntryLifecycle {
    metrics: Arc<BackendCounters>,
    // Quick calls end_request inside its shard write lock when shrinking.
    // Share-lending admissions must release user values after unlocking.
    resized: Option<Arc<Mutex<Vec<QuickEntry>>>>,
}

#[derive(Default)]
struct RemovalSummary {
    count: u64,
    bytes: u128,
    first: Option<(InternalCacheKey, u64, u64)>,
    retained: Vec<QuickEntry>,
}

impl RemovalSummary {
    #[allow(clippy::collapsible_if)]
    fn finish(mut self, metrics: &BackendCounters, submitted: Option<(InternalCacheKey, u64)>) {
        // In quick_cache 0.6.24 insert_existing reports the replaced value
        // first, despite Lifecycle's documentation saying replacements do
        // not notify. Submission identity distinguishes that old value from
        // a rejected candidate, even when both writes reuse the same Arc.
        if let (Some((key, id, bytes)), Some((submitted_key, submitted_id))) =
            (self.first, submitted)
        {
            if key == submitted_key && id != submitted_id {
                self.count -= 1;
                self.bytes -= bytes as u128;
            }
        }
        if self.count > 0 {
            metrics.size_removal(self.count, self.bytes.try_into().unwrap_or(u64::MAX));
        }
        // All displaced values are dropped here, after quick_cache has released
        // the shard write lock for insert_with_lifecycle and returned this
        // request state.
    }
}

impl quick_cache::Lifecycle<InternalCacheKey, QuickEntry> for EntryLifecycle {
    type RequestState = RemovalSummary;

    fn begin_request(&self) -> RemovalSummary {
        RemovalSummary::default()
    }

    fn on_evict(&self, state: &mut RemovalSummary, key: InternalCacheKey, value: QuickEntry) {
        let weight = quick_cache::Weighter::weight(&EntryWeighter, &key, &value);
        if state.first.is_none() {
            state.first = Some((key, value.submission_id, weight));
        }
        state.count += 1;
        state.bytes += weight as u128;
        state.retained.push(value);
    }

    fn end_request(&self, mut state: RemovalSummary) {
        if !state.retained.is_empty()
            && let Some(resized) = &self.resized
        {
            resized
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .append(&mut state.retained);
        }
        state.finish(&self.metrics, None);
    }
}

pub struct QuickCacheBackend {
    #[cfg(test)]
    priority_snapshot_pause: Option<(std::sync::Barrier, std::sync::Barrier)>,
    #[cfg(test)]
    pause_next_miss: Option<(AtomicBool, std::sync::Barrier, std::sync::Barrier)>,
    #[cfg(test)]
    handoff_pause: Option<(InternalCacheKey, std::sync::Barrier, std::sync::Barrier)>,
    #[cfg(test)]
    announce_guard: Option<(AtomicBool, std::sync::Barrier)>,
    #[cfg(test)]
    publish_before_admission_read: Option<(InternalCacheKey, std::sync::Barrier)>,
    #[cfg(test)]
    priority_branch_before_admit: Option<(InternalCacheKey, std::sync::Barrier)>,
    #[cfg(test)]
    structural_before_exclusive_admission: Option<(InternalCacheKey, std::sync::Barrier)>,
    // A Quick placeholder and its priority handoff serialize on the same key.
    publications: [Mutex<()>; 64],
    cache: shared::Stores,
    capacity: AtomicUsize,
    metrics: Arc<BackendCounters>,
    generation: AtomicU64,
    invalidation_epoch: AtomicU64,
    priority_active: AtomicBool,
    /// Set only after `migrate_cache_to_priority_locked` has finished
    /// `self.cache.set_capacity(0)`, so structural publishers serialize behind
    /// `self.admission.write()` until Quick storage is completely drained while
    /// untagged writers still observe `priority_active == true` throughout migration.
    priority_drained: AtomicBool,
    priority: Mutex<PriorityEntries<QuickEntry>>,
    // Scoped admission must reserve and insert without ordinary writes intervening.
    admission: RwLock<()>,
    index_files: Mutex<IndexFileRegistrations>,
}

#[derive(Default)]
struct IndexFileRegistrations {
    entries: HashMap<InternalCacheKey, Weak<IndexFileRegistration>>,
    sweep_at: usize,
}

/// Controls how a [`QuickCacheBackend`] divides its weight budget.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum QuickCacheShardPolicy {
    /// Choose a shard count from the cache capacity and available parallelism.
    #[default]
    Recommended,
    /// Give every entry access to one shared weight budget.
    ///
    /// This avoids capacity fragmentation for a small number of large,
    /// unequal entries. Concurrent hits can still take the shard read lock.
    Single,
}

impl std::fmt::Debug for QuickCacheBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuickCacheBackend")
            .field("entry_count", &self.cache.len())
            .finish()
    }
}

/// Minimum weight budget (4 GiB) per fixed shard. Entries heavier than the
/// shard's admission weight limit are returned to readers without being cached.
const MIN_SHARD_SHARE: u64 = 4 << 30;

/// Recommended shard count: `min(cpus / 2, capacity / 4 GiB)`, power of two
/// in `[1, 1024]`. The cpu term bounds lock contention; the capacity term
/// keeps each shard's budget >= 4 GiB so large entries stay admissible.
/// Rounded down because quick_cache rounds requests up.
pub fn recommended_cache_shards(capacity: usize) -> usize {
    let available_parallelism = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    recommended_cache_shards_for_parallelism(capacity, available_parallelism)
}

fn recommended_cache_shards_for_parallelism(
    capacity: usize,
    available_parallelism: usize,
) -> usize {
    let by_cpu = available_parallelism / 2;
    let by_capacity = (capacity as u64 / MIN_SHARD_SHARE) as usize;
    let shards = by_capacity.min(by_cpu).max(1);
    let shards = if shards.is_power_of_two() {
        shards
    } else {
        shards.next_power_of_two() / 2
    };
    shards.clamp(1, 1024)
}

/// Minimum initial weight share (256 MiB) per shard for large shared-budget caches.
const MIN_SHARED_SHARD_BYTES: usize = 256 << 20;
/// Minimum initial share (8 MiB) for small/medium shared-budget caches,
/// capped at [`MAX_SMALL_SHARED_SHARDS`] to preserve concurrent lookup scaling
/// without fragmenting mid-sized caches into 64 tiny stores.
const SMALL_SHARED_SHARD_BYTES: usize = 8 << 20;
const MAX_SMALL_SHARED_SHARDS: usize = 8;

fn shared_cache_shards_for_parallelism(capacity: usize, available_parallelism: usize) -> usize {
    let by_cpu = available_parallelism.min(64);
    let by_large_capacity = capacity / MIN_SHARED_SHARD_BYTES;
    let by_small_capacity = (capacity / SMALL_SHARED_SHARD_BYTES).min(MAX_SMALL_SHARED_SHARDS);
    let by_capacity = by_large_capacity.max(by_small_capacity);
    let shards = by_cpu.min(by_capacity).max(1);
    let shards = if shards.is_power_of_two() {
        shards
    } else {
        shards.next_power_of_two() / 2
    };
    shards.clamp(1, 64)
}

/// Assumed average entry size for pre-allocation sizing.
const ESTIMATED_AVG_ENTRY_BYTES: usize = 64 << 10;

impl QuickCacheBackend {
    fn get_entry(&self, key: &InternalCacheKey, codec: Option<CacheCodec>) -> Option<CacheEntry> {
        if (self.priority_active.load(Ordering::Acquire)
            || codec.is_some_and(|c| c.memory_priority() > 0))
            && let Some(value) = self
                .priority
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(key)
        {
            return Some(value.entry);
        }
        self.cache.store(key).get(key).map(|v| v.entry)
    }

    /// Create a backend holding up to `capacity` bytes of weighted entries
    /// (weight = key footprint + declared size), sharded per
    /// [`recommended_cache_shards`].
    /// Admission also depends on each shard's hot-weight target; available
    /// total capacity does not guarantee that a particular entry fits.
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_shard_policy(capacity, QuickCacheShardPolicy::Recommended)
    }

    /// Create a weighted cache with an explicit shard policy.
    ///
    /// `capacity` bounds the sum of key footprints and declared entry sizes.
    /// Each shard has an independent share of that bound. In addition, the
    /// default Quick admission policy rejects an unpinned entry heavier than
    /// approximately 97% of one shard's share.
    ///
    /// # Example
    ///
    /// ```
    /// use lance_core::cache::{QuickCacheBackend, QuickCacheShardPolicy};
    ///
    /// let cache = QuickCacheBackend::with_shard_policy(
    ///     8 << 30,
    ///     QuickCacheShardPolicy::Single,
    /// );
    /// ```
    pub fn with_shard_policy(capacity: usize, shard_policy: QuickCacheShardPolicy) -> Self {
        let shards = match shard_policy {
            QuickCacheShardPolicy::Recommended => recommended_cache_shards(capacity),
            QuickCacheShardPolicy::Single => 1,
        };
        Self::with_shards(capacity, shards)
    }

    fn with_shards(capacity: usize, shards: usize) -> Self {
        Self::build(capacity, shards, false)
    }

    /// Create a weighted index cache with independent lookup shards and a
    /// shared admission budget. Shard count scales with both available
    /// parallelism and `capacity` so shards retain enough initial budget for
    /// steady-state working sets while still sharding concurrent lookups.
    /// Large entries can borrow another shard's idle share, and starved shards
    /// can reclaim fair share from surplus multi-entry shards. A fitting
    /// working set can use the entire configured budget.
    ///
    /// ```
    /// use lance_core::cache::QuickCacheBackend;
    /// let cache = QuickCacheBackend::with_shared_capacity(8 << 30);
    /// ```
    pub fn with_shared_capacity(capacity: usize) -> Self {
        let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
        Self::build(
            capacity,
            shared_cache_shards_for_parallelism(capacity, cpus),
            true,
        )
    }

    fn build(capacity: usize, shards: usize, shared: bool) -> Self {
        let metrics = Arc::new(BackendCounters::new(CacheBackendKind::Quick, true));
        let cache = shared::Stores::new(capacity, shards, shared, &metrics);
        Self {
            #[cfg(test)]
            priority_snapshot_pause: None,
            #[cfg(test)]
            pause_next_miss: None,
            #[cfg(test)]
            handoff_pause: None,
            #[cfg(test)]
            announce_guard: None,
            #[cfg(test)]
            publish_before_admission_read: None,
            #[cfg(test)]
            priority_branch_before_admit: None,
            #[cfg(test)]
            structural_before_exclusive_admission: None,
            publications: std::array::from_fn(|_| Mutex::new(())),
            cache,
            capacity: AtomicUsize::new(capacity),
            metrics,
            generation: AtomicU64::new(0),
            invalidation_epoch: AtomicU64::new(0),
            priority_active: AtomicBool::new(false),
            priority_drained: AtomicBool::new(false),
            priority: Mutex::new(PriorityEntries::default()),
            admission: RwLock::new(()),
            index_files: Mutex::default(),
        }
    }

    /// Resize the cache, evicting the lowest-priority entries until the
    /// resident weight fits `capacity`.
    ///
    /// Shrinking applies to whichever tier holds the entries, so a cache in
    /// priority mode trims its priority tier instead of the underlying quick
    /// cache. Growing only changes the budget; evicted entries are reloaded on
    /// demand.
    pub fn set_capacity(&self, capacity: usize) {
        let mut resized = Vec::new();
        let admission = self.admission.write().unwrap_or_else(|e| e.into_inner());
        let dropped = {
            let mut entries = self.priority.lock().unwrap_or_else(|e| e.into_inner());
            self.capacity.store(capacity, Ordering::Release);
            let dropped = entries.set_capacity(capacity);
            if !self.priority_active.load(Ordering::Acquire) {
                self.cache.set_capacity(capacity as u64, &mut resized);
            }
            dropped
        };
        drop(admission);
        self.record_explicit_removals(&dropped);
        drop((resized, dropped));
    }

    /// Record explicit capacity evictions, which bypass quick_cache lifecycle hooks.
    fn record_explicit_removals(&self, dropped: &[QuickEntry]) {
        if dropped.is_empty() {
            return;
        }
        let bytes = dropped.iter().fold(0_u64, |total, value| {
            total.saturating_add(
                (std::mem::size_of::<InternalCacheKey>()).saturating_add(value.size_bytes) as u64,
            )
        });
        self.metrics.size_removal(dropped.len() as u64, bytes);
    }

    fn publication(&self, key: &InternalCacheKey) -> std::sync::MutexGuard<'_, ()> {
        self.publications[usize::from(key.as_bytes()[0]) % self.publications.len()]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn is_structural_type(type_name: Option<&str>) -> bool {
        matches!(type_name, Some("IvfIndexState" | "IvfRqResidentColumns"))
    }

    fn effective_priority(priority: u8, type_name: Option<&str>) -> u8 {
        if priority != 0 {
            return priority;
        }
        if Self::is_structural_type(type_name) {
            // Per-segment structural index state and resident columns are
            // shared across every query on a segment; evicting one drops the
            // pinned live handle and triggers a full-segment reload (~14k GETs
            // on auxiliary.idx). Keep them strictly ahead of disposable
            // per-partition planes (3..=1) while preserving strict byte caps.
            4
        } else {
            3
        }
    }

    fn migrate_cache_to_priority_locked(
        &self,
        entries: &mut PriorityEntries<QuickEntry>,
        capacity: usize,
        dropped: &mut Vec<QuickEntry>,
        resized: &mut Vec<QuickEntry>,
    ) {
        // Flip `priority_active` immediately so concurrent untagged writers
        // hand off to `self.priority` instead of publishing into `self.cache`
        // right before it is shrunk. Keep `priority_drained` false until
        // `self.cache.set_capacity(0)` finishes so concurrent structural
        // publishers still serialize behind `self.admission.write()`.
        if !self.priority_active.swap(true, Ordering::AcqRel) {
            // Metadata and existing entries compete with signs, ahead of ex planes.
            // Reserving the whole budget for planes would otherwise evict the IVF model.
            let existing: Vec<_> = self.cache.iter().collect();
            #[cfg(test)]
            if let Some((snapshotted, resume)) = &self.priority_snapshot_pause {
                snapshotted.wait();
                resume.wait();
            }
            for (key, value) in existing {
                // A concurrent eviction and reload may have replaced this
                // snapshot with a new value or single-flight placeholder.
                if self
                    .cache
                    .remove_if(&key, |current| current.submission_id == value.submission_id)
                    .is_none()
                {
                    resized.push(value);
                    continue;
                }
                let size = key_footprint(&key).saturating_add(value.size_bytes);
                let effective = Self::effective_priority(0, value.type_name);
                dropped.extend(entries.insert(key, value, size, effective, capacity));
            }
            // Evict resident values without invalidating single-flight
            // placeholders: their loaders still belong to this generation.
            self.cache.set_capacity(0, resized);
            self.priority_drained.store(true, Ordering::Release);
        }
    }

    fn activate_priority_exclusive(
        &self,
        generation: u64,
        displaced: &mut Vec<QuickEntry>,
        resized: &mut Vec<QuickEntry>,
    ) {
        let dropped = {
            let mut entries = self.priority.lock().unwrap_or_else(|e| e.into_inner());
            if self.generation.load(Ordering::Acquire) != generation {
                return;
            }
            let capacity = self.capacity.load(Ordering::Acquire);
            let mut dropped = Vec::new();
            self.migrate_cache_to_priority_locked(&mut entries, capacity, &mut dropped, resized);
            dropped
        };
        if !dropped.is_empty() {
            self.record_explicit_removals(&dropped);
            displaced.extend(dropped);
        }
    }

    fn admit_priority(
        &self,
        key: InternalCacheKey,
        item: QuickEntry,
        priority: u8,
        generation: u64,
        guarded: bool,
    ) -> (Vec<QuickEntry>, bool) {
        let mut resized = Vec::new();
        let (dropped, replaced, previous, oversized) = {
            let mut entries = self.priority.lock().unwrap_or_else(|e| e.into_inner());
            if self.generation.load(Ordering::Acquire) != generation
                || entries
                    .peek(&key)
                    .is_some_and(|entry| entry.submission_id > item.submission_id)
            {
                return (vec![item], false);
            }
            let previous = if guarded {
                self.cache
                    .remove_if(&key, |v| v.submission_id == item.submission_id)
            } else {
                self.cache.remove(&key)
            };
            let capacity = self.capacity.load(Ordering::Acquire);
            let mut dropped = Vec::new();
            self.migrate_cache_to_priority_locked(
                &mut entries,
                capacity,
                &mut dropped,
                &mut resized,
            );
            // Replacements are explicit writes, not size removals; `replace_insert`
            // keeps replacement accounting separate while preserving protection and
            // ghost-promotion state across reloads.
            let size = key_footprint(&key).saturating_add(item.size_bytes);
            let effective = Self::effective_priority(priority, item.type_name);
            let (replaced, evicted) = entries.replace_insert(key, item, size, effective, capacity);
            dropped.extend(evicted);
            (dropped, replaced, previous, capacity > 0 && size > capacity)
        };
        if !dropped.is_empty() {
            self.record_explicit_removals(&dropped);
        }
        resized.extend(dropped);
        resized.extend(replaced);
        resized.extend(previous.map(|(_, entry)| entry));
        (resized, oversized)
    }

    /// Whether an insertion carries a size the cache can charge for.
    ///
    /// [`LanceCache`](crate::cache::LanceCache) skips the deep-size traversal
    /// while its backend reports itself size-blind, so a zero size means the
    /// value was never measured. Admitting it would charge the entry its key
    /// footprint alone, and a capacity growth could never reclaim the payload
    /// it holds. This runs before admission but after the write is recorded, so
    /// it must not consult the current capacity: that capacity can grow while
    /// the insertion is in flight, and the entry would then be admitted
    /// unmeasured.
    fn admits_measured_size(&self, size_bytes: usize) -> bool {
        size_bytes > 0
    }

    fn record_write(&self, key: &InternalCacheKey, size_bytes: usize) -> u64 {
        let bytes = key_footprint(key).saturating_add(size_bytes).max(1) as u64;
        let submission_id = self.metrics.write(bytes);
        if self.capacity.load(Ordering::Acquire) == 0 {
            self.metrics.disabled_rejection();
        }
        if key_footprint(key).checked_add(size_bytes).is_none() {
            self.metrics
                .weight_saturations
                .fetch_add(1, Ordering::Relaxed);
        }
        submission_id
    }

    #[cfg(test)]
    fn num_shards(&self) -> usize {
        self.cache.num_shards()
    }

    #[cfg(test)]
    fn shard_index(&self, key: &InternalCacheKey) -> usize {
        self.cache.shard_index(key)
    }

    fn registered_index_file(
        &self,
        context: CacheOperationContext,
    ) -> Option<Arc<IndexFileRegistration>> {
        let key = context.index_file?;
        self.index_files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .get(&key)
            .and_then(Weak::upgrade)
    }

    async fn insert_tagged(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size_bytes: usize,
        codec: Option<CacheCodec>,
        context: CacheOperationContext,
    ) {
        let generation = self.generation.load(Ordering::Acquire);
        let submission_id = self.record_write(key, size_bytes);
        if !self.admits_measured_size(size_bytes) {
            // `record_write` already accounts for this attempt, including the
            // disabled-cache rejection, so only admission is skipped.
            return;
        }
        let item = QuickEntry {
            entry,
            size_bytes,
            submission_id,
            type_name: context.type_name(),
            owner: context.owner,
            index_file: self.registered_index_file(context),
        };
        let priority = codec.map(|c| c.memory_priority()).unwrap_or(0);
        self.publish(key, item, priority, generation, 0, None);
    }

    fn publish(
        &self,
        key: &InternalCacheKey,
        item: QuickEntry,
        priority: u8,
        generation: u64,
        invalidation_epoch: u64,
        guard: Option<shared::LoadGuard<'_>>,
    ) {
        let is_structural = Self::is_structural_type(item.type_name);
        let effective_priority = if is_structural {
            priority.max(4)
        } else {
            priority
        };
        let guarded = guard.is_some();
        let submission_id = item.submission_id;
        let mut displaced = Vec::new();
        let mut resized = Vec::new();
        // Structural entries (`IvfIndexState`, `IvfRqResidentColumns`) activate
        // priority mode under exclusive `admission` locking on publish so they
        // never sit evictable in `self.cache`, while untagged priority handoffs
        // keep their original admission path. Gate only on `generation` (never
        // `invalidation_epoch`) so unrelated key invalidations cannot bypass
        // activation.
        if is_structural
            && !self.priority_drained.load(Ordering::Acquire)
            && self.generation.load(Ordering::Acquire) == generation
        {
            #[cfg(test)]
            if let Some((target, ready)) = &self.structural_before_exclusive_admission
                && key == target
            {
                ready.wait();
            }
            let _exclusive = self.admission.write().unwrap_or_else(|e| e.into_inner());
            if !self.priority_drained.load(Ordering::Acquire)
                && self.generation.load(Ordering::Acquire) == generation
            {
                self.activate_priority_exclusive(generation, &mut displaced, &mut resized);
            }
        }
        #[cfg(test)]
        if let Some((target, ready)) = &self.publish_before_admission_read
            && key == target
        {
            ready.wait();
        }
        let wakes = publication::WakeBatch::begin();
        let admission = self.admission.read().unwrap_or_else(|e| e.into_inner());
        let lock = self.publication(key);
        let mut removals = None;
        let mut priority_handoff = false;
        let mut rejected_as_oversized = false;
        if !guarded && (effective_priority > 0 || self.priority_active.load(Ordering::Acquire)) {
            #[cfg(test)]
            if let Some((target, ready)) = &self.priority_branch_before_admit
                && key == target
            {
                ready.wait();
            }
            let (admitted_displaced, oversized) =
                self.admit_priority(*key, item.clone(), effective_priority, generation, false);
            displaced.extend(admitted_displaced);
            rejected_as_oversized = oversized;
        } else {
            let stale_guard = guarded
                && (self.generation.load(Ordering::Acquire) != generation
                    || self.invalidation_epoch.load(Ordering::Acquire) != invalidation_epoch);
            match self
                .cache
                .admit(key, item.clone(), guard, stale_guard, &mut resized)
            {
                Ok(summary) => {
                    #[cfg(test)]
                    if guarded
                        && let Some((target, ready, resume)) = &self.handoff_pause
                        && key == target
                    {
                        ready.wait();
                        resume.wait();
                    }
                    if effective_priority > 0 || self.priority_active.load(Ordering::Acquire) {
                        priority_handoff = true;
                        let (admitted_displaced, oversized) = self.admit_priority(
                            *key,
                            item.clone(),
                            effective_priority,
                            generation,
                            guarded,
                        );
                        displaced.extend(admitted_displaced);
                        rejected_as_oversized = oversized;
                    }
                    // A synthetic rejection from shared admission has no displaced values.
                    if !priority_handoff || !summary.retained.is_empty() {
                        removals = Some(summary);
                    }
                }
                Err(_) => self.metrics.lost_placeholder(),
            }
        }
        if !priority_handoff
            && let Some(summary) = &removals
            && !summary.retained.is_empty()
        {
            let capacity = self.capacity.load(Ordering::Acquire);
            let weight = quick_cache::Weighter::weight(&EntryWeighter, key, &item);
            // Quick uses the same callback for admission rejection and
            // immediate eviction. A removed submission whose weight exceeds
            // the hard capacity could never have fit in the cache.
            rejected_as_oversized = capacity > 0
                && weight > self.cache.hard_entry_weight_limit(capacity)
                && summary
                    .retained
                    .iter()
                    .any(|removed| removed.submission_id == submission_id);
        }
        drop(lock);
        drop(admission);
        drop(wakes);
        if rejected_as_oversized {
            self.metrics.oversized_rejection();
        }
        if let Some(mut summary) = removals {
            // The priority tier accounts for the submission's final disposition.
            // Quick may have evicted other residents before evicting it too.
            if priority_handoff
                && summary
                    .retained
                    .iter()
                    .any(|entry| entry.submission_id == submission_id)
            {
                summary.count -= 1;
                summary.bytes -= quick_cache::Weighter::weight(&EntryWeighter, key, &item) as u128;
            }
            summary.finish(&self.metrics, Some((*key, submission_id)));
        }
        drop((resized, displaced));
        // Retain the payload until publication unlocks, even if admission rejects it.
        drop(item);
    }

    async fn get_or_insert_tagged<'a>(
        &self,
        key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        codec: Option<CacheCodec>,
        context: CacheOperationContext,
    ) -> Result<(CacheEntry, bool)> {
        let priority = codec.map(|c| c.memory_priority()).unwrap_or(0);
        if (priority > 0 || self.priority_active.load(Ordering::Acquire))
            && let Some(entry) = self
                .priority
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(key)
        {
            return Ok((entry.entry, true));
        }
        #[cfg(test)]
        if let Some((armed, missed, resume)) = &self.pause_next_miss
            && armed.swap(false, Ordering::Relaxed)
        {
            missed.wait();
            resume.wait();
        }
        let generation = self.generation.load(Ordering::Acquire);
        let invalidation_epoch = self.invalidation_epoch.load(Ordering::Acquire);
        let guard = match publication::join(self.cache.store(key), key).await {
            Ok(item) => return Ok((item.entry, true)),
            Err(guard) => guard,
        };
        // The previous owner can have released Quick's placeholder while still
        // publishing to the priority tier, including during the first activation.
        #[cfg(test)]
        if let Some((armed, joined)) = &self.announce_guard
            && armed.swap(false, Ordering::AcqRel)
        {
            joined.wait();
        }
        let resident = {
            let _publication = self.publication(key);
            self.get_entry(key, codec)
        };
        if let Some(entry) = resident {
            return Ok((entry, true));
        }
        let (entry, size_bytes) = loader.await?;
        let submission_id = self.record_write(key, size_bytes);
        if !self.admits_measured_size(size_bytes) {
            return Ok((entry, false));
        }
        let item = QuickEntry {
            entry: entry.clone(),
            size_bytes,
            submission_id,
            type_name: context.type_name(),
            owner: context.owner,
            index_file: self.registered_index_file(context),
        };
        self.publish(
            key,
            item,
            priority,
            generation,
            invalidation_epoch,
            Some(guard),
        );
        Ok((entry, false))
    }

    fn occupancy_by_type(&self) -> CacheOccupancyByType {
        let mut types = BTreeMap::<&'static str, (u64, u64)>::new();
        let mut untagged_size_bytes = 0_u64;
        let mut untagged_num_entries = 0_u64;
        let prioritized = self
            .priority
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot();
        for (key, record) in self.cache.iter().chain(
            prioritized
                .into_iter()
                .map(|(key, _, record)| (key, record)),
        ) {
            let weight = quick_cache::Weighter::weight(&EntryWeighter, &key, &record);
            if let Some(type_name) = record.type_name {
                let totals = types.entry(type_name).or_default();
                totals.0 = totals.0.saturating_add(weight);
                totals.1 = totals.1.saturating_add(1);
            } else {
                untagged_size_bytes = untagged_size_bytes.saturating_add(weight);
                untagged_num_entries = untagged_num_entries.saturating_add(1);
            }
        }
        CacheOccupancyByType {
            types: types
                .into_iter()
                .map(
                    |(type_name, (size_bytes, num_entries))| CacheTypeOccupancy {
                        type_name: type_name.to_string(),
                        size_bytes,
                        num_entries,
                    },
                )
                .collect(),
            untagged_size_bytes,
            untagged_num_entries,
        }
    }
}

#[async_trait]
impl CacheBackend for QuickCacheBackend {
    fn get_immediate(
        &self,
        key: &InternalCacheKey,
        codec: Option<CacheCodec>,
    ) -> ImmediateCacheRead {
        ImmediateCacheRead::Ready(self.get_entry(key, codec))
    }

    fn get_resident_immediate(&self, key: &InternalCacheKey) -> ImmediateCacheRead {
        ImmediateCacheRead::Ready(self.get_entry(key, None))
    }

    fn uses_entry_sizes(&self) -> bool {
        self.capacity.load(Ordering::Acquire) > 0
    }

    async fn get_resident(&self, key: &InternalCacheKey) -> Option<CacheEntry> {
        self.get_entry(key, None)
    }

    /// Membership checks only: priority stamps and quick_cache's reference
    /// bits stay unchanged, so a probed entry is evicted as if never probed.
    async fn peek_resident(&self, key: &InternalCacheKey) -> bool {
        (self.priority_active.load(Ordering::Acquire)
            && self
                .priority
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains(key))
            || self.cache.store(key).contains_key(key)
    }

    async fn get(&self, key: &InternalCacheKey, codec: Option<CacheCodec>) -> Option<CacheEntry> {
        self.get_entry(key, codec)
    }

    async fn get_with_context(
        &self,
        key: &InternalCacheKey,
        codec: Option<CacheCodec>,
        _context: CacheOperationContext,
    ) -> Option<CacheEntry> {
        self.get_entry(key, codec)
    }

    async fn insert(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size_bytes: usize,
        codec: Option<CacheCodec>,
    ) {
        self.insert_tagged(
            key,
            entry,
            size_bytes,
            codec,
            CacheOperationContext::default(),
        )
        .await;
    }

    async fn insert_with_context(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size_bytes: usize,
        codec: Option<CacheCodec>,
        context: CacheOperationContext,
    ) {
        self.insert_tagged(key, entry, size_bytes, codec, context)
            .await;
    }

    async fn get_or_insert<'a>(
        &self,
        key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        codec: Option<CacheCodec>,
    ) -> Result<(CacheEntry, bool)> {
        self.get_or_insert_tagged(key, loader, codec, CacheOperationContext::default())
            .await
    }

    async fn get_or_insert_with_context<'a>(
        &self,
        key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        codec: Option<CacheCodec>,
        context: CacheOperationContext,
    ) -> Result<(CacheEntry, bool)> {
        // Keep resident hits on quick_cache's synchronous one-bit hit path.
        // The context is needed only if the following guarded lookup wins the
        // right to insert a loaded value.
        if let Some(entry) = self.get_entry(key, codec) {
            return Ok((entry, true));
        }
        self.get_or_insert_tagged(key, loader, codec, context).await
    }

    async fn get_or_insert_with_context_outcome<'a>(
        &self,
        key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        codec: Option<CacheCodec>,
        context: CacheOperationContext,
    ) -> Result<(CacheEntry, CacheLoadOutcome)> {
        // Keep resident hits on quick_cache's synchronous one-bit hit path.
        if let Some(entry) = self.get_entry(key, codec) {
            return Ok((entry, CacheLoadOutcome::ResidentHit));
        }
        self.get_or_insert_tagged(key, loader, codec, context)
            .await
            .map(|(entry, was_cached)| {
                let outcome = if was_cached {
                    // quick_cache does not reveal whether this value was found
                    // immediately or received after waiting on a placeholder.
                    CacheLoadOutcome::LoaderSkippedUnknown
                } else {
                    CacheLoadOutcome::Loaded
                };
                (entry, outcome)
            })
    }

    fn register_index_file(
        &self,
        key: InternalCacheKey,
        collection: Option<InternalCacheKey>,
    ) -> Option<Arc<IndexFileRegistration>> {
        // Marking a file shared and selecting prewarm victims must be ordered.
        let _admission = self.admission.read().unwrap_or_else(|e| e.into_inner());
        let mut files = self.index_files.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(file) = files.entries.get(&key).and_then(Weak::upgrade) {
            file.observe(collection);
            return Some(file);
        }
        // Sweep in batches so opening each new file does not scan every live file.
        if files.entries.len() >= files.sweep_at {
            files.entries.retain(|_, file| file.strong_count() != 0);
            files.sweep_at = files.entries.len().saturating_mul(2).max(64);
        }
        let file = Arc::new(IndexFileRegistration::new(key, collection));
        files.entries.insert(key, Arc::downgrade(&file));
        Some(file)
    }

    fn supports_scoped_prewarm(&self) -> bool {
        true
    }

    async fn admit_prewarm(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size_bytes: usize,
        codec: Option<CacheCodec>,
        context: CacheOperationContext,
        policy: &CachePrewarmPolicy,
    ) -> Result<CacheEntry> {
        let wakes = publication::WakeBatch::begin();
        let admission = self.admission.write().unwrap_or_else(|e| e.into_inner());
        let store = self.cache.store(key);
        let mut priority_entries = self.priority.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(resident) = priority_entries
            .peek(key)
            .cloned()
            .or_else(|| store.peek(key))
        {
            return Ok(resident.entry);
        }

        let is_structural = Self::is_structural_type(context.type_name());
        let memory_priority = {
            let base = codec.map(|codec| codec.memory_priority()).unwrap_or(0);
            if is_structural { base.max(4) } else { base }
        };
        let priority_active = self.priority_active.load(Ordering::Acquire);
        let use_priority = priority_active || memory_priority > 0;
        let capacity = self.capacity.load(Ordering::Acquire) as u64;
        let needed = key_footprint(key).saturating_add(size_bytes) as u64;
        let mut global_used = if priority_active {
            priority_entries.bytes() as u64
        } else {
            self.cache.weight()
        };
        let mut global_free = capacity.saturating_sub(global_used);
        // Only fixed Quick shards cap the entry independently. Shared stores
        // can borrow idle capacity, including capacity freed by retired entries.
        let shard = (!use_priority && store.num_shards() > 1).then(|| store.shard_index(key));
        let shard_capacity = shard.map_or(capacity, |_| store.shard_capacity());
        let mut shard_free = match shard {
            Some(_) if global_used.saturating_add(needed) <= shard_capacity => {
                shard_capacity - global_used
            }
            Some(shard) => shard_capacity.saturating_sub(
                self.cache
                    .iter()
                    .filter(|(key, _)| store.shard_index(key) == shard)
                    .map(|(key, item)| quick_cache::Weighter::weight(&EntryWeighter, &key, &item))
                    .sum(),
            ),
            None => capacity,
        };
        let mut victims = Vec::new();
        if size_bytes > 0
            && needed <= capacity
            && needed <= shard_capacity
            && global_free.min(shard_free) < needed
            && policy.reclaim_before.is_some()
        {
            let mut eligible = BTreeMap::<_, Vec<_>>::new();
            let mut collect = |key: InternalCacheKey, weight: u64, item: &QuickEntry| {
                if item
                    .index_file
                    .as_ref()
                    .is_some_and(|file| file.is_shared())
                {
                    return;
                }
                if let Some(owner) = item.owner.filter(|owner| policy.can_reclaim(*owner)) {
                    eligible
                        .entry((owner.version, owner.segment))
                        .or_default()
                        .push((key, weight));
                }
            };
            if priority_active {
                for (key, weight, item) in priority_entries.snapshot() {
                    collect(key, weight as u64, &item);
                }
            } else {
                for (key, item) in self.cache.iter() {
                    collect(
                        key,
                        quick_cache::Weighter::weight(&EntryWeighter, &key, &item),
                        &item,
                    );
                }
            }
            for segment in eligible.into_values() {
                let local_weight: u64 = shard.map_or(0, |shard| {
                    segment
                        .iter()
                        .filter(|(key, _)| store.shard_index(key) == shard)
                        .map(|(_, weight)| *weight)
                        .sum()
                });
                if shard_free < needed && local_weight == 0 {
                    continue;
                }
                shard_free = shard_free.saturating_add(local_weight);
                global_used =
                    global_used.saturating_sub(segment.iter().map(|(_, weight)| *weight).sum());
                global_free = capacity.saturating_sub(global_used);
                victims.extend(segment.into_iter().map(|(key, _)| key));
                if global_free.min(shard_free) >= needed {
                    break;
                }
            }
        }
        if size_bytes == 0 || global_free.min(shard_free) < needed {
            let available = global_free.min(shard_free);
            return Err(crate::Error::invalid_input(format!(
                "index cache prewarm needs {needed} bytes for the next entry but only {available} bytes are available after eligible reclamation (cache capacity {capacity} bytes)"
            )));
        }

        let dropped: Vec<_> = victims
            .into_iter()
            .filter_map(|victim| {
                if priority_active {
                    priority_entries.remove(&victim)
                } else {
                    self.cache.remove(&victim).map(|(_, item)| item)
                }
            })
            .collect();
        drop(priority_entries);
        self.record_explicit_removals(&dropped);

        let submission_id = self.record_write(key, size_bytes);
        let item = QuickEntry {
            entry: entry.clone(),
            size_bytes,
            submission_id,
            type_name: context.type_name(),
            owner: context.owner,
            index_file: self.registered_index_file(context),
        };
        let mut resized = Vec::new();
        let (displaced, removals) = if use_priority {
            let (displaced, _) = self.admit_priority(
                *key,
                item,
                memory_priority,
                self.generation.load(Ordering::Acquire),
                false,
            );
            (displaced, None)
        } else {
            // The admission guard keeps the free space available through
            // insertion, so a shared store only needs to borrow idle capacity.
            (
                Vec::new(),
                Some(self.cache.admit(key, item, None, false, &mut resized)),
            )
        };
        let resident = self
            .priority
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(key)
            || store.contains_key(key);
        drop(admission);
        drop(wakes);
        if let Some(Ok(removals)) = removals {
            removals.finish(&self.metrics, Some((*key, submission_id)));
        }
        drop((dropped, resized, displaced));
        if !resident {
            return Err(crate::Error::invalid_input(format!(
                "index cache declined a {needed}-byte prewarm entry (cache capacity {capacity} bytes)"
            )));
        }
        Ok(entry)
    }

    async fn invalidate(&self, key: &InternalCacheKey) {
        // Hold admission across both removals because publication can move an
        // entry from the Quick store to the priority tier.
        let admission = self.admission.write().unwrap_or_else(|e| e.into_inner());
        let resident = self.cache.remove(key);
        let prioritized = self
            .priority
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key);
        // Bump invalidation_epoch *after* removing the placeholder while still
        // holding `admission.write()` so any loader whose placeholder was wiped
        // by `remove()` is guaranteed to observe the newer epoch in `publish()`.
        self.invalidation_epoch.fetch_add(1, Ordering::AcqRel);
        drop(admission);
        drop((resident, prioritized));
    }

    async fn clear(&self) {
        let mut resized = Vec::new();
        let admission = self.admission.write().unwrap_or_else(|e| e.into_inner());
        let dropped = {
            let mut entries = self.priority.lock().unwrap_or_else(|e| e.into_inner());
            self.generation.fetch_add(1, Ordering::AcqRel);
            let dropped = entries.clear();
            self.cache.clear(&mut resized);
            // Bump invalidation_epoch after `cache.clear()` as well so loaders
            // that joined between `generation` increment and `cache.clear()`
            // still see `stale_guard == true` in `publish()`.
            self.invalidation_epoch.fetch_add(1, Ordering::AcqRel);
            self.cache
                .set_capacity(self.capacity.load(Ordering::Acquire) as u64, &mut resized);
            self.priority_drained.store(false, Ordering::Release);
            self.priority_active.store(false, Ordering::Release);
            dropped
        };
        drop(admission);
        drop((resized, dropped));
    }

    fn clear_epoch(&self) -> Option<u64> {
        Some(self.generation.load(Ordering::Acquire))
    }

    async fn num_entries(&self) -> usize {
        self.cache.len()
            + self
                .priority
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len()
    }

    async fn size_bytes(&self) -> usize {
        self.cache.weight() as usize
            + self
                .priority
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .bytes()
    }

    fn capacity_bytes(&self) -> Option<usize> {
        Some(self.capacity.load(Ordering::Acquire))
    }

    fn max_entry_bytes(&self) -> Option<u64> {
        Some(
            self.cache
                .max_entry_bytes(self.capacity.load(Ordering::Acquire)),
        )
    }

    fn set_capacity(&self, capacity: usize) -> crate::Result<()> {
        Self::set_capacity(self, capacity);
        Ok(())
    }

    fn diagnostics(&self) -> CacheBackendDiagnostics {
        self.metrics.snapshot(
            CacheBackendKind::Quick,
            self.capacity.load(Ordering::Acquire),
            self.approx_size_bytes(),
            self.approx_num_entries(),
        )
    }

    async fn diagnostics_with_types(
        &self,
        _mode: CacheSnapshotMode,
    ) -> (CacheBackendDiagnostics, Option<CacheOccupancyByType>) {
        (self.diagnostics(), Some(self.occupancy_by_type()))
    }

    fn approx_num_entries(&self) -> usize {
        self.cache.len()
            + self
                .priority
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len()
    }

    fn approx_size_bytes(&self) -> usize {
        self.cache.weight() as usize
            + self
                .priority
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .bytes()
    }

    fn deep_size_of_entries(
        &self,
        context: &mut Context,
        size_of_entry: &dyn Fn(&CacheEntry, &mut Context) -> Option<usize>,
    ) -> Option<usize> {
        let prioritized: usize = self
            .priority
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot()
            .into_iter()
            .map(|(key, _, value)| {
                key_footprint(&key)
                    + size_of_entry(&value.entry, context).unwrap_or(value.size_bytes)
            })
            .sum();
        Some(
            prioritized
                + self
                    .cache
                    .iter()
                    .map(|(key, record)| {
                        key_footprint(&key)
                            + size_of_entry(&record.entry, context).unwrap_or(record.size_bytes)
                    })
                    .sum::<usize>(),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::marker::PhantomData;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::cache::{CacheKey, CacheLoadOrigin, CacheTier, LanceCache};

    const TEST_CAPACITY: usize = 1_000;

    struct TestKey<T: 'static> {
        key: String,
        _phantom: PhantomData<T>,
    }

    impl<T: 'static> TestKey<T> {
        fn new(key: &str) -> Self {
            Self {
                key: key.to_string(),
                _phantom: PhantomData,
            }
        }
    }

    impl<T: 'static> CacheKey for TestKey<T> {
        type ValueType = T;
        fn key(&self) -> std::borrow::Cow<'_, str> {
            std::borrow::Cow::Borrowed(&self.key)
        }
        fn type_name() -> &'static str {
            std::any::type_name::<T>()
        }
    }

    #[rstest::rstest]
    #[case::clock(false, false)]
    #[case::priority(true, false)]
    #[case::shared_clock(false, true)]
    #[tokio::test]
    async fn scoped_prewarm_reclaims_only_older_unprotected_segments(
        #[case] priority: bool,
        #[case] shared: bool,
    ) {
        let key = |id| InternalCacheKey::from_bytes([id; 16]);
        let codec = priority.then(|| {
            CacheCodec::new("test.priority", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
                .with_memory_priority(3)
        });
        let context = |collection, segment, version| {
            let mut context = CacheOperationContext::default();
            context.owner = Some(CacheEntryOwner {
                collection: key(collection),
                segment: key(segment),
                version,
            });
            context
        };
        let weight = key_footprint(&key(0)) + 32;
        let backend = if shared {
            QuickCacheBackend::build(5 * weight, 4, true)
        } else {
            QuickCacheBackend::with_capacity(5 * weight)
        };
        let index = 20;
        // Two partitions of the same old segment, a retained old segment,
        // and an entry from another table, branch, or index collection.
        for (id, owner) in [
            (1, context(index, 10, 1)),
            (2, context(index, 10, 1)),
            (3, context(index, 11, 1)),
            (4, context(21, 12, 1)),
        ] {
            backend
                .insert_with_context(&key(id), Arc::new(id), 32, codec, owner)
                .await;
        }
        let mut policy = CachePrewarmPolicy {
            collection: key(index),
            reclaim_before: None,
            protected_segments: [key(11), key(13)].into_iter().collect(),
        };
        backend
            .admit_prewarm(
                &key(5),
                Arc::new(5u64),
                32,
                codec,
                context(index, 13, 2),
                &policy,
            )
            .await
            .unwrap();
        assert!(
            backend.peek_resident(&key(1)).await,
            "free space should be used first"
        );

        // In shared mode this key lands beside the unrelated entry (4),
        // so it must borrow the space freed in a retired entry's shard.
        let error = backend
            .admit_prewarm(
                &key(8),
                Arc::new(8u64),
                32,
                codec,
                context(index, 13, 2),
                &policy,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("only 0 bytes are available"));
        assert!(
            backend.peek_resident(&key(2)).await,
            "historical prewarm cannot reclaim"
        );

        policy.reclaim_before = Some(2);
        backend
            .admit_prewarm(
                &key(8),
                Arc::new(8u64),
                32,
                codec,
                context(index, 13, 2),
                &policy,
            )
            .await
            .unwrap();
        for id in [1, 2] {
            assert!(
                !backend.peek_resident(&key(id)).await,
                "old segment partition {id}"
            );
        }
        for id in [3, 4, 5, 8] {
            assert!(
                backend.peek_resident(&key(id)).await,
                "protected entry {id}"
            );
        }
    }

    #[tokio::test]
    async fn scoped_prewarm_uses_the_destination_shard_budget() {
        let entry_bytes = 32;
        let weight = key_footprint(&InternalCacheKey::from_bytes([0; 16])) + entry_bytes;
        let backend = QuickCacheBackend::with_shards(4 * weight, 2);
        let keys = keys_in_shard(&backend, 0, 3);
        let collection = InternalCacheKey::from_bytes([42; 16]);
        let mut context = CacheOperationContext::default();
        context.owner = Some(CacheEntryOwner {
            collection,
            segment: keys[0],
            version: 1,
        });
        backend
            .insert_with_context(&keys[0], Arc::new(0u64), entry_bytes, None, context)
            .await;
        backend
            .insert(&keys[1], Arc::new(1u64), entry_bytes, None)
            .await;
        let mut policy = CachePrewarmPolicy {
            collection,
            reclaim_before: None,
            protected_segments: [keys[2]].into_iter().collect(),
        };
        let error = backend
            .admit_prewarm(
                &keys[2],
                Arc::new(2u64),
                entry_bytes,
                None,
                context,
                &policy,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("only 0 bytes are available"));
        assert_eq!(backend.size_bytes().await, 2 * weight);

        policy.reclaim_before = Some(2);
        context.owner = Some(CacheEntryOwner {
            collection,
            segment: keys[2],
            version: 2,
        });
        backend
            .admit_prewarm(
                &keys[2],
                Arc::new(2u64),
                entry_bytes,
                None,
                context,
                &policy,
            )
            .await
            .unwrap();
        assert!(!backend.peek_resident(&keys[0]).await);
        assert!(backend.peek_resident(&keys[1]).await);
        assert!(backend.peek_resident(&keys[2]).await);
    }

    #[rstest::rstest]
    #[case::already_active(1024, true)]
    #[case::first_priority_admission(1024, false)]
    #[case::disabled(0, true)]
    #[test]
    fn late_priority_miss_loads_once(#[case] capacity: usize, #[case] already_active: bool) {
        let mut backend = QuickCacheBackend::with_shared_capacity(capacity);
        backend.pause_next_miss = Some((
            AtomicBool::new(true),
            std::sync::Barrier::new(2),
            std::sync::Barrier::new(2),
        ));
        let codec = CacheCodec::new("test.late", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(2);
        let key = InternalCacheKey::from_bytes([1; 16]);
        let owners = AtomicUsize::new(0);
        if already_active {
            futures::executor::block_on(backend.insert(
                &InternalCacheKey::from_bytes([2; 16]),
                Arc::new(0u64),
                8,
                Some(codec),
            ));
        }
        // Both callers use the same key and codec. A tagged key can activate
        // priority, and ordinary untagged keys share an already active tier.
        let request_codec = (!already_active).then_some(codec);
        let read = || {
            futures::executor::block_on(backend.get_or_insert(
                &key,
                Box::pin(async {
                    let owner = owners.fetch_add(1, Ordering::Relaxed) + 1;
                    Ok((Arc::new(owner) as CacheEntry, size_of::<usize>()))
                }),
                request_codec,
            ))
            .unwrap()
        };
        let (first, late) = std::thread::scope(|scope| {
            // This request passed its initial tier lookup and has yet to join Quick.
            let late = scope.spawn(read);
            let (_, missed, resume) = backend.pause_next_miss.as_ref().unwrap();
            missed.wait();
            let first = read();
            resume.wait();
            (first, late.join().unwrap())
        });
        let count = owners.load(Ordering::Relaxed);
        let retained = capacity > 0;
        assert_eq!(
            count,
            if retained { 1 } else { 2 },
            "capacity={capacity} already_active={already_active}"
        );
        assert!(!first.1);
        assert_eq!(late.1, retained);
        assert_eq!(Arc::ptr_eq(&first.0, &late.0), retained);
        assert_eq!(
            futures::executor::block_on(backend.peek_resident(&key)),
            retained
        );
    }

    #[rstest::rstest]
    #[case::existing(true)]
    #[case::first(false)]
    #[test]
    fn guard_obtained_between_quick_release_and_priority_publication(#[case] active: bool) {
        let key = InternalCacheKey::from_bytes([24; 16]);
        let mut backend = QuickCacheBackend::with_capacity(128);
        backend.handoff_pause = Some((key, std::sync::Barrier::new(2), std::sync::Barrier::new(2)));
        backend.announce_guard = Some((AtomicBool::new(false), std::sync::Barrier::new(2)));
        let codec = CacheCodec::new("test.handoff", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(2);
        if active {
            futures::executor::block_on(backend.insert(
                &InternalCacheKey::from_bytes([25; 16]),
                Arc::new(()),
                8,
                Some(codec),
            ));
        }
        let owners = AtomicUsize::new(0);
        let load = || {
            futures::executor::block_on(backend.get_or_insert(
                &key,
                Box::pin(async {
                    owners.fetch_add(1, Ordering::Relaxed);
                    // At 126/128 bytes Quick refuses this value on the first transition.
                    // The priority tier can retain it.
                    Ok((Arc::new(42u64) as CacheEntry, 110))
                }),
                if active { None } else { Some(codec) },
            ))
            .unwrap()
        };
        std::thread::scope(|scope| {
            let first = scope.spawn(load);
            let (_, ready, resume) = backend.handoff_pause.as_ref().unwrap();
            ready.wait();
            assert!(!backend.cache.store(&key).contains_key(&key));
            let (armed, joined) = backend.announce_guard.as_ref().unwrap();
            armed.store(true, Ordering::Release);
            let late = scope.spawn(load);
            joined.wait();
            resume.wait();
            let a = first.join().unwrap();
            let b = late.join().unwrap();
            assert!(!a.1 && b.1 && Arc::ptr_eq(&a.0, &b.0));
        });
        assert_eq!(owners.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn ordinary_miss_and_publication_ignore_priority_mutex() {
        let backend = QuickCacheBackend::with_shared_capacity(4096);
        let key = InternalCacheKey::from_bytes([22; 16]);
        std::thread::scope(|scope| {
            let held = backend.priority.lock().unwrap();
            let (send, recv) = std::sync::mpsc::channel();
            let backend = &backend;
            scope.spawn(move || {
                let result = futures::executor::block_on(backend.get_or_insert(
                    &key,
                    Box::pin(async { Ok((Arc::new(17u64) as CacheEntry, 8)) }),
                    None,
                ))
                .unwrap();
                send.send(result.1).unwrap();
            });
            let completed = recv.recv_timeout(std::time::Duration::from_secs(5));
            drop(held);
            assert_eq!(completed, Ok(false));
        });
    }

    #[rstest::rstest]
    #[case::replace_then_evict(false)]
    #[case::clear_then_reopen(true)]
    #[tokio::test]
    async fn old_completion_cannot_overwrite_reopened_cohort(#[case] clear: bool) {
        let backend = QuickCacheBackend::with_shared_capacity(1024);
        let key = InternalCacheKey::from_bytes([21; 16]);
        let codec = CacheCodec::new("test.aba", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(2);
        backend
            .insert(
                &InternalCacheKey::from_bytes([12; 16]),
                Arc::new(0u64),
                8,
                Some(codec),
            )
            .await;
        let load = |id: u64, gate: tokio::sync::oneshot::Receiver<()>| {
            backend.get_or_insert(
                &key,
                Box::pin(async move {
                    gate.await.unwrap();
                    Ok((Arc::new(id) as CacheEntry, 8))
                }),
                Some(codec),
            )
        };
        let join = || {
            backend.get_or_insert(
                &key,
                Box::pin(async { panic!("waiter became owner") }),
                Some(codec),
            )
        };
        let (old_tx, wait) = tokio::sync::oneshot::channel();
        let mut old = Box::pin(load(1, wait));
        assert!(futures::poll!(old.as_mut()).is_pending());
        let mut before = Box::pin(join());
        assert!(futures::poll!(before.as_mut()).is_pending());
        if clear {
            backend.clear().await;
        } else {
            backend.insert(&key, Arc::new(9u64), 8, Some(codec)).await;
            backend.set_capacity(0);
            backend.set_capacity(1024);
        }
        let (new_tx, wait) = tokio::sync::oneshot::channel();
        let mut fresh = Box::pin(load(2, wait));
        assert!(futures::poll!(fresh.as_mut()).is_pending());
        let mut after = Box::pin(join());
        assert!(futures::poll!(after.as_mut()).is_pending());
        old_tx.send(()).unwrap();
        let old = old.await.unwrap();
        let before = before.await.unwrap();
        assert!(!old.1 && before.1 && Arc::ptr_eq(&old.0, &before.0));
        assert!(!backend.peek_resident(&key).await);
        assert!(futures::poll!(after.as_mut()).is_pending());
        new_tx.send(()).unwrap();
        let current = fresh.await.unwrap();
        let after = after.await.unwrap();
        assert!(!current.1 && after.1 && Arc::ptr_eq(&current.0, &after.0));
        assert_eq!(current.0.downcast_ref::<u64>(), Some(&2));
        assert!(Arc::ptr_eq(
            &backend.get_resident(&key).await.unwrap(),
            &current.0
        ));
    }

    #[tokio::test]
    async fn waiter_wakes_after_priority_publication_unlocks() {
        use std::task::{Context, Wake, Waker};
        struct Reenter {
            backend: Arc<QuickCacheBackend>,
            key: InternalCacheKey,
            observed: AtomicBool,
        }
        impl Wake for Reenter {
            fn wake(self: Arc<Self>) {
                assert!(self.backend.priority.try_lock().is_ok());
                let index = usize::from(self.key.as_bytes()[0]) % self.backend.publications.len();
                assert!(self.backend.publications[index].try_lock().is_ok());
                assert!(self.backend.get_entry(&self.key, None).is_some());
                self.observed.store(true, Ordering::Relaxed);
            }
        }
        let backend = Arc::new(QuickCacheBackend::with_shared_capacity(1024));
        let key = InternalCacheKey::from_bytes([42; 16]);
        let codec = CacheCodec::new("test.wake", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(2);
        let (begin, wait) = tokio::sync::oneshot::channel();
        let mut active = Box::pin(backend.get_or_insert(
            &key,
            Box::pin(async {
                wait.await.unwrap();
                Ok((Arc::new(42u64) as CacheEntry, 8))
            }),
            Some(codec),
        ));
        assert!(futures::poll!(active.as_mut()).is_pending());
        let probe = Arc::new(Reenter {
            backend: backend.clone(),
            key,
            observed: AtomicBool::new(false),
        });
        let waker = Waker::from(probe.clone());
        let mut join = Box::pin(backend.get_or_insert(
            &key,
            Box::pin(async { panic!("unexpected loader") }),
            None,
        ));
        assert!(
            std::future::Future::poll(join.as_mut(), &mut Context::from_waker(&waker)).is_pending()
        );
        begin.send(()).unwrap();
        assert!(!active.await.unwrap().1);
        assert!(probe.observed.load(Ordering::Relaxed));
        assert!(join.await.unwrap().1);
    }

    #[rstest::rstest]
    #[case::clock(false, false)]
    #[case::priority(true, false)]
    #[case::shared_clock(false, true)]
    #[tokio::test]
    async fn invalidate_removes_only_the_target_entry(
        #[case] priority: bool,
        #[case] shared: bool,
    ) {
        let backend = if shared {
            QuickCacheBackend::build(1024, 4, true)
        } else {
            QuickCacheBackend::with_capacity(1024)
        };
        let codec = priority.then(|| {
            CacheCodec::new("test.priority", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
                .with_memory_priority(3)
        });
        let stale = InternalCacheKey::from_bytes([1; 16]);
        let live = InternalCacheKey::from_bytes([2; 16]);
        backend.insert(&stale, Arc::new(1_u64), 8, codec).await;
        backend.insert(&live, Arc::new(2_u64), 8, codec).await;
        assert!(backend.get(&stale, codec).await.is_some());

        backend.invalidate(&stale).await;

        assert!(backend.get(&stale, codec).await.is_none());
        assert!(backend.get(&live, codec).await.is_some());
        assert_eq!(backend.num_entries().await, 1);
        // Invalidating an absent key is a safe no-op.
        backend.invalidate(&stale).await;
        assert_eq!(backend.num_entries().await, 1);
    }

    #[tokio::test]
    async fn priority_transition_preserves_inflight_loads() {
        let cache = Arc::new(QuickCacheBackend::with_capacity(1024));
        let key = |id| InternalCacheKey::from_bytes([id; 16]);
        let codec = CacheCodec::new("test.priority", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(3);
        let context = CacheOperationContext::new("test.priority", CacheLoadOrigin::Demand);
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        let loading_cache = cache.clone();
        let loading = tokio::spawn(async move {
            loading_cache
                .get_or_insert_with_context(
                    &key(1),
                    Box::pin(async move {
                        started_tx.send(()).unwrap();
                        release_rx.await.unwrap();
                        Ok((Arc::new(1u64) as CacheEntry, 32))
                    }),
                    Some(codec),
                    context,
                )
                .await
                .unwrap()
        });
        started_rx.await.unwrap();
        cache
            .insert_with_context(&key(2), Arc::new(2u64), 32, Some(codec), context)
            .await;
        release_tx.send(()).unwrap();
        loading.await.unwrap();
        assert!(cache.get_resident(&key(1)).await.is_some());
        assert!(cache.get_resident(&key(2)).await.is_some());
        let (snapshot, occupancy) = cache
            .diagnostics_with_types(CacheSnapshotMode::Approximate)
            .await;
        assert_eq!(snapshot.num_entries, Some(2));
        assert_eq!(snapshot.size_bytes, Some(96));
        assert_eq!(snapshot.size_removals, Some(0));
        assert_eq!(snapshot.lost_placeholder_rejections, Some(0));
        let occupancy = occupancy.unwrap();
        assert_eq!(occupancy.types[0].type_name, "test.priority");
        assert_eq!(occupancy.types[0].num_entries, 2);
        assert_eq!(occupancy.types[0].size_bytes, 96);
    }

    #[rstest::rstest]
    #[case::recommended(QuickCacheShardPolicy::Recommended)]
    #[case::single(QuickCacheShardPolicy::Single)]
    #[tokio::test]
    async fn priority_budget_retains_metadata_and_singleflight_entries(
        #[case] shard_policy: QuickCacheShardPolicy,
    ) {
        let cache = QuickCacheBackend::with_shard_policy(160, shard_policy);
        let key = |id| InternalCacheKey::from_bytes([id; 16]);
        let codec = CacheCodec::new("test.priority", 1, |_, _| Ok(()), |_| Ok(Arc::new(())));
        let context = CacheOperationContext::new("test.metadata", CacheLoadOrigin::Demand);
        cache
            .insert_with_context(&key(0), Arc::new(0u64), 32, None, context)
            .await;
        for (id, priority) in [(1, 3), (2, 2), (3, 1)] {
            cache
                .insert(
                    &key(id),
                    Arc::new(id),
                    32,
                    Some(codec.with_memory_priority(priority)),
                )
                .await;
        }
        assert!(cache.get_resident(&key(0)).await.is_some());
        assert!(cache.get_resident(&key(1)).await.is_some());
        assert!(cache.get_resident(&key(2)).await.is_some());
        assert!(cache.get_resident(&key(3)).await.is_none());
        // Priority admission disables Quick's ordinary budget, but callers
        // must still see the configured budget for the active priority tier.
        assert_eq!(cache.capacity_bytes(), Some(160));
        let (snapshot, occupancy) = cache
            .diagnostics_with_types(CacheSnapshotMode::Approximate)
            .await;
        assert_eq!(snapshot.num_entries, Some(3));
        assert_eq!(snapshot.size_bytes, Some(144));
        assert_eq!(snapshot.write_attempts, Some(4));
        assert_eq!(snapshot.size_removals, Some(1));
        assert_eq!(snapshot.size_removed_bytes, Some(48));
        let occupancy = occupancy.unwrap();
        assert_eq!(occupancy.types[0].type_name, "test.metadata");
        assert_eq!(occupancy.types[0].num_entries, 1);
        assert_eq!(occupancy.types[0].size_bytes, 48);
        assert_eq!(occupancy.untagged_num_entries, 2);
        assert_eq!(occupancy.untagged_size_bytes, 96);
        let (_, outcome) = cache
            .get_or_insert_with_context_outcome(
                &key(4),
                Box::pin(async { Ok((Arc::new(4u64) as CacheEntry, 32)) }),
                None,
                context,
            )
            .await
            .unwrap();
        assert_eq!(outcome, CacheLoadOutcome::Loaded);
        let (_, outcome) = cache
            .get_or_insert_with_context_outcome(
                &key(4),
                Box::pin(async { panic!("resident entry reloaded") }),
                None,
                context,
            )
            .await
            .unwrap();
        assert_eq!(outcome, CacheLoadOutcome::ResidentHit);
        assert!(cache.get_resident(&key(2)).await.is_none());
        assert!(cache.size_bytes().await <= 160);
        assert_eq!(cache.diagnostics().size_removals, Some(2));
        cache
            .insert_with_context(&key(4), Arc::new(4u64), 32, None, context)
            .await;
        assert_eq!(cache.diagnostics().size_removals, Some(2));
        assert_eq!(cache.diagnostics().write_attempts, Some(6));
        cache.clear().await;
        assert_eq!(cache.num_entries().await, 0);
        assert_eq!(cache.capacity_bytes(), Some(160));
        cache.insert(&key(0), Arc::new(0u64), 32, None).await;
        assert!(cache.get_resident(&key(0)).await.is_some());
    }

    #[tokio::test]
    async fn structural_ivf_entries_survive_sign_plane_pressure() {
        // Capacity holds 3 entries of weight 48 (16-byte key + 32-byte payload).
        let cache = QuickCacheBackend::with_shard_policy(144, QuickCacheShardPolicy::Single);
        let key = |id| InternalCacheKey::from_bytes([id; 16]);
        let plane_codec = CacheCodec::new("test.plane", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(3);
        let state_ctx = CacheOperationContext::new("IvfIndexState", CacheLoadOrigin::Demand);
        let resident_ctx =
            CacheOperationContext::new("IvfRqResidentColumns", CacheLoadOrigin::Demand);

        // Insert structural entries before priority activation so both the
        // migration path and direct priority admission are covered.
        cache
            .insert_with_context(&key(1), Arc::new(1u64), 32, None, state_ctx)
            .await;
        cache
            .insert_with_context(&key(2), Arc::new(2u64), 32, None, resident_ctx)
            .await;

        // Stream multiple priority-3 sign planes exceeding capacity. Structural
        // entries must survive while older sign planes are evicted instead.
        for id in 10..=14 {
            cache
                .insert(&key(id), Arc::new(u64::from(id)), 32, Some(plane_codec))
                .await;
        }
        assert!(cache.get_resident(&key(1)).await.is_some());
        assert!(cache.get_resident(&key(2)).await.is_some());
        assert!(cache.get_resident(&key(14)).await.is_some());
        assert!(cache.get_resident(&key(10)).await.is_none());
        assert!(cache.size_bytes().await <= 144);

        // Structural entries still respect strict capacity when they compete
        // with newer structural entries.
        cache
            .insert_with_context(&key(3), Arc::new(3u64), 32, None, resident_ctx)
            .await;
        cache
            .insert_with_context(&key(4), Arc::new(4u64), 32, None, resident_ctx)
            .await;
        assert!(cache.size_bytes().await <= 144);
        assert!(cache.get_resident(&key(14)).await.is_none());
        assert!(cache.get_resident(&key(4)).await.is_some());
    }

    #[tokio::test]
    async fn first_guarded_sign_plane_load_preserves_structural_donor_under_pressure() {
        // 1,024-byte shared cache with a 496-byte (16 + 480) structural donor and
        // an incoming 916-byte (16 + 900) guarded priority-3 sign plane: together
        // they exceed capacity, so the first guarded transition must migrate the
        // structural donor at priority 4 before admitting the plane rather than
        // letting Quick evict the donor and drop its live handle.
        let cache = QuickCacheBackend::build(1024, 4, true);
        let donor_key = InternalCacheKey::from_bytes([1; 16]);
        let plane_key = InternalCacheKey::from_bytes([2; 16]);
        let fitting_plane_key = InternalCacheKey::from_bytes([3; 16]);
        let plane_codec = CacheCodec::new("test.plane", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(3);
        let state_ctx = CacheOperationContext::new("IvfIndexState", CacheLoadOrigin::Demand);

        let donor = Arc::new(42u64);
        let donor_weak = Arc::downgrade(&donor);
        cache
            .insert_with_context(&donor_key, donor, 480, None, state_ctx)
            .await;

        let (_loaded, hit) = cache
            .get_or_insert(
                &plane_key,
                Box::pin(async { Ok((Arc::new(7u64) as CacheEntry, 900)) }),
                Some(plane_codec),
            )
            .await
            .unwrap();
        assert!(!hit);
        assert!(
            donor_weak.upgrade().is_some(),
            "first guarded sign-plane load must not drop the structural donor's live handle"
        );
        assert!(cache.get_resident(&donor_key).await.is_some());
        assert!(cache.size_bytes().await <= 1024);

        // A fitting priority-3 sign plane still caches alongside the structural donor.
        let (_loaded, hit) = cache
            .get_or_insert(
                &fitting_plane_key,
                Box::pin(async { Ok((Arc::new(8u64) as CacheEntry, 400)) }),
                Some(plane_codec),
            )
            .await
            .unwrap();
        assert!(!hit);
        assert!(cache.get_resident(&donor_key).await.is_some());
        assert!(cache.get_resident(&fitting_plane_key).await.is_some());
        assert!(cache.size_bytes().await <= 1024);
    }

    #[test]
    fn concurrent_guarded_sign_plane_loaders_preserve_structural_donor_under_pressure() {
        // A guarded priority-3 sign-plane loader finishing concurrently with
        // first guarded structural (`IvfIndexState`) publication in a
        // 1,024-byte shared cache, while an unrelated key invalidation bumps
        // `invalidation_epoch` DURING the guarded structural load before its
        // first publication: the structural entry must still activate priority
        // mode exclusively on publish and never sit evictable in `self.cache`.
        let mut cache = QuickCacheBackend::build(1024, 4, true);
        let donor_key = InternalCacheKey::from_bytes([1; 16]);
        let plane_b = InternalCacheKey::from_bytes([3; 16]);
        let unrelated_key = InternalCacheKey::from_bytes([4; 16]);
        cache.priority_snapshot_pause =
            Some((std::sync::Barrier::new(2), std::sync::Barrier::new(2)));
        cache.publish_before_admission_read = Some((plane_b, std::sync::Barrier::new(2)));
        let plane_codec = CacheCodec::new("test.plane", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(3);
        let state_ctx = CacheOperationContext::new("IvfIndexState", CacheLoadOrigin::Demand);

        let donor = Arc::new(42u64);
        let donor_weak = Arc::downgrade(&donor);

        let b_in_loader = std::sync::Barrier::new(2);
        let b_release = std::sync::Barrier::new(2);
        let donor_in_loader = std::sync::Barrier::new(2);
        let donor_release = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            // Start Loader B first while `priority_active == false` so it holds
            // its singleflight guard before structural publication activates
            // priority mode.
            let loader_b = scope.spawn(|| {
                futures::executor::block_on(cache.get_or_insert(
                    &plane_b,
                    Box::pin(async {
                        b_in_loader.wait();
                        b_release.wait();
                        Ok((Arc::new(8u64) as CacheEntry, 900))
                    }),
                    Some(plane_codec),
                ))
                .unwrap()
            });
            b_in_loader.wait();

            // Start a guarded structural load and bump `invalidation_epoch` via
            // an unrelated key invalidation BEFORE its first publication.
            let publish_donor = scope.spawn(|| {
                futures::executor::block_on(cache.get_or_insert_with_context(
                    &donor_key,
                    Box::pin(async {
                        donor_in_loader.wait();
                        donor_release.wait();
                        Ok((donor as CacheEntry, 480))
                    }),
                    None,
                    state_ctx,
                ))
                .unwrap()
            });
            donor_in_loader.wait();
            futures::executor::block_on(cache.invalidate(&unrelated_key));
            donor_release.wait();

            let (snapshotted, resume) = cache.priority_snapshot_pause.as_ref().unwrap();
            // Structural publication must STILL enter exclusive activation
            // despite the mid-load `invalidation_epoch` bump.
            snapshotted.wait();

            // Release Loader B into `publish`: it reaches `admission.read()`
            // and must wait behind structural activation rather than admitting
            // into a non-zero Quick store.
            b_release.wait();
            let (_, b_at_admission) = cache.publish_before_admission_read.as_ref().unwrap();
            b_at_admission.wait();

            resume.wait();
            let _ = publish_donor.join().unwrap();
            let _ = loader_b.join().unwrap();
        });

        assert!(
            donor_weak.upgrade().is_some(),
            "structural donor handle must remain pinned after concurrent guarded loads"
        );
        assert!(futures::executor::block_on(cache.get_resident(&donor_key)).is_some());
        assert!(futures::executor::block_on(cache.size_bytes()) <= 1024);
    }

    #[test]
    fn structural_publish_waits_for_inflight_sign_plane_migration() {
        // Opposite ordering: a guarded priority-3 sign-plane publisher enters
        // `migrate_cache_to_priority_locked` first and pauses before shrinking
        // `self.cache` to 0. Because `priority_drained` stays `false` until
        // `set_capacity(0)` finishes, a concurrent guarded structural publisher
        // that already passed `get_entry` must take the exclusive-activation
        // wait path (`admission.write()`) instead of admitting into the
        // still-evictable Quick store.
        let mut cache = QuickCacheBackend::build(1024, 4, true);
        let donor_key = InternalCacheKey::from_bytes([11; 16]);
        let plane_key = InternalCacheKey::from_bytes([12; 16]);
        cache.priority_snapshot_pause =
            Some((std::sync::Barrier::new(2), std::sync::Barrier::new(2)));
        cache.structural_before_exclusive_admission = Some((donor_key, std::sync::Barrier::new(2)));
        let plane_codec = CacheCodec::new("test.plane", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(3);
        let state_ctx = CacheOperationContext::new("IvfIndexState", CacheLoadOrigin::Demand);

        let donor = Arc::new(99u64);
        let donor_weak = Arc::downgrade(&donor);
        let donor_in_loader = std::sync::Barrier::new(2);
        let donor_release = std::sync::Barrier::new(2);

        std::thread::scope(|scope| {
            // Start the structural donor loader before migration begins so it
            // clears `get_entry` while `priority_active == false` and pauses
            // inside its loader without holding any cache locks.
            let donor_loader = scope.spawn(|| {
                futures::executor::block_on(cache.get_or_insert_with_context(
                    &donor_key,
                    Box::pin(async {
                        donor_in_loader.wait();
                        donor_release.wait();
                        Ok((donor as CacheEntry, 480))
                    }),
                    None,
                    state_ctx,
                ))
                .unwrap()
            });
            donor_in_loader.wait();

            let plane_loader = scope.spawn(|| {
                futures::executor::block_on(cache.get_or_insert(
                    &plane_key,
                    Box::pin(async { Ok((Arc::new(7u64) as CacheEntry, 900)) }),
                    Some(plane_codec),
                ))
                .unwrap()
            });
            let (snapshotted, resume) = cache.priority_snapshot_pause.as_ref().unwrap();
            // Sign-plane publisher is inside `migrate_cache_to_priority_locked`
            // holding `admission.read()` and `priority`, before `set_capacity(0)`.
            snapshotted.wait();

            // Release the structural donor into `publish_entry` while migration
            // is paused with `priority_drained == false`.
            donor_release.wait();
            // Deterministic proof that structural publish saw `priority_drained == false`
            // and entered the `admission.write()` serialization path while the
            // sign-plane migration was still in progress.
            let (_, donor_at_exclusive) = cache
                .structural_before_exclusive_admission
                .as_ref()
                .unwrap();
            donor_at_exclusive.wait();

            resume.wait();
            let _ = plane_loader.join().unwrap();
            let _ = donor_loader.join().unwrap();
        });

        assert!(
            donor_weak.upgrade().is_some(),
            "structural donor must survive sign-plane-first migration without entering evictable Quick storage"
        );
        assert!(futures::executor::block_on(cache.get_resident(&donor_key)).is_some());
        assert!(futures::executor::block_on(cache.size_bytes()) <= 1024);
    }

    #[tokio::test]
    async fn structural_prewarm_pins_in_priority_storage_against_sign_plane_load() {
        let cache = QuickCacheBackend::build(1024, 4, true);
        let donor_key = InternalCacheKey::from_bytes([21; 16]);
        let plane_key = InternalCacheKey::from_bytes([22; 16]);
        let plane_codec = CacheCodec::new("test.plane", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(3);
        let state_ctx = CacheOperationContext::new("IvfIndexState", CacheLoadOrigin::Warm);
        let policy = CachePrewarmPolicy {
            collection: InternalCacheKey::from_bytes([23; 16]),
            reclaim_before: None,
            protected_segments: Default::default(),
        };

        let donor = Arc::new(123u64);
        let donor_weak = Arc::downgrade(&donor);
        cache
            .admit_prewarm(
                &donor_key,
                donor as CacheEntry,
                480,
                None,
                state_ctx,
                &policy,
            )
            .await
            .expect("structural prewarm must admit into priority storage");

        let _ = cache
            .get_or_insert(
                &plane_key,
                Box::pin(async { Ok((Arc::new(9u64) as CacheEntry, 900)) }),
                Some(plane_codec),
            )
            .await
            .unwrap();

        assert!(
            donor_weak.upgrade().is_some(),
            "prewarmed structural donor must stay pinned in priority storage"
        );
        assert!(cache.get_resident(&donor_key).await.is_some());
        assert!(cache.size_bytes().await <= 1024);
    }

    #[test]
    fn untagged_insert_during_migration_does_not_leave_stale_value() {
        let mut cache = QuickCacheBackend::build(2048, 4, true);
        let k = InternalCacheKey::from_bytes([31; 16]);
        let plane_key = InternalCacheKey::from_bytes([32; 16]);
        futures::executor::block_on(cache.insert(&k, Arc::new(100u64) as CacheEntry, 64, None));

        cache.priority_snapshot_pause =
            Some((std::sync::Barrier::new(2), std::sync::Barrier::new(2)));
        cache.priority_branch_before_admit = Some((k, std::sync::Barrier::new(2)));
        let plane_codec = CacheCodec::new("test.plane", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(3);

        std::thread::scope(|scope| {
            let plane_loader = scope.spawn(|| {
                futures::executor::block_on(cache.get_or_insert(
                    &plane_key,
                    Box::pin(async { Ok((Arc::new(7u64) as CacheEntry, 128)) }),
                    Some(plane_codec),
                ))
                .unwrap()
            });
            let (snapshotted, resume) = cache.priority_snapshot_pause.as_ref().unwrap();
            // Migration has snapshotted `(k, 100u64)` and flipped `priority_active`
            // to `true`, while `priority_drained` is still `false` before `set_capacity(0)`.
            snapshotted.wait();

            let updater = scope.spawn(|| {
                futures::executor::block_on(cache.insert(
                    &k,
                    Arc::new(200u64) as CacheEntry,
                    64,
                    None,
                ));
            });
            // Synchronize after the untagged routing decision and before
            // `admit_priority` acquires `self.priority`, proving `updater`
            // observed `priority_active == true` while migration was still paused.
            let (_, k_at_priority_branch) = cache.priority_branch_before_admit.as_ref().unwrap();
            k_at_priority_branch.wait();

            resume.wait();
            let _ = plane_loader.join().unwrap();
            updater.join().unwrap();
        });

        let resident = futures::executor::block_on(cache.get_resident(&k))
            .expect("updated entry must remain resident after migration");
        assert_eq!(
            resident.downcast_ref::<u64>().copied(),
            Some(200u64),
            "concurrent untagged insert during migration must overwrite old migrated value"
        );
    }

    /// Fill a single-shard cache so that `victim` is its only cold entry,
    /// then peek at its tier or get it, and insert one more entry.
    async fn cold_victim_after(touch_with_get: bool) -> QuickCacheBackend {
        const ENTRY_BYTES: usize = 100;
        const HOT_ENTRIES: u8 = 9;
        let key = |id| InternalCacheKey::from_bytes([id; 16]);
        let entry_weight = key_footprint(&key(0)) + ENTRY_BYTES;
        let capacity = entry_weight * (usize::from(HOT_ENTRIES) + 1);
        let cache = QuickCacheBackend::with_capacity(capacity);
        for id in 0..HOT_ENTRIES {
            cache
                .insert(&key(id), Arc::new(id), ENTRY_BYTES, None)
                .await;
        }
        let victim = key(HOT_ENTRIES);
        cache
            .insert(&victim, Arc::new(0u8), ENTRY_BYTES, None)
            .await;
        if touch_with_get {
            assert!(cache.get_resident(&victim).await.is_some());
        } else {
            assert_eq!(cache.peek_tier(&victim).await, CacheTier::Resident);
        }
        cache
            .insert(&key(HOT_ENTRIES + 1), Arc::new(0u8), ENTRY_BYTES, None)
            .await;
        cache
    }

    #[tokio::test]
    async fn tier_peek_leaves_eviction_order_unchanged() {
        let victim = InternalCacheKey::from_bytes([9; 16]);
        let peeked = cold_victim_after(false).await;
        assert_eq!(peeked.peek_tier(&victim).await, CacheTier::Absent);
        assert!(!peeked.cache.store(&victim).contains_key(&victim));

        // A real access sets the reference bit, so the same victim survives.
        let touched = cold_victim_after(true).await;
        assert_eq!(touched.peek_tier(&victim).await, CacheTier::Resident);
    }

    /// The priority tier evicts its oldest stamp first; a tier peek leaves
    /// the stamp alone where a get refreshes it.
    #[tokio::test]
    async fn tier_peek_leaves_priority_order_unchanged() {
        let key = |id| InternalCacheKey::from_bytes([id; 16]);
        let codec = CacheCodec::new("test.priority", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(1);
        for touch_with_get in [false, true] {
            // Room for three 48-byte entries (32 bytes plus the 16-byte key).
            let cache = QuickCacheBackend::with_capacity(160);
            for id in 1..=3 {
                cache
                    .insert(&key(id), Arc::new(u64::from(id)), 32, Some(codec))
                    .await;
            }
            if touch_with_get {
                assert!(cache.get_resident(&key(1)).await.is_some());
            } else {
                assert_eq!(cache.peek_tier(&key(1)).await, CacheTier::Resident);
            }
            cache.insert(&key(4), Arc::new(4u64), 32, Some(codec)).await;
            let (survivor, evicted) = if touch_with_get {
                (key(1), key(2))
            } else {
                (key(2), key(1))
            };
            assert_eq!(
                cache.peek_tier(&evicted).await,
                CacheTier::Absent,
                "get={touch_with_get}"
            );
            assert_eq!(
                cache.peek_tier(&survivor).await,
                CacheTier::Resident,
                "get={touch_with_get}"
            );
        }
    }

    #[test]
    fn entry_weight_includes_fixed_key() {
        let key = InternalCacheKey::from_bytes([0; 16]);
        let entry = QuickEntry {
            entry: Arc::new(()),
            size_bytes: 7,
            submission_id: 0,
            type_name: None,
            owner: None,
            index_file: None,
        };
        assert_eq!(
            quick_cache::Weighter::weight(&EntryWeighter, &key, &entry),
            23
        );
    }

    #[test]
    fn capacity_bytes_reports_configured_capacity() {
        assert_eq!(
            QuickCacheBackend::with_capacity(1 << 20).capacity_bytes(),
            Some(1 << 20)
        );
        for capacity in [0, 1 << 20, 16 << 30] {
            let backend = QuickCacheBackend::with_capacity(capacity);
            assert_eq!(
                backend.max_entry_bytes(),
                Some((capacity / backend.num_shards()) as u64)
            );
        }
    }

    #[tokio::test]
    async fn set_capacity_evicts_to_new_budget_and_updates_limits() {
        const ENTRY_BYTES: usize = 32;
        let key = |id| InternalCacheKey::from_bytes([id; 16]);
        let entry_weight = key_footprint(&key(0)) + ENTRY_BYTES;
        let cache = QuickCacheBackend::with_shards(4 * entry_weight, 1);
        for id in 0..4 {
            cache
                .insert(&key(id), Arc::new(id), ENTRY_BYTES, None)
                .await;
        }
        assert_eq!(cache.num_entries().await, 4);

        cache.set_capacity(2 * entry_weight);
        assert!(cache.size_bytes().await <= 2 * entry_weight);
        assert!(cache.num_entries().await <= 2);
        assert_eq!(cache.capacity_bytes(), Some(2 * entry_weight));
        assert_eq!(cache.max_entry_bytes(), Some((2 * entry_weight) as u64));

        // Growing raises the budget so evicted entries can be admitted again.
        cache.set_capacity(4 * entry_weight);
        for id in 10..12 {
            cache
                .insert(&key(id), Arc::new(id), ENTRY_BYTES, None)
                .await;
        }
        assert_eq!(cache.num_entries().await, 4);
        assert!(cache.get_resident(&key(11)).await.is_some());
        assert!(cache.size_bytes().await <= 4 * entry_weight);
    }

    #[tokio::test]
    async fn set_capacity_trims_priority_tier() {
        let key = |id| InternalCacheKey::from_bytes([id; 16]);
        let codec = CacheCodec::new("test.priority", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(1);
        let entry_weight = key_footprint(&key(0)) + 32;
        let cache = QuickCacheBackend::with_shards(3 * entry_weight, 1);
        for id in 1..=3 {
            cache
                .insert(&key(id), Arc::new(u64::from(id)), 32, Some(codec))
                .await;
        }
        assert_eq!(cache.num_entries().await, 3);
        let before = cache.diagnostics();
        let before_removals = before.size_removals.unwrap();
        let before_bytes = before.size_removed_bytes.unwrap();

        cache.set_capacity(2 * entry_weight);
        assert_eq!(cache.capacity_bytes(), Some(2 * entry_weight));
        assert_eq!(cache.num_entries().await, 2);
        assert!(cache.get_resident(&key(1)).await.is_none());
        assert!(cache.get_resident(&key(3)).await.is_some());

        let after = cache.diagnostics();
        assert_eq!(after.size_removals.unwrap() - before_removals, 1);
        assert_eq!(
            after.size_removed_bytes.unwrap() - before_bytes,
            entry_weight as u64
        );
    }

    fn keys_in_shard(
        cache: &QuickCacheBackend,
        shard_index: usize,
        count: usize,
    ) -> Vec<InternalCacheKey> {
        let mut keys = Vec::with_capacity(count);
        for value in 0_u128.. {
            let key = InternalCacheKey::from_bytes(value.to_le_bytes());
            if cache.shard_index(&key) == shard_index {
                keys.push(key);
                if keys.len() == count {
                    return keys;
                }
            }
        }
        unreachable!("the key space must contain enough keys for every shard")
    }

    async fn load_declared_value(
        cache: &QuickCacheBackend,
        key: &InternalCacheKey,
        value: usize,
        size_bytes: usize,
        loads: &AtomicUsize,
    ) -> CacheEntry {
        let (entry, _) = cache
            .get_or_insert(
                key,
                Box::pin(async {
                    loads.fetch_add(1, Ordering::SeqCst);
                    Ok((Arc::new(value) as CacheEntry, size_bytes))
                }),
                None,
            )
            .await
            .unwrap();
        assert_eq!(*entry.downcast_ref::<usize>().unwrap(), value);
        entry
    }

    #[cfg(target_pointer_width = "32")]
    #[test]
    fn all_representable_capacities_fit_one_shard() {
        assert_eq!(recommended_cache_shards_for_parallelism(usize::MAX, 8), 1);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn recommended_shards_cover_large_capacity_boundaries() {
        assert_eq!(recommended_cache_shards_for_parallelism(8 << 30, 4), 2);
        assert_eq!(
            recommended_cache_shards_for_parallelism((8 << 30) - 1, 4),
            1
        );
        assert_eq!(recommended_cache_shards_for_parallelism(16 << 30, 8), 4);
        assert_eq!(
            recommended_cache_shards_for_parallelism((16 << 30) - 1, 8),
            2
        );
    }

    #[tokio::test]
    async fn single_shard_avoids_fragmentation_for_unequal_entries() {
        // Declared entry weights, including the 16-byte key, total 660. They
        // fit the whole cache but not one 500-byte share of a two-shard cache.
        let sizes = [168, 188, 256];
        let sharded = QuickCacheBackend::with_shards(TEST_CAPACITY, 2);
        assert_eq!(sharded.num_shards(), 2);
        let sharded_keys = keys_in_shard(&sharded, 0, sizes.len());
        let sharded_loads = AtomicUsize::new(0);
        for _ in 0..3 {
            for (value, (key, size_bytes)) in sharded_keys.iter().zip(sizes).enumerate() {
                load_declared_value(&sharded, key, value, size_bytes, &sharded_loads).await;
            }
        }
        assert!(sharded_loads.load(Ordering::SeqCst) > sizes.len());
        assert!(sharded.num_entries().await < sizes.len());
        assert!(sharded.size_bytes().await <= TEST_CAPACITY);

        let single =
            QuickCacheBackend::with_shard_policy(TEST_CAPACITY, QuickCacheShardPolicy::Single);
        let single_loads = AtomicUsize::new(0);
        for _ in 0..3 {
            for (value, (key, size_bytes)) in sharded_keys.iter().zip(sizes).enumerate() {
                load_declared_value(&single, key, value, size_bytes, &single_loads).await;
            }
        }
        assert_eq!(single_loads.load(Ordering::SeqCst), sizes.len());
        assert_eq!(single.num_entries().await, sizes.len());
        assert_eq!(single.size_bytes().await, 660);
    }

    #[tokio::test]
    async fn direct_insert_obeys_the_same_shard_budget() {
        let sizes = [168, 188, 256];
        for (shards, expected_entries) in [(2, 2), (1, 3)] {
            let cache = QuickCacheBackend::with_shards(TEST_CAPACITY, shards);
            let keys = keys_in_shard(&cache, 0, sizes.len());
            for (value, (key, size_bytes)) in keys.iter().zip(sizes).enumerate() {
                cache.insert(key, Arc::new(value), size_bytes, None).await;
            }
            assert_eq!(cache.num_entries().await, expected_entries);
            assert!(cache.size_bytes().await <= TEST_CAPACITY);
            assert_eq!(cache.diagnostics().oversized_write_rejections, Some(0));
        }
    }

    #[tokio::test]
    async fn guarded_priority_handoff_counts_only_displaced_residents() {
        let cache = QuickCacheBackend::with_shards(1_000, 2);
        let keys = keys_in_shard(&cache, 0, 3);
        // Fill the 500-byte shard with a 460-byte hot entry and a 40-byte
        // cold entry. The 60-byte load evicts both cold entries (including
        // itself), but the priority tier can retain the load.
        cache.insert(&keys[0], Arc::new(1u64), 444, None).await;
        cache.insert(&keys[1], Arc::new(2u64), 24, None).await;
        assert!(cache.peek_resident(&keys[1]).await);
        let codec = CacheCodec::new("test.priority", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(1);
        cache
            .get_or_insert(
                &keys[2],
                Box::pin(async { Ok((Arc::new(3u64) as CacheEntry, 44)) }),
                Some(codec),
            )
            .await
            .unwrap();

        assert!(cache.peek_resident(&keys[0]).await);
        assert!(!cache.peek_resident(&keys[1]).await);
        assert!(cache.peek_resident(&keys[2]).await);
        let diagnostics = cache.diagnostics();
        assert_eq!(diagnostics.size_removals, Some(1));
        assert_eq!(diagnostics.size_removed_bytes, Some(40));
    }

    #[tokio::test]
    async fn immediately_evicted_load_is_not_reported_as_oversized() {
        let cache = QuickCacheBackend::with_shard_policy(1_000, QuickCacheShardPolicy::Single);
        let resident = InternalCacheKey::from_bytes([0; 16]);
        let incoming = InternalCacheKey::from_bytes([1; 16]);
        cache.insert(&resident, Arc::new(1u64), 900, None).await;
        assert!(cache.peek_resident(&resident).await);

        // The 116-byte entry fits the 970-byte hot target, but it enters the
        // cold ring and is immediately evicted because total weight exceeds 1000.
        let (value, skipped_loader) = cache
            .get_or_insert(
                &incoming,
                Box::pin(async { Ok((Arc::new(2u64) as CacheEntry, 100)) }),
                None,
            )
            .await
            .unwrap();
        assert!(!skipped_loader);
        assert_eq!(value.downcast_ref::<u64>(), Some(&2));
        assert!(cache.peek_resident(&resident).await);
        assert!(!cache.peek_resident(&incoming).await);
        let diagnostics = cache.diagnostics();
        assert_eq!(diagnostics.size_removals, Some(1));
        assert_eq!(diagnostics.oversized_write_rejections, Some(0));
    }

    #[rstest::rstest]
    #[case::fits_rounded_shard_capacity(485, false)]
    #[case::exceeds_rounded_shard_capacity(486, true)]
    #[tokio::test]
    async fn oversized_diagnostics_use_the_resized_shard_capacity(
        #[case] size_bytes: usize,
        #[case] oversized: bool,
    ) {
        let cache = QuickCacheBackend::with_shards(2_000, 2);
        assert_eq!(cache.num_shards(), 2);
        cache.set_capacity(1_001);
        let key = InternalCacheKey::from_bytes([1; 16]);
        // Quick rounds each shard to 501 bytes. Both weights are rejected by
        // its hot target, but only the 502-byte entry exceeds shard capacity.
        cache.insert(&key, Arc::new(()), size_bytes, None).await;
        assert!(!cache.peek_resident(&key).await);
        let diagnostics = cache.diagnostics();
        assert_eq!(diagnostics.size_removals, Some(1));
        assert_eq!(
            diagnostics.oversized_write_rejections,
            Some(u64::from(oversized))
        );
    }

    #[rstest::rstest]
    #[case::fixed_shard(false, false, 500, false, true)]
    #[case::fixed_shard_hot_limit(false, false, 484, false, false)]
    #[case::shared_borrow(true, false, 500, true, false)]
    #[case::shared_total_limit(true, false, 1_000, false, true)]
    #[case::priority_handoff(false, true, 500, true, false)]
    #[case::priority_total_limit(false, true, 1_000, false, true)]
    #[tokio::test]
    async fn oversized_submissions_report_admission_rejection(
        #[case] shared: bool,
        #[case] priority: bool,
        #[case] size_bytes: usize,
        #[case] resident: bool,
        #[case] oversized: bool,
    ) {
        let cache = QuickCacheBackend::build(1_000, 2, shared);
        let key = InternalCacheKey::from_bytes([1; 16]);
        let codec = priority.then(|| {
            CacheCodec::new("test.priority", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
                .with_memory_priority(1)
        });
        let (release, wait) = tokio::sync::oneshot::channel();
        let mut load = std::pin::pin!(cache.get_or_insert(
            &key,
            Box::pin(async {
                wait.await.unwrap();
                Ok((Arc::new(42u64) as CacheEntry, size_bytes))
            }),
            codec,
        ));
        assert!(futures::poll!(load.as_mut()).is_pending());
        let mut coalesced = std::pin::pin!(cache.get_or_insert(
            &key,
            Box::pin(async { panic!("the second caller must share the load") }),
            codec,
        ));
        assert!(futures::poll!(coalesced.as_mut()).is_pending());
        release.send(()).unwrap();
        let (value, skipped_loader) = load.await.unwrap();
        let (shared_value, waiter_skipped_loader) = coalesced.await.unwrap();
        assert!(!skipped_loader);
        assert!(waiter_skipped_loader);
        assert!(Arc::ptr_eq(&value, &shared_value));
        assert_eq!(value.downcast_ref::<u64>(), Some(&42));
        assert_eq!(cache.peek_resident(&key).await, resident);
        assert_eq!(
            cache.diagnostics().oversized_write_rejections,
            Some(u64::from(oversized))
        );

        if priority {
            // Only a final rejection by the priority tier counts as a removal.
            assert_eq!(
                cache.diagnostics().size_removals,
                Some(u64::from(!resident))
            );
        }

        cache.insert(&key, value, size_bytes, codec).await;
        assert_eq!(cache.peek_resident(&key).await, resident);
        assert_eq!(
            cache.diagnostics().oversized_write_rejections,
            Some(2 * u64::from(oversized))
        );
    }

    #[tokio::test]
    async fn shared_capacity_keeps_skewed_partitions_and_respects_resize() {
        let cache = QuickCacheBackend::build(1024, 4, true);
        assert_eq!(cache.num_shards(), 4);
        let colliding = keys_in_shard(&cache, 0, 3);
        let other = keys_in_shard(&cache, 3, 1)[0];

        // Three different objects in one lookup shard consume more than
        // three quarters of the total budget. The fourth fills it exactly.
        let loads = AtomicUsize::new(0);
        for _ in 0..2 {
            for (id, (key, bytes)) in colliding.iter().zip([400, 240, 112]).enumerate() {
                load_declared_value(&cache, key, id, bytes, &loads).await;
            }
            load_declared_value(&cache, &other, 3, 208, &loads).await;
        }
        assert_eq!(loads.load(Ordering::Relaxed), 4);
        assert_eq!(cache.size_bytes().await, 1024);

        // Replacing the largest entry needs only its incremental weight.
        cache
            .insert(&colliding[0], Arc::new(7usize), 400, None)
            .await;
        assert_eq!(cache.num_entries().await, 4);
        cache.set_capacity(0);
        assert_eq!(cache.size_bytes().await, 0);
        cache.set_capacity(1024);
        cache.insert(&other, Arc::new(8usize), 1008, None).await;
        assert!(cache.peek_resident(&other).await);
        assert_eq!(cache.size_bytes().await, 1024);
        cache.set_capacity(1023);
        assert_eq!(cache.size_bytes().await, 0);
    }

    #[tokio::test]
    async fn single_shard_preserves_capacity_and_hot_admission_limits() {
        let cache = QuickCacheBackend::with_shards(TEST_CAPACITY, 1);
        let keys = keys_in_shard(&cache, 0, 4);

        // The default hot target is 97% of capacity. Weight includes the key,
        // so a declared size of 954 is admitted at weight 970, while 955 is not.
        cache.insert(&keys[0], Arc::new(0_usize), 954, None).await;
        assert!(cache.get(&keys[0], None).await.is_some());
        cache.clear().await;
        cache.insert(&keys[1], Arc::new(1_usize), 955, None).await;
        assert!(cache.get(&keys[1], None).await.is_none());

        // Individually admissible entries whose working set exceeds the total
        // budget must still reload and remain bounded.
        let loads = AtomicUsize::new(0);
        for _ in 0..2 {
            for (value, key) in keys[1..].iter().enumerate() {
                load_declared_value(&cache, key, value, 384, &loads).await;
            }
        }
        assert!(loads.load(Ordering::SeqCst) > 3);
        assert!(cache.size_bytes().await <= TEST_CAPACITY);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_misses_share_a_load_and_retry_failure() {
        let cache = Arc::new(QuickCacheBackend::with_shards(4096, 1));
        let key = InternalCacheKey::from_bytes([42; 16]);
        let loads = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(tokio::sync::Notify::new());
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();

        let owner = {
            let cache = cache.clone();
            let loads = loads.clone();
            let release = release.clone();
            tokio::spawn(async move {
                cache
                    .get_or_insert(
                        &key,
                        Box::pin(async move {
                            loads.fetch_add(1, Ordering::SeqCst);
                            let _ = started_tx.send(());
                            release.notified().await;
                            Err(crate::Error::timeout("test loader failed"))
                        }),
                        None,
                    )
                    .await
            })
        };
        started_rx.await.unwrap();

        let contender = {
            let cache = cache.clone();
            let loads = loads.clone();
            tokio::spawn(async move {
                cache
                    .get_or_insert(
                        &key,
                        Box::pin(async move {
                            loads.fetch_add(1, Ordering::SeqCst);
                            Ok((Arc::new(7_usize) as CacheEntry, 8))
                        }),
                        None,
                    )
                    .await
            })
        };
        tokio::task::yield_now().await;
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        release.notify_one();
        assert!(owner.await.unwrap().is_err());
        let (value, is_hit) = contender.await.unwrap().unwrap();
        assert_eq!(*value.downcast_ref::<usize>().unwrap(), 7);
        assert!(!is_hit);
        assert_eq!(loads.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelled_loader_releases_concurrent_miss() {
        let cache = Arc::new(QuickCacheBackend::with_shards(4096, 1));
        let key = InternalCacheKey::from_bytes([24; 16]);
        let loads = Arc::new(AtomicUsize::new(0));
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();

        let owner = {
            let cache = cache.clone();
            let loads = loads.clone();
            tokio::spawn(async move {
                cache
                    .get_or_insert(
                        &key,
                        Box::pin(async move {
                            loads.fetch_add(1, Ordering::SeqCst);
                            let _ = started_tx.send(());
                            std::future::pending::<()>().await;
                            Ok((Arc::new(1_usize) as CacheEntry, 8))
                        }),
                        None,
                    )
                    .await
            })
        };
        started_rx.await.unwrap();

        let contender = {
            let cache = cache.clone();
            let loads = loads.clone();
            tokio::spawn(async move {
                cache
                    .get_or_insert(
                        &key,
                        Box::pin(async move {
                            loads.fetch_add(1, Ordering::SeqCst);
                            Ok((Arc::new(2_usize) as CacheEntry, 8))
                        }),
                        None,
                    )
                    .await
            })
        };
        tokio::task::yield_now().await;
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        owner.abort();
        assert!(owner.await.unwrap_err().is_cancelled());
        let (value, is_hit) = tokio::time::timeout(std::time::Duration::from_secs(1), contender)
            .await
            .expect("contender remained blocked after loader cancellation")
            .unwrap()
            .unwrap();
        assert_eq!(*value.downcast_ref::<usize>().unwrap(), 2);
        assert!(!is_hit);
        assert_eq!(loads.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn test_quick_backend_roundtrip_singleflight_and_eviction() {
        // Capacity must be large relative to one entry: quick_cache shards
        // its weight budget, and an entry heavier than its shard's share is
        // not admitted at all.
        const CAPACITY: usize = 1 << 20;
        let item = Arc::new(vec![1u8, 2, 3]);
        let cache = LanceCache::with_backend(Arc::new(QuickCacheBackend::with_capacity(CAPACITY)));

        // insert + get roundtrip and weighted accounting
        cache
            .insert_with_key(&TestKey::<Vec<u8>>::new("a"), item.clone())
            .await;
        assert_eq!(
            cache
                .get_with_key(&TestKey::<Vec<u8>>::new("a"))
                .await
                .as_deref(),
            Some(&vec![1u8, 2, 3])
        );
        assert_eq!(cache.approx_size(), 1);
        assert!(cache.size_bytes().await > 0);

        // get_or_insert runs the loader only on a miss
        let loads = Arc::new(AtomicUsize::new(0));
        for _ in 0..2 {
            let loads = loads.clone();
            let value = cache
                .get_or_insert_with_key(TestKey::<Vec<u8>>::new("b"), || async move {
                    loads.fetch_add(1, Ordering::SeqCst);
                    Ok(vec![7u8])
                })
                .await
                .unwrap();
            assert_eq!(value.as_ref(), &vec![7u8]);
        }
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        // capacity is enforced: overfill with 4x capacity of 16KiB entries
        // and confirm eviction kept the weighted size within budget
        for i in 0..256 {
            cache
                .insert_with_key(
                    &TestKey::<Vec<u8>>::new(&format!("fill-{i}")),
                    Arc::new(vec![0u8; 16 << 10]),
                )
                .await;
        }
        assert!(cache.size_bytes().await <= CAPACITY);
        assert!(cache.size().await < 258);

        cache.clear().await;
        assert_eq!(cache.size().await, 0);
    }

    #[tokio::test]
    async fn test_quick_backend_tiny_capacity() {
        // A tiny cache must not over-provision item metadata and must still
        // admit and evict correctly within its weight budget.
        const CAPACITY: usize = 64 << 10;
        let cache = LanceCache::with_backend(Arc::new(QuickCacheBackend::with_capacity(CAPACITY)));
        for i in 0..64 {
            cache
                .insert_with_key(
                    &TestKey::<Vec<u8>>::new(&format!("k-{i}")),
                    Arc::new(vec![0u8; 4 << 10]),
                )
                .await;
        }
        assert!(cache.size_bytes().await <= CAPACITY);
        assert!(cache.size().await >= 1);
        let hit = cache
            .get_with_key(&TestKey::<Vec<u8>>::new("k-63"))
            .await
            .is_some()
            || cache
                .get_with_key(&TestKey::<Vec<u8>>::new("k-62"))
                .await
                .is_some();
        assert!(hit, "recently inserted entries should be resident");
    }

    #[test]
    fn evicted_quick_values_drop_after_the_request_ends() {
        struct DropProbe(Arc<AtomicUsize>);

        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let lifecycle = EntryLifecycle {
            metrics: Arc::new(BackendCounters::new(CacheBackendKind::Quick, true)),
            resized: None,
        };
        let mut summary = quick_cache::Lifecycle::begin_request(&lifecycle);
        for id in 0..3 {
            let key = InternalCacheKey::from_bytes([id + 1; 16]);
            let value = QuickEntry {
                entry: Arc::new(DropProbe(drops.clone())),
                size_bytes: 8,
                submission_id: id as u64,
                type_name: None,
                owner: None,
                index_file: None,
            };
            quick_cache::Lifecycle::on_evict(&lifecycle, &mut summary, key, value);
        }
        assert_eq!(
            drops.load(Ordering::SeqCst),
            0,
            "the lifecycle callback must retain every evicted value"
        );
        summary.finish(&lifecycle.metrics, None);
        assert_eq!(drops.load(Ordering::SeqCst), 3);
    }

    #[rstest::rstest]
    #[case::placeholder(true)]
    #[case::replacement(false)]
    #[test]
    fn priority_transition_preserves_entries_reopened_after_snapshot(#[case] is_loading: bool) {
        let mut backend = QuickCacheBackend::with_capacity(4096);
        backend.priority_snapshot_pause =
            Some((std::sync::Barrier::new(2), std::sync::Barrier::new(2)));
        let key = InternalCacheKey::from_bytes([1; 16]);
        let entry = |submission_id| QuickEntry {
            entry: Arc::new(submission_id),
            size_bytes: 8,
            submission_id,
            type_name: None,
            owner: None,
            index_file: None,
        };
        backend.cache.store(&key).insert(key, entry(1));

        std::thread::scope(|scope| {
            let transition = scope.spawn(|| {
                backend.admit_priority(
                    InternalCacheKey::from_bytes([2; 16]),
                    entry(2),
                    3,
                    0,
                    false,
                );
            });
            let (snapshotted, resume) = backend.priority_snapshot_pause.as_ref().unwrap();
            snapshotted.wait();
            backend.cache.store(&key).remove(&key);
            let guard = if is_loading {
                Some(
                    futures::executor::block_on(
                        backend.cache.store(&key).get_value_or_guard_async(&key),
                    )
                    .err()
                    .unwrap(),
                )
            } else {
                backend.cache.store(&key).insert(key, entry(3));
                None
            };
            resume.wait();
            transition.join().unwrap();
            assert!(!backend.priority.lock().unwrap().contains(&key));
            if let Some(guard) = guard {
                assert!(
                    guard.insert(entry(3)).is_ok(),
                    "priority transition removed a new loader's placeholder"
                );
            }
        });
    }

    #[tokio::test]
    async fn diagnostics_report_superseded_loader_placeholder() {
        let backend = QuickCacheBackend::with_capacity(4096);
        let key = InternalCacheKey::from_bytes([0; 16]);
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        let mut load = Box::pin(backend.get_or_insert(
            &key,
            Box::pin(async move {
                release_rx.await.unwrap();
                Ok((Arc::new(1_u64) as CacheEntry, 8))
            }),
            None,
        ));
        assert!(futures::poll!(load.as_mut()).is_pending());
        backend.insert(&key, Arc::new(2_u64), 8, None).await;
        release_tx.send(()).unwrap();
        let (result, was_cached) = load.await.unwrap();
        assert!(!was_cached);
        assert_eq!(*result.downcast_ref::<u64>().unwrap(), 1);
        assert_eq!(
            *backend
                .get(&key, None)
                .await
                .unwrap()
                .downcast_ref::<u64>()
                .unwrap(),
            2
        );
        let snapshot = backend.diagnostics();
        assert_eq!(snapshot.write_attempts, Some(2));
        assert_eq!(snapshot.lost_placeholder_rejections, Some(1));
        assert_eq!(snapshot.size_removals, Some(0));
    }

    #[rstest::rstest]
    #[case::replace(false)]
    #[case::clear(true)]
    #[tokio::test]
    async fn superseded_large_load_cannot_reclaim_live_donors(#[case] clear: bool) {
        let backend = QuickCacheBackend::build(1024, 2, true);
        let target = keys_in_shard(&backend, 0, 1)[0];
        let donor = keys_in_shard(&backend, 1, 1)[0];
        let (done, wait) = tokio::sync::oneshot::channel();
        let mut load = Box::pin(backend.get_or_insert(
            &target,
            Box::pin(async {
                wait.await.unwrap();
                Ok((Arc::new(1u64) as CacheEntry, 900))
            }),
            None,
        ));
        assert!(futures::poll!(load.as_mut()).is_pending());
        if clear {
            backend.clear().await;
        } else {
            backend.insert(&target, Arc::new(2u64), 8, None).await;
        }
        backend.insert(&donor, Arc::new(3u64), 490, None).await;
        done.send(()).unwrap();
        assert!(!load.await.unwrap().1);
        assert!(backend.peek_resident(&donor).await);
        assert_eq!(backend.peek_resident(&target).await, !clear);
        assert_eq!(backend.diagnostics().lost_placeholder_rejections, Some(1));
        assert_eq!(backend.diagnostics().oversized_write_rejections, Some(0));
        assert_eq!(backend.diagnostics().size_removals, Some(0));
    }

    #[cfg(target_pointer_width = "64")]
    #[tokio::test]
    async fn shared_cache_rejects_unrepresentable_admission() {
        let backend = QuickCacheBackend::build(usize::MAX, 2, true);
        let keys = keys_in_shard(&backend, 0, 3);
        backend.insert(&keys[0], Arc::new(0u64), 16, None).await;
        backend
            .insert(&keys[1], Arc::new(1u64), usize::MAX, None)
            .await;
        let (_, hit) = backend
            .get_or_insert(
                &keys[2],
                Box::pin(async { Ok((Arc::new(2u64) as CacheEntry, usize::MAX - 16)) }),
                None,
            )
            .await
            .unwrap();
        assert!(!hit);
        assert_eq!(backend.size_bytes().await, 32);
        assert!(backend.peek_resident(&keys[0]).await);
        assert_eq!(backend.num_entries().await, 1);
        assert_eq!(backend.diagnostics().size_removals, Some(2));
    }

    #[cfg(target_pointer_width = "64")]
    #[tokio::test]
    async fn diagnostics_report_saturated_declared_weight() {
        let backend = QuickCacheBackend::with_capacity(4096);
        let key = InternalCacheKey::from_bytes([0; 16]);
        backend.insert(&key, Arc::new(()), usize::MAX, None).await;
        let snapshot = backend.diagnostics();
        assert_eq!(snapshot.weight_saturations, Some(1));
        assert_eq!(snapshot.oversized_write_rejections, Some(1));
        assert_eq!(snapshot.write_bytes, Some(u64::MAX));
        assert_eq!(snapshot.size_removed_bytes, Some(u64::MAX));
        backend.insert(&key, Arc::new(()), 8, None).await;
        assert_eq!(backend.diagnostics().write_bytes, Some(u64::MAX));
    }

    struct ResizePausedKey {
        pause: Option<(Arc<std::sync::Barrier>, Arc<std::sync::Barrier>)>,
        priority: bool,
    }

    impl CacheKey for ResizePausedKey {
        type ValueType = Vec<u8>;

        fn key(&self) -> std::borrow::Cow<'_, str> {
            if let Some((sized, resume)) = &self.pause {
                sized.wait();
                resume.wait();
            }
            std::borrow::Cow::Borrowed("oversized")
        }

        fn type_name() -> &'static str {
            "test.resize.vec"
        }

        fn codec_for_key(&self) -> Option<CacheCodec> {
            self.priority.then(|| {
                CacheCodec::new("test.resize", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
                    .with_memory_priority(1)
            })
        }
    }

    #[test]
    fn growing_disabled_cache_does_not_retain_unmeasured_entry() {
        for priority in [false, true] {
            let cache = LanceCache::with_backend(Arc::new(QuickCacheBackend::with_capacity(0)));
            let sized = Arc::new(std::sync::Barrier::new(2));
            let resume = Arc::new(std::sync::Barrier::new(2));
            let loading_cache = cache.clone();
            let paused_key = ResizePausedKey {
                pause: Some((sized.clone(), resume.clone())),
                priority,
            };
            let insertion = std::thread::spawn(move || {
                futures::executor::block_on(
                    loading_cache.insert_with_key(&paused_key, Arc::new(vec![1u8; 1 << 20])),
                );
            });

            sized.wait();
            cache.set_capacity(1024).unwrap();
            resume.wait();
            insertion.join().unwrap();

            futures::executor::block_on(async {
                cache.set_capacity(128).unwrap();
                let retained = cache
                    .get_resident_with_key(&ResizePausedKey {
                        pause: None,
                        priority,
                    })
                    .await;
                let reported = cache.size_bytes().await;
                assert!(
                    retained.is_none(),
                    "priority={priority}: retained {} payload bytes after growing to 1024 \
                     and shrinking to 128, reported weight {reported}",
                    retained.as_ref().map_or(0, |value| value.len())
                );

                // The rejection is about the missing size, not about the
                // resize: a measured insertion still lands once the budget
                // can hold it.
                cache.set_capacity(4 << 20).unwrap();
                cache
                    .insert_with_key(
                        &ResizePausedKey {
                            pause: None,
                            priority,
                        },
                        Arc::new(vec![1u8; 1 << 20]),
                    )
                    .await;
                assert!(
                    cache
                        .get_resident_with_key(&ResizePausedKey {
                            pause: None,
                            priority,
                        })
                        .await
                        .is_some()
                );
            });
        }
    }

    #[tokio::test]
    async fn unmeasured_insertions_are_never_retained() {
        // The pre-insertion check cannot distinguish a disabled cache from one
        // that grows while the insertion is in flight, so a zero size must be
        // refused regardless of the capacity it observes.
        for capacity in [0, 4 << 20] {
            let cache = QuickCacheBackend::with_capacity(capacity);
            let key = InternalCacheKey::from_bytes(11_u128.to_le_bytes());
            let payload = || Arc::new(vec![0_u8; 8192]) as CacheEntry;

            cache.insert(&key, payload(), 0, None).await;
            assert!(
                cache.get_resident(&key).await.is_none(),
                "capacity={capacity}: an unmeasured insertion was retained"
            );
            let (entry, inserted) = cache
                .get_or_insert(&key, Box::pin(async { Ok((payload(), 0)) }), None)
                .await
                .unwrap();
            assert_eq!(*entry.downcast_ref::<Vec<u8>>().unwrap(), vec![0_u8; 8192]);
            assert!(
                !inserted,
                "capacity={capacity}: a loaded value with no size was retained"
            );
            assert!(cache.get_resident(&key).await.is_none());

            // A measured insertion still lands as soon as the budget holds it.
            cache.insert(&key, payload(), 8192, None).await;
            assert_eq!(
                cache.get_resident(&key).await.is_some(),
                capacity > 0,
                "capacity={capacity}"
            );
        }
    }

    #[tokio::test]
    async fn shared_cache_shards_scale_with_capacity() {
        assert_eq!(shared_cache_shards_for_parallelism(0, 64), 1);
        assert_eq!(shared_cache_shards_for_parallelism(0, 0), 1);
        assert_eq!(shared_cache_shards_for_parallelism(8 << 20, 64), 1);
        assert_eq!(shared_cache_shards_for_parallelism(16 << 20, 64), 2);
        assert_eq!(shared_cache_shards_for_parallelism(32 << 20, 64), 4);
        assert_eq!(shared_cache_shards_for_parallelism(64 << 20, 64), 8);
        assert_eq!(shared_cache_shards_for_parallelism(256 << 20, 64), 8);
        assert_eq!(shared_cache_shards_for_parallelism(1 << 30, 64), 8);
        assert_eq!(shared_cache_shards_for_parallelism(64 << 20, 1), 1);
        assert_eq!(shared_cache_shards_for_parallelism(1 << 30, 4), 4);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(shared_cache_shards_for_parallelism(2 << 30, 64), 8);
            assert_eq!(shared_cache_shards_for_parallelism(4 << 30, 64), 16);
            assert_eq!(shared_cache_shards_for_parallelism(6 << 30, 64), 16);
            assert_eq!(shared_cache_shards_for_parallelism(8 << 30, 64), 32);
            assert_eq!(shared_cache_shards_for_parallelism(16 << 30, 64), 64);
            assert_eq!(shared_cache_shards_for_parallelism(16 << 30, 48), 32);
            assert_eq!(shared_cache_shards_for_parallelism(64 << 30, 64), 64);
            assert_eq!(shared_cache_shards_for_parallelism(64 << 30, 128), 64);
            assert_eq!(shared_cache_shards_for_parallelism(6 << 30, 8), 8);
        }

        // Smoke test with_shared_capacity(64 MiB) across multiple keys.
        let backend = QuickCacheBackend::with_shared_capacity(64 << 20);
        for i in 0..32_u8 {
            let key = InternalCacheKey::from_bytes([i; 16]);
            backend.insert(&key, Arc::new(i), 1 << 20, None).await;
            assert!(backend.peek_resident(&key).await);
        }
        assert!(backend.size_bytes().await <= (64 << 20));
    }

    #[tokio::test]
    async fn guarded_priority_handoff_drops_reclaimed_donor_after_unlock() {
        struct DropCheck {
            backend: Weak<QuickCacheBackend>,
            target_key: InternalCacheKey,
            dropped: Arc<AtomicBool>,
        }
        impl Drop for DropCheck {
            fn drop(&mut self) {
                let backend = self.backend.upgrade().unwrap();
                assert!(backend.cache.try_lock_shares());
                assert!(backend.admission.try_write().is_ok());
                let pub_idx =
                    usize::from(self.target_key.as_bytes()[0]) % backend.publications.len();
                assert!(backend.publications[pub_idx].try_lock().is_ok());
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        let backend = Arc::new(QuickCacheBackend::build(1024, 2, true));
        let donor_key = InternalCacheKey::from_bytes([1; 16]);
        let target_key = InternalCacheKey::from_bytes([0; 16]);
        let dropped = Arc::new(AtomicBool::new(false));
        let probe = DropCheck {
            backend: Arc::downgrade(&backend),
            target_key,
            dropped: dropped.clone(),
        };
        backend.insert(&donor_key, Arc::new(probe), 480, None).await;

        let codec = CacheCodec::new("test.prio", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(2);
        let (entry, was_cached) = backend
            .get_or_insert(
                &target_key,
                Box::pin(async { Ok((Arc::new(7_u64) as CacheEntry, 900)) }),
                Some(codec),
            )
            .await
            .unwrap();
        assert!(!was_cached);
        assert_eq!(entry.downcast_ref::<u64>(), Some(&7));
        assert!(dropped.load(Ordering::SeqCst));
        assert!(backend.peek_resident(&target_key).await);
    }

    #[test]
    fn shared_priority_transition_keeps_cached_occupancy_in_sync() {
        let mut backend = QuickCacheBackend::build(4096, 4, true);
        backend.priority_snapshot_pause =
            Some((std::sync::Barrier::new(2), std::sync::Barrier::new(2)));
        let k0 = InternalCacheKey::from_bytes([0; 16]);
        let k1 = InternalCacheKey::from_bytes([1; 16]);
        let k2 = InternalCacheKey::from_bytes([2; 16]);
        // Same shard as `k2` (`6 & 3 == 2`).
        let k2_peer = InternalCacheKey::from_bytes([6; 16]);
        futures::executor::block_on(async {
            backend.insert(&k0, Arc::new(1_u64), 128, None).await;
            backend.insert(&k1, Arc::new(2_u64), 128, None).await;
        });

        let codec = CacheCodec::new("test.prio", 1, |_, _| Ok(()), |_| Ok(Arc::new(())))
            .with_memory_priority(2);
        std::thread::scope(|scope| {
            let transition = scope.spawn(|| {
                // Guarded priority load first admits `k2` into shard 2, then
                // calls `Stores::remove_if(&k2, ...)` in `admit_priority` before
                // pausing at `priority_snapshot_pause`.
                let _ = futures::executor::block_on(backend.get_or_insert(
                    &k2,
                    Box::pin(async { Ok((Arc::new(3_u64) as CacheEntry, 128)) }),
                    Some(codec),
                ))
                .unwrap();
            });
            let (snapshotted, resume) = backend.priority_snapshot_pause.as_ref().unwrap();
            snapshotted.wait();
            // While paused right after `admit_priority`'s `remove_if(&k2, ...)`,
            // directly admit `k2_peer` into shard 2: if `remove_if` bypassed
            // `shares` / `budgets.{weights, lens}`, `debug_assert_eq!` in
            // `Stores::admit` deterministically panics here.
            let mut resized = Vec::new();
            let peer_entry = QuickEntry {
                entry: Arc::new(4_u64),
                size_bytes: 128,
                submission_id: 999,
                type_name: None,
                owner: None,
                index_file: None,
            };
            let _ = backend
                .cache
                .admit(&k2_peer, peer_entry, None, false, &mut resized);
            drop(resized);
            resume.wait();
            transition.join().unwrap();
        });
        assert!(futures::executor::block_on(backend.size_bytes()) <= 4096);
    }

    fn scan_test_key(id: u64) -> InternalCacheKey {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&id.to_le_bytes());
        InternalCacheKey::from_bytes(bytes)
    }

    #[tokio::test]
    async fn structural_pinning_preserves_scan_resistance_for_hot_non_structural_entries() {
        let entry_payload = 64;
        let entry_weight = key_footprint(&scan_test_key(0)) + entry_payload; // 80 B
        let capacity = 10 * entry_weight; // 800 B
        let cache = QuickCacheBackend::with_capacity(capacity);
        let state_ctx = CacheOperationContext::new("IvfIndexState", CacheLoadOrigin::Demand);
        let resident_ctx =
            CacheOperationContext::new("IvfRqResidentColumns", CacheLoadOrigin::Demand);
        let pq_ctx = CacheOperationContext::new("IVFPQPartitionData", CacheLoadOrigin::Demand);
        let codes_ctx = CacheOperationContext::new("IVFPartitionCodes", CacheLoadOrigin::Demand);

        // Pin structural entries at priority 4 (2 * 80 = 160 B), leaving 640 B
        // for priority 3 (protected cap = 512 B, probation = 128 B).
        let ivf_state = scan_test_key(1);
        let rq_cols = scan_test_key(2);
        cache
            .insert_with_context(&ivf_state, Arc::new(1u64), entry_payload, None, state_ctx)
            .await;
        cache
            .insert_with_context(&rq_cols, Arc::new(2u64), entry_payload, None, resident_ctx)
            .await;

        // Warm 3 hot metadata/PQ entries at priority 3 (240 B <= 512 B protected cap).
        let hot_keys = [scan_test_key(10), scan_test_key(11), scan_test_key(12)];
        for (idx, hk) in hot_keys.iter().enumerate() {
            cache
                .insert_with_context(
                    hk,
                    Arc::new(100u64 + idx as u64),
                    entry_payload,
                    None,
                    pq_ctx,
                )
                .await;
            assert!(cache.get_resident(hk).await.is_some());
        }

        // Stream 4x cache capacity of one-shot IVFPartitionCodes scan entries.
        for scan_id in 1000..1040 {
            cache
                .insert_with_context(
                    &scan_test_key(scan_id),
                    Arc::new(scan_id),
                    entry_payload,
                    None,
                    codes_ctx,
                )
                .await;
            assert!(cache.size_bytes().await <= capacity);
        }

        assert!(cache.peek_resident(&ivf_state).await);
        assert!(cache.peek_resident(&rq_cols).await);
        for hk in &hot_keys {
            assert!(
                cache.peek_resident(hk).await,
                "hot non-structural entry must survive one-shot scan under structural pinning"
            );
        }
    }

    #[tokio::test]
    async fn priority_admission_promotes_ghost_without_intervening_hit() {
        let entry_payload = 64;
        let entry_weight = key_footprint(&scan_test_key(0)) + entry_payload; // 80 B
        let capacity = 6 * entry_weight; // 480 B
        let cache = QuickCacheBackend::with_capacity(capacity);
        let state_ctx = CacheOperationContext::new("IvfIndexState", CacheLoadOrigin::Demand);
        let pq_ctx = CacheOperationContext::new("IVFPQPartitionData", CacheLoadOrigin::Demand);
        let codes_ctx = CacheOperationContext::new("IVFPartitionCodes", CacheLoadOrigin::Demand);

        // Activate priority mode via structural entry (80 B), leaving 400 B for
        // priority 3 (protected cap = 320 B, probation = 80 B).
        let ivf_state = scan_test_key(1);
        cache
            .insert_with_context(&ivf_state, Arc::new(1u64), entry_payload, None, state_ctx)
            .await;

        // Insert a PQ entry without touching it via `get`, then evict it with a scan burst.
        let pq = scan_test_key(10);
        cache
            .insert_with_context(&pq, Arc::new(10u64), entry_payload, None, pq_ctx)
            .await;
        for scan_id in 100..112 {
            cache
                .insert_with_context(
                    &scan_test_key(scan_id),
                    Arc::new(scan_id),
                    entry_payload,
                    None,
                    codes_ctx,
                )
                .await;
        }
        assert!(!cache.peek_resident(&pq).await);

        // Reload `pq` via normal QuickCache admission WITHOUT any intervening `get()`:
        // `admit_priority` uses `replace_insert`, so the ghost hit promotes `pq`
        // directly to Protected.
        cache
            .insert_with_context(&pq, Arc::new(11u64), entry_payload, None, pq_ctx)
            .await;
        assert!(cache.peek_resident(&pq).await);

        // Stream another 4x scan burst with zero `get()` calls on `pq`: `pq` must survive.
        for scan_id in 200..224 {
            cache
                .insert_with_context(
                    &scan_test_key(scan_id),
                    Arc::new(scan_id),
                    entry_payload,
                    None,
                    codes_ctx,
                )
                .await;
        }
        assert!(cache.peek_resident(&ivf_state).await);
        assert!(
            cache.peek_resident(&pq).await,
            "reloaded PQ entry must be ghost-promoted through QuickCacheBackend::admit_priority"
        );

        // Explicit replacement of a resident entry must not be counted as a size removal.
        let before_removals = cache.diagnostics().size_removals.unwrap();
        cache
            .insert_with_context(&pq, Arc::new(12u64), entry_payload, None, pq_ctx)
            .await;
        assert_eq!(
            cache.diagnostics().size_removals.unwrap(),
            before_removals,
            "explicit replacement must not increment size_removals"
        );
    }
}
