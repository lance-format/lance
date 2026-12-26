// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::{Arc, Mutex};

use super::{
    BackendCounters, ESTIMATED_AVG_ENTRY_BYTES, EntryLifecycle, EntryWeighter, InternalCacheKey,
    QuickEntry, RemovalSummary,
};

pub(super) type Store = quick_cache::sync::Cache<
    InternalCacheKey,
    QuickEntry,
    EntryWeighter,
    quick_cache::DefaultHashBuilder,
    EntryLifecycle,
>;

pub(super) type LoadGuard<'a> = quick_cache::sync::PlaceholderGuard<
    'a,
    InternalCacheKey,
    QuickEntry,
    EntryWeighter,
    quick_cache::DefaultHashBuilder,
    EntryLifecycle,
>;

/// Logical capacity, physical capacity, and cached occupancy per shard for a
/// shared store.
///
/// `logical` tracks each shard's authoritative share (`sum == capacity`).
/// `physical` tracks the capacity currently configured on each underlying
/// `quick_cache::Cache`. Idle donors keep their physical capacity untouched
/// (`physical[i] >= logical[i]`) until they actually need to evict or enforce
/// their logical share; this avoids remote shard write locks on idle borrowing
/// and prevents `quick_cache::Cache::set_capacity(1)` from permanently zeroing
/// an idle shard's `capacity_non_resident` ghost list.
///
/// `weights` and `lens` mirror each shard's resident byte weight and entry
/// count. Because every operation that mutates resident entries (`admit`,
/// `remove`, `remove_if`, `set_capacity`, `clear`) holds the `shares` mutex,
/// admission can inspect all donor shards in L1 cache without taking remote
/// shard read locks.
struct ShareBudgets {
    logical: Vec<u64>,
    physical: Vec<u64>,
    weights: Vec<u64>,
    lens: Vec<usize>,
}

/// A regular Quick cache, or a set of independent one-shard caches that can
/// lend capacity. Only admissions and resizes touch the shared budget.
pub(super) struct Stores {
    stores: Box<[Store]>,
    shares: Option<Mutex<ShareBudgets>>,
    resized: Option<Arc<Mutex<Vec<QuickEntry>>>>,
}

impl Stores {
    pub(super) fn new(
        capacity: usize,
        shards: usize,
        shared: bool,
        metrics: &Arc<BackendCounters>,
    ) -> Self {
        let count = if shared { shards } else { 1 };
        assert!(
            count.is_power_of_two() && count <= 256,
            "shared quick cache shard count must be a power of two <= 256, got {count}"
        );
        let logical: Vec<u64> = (0..count)
            .map(|i| (capacity / count + usize::from(i < capacity % count)) as u64)
            .collect();
        let physical: Vec<u64> = logical.iter().map(|&s| s.max(1)).collect();
        let weights = vec![0_u64; count];
        let lens = vec![0_usize; count];
        let inner_shards = if shared { 1 } else { shards };
        let resized = shared.then(|| Arc::new(Mutex::new(Vec::new())));
        let stores = logical
            .iter()
            .map(|&share| {
                let estimated_items = (share as usize / ESTIMATED_AVG_ENTRY_BYTES)
                    .clamp(inner_shards * 32, 1_000_000 / count);
                let mut options = quick_cache::OptionsBuilder::new();
                options
                    .estimated_items_capacity(estimated_items)
                    .shards(inner_shards);
                if shared {
                    // A single partition can fill its entire borrowed share. Keep
                    // the physical minimum at one byte: no key fits in one byte,
                    // and resizing Quick from zero resets its hot fraction to 97%.
                    options.weight_capacity(share.max(1)).hot_allocation(1.0);
                } else {
                    options.weight_capacity(share);
                }
                Store::with_options(
                    options
                        .build()
                        .expect("weight and item capacities are configured"),
                    EntryWeighter,
                    Default::default(),
                    EntryLifecycle {
                        metrics: metrics.clone(),
                        resized: resized.clone(),
                    },
                )
            })
            .collect();
        Self {
            stores,
            resized,
            shares: shared.then(|| {
                Mutex::new(ShareBudgets {
                    logical,
                    physical,
                    weights,
                    lens,
                })
            }),
        }
    }

    fn set_store_capacity(&self, index: usize, budgets: &mut ShareBudgets, cap: u64) {
        let cap = cap.max(1);
        if budgets.physical[index] != cap {
            let shrinking = cap < budgets.physical[index];
            self.stores[index].set_capacity(cap);
            budgets.physical[index] = cap;
            if shrinking {
                budgets.weights[index] = self.stores[index].weight();
                budgets.lens[index] = self.stores[index].len();
            }
        }
    }

    fn index(&self, key: &InternalCacheKey) -> usize {
        // This byte is part of an already uniformly distributed BLAKE3 digest.
        usize::from(key.as_bytes()[0]) & (self.stores.len() - 1)
    }

    pub(super) fn store(&self, key: &InternalCacheKey) -> &Store {
        &self.stores[self.index(key)]
    }

    pub(super) fn remove(&self, key: &InternalCacheKey) -> Option<(InternalCacheKey, QuickEntry)> {
        let idx = self.index(key);
        let store = &self.stores[idx];
        let mut budgets = self
            .shares
            .as_ref()
            .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
        let removed = store.remove(key);
        if let Some(budgets) = budgets.as_mut()
            && removed.is_some()
        {
            budgets.weights[idx] = store.weight();
            budgets.lens[idx] = store.len();
        }
        removed
    }

    pub(super) fn remove_if(
        &self,
        key: &InternalCacheKey,
        predicate: impl FnMut(&QuickEntry) -> bool,
    ) -> Option<(InternalCacheKey, QuickEntry)> {
        let idx = self.index(key);
        let store = &self.stores[idx];
        let mut budgets = self
            .shares
            .as_ref()
            .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
        let removed = store.remove_if(key, predicate);
        if let Some(budgets) = budgets.as_mut()
            && removed.is_some()
        {
            budgets.weights[idx] = store.weight();
            budgets.lens[idx] = store.len();
        }
        removed
    }

    pub(super) fn admit(
        &self,
        key: &InternalCacheKey,
        item: QuickEntry,
        mut guard: Option<LoadGuard<'_>>,
        stale_guard: bool,
        resized_out: &mut Vec<QuickEntry>,
    ) -> Result<RemovalSummary, QuickEntry> {
        let store = self.store(key);
        let publish = |item, guard: Option<LoadGuard<'_>>| match guard {
            Some(guard) => guard.insert_with_lifecycle(item),
            None => Ok(store.insert_with_lifecycle(*key, item)),
        };
        let Some(shares) = &self.shares else {
            return publish(item, guard);
        };
        let mut budgets = shares.lock().unwrap_or_else(|e| e.into_inner());
        // If a concurrent `insert` already placed a resident value for `key`,
        // this placeholder guard is guaranteed to be superseded; jump directly
        // to `publish` so waiters wake cleanly without touching any donor.
        if guard.is_some() && store.contains_key(key) {
            return publish(item, guard);
        }
        let weight = quick_cache::Weighter::weight(&EntryWeighter, key, &item);
        let target = self.index(key);
        let resident = budgets.weights[target];
        debug_assert_eq!(resident, store.weight());
        debug_assert_eq!(budgets.lens[target], store.len());
        let available = budgets.logical[target] - resident;
        let mut reclaimed = false;
        let mut already_published = None;
        // Quick adds a candidate to the live weight before eviction. A
        // synthetic declared size can exceed what its u64 accumulator can
        // represent even though the returned payload is small.
        if resident.checked_add(weight).is_none() {
            if weight > budgets.logical.iter().sum::<u64>() {
                // Quick rejects this before adding its weight, but still
                // removes any existing resident for `key` on overwrite. Keep
                // cached occupancy in sync after `publish`.
                if budgets.physical[target] >= weight {
                    let cap = budgets.logical[target];
                    self.set_store_capacity(target, &mut budgets, cap);
                }
                let result = publish(item, guard);
                if result.is_ok() {
                    budgets.weights[target] = store.weight();
                    budgets.lens[target] = store.len();
                }
                return result;
            }
            return Ok(RemovalSummary {
                count: 1,
                bytes: u128::from(weight),
                ..Default::default()
            });
        }
        if weight > available {
            // When `guard.is_some()`, we already confirmed `!store.contains_key(key)`
            // under `shares.lock()`, so `old` is guaranteed to be 0.
            let old = if guard.is_some() {
                0
            } else {
                store.peek(key).map_or(0, |v| {
                    quick_cache::Weighter::weight(&EntryWeighter, key, &v)
                })
            };
            let needed = weight.saturating_sub(available + old);
            if needed == 0 {
                let result = publish(item, guard);
                if result.is_ok() {
                    budgets.weights[target] = store.weight();
                    budgets.lens[target] = store.len();
                }
                return result;
            }
            let capacity = budgets.logical.iter().sum::<u64>();
            if weight <= capacity {
                if weight > budgets.logical[target]
                    && let Some(owner) = guard.take()
                {
                    if resident == 0 && budgets.physical[target] >= weight {
                        // Target is empty and its lazy physical capacity can
                        // already hold `item`. A superseded guard returns Err
                        // without touching donors; a live guard publishes `item`
                        // without shrinking `target` to 1 byte (which would
                        // zero quick_cache's ghost list). Subsequent borrowing
                        // below raises `logical[target] >= weight` under the
                        // shares mutex before releasing it.
                        let summary = owner.insert_with_lifecycle(item.clone())?;
                        budgets.weights[target] = store.weight();
                        budgets.lens[target] = store.len();
                        already_published = Some(summary);
                    } else {
                        if budgets.physical[target] >= weight {
                            let cap = budgets.logical[target];
                            self.set_store_capacity(target, &mut budgets, cap);
                        }
                        // Quick checks placeholder identity before checking weight.
                        // Here the candidate is too heavy for this store. A live
                        // guard delivers it to waiters and releases the placeholder
                        // without retaining it. A superseded guard returns Err
                        // before we reclaim any other shard's residents.
                        owner.insert_with_lifecycle(item.clone())?;
                    }
                }

                let len = budgets.logical.len();
                let count = len as u64;
                let equal_share = capacity / count;
                let ceil_share = capacity.div_ceil(count);
                let idle_floor = if count > 1 { equal_share / 4 } else { 0 };
                let borrow_quantum = (equal_share / 16).min(4 << 20);

                // Check cached donor occupancy in L1 cache (zero remote shard
                // locks) so a full cache skips both idle passes immediately.
                let has_spare = (1..len).any(|offset| {
                    let d = (target + offset) % len;
                    budgets.logical[d] > budgets.weights[d]
                });

                // First use idle capacity. A fitting working set is admitted
                // regardless of its distribution, including after replacements.
                // Pass 1 borrows in coarse quanta above `idle_floor` from the
                // richest idle donor; Pass 2 drains remaining idle spare below
                // `idle_floor` only for exact `needed` bytes so 100% of
                // `capacity` stays usable. Because `weights[donor] <= logical[donor]`
                // after idle borrowing, we defer physical shrinks on idle donors
                // (avoiding remote write locks and preserving ghost-list capacity).
                let mut borrowed = 0_u64;
                if has_spare {
                    let idle_target = needed.max(borrow_quantum);
                    while borrowed < idle_target {
                        let mut best_donor = None;
                        let mut best_spare = 0_u64;
                        for offset in 1..len {
                            let donor = (target + offset) % len;
                            let spare = budgets.logical[donor]
                                .saturating_sub(budgets.weights[donor].max(idle_floor));
                            if spare > best_spare {
                                best_spare = spare;
                                best_donor = Some(donor);
                            }
                        }
                        let Some(donor) = best_donor else {
                            break;
                        };
                        let take = best_spare.min(idle_target - borrowed);
                        budgets.logical[donor] -= take;
                        borrowed += take;
                    }

                    while borrowed < needed {
                        let mut best_donor = None;
                        let mut best_spare = 0_u64;
                        for offset in 1..len {
                            let donor = (target + offset) % len;
                            let spare =
                                budgets.logical[donor].saturating_sub(budgets.weights[donor]);
                            if spare > best_spare {
                                best_spare = spare;
                                best_donor = Some(donor);
                            }
                        }
                        let Some(donor) = best_donor else {
                            break;
                        };
                        let take = best_spare.min(needed - borrowed);
                        budgets.logical[donor] -= take;
                        borrowed += take;
                    }
                }

                let shortfall = weight.saturating_sub(budgets.logical[target] + borrowed);
                if shortfall > 0 {
                    // Case A: incoming entry cannot fit in `target` even by itself.
                    let mut covered_by_singleton = false;
                    if weight > ceil_share {
                        // Large entries prefer displacing a single donor entry
                        // that can cover the full shortfall to avoid multiple evictions.
                        if let Some(donor) = (1..len)
                            .map(|offset| (target + offset) % len)
                            .find(|&d| budgets.logical[d] >= shortfall && budgets.lens[d] == 1)
                        {
                            budgets.logical[donor] -= shortfall;
                            let cap = budgets.logical[donor];
                            self.set_store_capacity(donor, &mut budgets, cap);
                            borrowed += shortfall;
                            reclaimed = true;
                            covered_by_singleton = true;
                        }
                    }

                    if !covered_by_singleton {
                        // Tier 1: multi-entry surplus donors above `equal_share`
                        // (largest surplus first), avoiding giant singleton eviction.
                        while weight > budgets.logical[target] + borrowed {
                            let remaining = weight - (budgets.logical[target] + borrowed);
                            let mut best_donor = None;
                            let mut best_surplus = 0_u64;
                            for offset in 1..len {
                                let donor = (target + offset) % len;
                                if budgets.logical[donor] > equal_share && budgets.lens[donor] > 1 {
                                    let surplus = budgets.logical[donor] - equal_share;
                                    if surplus > best_surplus {
                                        best_surplus = surplus;
                                        best_donor = Some(donor);
                                    }
                                }
                            }
                            let Some(donor) = best_donor else {
                                break;
                            };
                            let take = best_surplus.min(remaining);
                            budgets.logical[donor] -= take;
                            let cap = budgets.logical[donor];
                            self.set_store_capacity(donor, &mut budgets, cap);
                            borrowed += take;
                            reclaimed = true;
                        }

                        // Tier 2: remaining multi-entry donors in ring order.
                        for offset in 1..len {
                            let remaining =
                                weight.saturating_sub(budgets.logical[target] + borrowed);
                            if remaining == 0 {
                                break;
                            }
                            let donor = (target + offset) % len;
                            if budgets.logical[donor] > 0 && budgets.lens[donor] > 1 {
                                let take = budgets.logical[donor].min(remaining);
                                budgets.logical[donor] -= take;
                                let cap = budgets.logical[donor];
                                self.set_store_capacity(donor, &mut budgets, cap);
                                borrowed += take;
                                reclaimed = true;
                            }
                        }

                        // Tier 3: remaining donors in ring order (ensures entries
                        // up to full `capacity` always fit).
                        for offset in 1..len {
                            let remaining =
                                weight.saturating_sub(budgets.logical[target] + borrowed);
                            if remaining == 0 {
                                break;
                            }
                            let donor = (target + offset) % len;
                            let take = budgets.logical[donor].min(remaining);
                            if take > 0 {
                                budgets.logical[donor] -= take;
                                let cap = budgets.logical[donor];
                                self.set_store_capacity(donor, &mut budgets, cap);
                                borrowed += take;
                                reclaimed = true;
                            }
                        }
                    }
                } else if borrowed < needed
                    && !stale_guard
                    && budgets.logical[target] + borrowed < idle_floor
                {
                    // Case B: `target` is genuinely starved below `idle_floor`
                    // (`equal_share / 4`) and would otherwise thrash locally
                    // while other multi-entry shards hold surplus share.
                    //
                    // Reclaiming only up to `starvation_floor = idle_floor`
                    // leaves a 4x hysteresis band (`[equal_share/4, equal_share]`)
                    // where shared capacity can legitimately skew toward shards
                    // holding multiple large hot objects without triggering
                    // `set_capacity` eviction oscillation on every cold miss.
                    let target_cap = budgets.logical[target] + borrowed;
                    let has_above_equal = (1..len).any(|offset| {
                        let d = (target + offset) % len;
                        budgets.logical[d] > equal_share && budgets.lens[d] > 1
                    });

                    let (fair_cap, donor_floor) = if has_above_equal {
                        (idle_floor, equal_share)
                    } else {
                        // Singleton-hog fallback: compute fair share across
                        // `target` and all multi-entry shards so large singletons
                        // cannot permanently trap starved shards at one entry.
                        let mut multi_sum = target_cap;
                        let mut multi_count = 1_u64;
                        for offset in 1..len {
                            let donor = (target + offset) % len;
                            if budgets.logical[donor] > 0 && budgets.lens[donor] > 1 {
                                multi_sum = multi_sum.saturating_add(budgets.logical[donor]);
                                multi_count += 1;
                            }
                        }
                        let multi_fair = (multi_sum / multi_count).min(equal_share);
                        (idle_floor.min(multi_fair), multi_fair)
                    };

                    if target_cap < fair_cap {
                        let reclaim_quantum = (fair_cap / 16).min(1 << 20);
                        let min_needed_cap = resident.saturating_sub(old).saturating_add(weight);
                        let fair_target = min_needed_cap
                            .max(target_cap.saturating_add(reclaim_quantum))
                            .min(fair_cap);
                        let mut fair_needed = fair_target.saturating_sub(target_cap);
                        while fair_needed > 0 {
                            let mut best_donor = None;
                            let mut best_surplus = 0_u64;
                            for offset in 1..len {
                                let donor = (target + offset) % len;
                                if budgets.logical[donor] > donor_floor && budgets.lens[donor] > 1 {
                                    let surplus = budgets.logical[donor] - donor_floor;
                                    if surplus > best_surplus {
                                        best_surplus = surplus;
                                        best_donor = Some(donor);
                                    }
                                }
                            }
                            let Some(donor) = best_donor else {
                                break;
                            };
                            let take = best_surplus.min(fair_needed);
                            budgets.logical[donor] -= take;
                            let cap = budgets.logical[donor];
                            self.set_store_capacity(donor, &mut budgets, cap);
                            borrowed += take;
                            fair_needed -= take;
                            reclaimed = true;
                        }
                    }
                }

                if borrowed > 0 {
                    budgets.logical[target] += borrowed;
                }
                let target_logical = budgets.logical[target];
                if budgets.physical[target] < target_logical
                    || (already_published.is_none()
                        && budgets.physical[target] > target_logical
                        && resident.saturating_sub(old).saturating_add(weight) > target_logical)
                {
                    self.set_store_capacity(target, &mut budgets, target_logical);
                }
            } else if budgets.physical[target] >= weight {
                // Incoming entry exceeds total cache capacity; ensure `store`
                // rejects it without retaining it.
                let cap = budgets.logical[target];
                self.set_store_capacity(target, &mut budgets, cap);
            }
        }
        let result = match already_published {
            Some(summary) => Ok(summary),
            None => {
                let result = publish(item, guard);
                if result.is_ok() {
                    budgets.weights[target] = store.weight();
                    budgets.lens[target] = store.len();
                }
                result
            }
        };
        if reclaimed {
            // Drain displaced donor payloads unconditionally (on both `Ok` and
            // `Err`) so callers always drop them after unlocking `shares`,
            // `publication`, and `admission`.
            self.take_resized(resized_out);
        }
        result
    }

    fn take_resized(&self, keep: &mut Vec<QuickEntry>) {
        if let Some(resized) = &self.resized {
            keep.append(&mut resized.lock().unwrap_or_else(|e| e.into_inner()));
        }
    }

    pub(super) fn set_capacity(&self, capacity: u64, keep: &mut Vec<QuickEntry>) {
        let Some(shares) = &self.shares else {
            self.stores[0].set_capacity(capacity);
            return;
        };
        let mut budgets = shares.lock().unwrap_or_else(|e| e.into_inner());
        let resident: u64 = budgets.weights.iter().copied().fold(0, u64::saturating_add);
        let count = budgets.logical.len() as u64;
        let free = capacity.saturating_sub(resident);
        let mut remaining = capacity;
        for i in 0..self.stores.len() {
            let w = budgets.weights[i];
            let share = if i as u64 + 1 == count {
                remaining
            } else if resident > capacity {
                (u128::from(w) * u128::from(capacity) / u128::from(resident)) as u64
            } else {
                w + free / count
            };
            budgets.logical[i] = share;
            remaining -= share;
            if w > share || budgets.physical[i] < share {
                self.set_store_capacity(i, &mut budgets, share);
            }
        }
        self.take_resized(keep);
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (InternalCacheKey, QuickEntry)> + '_ {
        self.stores.iter().flat_map(|s| s.iter())
    }

    pub(super) fn clear(&self, keep: &mut Vec<QuickEntry>) {
        let mut budgets = self
            .shares
            .as_ref()
            .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
        for store in &self.stores {
            keep.extend(store.drain().map(|(_, entry)| entry));
            // drain removes residents. clear also invalidates loader placeholders.
            store.clear();
        }
        if let Some(budgets) = budgets.as_mut() {
            budgets.weights.fill(0);
            budgets.lens.fill(0);
        }
    }

    pub(super) fn len(&self) -> usize {
        self.stores.iter().map(|s| s.len()).sum()
    }

    pub(super) fn weight(&self) -> u64 {
        self.stores
            .iter()
            .map(|s| s.weight())
            .fold(0, u64::saturating_add)
    }

    #[cfg(test)]
    pub(super) fn num_shards(&self) -> usize {
        self.stores.len() * self.stores[0].num_shards()
    }

    #[cfg(test)]
    pub(super) fn shard_index(&self, key: &InternalCacheKey) -> usize {
        self.index(key) * self.stores[0].num_shards() + self.store(key).shard_index(key)
    }

    #[cfg(test)]
    pub(super) fn try_lock_shares(&self) -> bool {
        self.shares
            .as_ref()
            .is_none_or(|shares| shares.try_lock().is_ok())
    }

    #[cfg(test)]
    pub(super) fn shares_snapshot(&self) -> Vec<u64> {
        self.shares
            .as_ref()
            .map(|s| s.lock().unwrap().logical.clone())
            .unwrap_or_default()
    }

    /// Upper bound on the weight that can fit. Quick rounds each fixed
    /// shard's share up, and a shared store can borrow the whole capacity.
    pub(super) fn hard_entry_weight_limit(&self, capacity: usize) -> u64 {
        capacity.div_ceil(self.stores[0].num_shards()) as u64
    }

    /// For explicit static sharding, each internal shard is a hard bound.
    /// The stores using shared admission each have one internal shard.
    pub(super) fn max_entry_bytes(&self, capacity: usize) -> u64 {
        (capacity / self.stores[0].num_shards()) as u64
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Weak,
        atomic::{AtomicBool, Ordering},
    };

    use super::*;
    use crate::cache::{CacheBackend, CacheEntry, QuickCacheBackend};

    async fn insert_weight(backend: &QuickCacheBackend, byte: u8, weight: usize) {
        let key = InternalCacheKey::from_bytes([byte; 16]);
        backend
            .insert(&key, Arc::new(byte), weight - 16, None)
            .await;
        assert!(backend.peek_resident(&key).await);
    }

    #[tokio::test]
    async fn large_admission_preserves_colliding_residents_when_one_donor_suffices() {
        let backend = QuickCacheBackend::build(1024, 4, true);
        for (byte, weight) in [(1, 128), (5, 128), (2, 256), (3, 256)] {
            insert_weight(&backend, byte, weight).await;
        }
        insert_weight(&backend, 0, 500).await;
        for byte in [0, 1, 5, 3] {
            assert!(
                backend
                    .peek_resident(&InternalCacheKey::from_bytes([byte; 16]))
                    .await
            );
        }
        assert_eq!(backend.size_bytes().await, 1012);
        assert_eq!(backend.num_entries().await, 4);
    }

    #[tokio::test]
    async fn large_admission_can_skip_two_undersized_singletons() {
        let backend = QuickCacheBackend::build(1024, 4, true);
        for (byte, weight) in [(3, 384), (1, 256), (2, 256)] {
            insert_weight(&backend, byte, weight).await;
        }
        insert_weight(&backend, 0, 480).await;
        for byte in [1, 2] {
            assert!(
                backend
                    .peek_resident(&InternalCacheKey::from_bytes([byte; 16]))
                    .await
            );
        }
        assert_eq!(backend.size_bytes().await, 992);
    }

    #[rstest::rstest]
    #[case::ordinary_after_grow(512, 256, false)]
    #[case::equal_share_after_grow(512, 257, false)]
    #[case::above_equal_share_after_shrink(2048, 258, true)]
    #[tokio::test]
    async fn occupied_donor_choice_tracks_the_resized_budget(
        #[case] initial: usize,
        #[case] incoming: usize,
        #[case] keep_small: bool,
    ) {
        let backend = QuickCacheBackend::build(initial, 4, true);
        backend.set_capacity(1025);
        // The last shard has the odd byte and borrows the target's 256.
        // Its single entry can cover the entire incoming weight; the next
        // donor in ring order instead holds two half-share entries.
        for (byte, weight) in [(3, 513), (1, 128), (5, 128), (2, 256)] {
            insert_weight(&backend, byte, weight).await;
        }
        insert_weight(&backend, 0, incoming).await;
        for byte in [1, 5] {
            let key = InternalCacheKey::from_bytes([byte; 16]);
            assert_eq!(backend.peek_resident(&key).await, keep_small);
        }
        let large = InternalCacheKey::from_bytes([3; 16]);
        assert_eq!(backend.peek_resident(&large).await, !keep_small);
        assert!(backend.size_bytes().await <= 1025);
    }

    #[tokio::test]
    async fn full_budget_entry_can_still_displace_multiple_donors_and_resize() {
        let backend = QuickCacheBackend::build(1024, 4, true);
        for byte in [1, 5, 2, 6, 3, 7] {
            insert_weight(&backend, byte, 128).await;
        }
        insert_weight(&backend, 0, 1024).await;
        assert_eq!(backend.size_bytes().await, 1024);
        assert_eq!(backend.num_entries().await, 1);
        backend.set_capacity(0);
        assert_eq!(backend.num_entries().await, 0);
        backend.set_capacity(1024);
        insert_weight(&backend, 0, 1024).await;
        insert_weight(&backend, 0, 96).await;
        assert_eq!(backend.size_bytes().await, 96);
    }

    #[tokio::test]
    async fn donor_payload_is_dropped_after_admission_and_shard_unlock() {
        struct Probe {
            backend: Weak<QuickCacheBackend>,
            dropped: Arc<AtomicBool>,
            donor: InternalCacheKey,
        }
        impl Drop for Probe {
            fn drop(&mut self) {
                let backend = self.backend.upgrade().unwrap();
                assert!(backend.cache.shares.as_ref().unwrap().try_lock().is_ok());
                assert_eq!(
                    backend
                        .cache
                        .store(&self.donor)
                        .try_contains_key(&self.donor),
                    Ok(false)
                );
                self.dropped.store(true, Ordering::Relaxed);
            }
        }

        let backend = Arc::new(QuickCacheBackend::build(1024, 2, true));
        let donor = InternalCacheKey::from_bytes([1; 16]);
        let target = InternalCacheKey::from_bytes([0; 16]);
        let dropped = Arc::new(AtomicBool::new(false));
        let probe = Probe {
            backend: Arc::downgrade(&backend),
            dropped: dropped.clone(),
            donor,
        };
        backend.insert(&donor, Arc::new(probe), 480, None).await;
        backend.insert(&target, Arc::new(1u64), 900, None).await;
        assert!(dropped.load(Ordering::Relaxed));
        assert!(backend.peek_resident(&target).await);
    }

    fn shard_key(shard: u8, id: u32) -> InternalCacheKey {
        let mut bytes = [0_u8; 16];
        bytes[0] = shard;
        bytes[1..5].copy_from_slice(&id.to_le_bytes());
        InternalCacheKey::from_bytes(bytes)
    }

    #[tokio::test]
    async fn idle_borrowing_preserves_shard_floor_and_spreads_across_donors() {
        // 4 shards, equal_share = 1024, idle_floor = 256.
        let backend = QuickCacheBackend::build(4096, 4, true);
        let k0 = shard_key(0, 1);
        backend.insert(&k0, Arc::new(0_u64), 2048 - 16, None).await;
        assert!(backend.peek_resident(&k0).await);

        // Pass 1 borrowed 1024 above idle_floor from the richest donors while
        // keeping every donor >= idle_floor (and deferring physical shrinks).
        let shares = backend.cache.shares_snapshot();
        assert_eq!(shares.iter().sum::<u64>(), 4096);
        assert!(shares[0] >= 2048);
        for (idx, &share) in shares.iter().enumerate().skip(1) {
            assert!(
                share >= 256,
                "donor shard {idx} fell below idle_floor: shares={shares:?}"
            );
        }

        // Pass 2 still allows a fitting working set to use 100% of capacity.
        let k1 = shard_key(0, 2);
        backend.insert(&k1, Arc::new(1_u64), 2048 - 16, None).await;
        assert!(backend.peek_resident(&k0).await);
        assert!(backend.peek_resident(&k1).await);
        assert_eq!(backend.size_bytes().await, 4096);
    }

    #[tokio::test]
    async fn quantized_borrowing_preserves_clock_pro_scan_resistance() {
        // 4 shards of 16 MiB each (`64 MiB` total, `idle_floor = 4 MiB`).
        // Repeated small 32 KiB admissions cross-shard borrow via quantized
        // steps (`1 MiB` Pass 1 / `256 KiB` Case B), preserving CLOCK-PRO's
        // ghost list instead of truncating `capacity_non_resident` to 0.
        let capacity = 64 << 20;
        let backend = QuickCacheBackend::build(capacity, 4, true);
        let entry_size = (32 << 10) - 16;

        // Fill shards 1..3 with > 64 MiB of small entries (draining shard 0 to 0).
        for shard in 1..4_u8 {
            for id in 0..683_u32 {
                let key = shard_key(shard, id);
                backend.insert(&key, Arc::new(id), entry_size, None).await;
            }
        }
        assert_eq!(backend.cache.shares_snapshot()[0], 0);
        // Now recover shard 0 with 128 entries (4 MiB = equal_share / 4 = starvation floor),
        // then access a hot subset of 64 entries repeatedly.
        for id in 0..128_u32 {
            let key = shard_key(0, id);
            backend.insert(&key, Arc::new(id), entry_size, None).await;
        }
        for _ in 0..3 {
            for id in 0..64_u32 {
                let key = shard_key(0, id);
                assert!(backend.get(&key, None).await.is_some());
            }
        }
        // Stream a cold one-hit scan of 128 entries (4 MiB = full recovered shard share)
        // through shard 0. With intact CLOCK-PRO hot/ghost accounting, the
        // repeatedly accessed hot subset should survive the scan.
        for id in 10_000..10_128_u32 {
            let key = shard_key(0, id);
            backend.insert(&key, Arc::new(id), entry_size, None).await;
        }
        let mut hot_survived = 0usize;
        for id in 0..64_u32 {
            if backend.peek_resident(&shard_key(0, id)).await {
                hot_survived += 1;
            }
        }
        assert!(
            hot_survived >= 32,
            "expected hot set to survive scan after quantized borrows/reclaims, got {hot_survived}/64"
        );
    }

    #[tokio::test]
    async fn starved_shard_reclaims_fair_share_from_surplus_multi_entry_donors() {
        // 4 shards, equal_share = 4096, starvation_floor = idle_floor = 1024.
        let backend = QuickCacheBackend::build(16_384, 4, true);
        // Fill shards 1..3 with 128 x 128-byte entries (= 16384), draining shard 0 to 0.
        for shard in 1..4_u8 {
            let count = if shard == 1 { 44 } else { 42 };
            for id in 0..count {
                backend
                    .insert(&shard_key(shard, id), Arc::new(id), 128 - 16, None)
                    .await;
            }
        }
        assert_eq!(backend.cache.shares_snapshot()[0], 0);

        // Now insert 8 hot 128-byte entries (= 1024 = starvation_floor) into starved shard 0.
        // Case B must reclaim up to starvation_floor from surplus multi-entry shards so ALL 8 stay resident.
        for id in 0..8_u32 {
            backend
                .insert(&shard_key(0, id), Arc::new(id), 128 - 16, None)
                .await;
        }
        for id in 0..8_u32 {
            assert!(
                backend.peek_resident(&shard_key(0, id)).await,
                "hot entry {id} on previously starved shard 0 was prematurely evicted"
            );
        }
        let shares = backend.cache.shares_snapshot();
        assert_eq!(shares.iter().sum::<u64>(), 16_384);
        assert!(shares[0] >= 1024);
        for (idx, &share) in shares.iter().enumerate().skip(1) {
            assert!(
                share >= 4096,
                "donor shard {idx} was pushed below equal_share: shares={shares:?}"
            );
        }

        // Also verify recovery after `set_capacity` shrink-induced imbalance.
        let shrink_backend = QuickCacheBackend::build(16_384, 4, true);
        for shard in 1..4_u8 {
            for id in 0..32_u32 {
                shrink_backend
                    .insert(&shard_key(shard, id), Arc::new(id), 128 - 16, None)
                    .await;
            }
        }
        // Shrink to 8192 (equal_share = 2048, starvation_floor = 512): empty shard 0 gets 0 share.
        shrink_backend.set_capacity(8192);
        assert_eq!(shrink_backend.cache.shares_snapshot()[0], 0);
        // Shard 0 should recover up to starvation_floor = 512 (4 x 128 bytes).
        for id in 0..4_u32 {
            shrink_backend
                .insert(&shard_key(0, id), Arc::new(id), 128 - 16, None)
                .await;
        }
        for id in 0..4_u32 {
            assert!(
                shrink_backend.peek_resident(&shard_key(0, id)).await,
                "entry {id} failed to recover after set_capacity shrink"
            );
        }
        assert!(shrink_backend.size_bytes().await <= 8192);
    }

    #[tokio::test]
    async fn starved_shard_recovers_under_singleton_hog_workload() {
        // 4 shards, equal_share = 4096, starvation_floor = 1024.
        // Shard 1 holds one 8192-byte singleton (len == 1).
        // Shards 2 & 3 hold 4096 bytes each as 32 x 128-byte entries (len == 32).
        // Shard 0 is drained to 0.
        let backend = QuickCacheBackend::build(16_384, 4, true);
        let giant = shard_key(1, 0);
        backend
            .insert(&giant, Arc::new(999_u64), 8192 - 16, None)
            .await;
        for shard in 2..4_u8 {
            for id in 0..32_u32 {
                backend
                    .insert(&shard_key(shard, id), Arc::new(id), 128 - 16, None)
                    .await;
            }
        }
        assert_eq!(backend.cache.shares_snapshot()[0], 0);
        assert!(backend.peek_resident(&giant).await);

        // Non-singleton fair share across shards {0, 2, 3} is 8192 / 3 = 2730,
        // and starvation_floor is 1024. Inserting 8 x 128-byte entries (1024 bytes)
        // into shard 0 must keep all 8 resident while preserving shard 1's 8192-byte singleton.
        for id in 0..8_u32 {
            backend
                .insert(&shard_key(0, id), Arc::new(id), 128 - 16, None)
                .await;
        }
        for id in 0..8_u32 {
            assert!(
                backend.peek_resident(&shard_key(0, id)).await,
                "shard 0 entry {id} starved under singleton-hog workload"
            );
        }
        assert!(
            backend.peek_resident(&giant).await,
            "large singleton on shard 1 was unnecessarily evicted"
        );
        assert!(backend.size_bytes().await <= 16_384);
    }

    #[tokio::test]
    async fn ordinary_admission_prefers_multi_entry_donor_over_large_singleton() {
        // 4 shards, equal_share = 1024.
        // Neighbor shard 1 holds a 1536-byte singleton (len == 1).
        // Shard 2 holds 1536 bytes as 12 x 128-byte entries (len == 12, surplus = 512).
        // Shard 3 holds 1024 bytes as 8 x 128-byte entries.
        // Shard 0 is drained to 0.
        let backend = QuickCacheBackend::build(4096, 4, true);
        let giant = shard_key(1, 0);
        backend
            .insert(&giant, Arc::new(1_u64), 1536 - 16, None)
            .await;
        for id in 0..12_u32 {
            backend
                .insert(&shard_key(2, id), Arc::new(id), 128 - 16, None)
                .await;
        }
        for id in 0..8_u32 {
            backend
                .insert(&shard_key(3, id), Arc::new(id), 128 - 16, None)
                .await;
        }
        assert_eq!(backend.cache.shares_snapshot()[0], 0);

        // Ordinary 256-byte entry on shard 0 (`shortfall = 256 <= equal_share`)
        // must take from multi-entry surplus shard 2 rather than nuking shard 1's singleton.
        let k0 = shard_key(0, 1);
        backend.insert(&k0, Arc::new(42_u64), 256 - 16, None).await;
        assert!(backend.peek_resident(&k0).await);
        assert!(
            backend.peek_resident(&giant).await,
            "ordinary admission evicted large singleton neighbor instead of multi-entry surplus"
        );
        assert!(backend.size_bytes().await <= 4096);
    }

    #[rstest::rstest]
    #[case::invalidate("invalidate")]
    #[case::clear("clear")]
    #[case::insert("insert")]
    #[tokio::test]
    async fn superseded_guard_on_starved_shard_does_not_evict_donors(#[case] action: &str) {
        // 4 shards, total 8192 (equal_share = 2048, idle_floor = 512).
        let backend = Arc::new(QuickCacheBackend::build(8192, 4, true));
        // Starve shard 0 to 128 bytes (< idle_floor = 512) while shards 1..3 hold surplus.
        backend
            .insert(&shard_key(0, 0), Arc::new(0_u32), 128 - 16, None)
            .await;
        for shard in 1..4_u8 {
            for id in 0..21_u32 {
                backend
                    .insert(&shard_key(shard, id), Arc::new(id), 128 - 16, None)
                    .await;
            }
        }
        assert_eq!(backend.cache.shares_snapshot()[0], 128);

        let target = shard_key(0, 1);
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        // Load a 128-byte entry on shard 0; if allowed to trigger Case B it would
        // reclaim up to `idle_floor = 512` from surplus multi-entry donors.
        let mut load = Box::pin(backend.get_or_insert(
            &target,
            Box::pin(async move {
                rx.await.unwrap();
                Ok((Arc::new(77_u32) as CacheEntry, 128 - 16))
            }),
            None,
        ));
        assert!(futures::poll!(load.as_mut()).is_pending());

        let removals_before = backend.diagnostics().size_removals;
        match action {
            "invalidate" => backend.invalidate(&target).await,
            "clear" => {
                backend.clear().await;
                // Re-starve shard 0 to 128 bytes after clear so resuming `load`
                // genuinely relies on `stale_guard` (`generation`/`invalidation_epoch`)
                // to skip Case B rather than fitting into empty free space.
                backend
                    .insert(&shard_key(0, 0), Arc::new(0_u32), 128 - 16, None)
                    .await;
                for shard in 1..4_u8 {
                    for id in 0..21_u32 {
                        backend
                            .insert(&shard_key(shard, id), Arc::new(id), 128 - 16, None)
                            .await;
                    }
                }
                assert_eq!(backend.cache.shares_snapshot()[0], 128);
            }
            "insert" => {
                // Concurrent insert of a smaller 64-byte value supersedes the
                // placeholder while keeping `shares[0] < idle_floor` and
                // `old (64) < weight (128)`, genuinely exercising the
                // `guard.is_some() && store.contains_key(key)` fast-skip.
                backend
                    .insert(&target, Arc::new(88_u32), 64 - 16, None)
                    .await;
                assert!(backend.cache.shares_snapshot()[0] < 512);
            }
            _ => unreachable!(),
        }
        let removals_after_action = backend.diagnostics().size_removals;
        let shares_after_action = backend.cache.shares_snapshot();

        tx.send(()).unwrap();
        let (_, was_cached) = load.await.unwrap();
        assert!(!was_cached);
        assert_eq!(
            backend.diagnostics().size_removals,
            removals_after_action,
            "action={action}: superseded guard evicted donors (before={removals_before:?})"
        );
        assert_eq!(
            backend.cache.shares_snapshot(),
            shares_after_action,
            "action={action}: superseded guard mutated shard shares"
        );
    }

    #[test]
    fn concurrent_shared_capacity_admission_stress() {
        let capacity = 64 * 1024;
        let backend = Arc::new(QuickCacheBackend::build(capacity, 8, true));
        // Phase 1: skewed cold warmup on shards 1..7 drains shard 0.
        futures::executor::block_on(async {
            for shard in 1..8_u8 {
                for id in 1000..1040_u32 {
                    backend
                        .insert(&shard_key(shard, id), Arc::new(id), 256 - 16, None)
                        .await;
                }
            }
        });

        // Phase 2: 8 threads concurrently admit uniform hot sets across all 8 shards,
        // synchronized per round so shard 0's reclamation completes before the final
        // steady-state residency check. (4 entries x 512 B = 2048 B = starvation_floor
        // = equal_share / 4, fitting within the shard's 16-slot ghost list.)
        let round_barrier = std::sync::Barrier::new(8);
        std::thread::scope(|s| {
            for tid in 0..8_u8 {
                let backend = backend.clone();
                let round_barrier = &round_barrier;
                s.spawn(move || {
                    futures::executor::block_on(async {
                        for round in 0..8_u32 {
                            for id in 0..4_u32 {
                                let key = shard_key(tid, id);
                                let _ = backend
                                    .get_or_insert(
                                        &key,
                                        Box::pin(async move {
                                            Ok((Arc::new((tid, id, round)) as CacheEntry, 512 - 16))
                                        }),
                                        None,
                                    )
                                    .await
                                    .unwrap();
                            }
                            round_barrier.wait();
                        }
                    });
                });
            }
        });

        let total = futures::executor::block_on(backend.size_bytes());
        assert!(
            total <= capacity,
            "total {total} exceeded capacity {capacity}"
        );
        let shares = backend.cache.shares_snapshot();
        assert_eq!(shares.iter().sum::<u64>(), capacity as u64);
        // Every shard (including previously drained shard 0) holds at least its
        // starvation-floor hot working set (4 * 512 = 2048 = equal_share / 4).
        for shard in 0..8_u8 {
            let mut resident = 0usize;
            futures::executor::block_on(async {
                for id in 0..4_u32 {
                    if backend.peek_resident(&shard_key(shard, id)).await {
                        resident += 1;
                    }
                }
            });
            assert_eq!(
                resident, 4,
                "shard {shard} failed to retain its hot set under concurrent admission: shares={shares:?}"
            );
        }
    }

    #[tokio::test]
    async fn overweight_overwrite_keeps_cached_occupancy_in_sync() {
        let backend = QuickCacheBackend::build(1024, 2, true);
        let k = InternalCacheKey::from_bytes([0; 16]);
        backend.insert(&k, Arc::new(0_u64), 32, None).await;
        assert!(backend.peek_resident(&k).await);
        // Overwrite with `usize::MAX` triggers the `resident.checked_add(weight).is_none()`
        // path where `quick_cache` removes the existing resident while rejecting the candidate.
        backend.insert(&k, Arc::new(1_u64), usize::MAX, None).await;
        assert!(!backend.peek_resident(&k).await);
        // Subsequent admission verifies `debug_assert_eq!` on cached `weights`/`lens`.
        backend.insert(&k, Arc::new(2_u64), 32, None).await;
        assert!(backend.peek_resident(&k).await);
        assert_eq!(backend.size_bytes().await, 48);
    }
}
