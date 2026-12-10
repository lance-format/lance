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

/// A regular Quick cache, or a set of independent one-shard caches that can
/// lend capacity. Only admissions and resizes touch the shared budget.
pub(super) struct Stores {
    stores: Box<[Store]>,
    shares: Option<Mutex<Vec<u64>>>,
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
        let shares: Vec<u64> = (0..count)
            .map(|i| (capacity / count + usize::from(i < capacity % count)) as u64)
            .collect();
        let inner_shards = if shared { 1 } else { shards };
        let resized = shared.then(|| Arc::new(Mutex::new(Vec::new())));
        let stores = shares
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
            shares: shared.then(|| Mutex::new(shares)),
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
        let _admission = self
            .shares
            .as_ref()
            .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
        self.store(key).remove(key)
    }

    pub(super) fn admit(
        &self,
        key: &InternalCacheKey,
        item: QuickEntry,
        mut guard: Option<LoadGuard<'_>>,
    ) -> Result<RemovalSummary, QuickEntry> {
        let store = self.store(key);
        let publish = |item, guard: Option<LoadGuard<'_>>| match guard {
            Some(guard) => guard.insert_with_lifecycle(item),
            None => Ok(store.insert_with_lifecycle(*key, item)),
        };
        let Some(shares) = &self.shares else {
            return publish(item, guard);
        };
        let mut shares = shares.lock().unwrap_or_else(|e| e.into_inner());
        let weight = quick_cache::Weighter::weight(&EntryWeighter, key, &item);
        let target = self.index(key);
        let resident = store.weight();
        let available = shares[target] - resident;
        let mut reclaimed = false;
        // Quick adds a candidate to the live weight before eviction. A
        // synthetic declared size can exceed what its u64 accumulator can
        // represent even though the returned payload is small.
        if resident.checked_add(weight).is_none() {
            if weight > shares.iter().sum::<u64>() {
                // Quick rejects this before adding its weight. The guard can
                // still deliver the value to readers waiting on this load.
                return publish(item, guard);
            }
            return Ok(RemovalSummary {
                count: 1,
                bytes: u128::from(weight),
                ..Default::default()
            });
        }
        if weight > available {
            let old = store.peek(key).map_or(0, |v| {
                quick_cache::Weighter::weight(&EntryWeighter, key, &v)
            });
            let needed = weight.saturating_sub(available + old);
            if needed == 0 {
                return publish(item, guard);
            }
            let capacity = shares.iter().sum::<u64>();
            if weight <= capacity {
                if weight > shares[target]
                    && let Some(owner) = guard.take()
                {
                    // Quick checks placeholder identity before checking weight.
                    // Here the candidate is too heavy for this store. A live
                    // guard delivers it to waiters and releases the placeholder
                    // without retaining it. A superseded guard returns Err
                    // before we reclaim any other shard's residents.
                    owner.insert_with_lifecycle(item.clone())?;
                }
                // First use idle capacity. A fitting working set is admitted
                // regardless of its distribution, including after replacements.
                let mut borrowed = 0;
                for offset in 1..shares.len() {
                    let donor = (target + offset) % shares.len();
                    let spare = shares[donor] - self.stores[donor].weight();
                    let take = spare.min(needed - borrowed);
                    if take > 0 {
                        shares[donor] -= take;
                        self.stores[donor].set_capacity(shares[donor].max(1));
                        borrowed += take;
                    }
                    if borrowed == needed {
                        break;
                    }
                }
                // At capacity, evict locally. Displace another shard's
                // residents only for an object that cannot fit even by itself.
                let shortfall = weight.saturating_sub(shares[target] + borrowed);
                if shortfall > 0 {
                    // Ordinary entries can fit in an equal share. Reclaim their
                    // occupied bytes in ring order without inspecting donor entries.
                    // For larger entries a singleton can avoid multiple evictions.
                    let first = if weight > capacity.div_ceil(shares.len() as u64) {
                        (1..shares.len())
                            .find(|offset| {
                                let donor = (target + offset) % shares.len();
                                shares[donor] >= shortfall && self.stores[donor].len() == 1
                            })
                            .unwrap_or(1)
                    } else {
                        1
                    };
                    for offset in first..shares.len() {
                        let donor = (target + offset) % shares.len();
                        let remaining = weight - (shares[target] + borrowed);
                        let take = shares[donor].min(remaining);
                        if take > 0 {
                            shares[donor] -= take;
                            self.stores[donor].set_capacity(shares[donor].max(1));
                            borrowed += take;
                            reclaimed = true;
                        }
                        if take == remaining {
                            break;
                        }
                    }
                }
                if borrowed > 0 {
                    shares[target] += borrowed;
                    store.set_capacity(shares[target]);
                }
            }
        }
        let mut result = publish(item, guard);
        if reclaimed && let Ok(summary) = &mut result {
            // An occupied donor is touched only after a successful guard
            // check. All remaining publications are direct writes.
            self.take_resized(&mut summary.retained);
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
        let mut shares = shares.lock().unwrap_or_else(|e| e.into_inner());
        let resident = self.weight();
        let count = shares.len() as u64;
        let free = capacity.saturating_sub(resident);
        let mut remaining = capacity;
        for (i, (share, store)) in shares.iter_mut().zip(&self.stores).enumerate() {
            *share = if i as u64 + 1 == count {
                remaining
            } else if resident > capacity {
                (u128::from(store.weight()) * u128::from(capacity) / u128::from(resident)) as u64
            } else {
                store.weight() + free / count
            };
            remaining -= *share;
            store.set_capacity((*share).max(1));
        }
        self.take_resized(keep);
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (InternalCacheKey, QuickEntry)> + '_ {
        self.stores.iter().flat_map(|s| s.iter())
    }

    pub(super) fn clear(&self, keep: &mut Vec<QuickEntry>) {
        let _admission = self
            .shares
            .as_ref()
            .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
        for store in &self.stores {
            keep.extend(store.drain().map(|(_, entry)| entry));
            // drain removes residents. clear also invalidates loader placeholders.
            store.clear();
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
    use crate::cache::{CacheBackend, QuickCacheBackend};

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
}
