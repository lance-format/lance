// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::{Arc, Mutex};

use super::{
    BackendCounters, ESTIMATED_AVG_ENTRY_BYTES, EntryLifecycle, EntryWeighter, InternalCacheKey,
    QuickEntry,
};

pub(super) type Store = quick_cache::sync::Cache<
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
                    EntryLifecycle(metrics.clone()),
                )
            })
            .collect();
        Self {
            stores,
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

    pub(super) fn admit<T>(
        &self,
        key: &InternalCacheKey,
        weight: u64,
        insert: impl FnOnce() -> T,
    ) -> T {
        let Some(shares) = &self.shares else {
            return insert();
        };
        let mut shares = shares.lock().unwrap_or_else(|e| e.into_inner());
        let target = self.index(key);
        let store = &self.stores[target];
        let available = shares[target] - store.weight();
        if weight > available {
            let old = store.peek(key).map_or(0, |v| {
                quick_cache::Weighter::weight(&EntryWeighter, key, &v)
            });
            let needed = weight.saturating_sub(available + old);
            if needed > 0 && weight <= shares.iter().sum::<u64>() {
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
                for offset in 1..shares.len() {
                    let remaining = weight.saturating_sub(shares[target] + borrowed);
                    if remaining == 0 {
                        break;
                    }
                    let donor = (target + offset) % shares.len();
                    let take = shares[donor].min(remaining);
                    if take > 0 {
                        shares[donor] -= take;
                        self.stores[donor].set_capacity(shares[donor].max(1));
                        borrowed += take;
                    }
                }
                if borrowed > 0 {
                    shares[target] += borrowed;
                    store.set_capacity(shares[target]);
                }
            }
        }
        insert()
    }

    pub(super) fn set_capacity(&self, capacity: u64) {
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
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (InternalCacheKey, QuickEntry)> + '_ {
        self.stores.iter().flat_map(|s| s.iter())
    }

    pub(super) fn clear(&self) {
        for store in &self.stores {
            store.clear();
        }
    }

    pub(super) fn len(&self) -> usize {
        self.stores.iter().map(|s| s.len()).sum()
    }

    pub(super) fn weight(&self) -> u64 {
        self.stores.iter().map(|s| s.weight()).sum()
    }

    #[cfg(test)]
    pub(super) fn num_shards(&self) -> usize {
        self.stores.len() * self.stores[0].num_shards()
    }

    #[cfg(test)]
    pub(super) fn shard_index(&self, key: &InternalCacheKey) -> usize {
        self.index(key) * self.stores[0].num_shards() + self.store(key).shard_index(key)
    }

    /// For explicit static sharding, each internal shard is a hard bound.
    /// The stores using shared admission each have one internal shard.
    pub(super) fn max_entry_bytes(&self, capacity: usize) -> u64 {
        (capacity / self.stores[0].num_shards()) as u64
    }
}
