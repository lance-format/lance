// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Strict priority admission for layered index planes and structural pinning,
//! sharing the cache byte budget with scan-resistant Probation/Protected SLRU
//! eviction and a bounded ghost filter within each priority level.

use super::InternalCacheKey;
use std::collections::{BTreeMap, HashMap, VecDeque};

/// Maximum number of recently capacity-evicted keys remembered in the ghost
/// filter. Keys are 16 bytes + 8-byte sequence (zero payload retention).
/// At full capacity: `ghosts` holds `<= 16,384` entries (384 KiB logical) and
/// `ghost_order` is compacted before exceeding `32,768` slots (768 KiB logical;
/// 1.125 MiB logical combined, ~1.5 MiB with HashMap/allocator overhead, 0 B
/// until first capacity eviction).
const MAX_GHOST_KEYS: usize = 16_384;

struct Entry<T> {
    priority: u8,
    protected: bool,
    stamp: u64,
    bytes: usize,
    value: T,
}

pub struct PriorityEntries<T> {
    entries: HashMap<InternalCacheKey, Entry<T>>,
    /// Eviction order: lowest `priority` first (strict priority invariant),
    /// then Probation (`false`) before Protected (`true`) (scan resistance),
    /// then oldest `stamp` first (LRU within each sub-tier).
    order: BTreeMap<(u8, bool, u64), InternalCacheKey>,
    /// Resident bytes summed per priority level.
    priority_bytes: BTreeMap<u8, u128>,
    /// Protected-tier resident bytes summed per priority level.
    protected_bytes: BTreeMap<u8, u128>,
    /// Bounded FIFO ghost set of recently capacity-evicted keys. Re-inserting
    /// a ghost key promotes it directly to Protected (`true`).
    ghosts: HashMap<InternalCacheKey, u64>,
    ghost_order: VecDeque<(u64, InternalCacheKey)>,
    sequence: u64,
    ghost_sequence: u64,
    bytes: u128,
}

impl<T> Default for PriorityEntries<T> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            order: BTreeMap::new(),
            priority_bytes: BTreeMap::new(),
            protected_bytes: BTreeMap::new(),
            ghosts: HashMap::new(),
            ghost_order: VecDeque::new(),
            sequence: 0,
            ghost_sequence: 0,
            bytes: 0,
        }
    }
}

impl<T: Clone> PriorityEntries<T> {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn bytes(&self) -> usize {
        self.bytes as usize
    }

    /// Look up an entry, refreshing its recency and promoting it from Probation
    /// to Protected.
    ///
    /// Because `get` does not receive the cache capacity, `protected_bytes`
    /// may transiently exceed 80% of a priority level's available budget until
    /// the next `insert`, `replace_insert`, or `set_capacity`, which rebalances
    /// every priority level immediately (with or without eviction pressure).
    pub fn get(&mut self, key: &InternalCacheKey) -> Option<T> {
        let entry = self.entries.get_mut(key)?;
        self.order
            .remove(&(entry.priority, entry.protected, entry.stamp));
        self.sequence += 1;
        entry.stamp = self.sequence;
        if !entry.protected {
            entry.protected = true;
            *self.protected_bytes.entry(entry.priority).or_insert(0) += entry.bytes as u128;
        }
        self.order.insert((entry.priority, true, entry.stamp), *key);
        Some(entry.value.clone())
    }

    /// Look up an entry without refreshing its recency or promoting it.
    pub fn peek(&self, key: &InternalCacheKey) -> Option<&T> {
        self.entries.get(key).map(|entry| &entry.value)
    }

    /// Membership only; unlike [`get`](Self::get), recency and protection are
    /// unchanged.
    pub fn contains(&self, key: &InternalCacheKey) -> bool {
        self.entries.contains_key(key)
    }

    /// Explicitly remove a key (e.g., invalidation or prewarm victim
    /// reclamation). Clears any ghost record for `key` without recording a new
    /// ghost so explicitly invalidated keys do not receive stale promotion.
    pub fn remove(&mut self, key: &InternalCacheKey) -> Option<T> {
        self.ghosts.remove(key);
        self.remove_resident(key).map(|entry| entry.value)
    }

    fn remove_resident(&mut self, key: &InternalCacheKey) -> Option<Entry<T>> {
        let entry = self.entries.remove(key)?;
        self.order
            .remove(&(entry.priority, entry.protected, entry.stamp));
        let delta = entry.bytes as u128;
        self.bytes -= delta;
        if let Some(total) = self.priority_bytes.get_mut(&entry.priority) {
            *total -= delta;
            if *total == 0 {
                self.priority_bytes.remove(&entry.priority);
            }
        }
        if entry.protected
            && let Some(prot) = self.protected_bytes.get_mut(&entry.priority)
        {
            *prot -= delta;
            if *prot == 0 {
                self.protected_bytes.remove(&entry.priority);
            }
        }
        Some(entry)
    }

    fn available_for_priority(&self, priority: u8, capacity: usize) -> u128 {
        let higher_bytes: u128 = if priority == u8::MAX {
            0
        } else {
            self.priority_bytes
                .range((priority + 1)..)
                .map(|(_, &b)| b)
                .sum()
        };
        (capacity as u128).saturating_sub(higher_bytes)
    }

    fn protected_cap(available: u128) -> u128 {
        // Exact floor(available * 4 / 5) without u128 multiplication overflow.
        (available / 5) * 4 + ((available % 5) * 4) / 5
    }

    /// Demote the oldest Protected entries in `priority` to Probation until
    /// `protected_bytes[priority] <= 80% * available_for_priority(priority, capacity)`
    /// (exempting only `exempt_key` on its own admission step).
    fn rebalance_protected(
        &mut self,
        priority: u8,
        capacity: usize,
        exempt_key: Option<InternalCacheKey>,
    ) {
        let cap = Self::protected_cap(self.available_for_priority(priority, capacity));
        while self.protected_bytes.get(&priority).copied().unwrap_or(0) > cap {
            let Some((old_stamp, demote_key)) = self
                .order
                .range((priority, true, 0)..=(priority, true, u64::MAX))
                .find_map(|(&(_, _, stamp), &k)| (Some(k) != exempt_key).then_some((stamp, k)))
            else {
                break;
            };
            self.order.remove(&(priority, true, old_stamp));
            if let Some(entry) = self.entries.get_mut(&demote_key) {
                self.sequence += 1;
                entry.protected = false;
                entry.stamp = self.sequence;
                let delta = entry.bytes as u128;
                if let Some(prot) = self.protected_bytes.get_mut(&priority) {
                    *prot -= delta;
                    if *prot == 0 {
                        self.protected_bytes.remove(&priority);
                    }
                }
                self.order
                    .insert((priority, false, entry.stamp), demote_key);
            }
        }
    }

    fn rebalance_all_protected(&mut self, capacity: usize, exempt: Option<(u8, InternalCacheKey)>) {
        let mut levels = [0u8; 8];
        let mut count = 0usize;
        let mut overflow = Vec::new();
        for &p in self.protected_bytes.keys() {
            if count < levels.len() {
                levels[count] = p;
                count += 1;
            } else {
                overflow.push(p);
            }
        }
        for &p in &levels[..count] {
            let ex = exempt.and_then(|(ep, ek)| (ep == p).then_some(ek));
            self.rebalance_protected(p, capacity, ex);
        }
        for p in overflow {
            let ex = exempt.and_then(|(ep, ek)| (ep == p).then_some(ek));
            self.rebalance_protected(p, capacity, ex);
        }
    }

    fn record_ghost(&mut self, key: InternalCacheKey) {
        if !self.ghosts.contains_key(&key) {
            while self.ghosts.len() >= MAX_GHOST_KEYS {
                let Some((seq, old_key)) = self.ghost_order.pop_front() else {
                    break;
                };
                if self.ghosts.get(&old_key) == Some(&seq) {
                    self.ghosts.remove(&old_key);
                }
            }
        }
        // Compact tombstones BEFORE pushing so `ghost_order.len()` stays
        // strictly `< MAX_GHOST_KEYS * 2` (<= 32,767 entries) and never doubles
        // backing capacity past 32,768 slots.
        if self.ghost_order.len() >= MAX_GHOST_KEYS * 2 - 1 {
            self.ghost_order
                .retain(|(seq, k)| self.ghosts.get(k) == Some(seq));
        }
        self.ghost_sequence = self.ghost_sequence.wrapping_add(1);
        let seq = self.ghost_sequence;
        self.ghosts.insert(key, seq);
        self.ghost_order.push_back((seq, key));
    }

    /// Admit `value` at `priority`, returning any explicitly replaced prior
    /// resident separately from capacity-evicted entries while preserving
    /// protection on replacement and promoting recently evicted ghost keys.
    pub(crate) fn replace_insert(
        &mut self,
        key: InternalCacheKey,
        value: T,
        bytes: usize,
        priority: u8,
        capacity: usize,
    ) -> (Option<T>, Vec<T>) {
        let mut was_protected = false;
        let replaced = self.remove_resident(&key).map(|old| {
            was_protected = old.protected;
            old.value
        });
        let was_ghost = self.ghosts.remove(&key).is_some();
        if bytes > capacity {
            self.rebalance_all_protected(capacity, None);
            return (replaced, vec![value]);
        }

        let protected = was_protected || was_ghost;
        self.sequence += 1;
        let stamp = self.sequence;
        self.entries.insert(
            key,
            Entry {
                priority,
                protected,
                stamp,
                bytes,
                value,
            },
        );
        self.order.insert((priority, protected, stamp), key);
        let delta = bytes as u128;
        self.bytes += delta;
        *self.priority_bytes.entry(priority).or_insert(0) += delta;
        if protected {
            *self.protected_bytes.entry(priority).or_insert(0) += delta;
        }

        // Enforce the 80% Protected cap on every admission, including
        // admissions without eviction pressure (after prior `get()` promotions
        // or higher-priority budget growth).
        self.rebalance_all_protected(capacity, Some((priority, key)));

        let mut dropped = Vec::new();
        while self.bytes > capacity as u128 {
            let Some(&(victim_p, _, _)) = self.order.first_key_value().map(|(k, _)| k) else {
                break;
            };
            let exempt = (victim_p == priority).then_some(key);
            self.rebalance_protected(victim_p, capacity, exempt);
            let Some(&victim_key) = self.order.first_key_value().map(|(_, k)| k) else {
                break;
            };
            if let Some(victim) = self.remove_resident(&victim_key) {
                dropped.push(victim.value);
                if victim_key != key {
                    self.record_ghost(victim_key);
                } else {
                    // Self-eviction escape: if the candidate fits individually
                    // within its own priority level's available budget and was
                    // blocked only by same-priority Protected incumbents,
                    // record a ghost so a repeated admission promotes to
                    // Protected and can displace stale incumbents. Higher-
                    // priority rejections (`bytes > avail`) do not pollute ghosts.
                    let avail = self.available_for_priority(priority, capacity);
                    if delta <= avail {
                        self.record_ghost(key);
                    }
                }
            }
        }
        (replaced, dropped)
    }

    pub fn insert(
        &mut self,
        key: InternalCacheKey,
        value: T,
        bytes: usize,
        priority: u8,
        capacity: usize,
    ) -> Vec<T> {
        let (replaced, dropped) = self.replace_insert(key, value, bytes, priority, capacity);
        if let Some(old) = replaced {
            let mut all = Vec::with_capacity(1 + dropped.len());
            all.push(old);
            all.extend(dropped);
            return all;
        }
        dropped
    }

    /// Evict lowest-priority entries first; within a priority level, evict
    /// Probation (unaccessed) entries oldest-first before Protected (repeatedly
    /// accessed) entries, rebalancing Protected entries to at most 80% of
    /// available budget before selecting victims, until the tier fits within
    /// `capacity` bytes.
    ///
    /// Entries are returned rather than dropped so a caller holding this
    /// structure behind a lock can release them after unlocking.
    pub fn set_capacity(&mut self, capacity: usize) -> Vec<T> {
        let mut dropped = Vec::new();
        while self.bytes > capacity as u128 {
            let Some(&(victim_p, _, _)) = self.order.first_key_value().map(|(k, _)| k) else {
                break;
            };
            self.rebalance_protected(victim_p, capacity, None);
            let Some(&victim_key) = self.order.first_key_value().map(|(_, k)| k) else {
                break;
            };
            if let Some(victim) = self.remove_resident(&victim_key) {
                dropped.push(victim.value);
                self.record_ghost(victim_key);
            }
        }
        self.rebalance_all_protected(capacity, None);
        dropped
    }

    pub fn clear(&mut self) -> Vec<T> {
        self.order.clear();
        self.priority_bytes.clear();
        self.protected_bytes.clear();
        self.ghosts.clear();
        self.ghost_order.clear();
        self.bytes = 0;
        self.entries.drain().map(|(_, entry)| entry.value).collect()
    }

    pub fn snapshot(&self) -> Vec<(InternalCacheKey, usize, T)> {
        self.entries
            .iter()
            .map(|(key, entry)| (*key, entry.bytes, entry.value.clone()))
            .collect()
    }

    pub fn stats(&self) -> [(usize, usize); 3] {
        let mut stats = [(0, 0); 3];
        for entry in self.entries.values() {
            if (1..=3).contains(&entry.priority) {
                let s = &mut stats[(3 - entry.priority) as usize];
                s.0 += 1;
                s.1 += entry.bytes;
            }
        }
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key_u64(id: u64) -> InternalCacheKey {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&id.to_le_bytes());
        InternalCacheKey::from_bytes(bytes)
    }

    #[test]
    fn eviction_preserves_plane_priority_and_budget() {
        let mut cache = PriorityEntries::default();
        let sign = InternalCacheKey::from_bytes([1; 16]);
        let high = InternalCacheKey::from_bytes([2; 16]);
        let low = InternalCacheKey::from_bytes([3; 16]);
        cache.insert(low, 1, 30, 1, 100);
        cache.insert(high, 2, 50, 2, 100);
        assert_eq!(cache.insert(sign, 3, 40, 3, 100), vec![1]);
        assert_eq!(cache.get(&sign), Some(3));
        assert_eq!(cache.get(&high), Some(2));
        assert_eq!(cache.get(&low), None);
        assert_eq!(cache.insert(low, 4, 30, 1, 100), vec![4]);
        assert_eq!(cache.bytes(), 90);
        assert_eq!(cache.stats(), [(1, 40), (1, 50), (0, 0)]);
        assert_eq!(
            cache.insert(InternalCacheKey::from_bytes([4; 16]), 5, 60, 3, 100),
            vec![2]
        );
        assert_eq!(cache.bytes(), 100);
    }

    #[test]
    fn contains_reports_self_evicted_admissions() {
        let (sign, low) = (
            InternalCacheKey::from_bytes([1; 16]),
            InternalCacheKey::from_bytes([3; 16]),
        );
        let mut cache = PriorityEntries::default();
        cache.insert(sign, 1, 80, 3, 100);
        assert!(cache.contains(&sign));
        // The low plane is the minimum of the strict order, so its own
        // admission evicts it and the sign plane stays resident.
        assert_eq!(cache.insert(low, 2, 40, 1, 100), vec![2]);
        assert!(!cache.contains(&low));
        assert!(cache.contains(&sign));
    }

    #[test]
    fn set_capacity_evicts_oldest_entries_within_new_budget() {
        let keys = [1u8, 2, 3].map(|id| InternalCacheKey::from_bytes([id; 16]));
        let mut cache = PriorityEntries::default();
        for (id, key) in keys.iter().enumerate() {
            cache.insert(*key, id, 40, 1, 160);
        }
        assert_eq!(cache.bytes(), 120);

        // Shrinking keeps the newest entries that fit and reports the rest.
        assert_eq!(cache.set_capacity(80), vec![0]);
        assert_eq!(cache.bytes(), 80);
        assert!(!cache.contains(&keys[0]));
        assert!(cache.contains(&keys[1]) && cache.contains(&keys[2]));

        // Growing, or shrinking within the current usage, evicts nothing.
        assert!(cache.set_capacity(1 << 20).is_empty());
        assert!(cache.set_capacity(80).is_empty());
        assert_eq!(cache.bytes(), 80);
    }

    #[test]
    fn peek_does_not_refresh_recency() {
        let (a, b, c) = (
            InternalCacheKey::from_bytes([1; 16]),
            InternalCacheKey::from_bytes([2; 16]),
            InternalCacheKey::from_bytes([3; 16]),
        );
        let mut peeked = PriorityEntries::default();
        peeked.insert(a, 1, 40, 1, 100);
        peeked.insert(b, 2, 40, 1, 100);
        assert_eq!(peeked.peek(&a), Some(&1));
        assert!(peeked.contains(&a));
        assert_eq!(peeked.insert(c, 3, 40, 1, 100), vec![1]);
        assert!(!peeked.contains(&a) && peeked.peek(&a).is_none());
        assert!(peeked.contains(&b) && peeked.contains(&c));

        // A real access protects the same entry, so the test observes recency.
        let mut touched = PriorityEntries::default();
        touched.insert(a, 1, 40, 1, 100);
        touched.insert(b, 2, 40, 1, 100);
        assert_eq!(touched.get(&a), Some(1));
        assert_eq!(touched.insert(c, 3, 40, 1, 100), vec![2]);
        assert!(touched.contains(&a));
    }

    #[test]
    fn protected_entries_survive_one_shot_scan() {
        let mut cache = PriorityEntries::default();
        let cap = 1000;
        // Pin a structural entry at priority 4 (400 B), leaving 600 B for priority 3
        // (protected cap = 480 B, probation ring = 120 B).
        let structural = key_u64(1);
        cache.insert(structural, 1u64, 400, 4, cap);

        let hot_keys: Vec<_> = (10..14).map(key_u64).collect();
        for (i, &k) in hot_keys.iter().enumerate() {
            cache.insert(k, 100 + i as u64, 50, 3, cap);
            assert!(cache.get(&k).is_some());
        }
        // Stream 4x capacity of one-shot 100 B scan entries at priority 3.
        for id in 1000..1040 {
            cache.insert(key_u64(id), id, 100, 3, cap);
            assert!(cache.bytes() <= cap);
        }
        assert!(cache.contains(&structural));
        for &k in &hot_keys {
            assert!(cache.contains(&k), "hot key must survive one-shot scan");
        }
    }

    #[test]
    fn ghost_hit_promotes_evicted_probation_entry_to_protected() {
        let mut cache = PriorityEntries::default();
        let cap = 500;
        let pq = key_u64(1);
        // Insert PQ entry without touching it (`get`), then evict via scan burst.
        cache.insert(pq, 1u64, 100, 3, cap);
        for id in 100..106 {
            cache.insert(key_u64(id), id, 100, 3, cap);
        }
        assert!(!cache.contains(&pq));
        assert!(cache.ghosts.contains_key(&pq));

        // Reload PQ entry without any intervening `get()`: ghost hit promotes directly to Protected.
        cache.insert(pq, 2u64, 100, 3, cap);
        assert!(cache.entries.get(&pq).unwrap().protected);
        assert!(!cache.ghosts.contains_key(&pq));

        // Stream another 4x scan burst: promoted PQ entry now survives.
        for id in 200..220 {
            cache.insert(key_u64(id), id, 100, 3, cap);
        }
        assert_eq!(cache.peek(&pq), Some(&2u64));
    }

    #[test]
    fn fitting_same_priority_newcomer_escapes_self_eviction_on_second_admission() {
        let mut cache = PriorityEntries::default();
        let cap = 100;
        let incumbent = key_u64(1);
        let newcomer = key_u64(2);
        cache.insert(incumbent, 1u64, 60, 3, cap);
        assert_eq!(cache.get(&incumbent), Some(1));

        // First admission: one-shot newcomer self-evicts, protecting incumbent,
        // and records a ghost because 60 <= available(3) = 100.
        assert_eq!(cache.insert(newcomer, 2u64, 60, 3, cap), vec![2]);
        assert!(cache.contains(&incumbent));
        assert!(!cache.contains(&newcomer));
        assert!(cache.ghosts.contains_key(&newcomer));

        // Second admission: ghost hit promotes newcomer to Protected, demotes
        // older incumbent, and evicts incumbent.
        assert_eq!(cache.insert(newcomer, 3u64, 60, 3, cap), vec![1]);
        assert!(cache.contains(&newcomer));
        assert!(!cache.contains(&incumbent));
        assert_eq!(cache.bytes(), 60);
    }

    #[test]
    fn protected_cap_rebalances_without_eviction_pressure_and_on_shrink() {
        let mut cache = PriorityEntries::default();
        let cap = 100;
        let (a, b, c) = (key_u64(1), key_u64(2), key_u64(3));
        cache.insert(a, 1u64, 45, 3, cap);
        cache.insert(b, 2u64, 45, 3, cap);
        // Both promoted via `get()` -> transient protected_bytes = 90 > 80.
        assert_eq!(cache.get(&a), Some(1));
        assert_eq!(cache.get(&b), Some(2));
        assert_eq!(cache.protected_bytes.get(&3).copied(), Some(90));

        // Non-evicting admission (total 95 <= 100) still rebalances Protected <= 80.
        assert!(cache.insert(c, 3u64, 5, 3, cap).is_empty());
        assert_eq!(cache.bytes(), 95);
        assert_eq!(cache.protected_bytes.get(&3).copied(), Some(45));
        assert!(!cache.entries.get(&a).unwrap().protected);
        assert!(cache.entries.get(&b).unwrap().protected);

        // Higher-priority admission shrinks available budget for priority 3
        // (available = 40, protected_cap = 32), demoting `b` before evicting.
        let structural = key_u64(99);
        let evicted = cache.insert(structural, 99u64, 60, 4, cap);
        assert!(!evicted.is_empty());
        assert!(cache.contains(&structural));
        assert!(cache.bytes() <= cap);
        assert!(cache.protected_bytes.get(&3).copied().unwrap_or(0) <= 32);

        // Zero-capacity drain removes both Protected entries and 1-byte aliases.
        let alias = key_u64(100);
        cache.insert(alias, 100u64, 1, 4, cap);
        assert!(cache.get(&structural).is_some());
        let drained = cache.set_capacity(0);
        assert!(!drained.is_empty());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.bytes(), 0);
    }

    #[test]
    fn replace_insert_preserves_protection_and_separates_replaced_value() {
        let mut cache = PriorityEntries::default();
        let k = key_u64(1);
        assert_eq!(cache.replace_insert(k, 10u64, 40, 3, 100), (None, vec![]));
        assert_eq!(cache.get(&k), Some(10));
        assert!(cache.entries.get(&k).unwrap().protected);

        let (replaced, dropped) = cache.replace_insert(k, 20u64, 40, 3, 100);
        assert_eq!(replaced, Some(10));
        assert!(dropped.is_empty());
        assert!(cache.entries.get(&k).unwrap().protected);
        assert_eq!(cache.peek(&k), Some(&20));
    }

    #[test]
    fn ghost_list_is_bounded_compacted_before_overflow_and_cleared() {
        let mut cache = PriorityEntries::default();
        // Repeatedly evict and explicitly remove keys to generate heavy
        // tombstone churn well past 2 * MAX_GHOST_KEYS.
        let total = (MAX_GHOST_KEYS as u64) * 3 + 128;
        for id in 0..total {
            let k = key_u64(id);
            cache.insert(k, id, 10, 3, 10);
            // Remove the just-evicted ghost key on even iterations to leave a
            // tombstone in `ghost_order` and force compaction at 2 * MAX_GHOST_KEYS - 1.
            if id >= 2 && id % 2 == 0 {
                cache.remove(&key_u64(id - 1));
            }
            assert!(cache.ghosts.len() <= MAX_GHOST_KEYS);
            assert!(cache.ghost_order.len() <= MAX_GHOST_KEYS * 2);
            assert!(
                cache.ghost_order.capacity() <= MAX_GHOST_KEYS * 2,
                "ghost_order capacity doubled past 2 * MAX_GHOST_KEYS: {}",
                cache.ghost_order.capacity()
            );
        }

        // Explicit `remove` clears ghost entry so reload does not get stale promotion.
        let target = key_u64(total + 1);
        cache.insert(target, 1, 10, 3, 10);
        cache.insert(key_u64(total + 2), 2, 10, 3, 10);
        assert!(cache.ghosts.contains_key(&target));
        assert_eq!(cache.remove(&target), None);
        assert!(!cache.ghosts.contains_key(&target));

        // `clear()` resets both residents and ghosts.
        cache.clear();
        assert!(cache.is_empty());
        assert!(cache.ghosts.is_empty());
        assert!(cache.ghost_order.is_empty());
    }

    #[test]
    fn oversized_and_higher_priority_rejected_admissions_do_not_pollute_ghosts() {
        let mut cache = PriorityEntries::default();
        let sign = key_u64(1);
        let low = key_u64(2);
        let huge = key_u64(3);
        cache.insert(sign, 1u64, 80, 3, 100);

        // Blocked by higher-priority `sign` (40 > available(1) = 20): no ghost.
        assert_eq!(cache.insert(low, 2u64, 40, 1, 100), vec![2]);
        assert!(!cache.ghosts.contains_key(&low));

        // Oversized (> capacity): no ghost.
        assert_eq!(cache.insert(huge, 3u64, 150, 3, 100), vec![3]);
        assert!(!cache.ghosts.contains_key(&huge));
    }
}
