// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reservations for materialized inputs and scoring in a native FTS query.
//! Scratch charges follow capacity. Clearing a reusable buffer leaves its
//! allocation charged, and refilling that capacity needs no new reservation.

use std::collections::{BinaryHeap, HashMap};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, Weak};

use arrow_array::Array;
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use lance_io::scheduler::PayloadReadBudget;

/// Accounting shared by the physical segments of one native FTS search.
#[doc(hidden)]
pub struct FtsSearchMemory {
    consumer: MemoryReservation,
    pool: Arc<dyn MemoryPool>,
    // Shared by every physical segment, even when the segments run in
    // separate execution streams. No partition peak is known before loading.
    partition: Arc<tokio::sync::Mutex<()>>,
    backing: Mutex<HashMap<usize, Weak<MemoryReservation>>>,
    cpu_step_hook: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl std::fmt::Debug for FtsSearchMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FtsSearchMemory")
            .field("consumer", &self.consumer)
            .field("pool", &self.pool)
            .field("partition", &self.partition)
            .field("backing", &self.backing)
            .field("has_cpu_step_hook", &self.cpu_step_hook.is_some())
            .finish()
    }
}

impl PayloadReadBudget for FtsSearchMemory {
    fn reserve(&self, bytes: u64) -> Result<Box<dyn Send + Sync>> {
        let bytes = usize::try_from(bytes)
            .map_err(|_| Error::invalid_input("FTS read allocation exceeds usize::MAX"))?;
        let reservation = self.reservation();
        reserve_bytes(Some(&reservation), bytes)?;
        Ok(Box::new(reservation))
    }
}

impl FtsSearchMemory {
    /// Whether `error` is a memory-pool reservation refusal from [`FtsSearchMemory`].
    #[doc(hidden)]
    pub fn is_budget_error(error: &Error) -> bool {
        matches!(
            error.find_root(),
            Error::External { source }
                if matches!(
                    source.downcast_ref::<datafusion_common::DataFusionError>(),
                    Some(datafusion_common::DataFusionError::ResourcesExhausted(_))
                )
        )
    }

    /// Use the task's pool for query-owned allocations when it can refuse reservations.
    pub fn for_pool(pool: &Arc<dyn MemoryPool>) -> Option<Arc<Self>> {
        Self::new_with_hook(pool, None)
    }

    /// Construct a bounded search memory with a deterministic per-instance hook
    /// invoked inside CPU residual document work (for in-flight cancellation tests).
    #[doc(hidden)]
    pub fn for_pool_with_cpu_hook(
        pool: &Arc<dyn MemoryPool>,
        hook: Arc<dyn Fn() + Send + Sync>,
    ) -> Option<Arc<Self>> {
        Self::new_with_hook(pool, Some(hook))
    }

    fn new_with_hook(
        pool: &Arc<dyn MemoryPool>,
        cpu_step_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Option<Arc<Self>> {
        if matches!(pool.memory_limit(), MemoryLimit::Infinite) {
            return None;
        }
        Some(Arc::new(Self {
            consumer: MemoryConsumer::new("FTS search").register(pool),
            pool: pool.clone(),
            partition: Arc::default(),
            backing: Mutex::default(),
            cpu_step_hook,
        }))
    }

    pub(crate) fn run_cpu_step_hook(&self) {
        if let Some(hook) = &self.cpu_step_hook {
            hook();
        }
    }

    /// A reservation owned by one scoring stage or result allocation.
    pub fn reservation(&self) -> MemoryReservation {
        self.consumer.new_empty()
    }

    pub(super) fn pool(&self) -> &Arc<dyn MemoryPool> {
        &self.pool
    }

    pub(crate) fn budget_identity(
        self: &Arc<Self>,
    ) -> crate::scalar::lance_format::AdmittedBudgetIdentity {
        let budget: Arc<dyn PayloadReadBudget> = self.clone();
        crate::scalar::lance_format::AdmittedBudgetIdentity::from_arc(&budget)
    }

    pub(super) fn matches_budget(
        &self,
        budget: &dyn PayloadReadBudget,
        pool: &Arc<dyn MemoryPool>,
    ) -> bool {
        self.matches_budget_only(budget) && Arc::ptr_eq(&self.pool, pool)
    }

    pub(super) fn matches_budget_only(&self, budget: &dyn PayloadReadBudget) -> bool {
        std::ptr::addr_eq(self as &dyn PayloadReadBudget, budget)
    }

    /// Pin the decoded backing of a cached value for the lifetime of a query reader.
    /// Concurrent readers in this query share its reservation. The cache owns
    /// its separate resident entry, which may be evicted while a reader is live.
    pub fn pin_cached_metadata<T: DeepSizeOf>(
        &self,
        value: &Arc<T>,
    ) -> Result<Arc<MemoryReservation>> {
        let address = Arc::as_ptr(value) as usize;
        let mut backing = self
            .backing
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(pin) = backing.get(&address).and_then(Weak::upgrade) {
            return Ok(pin);
        }
        if backing.len() == backing.capacity() {
            backing.retain(|_, reservation| reservation.strong_count() != 0);
        }
        let pin = Arc::new(self.reservation());
        reserve_bytes(Some(pin.as_ref()), value.as_ref().deep_size_of())?;
        backing.insert(address, Arc::downgrade(&pin));
        Ok(pin)
    }

    pub(super) async fn admit_partition(&self) -> tokio::sync::OwnedMutexGuard<()> {
        self.partition.clone().lock_owned().await
    }

    pub(super) fn pin_lengths(
        &self,
        allocations: PostingAllocations,
    ) -> Result<Vec<Arc<MemoryReservation>>> {
        let mut pins = self.pin_allocations(&[allocations], |pending, bytes| {
            reserve_bytes(Some(pending), bytes)
        })?;
        Ok(pins.pop().unwrap_or_default())
    }

    // The entire leaf is admitted together. The weak registrations allow
    // another partition to reuse a charge without keeping any of its data alive.
    pub(super) fn pin_postings(
        &self,
        postings: &[PostingAllocations],
        strict: bool,
    ) -> Result<Vec<Vec<Arc<MemoryReservation>>>> {
        self.pin_allocations(postings, |pending, bytes| {
            if strict {
                return reserve_bytes(Some(pending), bytes);
            }
            // The partition holds the search's only permit. Its match or phrase
            // cursors advance together, so none can release to admit another.
            if bytes != 0 && pending.try_grow(bytes).is_err() {
                pending.grow(bytes);
            }
            Ok(())
        })
    }

    fn pin_allocations(
        &self,
        postings: &[PostingAllocations],
        reserve: impl FnOnce(&MemoryReservation, usize) -> Result<()>,
    ) -> Result<Vec<Vec<Arc<MemoryReservation>>>> {
        let mut backing = self
            .backing
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        backing.retain(|_, reservation| reservation.strong_count() != 0);
        let mut admitted = HashMap::new();
        let mut new = HashMap::new();
        for posting in postings {
            for (&address, &bytes) in &posting.0 {
                if let Some(existing) = backing.get(&address).and_then(Weak::upgrade) {
                    admitted.entry(address).or_insert(existing);
                } else if !admitted.contains_key(&address) {
                    let size = new.entry(address).or_insert(0usize);
                    *size = (*size).max(bytes);
                }
            }
        }
        let pending = self.reservation();
        reserve(
            &pending,
            new.values()
                .fold(0usize, |sum, size| sum.saturating_add(*size)),
        )?;
        for (address, bytes) in new {
            if admitted.contains_key(&address) {
                continue;
            }
            let pin = Arc::new(pending.split(bytes));
            backing.insert(address, Arc::downgrade(&pin));
            admitted.insert(address, pin);
        }
        Ok(postings
            .iter()
            .map(|posting| {
                posting
                    .0
                    .keys()
                    .map(|address| admitted[address].clone())
                    .collect()
            })
            .collect())
    }
}

/// The serialized allocation exposed by a cache entry reader. Arrow IPC
/// buffers and raw value slices can both keep this entire range alive.
#[derive(Clone, Copy, Debug)]
pub(super) struct CacheBacking {
    start: usize,
    // An empty range owns no buffers. Its zero length lets Option fit inline
    // without a separate tag in every packed posting group.
    len: NonZeroUsize,
    retained: usize,
}

impl CacheBacking {
    pub(super) fn from_entry((entry, retained): (&bytes::Bytes, usize)) -> Option<Self> {
        Some(Self {
            start: entry.as_ptr() as usize,
            len: NonZeroUsize::new(entry.len())?,
            retained,
        })
    }

    fn owns(self, address: usize) -> bool {
        address >= self.start && address - self.start < self.len.get()
    }
}

#[derive(Default)]
pub(super) struct PostingAllocations(HashMap<usize, usize>);

impl PostingAllocations {
    pub(super) fn bytes(&self) -> usize {
        self.0.values().copied().fold(0, usize::saturating_add)
    }

    pub(super) fn add(&mut self, address: usize, bytes: usize) {
        if bytes > 0 {
            let size = self.0.entry(address).or_default();
            *size = (*size).max(bytes);
        }
    }

    pub(super) fn add_buffer(&mut self, address: usize, bytes: usize, cache: Option<CacheBacking>) {
        match cache.filter(|cache| cache.owns(address)) {
            Some(cache) => self.add(cache.start, cache.retained),
            None => self.add(address, bytes),
        }
    }

    pub(super) fn add_array(&mut self, array: &dyn Array, cache: Option<CacheBacking>) {
        fn add_data(
            allocations: &mut PostingAllocations,
            data: &arrow::array::ArrayData,
            cache: Option<CacheBacking>,
        ) {
            let nulls = data.nulls().map(|nulls| nulls.inner().inner());
            for buffer in data.buffers().iter().chain(nulls) {
                allocations.add_buffer(
                    buffer.data_ptr().as_ptr() as usize,
                    buffer.capacity(),
                    cache,
                );
            }
            for children in data.child_data() {
                add_data(allocations, children, cache);
            }
        }
        add_data(self, &array.to_data(), cache);
    }
}

/// A scored vector and the reservation for its backing allocation.
#[derive(Debug)]
#[doc(hidden)]
pub struct FtsSearchResults<T> {
    pub rows: Vec<T>,
    memory: FtsSearchResultMemory,
}

/// Charges retained by a result while its vector is consumed.
#[derive(Debug)]
#[doc(hidden)]
pub struct FtsSearchResultMemory {
    reservation: Option<MemoryReservation>,
    transferred: Vec<MemoryReservation>,
}

impl FtsSearchResultMemory {
    /// The charge for the vector and any allocations first attached to it.
    pub fn reservation(&self) -> Option<&MemoryReservation> {
        self.reservation.as_ref()
    }

    pub(super) fn pop_transferred(&mut self) -> Option<MemoryReservation> {
        self.transferred.pop()
    }
}

impl<T> FtsSearchResults<T> {
    pub(super) fn new(memory: Option<&FtsSearchMemory>) -> Self {
        Self::from_reserved(Vec::new(), memory.map(FtsSearchMemory::reservation))
    }

    /// Wrap output from a search that did not use the task pool.
    pub fn unaccounted(rows: Vec<T>) -> Self {
        Self::from_reserved(rows, None)
    }

    /// Keep the reservation while consuming the vector into the next stage.
    pub fn into_parts(self) -> (Vec<T>, FtsSearchResultMemory) {
        (self.rows, self.memory)
    }

    pub(super) fn from_parts(rows: Vec<T>, memory: FtsSearchResultMemory) -> Self {
        Self { rows, memory }
    }

    /// Attach the reservation for an allocation transferred from an earlier stage.
    pub fn from_reserved(rows: Vec<T>, reservation: Option<MemoryReservation>) -> Self {
        Self::from_parts(
            rows,
            FtsSearchResultMemory {
                reservation,
                transferred: Vec::new(),
            },
        )
    }

    /// Collect fixed-size output while the input's owner is still live.
    pub fn collect(
        rows: impl ExactSizeIterator<Item = T>,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<Self> {
        if memory.is_none() {
            return Ok(Self::unaccounted(rows.collect()));
        }
        let mut output = Self::with_capacity(rows.len(), memory)?;
        output.rows.extend(rows);
        Ok(output)
    }
}

impl<T> std::ops::Deref for FtsSearchResults<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.rows
    }
}

impl<T> FtsSearchResults<T> {
    /// Allocate a result vector under the search's budget.
    pub fn with_capacity(capacity: usize, memory: Option<&FtsSearchMemory>) -> Result<Self> {
        let reservation = memory.map(FtsSearchMemory::reservation);
        reserve_bytes(
            reservation.as_ref(),
            capacity.saturating_mul(size_of::<T>()),
        )?;
        let rows = Vec::with_capacity(capacity);
        resize_reservation(
            reservation.as_ref(),
            rows.capacity().saturating_mul(size_of::<T>()),
        )?;
        Ok(Self::from_reserved(rows, reservation))
    }

    pub(super) fn append(&mut self, other: Self) -> Result<()> {
        reserve_vec(
            &mut self.rows,
            other.len(),
            self.memory.reservation.as_ref(),
        )?;
        let (rows, mut memory) = other.into_parts();
        reserve_vec(
            &mut self.memory.transferred,
            memory.transferred.len(),
            self.memory.reservation.as_ref(),
        )?;
        self.memory.transferred.append(&mut memory.transferred);
        self.rows.extend(rows);
        Ok(())
    }

    /// Transfer the existing reservation of a row's backing allocation.
    pub fn retain_allocation(&mut self, reservation: MemoryReservation) -> Result<()> {
        reserve_vec(
            &mut self.memory.transferred,
            1,
            self.memory.reservation.as_ref(),
        )?;
        self.memory.transferred.push(reservation);
        Ok(())
    }

    /// Grow only as hits are produced, including for searches without a limit.
    pub fn push(&mut self, row: T) -> Result<()> {
        reserve_vec(&mut self.rows, 1, self.memory.reservation.as_ref())?;
        self.rows.push(row);
        Ok(())
    }
}

/// Reserve bytes for a buffer owned by the current scoring or output stage.
#[doc(hidden)]
pub fn reserve_bytes(reservation: Option<&MemoryReservation>, bytes: usize) -> Result<()> {
    if let Some(reservation) = reservation
        && bytes != 0
    {
        reservation
            .try_grow(bytes)
            .map_err(|error| Error::External {
                source: Box::new(error),
            })?;
    }
    Ok(())
}

pub(super) fn resize_reservation(
    reservation: Option<&MemoryReservation>,
    bytes: usize,
) -> Result<()> {
    if let Some(reservation) = reservation {
        reservation
            .try_resize(bytes)
            .map_err(|error| Error::External {
                source: Box::new(error),
            })?;
    }
    Ok(())
}

/// Next retained buffer capacity used by bounded `reserve_vec` / `reserve_heap`
/// growth and sidecar preflight capacity prediction (single source of truth).
#[inline]
pub(super) fn next_reserved_capacity(len: usize, capacity: usize, additional: usize) -> usize {
    if additional == 0 {
        return capacity;
    }
    let required = len.saturating_add(additional);
    if required <= capacity {
        capacity
    } else {
        required.max(capacity.saturating_mul(2)).max(4)
    }
}

// Reserve capacity before allocation when a bounded search grows its buffers.
// Keep the allocation policy of Vec and BinaryHeap for unbounded searches.
macro_rules! reserve_capacity {
    ($items:expr, $additional:expr, $reservation:expr, $element:ty) => {
        if let Some(reservation) = $reservation {
            let len = $items.len();
            let capacity = $items.capacity();
            let next = $crate::scalar::inverted::search_memory::next_reserved_capacity(
                len,
                capacity,
                $additional,
            );
            if next > capacity {
                reserve_bytes(
                    Some(reservation),
                    (next - capacity).saturating_mul(size_of::<$element>()),
                )?;
                $items.reserve_exact(next - len);
                reserve_bytes(
                    Some(reservation),
                    ($items.capacity() - next).saturating_mul(size_of::<$element>()),
                )?;
            }
        }
    };
}

/// Ensure capacity for additional elements and charge the retained allocation.
#[doc(hidden)]
pub fn reserve_vec<T>(
    vec: &mut Vec<T>,
    additional: usize,
    reservation: Option<&MemoryReservation>,
) -> Result<()> {
    reserve_capacity!(vec, additional, reservation, T);
    Ok(())
}

/// Release bytes from a stage reservation, skipping zero-byte shrinks because
/// DataFusion's `MemoryReservation::shrink(0)` still calls `pool.shrink()`.
#[inline]
pub(super) fn shrink_bytes(reservation: Option<&MemoryReservation>, bytes: usize) {
    if let Some(reservation) = reservation
        && bytes != 0
    {
        reservation.shrink(bytes);
    }
}

/// Release bytes from a stage reservation, clamped to its current size and
/// skipping zero-byte shrinks.
#[inline]
pub(super) fn shrink_bytes_clamped(reservation: Option<&MemoryReservation>, bytes: usize) {
    if let Some(reservation) = reservation
        && bytes != 0
    {
        let actual = bytes.min(reservation.size());
        if actual != 0 {
            reservation.shrink(actual);
        }
    }
}

/// Heap-allocated bytes currently retained by a [`smallvec::SmallVec`].
///
/// Checks `spilled()` rather than `len()` so a spilled buffer that was cleared
/// and refilled with inline-count items still reports its retained heap bytes.
#[inline]
pub(super) fn smallvec_heap_bytes<A: smallvec::Array>(items: &smallvec::SmallVec<A>) -> usize {
    if items.spilled() {
        items.capacity().saturating_mul(size_of::<A::Item>())
    } else {
        0
    }
}

/// Next retained buffer capacity used by `reserve_smallvec` and frequency-slot
/// capacity prediction (single source of truth).
#[inline]
pub(super) fn next_smallvec_capacity(len: usize, capacity: usize, additional: usize) -> usize {
    let required = len.saturating_add(additional);
    if required <= capacity {
        capacity
    } else {
        required.max(capacity.saturating_mul(2))
    }
}

pub(super) fn reserve_smallvec<A: smallvec::Array>(
    items: &mut smallvec::SmallVec<A>,
    additional: usize,
    reservation: Option<&MemoryReservation>,
) -> Result<()> {
    if let Some(reservation) = reservation {
        let len = items.len();
        let capacity = items.capacity();
        let next = next_smallvec_capacity(len, capacity, additional);
        if next > capacity {
            let retained = if items.spilled() { capacity } else { 0 };
            reserve_bytes(
                Some(reservation),
                (next - retained).saturating_mul(size_of::<A::Item>()),
            )?;
            items.reserve_exact(next - len);
            if items.capacity() > next {
                reserve_bytes(
                    Some(reservation),
                    (items.capacity() - next).saturating_mul(size_of::<A::Item>()),
                )?;
            }
        }
    }
    Ok(())
}

/// Ensure there is space for a new competitive hit in a charged heap.
#[doc(hidden)]
pub fn reserve_heap<T: Ord>(
    heap: &mut BinaryHeap<T>,
    reservation: Option<&MemoryReservation>,
) -> Result<()> {
    reserve_capacity!(heap, 1, reservation, T);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_execution::memory_pool::GreedyMemoryPool;

    #[tokio::test]
    async fn posting_admission_overdraws_only_the_active_leaf() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        let allocation = |address| {
            let mut allocation = PostingAllocations::default();
            allocation.add(address, 4);
            allocation
        };
        let permit = memory.admit_partition().await;
        let strict = memory.pin_postings(&[allocation(1), allocation(2)], true);
        assert!(matches!(strict, Err(Error::External { .. })));
        assert_eq!(pool.reserved(), 0);
        let pins = memory
            .pin_postings(&[allocation(1), allocation(2)], false)
            .unwrap();
        assert_eq!(pool.reserved(), 8);
        let error = memory.pin_lengths(allocation(3)).unwrap_err();
        assert!(
            matches!(error, Error::External { source } if source.to_string().contains("FTS search"))
        );
        drop(pins);
        assert_eq!(pool.reserved(), 0);
        drop(permit);
    }
}
