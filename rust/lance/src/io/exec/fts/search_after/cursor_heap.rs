// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use datafusion::execution::memory_pool::MemoryReservation;
use lance_core::Result;
use lance_index::scalar::inverted::query::{FtsSearchAfter, normalize_fts_score};
use lance_index::scalar::inverted::{FtsSearchMemory, FtsSearchResults, reserve_heap};

/// Winners from the indexed segments or both arms of a direct cursor page.
pub struct FtsCursorHeap {
    hits: BinaryHeap<CursorHit>,
    reservation: Option<MemoryReservation>,
    limit: usize,
    after: Option<FtsSearchAfter>,
}

impl FtsCursorHeap {
    pub fn new(
        limit: usize,
        after: Option<FtsSearchAfter>,
        memory: Option<&FtsSearchMemory>,
    ) -> Self {
        let reservation = memory.map(FtsSearchMemory::reservation);
        let capacity = if reservation.is_some() {
            0
        } else {
            limit.min(4096)
        };
        Self {
            hits: BinaryHeap::with_capacity(capacity),
            reservation,
            limit,
            after,
        }
    }

    pub fn push(&mut self, row_addr: u64, score: f32) -> Result<()> {
        let score = normalize_fts_score(score);
        if self
            .after
            .is_some_and(|after| !after.accepts(score, row_addr))
        {
            return Ok(());
        }
        let hit = CursorHit((row_addr, score));
        if self.hits.len() < self.limit {
            reserve_heap(&mut self.hits, self.reservation.as_ref())?;
            self.hits.push(hit);
        } else if self.hits.peek().is_some_and(|worst| hit < *worst) {
            self.hits.pop();
            self.hits.push(hit);
        }
        Ok(())
    }

    pub fn merge(&mut self, hits: FtsSearchResults<(u64, f32)>) -> Result<()> {
        let (hits, _input_memory) = hits.into_parts();
        for (row_addr, score) in hits {
            self.push(row_addr, score)?;
        }
        Ok(())
    }

    pub fn finish(self) -> FtsSearchResults<(u64, f32)> {
        let mut hits = self.hits.into_vec();
        hits.sort_unstable();
        let (data, len, capacity) = hits.into_raw_parts();
        // SAFETY: CursorHit is transparent over (u64, f32), with identical
        // validity and no custom Drop. The vector keeps the same allocation
        // and capacity under its existing reservation.
        let rows = unsafe { Vec::from_raw_parts(data.cast::<(u64, f32)>(), len, capacity) };
        FtsSearchResults::from_reserved(rows, self.reservation)
    }
}

/// The heap root is the worst hit. Ascending sort emits the canonical order.
#[repr(transparent)]
struct CursorHit((u64, f32));

impl PartialEq for CursorHit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for CursorHit {}

impl PartialOrd for CursorHit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CursorHit {
    fn cmp(&self, other: &Self) -> Ordering {
        let (row_addr, score) = self.0;
        let (other_addr, other_score) = other.0;
        other_score
            .total_cmp(&score)
            .then_with(|| row_addr.cmp(&other_addr))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::error::DataFusionError;
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    use super::*;

    #[test]
    fn cursor_heap_transfers_backing_to_output() {
        let heap_bytes = 4 * size_of::<CursorHit>();
        let input_bytes = 3 * size_of::<(u64, f32)>();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(heap_bytes + input_bytes));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        let mut heap = FtsCursorHeap::new(3, Some(FtsSearchAfter::new(4.0, 9)), Some(&memory));
        heap.push(80, 3.0).unwrap();
        heap.push(60, 2.0).unwrap();
        assert_eq!(pool.reserved(), heap_bytes);

        let indexed =
            FtsSearchResults::collect([(48, 3.0), (40, 2.0), (7, 4.0)].into_iter(), Some(&memory))
                .unwrap();
        assert_eq!(pool.reserved(), heap_bytes + input_bytes);
        heap.merge(indexed).unwrap();
        assert_eq!(pool.reserved(), heap_bytes);

        let allocation = heap.hits.as_slice().as_ptr().cast::<(u64, f32)>();
        let other_consumer = memory.reservation();
        other_consumer.try_grow(input_bytes).unwrap();
        let output = heap.finish();
        assert_eq!(output.rows.as_ptr(), allocation);
        assert_eq!(output.rows, [(48, 3.0), (80, 3.0), (40, 2.0)]);
        assert_eq!(pool.reserved(), heap_bytes + input_bytes);
        drop(output);
        assert_eq!(pool.reserved(), input_bytes);
        drop(other_consumer);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn cursor_heap_accounts_for_indexed_input_during_growth() {
        let hit_bytes = size_of::<(u64, f32)>();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * hit_bytes));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        let mut heap = FtsCursorHeap::new(5, None, Some(&memory));
        for row_addr in 0..4 {
            heap.push(row_addr, 1.0).unwrap();
        }
        let indexed = FtsSearchResults::collect([(7, 1.0)].into_iter(), Some(&memory)).unwrap();
        let error = heap.merge(indexed).unwrap_err();
        assert!(matches!(error, lance_core::Error::External { source }
            if matches!(source.downcast_ref::<DataFusionError>(), Some(DataFusionError::ResourcesExhausted(message))
                if message.contains("FTS search"))));
        assert_eq!(pool.reserved(), 4 * hit_bytes);
        drop(heap);
        assert_eq!(pool.reserved(), 0);
    }
}
