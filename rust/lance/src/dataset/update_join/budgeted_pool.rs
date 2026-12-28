// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A per-update cap on reservations from a shared memory pool.

use std::fmt::{Display, Formatter};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use datafusion::error::{DataFusionError, Result};
use datafusion::execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};

/// Limits one update's fallible reservations from a shared pool.
///
/// DataFusion sorts buffer until their pool refuses, so without the cap one update can take the
/// memory that concurrent updates need for their sort merges.
///
/// [`MemoryPool::grow`] cannot refuse, so the cap holds only for operators that use `try_grow`.
#[derive(Debug)]
pub(super) struct BudgetedMemoryPool {
    shared: Arc<dyn MemoryPool>,
    budget: usize,
    used: AtomicUsize,
}

impl BudgetedMemoryPool {
    pub(super) fn new(shared: Arc<dyn MemoryPool>, budget: usize) -> Self {
        Self {
            shared,
            budget,
            used: AtomicUsize::new(0),
        }
    }
}

impl Display for BudgetedMemoryPool {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}(budget: {}, shared: {})",
            self.name(),
            self.budget,
            self.shared
        )
    }
}

impl MemoryPool for BudgetedMemoryPool {
    fn name(&self) -> &str {
        "update_join_budget"
    }

    fn register(&self, consumer: &MemoryConsumer) {
        self.shared.register(consumer);
    }

    fn unregister(&self, consumer: &MemoryConsumer) {
        self.shared.unregister(consumer);
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.used.fetch_add(additional, Ordering::Relaxed);
        self.shared.grow(reservation, additional);
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.shared.shrink(reservation, shrink);
        self.used.fetch_sub(shrink, Ordering::Relaxed);
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
        self.used
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(additional)
                    .filter(|used| *used <= self.budget)
            })
            .map_err(|used| {
                DataFusionError::ResourcesExhausted(format!(
                    "Failed to allocate additional {additional} bytes for {}: the update has \
                     reserved {used} of its {} byte budget (external_memory_pool_bytes)",
                    reservation.consumer().name(),
                    self.budget
                ))
            })?;
        self.shared
            .try_grow(reservation, additional)
            .inspect_err(|_| {
                self.used.fetch_sub(additional, Ordering::Relaxed);
            })
    }

    fn reserved(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }

    fn memory_limit(&self) -> MemoryLimit {
        MemoryLimit::Finite(self.budget)
    }
}
