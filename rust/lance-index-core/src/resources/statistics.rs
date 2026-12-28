// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Accounting snapshots whose lifetime is independent of operation ownership.

use std::{
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use datafusion_common::Result as DataFusionResult;
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use lance_io::spill::{SpillMetrics, SpillUsage};

use super::{SpillJobs, admission::IndexBuildGrant};

/// Resource accounting for one invocation. Workspaces are prepaid envelopes,
/// so accounted memory is distinct from allocator usage and process RSS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexBuildResourceStats {
    /// Live pool reservations, excluding fixed runtime/coordinator headroom.
    pub accounted_memory_bytes: usize,
    /// Highest simultaneous pool reservation, including native workspaces.
    pub peak_accounted_memory_bytes: usize,
    /// Dispatched scratch I/O jobs that have not finished, including queued jobs.
    pub dispatched_tasks: usize,
    /// Highest simultaneous number of dispatched, unfinished scratch I/O jobs.
    pub peak_dispatched_tasks: usize,
    /// Time spent obtaining the whole grant before materialization.
    pub admission_wait: Duration,
    /// Logical temporary storage, including pending I/O and deferred cleanup.
    /// `None` means the backend does not implement usage diagnostics.
    pub spill: Option<SpillUsage>,
    /// Scratch paths still awaiting a deletion retry after a cleanup error.
    pub pending_spill_cleanup_files: u64,
}

#[derive(Debug, Default)]
pub(super) struct MemoryUsage {
    current: AtomicUsize,
    peak: AtomicUsize,
}

/// Observe an invocation after completion without keeping its grant alive.
///
/// ```
/// # use lance_index_core::resources::IndexBuildResources;
/// # fn example(resources: &IndexBuildResources) {
/// let statistics = resources.statistics();
/// let snapshot = statistics.snapshot();
/// assert!(snapshot.accounted_memory_bytes <= snapshot.peak_accounted_memory_bytes);
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct IndexBuildStatistics {
    pub(super) memory: Arc<MemoryUsage>,
    pub(super) tasks: Arc<SpillJobs>,
    pub(super) spill: Option<Arc<SpillMetrics>>,
    pub(super) admission_wait: Duration,
}

impl IndexBuildStatistics {
    /// Read independently updated counters; concurrent snapshots are approximate.
    pub fn snapshot(&self) -> IndexBuildResourceStats {
        let accounted_memory_bytes = self.memory.current.load(Ordering::Acquire);
        let (dispatched_tasks, peak_dispatched_tasks) = self.tasks.counts();
        IndexBuildResourceStats {
            accounted_memory_bytes,
            peak_accounted_memory_bytes: self
                .memory
                .peak
                .load(Ordering::Acquire)
                .max(accounted_memory_bytes),
            dispatched_tasks,
            peak_dispatched_tasks,
            admission_wait: self.admission_wait,
            spill: self.spill.as_ref().map(|metrics| metrics.snapshot()),
            pending_spill_cleanup_files: self
                .spill
                .as_ref()
                .map_or(0, |metrics| metrics.pending_cleanup_files()),
        }
    }
}

pub(super) struct MeasuredMemoryPool {
    pub(super) inner: Arc<dyn MemoryPool>,
    pub(super) usage: Arc<MemoryUsage>,
    pub(super) grant: Option<Arc<IndexBuildGrant>>,
    pub(super) updates: Mutex<()>,
}

impl MeasuredMemoryPool {
    fn record(&self) {
        let current = self.inner.reserved();
        let previous = self.usage.current.swap(current, Ordering::AcqRel);
        self.usage.peak.fetch_max(current, Ordering::Relaxed);
        if let Some(grant) = &self.grant {
            grant.record_memory(previous, current);
        }
    }
}

impl fmt::Debug for MeasuredMemoryPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MeasuredMemoryPool")
            .field("reserved", &self.reserved())
            .finish()
    }
}

impl fmt::Display for MeasuredMemoryPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.inner)
    }
}

impl MemoryPool for MeasuredMemoryPool {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn register(&self, consumer: &MemoryConsumer) {
        self.inner.register(consumer);
    }
    fn unregister(&self, consumer: &MemoryConsumer) {
        self.inner.unregister(consumer);
    }
    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        let _updates = self
            .updates
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        self.inner.grow(reservation, additional);
        self.record();
    }
    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        let _updates = self
            .updates
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        self.inner.shrink(reservation, shrink);
        self.record();
    }
    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> DataFusionResult<()> {
        // Serialize decreases as well as increases: a transiently stale decrease
        // must not make the reported peak exceed the actual aggregate cap.
        let _updates = self
            .updates
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        self.inner.try_grow(reservation, additional)?;
        self.record();
        Ok(())
    }
    fn reserved(&self) -> usize {
        self.inner.reserved()
    }
    fn memory_limit(&self) -> MemoryLimit {
        self.inner.memory_limit()
    }
}
