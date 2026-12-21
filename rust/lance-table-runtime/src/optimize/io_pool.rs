// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared per-store I/O pool and byte-budget semaphore for compaction.
//!
//! Deduplicates [`ScanScheduler`] instances and per-store concurrency permits
//! by [`IOTracker::counter_id`](lance_io::utils::tracking_store::IOTracker::counter_id)
//! so multiple `base_id`s or store wrappers targeting the same underlying
//! [`ObjectStore`] share one scheduler task and respect its concurrency limit.

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;

use lance_core::{Error, Result};
use lance_file::reader::{CachedFileMetadata, FileReader as LFReader};
use lance_io::object_store::ObjectStore;
use lance_io::scheduler::{FileScheduler, ScanScheduler, SchedulerConfig};
use lance_table::format::DataFile;
use object_store::path::Path;
use tokio::sync::{Mutex, OwnedSemaphorePermit, Semaphore};

use super::budget::ConstrainedCompactionPolicy;
use crate::Table;

const BYTE_BUDGET_UNIT: u64 = 1024;
const MIN_BLOCK_SIZE_FLOOR: usize = 64 * 1024;

/// Shared scheduler and concurrency permit pool for one underlying store.
pub(super) struct StoreSlot {
    pub(super) store: Arc<ObjectStore>,
    pub(super) scheduler: Arc<ScanScheduler>,
    pub(super) permits: Arc<Semaphore>,
    pub(super) parallelism: usize,
    pub(super) block_size: usize,
}

/// Deduplicated per-store I/O pool shared across binary copy and row-lineage
/// carry-over within a single compaction task.
pub(super) struct CompactionIoPool {
    by_base: Mutex<HashMap<Option<u32>, usize>>,
    by_counter: Mutex<HashMap<usize, Arc<StoreSlot>>>,
    io_buffer_bytes: Option<u64>,
    constrained: bool,
}

impl CompactionIoPool {
    pub(super) fn new(constrained_policy: Option<ConstrainedCompactionPolicy>) -> Self {
        Self {
            by_base: Mutex::new(HashMap::new()),
            by_counter: Mutex::new(HashMap::new()),
            io_buffer_bytes: constrained_policy.map(|policy| policy.io_buffer_bytes),
            constrained: constrained_policy.is_some(),
        }
    }

    pub(super) fn is_constrained(&self) -> bool {
        self.constrained
    }

    fn build_slot(&self, store: Arc<ObjectStore>) -> StoreSlot {
        let parallelism = if self.constrained {
            1
        } else {
            store.io_parallelism().max(1)
        };
        let block_size = store.block_size();
        // The lite scheduler limits bytes but not physical reads. A single
        // page batch can submit several disjoint ranges, even on file+uring.
        let config = SchedulerConfig {
            io_buffer_size_bytes: self
                .io_buffer_bytes
                .unwrap_or_else(SchedulerConfig::default_io_buffer_bytes),
            use_lite_scheduler: Some(false),
        };
        let scheduler = if self.constrained {
            ScanScheduler::new_with_io_parallelism(store.clone(), config, NonZeroU32::MIN)
        } else {
            ScanScheduler::new(store.clone(), config)
        };
        StoreSlot {
            store,
            scheduler,
            permits: Arc::new(Semaphore::new(parallelism)),
            parallelism,
            block_size,
        }
    }

    /// Resolve and cache the [`StoreSlot`] for `base_id`, deduplicating by
    /// `store.io_tracker().counter_id()`.
    pub(super) async fn slot_for_base(
        &self,
        dataset: &Table,
        base_id: Option<u32>,
    ) -> Result<Arc<StoreSlot>> {
        let cid = self.by_base.lock().await.get(&base_id).copied();
        if let Some(cid) = cid
            && let Some(slot) = self.by_counter.lock().await.get(&cid).cloned()
        {
            return Ok(slot);
        }

        let store = dataset.object_store(base_id).await?;
        let cid = store.io_tracker().counter_id();
        let slot = {
            let mut by_counter = self.by_counter.lock().await;
            by_counter
                .entry(cid)
                .or_insert_with(|| Arc::new(self.build_slot(store)))
                .clone()
        };
        self.by_base.lock().await.insert(base_id, cid);
        Ok(slot)
    }

    /// Resolve the [`StoreSlot`] and full object-store path for `file`.
    pub(super) async fn slot_for_data_file(
        &self,
        dataset: &Table,
        file: &DataFile,
    ) -> Result<(Arc<StoreSlot>, Path)> {
        let slot = self.slot_for_base(dataset, file.base_id).await?;
        let dir = dataset.view().data_file_dir_for_base(file.base_id)?;
        let path = file.path_in(dir, &slot.store);
        Ok((slot, path))
    }

    /// Pre-resolve all distinct `base_id`s and return
    /// `(max_parallelism, max_block_size)` across them, floored at
    /// `(1, 64 KiB)`.
    pub(super) async fn prewarm_bases(
        &self,
        dataset: &Table,
        base_ids: impl IntoIterator<Item = Option<u32>>,
    ) -> Result<(usize, usize)> {
        let mut max_parallelism = 1usize;
        let mut max_block_size = MIN_BLOCK_SIZE_FLOOR;
        for base_id in base_ids {
            let slot = self.slot_for_base(dataset, base_id).await?;
            max_parallelism = max_parallelism.max(slot.parallelism);
            max_block_size = max_block_size.max(slot.block_size);
        }
        Ok((max_parallelism, max_block_size))
    }

    /// Open `file` and read its full metadata using an already-acquired permit
    /// on `slot`.
    pub(super) async fn open_in_slot(
        slot: &StoreSlot,
        path: &Path,
        file: &DataFile,
        base_priority: u64,
    ) -> Result<(FileScheduler, CachedFileMetadata)> {
        let scheduler = slot
            .scheduler
            .open_file_with_priority(path, base_priority, &file.file_size_bytes)
            .await?;
        let metadata = LFReader::read_all_metadata(&scheduler).await?;
        Ok((scheduler, metadata))
    }

    /// Open `file` and read its full metadata while holding one permit on its
    /// store slot so eager small-file opens stay within `store.io_parallelism()`.
    pub(super) async fn open_data_file(
        &self,
        dataset: &Table,
        file: &DataFile,
        base_priority: u64,
    ) -> Result<(FileScheduler, CachedFileMetadata)> {
        let (slot, path) = self.slot_for_data_file(dataset, file).await?;
        let _permit = slot
            .permits
            .acquire()
            .await
            .map_err(|_| Error::internal("compaction I/O pool semaphore closed"))?;
        Self::open_in_slot(&slot, &path, file, base_priority).await
    }

    /// Acquire one owned permit and the shared [`ScanScheduler`] for `base_id`.
    pub(super) async fn acquire_store_permit(
        &self,
        dataset: &Table,
        base_id: Option<u32>,
    ) -> Result<(OwnedSemaphorePermit, Arc<ScanScheduler>)> {
        let slot = self.slot_for_base(dataset, base_id).await?;
        let permit = slot
            .permits
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| Error::internal("compaction I/O pool semaphore closed"))?;
        Ok((permit, slot.scheduler.clone()))
    }
}

/// KiB-granularity byte budget shared between a producer and consumer.
///
/// Oversized single items (larger than `budget_bytes`) clamp to all permits so
/// they drain prior work and run exclusively without deadlocking.
#[derive(Clone)]
pub(super) struct ByteBudget {
    sem: Arc<Semaphore>,
    total_units: u32,
}

/// RAII permit returned by [`ByteBudget`]; dropping it releases the reserved
/// KiB units immediately.
pub(super) struct ByteBudgetGuard(#[allow(dead_code)] OwnedSemaphorePermit);

impl ByteBudget {
    pub(super) fn new(budget_bytes: u64) -> Self {
        let max_permits = Semaphore::MAX_PERMITS.min(u32::MAX as usize) as u64;
        let total_units = budget_bytes
            .div_ceil(BYTE_BUDGET_UNIT)
            .clamp(1, max_permits) as u32;
        Self {
            sem: Arc::new(Semaphore::new(total_units as usize)),
            total_units,
        }
    }

    fn units_for(&self, bytes: u64) -> u32 {
        bytes
            .div_ceil(BYTE_BUDGET_UNIT)
            .clamp(1, u64::from(self.total_units)) as u32
    }

    pub(super) async fn acquire(&self, bytes: u64) -> Result<ByteBudgetGuard> {
        let units = self.units_for(bytes);
        let permit = self
            .sem
            .clone()
            .acquire_many_owned(units)
            .await
            .map_err(|_| Error::internal("compaction byte budget semaphore closed"))?;
        Ok(ByteBudgetGuard(permit))
    }

    pub(super) fn try_acquire(&self, bytes: u64) -> Option<ByteBudgetGuard> {
        let units = self.units_for(bytes);
        self.sem
            .clone()
            .try_acquire_many_owned(units)
            .ok()
            .map(ByteBudgetGuard)
    }
}
