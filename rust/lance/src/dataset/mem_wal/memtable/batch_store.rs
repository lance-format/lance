// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Append-only batch storage with lock-free readers for MemTable.
//!
//! This module provides high-performance storage for RecordBatches in the
//! MemTable. Reads remain lock-free, while appends are serialized so the
//! single-writer invariant is also upheld for safe callers.
//!
//! - A writer task (WriteBatchHandler) appends batches
//! - Multiple reader tasks concurrently read batches
//! - Accidental concurrent appends are serialized
//!
//! # Safety Model
//!
//! The lock-free design relies on these invariants:
//!
//! 1. **Serialized Writers**: Only one thread mutates slots at a time.
//!    Enforced by an internal writer guard in addition to the
//!    WriteBatchHandler architecture.
//!
//! 2. **Append-Only**: Once written, slots are never modified or removed
//!    until the entire store is dropped.
//!
//! 3. **Atomic Publishing**: Writer updates `committed_len` with Release
//!    ordering AFTER fully writing the slot. Readers load with Acquire
//!    ordering BEFORE reading slots.
//!
//! 4. **Fixed Capacity**: The store has a fixed capacity set at creation.
//!    When full, the MemTable should be flushed.
//!
//! # Memory Ordering
//!
//! ```text
//! Writer:                              Reader:
//! 1. Write data to slot[n]
//! 2. committed_len.store(n+1, Release)
//!    ─────────────────────────────────► synchronizes-with
//!                                      3. len = committed_len.load(Acquire)
//!                                      4. Read slot[i] where i < len
//! ```

use std::cell::UnsafeCell;
use std::collections::HashSet;
use std::mem::MaybeUninit;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use arrow::array::ArrayData;
use arrow_array::RecordBatch;
use arrow_buffer::Buffer;
use arrow_schema::DataType;
use tokio::sync::Mutex as AsyncMutex;

use crate::dataset::blob::BlobPreprocessor;
use crate::dataset::mem_wal::MemTableDataTarget;

#[derive(Default)]
pub(crate) struct BlobPreprocessorState {
    preprocessor: Option<BlobPreprocessor>,
    failure: Option<String>,
}

impl BlobPreprocessorState {
    const CANCELLED_OPERATION: &'static str =
        "shared Blob v2 pack operation was cancelled before completion";

    pub(crate) fn get_or_insert_with(
        &mut self,
        create: impl FnOnce() -> crate::Result<BlobPreprocessor>,
    ) -> crate::Result<&mut BlobPreprocessor> {
        if let Some(failure) = &self.failure {
            return Err(crate::Error::writer_poisoned(format!(
                "Blob v2 pack is terminally failed: {failure}"
            )));
        }
        if self.preprocessor.is_none() {
            self.preprocessor = Some(create()?);
        }
        Ok(self
            .preprocessor
            .as_mut()
            .expect("Blob preprocessor initialized"))
    }

    pub(crate) fn fail(&mut self, error: &crate::Error) {
        if let Some(preprocessor) = self.preprocessor.as_mut() {
            preprocessor.abort();
        }
        self.failure = Some(error.to_string());
    }

    /// Mark a shared-pack mutation as incomplete until its future returns.
    ///
    /// The marker deliberately precedes the first await. If the caller drops
    /// the future, the mutex guard is released while this terminal state stays
    /// behind, so a later WAL flush cannot mistake the abandoned pack for a
    /// successfully finalized one.
    pub(crate) fn begin_operation(&mut self) -> crate::Result<&mut BlobPreprocessor> {
        if let Some(failure) = &self.failure {
            return Err(crate::Error::writer_poisoned(format!(
                "Blob v2 pack is terminally failed: {failure}"
            )));
        }
        self.failure = Some(Self::CANCELLED_OPERATION.to_string());
        Ok(self
            .preprocessor
            .as_mut()
            .expect("Blob preprocessor initialized before shared operation"))
    }

    pub(crate) fn complete_operation(&mut self) {
        self.failure = None;
    }
}

/// A batch stored in the lock-free store.
#[derive(Clone)]
pub struct StoredBatch {
    /// The Arrow RecordBatch data.
    pub data: RecordBatch,
    /// Number of rows in this batch (cached for quick access).
    pub num_rows: usize,
    /// Estimated memory size in bytes.
    pub estimated_size: usize,
    /// Row offset in the MemTable (cumulative rows before this batch).
    pub row_offset: u64,
    /// Position of this batch in the store (0-indexed).
    pub batch_position: usize,
}

impl StoredBatch {
    /// Create a new StoredBatch.
    pub fn new(data: RecordBatch, row_offset: u64, batch_position: usize) -> Self {
        let num_rows = data.num_rows();
        let estimated_size = Self::estimate_batch_size(&data);
        Self {
            data,
            num_rows,
            estimated_size,
            row_offset,
            batch_position,
        }
    }

    /// Estimate the memory size of a RecordBatch.
    ///
    /// Sums each column's slice-aware buffer size (see
    /// [`Self::estimate_array_size`]) plus the struct overhead, so a column that
    /// is a zero-copy slice of a larger parent contributes only its own window
    /// rather than the whole shared buffer.
    pub(crate) fn estimate_batch_size(batch: &RecordBatch) -> usize {
        batch
            .columns()
            .iter()
            .map(|col| Self::estimate_array_size(&col.to_data()))
            .sum::<usize>()
            + std::mem::size_of::<RecordBatch>()
    }

    /// Slice-aware buffer size of a single array.
    ///
    /// [`ArrayData::get_slice_memory_size`] reports each buffer's own window
    /// (not the whole shared buffer), but omits the variadic data buffers of
    /// `Utf8View`/`BinaryView` (values > 12 bytes) while still returning `Ok`, so
    /// [`Self::view_data_buffers_size`] adds them. Those buffers are shared across
    /// zero-copy slices and are counted at full capacity for each slice — an
    /// over-count in the safe direction.
    pub(crate) fn estimate_array_size(data: &ArrayData) -> usize {
        match data.get_slice_memory_size() {
            Ok(size) => size + Self::view_data_buffers_size(data),
            // Fall back to the full-buffer sum for layouts the slice-aware call
            // cannot handle.
            Err(_) => data.get_array_memory_size(),
        }
    }

    /// Capacity of the variadic `Utf8View`/`BinaryView` data buffers that
    /// [`ArrayData::get_slice_memory_size`] omits, summed recursively over children.
    fn view_data_buffers_size(data: &ArrayData) -> usize {
        let mut size = 0;
        if matches!(data.data_type(), DataType::Utf8View | DataType::BinaryView) {
            // buffers()[0] is the 16-byte view array that get_slice_memory_size
            // already counts; [1..] are the data buffers it skips.
            size += data
                .buffers()
                .iter()
                .skip(1)
                .map(|b| b.capacity())
                .sum::<usize>();
        }
        for child in data.child_data() {
            size += Self::view_data_buffers_size(child);
        }
        size
    }
}

/// Snapshot of the active batches that have not yet been flushed to WAL.
#[derive(Debug, Clone, Copy, Default)]
pub struct PendingWalFlushStats {
    /// First pending batch position, inclusive.
    pub start_batch_position: Option<usize>,
    /// Last pending batch position, exclusive.
    pub end_batch_position: Option<usize>,
    /// Number of pending batches.
    pub batch_count: usize,
    /// Number of rows in pending batches.
    pub row_count: usize,
    /// Estimated bytes in pending batches.
    pub estimated_bytes: usize,
}

/// Error returned when the store is full.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreFull;

impl std::fmt::Display for StoreFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BatchStore is full")
    }
}

impl std::error::Error for StoreFull {}

/// Append-only storage with lock-free readers for memtable batches.
///
/// This structure provides O(1) serialized appends and lock-free reads.
///
/// # Example
///
/// ```ignore
/// let store = BatchStore::with_capacity(100);
///
/// // Writer (single thread)
/// store.append(batch1, 1)?;
/// store.append(batch2, 2)?;
///
/// // Readers (multiple threads, concurrent)
/// let len = store.len();
/// for i in 0..len {
///     let batch = store.get(i).unwrap();
///     // process batch...
/// }
/// ```
/// Internal slot pairing a public [`StoredBatch`] with private write-group
/// boundary metadata so `StoredBatch`'s public fields stay unchanged.
struct BatchSlot {
    stored: StoredBatch,
    end_of_write: bool,
}

pub struct BatchStore {
    /// Pre-allocated storage slots.
    /// Each slot is either uninitialized or contains a valid `BatchSlot`.
    slots: Box<[UnsafeCell<MaybeUninit<BatchSlot>>]>,

    /// Number of committed (fully written) slots.
    /// Invariant: all slots [0, committed_len) contain valid data.
    committed_len: AtomicUsize,

    /// Serializes slot initialization for safe callers.
    writer_active: AtomicBool,

    /// Total capacity (fixed at creation).
    capacity: usize,

    /// Total row count across all committed batches.
    total_rows: AtomicUsize,

    /// Estimated size in bytes (for flush threshold).
    estimated_bytes: AtomicUsize,

    /// Sum of [`Buffer::capacity`] over the distinct allocations the stored
    /// batches keep alive. See [`Self::retained_bytes`].
    retained_bytes: AtomicUsize,

    /// Addresses of the allocations already counted into `retained_bytes`, so
    /// batches sharing a parent buffer charge it once.
    ///
    /// Only `append`/`append_batches` touch it, already serialized by the
    /// writer guard; the `Mutex` is what makes that sound for a `Sync` type,
    /// not a second layer of exclusion.
    retained_buffers: Mutex<HashSet<usize>>,

    /// Writer-global coordinate of this store's batch 0.
    ///
    /// A *coordinate*, not a cursor: stamped once at construction and never
    /// moved. `global_position = global_offset + local_position`. Batch
    /// positions restart at 0 in every memtable, so this is the only thing that
    /// lets a writer-global cursor (the WAL durability count) be mapped onto a
    /// particular store.
    global_offset: usize,

    /// Final generation/data-file identity for batches in this store.
    target: Option<MemTableDataTarget>,

    /// The memtable generation these batches belong to. Recorded in each WAL
    /// entry so replay keeps the writer's generation boundaries, even if the
    /// shard is reopened with a different size limit.
    generation: u64,

    /// Generation-scoped Blob v2 writer. Durable puts reuse its current pack;
    /// the WAL path finishes it before persisting any descriptors that reference it.
    blob_preprocessor: AsyncMutex<BlobPreprocessorState>,

    /// Highest durable WAL entry position known to cover batches from this store
    /// (`0` if no WAL flush has committed batches from this store yet).
    last_wal_entry_position: AtomicU64,
}

// SAFETY: Safe to share across threads because:
// - writer_active serializes all slot initialization
// - Readers only access committed slots (index < committed_len)
// - Atomic operations provide proper synchronization
// - Slots are never modified after being written
// - Blob preprocessing is serialized by its async mutex
unsafe impl Sync for BatchStore {}

struct BatchStoreWriterGuard<'a> {
    writer_active: &'a AtomicBool,
}

impl Drop for BatchStoreWriterGuard<'_> {
    fn drop(&mut self) {
        self.writer_active.store(false, Ordering::Release);
    }
}

impl BatchStore {
    /// Create a new store with the given capacity.
    ///
    /// # Arguments
    ///
    /// * `capacity` - Maximum number of batches. Should be sized based on
    ///   `max_memtable_size / expected_avg_batch_size`.
    ///
    /// # Panics
    ///
    /// Panics if capacity is 0.
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_at(capacity, 0)
    }

    /// Create a store whose batch 0 sits at `global_offset` in the writer's
    /// batch sequence. Used by `freeze_memtable` for every memtable after the
    /// first; the first starts at 0.
    pub fn with_capacity_at(capacity: usize, global_offset: usize) -> Self {
        Self::with_capacity_at_target(capacity, global_offset, None, 0)
    }

    pub(crate) fn with_capacity_at_target(
        capacity: usize,
        global_offset: usize,
        target: Option<MemTableDataTarget>,
        generation: u64,
    ) -> Self {
        assert!(capacity > 0, "capacity must be > 0");

        // Allocate uninitialized storage
        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(UnsafeCell::new(MaybeUninit::uninit()));
        }

        Self {
            slots: slots.into_boxed_slice(),
            committed_len: AtomicUsize::new(0),
            writer_active: AtomicBool::new(false),
            capacity,
            total_rows: AtomicUsize::new(0),
            estimated_bytes: AtomicUsize::new(0),
            retained_bytes: AtomicUsize::new(0),
            retained_buffers: Mutex::new(HashSet::new()),
            global_offset,
            target,
            generation,
            blob_preprocessor: AsyncMutex::new(BlobPreprocessorState::default()),
            last_wal_entry_position: AtomicU64::new(0),
        }
    }

    /// The memtable generation these batches belong to.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Calculate recommended capacity from memtable size configuration.
    ///
    /// Uses an assumed average batch size of 64KB with 20% buffer.
    pub fn recommended_capacity(max_memtable_bytes: usize) -> usize {
        const AVG_BATCH_SIZE: usize = 64 * 1024; // 64KB
        const BUFFER_FACTOR: f64 = 1.2;

        let estimated_batches = max_memtable_bytes / AVG_BATCH_SIZE;
        let capacity = ((estimated_batches as f64) * BUFFER_FACTOR) as usize;
        capacity.max(16) // Minimum 16 slots
    }

    /// Returns the capacity.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns true if the store is full.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.committed_len.load(Ordering::Relaxed) >= self.capacity
    }

    /// Returns the number of remaining slots.
    #[inline]
    pub fn remaining_capacity(&self) -> usize {
        self.capacity
            .saturating_sub(self.committed_len.load(Ordering::Relaxed))
    }

    // =========================================================================
    // Writer API
    // =========================================================================

    /// Append a batch to the store.
    ///
    /// # Returns
    ///
    /// - `Ok((batch_position, row_offset, estimated_size))` - The index, row offset, and size of the appended batch
    /// - `Err(StoreFull)` - The store is at capacity, needs flush
    pub fn append(&self, batch: RecordBatch) -> Result<(usize, u64, usize), StoreFull> {
        let _writer_guard = self.acquire_writer();

        // The writer guard makes Relaxed sufficient for writer-owned state.
        let idx = self.committed_len.load(Ordering::Relaxed);

        if idx >= self.capacity {
            return Err(StoreFull);
        }

        // Row offset is the total rows BEFORE this batch
        let row_offset = self.total_rows.load(Ordering::Relaxed) as u64;

        let retained = self.charge_retained(&batch);
        let stored = StoredBatch::new(batch, row_offset, idx);
        let num_rows = stored.num_rows;
        let estimated_size = stored.estimated_size;

        // SAFETY:
        // 1. idx < capacity, so slot exists
        // 2. The writer guard prevents concurrent writes to this slot
        // 3. Slot at idx is uninitialized (never written before, append-only)
        unsafe {
            let slot_ptr = self.slots[idx].get();
            std::ptr::write(
                slot_ptr,
                MaybeUninit::new(BatchSlot {
                    stored,
                    end_of_write: true,
                }),
            );
        }

        // Update counters (Relaxed - just tracking, not synchronization)
        self.total_rows.fetch_add(num_rows, Ordering::Relaxed);
        self.estimated_bytes
            .fetch_add(estimated_size, Ordering::Relaxed);
        self.retained_bytes.fetch_add(retained, Ordering::Relaxed);

        // CRITICAL: Publish with Release ordering.
        // This ensures all writes above are visible to readers
        // who load committed_len with Acquire ordering.
        self.committed_len.store(idx + 1, Ordering::Release);

        Ok((idx, row_offset, estimated_size))
    }

    /// Append multiple batches to the store atomically.
    ///
    /// All batches are written before publishing, so readers see either
    /// none of the batches or all of them (atomic visibility).
    ///
    /// # Returns
    ///
    /// - `Ok(Vec<(batch_position, row_offset, estimated_size)>)` - Info for each appended batch
    /// - `Err(StoreFull)` - Not enough capacity for all batches
    pub fn append_batches(
        &self,
        batches: Vec<RecordBatch>,
    ) -> Result<Vec<(usize, u64, usize)>, StoreFull> {
        if batches.is_empty() {
            return Ok(vec![]);
        }

        let _writer_guard = self.acquire_writer();

        // The writer guard makes Relaxed sufficient for writer-owned state.
        let start_idx = self.committed_len.load(Ordering::Relaxed);
        let count = batches.len();

        // Check capacity for ALL batches upfront
        if start_idx + count > self.capacity {
            return Err(StoreFull);
        }

        let mut results = Vec::with_capacity(count);
        let mut total_rows_added = 0usize;
        let mut total_bytes_added = 0usize;
        let mut total_retained_added = 0usize;
        let mut row_offset = self.total_rows.load(Ordering::Relaxed) as u64;

        // Write all batches to slots (not yet visible to readers)
        for (i, batch) in batches.into_iter().enumerate() {
            let idx = start_idx + i;
            let end_of_write = i + 1 == count;
            total_retained_added += self.charge_retained(&batch);
            let stored = StoredBatch::new(batch, row_offset, idx);
            let num_rows = stored.num_rows;
            let estimated_size = stored.estimated_size;

            // SAFETY:
            // 1. idx < capacity (checked above)
            // 2. The writer guard prevents concurrent writes to this slot
            // 3. Slot at idx is uninitialized (never written before, append-only)
            unsafe {
                let slot_ptr = self.slots[idx].get();
                std::ptr::write(
                    slot_ptr,
                    MaybeUninit::new(BatchSlot {
                        stored,
                        end_of_write,
                    }),
                );
            }

            results.push((idx, row_offset, estimated_size));
            row_offset += num_rows as u64;
            total_rows_added += num_rows;
            total_bytes_added += estimated_size;
        }

        // Update counters (Relaxed - just tracking, not synchronization)
        self.total_rows
            .fetch_add(total_rows_added, Ordering::Relaxed);
        self.estimated_bytes
            .fetch_add(total_bytes_added, Ordering::Relaxed);
        self.retained_bytes
            .fetch_add(total_retained_added, Ordering::Relaxed);

        // CRITICAL: Publish ALL batches at once with Release ordering.
        // This ensures all writes above are visible to readers
        // who load committed_len with Acquire ordering.
        self.committed_len
            .store(start_idx + count, Ordering::Release);

        Ok(results)
    }

    /// Charge the allocations `batch` retains that this store has not counted
    /// yet, and return how much that added.
    ///
    /// The unit is the allocation, not the window a batch reads through it: a
    /// one-row zero-copy slice pins its whole parent buffer, so measuring the
    /// window would let an unbounded footprint in under a small number.
    ///
    /// Charged once per *distinct buffer view*, not strictly once per
    /// allocation. `ArrayData::slice` advances the offset and leaves the buffer
    /// pointer alone, so ordinary slices of one parent do dedupe; a buffer that
    /// came back re-sliced from a kernel (`Buffer::slice_with_length`, concat or
    /// take output) presents a different `data_ptr` for the same allocation and
    /// is charged again in full. That over-counts, which is the safe direction
    /// for a ceiling.
    ///
    /// `retained_buffers` is never pruned: it grows with every batch this store
    /// accepts, bounded only by the store being dropped at flush. The walk plus
    /// `to_data`, the mutex and a hash insert run per column per append — fine
    /// at current batch rates, and the thing to look at first if that changes.
    ///
    /// Call under the writer guard, before the batch is moved into its slot.
    fn charge_retained(&self, batch: &RecordBatch) -> usize {
        let mut seen = self.retained_buffers.lock().unwrap();
        let mut added = 0;
        for column in batch.columns() {
            Self::walk_buffers(&column.to_data(), &mut |buffer| {
                if seen.insert(buffer.data_ptr().as_ptr() as usize) {
                    // `capacity` reads 0 for a foreign allocation whose size
                    // arrow was not told; the window is the only figure left.
                    added += buffer.capacity().max(buffer.len());
                }
            });
        }
        added
    }

    /// Every buffer reachable from `data`, validity and nested children
    /// included — `ArrayData::buffers` alone omits both, and the variadic
    /// `Utf8View`/`BinaryView` data buffers hang off it as ordinary entries.
    fn walk_buffers(data: &ArrayData, visit: &mut impl FnMut(&Buffer)) {
        for buffer in data.buffers() {
            visit(buffer);
        }
        if let Some(nulls) = data.nulls() {
            visit(nulls.buffer());
        }
        for child in data.child_data() {
            Self::walk_buffers(child, visit);
        }
    }

    fn acquire_writer(&self) -> BatchStoreWriterGuard<'_> {
        while self
            .writer_active
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
        BatchStoreWriterGuard {
            writer_active: &self.writer_active,
        }
    }

    // =========================================================================
    // Reader API (Multiple Concurrent Readers)
    // =========================================================================

    /// Get the number of committed batches.
    #[inline]
    pub fn len(&self) -> usize {
        self.committed_len.load(Ordering::Acquire)
    }

    /// Check if empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get the maximum buffered batch position (inclusive).
    ///
    /// Returns `None` if no batches have been buffered.
    /// Returns `Some(len - 1)` otherwise, which is the position of the last buffered batch.
    #[inline]
    pub fn max_buffered_batch_position(&self) -> Option<usize> {
        let len = self.len();
        if len == 0 { None } else { Some(len - 1) }
    }

    /// Get total row count.
    #[inline]
    pub fn total_rows(&self) -> usize {
        self.total_rows.load(Ordering::Relaxed)
    }

    /// Get estimated size in bytes.
    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.estimated_bytes.load(Ordering::Relaxed)
    }

    /// Heap this store actually keeps alive: every distinct allocation its
    /// batches reference, counted once at its full capacity.
    ///
    /// Differs from [`Self::row_bytes`] wherever a batch is a zero-copy slice.
    /// `row_bytes` measures the window, because it drives the flush threshold
    /// and a flush writes only the rows in that window. This measures what the
    /// allocator cannot hand back until the memtable is dropped — which is the
    /// question a memory ceiling is asking. Sixteen one-row slices of sixteen
    /// large parents are megabytes here and a few hundred bytes there.
    ///
    /// Deduplicated within a store, not across them: two memtables slicing one
    /// parent each charge it in full, which errs toward refusing writes.
    #[inline]
    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes.load(Ordering::Relaxed)
    }

    // =========================================================================
    // WAL Flush Tracking API
    // =========================================================================

    /// Writer-global coordinate one past this store's last committed batch.
    #[inline]
    pub fn global_end(&self) -> usize {
        self.global_offset + self.committed_len.load(Ordering::Acquire)
    }

    /// This store's writer-global coordinate for batch 0.
    #[inline]
    pub fn global_offset(&self) -> usize {
        self.global_offset
    }

    /// Record a durable WAL entry position covering batches in this store.
    /// Monotonic, so out-of-order recordings cannot walk it backwards.
    #[inline]
    pub(crate) fn record_wal_entry_position(&self, position: u64) {
        self.last_wal_entry_position
            .fetch_max(position, Ordering::Release);
    }

    /// Highest durable WAL entry position recorded for this store (`0` if none).
    #[inline]
    pub(crate) fn last_wal_entry_position(&self) -> u64 {
        self.last_wal_entry_position.load(Ordering::Acquire)
    }

    pub(crate) fn target(&self) -> Option<&MemTableDataTarget> {
        self.target.as_ref()
    }

    pub(crate) fn blob_preprocessor(&self) -> &AsyncMutex<BlobPreprocessorState> {
        &self.blob_preprocessor
    }

    pub(crate) async fn fail_blob_pack(&self, error: &crate::Error) {
        self.blob_preprocessor.lock().await.fail(error);
    }

    /// Finish the generation's current packed sidecar before its descriptors are
    /// made durable in the WAL. The preprocessor remains reusable so later puts
    /// can start a new pack under the same generation target.
    pub(crate) async fn finish_blob_pack(&self) -> crate::Result<()> {
        let mut state = self.blob_preprocessor.lock().await;
        if let Some(failure) = &state.failure {
            return Err(crate::Error::writer_poisoned(format!(
                "cannot finalize terminally failed Blob v2 pack: {failure}"
            )));
        }
        if state.preprocessor.is_none() {
            return Ok(());
        }
        let result = state.begin_operation()?.finish().await;
        match result {
            Ok(()) => state.complete_operation(),
            Err(error) => {
                state.fail(&error);
                return Err(crate::Error::writer_poisoned(format!(
                    "failed to finalize Blob v2 pack: {error}"
                )));
            }
        }
        Ok(())
    }

    /// The local exclusive end of this store covered by a writer-global cursor.
    ///
    /// Saturating in both directions, and both directions are reachable in
    /// normal operation: a cursor *below* this store's offset means "nothing
    /// here yet" (the store was rotated in after the cursor last advanced —
    /// the ordinary state of a fresh memtable), and a cursor beyond its end
    /// clamps to what is committed.
    ///
    /// This is the **only** place the global-to-local subtraction is written.
    /// Open-coding it underflows on every memtable rotation, which in release
    /// wraps to a huge end and makes the whole new memtable instantly visible.
    #[inline]
    pub fn local_end(&self, global_cursor: usize) -> usize {
        global_cursor
            .saturating_sub(self.global_offset)
            .min(self.committed_len.load(Ordering::Acquire))
    }

    /// Batches in this store still waiting on their WAL append.
    #[inline]
    pub fn pending_wal_flush_count(&self, durable: usize) -> usize {
        self.committed_len.load(Ordering::Acquire) - self.local_end(durable)
    }

    /// Local range `[start, end)` of batches still waiting on their WAL append,
    /// or `None` when the store is fully durable.
    #[inline]
    pub fn pending_wal_flush_range(&self, durable: usize) -> Option<(usize, usize)> {
        let start = self.local_end(durable);
        let end = self.committed_len.load(Ordering::Acquire);
        (end > start).then_some((start, end))
    }

    /// Get a point-in-time summary of batches pending WAL flush.
    pub fn pending_wal_flush_stats(&self, durable: usize) -> PendingWalFlushStats {
        let Some((start, end)) = self.pending_wal_flush_range(durable) else {
            return PendingWalFlushStats::default();
        };

        let mut stats = PendingWalFlushStats {
            start_batch_position: Some(start),
            end_batch_position: Some(end),
            batch_count: 0,
            row_count: 0,
            estimated_bytes: 0,
        };
        for batch_position in start..end {
            if let Some(stored) = self.get(batch_position) {
                stats.batch_count += 1;
                stats.row_count += stored.num_rows;
                stats.estimated_bytes += stored.estimated_size;
            }
        }
        stats
    }

    /// Get a reference to a batch by index.
    ///
    /// Returns `None` if index >= committed length.
    ///
    /// # Safety
    ///
    /// The returned reference is valid as long as `self` is not dropped.
    /// This is safe because:
    /// - We only access slots where index < committed_len (Acquire load)
    /// - Slots are never modified after being written
    /// - The store is append-only
    #[inline]
    pub fn get(&self, index: usize) -> Option<&StoredBatch> {
        // Acquire ordering synchronizes with Release in append()
        let len = self.committed_len.load(Ordering::Acquire);

        if index >= len {
            return None;
        }

        // SAFETY:
        // 1. index < len, and len was loaded with Acquire ordering
        // 2. The Release-Acquire pair ensures the write is visible
        // 3. Slots are never modified after writing (append-only)
        unsafe {
            let slot_ptr = self.slots[index].get();
            Some(&(*slot_ptr).assume_init_ref().stored)
        }
    }

    /// Whether the batch at `index` terminates an atomic `put`/`delete` write group.
    /// WAL slicing only cuts at `is_end_of_write == true` boundaries so a
    /// multi-batch write is never torn across two WAL entries.
    #[inline]
    pub(crate) fn is_end_of_write(&self, index: usize) -> bool {
        let len = self.committed_len.load(Ordering::Acquire);
        if index >= len {
            return true;
        }
        // SAFETY: same as `get` — index < len loaded with Acquire ordering.
        unsafe {
            let slot_ptr = self.slots[index].get();
            (*slot_ptr).assume_init_ref().end_of_write
        }
    }

    /// Get the RecordBatch data at an index.
    #[inline]
    pub fn get_batch(&self, index: usize) -> Option<&RecordBatch> {
        self.get(index).map(|s| &s.data)
    }

    /// Iterate over all committed batches.
    ///
    /// The iterator captures a snapshot of the committed length at creation
    /// time, so it will not see batches appended during iteration.
    pub fn iter(&self) -> BatchStoreIter<'_> {
        let len = self.committed_len.load(Ordering::Acquire);
        BatchStoreIter {
            store: self,
            current: 0,
            len,
        }
    }

    /// Get all batches as a Vec (clones the RecordBatch data).
    pub fn to_vec(&self) -> Vec<RecordBatch> {
        self.iter().map(|b| b.data.clone()).collect()
    }

    /// Get all StoredBatches as a Vec (clones).
    pub fn to_stored_vec(&self) -> Vec<StoredBatch> {
        self.iter().cloned().collect()
    }

    /// Iterate over all committed batches in reverse order (newest first).
    ///
    /// The iterator captures a snapshot of the committed length at creation
    /// time, so it will not see batches appended during iteration.
    pub fn iter_reversed(&self) -> BatchStoreIterReversed<'_> {
        let len = self.committed_len.load(Ordering::Acquire);
        BatchStoreIterReversed {
            store: self,
            current: len,
        }
    }

    /// Get all batches as a Vec with rows in reverse order (newest first).
    ///
    /// This is useful for flushing MemTable to disk where we want the
    /// flushed data to be ordered from newest to oldest for efficient
    /// K-way merge during LSM scan.
    ///
    /// The batches are iterated in reverse order, and the rows within each
    /// batch are also reversed, so the final result has all rows in reverse
    /// order from newest to oldest.
    pub fn to_vec_reversed(&self) -> Result<Vec<RecordBatch>, arrow::error::ArrowError> {
        use arrow::compute::kernels::take::take;
        use arrow_array::UInt32Array;

        self.iter_reversed()
            .map(|b| {
                // Reverse the rows within each batch
                let num_rows = b.data.num_rows();
                if num_rows == 0 {
                    return Ok(b.data.clone());
                }

                // Create indices for reversed order: [n-1, n-2, ..., 1, 0]
                let indices: Vec<u32> = (0..num_rows as u32).rev().collect();
                let indices_array = UInt32Array::from(indices);

                // Take rows in reversed order
                let columns: Result<Vec<_>, _> = b
                    .data
                    .columns()
                    .iter()
                    .map(|col| take(col.as_ref(), &indices_array, None))
                    .collect();

                RecordBatch::try_new(b.data.schema(), columns?)
            })
            .collect()
    }

    /// Get all StoredBatches as a Vec in reverse order (newest first).
    pub fn to_stored_vec_reversed(&self) -> Vec<StoredBatch> {
        self.iter_reversed().cloned().collect()
    }

    // =========================================================================
    // Visibility API
    // =========================================================================

    /// Batches in the visible prefix `[0, visible_count)`.
    ///
    /// `visible_count` is an **exclusive count**, not an inclusive position: 0
    /// means nothing is visible. As an inclusive position, 0 meant *both*
    /// "nothing visible" and "batch 0 is visible", so a batch that was committed
    /// to the store but not yet indexed or WAL-durable was readable for a full
    /// PUT round-trip. The count makes that off-by-one inexpressible.
    pub fn visible_batches(&self, visible_count: usize) -> Vec<&StoredBatch> {
        let end = visible_count.min(self.committed_len.load(Ordering::Acquire));
        (0..end).filter_map(|i| self.get(i)).collect()
    }

    /// Positions of the batches in the visible prefix.
    pub fn visible_batch_positions(&self, visible_count: usize) -> Vec<usize> {
        let end = visible_count.min(self.committed_len.load(Ordering::Acquire));
        (0..end).collect()
    }

    /// The inclusive maximum visible *row* position, or `None` when no rows are
    /// visible. Each batch carries its cumulative `row_offset`, so this is the
    /// end of the last visible batch minus one. Bounds MVCC seeks against the
    /// maintained PK-position index.
    pub fn max_visible_row(&self, visible_count: usize) -> Option<u64> {
        let end = visible_count.min(self.committed_len.load(Ordering::Acquire));
        let last = self.get(end.checked_sub(1)?)?;
        let visible_end = last.row_offset + last.num_rows as u64; // exclusive
        visible_end.checked_sub(1)
    }

    /// Whether a batch falls inside the visible prefix.
    #[inline]
    pub fn is_batch_visible(&self, batch_position: usize, visible_count: usize) -> bool {
        let len = self.committed_len.load(Ordering::Acquire);
        batch_position < len && batch_position < visible_count
    }

    /// Visible RecordBatches (clones the data).
    pub fn visible_record_batches(&self, visible_count: usize) -> Vec<RecordBatch> {
        self.visible_batches(visible_count)
            .into_iter()
            .map(|b| b.data.clone())
            .collect()
    }

    /// Visible RecordBatches paired with the row position each one starts at.
    pub fn visible_batches_with_offsets(&self, visible_count: usize) -> Vec<(RecordBatch, u64)> {
        self.visible_batches(visible_count)
            .into_iter()
            .map(|b| (b.data.clone(), b.row_offset))
            .collect()
    }
}

impl Drop for BatchStore {
    fn drop(&mut self) {
        // Get the committed length directly (no atomic needed, we have &mut self)
        let len = *self.committed_len.get_mut();

        // Drop all initialized slots
        for i in 0..len {
            // SAFETY: slots [0, len) are initialized and we have exclusive access
            unsafe {
                let slot_ptr = self.slots[i].get();
                std::ptr::drop_in_place((*slot_ptr).as_mut_ptr());
            }
        }
    }
}

/// Iterator over committed batches in a BatchStore.
///
/// This iterator captures a snapshot of the committed length at creation,
/// providing a consistent view even if new batches are appended during
/// iteration.
pub struct BatchStoreIter<'a> {
    store: &'a BatchStore,
    current: usize,
    len: usize,
}

impl<'a> Iterator for BatchStoreIter<'a> {
    type Item = &'a StoredBatch;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current >= self.len {
            return None;
        }

        // SAFETY: current < len, which was captured with Acquire ordering
        let batch = unsafe {
            let slot_ptr = self.store.slots[self.current].get();
            &(*slot_ptr).assume_init_ref().stored
        };

        self.current += 1;
        Some(batch)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.len - self.current;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for BatchStoreIter<'_> {}

/// Reverse iterator over committed batches in a BatchStore.
///
/// Iterates from the newest batch (highest index) to the oldest batch (index 0).
/// This is used during MemTable flush to write batches in reverse order,
/// ensuring flushed data is ordered from newest to oldest for efficient
/// K-way merge during LSM scan.
pub struct BatchStoreIterReversed<'a> {
    store: &'a BatchStore,
    /// Points to the next batch to return (exclusive upper bound).
    /// Starts at len and decrements to 0.
    current: usize,
}

impl<'a> Iterator for BatchStoreIterReversed<'a> {
    type Item = &'a StoredBatch;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current == 0 {
            return None;
        }

        self.current -= 1;

        // SAFETY: current is now in range [0, len), and len was captured with Acquire ordering
        let batch = unsafe {
            let slot_ptr = self.store.slots[self.current].get();
            &(*slot_ptr).assume_init_ref().stored
        };

        Some(batch)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.current, Some(self.current))
    }
}

impl ExactSizeIterator for BatchStoreIterReversed<'_> {}

// =========================================================================
// Tests
// =========================================================================
