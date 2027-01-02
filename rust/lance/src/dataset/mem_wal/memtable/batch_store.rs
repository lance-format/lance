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
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};

use arrow::array::ArrayData;
use arrow_array::cast::AsArray;
use arrow_array::types::{ByteArrayType, ByteViewType};
use arrow_array::{
    Array, ArrowPrimitiveType, BinaryArray, BinaryViewArray, BooleanArray, FixedSizeListArray,
    GenericByteArray, GenericByteViewArray, LargeBinaryArray, LargeStringArray, PrimitiveArray,
    RecordBatch, StringArray, StringViewArray, downcast_primitive_array,
};
use arrow_buffer::{ArrowNativeType, Buffer, NullBuffer};
use arrow_schema::DataType;
use rustc_hash::FxHashSet;
use tokio::sync::Mutex as AsyncMutex;

use crate::dataset::blob::BlobPreprocessor;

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
        // Unwrap an already-fenced error's inner message so `finish_blob_pack`,
        // `get_or_insert_with`, and `begin_operation` do not double-nest the
        // `"Writer fenced"` prefix when rebuilding `Error::writer_poisoned`.
        let message = match error.find_root() {
            crate::Error::Fenced { message, .. } => message.clone(),
            _ => error.to_string(),
        };
        self.failure = Some(message);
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
        let estimated_size = Self::estimate_batch_size(&data);
        Self::new_with_estimated_size(data, row_offset, batch_position, estimated_size)
    }

    fn new_with_estimated_size(
        data: RecordBatch,
        row_offset: u64,
        batch_position: usize,
        estimated_size: usize,
    ) -> Self {
        let num_rows = data.num_rows();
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
        Self::account_batch(batch, None)
    }

    /// Estimate the batch size and, when `tracker` is given, charge every
    /// distinct allocation it retains, in one pass over the columns.
    ///
    /// Common flat columns are accounted directly from their concrete Arrow
    /// arrays, avoiding the `ArrayData` materialization (`Vec<Buffer>` and
    /// nested `Vec<ArrayData>` allocations) that `to_data()` performs. Layouts
    /// not covered by [`Self::fast_array_size`] fall back to a single
    /// `to_data()` shared by both estimates.
    fn account_batch(batch: &RecordBatch, mut tracker: Option<&mut RetainedTracker<'_>>) -> usize {
        let mut estimated_size = std::mem::size_of::<RecordBatch>();
        for column in batch.columns() {
            if let Some(size) = Self::fast_array_size(column.as_ref()) {
                estimated_size += size;
                if let Some(tracker) = tracker.as_deref_mut() {
                    Self::fast_visit_buffers(column.as_ref(), tracker);
                }
            } else {
                let data = column.to_data();
                estimated_size += Self::estimate_array_size(&data);
                if let Some(tracker) = tracker.as_deref_mut() {
                    BatchStore::walk_buffers(&data, &mut |buffer| {
                        Self::charge_buffer(buffer, tracker);
                    });
                }
            }
        }
        estimated_size
    }

    /// Byte size of the validity bitmap, matching `ArrayDataBuilder` which
    /// drops all-valid null buffers before `get_slice_memory_size` sees them.
    fn null_bytes(nulls: Option<&NullBuffer>, len: usize) -> usize {
        if nulls.is_some_and(|nulls| nulls.null_count() != 0) {
            len.div_ceil(8)
        } else {
            0
        }
    }

    fn charge_buffer(buffer: &Buffer, tracker: &mut RetainedTracker<'_>) {
        if tracker.seen.insert(buffer.data_ptr().as_ptr() as usize) {
            // `capacity` reads 0 for a foreign allocation whose size
            // arrow was not told; the window is the only figure left.
            tracker.added += buffer.capacity().max(buffer.len());
        }
    }

    fn visit_nulls(nulls: Option<&NullBuffer>, tracker: &mut RetainedTracker<'_>) {
        if let Some(nulls) = nulls.filter(|nulls| nulls.null_count() != 0) {
            Self::charge_buffer(nulls.buffer(), tracker);
        }
    }

    fn primitive_size<T: ArrowPrimitiveType>(array: &PrimitiveArray<T>) -> usize {
        let len = array.len();
        len * std::mem::size_of::<T::Native>() + Self::null_bytes(array.nulls(), len)
    }

    fn byte_array_size<T: ByteArrayType>(array: &GenericByteArray<T>) -> usize {
        let len = array.len();
        let offsets = array.value_offsets();
        let value_bytes = (offsets[len] - offsets[0]).as_usize();
        (len + 1) * std::mem::size_of::<T::Offset>()
            + value_bytes
            + Self::null_bytes(array.nulls(), len)
    }

    fn byte_view_size<T: ByteViewType + ?Sized>(array: &GenericByteViewArray<T>) -> usize {
        let len = array.len();
        len * 16
            + array
                .data_buffers()
                .iter()
                .map(|buffer| buffer.capacity())
                .sum::<usize>()
            + Self::null_bytes(array.nulls(), len)
    }

    /// Slice-aware size of an array without materializing `ArrayData`, or
    /// `None` for layouts that must go through the `to_data()` fallback.
    ///
    /// Every formula mirrors `ArrayData::get_slice_memory_size` plus
    /// [`Self::view_data_buffers_size`] on the `ArrayData` that `to_data()`
    /// would build; keep them in sync if Arrow's layout accounting changes.
    fn fast_array_size(array: &dyn Array) -> Option<usize> {
        let len = array.len();
        if let Some(array) = array.as_any().downcast_ref::<BooleanArray>() {
            return Some(len.div_ceil(8) + Self::null_bytes(array.nulls(), len));
        }
        if let Some(array) = array.as_any().downcast_ref::<StringArray>() {
            return Some(Self::byte_array_size(array));
        }
        if let Some(array) = array.as_any().downcast_ref::<LargeStringArray>() {
            return Some(Self::byte_array_size(array));
        }
        if let Some(array) = array.as_any().downcast_ref::<BinaryArray>() {
            return Some(Self::byte_array_size(array));
        }
        if let Some(array) = array.as_any().downcast_ref::<LargeBinaryArray>() {
            return Some(Self::byte_array_size(array));
        }
        if let Some(array) = array.as_any().downcast_ref::<StringViewArray>() {
            return Some(Self::byte_view_size(array));
        }
        if let Some(array) = array.as_any().downcast_ref::<BinaryViewArray>() {
            return Some(Self::byte_view_size(array));
        }
        if let Some(array) = array.as_any().downcast_ref::<FixedSizeListArray>() {
            let child = Self::fast_array_size(array.values().as_ref())?;
            return Some(child + Self::null_bytes(array.nulls(), len));
        }
        downcast_primitive_array!(
            array => {
                Some(Self::primitive_size(array))
            }
            _ => None
        )
    }

    /// Visit the same buffers `walk_buffers(&array.to_data())` would visit.
    ///
    /// Call only when [`Self::fast_array_size`] returned `Some` for `array`:
    /// falling back afterwards would charge a partially walked column twice.
    fn fast_visit_buffers(array: &dyn Array, tracker: &mut RetainedTracker<'_>) {
        if let Some(array) = array.as_any().downcast_ref::<BooleanArray>() {
            Self::charge_buffer(array.values().inner(), tracker);
            Self::visit_nulls(array.nulls(), tracker);
            return;
        }
        if let Some(array) = array.as_any().downcast_ref::<StringArray>() {
            Self::visit_byte_array(array, tracker);
            return;
        }
        if let Some(array) = array.as_any().downcast_ref::<LargeStringArray>() {
            Self::visit_byte_array(array, tracker);
            return;
        }
        if let Some(array) = array.as_any().downcast_ref::<BinaryArray>() {
            Self::visit_byte_array(array, tracker);
            return;
        }
        if let Some(array) = array.as_any().downcast_ref::<LargeBinaryArray>() {
            Self::visit_byte_array(array, tracker);
            return;
        }
        if let Some(array) = array.as_any().downcast_ref::<StringViewArray>() {
            Self::visit_byte_view(array, tracker);
            return;
        }
        if let Some(array) = array.as_any().downcast_ref::<BinaryViewArray>() {
            Self::visit_byte_view(array, tracker);
            return;
        }
        if let Some(array) = array.as_any().downcast_ref::<FixedSizeListArray>() {
            Self::visit_nulls(array.nulls(), tracker);
            Self::fast_visit_buffers(array.values().as_ref(), tracker);
            return;
        }
        downcast_primitive_array!(
            array => {
                Self::charge_buffer(array.values().inner(), tracker);
                Self::visit_nulls(array.nulls(), tracker);
            }
            _ => {}
        );
    }

    fn visit_byte_array<T: ByteArrayType>(
        array: &GenericByteArray<T>,
        tracker: &mut RetainedTracker<'_>,
    ) {
        Self::charge_buffer(array.offsets().inner().inner(), tracker);
        Self::charge_buffer(array.values(), tracker);
        Self::visit_nulls(array.nulls(), tracker);
    }

    fn visit_byte_view<T: ByteViewType + ?Sized>(
        array: &GenericByteViewArray<T>,
        tracker: &mut RetainedTracker<'_>,
    ) {
        Self::charge_buffer(array.views().inner(), tracker);
        for buffer in array.data_buffers() {
            Self::charge_buffer(buffer, tracker);
        }
        Self::visit_nulls(array.nulls(), tracker);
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

/// Running totals for [`StoredBatch::account_batch`]'s retained-buffer pass.
///
/// The unit is the allocation, not the window a batch reads through it: a
/// one-row zero-copy slice pins its whole parent buffer, so measuring the
/// window would let an unbounded footprint in under a small number.
///
/// Charged once per *distinct buffer view*, not strictly once per allocation.
/// `Buffer::data_ptr` returns the allocation base, so ordinary slices of one
/// parent dedupe; a buffer that came back re-sliced into a new allocation
/// (`concat`, `take`, or a foreign buffer view) presents a different
/// `data_ptr` and is charged again in full. That over-counts, which is the
/// safe direction for a ceiling.
///
/// The `seen` set is never pruned: it grows with every batch the store accepts,
/// bounded only by the store being dropped at flush.
struct RetainedTracker<'a> {
    seen: &'a mut FxHashSet<usize>,
    added: usize,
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
    retained_buffers: Mutex<FxHashSet<usize>>,

    /// Writer-global coordinate of this store's batch 0.
    ///
    /// A *coordinate*, not a cursor: stamped once at construction and never
    /// moved. `global_position = global_offset + local_position`. Batch
    /// positions restart at 0 in every memtable, so this is the only thing that
    /// lets a writer-global cursor (the WAL durability count) be mapped onto a
    /// particular store.
    global_offset: usize,

    /// The memtable generation these batches belong to. Recorded in each WAL
    /// entry so replay keeps the writer's generation boundaries, even if the
    /// shard is reopened with a different size limit.
    generation: u64,

    /// Earliest write wall-clock time covered by this store, in UTC millis;
    /// `i64::MAX` until the first write. Every batch is covered before it
    /// commits, so a WAL flush of any committed range can stamp its entry.
    oldest_write_millis: AtomicI64,

    /// `(first batch position, write start millis)` of each put that uploaded
    /// Blob v2 payloads, in position order. The WAL flush bounds how late it
    /// may persist an entry by the oldest of these it holds.
    blob_write_millis: Mutex<Vec<(usize, i64)>>,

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
        Self::with_capacity_at_generation(capacity, global_offset, 0)
    }

    pub(crate) fn with_capacity_at_generation(
        capacity: usize,
        global_offset: usize,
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
            retained_buffers: Mutex::new(FxHashSet::default()),
            global_offset,
            generation,
            oldest_write_millis: AtomicI64::new(i64::MAX),
            blob_write_millis: Mutex::new(Vec::new()),
            blob_preprocessor: AsyncMutex::new(BlobPreprocessorState::default()),
            last_wal_entry_position: AtomicU64::new(0),
        }
    }

    /// The memtable generation these batches belong to.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Earliest write wall-clock time covered by this store, in UTC millis.
    pub fn oldest_write_millis(&self) -> Option<i64> {
        Some(self.oldest_write_millis.load(Ordering::SeqCst)).filter(|ts| *ts != i64::MAX)
    }

    /// Record a write timestamp, keeping the earliest one seen.
    pub(crate) fn record_oldest_write_millis(&self, ts_millis: i64) {
        self.oldest_write_millis
            .fetch_min(ts_millis, Ordering::SeqCst);
    }

    /// Record that the put whose batches will start at `position` began
    /// uploading Blob v2 payloads at `ts_millis`. Called before the insert; a
    /// failed insert leaves the position to the next put, which replaces it.
    pub(crate) fn record_blob_write_millis(&self, position: usize, ts_millis: i64) {
        let mut writes = self.blob_write_millis.lock().unwrap();
        match writes.last_mut() {
            Some(last) if last.0 >= position => *last = (position, ts_millis),
            _ => writes.push((position, ts_millis)),
        }
    }

    /// Earliest start of a put with batches in `positions` that uploaded Blob
    /// v2 payloads.
    pub(crate) fn oldest_blob_write_millis(&self, positions: Range<usize>) -> Option<i64> {
        let writes = self.blob_write_millis.lock().unwrap();
        let start = writes.partition_point(|(pos, _)| *pos < positions.start);
        writes[start..]
            .iter()
            .take_while(|(pos, _)| *pos < positions.end)
            .map(|(_, ts)| *ts)
            .min()
    }

    fn record_write_now(&self) {
        self.record_oldest_write_millis(crate::utils::temporal::utc_now().timestamp_millis());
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

    /// Heap bytes occupied by a `BatchStore`'s pre-allocated slot array for
    /// `capacity` batches.
    #[inline]
    pub(crate) fn slots_bytes(capacity: usize) -> usize {
        capacity.saturating_mul(std::mem::size_of::<UnsafeCell<MaybeUninit<BatchSlot>>>())
    }

    /// Number of distinct buffer addresses currently tracked in
    /// `retained_buffers`.
    #[inline]
    pub(crate) fn retained_buffers_len(&self) -> usize {
        self.retained_buffers.lock().unwrap().len()
    }

    /// Conservative heap size of a `FxHashSet<usize>` (hashbrown SwissTable)
    /// holding `entries` elements.
    #[inline]
    pub(crate) fn hashbrown_set_bytes(entries: usize) -> usize {
        if entries == 0 {
            return 0;
        }
        // hashbrown keeps load factor <= 7/8 with power-of-two bucket counts
        // (minimum 4 buckets), 1 control byte per bucket + 16-byte SIMD group
        // padding.
        let min_buckets = entries
            .saturating_mul(8)
            .div_ceil(7)
            .saturating_add(1)
            .max(4);
        let buckets = min_buckets
            .checked_next_power_of_two()
            .unwrap_or(usize::MAX / 16);
        buckets
            .saturating_mul(std::mem::size_of::<usize>().saturating_add(1))
            .saturating_add(16)
    }

    /// Copy all committed slots and metadata into a fresh `BatchStore` with
    /// `new_capacity` slots, preserving multi-batch write boundaries
    /// (`BatchSlot::end_of_write`) and deduplicated `retained_buffers` without
    /// re-materializing `ArrayData`.
    ///
    /// # Panics
    ///
    /// Panics if `new_capacity == 0` or `new_capacity < self.len()`.
    pub(crate) fn copy_to_capacity(&self, new_capacity: usize) -> Self {
        let _writer_guard = self.acquire_writer();
        let len = self.committed_len.load(Ordering::Acquire);
        assert!(
            new_capacity > 0 && new_capacity >= len,
            "new_capacity ({new_capacity}) must be > 0 and >= committed_len ({len})"
        );

        let mut slots = Vec::with_capacity(new_capacity);
        for i in 0..len {
            // SAFETY:
            // 1. i < len and we hold `_writer_guard`, so slot `i` is initialized
            //    and immutable.
            // 2. Cloning `BatchSlot` clones `Arc` handles inside `RecordBatch`
            //    without copying backing Arrow buffers.
            let cloned = unsafe {
                let slot_ptr = self.slots[i].get();
                let slot_ref = (*slot_ptr).assume_init_ref();
                BatchSlot {
                    stored: slot_ref.stored.clone(),
                    end_of_write: slot_ref.end_of_write,
                }
            };
            slots.push(UnsafeCell::new(MaybeUninit::new(cloned)));
        }
        for _ in len..new_capacity {
            slots.push(UnsafeCell::new(MaybeUninit::uninit()));
        }

        let retained_buffers = self.retained_buffers.lock().unwrap().clone();
        let blob_write_millis = self.blob_write_millis.lock().unwrap().clone();

        Self {
            slots: slots.into_boxed_slice(),
            committed_len: AtomicUsize::new(len),
            writer_active: AtomicBool::new(false),
            capacity: new_capacity,
            total_rows: AtomicUsize::new(self.total_rows.load(Ordering::Relaxed)),
            estimated_bytes: AtomicUsize::new(self.estimated_bytes.load(Ordering::Relaxed)),
            retained_bytes: AtomicUsize::new(self.retained_bytes.load(Ordering::Relaxed)),
            retained_buffers: Mutex::new(retained_buffers),
            global_offset: self.global_offset,
            generation: self.generation,
            oldest_write_millis: AtomicI64::new(self.oldest_write_millis.load(Ordering::SeqCst)),
            blob_write_millis: Mutex::new(blob_write_millis),
            blob_preprocessor: AsyncMutex::new(BlobPreprocessorState::default()),
            last_wal_entry_position: AtomicU64::new(
                self.last_wal_entry_position.load(Ordering::Acquire),
            ),
        }
    }

    /// Upper bound on the retained-buffer bytes `batches` would charge if
    /// appended to a `BatchStore`, deduplicating buffers across `batches` using
    /// the same accounting pass [`Self::append_batches`] runs.
    pub(crate) fn estimate_batches_retained_bytes(batches: &[RecordBatch]) -> usize {
        let mut seen = FxHashSet::default();
        let mut tracker = RetainedTracker {
            seen: &mut seen,
            added: 0,
        };
        for batch in batches {
            let _ = StoredBatch::account_batch(batch, Some(&mut tracker));
        }
        tracker.added
    }

    /// Collect newly retained buffer bytes, Arrow array-object / 64B-aligned
    /// buffer-owner overhead, and new buffer count for `batch` using `seen` for
    /// buffer-pointer deduplication.
    ///
    /// Shared SSOT between incremental IPC decoding (`wal.rs`) and external
    /// retained-memory accounting (`write/replay.rs`).
    pub(crate) fn collect_batch_retained_and_overhead(
        batch: &RecordBatch,
        seen: &mut FxHashSet<usize>,
    ) -> (usize, usize, usize) {
        let before_seen = seen.len();
        let mut tracker = RetainedTracker { seen, added: 0 };
        let _ = StoredBatch::account_batch(batch, Some(&mut tracker));
        let new_buffers = tracker.seen.len().saturating_sub(before_seen);
        let retained_buf_bytes = tracker.added;
        let overhead_bytes = Self::batch_array_overhead_bytes(batch);
        (retained_buf_bytes, overhead_bytes, new_buffers)
    }

    /// Arrow array-object struct headers (`ArcInner`, `StructArray` child
    /// `Vec<ArrayRef>`, `List`/`Map`/`Dictionary` wrappers) plus per-buffer
    /// 64-byte alignment padding and `Arc<Bytes>` owner headers omitted by
    /// [`Self::retained_bytes`].
    pub(crate) fn batch_array_overhead_bytes(batch: &RecordBatch) -> usize {
        const ARC_INNER_HEADER_BYTES: usize = 24;
        const BUFFER_OWNER_HEADER_BYTES: usize = 64;

        fn align_64(n: usize) -> usize {
            (n.saturating_add(63)) & !63
        }

        fn buffer_owner_and_pad(buf: &Buffer) -> usize {
            let raw = buf.capacity().max(buf.len());
            let pad = align_64(raw).saturating_sub(raw);
            BUFFER_OWNER_HEADER_BYTES.saturating_add(pad)
        }

        fn nulls_overhead(nulls: Option<&NullBuffer>) -> usize {
            nulls
                .filter(|n| n.null_count() != 0)
                .map_or(0, |n| buffer_owner_and_pad(n.buffer()))
        }

        fn walk_array_overhead(array: &dyn Array) -> usize {
            let mut total = ARC_INNER_HEADER_BYTES.saturating_add(
                array
                    .get_array_memory_size()
                    .saturating_sub(array.get_buffer_memory_size()),
            );

            if let Some(arr) = array.as_any().downcast_ref::<BooleanArray>() {
                return total
                    .saturating_add(buffer_owner_and_pad(arr.values().inner()))
                    .saturating_add(nulls_overhead(arr.nulls()));
            }
            if let Some(arr) = array.as_any().downcast_ref::<StringArray>() {
                return total
                    .saturating_add(buffer_owner_and_pad(arr.offsets().inner().inner()))
                    .saturating_add(buffer_owner_and_pad(arr.values()))
                    .saturating_add(nulls_overhead(arr.nulls()));
            }
            if let Some(arr) = array.as_any().downcast_ref::<LargeStringArray>() {
                return total
                    .saturating_add(buffer_owner_and_pad(arr.offsets().inner().inner()))
                    .saturating_add(buffer_owner_and_pad(arr.values()))
                    .saturating_add(nulls_overhead(arr.nulls()));
            }
            if let Some(arr) = array.as_any().downcast_ref::<BinaryArray>() {
                return total
                    .saturating_add(buffer_owner_and_pad(arr.offsets().inner().inner()))
                    .saturating_add(buffer_owner_and_pad(arr.values()))
                    .saturating_add(nulls_overhead(arr.nulls()));
            }
            if let Some(arr) = array.as_any().downcast_ref::<LargeBinaryArray>() {
                return total
                    .saturating_add(buffer_owner_and_pad(arr.offsets().inner().inner()))
                    .saturating_add(buffer_owner_and_pad(arr.values()))
                    .saturating_add(nulls_overhead(arr.nulls()));
            }
            if let Some(arr) = array.as_any().downcast_ref::<StringViewArray>() {
                total = total
                    .saturating_add(buffer_owner_and_pad(arr.views().inner()))
                    .saturating_add(nulls_overhead(arr.nulls()));
                for b in arr.data_buffers() {
                    total = total.saturating_add(buffer_owner_and_pad(b));
                }
                return total;
            }
            if let Some(arr) = array.as_any().downcast_ref::<BinaryViewArray>() {
                total = total
                    .saturating_add(buffer_owner_and_pad(arr.views().inner()))
                    .saturating_add(nulls_overhead(arr.nulls()));
                for b in arr.data_buffers() {
                    total = total.saturating_add(buffer_owner_and_pad(b));
                }
                return total;
            }
            if let Some(arr) = array.as_any().downcast_ref::<FixedSizeListArray>() {
                return total
                    .saturating_add(nulls_overhead(arr.nulls()))
                    .saturating_add(walk_array_overhead(arr.values().as_ref()));
            }
            if let Some(arr) = array.as_any().downcast_ref::<arrow_array::StructArray>() {
                total = total.saturating_add(nulls_overhead(arr.nulls()));
                for child in arr.columns() {
                    total = total.saturating_add(walk_array_overhead(child.as_ref()));
                }
                return total;
            }
            if let Some(arr) = array.as_any().downcast_ref::<arrow_array::ListArray>() {
                return total
                    .saturating_add(buffer_owner_and_pad(arr.offsets().inner().inner()))
                    .saturating_add(nulls_overhead(arr.nulls()))
                    .saturating_add(walk_array_overhead(arr.values().as_ref()));
            }
            if let Some(arr) = array.as_any().downcast_ref::<arrow_array::LargeListArray>() {
                return total
                    .saturating_add(buffer_owner_and_pad(arr.offsets().inner().inner()))
                    .saturating_add(nulls_overhead(arr.nulls()))
                    .saturating_add(walk_array_overhead(arr.values().as_ref()));
            }
            if let Some(arr) = array.as_any().downcast_ref::<arrow_array::MapArray>() {
                return total
                    .saturating_add(buffer_owner_and_pad(arr.offsets().inner().inner()))
                    .saturating_add(nulls_overhead(arr.nulls()))
                    .saturating_add(walk_array_overhead(arr.entries()));
            }
            if let Some(dict) = array.as_any_dictionary_opt() {
                return total
                    .saturating_add(walk_array_overhead(dict.keys()))
                    .saturating_add(walk_array_overhead(dict.values().as_ref()));
            }
            downcast_primitive_array!(
                array => {
                    return total
                        .saturating_add(buffer_owner_and_pad(array.values().inner()))
                        .saturating_add(nulls_overhead(array.nulls()));
                }
                _ => {}
            );

            // Fallback for rare Arrow types (Null, FixedSizeBinary, Union, REE, etc.).
            let data = array.to_data();
            BatchStore::walk_buffers(&data, &mut |buf| {
                total = total.saturating_add(buffer_owner_and_pad(buf));
            });
            total
        }

        let mut total = batch
            .num_columns()
            .saturating_mul(std::mem::size_of::<arrow_array::ArrayRef>());
        for col in batch.columns() {
            total = total.saturating_add(walk_array_overhead(col.as_ref()));
        }
        total
    }

    /// Estimate transient pre-admission scratch required by an ordinary
    /// [`Self::append_batches`] call on `self`, covering new per-batch column
    /// vectors, `retained_buffers` `FxHashSet` growth + full SwissTable rehash
    /// overlap (`H_old + H_new <= 2 * H_next`, including multi-step resizes from
    /// an empty store), and `to_data()` fallback allocations for columns not
    /// handled by `StoredBatch::fast_array_size`.
    pub(crate) fn estimate_append_scratch_bytes(&self, batches: &[RecordBatch]) -> usize {
        if batches.is_empty() {
            return 0;
        }
        let mut entry_buf_count = 0usize;
        let mut fallback_scratch = 0usize;
        let mut col_vec_bytes = 0usize;
        for batch in batches {
            col_vec_bytes = col_vec_bytes.saturating_add(
                batch
                    .num_columns()
                    .saturating_mul(std::mem::size_of::<arrow_array::ArrayRef>()),
            );
            for col in batch.columns() {
                if StoredBatch::fast_array_size(col.as_ref()).is_some() {
                    entry_buf_count =
                        entry_buf_count.saturating_add(count_fast_buffers(col.as_ref()));
                } else {
                    // Fallback column runs `col.to_data()` inside `account_batch`.
                    let (bufs, nodes) = count_fallback_buffers_and_nodes(col.data_type());
                    entry_buf_count = entry_buf_count.saturating_add(bufs);
                    fallback_scratch = fallback_scratch.saturating_add(
                        nodes.saturating_mul(std::mem::size_of::<ArrayData>().saturating_add(64)),
                    );
                }
            }
        }
        let old_len = self.retained_buffers_len();
        let old_set_bytes = Self::hashbrown_set_bytes(old_len);
        let rehash_peak_delta = if entry_buf_count > 0 {
            let next_len = old_len.saturating_add(entry_buf_count);
            let next_set_bytes = Self::hashbrown_set_bytes(next_len);
            next_set_bytes
                .saturating_mul(2)
                .saturating_sub(old_set_bytes)
        } else {
            0
        };
        let results_vec = batches
            .len()
            .saturating_mul(std::mem::size_of::<(usize, u64, usize)>());
        col_vec_bytes
            .saturating_add(rehash_peak_delta)
            .saturating_add(fallback_scratch)
            .saturating_add(results_vec)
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
        self.record_write_now();

        // The writer guard makes Relaxed sufficient for writer-owned state.
        let idx = self.committed_len.load(Ordering::Relaxed);

        if idx >= self.capacity {
            return Err(StoreFull);
        }

        // Row offset is the total rows BEFORE this batch
        let row_offset = self.total_rows.load(Ordering::Relaxed) as u64;

        let mut seen = self.retained_buffers.lock().unwrap();
        let mut tracker = RetainedTracker {
            seen: &mut seen,
            added: 0,
        };
        let estimated_size = StoredBatch::account_batch(&batch, Some(&mut tracker));
        let retained = tracker.added;
        let stored = StoredBatch::new_with_estimated_size(batch, row_offset, idx, estimated_size);
        let num_rows = stored.num_rows;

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
        self.record_write_now();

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
        let mut row_offset = self.total_rows.load(Ordering::Relaxed) as u64;
        let mut seen = self.retained_buffers.lock().unwrap();
        let mut tracker = RetainedTracker {
            seen: &mut seen,
            added: 0,
        };

        // Write all batches to slots (not yet visible to readers)
        for (i, batch) in batches.into_iter().enumerate() {
            let idx = start_idx + i;
            let end_of_write = i + 1 == count;
            let estimated_size = StoredBatch::account_batch(&batch, Some(&mut tracker));
            let stored =
                StoredBatch::new_with_estimated_size(batch, row_offset, idx, estimated_size);
            let num_rows = stored.num_rows;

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
        let total_retained_added = tracker.added;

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

/// Count buffers visited by [`StoredBatch::fast_visit_buffers`] without
/// allocating `ArrayData`.
fn count_fast_buffers(array: &dyn Array) -> usize {
    let null_buf =
        |nulls: Option<&NullBuffer>| usize::from(nulls.is_some_and(|n| n.null_count() != 0));
    if let Some(arr) = array.as_any().downcast_ref::<BooleanArray>() {
        return 1 + null_buf(arr.nulls());
    }
    if let Some(arr) = array.as_any().downcast_ref::<StringArray>() {
        return 2 + null_buf(arr.nulls());
    }
    if let Some(arr) = array.as_any().downcast_ref::<LargeStringArray>() {
        return 2 + null_buf(arr.nulls());
    }
    if let Some(arr) = array.as_any().downcast_ref::<BinaryArray>() {
        return 2 + null_buf(arr.nulls());
    }
    if let Some(arr) = array.as_any().downcast_ref::<LargeBinaryArray>() {
        return 2 + null_buf(arr.nulls());
    }
    if let Some(arr) = array.as_any().downcast_ref::<StringViewArray>() {
        return 1 + arr.data_buffers().len() + null_buf(arr.nulls());
    }
    if let Some(arr) = array.as_any().downcast_ref::<BinaryViewArray>() {
        return 1 + arr.data_buffers().len() + null_buf(arr.nulls());
    }
    if let Some(arr) = array.as_any().downcast_ref::<FixedSizeListArray>() {
        return null_buf(arr.nulls()) + count_fast_buffers(arr.values().as_ref());
    }
    // Primitive array: 1 values buffer + optional null buffer.
    1 + null_buf(array.nulls())
}

/// Conservative upper bound on `(buffers, ArrayData nodes)` for a column that
/// falls back to `Array::to_data()` inside `StoredBatch::account_batch`.
fn count_fallback_buffers_and_nodes(dt: &DataType) -> (usize, usize) {
    match dt {
        DataType::Null => (0, 1),
        DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float16
        | DataType::Float32
        | DataType::Float64
        | DataType::Timestamp(_, _)
        | DataType::Date32
        | DataType::Date64
        | DataType::Time32(_)
        | DataType::Time64(_)
        | DataType::Duration(_)
        | DataType::Interval(_)
        | DataType::FixedSizeBinary(_)
        | DataType::Decimal32(_, _)
        | DataType::Decimal64(_, _)
        | DataType::Decimal128(_, _)
        | DataType::Decimal256(_, _) => (2, 1),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => (3, 1),
        DataType::Utf8View | DataType::BinaryView => (4, 1),
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::ListView(child)
        | DataType::LargeListView(child)
        | DataType::Map(child, _) => {
            let (b, n) = count_fallback_buffers_and_nodes(child.data_type());
            (b.saturating_add(2), n.saturating_add(1))
        }
        DataType::FixedSizeList(child, _) => {
            let (b, n) = count_fallback_buffers_and_nodes(child.data_type());
            (b.saturating_add(1), n.saturating_add(1))
        }
        DataType::Struct(fields) => {
            let mut bufs = 1usize;
            let mut nodes = 1usize;
            for f in fields {
                let (b, n) = count_fallback_buffers_and_nodes(f.data_type());
                bufs = bufs.saturating_add(b);
                nodes = nodes.saturating_add(n);
            }
            (bufs, nodes)
        }
        DataType::Dictionary(_, val) => {
            let (b, n) = count_fallback_buffers_and_nodes(val);
            (b.saturating_add(2), n.saturating_add(1))
        }
        DataType::Union(fields, _) => {
            let mut bufs = 2usize;
            let mut nodes = 1usize;
            for (_, f) in fields.iter() {
                let (b, n) = count_fallback_buffers_and_nodes(f.data_type());
                bufs = bufs.saturating_add(b);
                nodes = nodes.saturating_add(n);
            }
            (bufs, nodes)
        }
        DataType::RunEndEncoded(run_ends, values) => {
            let (b1, n1) = count_fallback_buffers_and_nodes(run_ends.data_type());
            let (b2, n2) = count_fallback_buffers_and_nodes(values.data_type());
            (
                b1.saturating_add(b2).saturating_add(1),
                n1.saturating_add(n2).saturating_add(1),
            )
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{
        ArrayRef, Decimal128Array, DictionaryArray, Float16Array, Float32Array, Float64Array,
        Int32Array, Int64Array, ListArray, StructArray, TimestampNanosecondArray,
    };
    use arrow_buffer::{BooleanBuffer, OffsetBuffer, ScalarBuffer};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use std::sync::{Arc, Barrier};

    fn create_test_schema() -> Arc<ArrowSchema> {
        Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Int32, false),
        ]))
    }

    fn create_test_batch(num_rows: usize) -> RecordBatch {
        let schema = create_test_schema();
        let ids: Vec<i32> = (0..num_rows as i32).collect();
        let values: Vec<i32> = ids.iter().map(|id| id * 10).collect();
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(values)),
            ],
        )
        .unwrap()
    }

    #[test]
    fn oldest_blob_write_covers_only_puts_in_range() {
        let store = BatchStore::with_capacity(10);
        store.record_blob_write_millis(0, 300);
        // A failed insert leaves position 2 to the next put.
        store.record_blob_write_millis(2, 100);
        store.record_blob_write_millis(2, 200);
        store.record_blob_write_millis(5, 50);
        assert_eq!(store.oldest_blob_write_millis(0..2), Some(300));
        assert_eq!(store.oldest_blob_write_millis(1..5), Some(200));
        assert_eq!(store.oldest_blob_write_millis(0..6), Some(50));
        assert_eq!(store.oldest_blob_write_millis(3..5), None);
    }

    #[test]
    fn test_create_store() {
        let store = BatchStore::with_capacity(10);
        assert_eq!(store.capacity(), 10);
        assert_eq!(store.len(), 0);
        assert!(store.is_empty());
        assert!(!store.is_full());
        assert_eq!(store.remaining_capacity(), 10);
    }

    #[test]
    fn test_append_single() {
        let store = BatchStore::with_capacity(10);
        let batch = create_test_batch(100);

        let (id, row_offset, _size) = store.append(batch).unwrap();
        assert_eq!(id, 0);
        assert_eq!(row_offset, 0); // First batch starts at row 0
        assert_eq!(store.len(), 1);
        assert!(!store.is_empty());
        assert_eq!(store.total_rows(), 100);
    }

    #[test]
    fn test_append_multiple() {
        let store = BatchStore::with_capacity(10);

        let mut expected_row_offset = 0u64;
        for i in 0..5 {
            let num_rows = 10 * (i + 1);
            let batch = create_test_batch(num_rows);
            let (id, row_offset, _size) = store.append(batch).unwrap();
            assert_eq!(id, i);
            assert_eq!(row_offset, expected_row_offset);
            expected_row_offset += num_rows as u64;
        }

        assert_eq!(store.len(), 5);
        assert_eq!(store.total_rows(), 10 + 20 + 30 + 40 + 50);
    }

    #[test]
    fn test_capacity_limit() {
        let store = BatchStore::with_capacity(3);

        store.append(create_test_batch(10)).unwrap();
        store.append(create_test_batch(10)).unwrap();
        store.append(create_test_batch(10)).unwrap();

        assert!(store.is_full());
        assert_eq!(store.remaining_capacity(), 0);

        let result = store.append(create_test_batch(10));
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), StoreFull);
    }

    #[test]
    fn test_get_batch() {
        let store = BatchStore::with_capacity(10);

        let batch1 = create_test_batch(10);
        let batch2 = create_test_batch(20);

        store.append(batch1).unwrap();
        store.append(batch2).unwrap();

        let retrieved1 = store.get(0).unwrap();
        assert_eq!(retrieved1.num_rows, 10);
        assert_eq!(retrieved1.row_offset, 0);

        let retrieved2 = store.get(1).unwrap();
        assert_eq!(retrieved2.num_rows, 20);
        assert_eq!(retrieved2.row_offset, 10); // After first batch

        // Out of bounds
        assert!(store.get(2).is_none());
        assert!(store.get(100).is_none());
    }

    #[test]
    fn test_iter() {
        let store = BatchStore::with_capacity(10);

        for _ in 0..5 {
            store.append(create_test_batch(10)).unwrap();
        }

        let batches: Vec<_> = store.iter().collect();
        assert_eq!(batches.len(), 5);
    }

    #[test]
    fn test_visibility_filtering() {
        let store = BatchStore::with_capacity(10);

        store.append(create_test_batch(10)).unwrap(); // position 0
        store.append(create_test_batch(10)).unwrap(); // position 1
        store.append(create_test_batch(10)).unwrap(); // position 2
        store.append(create_test_batch(10)).unwrap(); // position 3
        store.append(create_test_batch(10)).unwrap(); // position 4

        // A count of N exposes the prefix [0, N).
        assert_eq!(store.visible_batch_positions(3), vec![0, 1, 2]);
        assert_eq!(store.visible_batch_positions(5), vec![0, 1, 2, 3, 4]);

        // A count of 0 exposes nothing. Under the old inclusive cursor this
        // case was indistinguishable from "batch 0 is visible", so every
        // memtable leaked its first batch before it was indexed or durable.
        assert!(store.visible_batch_positions(0).is_empty());

        // Beyond the committed range, clamp.
        assert_eq!(store.visible_batch_positions(99), vec![0, 1, 2, 3, 4]);
    }

    /// The zero of the visibility cursor must be unambiguous.
    ///
    /// `BatchStore::append` publishes `committed_len` on the put path, under the
    /// state lock, *before* the WAL flush that indexes the batch is even
    /// triggered — and that flush is a ~100ms S3 PUT on another task. So batch 0
    /// sits committed and readable for a full round-trip before it is indexed or
    /// durable. As an inclusive position, a cursor of 0 meant both "nothing is
    /// visible" and "batch 0 is visible", so every read arm backed by the batch
    /// store served that batch while the index-backed arms did not — the tiers
    /// actively disagreed. An exclusive count makes the state inexpressible.
    #[test]
    fn test_zero_cursor_hides_the_committed_but_unindexed_prefix() {
        let store = BatchStore::with_capacity(4);
        store.append(create_test_batch(10)).unwrap();
        store.append(create_test_batch(10)).unwrap();

        // Committed, but nothing indexed yet: every visibility query must agree
        // that there is nothing to read.
        assert!(store.visible_batches(0).is_empty());
        assert!(store.visible_batch_positions(0).is_empty());
        assert!(store.visible_record_batches(0).is_empty());
        assert!(store.visible_batches_with_offsets(0).is_empty());
        assert!(!store.is_batch_visible(0, 0));
        assert_eq!(store.max_visible_row(0), None);

        // The batches are there — they are simply not yet published.
        assert_eq!(store.len(), 2);

        // Indexing batch 0 publishes exactly batch 0.
        assert_eq!(store.visible_batches(1).len(), 1);
        assert!(store.is_batch_visible(0, 1));
        assert!(!store.is_batch_visible(1, 1));
        assert_eq!(store.max_visible_row(1), Some(9));
    }

    #[test]
    fn test_is_batch_visible() {
        let store = BatchStore::with_capacity(10);

        store.append(create_test_batch(10)).unwrap(); // position 0
        store.append(create_test_batch(10)).unwrap(); // position 1
        store.append(create_test_batch(10)).unwrap(); // position 2

        // A count of 0 means *nothing* is visible — including batch 0. As an
        // inclusive position this case was indistinguishable from "batch 0 is
        // visible", so a batch that was committed to the store but not yet
        // indexed or WAL-durable was readable for a full PUT round-trip.
        assert!(!store.is_batch_visible(0, 0));

        // Batch i is visible once the count exceeds i.
        assert!(store.is_batch_visible(0, 1));
        assert!(store.is_batch_visible(0, 2));
        assert!(!store.is_batch_visible(2, 1));
        assert!(!store.is_batch_visible(2, 2));
        assert!(store.is_batch_visible(2, 3));

        // Batch 3 doesn't exist
        assert!(!store.is_batch_visible(3, 10));
    }

    #[test]
    fn test_max_visible_row() {
        // (1) Empty store: no rows are visible at any count.
        let store = BatchStore::with_capacity(10);
        assert_eq!(store.max_visible_row(0), None);
        assert_eq!(store.max_visible_row(100), None);

        // Three batches → rows [0,10) [10,30) [30,60); row_offsets 0, 10, 30.
        store.append(create_test_batch(10)).unwrap(); // position 0
        store.append(create_test_batch(20)).unwrap(); // position 1
        store.append(create_test_batch(30)).unwrap(); // position 2

        // (2) A count of 0 means nothing is visible — not "batch 0 is visible".
        assert_eq!(store.max_visible_row(0), None);

        // (3) A count of N yields the inclusive last row of the prefix [0, N).
        assert_eq!(store.max_visible_row(1), Some(9)); // batch 0: 0..10
        assert_eq!(store.max_visible_row(2), Some(29)); // + batch 1: 10..30
        assert_eq!(store.max_visible_row(3), Some(59)); // + batch 2: 30..60

        // (4) A count beyond the committed range clamps to the last batch.
        assert_eq!(store.max_visible_row(100), Some(59));

        // (5) An empty leading batch contributes no rows, so a prefix covering
        // only it still yields None, while a later non-empty batch is reported.
        let store = BatchStore::with_capacity(10);
        store.append(create_test_batch(0)).unwrap(); // position 0: rows [0,0)
        store.append(create_test_batch(5)).unwrap(); // position 1: rows [0,5)
        assert_eq!(store.max_visible_row(1), None); // empty prefix → no rows
        assert_eq!(store.max_visible_row(2), Some(4)); // through batch 1
    }

    #[test]
    fn test_recommended_capacity() {
        // 64MB memtable, 64KB avg batch = 1024 batches * 1.2 = ~1228
        let cap = BatchStore::recommended_capacity(64 * 1024 * 1024);
        assert!(
            (1200..=1300).contains(&cap),
            "capacity should be around 1200, got {}",
            cap
        );

        // Very small memtable should get minimum capacity
        let cap = BatchStore::recommended_capacity(1024);
        assert_eq!(cap, 16); // minimum
    }

    #[test]
    fn test_estimated_size_is_slice_aware() {
        // A batch that is a zero-copy slice of a larger parent must contribute
        // only its own window to the estimate, not the whole shared buffer.
        // `get_array_memory_size` counts every buffer's full capacity regardless
        // of offset/length, so N slices tiling one parent each report the
        // parent's size and inflate the memtable estimate ~N×, tripping the
        // flush threshold far below the configured size.
        let chunk = 1_000;
        let num_slices = 100;
        let parent = create_test_batch(chunk * num_slices);

        // One window vs an equivalently-sized owned batch should track each
        // other; the buggy per-slice estimate would be ~num_slices× larger.
        let slice_est = StoredBatch::estimate_batch_size(&parent.slice(0, chunk));
        let owned_est = StoredBatch::estimate_batch_size(&create_test_batch(chunk));
        assert!(
            slice_est <= owned_est * 2,
            "slice estimate {slice_est} should track its own window (~{owned_est}), not the parent"
        );

        // End-to-end: tiling the parent with zero-copy slices must not multiply
        // the store's running estimate. Track what the old full-buffer behavior
        // would have summed to for contrast.
        let store = BatchStore::with_capacity(num_slices);
        let mut over_counting_sum = 0usize;
        for k in 0..num_slices {
            let s = parent.slice(k * chunk, chunk);
            over_counting_sum += s
                .columns()
                .iter()
                .map(|col| col.get_array_memory_size())
                .sum::<usize>()
                + std::mem::size_of::<RecordBatch>();
            store.append(s).unwrap();
        }

        // Two non-nullable Int32 columns → exactly 4 bytes/row/col of payload.
        let payload_bytes = num_slices * chunk * 2 * std::mem::size_of::<i32>();
        let estimated = store.row_bytes();
        assert!(
            estimated >= payload_bytes,
            "estimate {estimated} should cover the actual payload {payload_bytes}"
        );
        // The old behavior over-counts by ~num_slices×; the fix must be far
        // below it (generous 10× margin against struct/alignment overhead).
        assert!(
            estimated * 10 < over_counting_sum,
            "estimate {estimated} should be far below the over-counting sum {over_counting_sum}"
        );
    }

    /// `row_bytes` and `retained_bytes` answer different questions about the
    /// same slices, and a memory ceiling needs the second one.
    #[test]
    fn test_retained_bytes_counts_pinned_parents_once() {
        let chunk = 100_000;

        // Sixteen one-row slices, each off its own parent. The windows are
        // trivial, but every parent stays alive in full for as long as the
        // store does — this is the shape that lets a window-based ledger admit
        // an unbounded footprint.
        let distinct = BatchStore::with_capacity(16);
        for _ in 0..16 {
            distinct
                .append(create_test_batch(chunk).slice(0, 1))
                .unwrap();
        }
        // Two non-nullable Int32 columns.
        let parent_payload = 16 * chunk * 2 * std::mem::size_of::<i32>();
        assert!(
            distinct.retained_bytes() >= parent_payload,
            "retained {} must cover the {parent_payload} bytes of pinned parents",
            distinct.retained_bytes()
        );
        assert!(
            distinct.row_bytes() * 1_000 < distinct.retained_bytes(),
            "row_bytes {} measures the windows and is nowhere near the retained {}",
            distinct.row_bytes(),
            distinct.retained_bytes()
        );

        // Sixteen slices of *one* parent pin one allocation, so the ledger must
        // charge it once — the failure this shares with a naive full-capacity
        // sum, which would report ~16×.
        let parent = create_test_batch(chunk);
        let shared = BatchStore::with_capacity(16);
        for k in 0..16 {
            shared
                .append(parent.slice(k * (chunk / 16), chunk / 16))
                .unwrap();
        }
        assert!(
            shared.retained_bytes() * 8 < distinct.retained_bytes(),
            "one shared parent ({}) must not be charged like sixteen ({})",
            shared.retained_bytes(),
            distinct.retained_bytes()
        );
    }

    #[test]
    fn test_estimated_size_counts_view_data_buffers() {
        // Long Utf8View/BinaryView values live in variadic data buffers that
        // `get_slice_memory_size` ignores (returning ~16 * rows). The estimate
        // must include them, both for a top-level view column and for a view
        // array nested in a container, which is only reached via child_data
        // recursion.
        use arrow_array::{Array, ArrayRef, StringViewArray, StructArray};

        let num_rows = 1_000;
        // Each value exceeds the 12-byte inline limit, so it spills to a data buffer.
        let long_value = "x".repeat(64);
        let payload_bytes = num_rows * long_value.len();
        // What the slice-aware call alone reports: just the 16-byte view entries.
        let view_entries_only = num_rows * 16;

        let make_views = || {
            StringViewArray::from(
                (0..num_rows)
                    .map(|_| Some(long_value.as_str()))
                    .collect::<Vec<_>>(),
            )
        };
        let assert_covers = |batch: &RecordBatch| {
            let estimated = StoredBatch::estimate_batch_size(batch);
            assert!(
                estimated >= payload_bytes,
                "estimate {estimated} should cover the view data-buffer payload {payload_bytes}"
            );
            assert!(
                estimated > view_entries_only * 2,
                "estimate {estimated} must exceed the ~{view_entries_only}-byte view-entry-only undercount"
            );
        };

        // Top-level view column.
        let flat = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![Field::new(
                "s",
                DataType::Utf8View,
                false,
            )])),
            vec![Arc::new(make_views())],
        )
        .unwrap();
        assert_covers(&flat);

        // View nested inside a struct — reachable only through child_data recursion.
        let nested = StructArray::from(vec![(
            Arc::new(Field::new("s", DataType::Utf8View, false)),
            Arc::new(make_views()) as ArrayRef,
        )]);
        let nested = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![Field::new(
                "st",
                nested.data_type().clone(),
                false,
            )])),
            vec![Arc::new(nested)],
        )
        .unwrap();
        assert_covers(&nested);
    }

    #[test]
    fn test_estimated_size_counts_view_payload_once() {
        use arrow_array::builder::StringViewBuilder;

        let mut builder = StringViewBuilder::new();
        for _ in 0..100 {
            builder.append_value("x".repeat(64));
        }
        let views = builder.finish();
        let payload: usize = views.data_buffers().iter().map(|b| b.capacity()).sum();
        assert!(payload >= 6_400);
        let views = Arc::new(views) as ArrayRef;
        let item = Arc::new(Field::new("item", DataType::Utf8View, false));

        // The primary-key estimate passes flat columns through `ArrayData`.
        assert_eq!(
            StoredBatch::estimate_array_size(&views.to_data()),
            100 * 16 + payload
        );
        // A slice still pins every payload buffer.
        assert_eq!(
            StoredBatch::estimate_array_size(&views.slice(10, 5).to_data()),
            5 * 16 + payload
        );

        let in_struct: ArrayRef = Arc::new(StructArray::new(
            vec![item.clone()].into(),
            vec![views.clone()],
            None,
        ));
        let in_list: ArrayRef = Arc::new(ListArray::new(
            item,
            OffsetBuffer::new(vec![0, 40, 100].into()),
            views,
            None,
        ));
        for (array, expected) in [
            (in_struct, 100 * 16 + payload),
            // Two lists need three i32 offsets.
            (in_list, 3 * 4 + 100 * 16 + payload),
        ] {
            let batch = RecordBatch::try_from_iter([("c", array)]).unwrap();
            assert_eq!(
                StoredBatch::estimate_batch_size(&batch),
                std::mem::size_of::<RecordBatch>() + expected
            );
        }
    }

    #[test]
    fn test_to_vec() {
        let store = BatchStore::with_capacity(10);

        let batch1 = create_test_batch(10);
        let batch2 = create_test_batch(20);

        store.append(batch1).unwrap();
        store.append(batch2).unwrap();

        let vec = store.to_vec();
        assert_eq!(vec.len(), 2);
        assert_eq!(vec[0].num_rows(), 10);
        assert_eq!(vec[1].num_rows(), 20);
    }

    #[test]
    fn test_to_vec_reversed() {
        let store = BatchStore::with_capacity(10);

        // Create batches with identifiable values
        // batch1: ids [0, 1, 2, ..., 9], values [0, 10, 20, ..., 90]
        let batch1 = create_test_batch(10);
        // batch2: ids [0, 1, 2, ..., 4], values [0, 10, 20, 30, 40]
        let batch2 = create_test_batch(5);

        store.append(batch1).unwrap();
        store.append(batch2).unwrap();

        // Forward order: batches in insertion order, rows in original order
        let forward = store.to_vec();
        assert_eq!(forward.len(), 2);
        assert_eq!(forward[0].num_rows(), 10);
        assert_eq!(forward[1].num_rows(), 5);

        // Verify first row of first batch is id=0
        let ids = forward[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(ids.value(0), 0);
        assert_eq!(ids.value(9), 9);

        // Reversed order: batches in reverse order, rows within each batch also reversed
        let reversed = store.to_vec_reversed().unwrap();
        assert_eq!(reversed.len(), 2);
        assert_eq!(reversed[0].num_rows(), 5); // batch2 comes first
        assert_eq!(reversed[1].num_rows(), 10); // batch1 comes second

        // Verify batch2 rows are reversed: [4, 3, 2, 1, 0] instead of [0, 1, 2, 3, 4]
        let ids = reversed[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(ids.value(0), 4); // Was last, now first
        assert_eq!(ids.value(4), 0); // Was first, now last

        // Verify batch1 rows are reversed: [9, 8, ..., 0] instead of [0, 1, ..., 9]
        let ids = reversed[1]
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(ids.value(0), 9); // Was last, now first
        assert_eq!(ids.value(9), 0); // Was first, now last
    }

    #[test]
    fn test_iter_reversed() {
        let store = BatchStore::with_capacity(10);

        for i in 0..5 {
            store.append(create_test_batch(10 * (i + 1))).unwrap();
        }

        // Forward iteration: batch positions 0, 1, 2, 3, 4
        let forward: Vec<_> = store.iter().map(|b| b.batch_position).collect();
        assert_eq!(forward, vec![0, 1, 2, 3, 4]);

        // Reversed iteration: batch positions 4, 3, 2, 1, 0 (newest first)
        let reversed: Vec<_> = store.iter_reversed().map(|b| b.batch_position).collect();
        assert_eq!(reversed, vec![4, 3, 2, 1, 0]);

        // Verify row counts match
        let forward_rows: Vec<_> = store.iter().map(|b| b.num_rows).collect();
        let reversed_rows: Vec<_> = store.iter_reversed().map(|b| b.num_rows).collect();
        assert_eq!(forward_rows, vec![10, 20, 30, 40, 50]);
        assert_eq!(reversed_rows, vec![50, 40, 30, 20, 10]);
    }

    #[test]
    fn test_iter_reversed_empty() {
        let store = BatchStore::with_capacity(10);

        let reversed: Vec<_> = store.iter_reversed().collect();
        assert!(reversed.is_empty());
    }

    #[test]
    fn test_concurrent_readers() {
        use std::sync::Arc;
        use std::thread;

        let store = Arc::new(BatchStore::with_capacity(100));

        // Pre-populate with some batches
        for _ in 0..50 {
            store.append(create_test_batch(10)).unwrap();
        }

        // Spawn multiple reader threads
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let reader_store = store.clone();
                thread::spawn(move || {
                    for _ in 0..100 {
                        let len = reader_store.len();
                        assert_eq!(len, 50);

                        // Verify we can read all batches
                        for i in 0..len {
                            let batch = reader_store.get(i);
                            assert!(batch.is_some());
                            assert_eq!(batch.unwrap().num_rows, 10);
                        }

                        // Verify iterator
                        let count = reader_store.iter().count();
                        assert_eq!(count, 50);

                        thread::yield_now();
                    }
                })
            })
            .collect();

        for r in readers {
            r.join().unwrap();
        }
    }

    #[test]
    fn test_concurrent_writers_are_serialized() {
        const NUM_WRITERS: usize = 8;
        const BATCHES_PER_WRITER: usize = 50;
        let expected_batches = NUM_WRITERS * BATCHES_PER_WRITER;
        let store = Arc::new(BatchStore::with_capacity(expected_batches));
        let start = Arc::new(Barrier::new(NUM_WRITERS));

        let writers: Vec<_> = (0..NUM_WRITERS)
            .map(|_| {
                let writer_store = store.clone();
                let writer_start = start.clone();
                std::thread::spawn(move || {
                    writer_start.wait();
                    for _ in 0..BATCHES_PER_WRITER {
                        writer_store.append(create_test_batch(1)).unwrap();
                        std::thread::yield_now();
                    }
                })
            })
            .collect();

        for writer in writers {
            writer.join().unwrap();
        }

        assert_eq!(store.len(), expected_batches);
        assert_eq!(store.total_rows(), expected_batches);
        let mut expected_row_offset = 0;
        for (batch_position, batch) in store.iter().enumerate() {
            assert_eq!(batch.batch_position, batch_position);
            assert_eq!(batch.row_offset, expected_row_offset);
            expected_row_offset += batch.num_rows as u64;
        }
    }

    #[test]
    fn test_append_batches() {
        let store = BatchStore::with_capacity(10);

        let batches: Vec<_> = (0..5).map(|i| create_test_batch(10 * (i + 1))).collect();
        let results = store.append_batches(batches).unwrap();

        assert_eq!(results.len(), 5);
        assert_eq!(store.len(), 5);

        // Check batch positions are sequential
        for (i, (batch_pos, _, _)) in results.iter().enumerate() {
            assert_eq!(*batch_pos, i);
        }

        // Check row offsets are cumulative
        assert_eq!(results[0].1, 0); // First batch starts at 0
        assert_eq!(results[1].1, 10); // After 10 rows
        assert_eq!(results[2].1, 30); // After 10 + 20 rows
        assert_eq!(results[3].1, 60); // After 10 + 20 + 30 rows
        assert_eq!(results[4].1, 100); // After 10 + 20 + 30 + 40 rows

        // Check total rows
        assert_eq!(store.total_rows(), 10 + 20 + 30 + 40 + 50);
    }

    #[test]
    fn test_append_batches_capacity_check() {
        let store = BatchStore::with_capacity(3);

        // Append 2 batches, should succeed
        let batches: Vec<_> = (0..2).map(|_| create_test_batch(10)).collect();
        store.append_batches(batches).unwrap();
        assert_eq!(store.len(), 2);

        // Try to append 2 more, should fail (only 1 slot left)
        let batches: Vec<_> = (0..2).map(|_| create_test_batch(10)).collect();
        let result = store.append_batches(batches);
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), StoreFull);

        // Store should be unchanged
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn test_append_batches_empty() {
        let store = BatchStore::with_capacity(10);

        let results = store.append_batches(vec![]).unwrap();
        assert!(results.is_empty());
        assert_eq!(store.len(), 0);
    }

    #[test]
    fn test_concurrent_read_write() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::thread;

        let store = Arc::new(BatchStore::with_capacity(200));
        let done = Arc::new(AtomicBool::new(false));

        // Writer thread (single writer)
        let writer_store = store.clone();
        let writer_done = done.clone();
        let writer = thread::spawn(move || {
            for _ in 0..100 {
                writer_store.append(create_test_batch(10)).unwrap();
                thread::yield_now();
            }
            writer_done.store(true, Ordering::Release);
        });

        // Reader threads (concurrent readers)
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let reader_store = store.clone();
                let reader_done = done.clone();
                thread::spawn(move || {
                    while !reader_done.load(Ordering::Acquire) {
                        let len = reader_store.len();

                        // Every batch we can see should be valid
                        for i in 0..len {
                            let batch = reader_store.get(i);
                            assert!(batch.is_some());
                        }

                        thread::yield_now();
                    }

                    // Final check - should see all 100 batches
                    assert_eq!(reader_store.len(), 100);
                })
            })
            .collect();

        writer.join().unwrap();
        for r in readers {
            r.join().unwrap();
        }
    }

    // =========================================================================
    // Task 8: merged accounting equivalence tests
    // =========================================================================

    fn reference_estimate_batch(batch: &RecordBatch) -> usize {
        batch
            .columns()
            .iter()
            .map(|col| StoredBatch::estimate_array_size(&col.to_data()))
            .sum::<usize>()
            + std::mem::size_of::<RecordBatch>()
    }

    fn reference_retained_bytes(batches: &[RecordBatch]) -> usize {
        fn charge(buffer: &Buffer, seen: &mut std::collections::HashSet<usize>, total: &mut usize) {
            if seen.insert(buffer.data_ptr().as_ptr() as usize) {
                *total += buffer.capacity().max(buffer.len());
            }
        }
        fn walk(data: &ArrayData, seen: &mut std::collections::HashSet<usize>, total: &mut usize) {
            for buffer in data.buffers() {
                charge(buffer, seen, total);
            }
            if let Some(nulls) = data.nulls() {
                charge(nulls.buffer(), seen, total);
            }
            for child in data.child_data() {
                walk(child, seen, total);
            }
        }
        let mut seen = std::collections::HashSet::new();
        let mut total = 0;
        for batch in batches {
            for column in batch.columns() {
                walk(&column.to_data(), &mut seen, &mut total);
            }
        }
        total
    }

    fn named_column(name: &str, array: ArrayRef) -> (Field, ArrayRef) {
        let field = Field::new(name, array.data_type().clone(), true);
        (field, array)
    }

    fn mixed_type_batch(rows: usize) -> RecordBatch {
        let f16_values: Vec<half::f16> = (0..rows).map(|i| half::f16::from_f32(i as f32)).collect();
        let timestamp = TimestampNanosecondArray::from(
            (0..rows)
                .map(|i| Some(i as i64 * 1_000))
                .collect::<Vec<_>>(),
        )
        .with_timezone("UTC");
        let decimal = Decimal128Array::from(
            (0..rows)
                .map(|i| Some((i as i128 + 1) * 1_000))
                .collect::<Vec<_>>(),
        )
        .with_precision_and_scale(38, 10)
        .unwrap();
        let utf8_values: Vec<String> = (0..rows).map(|i| format!("utf8-{i}")).collect();
        let utf8 = StringArray::from(
            utf8_values
                .iter()
                .enumerate()
                .map(|(i, s)| (i % 3 != 1).then_some(s.as_str()))
                .collect::<Vec<_>>(),
        );
        let large_utf8 = LargeStringArray::from(
            utf8_values
                .iter()
                .map(|s| Some(s.as_str()))
                .collect::<Vec<_>>(),
        );
        let binary_values: Vec<Vec<u8>> = (0..rows)
            .map(|i| vec![b'a' + (i % 26) as u8; i % 5 + 1])
            .collect();
        let binary = BinaryArray::from(
            binary_values
                .iter()
                .map(|b| Some(b.as_slice()))
                .collect::<Vec<_>>(),
        );
        let large_binary = LargeBinaryArray::from(
            binary_values
                .iter()
                .map(|b| Some(b.as_slice()))
                .collect::<Vec<_>>(),
        );
        let view_values: Vec<String> = (0..rows)
            .map(|i| {
                if i % 2 == 0 {
                    format!("s{i}")
                } else {
                    format!("long-inline-bypass-{i:04}-{}", "x".repeat(40))
                }
            })
            .collect();
        let utf8_view = StringViewArray::from(
            view_values
                .iter()
                .map(|s| Some(s.as_str()))
                .collect::<Vec<_>>(),
        );
        let view_bin_values: Vec<Vec<u8>> = (0..rows)
            .map(|i| {
                if i % 2 == 0 {
                    vec![b'z'; 4]
                } else {
                    vec![b'z'; 64]
                }
            })
            .collect();
        let binary_view = BinaryViewArray::from(
            view_bin_values
                .iter()
                .map(|b| Some(b.as_slice()))
                .collect::<Vec<_>>(),
        );
        let bool_values: Vec<Option<bool>> = (0..rows)
            .map(|i| if i % 4 == 1 { None } else { Some(i % 2 == 0) })
            .collect();
        let fsl_values = Float32Array::from((0..rows * 32).map(|i| i as f32).collect::<Vec<_>>());
        let fsl_nulls = if rows == 0 {
            None
        } else {
            Some(NullBuffer::new(BooleanBuffer::from(
                (0..rows).map(|i| i % 4 != 1).collect::<Vec<_>>(),
            )))
        };
        let fsl = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            32,
            Arc::new(fsl_values),
            fsl_nulls,
        );

        // FixedSizeList whose child is a Struct: exercises the whole-column
        // `to_data()` fallback triggered from inside a FixedSizeList.
        let child_rows = rows * 4;
        let struct_child_fields: arrow_schema::Fields = vec![
            Arc::new(Field::new("a", DataType::Int32, true)),
            Arc::new(Field::new("b", DataType::Utf8, true)),
        ]
        .into();
        let struct_child_utf8: Vec<String> = (0..child_rows).map(|i| format!("v{i}")).collect();
        let struct_child = StructArray::new(
            struct_child_fields.clone(),
            vec![
                Arc::new(Int32Array::from(
                    (0..child_rows).map(|i| i as i32).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(
                    struct_child_utf8
                        .iter()
                        .map(|s| Some(s.as_str()))
                        .collect::<Vec<_>>(),
                )),
            ],
            None,
        );
        let fsl_struct = FixedSizeListArray::new(
            Arc::new(Field::new(
                "item",
                DataType::Struct(struct_child_fields),
                true,
            )),
            4,
            Arc::new(struct_child),
            None,
        );

        let list_offsets: Vec<i32> = (0..=rows).map(|i| (i * 2) as i32).collect();
        let list = ListArray::new(
            Arc::new(Field::new("item", DataType::Int32, true)),
            OffsetBuffer::new(ScalarBuffer::from(list_offsets)),
            Arc::new(Int32Array::from(
                (0..rows * 2).map(|i| i as i32).collect::<Vec<_>>(),
            )),
            None,
        );

        let struct_fields: arrow_schema::Fields = vec![
            Arc::new(Field::new("x", DataType::Int32, true)),
            Arc::new(Field::new("s", DataType::Utf8View, true)),
        ]
        .into();
        let struct_utf8: Vec<String> = (0..rows)
            .map(|i| format!("struct-view-value-{i:04}-{}", "q".repeat(24)))
            .collect();
        let struct_array = StructArray::new(
            struct_fields,
            vec![
                Arc::new(Int32Array::from(
                    (0..rows).map(|i| i as i32).collect::<Vec<_>>(),
                )),
                Arc::new(StringViewArray::from(
                    struct_utf8
                        .iter()
                        .map(|s| Some(s.as_str()))
                        .collect::<Vec<_>>(),
                )),
            ],
            None,
        );

        let dictionary = DictionaryArray::<arrow_array::types::Int32Type>::try_new(
            Int32Array::from((0..rows).map(|i| (i % 3) as i32).collect::<Vec<_>>()),
            Arc::new(StringArray::from(vec!["alpha", "beta", "gamma"])),
        )
        .unwrap();

        let columns = vec![
            named_column(
                "i32",
                Arc::new(Int32Array::from(
                    (0..rows).map(|i| i as i32).collect::<Vec<_>>(),
                )),
            ),
            named_column(
                "i64",
                Arc::new(Int64Array::from(
                    (0..rows).map(|i| i as i64 * 7).collect::<Vec<_>>(),
                )),
            ),
            named_column(
                "f32",
                Arc::new(Float32Array::from(
                    (0..rows).map(|i| i as f32 + 0.5).collect::<Vec<_>>(),
                )),
            ),
            named_column(
                "f64",
                Arc::new(Float64Array::from(
                    (0..rows).map(|i| i as f64 + 0.25).collect::<Vec<_>>(),
                )),
            ),
            named_column("f16", Arc::new(Float16Array::from(f16_values))),
            named_column("bool", Arc::new(BooleanArray::from(bool_values))),
            named_column("ts", Arc::new(timestamp)),
            named_column("dec", Arc::new(decimal)),
            named_column("utf8", Arc::new(utf8)),
            named_column("large_utf8", Arc::new(large_utf8)),
            named_column("binary", Arc::new(binary)),
            named_column("large_binary", Arc::new(large_binary)),
            named_column("utf8_view", Arc::new(utf8_view)),
            named_column("binary_view", Arc::new(binary_view)),
            named_column("fsl", Arc::new(fsl)),
            named_column("fsl_struct", Arc::new(fsl_struct)),
            named_column("list", Arc::new(list)),
            named_column("struct", Arc::new(struct_array)),
            named_column("dict", Arc::new(dictionary)),
        ];
        let schema = Arc::new(ArrowSchema::new(
            columns
                .iter()
                .map(|(field, _)| field.clone())
                .collect::<Vec<_>>(),
        ));
        RecordBatch::try_new(
            schema,
            columns.into_iter().map(|(_, array)| array).collect(),
        )
        .unwrap()
    }

    /// Every column carries an explicit, all-valid `NullBuffer`
    /// (`null_count == 0`), which `to_data()` drops from its `ArrayData`.
    fn all_valid_nulls_batch(rows: usize) -> RecordBatch {
        let all_valid = || Some(NullBuffer::new_valid(rows));
        let i32_array = Int32Array::new(
            ScalarBuffer::from((0..rows).map(|i| i as i32).collect::<Vec<_>>()),
            all_valid(),
        );
        let bool_array = BooleanArray::new(
            BooleanBuffer::from((0..rows).map(|i| i % 2 == 0).collect::<Vec<_>>()),
            all_valid(),
        );
        let strings: Vec<String> = (0..rows).map(|i| format!("value-{i}")).collect();
        let offsets = OffsetBuffer::<i32>::from_lengths(strings.iter().map(|s| s.len()));
        let bytes: Vec<u8> = strings.iter().flat_map(|s| s.bytes()).collect();
        let utf8_array = StringArray::new(offsets, Buffer::from(bytes), all_valid());

        let view_values: Vec<String> = (0..rows)
            .map(|i| format!("long-explicit-nulls-{i:04}-{}", "v".repeat(30)))
            .collect();
        let base_view = StringViewArray::from(
            view_values
                .iter()
                .map(|s| Some(s.as_str()))
                .collect::<Vec<_>>(),
        );
        let view_array = StringViewArray::new(
            base_view.views().clone(),
            base_view.data_buffers().to_vec(),
            all_valid(),
        );

        let list_offsets: Vec<i32> = (0..=rows).map(|i| (i * 2) as i32).collect();
        let list_array = ListArray::new(
            Arc::new(Field::new("item", DataType::Int32, true)),
            OffsetBuffer::new(ScalarBuffer::from(list_offsets)),
            Arc::new(Int32Array::from(
                (0..rows * 2).map(|i| i as i32).collect::<Vec<_>>(),
            )),
            all_valid(),
        );
        let fsl_array = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            8,
            Arc::new(Float32Array::from(
                (0..rows * 8).map(|i| i as f32).collect::<Vec<_>>(),
            )),
            all_valid(),
        );
        let dict_keys = Int32Array::new(
            ScalarBuffer::from((0..rows).map(|i| (i % 2) as i32).collect::<Vec<_>>()),
            all_valid(),
        );
        let dict_array = DictionaryArray::<arrow_array::types::Int32Type>::try_new(
            dict_keys,
            Arc::new(StringArray::from(vec!["a", "b"])),
        )
        .unwrap();
        let struct_fields: arrow_schema::Fields = vec![
            Arc::new(Field::new("a", DataType::Int32, true)),
            Arc::new(Field::new("b", DataType::Utf8, true)),
        ]
        .into();
        let struct_array = StructArray::new(
            struct_fields,
            vec![
                Arc::new(Int32Array::from(
                    (0..rows).map(|i| i as i32).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(
                    (0..rows)
                        .map(|i| Some(format!("row-{i}")))
                        .collect::<Vec<_>>(),
                )),
            ],
            all_valid(),
        );

        let columns = vec![
            named_column("i32", Arc::new(i32_array)),
            named_column("bool", Arc::new(bool_array)),
            named_column("utf8", Arc::new(utf8_array)),
            named_column("utf8_view", Arc::new(view_array)),
            named_column("list", Arc::new(list_array)),
            named_column("fsl", Arc::new(fsl_array)),
            named_column("dict", Arc::new(dict_array)),
            named_column("struct", Arc::new(struct_array)),
        ];
        let schema = Arc::new(ArrowSchema::new(
            columns
                .iter()
                .map(|(field, _)| field.clone())
                .collect::<Vec<_>>(),
        ));
        RecordBatch::try_new(
            schema,
            columns.into_iter().map(|(_, array)| array).collect(),
        )
        .unwrap()
    }

    fn assert_accounting_matches_reference(batch: &RecordBatch) {
        let expected = reference_estimate_batch(batch);
        assert_eq!(
            StoredBatch::estimate_batch_size(batch),
            expected,
            "estimate_batch_size diverged from to_data reference"
        );
        let stored = StoredBatch::new(batch.clone(), 0, 0);
        assert_eq!(
            stored.estimated_size, expected,
            "StoredBatch::new estimated_size diverged"
        );

        let store = BatchStore::with_capacity(1);
        let (_, _, appended) = store.append(batch.clone()).unwrap();
        assert_eq!(appended, expected, "append reported size diverged");
        assert_eq!(store.row_bytes(), expected);
        assert_eq!(
            store.retained_bytes(),
            reference_retained_bytes(std::slice::from_ref(batch)),
            "retained_bytes diverged for one batch"
        );
    }

    #[test]
    fn test_accounting_matches_to_data_reference_across_types() {
        for rows in [0usize, 8] {
            assert_accounting_matches_reference(&mixed_type_batch(rows));
            assert_accounting_matches_reference(&all_valid_nulls_batch(rows));
        }

        let parent = mixed_type_batch(8);
        for (offset, len) in [(0, 8), (0, 0), (2, 4), (7, 1), (3, 0), (5, 2)] {
            assert_accounting_matches_reference(&parent.slice(offset, len));
        }

        let nulls_parent = all_valid_nulls_batch(5);
        for (offset, len) in [(0, 5), (1, 3), (4, 0)] {
            assert_accounting_matches_reference(&nulls_parent.slice(offset, len));
        }
    }

    #[test]
    fn test_accounting_matches_to_data_reference_for_slices_and_mixed_appends() {
        let parent = mixed_type_batch(8);
        let slices = vec![
            parent.slice(0, 8),
            parent.slice(1, 4),
            parent.slice(3, 0),
            parent.slice(4, 1),
            parent.slice(2, 6),
        ];

        // Shared-parent slices: windows sum into row_bytes while the pinned
        // parent allocations are charged once into retained_bytes.
        let store = BatchStore::with_capacity(slices.len());
        let mut expected_row_bytes = 0;
        for slice in &slices {
            expected_row_bytes += reference_estimate_batch(slice);
            store.append(slice.clone()).unwrap();
        }
        assert_eq!(store.len(), slices.len());
        assert_eq!(store.row_bytes(), expected_row_bytes);
        for (i, slice) in slices.iter().enumerate() {
            assert_eq!(
                store.get(i).unwrap().estimated_size,
                reference_estimate_batch(slice)
            );
        }
        assert_eq!(
            store.retained_bytes(),
            reference_retained_bytes(&slices),
            "shared parent buffers must be charged once"
        );
        assert!(
            store.retained_bytes() < store.row_bytes(),
            "one-row slices overcount windows while sharing one parent allocation"
        );

        // Mix append and append_batches, including the all-valid NullBuffer
        // batch, and verify running totals stay byte-identical to the old
        // independent formulas.
        let nulls_batch = all_valid_nulls_batch(5);
        let empty_batch = mixed_type_batch(0);
        let sequence = vec![
            parent.slice(0, 2),
            parent.slice(2, 3),
            parent.slice(3, 0),
            nulls_batch.clone(),
            nulls_batch.slice(1, 3),
            empty_batch,
        ];
        let mixed_store = BatchStore::with_capacity(sequence.len());
        mixed_store.append(sequence[0].clone()).unwrap();
        mixed_store
            .append_batches(vec![sequence[1].clone(), sequence[2].clone()])
            .unwrap();
        mixed_store.append(sequence[3].clone()).unwrap();
        mixed_store
            .append_batches(vec![sequence[4].clone(), sequence[5].clone()])
            .unwrap();

        assert_eq!(mixed_store.len(), sequence.len());
        let expected_row_bytes: usize = sequence.iter().map(reference_estimate_batch).sum();
        let expected_rows: usize = sequence.iter().map(|batch| batch.num_rows()).sum();
        assert_eq!(mixed_store.row_bytes(), expected_row_bytes);
        assert_eq!(mixed_store.total_rows(), expected_rows);
        for (i, batch) in sequence.iter().enumerate() {
            let stored = mixed_store.get(i).unwrap();
            assert_eq!(stored.batch_position, i);
            assert_eq!(stored.num_rows, batch.num_rows());
            assert_eq!(stored.estimated_size, reference_estimate_batch(batch));
        }
        assert_eq!(
            mixed_store.retained_bytes(),
            reference_retained_bytes(&sequence),
            "mixed append/append_batches retained ledger diverged"
        );
    }
}
