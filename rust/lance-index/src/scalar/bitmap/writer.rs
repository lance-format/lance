// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

/// Contiguous key accumulator for [`BitmapBatchWriter`].
///
/// Variable-width string/binary types write directly into Arrow builders so
/// high-cardinality builds avoid per-key heap allocations and the flush-time
/// copy of `ScalarValue::iter_to_array`. Fixed-width and composite scalars stay
/// in `Vec<ScalarValue>` and charge `ScalarValue::size()` directly.
pub(super) enum BitmapKeyBuffer {
    Utf8(StringBuilder),
    LargeUtf8(LargeStringBuilder),
    Utf8View(StringViewBuilder),
    Binary(BinaryBuilder),
    LargeBinary(LargeBinaryBuilder),
    BinaryView(BinaryViewBuilder),
    Generic(Vec<ScalarValue>),
}

impl BitmapKeyBuffer {
    pub(super) fn new(value_type: &DataType) -> Self {
        match value_type {
            DataType::Utf8 => Self::Utf8(StringBuilder::new()),
            DataType::LargeUtf8 => Self::LargeUtf8(LargeStringBuilder::new()),
            DataType::Utf8View => Self::Utf8View(StringViewBuilder::new()),
            DataType::Binary => Self::Binary(BinaryBuilder::new()),
            DataType::LargeBinary => Self::LargeBinary(LargeBinaryBuilder::new()),
            DataType::BinaryView => Self::BinaryView(BinaryViewBuilder::new()),
            _ => Self::Generic(Vec::new()),
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        match self {
            Self::Utf8(b) => b.is_empty(),
            Self::LargeUtf8(b) => b.is_empty(),
            Self::Utf8View(b) => b.is_empty(),
            Self::Binary(b) => b.is_empty(),
            Self::LargeBinary(b) => b.is_empty(),
            Self::BinaryView(b) => b.is_empty(),
            Self::Generic(v) => v.is_empty(),
        }
    }

    pub(super) fn check_single_entry_fits(&self, key: &ScalarValue) -> Result<()> {
        match (self, key) {
            (Self::Utf8(_), ScalarValue::Utf8(Some(s))) if s.len() > i32::MAX as usize => {
                Err(Error::internal(format!(
                    "bitmap Utf8 key length ({} bytes) exceeds Arrow Utf8 i32 offset limit",
                    s.len()
                )))
            }
            (Self::Binary(_), ScalarValue::Binary(Some(b))) if b.len() > i32::MAX as usize => {
                Err(Error::internal(format!(
                    "bitmap Binary key length ({} bytes) exceeds Arrow Binary i32 offset limit",
                    b.len()
                )))
            }
            _ => Ok(()),
        }
    }

    pub(super) fn would_overflow_i32(&self, key: &ScalarValue) -> bool {
        match (self, key) {
            (Self::Utf8(b), ScalarValue::Utf8(Some(s))) => {
                b.values_slice().len().saturating_add(s.len()) > i32::MAX as usize
            }
            (Self::Binary(b), ScalarValue::Binary(Some(v))) => {
                b.values_slice().len().saturating_add(v.len()) > i32::MAX as usize
            }
            _ => false,
        }
    }

    pub(super) fn entry_bytes(&self, key: &ScalarValue) -> Result<usize> {
        match (self, key) {
            (Self::Utf8(_), ScalarValue::Utf8(opt)) => Ok(opt
                .as_ref()
                .map_or(0, String::len)
                .saturating_add(std::mem::size_of::<i32>() + 1)),
            (Self::LargeUtf8(_), ScalarValue::LargeUtf8(opt)) => Ok(opt
                .as_ref()
                .map_or(0, String::len)
                .saturating_add(std::mem::size_of::<i64>() + 1)),
            (Self::Utf8View(_), ScalarValue::Utf8View(opt)) => {
                let out_of_line = opt
                    .as_ref()
                    .map_or(0, |s| if s.len() > 12 { s.len() } else { 0 });
                Ok(std::mem::size_of::<u128>()
                    .saturating_add(out_of_line)
                    .saturating_add(1))
            }
            (Self::Binary(_), ScalarValue::Binary(opt)) => Ok(opt
                .as_ref()
                .map_or(0, Vec::len)
                .saturating_add(std::mem::size_of::<i32>() + 1)),
            (Self::LargeBinary(_), ScalarValue::LargeBinary(opt)) => Ok(opt
                .as_ref()
                .map_or(0, Vec::len)
                .saturating_add(std::mem::size_of::<i64>() + 1)),
            (Self::BinaryView(_), ScalarValue::BinaryView(opt)) => {
                let out_of_line = opt
                    .as_ref()
                    .map_or(0, |b| if b.len() > 12 { b.len() } else { 0 });
                Ok(std::mem::size_of::<u128>()
                    .saturating_add(out_of_line)
                    .saturating_add(1))
            }
            (Self::Generic(_), _) => Ok(key.size()),
            (_, other) => Err(Error::internal(format!(
                "bitmap writer key type mismatch: unexpected scalar value {other:?}"
            ))),
        }
    }

    pub(super) fn push(&mut self, key: ScalarValue) -> Result<()> {
        const EXACT_RESERVE_THRESHOLD: usize = 1024 * 1024;
        match (self, key) {
            (Self::Utf8(b), ScalarValue::Utf8(opt)) => {
                if b.is_empty()
                    && let Some(s) = opt.as_deref()
                    && s.len() >= EXACT_RESERVE_THRESHOLD
                {
                    *b = StringBuilder::with_capacity(1, s.len());
                }
                b.append_option(opt.as_deref());
            }
            (Self::LargeUtf8(b), ScalarValue::LargeUtf8(opt)) => {
                if b.is_empty()
                    && let Some(s) = opt.as_deref()
                    && s.len() >= EXACT_RESERVE_THRESHOLD
                {
                    *b = LargeStringBuilder::with_capacity(1, s.len());
                }
                b.append_option(opt.as_deref());
            }
            (Self::Utf8View(b), ScalarValue::Utf8View(opt)) => b.append_option(opt.as_deref()),
            (Self::Binary(b), ScalarValue::Binary(opt)) => {
                if b.is_empty()
                    && let Some(v) = opt.as_deref()
                    && v.len() >= EXACT_RESERVE_THRESHOLD
                {
                    *b = BinaryBuilder::with_capacity(1, v.len());
                }
                b.append_option(opt.as_deref());
            }
            (Self::LargeBinary(b), ScalarValue::LargeBinary(opt)) => {
                if b.is_empty()
                    && let Some(v) = opt.as_deref()
                    && v.len() >= EXACT_RESERVE_THRESHOLD
                {
                    *b = LargeBinaryBuilder::with_capacity(1, v.len());
                }
                b.append_option(opt.as_deref());
            }
            (Self::BinaryView(b), ScalarValue::BinaryView(opt)) => b.append_option(opt.as_deref()),
            (Self::Generic(v), key) => v.push(key),
            (_, other) => {
                return Err(Error::internal(format!(
                    "bitmap writer key type mismatch: unexpected scalar value {other:?}"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn finish(&mut self) -> Result<ArrayRef> {
        let array: ArrayRef = match self {
            Self::Utf8(b) => Arc::new(b.finish()),
            Self::LargeUtf8(b) => Arc::new(b.finish()),
            Self::Utf8View(b) => Arc::new(b.finish()),
            Self::Binary(b) => Arc::new(b.finish()),
            Self::LargeBinary(b) => Arc::new(b.finish()),
            Self::BinaryView(b) => Arc::new(b.finish()),
            Self::Generic(v) => ScalarValue::iter_to_array(std::mem::take(v))?,
        };
        Ok(array)
    }
}

/// Unified single-reservation live-memory ledger for Bitmap builds, merges,
/// and remaps. Tracks exact simultaneous live bytes across all 4 components:
/// `writer_bytes + posting_builder_bytes + reader_batch_bytes + transient_merge_bytes`.
struct BitmapMemoryLedger {
    reservation: ScalarBuildReservation,
    stats: Arc<ScalarMemoryStats>,
    writer_bytes: usize,
    posting_builder_bytes: usize,
    reader_batch_bytes: usize,
    transient_merge_bytes: usize,
}

impl BitmapMemoryLedger {
    fn new(pool: Arc<dyn MemoryPool>, stats: Arc<ScalarMemoryStats>) -> Self {
        Self {
            reservation: ScalarBuildReservation::new(
                pool,
                "BitmapIndexBuilder",
                Arc::clone(&stats),
            ),
            stats,
            writer_bytes: 0,
            posting_builder_bytes: 0,
            reader_batch_bytes: 0,
            transient_merge_bytes: 0,
        }
    }

    fn total_bytes(&self) -> usize {
        self.writer_bytes
            .saturating_add(self.posting_builder_bytes)
            .saturating_add(self.reader_batch_bytes)
            .saturating_add(self.transient_merge_bytes)
    }

    fn assert_invariants(&self) {
        debug_assert_eq!(self.total_bytes(), self.reservation.size());
    }

    fn try_grow_writer(&mut self, delta: usize) -> std::result::Result<(), Error> {
        if delta == 0 {
            return Ok(());
        }
        self.reservation.try_grow(delta)?;
        self.writer_bytes = self.writer_bytes.saturating_add(delta);
        self.assert_invariants();
        Ok(())
    }

    fn grow_oversize_writer(&mut self, delta: usize) {
        if delta == 0 {
            return;
        }
        self.reservation.grow_oversize(delta);
        self.writer_bytes = self.writer_bytes.saturating_add(delta);
        self.assert_invariants();
    }

    fn shrink_writer(&mut self, delta: usize) {
        let actual = delta.min(self.writer_bytes);
        if actual == 0 {
            return;
        }
        self.writer_bytes -= actual;
        self.reservation.shrink(actual);
        self.assert_invariants();
    }

    fn try_grow_reader(&mut self, delta: usize) -> std::result::Result<(), Error> {
        if delta == 0 {
            return Ok(());
        }
        self.reservation.try_grow(delta)?;
        self.reader_batch_bytes = self.reader_batch_bytes.saturating_add(delta);
        self.assert_invariants();
        Ok(())
    }

    fn grow_oversize_reader(&mut self, delta: usize) {
        if delta == 0 {
            return;
        }
        self.reservation.grow_oversize(delta);
        self.reader_batch_bytes = self.reader_batch_bytes.saturating_add(delta);
        self.assert_invariants();
    }

    fn shrink_reader(&mut self, delta: usize) {
        let actual = delta.min(self.reader_batch_bytes);
        if actual == 0 {
            return;
        }
        self.reader_batch_bytes -= actual;
        self.reservation.shrink(actual);
        self.assert_invariants();
    }

    fn free_all(&mut self) {
        self.writer_bytes = 0;
        self.posting_builder_bytes = 0;
        self.reader_batch_bytes = 0;
        self.transient_merge_bytes = 0;
        self.reservation.free();
    }
}

/// Buffers serialized (key, bitmap) pairs into contiguous Arrow builders and
/// flushes them as record batches to the index file once they reach
/// `max_buffered_bytes` or `MemoryPool::try_grow` signals pressure.
pub struct BitmapBatchWriter {
    file: Box<dyn crate::scalar::IndexWriter>,
    keys: BitmapKeyBuffer,
    bitmaps_builder: BinaryBuilder,
    bytes: usize,
    num_bitmaps: usize,
    max_buffered_bytes: usize,
    trim_on_flush: bool,
    ledger: BitmapMemoryLedger,
    /// Record batches handed to `file` so far, so tests can assert the writer
    /// actually flushed rather than buffering everything.
    #[cfg(test)]
    batches_written: usize,
    /// Global-buffer keys and the buffer index each was written to. Recorded
    /// as file metadata at finish so readers can find them.
    buffer_indices: HashMap<String, String>,
}

impl BitmapBatchWriter {
    pub(super) fn new(
        file: Box<dyn crate::scalar::IndexWriter>,
        value_type: &DataType,
        pool: Arc<dyn MemoryPool>,
        stats: Arc<ScalarMemoryStats>,
    ) -> Self {
        Self {
            file,
            keys: BitmapKeyBuffer::new(value_type),
            bitmaps_builder: BinaryBuilder::new(),
            bytes: 0,
            num_bitmaps: 0,
            max_buffered_bytes: MAX_BUFFERED_BYTES,
            trim_on_flush: false,
            ledger: BitmapMemoryLedger::new(pool, stats),
            #[cfg(test)]
            batches_written: 0,
            buffer_indices: HashMap::new(),
        }
    }

    pub(super) fn with_max_buffered_bytes(mut self, bytes: usize) -> Self {
        self.max_buffered_bytes = bytes.min(MAX_BUFFERED_BYTES);
        self
    }

    pub(super) fn with_trim_on_flush(mut self, trim: bool) -> Self {
        self.trim_on_flush = trim;
        self
    }

    pub(super) fn memory_pool(&self) -> Arc<dyn MemoryPool> {
        self.ledger.reservation.pool().clone()
    }

    #[cfg(test)]
    pub fn batches_written(&self) -> usize {
        self.batches_written
    }

    /// Single reactive admission policy shared by posting-builder and
    /// transient-merge accounting: try strict `try_grow`, else flush buffered
    /// writer entries, else evict `OldSegments` LRU windows, else grant oversize
    /// only for a strictly indivisible single-item allocation.
    pub(super) async fn reserve_delta_with_evict(
        &mut self,
        delta: usize,
        old: Option<&mut OldSegments<'_>>,
    ) -> Result<()> {
        self.reserve_delta_with_evict_excluding(delta, old, usize::MAX)
            .await
    }

    pub(super) async fn reserve_delta_with_evict_excluding(
        &mut self,
        delta: usize,
        old: Option<&mut OldSegments<'_>>,
        exclude_idx: usize,
    ) -> Result<()> {
        if delta == 0 || self.ledger.reservation.try_grow(delta).is_ok() {
            return Ok(());
        }
        let mut admitted = false;
        if !self.keys.is_empty() {
            self.ledger.stats.record_reactive_flush();
            self.flush().await?;
            admitted = self.ledger.reservation.try_grow(delta).is_ok();
        }
        if !admitted && let Some(old) = old {
            while !admitted && old.evict_lru_window_excluding(exclude_idx, self) {
                admitted = self.ledger.reservation.try_grow(delta).is_ok();
            }
        }
        if !admitted {
            self.ledger.reservation.grow_oversize(delta);
        }
        Ok(())
    }

    /// Synchronize exact live `RowAddrTreeMapBuilder` memory (including
    /// retained scratch after `clear()`) into the unified ledger, flushing
    /// buffered writer entries and evicting any live `OldSegments` LRU windows
    /// reactively if `try_grow` signals pressure.
    pub(super) async fn sync_posting_builder_bytes(&mut self, exact_bytes: usize) -> Result<()> {
        self.sync_posting_builder_bytes_with_evict(exact_bytes, None)
            .await
    }

    pub(super) fn posting_builder_bytes(&self) -> usize {
        self.ledger.posting_builder_bytes
    }

    pub(super) async fn sync_posting_builder_bytes_with_evict(
        &mut self,
        exact_bytes: usize,
        old: Option<&mut OldSegments<'_>>,
    ) -> Result<()> {
        let cur = self.ledger.posting_builder_bytes;
        if exact_bytes == cur {
            return Ok(());
        }
        if exact_bytes < cur {
            let diff = cur - exact_bytes;
            self.ledger.posting_builder_bytes = exact_bytes;
            self.ledger.reservation.shrink(diff);
            self.ledger.assert_invariants();
            return Ok(());
        }
        self.reserve_delta_with_evict(exact_bytes - cur, old)
            .await?;
        self.ledger.posting_builder_bytes = exact_bytes;
        self.ledger.assert_invariants();
        Ok(())
    }

    pub(super) async fn grow_posting_builder_delta_with_evict(
        &mut self,
        delta: usize,
        old: Option<&mut OldSegments<'_>>,
    ) -> Result<()> {
        if delta == 0 {
            return Ok(());
        }
        self.reserve_delta_with_evict(delta, old).await?;
        self.ledger.posting_builder_bytes = self.ledger.posting_builder_bytes.saturating_add(delta);
        self.ledger.assert_invariants();
        Ok(())
    }

    pub(super) fn shrink_posting_builder_delta(&mut self, delta: usize) {
        let actual = delta.min(self.ledger.posting_builder_bytes);
        if actual == 0 {
            return;
        }
        self.ledger.posting_builder_bytes -= actual;
        self.ledger.reservation.shrink(actual);
        self.ledger.assert_invariants();
    }

    /// Synchronize transient decoded/unioned posting bytes into the unified
    /// ledger, reactively flushing writer entries and evicting LRU windows on pressure.
    pub(super) async fn sync_transient_merge_bytes(&mut self, exact_bytes: usize) -> Result<()> {
        self.sync_transient_merge_bytes_with_evict(exact_bytes, None)
            .await
    }

    pub(super) async fn sync_transient_merge_bytes_with_evict(
        &mut self,
        exact_bytes: usize,
        old: Option<&mut OldSegments<'_>>,
    ) -> Result<()> {
        let cur = self.ledger.transient_merge_bytes;
        if exact_bytes == cur {
            return Ok(());
        }
        if exact_bytes < cur {
            let diff = cur - exact_bytes;
            self.ledger.transient_merge_bytes = exact_bytes;
            self.ledger.reservation.shrink(diff);
            self.ledger.assert_invariants();
            return Ok(());
        }
        self.reserve_delta_with_evict(exact_bytes - cur, old)
            .await?;
        self.ledger.transient_merge_bytes = exact_bytes;
        self.ledger.assert_invariants();
        Ok(())
    }

    /// Grow `transient_merge_bytes` by `delta` using the single shared reactive
    /// admission policy.
    pub(super) async fn grow_transient_merge_delta_with_evict(
        &mut self,
        delta: usize,
        old: Option<&mut OldSegments<'_>>,
    ) -> Result<()> {
        self.grow_transient_merge_delta_with_evict_excluding(delta, old, usize::MAX)
            .await
    }

    pub(super) async fn grow_transient_merge_delta_with_evict_excluding(
        &mut self,
        delta: usize,
        old: Option<&mut OldSegments<'_>>,
        exclude_idx: usize,
    ) -> Result<()> {
        if delta == 0 {
            return Ok(());
        }
        self.reserve_delta_with_evict_excluding(delta, old, exclude_idx)
            .await?;
        self.ledger.transient_merge_bytes = self.ledger.transient_merge_bytes.saturating_add(delta);
        self.ledger.assert_invariants();
        Ok(())
    }

    pub(super) fn shrink_transient_merge_delta(&mut self, delta: usize) {
        let actual = delta.min(self.ledger.transient_merge_bytes);
        if actual == 0 {
            return;
        }
        self.ledger.transient_merge_bytes -= actual;
        self.ledger.reservation.shrink(actual);
        self.ledger.assert_invariants();
    }

    /// Grow `transient_merge_bytes` to at least `target` (never shrinking)
    /// using the single shared reactive admission policy.
    pub(super) async fn grow_transient_merge_bytes_with_evict(
        &mut self,
        target: usize,
        old: &mut OldSegments<'_>,
    ) -> Result<()> {
        if target > self.ledger.transient_merge_bytes {
            self.sync_transient_merge_bytes_with_evict(target, Some(old))
                .await?;
        }
        Ok(())
    }

    pub(super) async fn reserve_sequential_reader_bytes(
        &mut self,
        bytes: usize,
        is_singleton_row: bool,
    ) -> Result<()> {
        self.reserve_reader_bytes_with_evict(bytes, is_singleton_row, None)
            .await
    }

    pub(super) async fn reserve_reader_bytes_with_evict(
        &mut self,
        bytes: usize,
        is_singleton_row: bool,
        old: Option<&mut OldSegments<'_>>,
    ) -> Result<()> {
        if self.ledger.try_grow_reader(bytes).is_ok() {
            return Ok(());
        }
        if !self.keys.is_empty() {
            self.ledger.stats.record_reactive_flush();
            self.flush().await?;
            if self.ledger.try_grow_reader(bytes).is_ok() {
                return Ok(());
            }
        }
        if let Some(old) = old {
            while old.evict_lru_window_excluding(usize::MAX, self) {
                if self.ledger.try_grow_reader(bytes).is_ok() {
                    return Ok(());
                }
            }
        }
        if is_singleton_row {
            self.ledger.grow_oversize_reader(bytes);
            Ok(())
        } else {
            Err(Error::internal(format!(
                "ResourcesExhausted: bitmap sequential reader batch ({bytes} bytes) exceeded \
                 available MemoryPool headroom after flushing writer"
            )))
        }
    }

    pub(super) fn shrink_reader_bytes(&mut self, bytes: usize) {
        self.ledger.shrink_reader(bytes);
    }

    /// Attach a global buffer to the file, recording its index under `key` so
    /// that a reader can find it from the file metadata.
    ///
    /// Callable at any point: the underlying writer records the current offset
    /// and writes the buffer immediately, so its position relative to the data
    /// pages does not matter.
    pub async fn add_global_buffer(&mut self, key: String, data: Bytes) -> Result<()> {
        let buffer_idx = self.file.add_global_buffer(data).await?;
        self.buffer_indices.insert(key, buffer_idx.to_string());
        Ok(())
    }

    /// Attach a key-value entry to the file's schema metadata.
    pub(crate) fn add_metadata(&mut self, key: String, value: String) {
        self.buffer_indices.insert(key, value);
    }

    /// Serialize and buffer a single (key, bitmap) pair, flushing the current
    /// batch to disk if adding it would exceed `max_buffered_bytes`, Arrow's
    /// `i32` offset ceiling, or `MemoryPool` headroom.
    ///
    /// A key whose bitmap is empty is not written at all. This is the single
    /// choke point for every write path, so it is the one rule for all of them.
    pub async fn emit(&mut self, key: ScalarValue, bitmap: &RowAddrTreeMap) -> Result<()> {
        self.emit_with_evict(key, bitmap, None).await
    }

    pub(super) async fn emit_with_evict(
        &mut self,
        key: ScalarValue,
        bitmap: &RowAddrTreeMap,
        old: Option<&mut OldSegments<'_>>,
    ) -> Result<()> {
        if bitmap.is_empty() {
            return Ok(());
        }
        self.emit_serialized(
            key,
            bitmap.serialized_size(),
            |w| bitmap.serialize_into(w),
            old,
        )
        .await
    }

    /// Serialize and buffer a `(key, posting)` directly from a reusable
    /// [`RowAddrTreeMapBuilder`] without constructing intermediate `RoaringBitmap`
    /// containers, accounting any growth from `prepare()` (e.g. spilling trailing
    /// staged rows or indexing run metadata) before serializing and clearing the
    /// builder afterward.
    pub(super) async fn emit_builder_with_evict(
        &mut self,
        key: ScalarValue,
        builder: &mut RowAddrTreeMapBuilder,
        mut old: Option<&mut OldSegments<'_>>,
    ) -> Result<()> {
        if builder.is_empty() {
            return Ok(());
        }
        let before_bytes = builder.deep_size_of();
        let prepared = builder.prepare();
        let after_bytes = prepared.builder_deep_size_of();
        let prepare_delta = after_bytes.saturating_sub(before_bytes);
        if prepare_delta > 0 {
            self.grow_posting_builder_delta_with_evict(prepare_delta, old.as_deref_mut())
                .await?;
        }
        let res = self
            .emit_serialized(
                key,
                prepared.serialized_size(),
                |w| prepared.serialize_into(w),
                old,
            )
            .await;
        builder.clear();
        let cleared_bytes = builder.deep_size_of();
        let accounted = before_bytes.saturating_add(prepare_delta);
        if accounted > cleared_bytes {
            self.shrink_posting_builder_delta(accounted - cleared_bytes);
        }
        res
    }

    pub(super) async fn emit_serialized(
        &mut self,
        key: ScalarValue,
        serialized_len: usize,
        write_fn: impl FnOnce(&mut BinaryBuilder) -> Result<()>,
        old: Option<&mut OldSegments<'_>>,
    ) -> Result<()> {
        if serialized_len > i32::MAX as usize {
            return Err(Error::internal(format!(
                "bitmap posting serialized size ({serialized_len} bytes) exceeds Arrow Binary i32 offset limit"
            )));
        }
        self.keys.check_single_entry_fits(&key)?;
        let key_bytes = self.keys.entry_bytes(&key)?;
        let entry_bytes = key_bytes
            .saturating_add(serialized_len)
            .saturating_add(std::mem::size_of::<i32>());

        if !self.keys.is_empty()
            && (self.bytes.saturating_add(entry_bytes) > self.max_buffered_bytes
                || self
                    .bitmaps_builder
                    .values_slice()
                    .len()
                    .saturating_add(serialized_len)
                    > i32::MAX as usize
                || self.keys.would_overflow_i32(&key))
        {
            self.flush().await?;
        }

        let mut flush_after_push = false;
        let mut admitted = self.ledger.try_grow_writer(entry_bytes).is_ok();
        if !admitted {
            if !self.keys.is_empty() {
                self.ledger.stats.record_reactive_flush();
                self.flush().await?;
                admitted = self.ledger.try_grow_writer(entry_bytes).is_ok();
            }
            if !admitted && let Some(old) = old {
                while !admitted && old.evict_lru_window_excluding(usize::MAX, self) {
                    admitted = self.ledger.try_grow_writer(entry_bytes).is_ok();
                }
            }
            if !admitted {
                // Single indivisible (key, bitmap) entry exceeds remaining
                // headroom after flushing buffered entries and evicting all
                // LRU reader windows; account temporarily and flush immediately.
                self.ledger.grow_oversize_writer(entry_bytes);
                flush_after_push = true;
            }
        }

        // Write posting bytes straight into the contiguous BinaryBuilder buffer
        // via `std::io::Write` (zero per-key Vec<u8> allocation and zero flush copy).
        if let Err(e) = write_fn(&mut self.bitmaps_builder) {
            self.ledger.shrink_writer(entry_bytes);
            return Err(e);
        }
        self.bitmaps_builder.append_value(b"");
        if let Err(e) = self.keys.push(key) {
            self.ledger.shrink_writer(entry_bytes);
            return Err(e);
        }
        self.bytes = self.bytes.saturating_add(entry_bytes);
        self.num_bitmaps += 1;
        // Flush immediately once a batch reaches the buffer threshold (e.g. an
        // oversized key larger than `max_buffered_bytes` or oversize grant) so
        // its builder storage and reservation are released before the next key.
        if flush_after_push || self.bytes >= self.max_buffered_bytes {
            self.flush().await?;
        }
        Ok(())
    }

    /// Write the current batch to disk.
    pub(super) async fn flush(&mut self) -> Result<()> {
        if self.keys.is_empty() {
            return Ok(());
        }
        let flushed_bytes = self.bytes;
        let keys_array = self.keys.finish()?;
        let bitmaps_array = Arc::new(self.bitmaps_builder.finish()) as Arc<dyn Array>;
        let batch = BitmapIndexPlugin::get_batch_from_arrays(keys_array, bitmaps_array)?;
        let write_res = self.file.write_record_batch(batch).await;
        self.bytes = 0;
        self.ledger.shrink_writer(flushed_bytes);
        write_res?;
        if self.trim_on_flush {
            lance_core::memory::trim_glibc_heap();
        }
        #[cfg(test)]
        {
            self.batches_written += 1;
        }
        Ok(())
    }

    /// Flush any remaining data, write index statistics and any global-buffer
    /// indices, and finalize the file.
    pub async fn finish(mut self) -> Result<IndexFile> {
        self.flush().await?;
        self.ledger.free_all();
        tracing::info!(
            target: "lance_index::scalar::memory_pool",
            index_type = "bitmap",
            try_grow_failures = self.ledger.stats.try_grow_failures(),
            reactive_flushes = self.ledger.stats.reactive_flushes(),
            oversize_grants = self.ledger.stats.oversize_grants(),
            "Scalar index memory pool stats"
        );
        let stats_json = serde_json::to_string(&BitmapStatistics {
            num_bitmaps: self.num_bitmaps,
        })
        .map_err(|e| Error::internal(format!("failed to serialize bitmap statistics: {e}")))?;
        let mut metadata = std::mem::take(&mut self.buffer_indices);
        metadata.insert(INDEX_STATS_METADATA_KEY.to_string(), stats_json);
        self.file.finish_with_metadata(metadata).await
    }
}

impl Drop for BitmapBatchWriter {
    fn drop(&mut self) {
        self.ledger.free_all();
    }
}

/// Conservative heap-memory estimate for a single fragment's decoded
/// [`RoaringBitmap`] (`Vec<Container>` + per-container heap allocations,
/// floored at `serialized_size()`).
fn decoded_fragment_memory_bytes(rb: &RoaringBitmap) -> usize {
    // `roaring::bitmap::container::Container` is `{ key: u16, store: Store }` = 32 B on 64-bit.
    const ROARING_CONTAINER_BYTES: usize = 32;
    const MIN_HEAP_ALLOC_BYTES: usize = 32;
    // `roaring 0.11` reports `BitmapStore::capacity()` (65,536 bits)
    // in `n_bytes_bitset_containers`; each bitset container owns one
    // `Box<[u64; 1024]>` = exact 8,192 bytes.
    const ROARING_BITSET_BYTES: usize = 8192;

    let stats = rb.statistics();
    let n_containers = stats.n_containers as usize;
    let container_vec_bytes = if n_containers == 0 {
        0
    } else {
        n_containers
            .checked_next_power_of_two()
            .unwrap_or(n_containers)
            .saturating_mul(ROARING_CONTAINER_BYTES)
    };
    // `roaring 0.11` computes `n_bytes_array_containers` as
    // `sum(array.capacity() * size_of::<u32>())` (= 2× the `Vec<u16>`
    // buffer bytes), so dividing by 2 yields exact `Vec<u16>` capacity
    // bytes; add 32 B per array/run container for allocator rounding.
    let array_bytes = (stats.n_bytes_array_containers as usize / 2)
        .saturating_add((stats.n_array_containers as usize).saturating_mul(MIN_HEAP_ALLOC_BYTES));
    let bitset_bytes = (stats.n_bitset_containers as usize).saturating_mul(ROARING_BITSET_BYTES);
    let run_bytes = (stats.n_bytes_run_containers as usize)
        .saturating_add((stats.n_run_containers as usize).saturating_mul(MIN_HEAP_ALLOC_BYTES));
    container_vec_bytes
        .saturating_add(array_bytes)
        .saturating_add(bitset_bytes)
        .saturating_add(run_bytes)
        .max(rb.serialized_size())
}

/// Largest single surviving fragment's decoded heap footprint among the
/// fragments that [`RowAddrTreeMap::shrink_to_fit`] will clone, bounding the
/// transient peak allocation during per-fragment compaction.
fn max_decoded_fragment_bytes(
    bitmap: &RowAddrTreeMap,
    only_fragments: Option<&RowAddrTreeMap>,
) -> usize {
    let mut max_bytes = 0usize;
    for (frag_id, selection) in bitmap.iter() {
        if let Some(affected) = only_fragments
            && affected.get(frag_id).is_none()
        {
            continue;
        }
        if let RowAddrSelection::Partial(rb) = selection {
            max_bytes = max_bytes.max(decoded_fragment_memory_bytes(rb));
        }
    }
    max_bytes
}

/// Worst-case `std::collections::BTreeMap<u32, RowAddrSelection>` node-slot
/// footprint (`B = 6`, 11 slots/node, min 5 entries per non-root node).
fn treemap_node_bytes(num_fragments: usize) -> usize {
    const BTREE_B: usize = 6;
    const NODE_CAPACITY: usize = 2 * BTREE_B - 1;
    const MIN_ENTRIES: usize = BTREE_B - 1;
    // Account for header (2 * usize) + 11 * (K + V) + alignment padding between
    // `[u32; 11]` and `[RowAddrSelection; 11]`.
    const LEAF_NODE_BYTES: usize = 2 * std::mem::size_of::<usize>()
        + std::mem::align_of::<RowAddrSelection>()
        + NODE_CAPACITY * (std::mem::size_of::<u32>() + std::mem::size_of::<RowAddrSelection>());
    const INTERNAL_NODE_BYTES: usize =
        LEAF_NODE_BYTES + (2 * BTREE_B) * std::mem::size_of::<usize>();

    if num_fragments == 0 {
        0
    } else if num_fragments <= NODE_CAPACITY {
        LEAF_NODE_BYTES
    } else {
        let max_nodes = 1 + (num_fragments - 1) / MIN_ENTRIES;
        let max_internals = 1 + (max_nodes - 1) / BTREE_B;
        let leaves = max_nodes - max_internals;
        leaves
            .saturating_mul(LEAF_NODE_BYTES)
            .saturating_add(max_internals.saturating_mul(INTERNAL_NODE_BYTES))
    }
}

/// Zero-allocation conservative pre-deserialization heap-memory estimate for a
/// serialized [`RowAddrTreeMap`] payload, including transient per-fragment
/// Roaring header scratch buffers (`description_bytes`, `offsets`, run bitmap).
///
/// Called BEFORE `deserialize_bitmap` so reactive writer flush and LRU window
/// eviction run prior to allocating decoded postings. Safe on truncated or
/// corrupt inputs (never panics; falls back to `raw.len()` so the subsequent
/// deserializer surfaces the corruption error).
pub(super) fn estimate_decoded_posting_bytes(raw: &[u8]) -> usize {
    const ROARING_CONTAINER_BYTES: usize = 32;
    const MIN_HEAP_ALLOC_BYTES: usize = 32;
    const SERIAL_COOKIE_NO_RUNCONTAINER: u32 = 12346;
    const SERIAL_COOKIE_WITH_RUNS: u16 = 12347;
    const MAX_ROARING_CONTAINERS: usize = u16::MAX as usize + 1;
    // Per-fragment Roaring decode scratch: 4 B descriptions + 4 B offsets +
    // ceil(n/8) run bitmap <= 9 B/container.
    const ROARING_HEADER_SCRATCH_PER_CONTAINER: usize = 9;

    if raw.len() < 4 {
        return raw.len();
    }
    let num_entries = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
    let mut pos = 4usize;
    let mut valid_fragments = 0usize;
    let mut roaring_heap_bytes = 0usize;
    let mut max_roaring_header_scratch = 0usize;

    for _ in 0..num_entries {
        if pos.saturating_add(8) > raw.len() {
            break;
        }
        let bitmap_size = u32::from_le_bytes(raw[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if bitmap_size == 0 {
            valid_fragments += 1;
            continue;
        }
        if bitmap_size > raw.len() - pos {
            break;
        }
        let frag_slice = &raw[pos..pos + bitmap_size];
        pos += bitmap_size;
        valid_fragments += 1;

        let n_containers = if frag_slice.len() >= 4 {
            let cookie = u32::from_le_bytes(frag_slice[..4].try_into().unwrap());
            let parsed = if cookie == SERIAL_COOKIE_NO_RUNCONTAINER && frag_slice.len() >= 8 {
                Some(u32::from_le_bytes(frag_slice[4..8].try_into().unwrap()) as usize)
            } else if (cookie as u16) == SERIAL_COOKIE_WITH_RUNS {
                Some(((cookie >> 16) + 1) as usize)
            } else {
                None
            };
            // Each valid Roaring container requires at least a 4-byte description.
            parsed.filter(|&n| n <= MAX_ROARING_CONTAINERS && n.saturating_mul(4) <= bitmap_size)
        } else {
            None
        };

        if let Some(n_containers) = n_containers {
            let container_vec_bytes = if n_containers == 0 {
                0
            } else {
                n_containers
                    .checked_next_power_of_two()
                    .unwrap_or(n_containers)
                    .saturating_mul(ROARING_CONTAINER_BYTES)
            };
            // Every Roaring container's decoded payload (ArrayStore `Vec<u16>`,
            // BitmapStore 8 KiB, or IntervalStore `Vec<Interval>`) is bounded
            // above by its serialized bytes inside `bitmap_size`, plus at most
            // `MIN_HEAP_ALLOC_BYTES` per container for allocator rounding.
            let frag_est = container_vec_bytes
                .saturating_add(bitmap_size)
                .saturating_add(n_containers.saturating_mul(MIN_HEAP_ALLOC_BYTES));
            roaring_heap_bytes = roaring_heap_bytes.saturating_add(frag_est);
            max_roaring_header_scratch = max_roaring_header_scratch
                .max(n_containers.saturating_mul(ROARING_HEADER_SCRATCH_PER_CONTAINER));
        } else {
            roaring_heap_bytes = roaring_heap_bytes.saturating_add(bitmap_size);
        }
    }

    std::mem::size_of::<RowAddrTreeMap>()
        .saturating_add(treemap_node_bytes(valid_fragments))
        .saturating_add(roaring_heap_bytes)
        .saturating_add(max_roaring_header_scratch)
        .max(raw.len())
}

/// Conservative heap-memory estimate for a decoded [`RowAddrTreeMap`] posting.
///
/// Unlike [`DeepSizeOf::deep_size_of`] (which approximates `RoaringBitmap` by
/// its compact `serialized_size()` and `BTreeMap` by occupied tuples), this
/// accounts for:
/// 1. Worst-case `std::collections::BTreeMap<u32, RowAddrSelection>` node
///    slots (`B = 6`, 11 slots/node, min 5 entries per non-root node).
/// 2. Each fragment's `RoaringBitmap` `Vec<Container>` buffer (rounding
///    `n_containers` up to power-of-two capacity × 32 B/container).
/// 3. Each container's heap payload (`ArrayStore` `Vec<u16>` capacity + 32 B
///    allocator floor per container, `BitmapStore` 8 KiB bitset, `IntervalStore`
///    run bytes + 32 B allocator floor), floored at `serialized_size()`.
pub(super) fn decoded_posting_memory_bytes(bitmap: &RowAddrTreeMap) -> usize {
    let mut num_fragments = 0usize;
    let mut roaring_heap_bytes = 0usize;
    for (_, selection) in bitmap.iter() {
        num_fragments += 1;
        if let RowAddrSelection::Partial(rb) = selection {
            roaring_heap_bytes =
                roaring_heap_bytes.saturating_add(decoded_fragment_memory_bytes(rb));
        }
    }

    std::mem::size_of::<RowAddrTreeMap>()
        .saturating_add(treemap_node_bytes(num_fragments))
        .saturating_add(roaring_heap_bytes)
}

/// Read and decode a single bitmap row from `index` at `row_offset` under
/// `writer`'s unified `MemoryPool` ledger, reserving conservative pre-decode
/// headroom (triggering reactive writer flush and optional LRU window eviction)
/// BEFORE calling `deserialize_bitmap`, reconciling to exact decoded memory
/// BEFORE dropping the raw serialized payload, and rolling back on error.
pub(super) async fn read_admitted_bitmap_row(
    index: &BitmapIndex,
    row_offset: usize,
    writer: &mut BitmapBatchWriter,
    mut old: Option<&mut OldSegments<'_>>,
) -> Result<RowAddrTreeMap> {
    let raw = index.read_raw_bitmap_row(row_offset).await?;
    let raw_bytes = raw.resident_bytes();
    writer
        .reserve_reader_bytes_with_evict(raw_bytes, true, old.as_deref_mut())
        .await?;
    let estimated_bytes = estimate_decoded_posting_bytes(raw.payload());
    if let Err(err) = writer
        .grow_transient_merge_delta_with_evict(estimated_bytes, old.as_deref_mut())
        .await
    {
        writer.shrink_reader_bytes(raw_bytes);
        return Err(err);
    }
    let bitmap = match deserialize_bitmap(raw.payload(), BITMAP_LOOKUP_NAME) {
        Ok(bitmap) => bitmap,
        Err(err) => {
            writer.shrink_transient_merge_delta(estimated_bytes);
            writer.shrink_reader_bytes(raw_bytes);
            return Err(err);
        }
    };
    let decoded_bytes = decoded_posting_memory_bytes(&bitmap);
    if decoded_bytes > estimated_bytes {
        if let Err(err) = writer
            .grow_transient_merge_delta_with_evict(decoded_bytes - estimated_bytes, old)
            .await
        {
            writer.shrink_transient_merge_delta(estimated_bytes);
            writer.shrink_reader_bytes(raw_bytes);
            return Err(err);
        }
    } else if estimated_bytes > decoded_bytes {
        writer.shrink_transient_merge_delta(estimated_bytes - decoded_bytes);
    }
    drop(raw);
    writer.shrink_reader_bytes(raw_bytes);
    index.remap_stored_bitmap(bitmap).await
}

pub(super) fn decode_posting(batch: &RecordBatch) -> Result<RowAddrTreeMap> {
    let values = batch
        .column_by_name("bitmaps")
        .and_then(|column| column.as_any().downcast_ref::<BinaryArray>())
        .ok_or_else(|| {
            Error::corrupt_file_named(BITMAP_LOOKUP_NAME, "invalid bitmap column type")
        })?;
    if values.len() != 1 || values.is_null(0) {
        return Err(Error::corrupt_file_named(
            BITMAP_LOOKUP_NAME,
            "expected one non-null bitmap",
        ));
    }
    deserialize_bitmap(values.value(0), BITMAP_LOOKUP_NAME)
}

pub(in crate::scalar) fn deserialize_bitmap(
    bitmap_bytes: &[u8],
    file_name: &str,
) -> Result<RowAddrTreeMap> {
    RowAddrTreeMap::deserialize_from_slice(bitmap_bytes).map_err(|error| {
        Error::corrupt_file(
            Path::from(file_name),
            format!("Failed to deserialize bitmap bytes: {error}"),
        )
    })
}

#[cfg(test)]
pub async fn new_bitmap_batch_writer(
    index_store: &dyn IndexStore,
    file_name: &str,
    value_type: &DataType,
) -> Result<BitmapBatchWriter> {
    new_bitmap_batch_writer_with_pool(
        index_store,
        file_name,
        value_type,
        default_scalar_memory_pool(),
        Arc::new(ScalarMemoryStats::default()),
    )
    .await
}

pub(super) async fn new_bitmap_batch_writer_with_pool(
    index_store: &dyn IndexStore,
    file_name: &str,
    value_type: &DataType,
    memory_pool: Arc<dyn MemoryPool>,
    stats: Arc<ScalarMemoryStats>,
) -> Result<BitmapBatchWriter> {
    let schema = Arc::new(Schema::new(vec![
        Field::new(BITMAP_LOOKUP_KEYS_COLUMN, value_type.clone(), true),
        Field::new("bitmaps", DataType::Binary, true),
    ]));
    let index_file = index_store.new_index_file(file_name, schema).await?;
    Ok(BitmapBatchWriter::new(
        index_file,
        value_type,
        memory_pool,
        stats,
    ))
}

/// Create a [`BitmapBatchWriter`] whose staging buffer and underlying file
/// writer cache are tightened under constrained Linux cgroup limits.
///
/// At 2 GiB+ cgroups or on uncapped hosts (`memory_limit == None`), preserves
/// the existing 32 MiB writer buffer and 16 MiB (8 MiB × 2 columns) file
/// encoder cache unchanged.
pub async fn new_bounded_bitmap_batch_writer_with_pool(
    index_store: &dyn IndexStore,
    file_name: &str,
    value_type: &DataType,
    memory_limit: Option<u64>,
    memory_pool: Arc<dyn MemoryPool>,
    stats: Arc<ScalarMemoryStats>,
) -> Result<BitmapBatchWriter> {
    let bitmap_buffer = memory_limit.map(|limit| (limit / 64).max(1));
    let pool_buffer = pool_limit_bytes(memory_pool.as_ref())
        .filter(|&l| l < 256 * 1024 * 1024)
        .map(|l| (l as u64 / 8).clamp(64 * 1024, 16 << 20));
    let write_buffer = match (bitmap_buffer, pool_buffer) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    // The lookup file has two columns with a default cache of 8 MiB each.
    let bounded_store = if let Some(bytes) = write_buffer.filter(|bytes| *bytes < (16 << 20)) {
        match index_store.with_write_buffer_size(bytes) {
            Ok(store) => Some(store),
            Err(Error::NotSupported { .. }) => None,
            Err(err) => return Err(err),
        }
    } else {
        None
    };
    let store = bounded_store.as_deref().unwrap_or(index_store);
    let mut writer =
        new_bitmap_batch_writer_with_pool(store, file_name, value_type, memory_pool, stats).await?;
    if let Some(bytes) = bitmap_buffer {
        writer = writer.with_max_buffered_bytes(usize::try_from(bytes).unwrap_or(usize::MAX));
    }
    if lance_core::memory::constrained_cgroup_limit_bytes(memory_limit).is_some() {
        writer = writer.with_trim_on_flush(true);
    }
    Ok(writer)
}

/// Drop the rows an old posting should no longer expose -- rows whose fragment
/// was removed, or (under stable row ids) rows rewritten by an update -- keeping
/// only those `filter` still considers valid. A no-op when `filter` is `None`.
pub(super) fn retain_valid<'a>(
    bitmap: Cow<'a, RowAddrTreeMap>,
    filter: Option<&crate::scalar::OldIndexDataFilter>,
) -> Cow<'a, RowAddrTreeMap> {
    match filter {
        Some(filter) => {
            let mut bitmap = bitmap.into_owned();
            filter.retain_old_rows(&mut bitmap);
            Cow::Owned(bitmap)
        }
        // Passes the input through uncopied. Worth a `Cow` rather than an owned
        // parameter because the update path walks one old posting per key and
        // never has a filter, so an owned parameter deep-copied every posting in
        // the index just to hand it straight back to `emit`.
        None => bitmap,
    }
}

/// One source segment on the old side of a bitmap build, with the filter that
/// decides which of its rows survive. `None` keeps every row.
pub struct OldSegment<'a> {
    pub index: &'a BitmapIndex,
    pub filter: Option<&'a crate::scalar::OldIndexDataFilter>,
}

/// The already-indexed side of a bitmap build: K source segments presented as a
/// single ascending-key stream of filtered postings.
///
/// Drives each source through its `index_map` -- a sorted `BTreeMap` rebuilt at
/// load time -- rather than through the rows of its file. Bitmap lookup files are
/// not reliably key-sorted on disk: LabelList files written before spill-based
/// builds landed are unsorted, and an update appends an old-only null row last.
/// `index_map` order can be trusted for old and new files alike, which is what
/// makes this work without an index version bump.
///
/// Sources whose file rows follow key order are streamed in one pass through
/// [`SequentialBitmapReader`]. When too many sources can pin local file
/// descriptors, those sources use bounded range reads. Unsorted files read
/// individual rows. All paths apply fragment-reuse remapping and skip the
/// index cache: every source entry is read exactly once
/// and the sources are retired right after, so caching would only evict live
/// entries. Reading raw bytes without remapping would emit addresses pointing
/// at fragments compaction has already retired.
///
/// Every source is sorted, so the smallest key any of them is currently
/// positioned on is the next key overall. A min-heap holding one entry per live
/// source finds it in `log(sources)`. Entries borrow their key from the source's
/// `index_map` rather than cloning it: seeding the heap touches every source key,
/// so cloning would cost an allocation per key per source for string keys.
///
/// The transient state is the merged bitmap for the current key plus one loaded
/// bitmap per participating source. Each source's `index_map`, decoded reader
/// batches and readahead, and the output writer stay outside it.
pub(super) struct OldSegments<'a> {
    segments: Vec<OldSegment<'a>>,
    key_iters: Vec<std::collections::btree_map::Iter<'a, OrderableScalarValue, usize>>,
    heap: BinaryHeap<Reverse<(&'a OrderableScalarValue, usize, usize)>>,
    readers: Vec<MergeBitmapReader<'a>>,
    /// Per-source byte cap for decoded reader batches / windows.
    max_window_bytes: usize,
    /// Monotonic tick for LRU window eviction across `MergeBitmapReader::Window`.
    lru_tick: u64,
    /// Source entries drained so far: one per (source, key) pair, the unit
    /// [`merge_source_entry_count`] declares up front.
    consumed: u64,
    null_taken: bool,
}

impl<'a> OldSegments<'a> {
    pub(super) async fn new(
        segments: Vec<OldSegment<'a>>,
        memory_pool: &dyn MemoryPool,
    ) -> Result<Self> {
        let mut key_iters: Vec<_> = segments
            .iter()
            .map(|segment| segment.index.index_map.iter())
            .collect();
        let mut heap = BinaryHeap::with_capacity(segments.len());
        let mut readers = Vec::with_capacity(segments.len());
        let num_sources = segments.len().max(1);
        let pool_limit = pool_limit_bytes(memory_pool);
        let constrained = pool_limit.is_some_and(|l| l < 256 * 1024 * 1024);
        let max_window_bytes = match pool_limit {
            Some(limit) => {
                let reader_budget = (limit / 3).max(256 * 1024);
                (reader_budget / num_sources).clamp(64 * 1024, BITMAP_BATCH_BYTES as usize)
            }
            None => BITMAP_BATCH_BYTES as usize,
        };
        let readahead = if constrained {
            1
        } else {
            MERGE_BITMAP_READAHEAD
        };
        let bound_local_readers = segments
            .iter()
            .filter(|s| {
                !s.index.index_map.is_empty() && s.index.store.readers_may_pin_local_files()
            })
            .count()
            > MAX_OPEN_LOCAL_MERGE_SOURCES;
        for (source_idx, keys) in key_iters.iter_mut().enumerate() {
            if let Some((key, row_offset)) = keys.next() {
                heap.push(Reverse((key, source_idx, *row_offset)));
            }
            let index = segments[source_idx].index;
            let reader = if bound_local_readers && index.store.readers_may_pin_local_files() {
                MergeBitmapReader::Window {
                    window: BitmapWindow::default(),
                    rows_per_read: if index.rows_follow_key_order() {
                        MERGE_BITMAP_BATCH_ROWS as usize
                    } else {
                        1
                    },
                }
            } else if let Some(reader) = SequentialBitmapReader::open_if_sorted_with_options(
                index,
                max_window_bytes as u64,
                readahead,
            )
            .await?
            {
                MergeBitmapReader::Stream(reader)
            } else {
                MergeBitmapReader::Random
            };
            readers.push(reader);
        }
        Ok(Self {
            segments,
            key_iters,
            heap,
            readers,
            max_window_bytes,
            lru_tick: 0,
            consumed: 0,
            null_taken: false,
        })
    }

    pub(super) fn consumed(&self) -> u64 {
        self.consumed
    }

    pub(super) fn has_pending_keys(&self) -> bool {
        !self.heap.is_empty()
    }

    /// Evict the least-recently-used non-empty `BitmapWindow` from any source
    /// other than `exclude_idx`, shrinking `writer`'s reader ledger immediately.
    pub(super) fn evict_lru_window_excluding(
        &mut self,
        exclude_idx: usize,
        writer: &mut BitmapBatchWriter,
    ) -> bool {
        let victim = self
            .readers
            .iter()
            .enumerate()
            .filter_map(|(idx, reader)| {
                if idx == exclude_idx {
                    return None;
                }
                match reader {
                    MergeBitmapReader::Window { window, .. } if window.total_bytes > 0 => {
                        Some((window.last_used_tick, idx))
                    }
                    _ => None,
                }
            })
            .min_by_key(|(tick, _)| *tick)
            .map(|(_, idx)| idx);

        if let Some(idx) = victim
            && let MergeBitmapReader::Window { window, .. } = &mut self.readers[idx]
        {
            let freed = window.evict();
            writer.shrink_reader_bytes(freed);
            if freed > 0 {
                writer.ledger.stats.record_lru_eviction();
                return true;
            }
        }
        false
    }

    /// Read one posting from `source_idx` at `row_offset` under the unified
    /// `BitmapMemoryLedger`, flushing `writer` and evicting LRU windows on
    /// pressure before ever falling back to a 1-row read.
    pub(super) async fn read_source_bitmap(
        &mut self,
        source_idx: usize,
        row_offset: usize,
        writer: &mut BitmapBatchWriter,
    ) -> Result<RowAddrTreeMap> {
        self.lru_tick = self.lru_tick.saturating_add(1);
        let tick = self.lru_tick;
        let index = self.segments[source_idx].index;

        match &mut self.readers[source_idx] {
            MergeBitmapReader::Stream(reader) => reader.read(row_offset, writer).await,
            MergeBitmapReader::Random => {
                read_admitted_bitmap_row(index, row_offset, writer, Some(self)).await
            }
            MergeBitmapReader::Window {
                window,
                rows_per_read,
            } => {
                let rows_per_read = *rows_per_read;
                if !window.range.contains(&row_offset) {
                    let prev_freed = window.evict();
                    writer.shrink_reader_bytes(prev_freed);

                    let reader = index.store.open_index_file(BITMAP_LOOKUP_NAME).await?;
                    // Reload starting at `first = row_offset` (not aligned down)
                    // so byte-truncated windows or LRU evictions never re-read
                    // already-consumed rows and always cover `row_offset` first.
                    let first = row_offset;
                    let end = first.saturating_add(rows_per_read).min(reader.num_rows());
                    if row_offset >= end {
                        return Err(Error::corrupt_file(
                            Path::from(BITMAP_LOOKUP_NAME),
                            format!("bitmap row {row_offset} exceeds lookup file length"),
                        ));
                    }
                    let mut candidate =
                        BitmapWindow::load(reader.as_ref(), first..end, self.max_window_bytes)
                            .await?;

                    // Admit `candidate.total_bytes` strictly through the unified ledger:
                    // 1) try_grow_reader; 2) flush writer; 3) evict LRU windows from
                    // other sources; 4) drop & reload single row `row_offset..row_offset+1`;
                    // 5) oversize ONLY on a genuinely indivisible 1-row posting.
                    let mut admitted = writer.ledger.try_grow_reader(candidate.total_bytes).is_ok();
                    if !admitted && !writer.keys.is_empty() {
                        writer.ledger.stats.record_reactive_flush();
                        writer.flush().await?;
                        admitted = writer.ledger.try_grow_reader(candidate.total_bytes).is_ok();
                    }
                    while !admitted && self.evict_lru_window_excluding(source_idx, writer) {
                        admitted = writer.ledger.try_grow_reader(candidate.total_bytes).is_ok();
                    }
                    if !admitted && candidate.range.len() > 1 {
                        drop(candidate);
                        candidate = BitmapWindow::load(
                            reader.as_ref(),
                            row_offset..row_offset + 1,
                            self.max_window_bytes,
                        )
                        .await?;
                        admitted = writer.ledger.try_grow_reader(candidate.total_bytes).is_ok();
                        while !admitted && self.evict_lru_window_excluding(source_idx, writer) {
                            admitted = writer.ledger.try_grow_reader(candidate.total_bytes).is_ok();
                        }
                    }
                    if !admitted {
                        writer.ledger.grow_oversize_reader(candidate.total_bytes);
                    }
                    candidate.last_used_tick = tick;
                    if let MergeBitmapReader::Window { window, .. } = &mut self.readers[source_idx]
                    {
                        *window = candidate;
                    }
                }
                // Reserve conservative decoded + Roaring header scratch bytes
                // BEFORE deserializing, while the serialized window sub-batch
                // is still resident and accounted. Exclude `source_idx` from
                // LRU eviction so the live window we are about to read is
                // never evicted out from under us.
                let estimated_bytes = match &mut self.readers[source_idx] {
                    MergeBitmapReader::Window { window, .. } => {
                        window.last_used_tick = tick;
                        window.estimate_bitmap_bytes(row_offset)
                    }
                    _ => unreachable!(),
                };
                writer
                    .grow_transient_merge_delta_with_evict_excluding(
                        estimated_bytes,
                        Some(self),
                        source_idx,
                    )
                    .await?;
                let bitmap = match &self.readers[source_idx] {
                    MergeBitmapReader::Window { window, .. } => {
                        window.deserialize_bitmap_at(row_offset)
                    }
                    _ => unreachable!(),
                };
                let bitmap = match bitmap {
                    Ok(bitmap) => bitmap,
                    Err(err) => {
                        writer.shrink_transient_merge_delta(estimated_bytes);
                        return Err(err);
                    }
                };
                // Reconcile to exact decoded size BEFORE dropping any exhausted
                // serialized sub-batch so simultaneous serialized + decoded
                // residency is always visible to the unified MemoryPool ledger.
                let decoded_bytes = decoded_posting_memory_bytes(&bitmap);
                if decoded_bytes > estimated_bytes {
                    if let Err(err) = writer
                        .grow_transient_merge_delta_with_evict_excluding(
                            decoded_bytes - estimated_bytes,
                            Some(self),
                            source_idx,
                        )
                        .await
                    {
                        writer.shrink_transient_merge_delta(estimated_bytes);
                        return Err(err);
                    }
                } else if estimated_bytes > decoded_bytes {
                    writer.shrink_transient_merge_delta(estimated_bytes - decoded_bytes);
                }
                let freed = match &mut self.readers[source_idx] {
                    MergeBitmapReader::Window { window, .. } => {
                        window.release_if_exhausted(row_offset)
                    }
                    _ => unreachable!(),
                };
                writer.shrink_reader_bytes(freed);
                index.remap_stored_bitmap(bitmap).await
            }
        }
    }

    pub(super) fn release_all(&mut self, writer: &mut BitmapBatchWriter) {
        for reader in &mut self.readers {
            match reader {
                MergeBitmapReader::Stream(seq) => seq.release(writer),
                MergeBitmapReader::Window { window, .. } => {
                    writer.shrink_reader_bytes(window.evict());
                }
                MergeBitmapReader::Random => {}
            }
        }
    }

    /// Union every source's filtered posting for the smallest pending key, if
    /// that key satisfies `predicate`. `None` when no source has a pending key or
    /// the smallest one fails the predicate; the postings stay pending then.
    ///
    /// Drains only the sources positioned on that key. A source's next key is
    /// strictly greater, so re-pushing it cannot re-enter the same key.
    pub(super) async fn take_smallest_if(
        &mut self,
        predicate: impl FnOnce(&OrderableScalarValue) -> bool,
        writer: &mut BitmapBatchWriter,
    ) -> Result<Option<(ScalarValue, RowAddrTreeMap)>> {
        let Some(Reverse((key, _, _))) = self.heap.peek().copied() else {
            return Ok(None);
        };
        if !predicate(key) {
            return Ok(None);
        }

        let mut merged = RowAddrTreeMap::default();
        while let Some(Reverse((next, source_idx, row_offset))) = self.heap.peek().copied() {
            if next != key {
                break;
            }
            self.heap.pop();
            self.consumed += 1;
            let mut bitmap = self
                .read_source_bitmap(source_idx, row_offset, writer)
                .await?;
            let filter = self.segments[source_idx].filter;
            let merged_bytes = decoded_posting_memory_bytes(&merged);
            let pre_filter_bytes = decoded_posting_memory_bytes(&bitmap);
            // Account simultaneous `merged + unfiltered bitmap` while the
            // decoded source is resident prior to filtering and unioning.
            writer
                .grow_transient_merge_bytes_with_evict(
                    merged_bytes.saturating_add(pre_filter_bytes),
                    self,
                )
                .await?;
            if let Some(filter) = filter {
                let affected_fragments = match filter {
                    crate::scalar::OldIndexDataFilter::RowAddresses { deleted_rows, .. } => {
                        Some(Some(deleted_rows))
                    }
                    crate::scalar::OldIndexDataFilter::RowIds(_) => Some(None),
                    crate::scalar::OldIndexDataFilter::Fragments { .. } => None,
                };
                filter.retain_old_rows(&mut bitmap);
                // In-place Roaring subtraction/intersection retains the
                // pre-filter `Vec<Container>` allocation inside surviving
                // fragments; reserve the temporary per-fragment clone headroom
                // and compact only affected fragments so freed containers are
                // physically released before union and reconciliation.
                if let Some(only_fragments) = affected_fragments
                    && !bitmap.is_empty()
                    && decoded_posting_memory_bytes(&bitmap) < pre_filter_bytes
                {
                    let clone_headroom = max_decoded_fragment_bytes(&bitmap, only_fragments);
                    if clone_headroom > 0 {
                        writer
                            .grow_transient_merge_bytes_with_evict(
                                merged_bytes
                                    .saturating_add(pre_filter_bytes)
                                    .saturating_add(clone_headroom),
                                self,
                            )
                            .await?;
                        bitmap.shrink_to_fit(only_fragments);
                    }
                }
            }
            if merged.is_empty() {
                merged = bitmap;
            } else {
                merged |= bitmap;
            }
            writer
                .sync_transient_merge_bytes(decoded_posting_memory_bytes(&merged))
                .await?;
            if let Some((next, row_offset)) = self.key_iters[source_idx].next() {
                self.heap.push(Reverse((next, source_idx, *row_offset)));
            }
        }

        // The one clone per emitted key, because the writer takes an owned key.
        Ok(Some((key.0.clone(), merged)))
    }

    /// Union of every source's filtered null posting, or `None` once taken or if
    /// no source stores any. Nulls live in `null_state`, outside `index_map`, so
    /// they are not part of the key merge and are unioned in one step while
    /// accounting live union bytes against `writer`'s shared `MemoryPool`.
    pub(super) async fn take_null_bitmap(
        &mut self,
        writer: &mut BitmapBatchWriter,
    ) -> Result<Option<RowAddrTreeMap>> {
        if self.null_taken {
            return Ok(None);
        }
        self.null_taken = true;

        let mut merged: Option<RowAddrTreeMap> = None;
        for idx in 0..self.segments.len() {
            if !self.segments[idx].index.has_null_entries() {
                continue;
            }
            let index = self.segments[idx].index;
            let null_map = index.load_admitted_null_map(writer, Some(self)).await?;
            if null_map.as_ref().is_empty() {
                let acc_bytes = merged.as_ref().map_or(0, decoded_posting_memory_bytes);
                writer.sync_transient_merge_bytes(acc_bytes).await?;
                continue;
            }
            let filter = self.segments[idx].filter;
            let affected_fragments = match filter {
                Some(crate::scalar::OldIndexDataFilter::RowAddresses { deleted_rows, .. }) => {
                    Some(Some(deleted_rows))
                }
                Some(crate::scalar::OldIndexDataFilter::RowIds(_)) => Some(None),
                Some(crate::scalar::OldIndexDataFilter::Fragments { .. }) | None => None,
            };
            let src_raw_bytes = decoded_posting_memory_bytes(null_map.as_ref());
            let acc_bytes = merged.as_ref().map_or(0, decoded_posting_memory_bytes);
            // Account simultaneous residency of the accumulator, the decoded
            // source `null_map` (which may be loaded lazily with no query
            // metrics), and the cloned/filtered destination or union growth
            // BEFORE allocating.
            writer
                .grow_transient_merge_bytes_with_evict(
                    acc_bytes.saturating_add(src_raw_bytes.saturating_mul(2)),
                    self,
                )
                .await?;
            let nulls = retain_valid(Cow::Borrowed(null_map.as_ref()), filter);
            match &mut merged {
                Some(acc) => match nulls {
                    Cow::Owned(mut owned) => {
                        drop(null_map);
                        if let Some(only_fragments) = affected_fragments
                            && !owned.is_empty()
                            && decoded_posting_memory_bytes(&owned) < src_raw_bytes
                        {
                            // `acc_bytes + 2 * src_raw_bytes` is still reserved,
                            // which already exceeds `acc_bytes + pre_compact + max_frag`.
                            owned.shrink_to_fit(only_fragments);
                        }
                        *acc |= owned;
                    }
                    Cow::Borrowed(borrowed) => {
                        *acc |= borrowed;
                        drop(null_map);
                    }
                },
                None => {
                    let mut owned = nulls.into_owned();
                    drop(null_map);
                    if let Some(only_fragments) = affected_fragments
                        && !owned.is_empty()
                        && decoded_posting_memory_bytes(&owned) < src_raw_bytes
                    {
                        owned.shrink_to_fit(only_fragments);
                    }
                    merged = Some(owned);
                }
            }
            let post_bytes = merged.as_ref().map_or(0, decoded_posting_memory_bytes);
            writer.sync_transient_merge_bytes(post_bytes).await?;
        }
        Ok(merged)
    }
}
