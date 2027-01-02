// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared per-build DataFusion [`MemoryPool`] helpers for scalar index builds and merges.
//!
//! All scalar builders (`BTree`, `Bitmap`, `Json`, `ListElement`, `LabelList`) share
//! one per-build [`MemoryPool`] (typically `PeakRecordingPool<TrackConsumersPool<FairSpillPool>>`)
//! so scan, sort, JSON type inference, nested builders, merges, and writers account against
//! a single budget and react to `try_grow -> Err` by flushing/spilling intermediate state.
//!
//! Every builder registers at most ONE consumer with `can_spill = false` and drops its
//! `MemoryReservation` to `None` whenever `size() == 0` so DataFusion's `FairSpillPool`
//! never inflates `num_spill` while upstream spillable operators (e.g., `ByteBoundedSortExec`
//! or `ExternalSorter`) are still streaming slices.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::RecordBatch;
use datafusion_common::DataFusionError;
use datafusion_execution::disk_manager::DiskManagerBuilder;
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion_execution::runtime_env::{RuntimeEnv, RuntimeEnvBuilder};
use datafusion_physical_plan::SendableRecordBatchStream;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_datafusion_exec::byte_bounded_sort::{
    batch_logical_memory_size, estimate_key_column_row_encoding_bytes,
};
use lance_datafusion_exec::exec::{LanceExecutionOptions, new_scalar_build_memory_pool};

/// Default memory pool constructor used when a public `lance-index` entrypoint is
/// called directly without an explicit per-build pool from `lance`.
///
/// Delegates to the single shared workspace policy in
/// [`lance_datafusion_exec::exec::new_scalar_build_memory_pool`] so direct
/// builds, merges, remaps, and nested updates honor `LANCE_BYPASS_SPILLING`,
/// `LANCE_MEM_POOL_SIZE`, cgroup sizing, and `Component::DataFusionPool`
/// telemetry identically to `lance`.
pub fn default_scalar_memory_pool() -> Arc<dyn MemoryPool> {
    new_scalar_build_memory_pool(None) as Arc<dyn MemoryPool>
}

/// Returns the finite byte limit of `pool`, or `None` when unbounded/unknown.
#[inline]
pub fn pool_limit_bytes(pool: &dyn MemoryPool) -> Option<usize> {
    match pool.memory_limit() {
        MemoryLimit::Finite(limit) if limit > 0 => Some(limit),
        _ => None,
    }
}

/// Build a DataFusion [`RuntimeEnv`] bound to an existing per-build `memory_pool`
/// and optional temp-directory limit.
pub fn runtime_env_with_memory_pool(
    memory_pool: Arc<dyn MemoryPool>,
    max_temp_directory_size: Option<u64>,
) -> Result<Arc<RuntimeEnv>> {
    let max_temp = max_temp_directory_size.unwrap_or_else(|| {
        LanceExecutionOptions {
            use_spilling: true,
            ..Default::default()
        }
        .max_temp_directory_size()
    });
    let disk_manager = DiskManagerBuilder::default().with_max_temp_directory_size(max_temp);
    RuntimeEnvBuilder::new()
        .with_disk_manager_builder(disk_manager)
        .with_memory_pool(memory_pool)
        .build_arc()
        .map_err(|e| Error::internal(format!("Failed to build RuntimeEnv with memory pool: {e}")))
}

/// Lock-free telemetry counters for reactive scalar `MemoryPool` behavior.
#[derive(Debug, Default)]
pub struct ScalarMemoryStats {
    try_grow_failures: AtomicUsize,
    reactive_flushes: AtomicUsize,
    oversize_grants: AtomicUsize,
    lru_evictions: AtomicUsize,
}

impl ScalarMemoryStats {
    #[inline]
    pub fn record_try_grow_failure(&self) {
        self.try_grow_failures.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_reactive_flush(&self) {
        self.reactive_flushes.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_oversize_grant(&self) {
        self.oversize_grants.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_lru_eviction(&self) {
        self.lru_evictions.fetch_add(1, Ordering::Relaxed);
    }

    pub fn try_grow_failures(&self) -> usize {
        self.try_grow_failures.load(Ordering::Relaxed)
    }

    pub fn reactive_flushes(&self) -> usize {
        self.reactive_flushes.load(Ordering::Relaxed)
    }

    pub fn oversize_grants(&self) -> usize {
        self.oversize_grants.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn lru_evictions(&self) -> usize {
        self.lru_evictions.load(Ordering::Relaxed)
    }
}

/// Lazily-registered non-spillable (`can_spill = false`) reservation wrapper for a
/// single scalar index builder or auxiliary stage.
///
/// Dropping the underlying [`MemoryReservation`] to `None` whenever `size() == 0`
/// ensures idle builders never register in `FairSpillPool` and never reduce upstream
/// spillable operators' fair share. RAII `Drop` guarantees 100% release on error,
/// panic, or Tokio task cancellation.
pub struct ScalarBuildReservation {
    pool: Arc<dyn MemoryPool>,
    consumer_name: String,
    reservation: Option<MemoryReservation>,
    stats: Arc<ScalarMemoryStats>,
}

impl ScalarBuildReservation {
    pub fn new(
        pool: Arc<dyn MemoryPool>,
        consumer_name: impl Into<String>,
        stats: Arc<ScalarMemoryStats>,
    ) -> Self {
        Self {
            pool,
            consumer_name: consumer_name.into(),
            reservation: None,
            stats,
        }
    }

    #[inline]
    pub fn pool(&self) -> &Arc<dyn MemoryPool> {
        &self.pool
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.reservation.as_ref().map_or(0, MemoryReservation::size)
    }

    fn ensure_reservation(&mut self) -> &mut MemoryReservation {
        self.reservation.get_or_insert_with(|| {
            // Explicitly `can_spill = false` (default on `MemoryConsumer::new`) so
            // `FairSpillPool::num_spill` is never inflated while upstream sorts run.
            MemoryConsumer::new(self.consumer_name.clone()).register(&self.pool)
        })
    }

    /// Try to grow the reservation by `bytes` within the pool's budget.
    ///
    /// On failure, drops an empty reservation back to `None` and records a
    /// `try_grow_failure` metric.
    pub fn try_grow(&mut self, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let res = self.ensure_reservation();
        match res.try_grow(bytes) {
            Ok(()) => Ok(()),
            Err(e) => {
                if res.size() == 0 {
                    self.reservation = None;
                }
                self.stats.record_try_grow_failure();
                Err(Error::from(e))
            }
        }
    }

    /// Unconditionally grow the reservation for a strictly indivisible single-item
    /// allocation when all evictable/flushable state has already been freed to `0`.
    pub fn grow_oversize(&mut self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        self.ensure_reservation().grow(bytes);
        self.stats.record_oversize_grant();
    }

    /// Shrink the reservation by `bytes` (clamped to current size) and unregister
    /// from the pool if the resulting size reaches `0`.
    pub fn shrink(&mut self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        if let Some(res) = self.reservation.as_mut() {
            let current = res.size();
            if bytes >= current {
                res.free();
                self.reservation = None;
            } else {
                res.shrink(bytes);
            }
        }
    }

    /// Release all reserved bytes and unregister from the pool.
    pub fn free(&mut self) {
        if let Some(res) = self.reservation.take() {
            res.free();
        }
    }

    /// Split off a standalone RAII child reservation holding `bytes` already
    /// reserved in `self` (transfers accounting without changing total pool usage).
    pub fn split_off(&mut self, bytes: usize) -> Self {
        let mut child = Self::new(
            Arc::clone(&self.pool),
            self.consumer_name.clone(),
            Arc::clone(&self.stats),
        );
        if bytes == 0 {
            return child;
        }
        if let Some(res) = self.reservation.as_mut() {
            let taken = bytes.min(res.size());
            if taken > 0 {
                let child_res = res.split(taken);
                if res.size() == 0 {
                    self.reservation = None;
                }
                child.reservation = Some(child_res);
            }
        }
        child
    }
}

impl Drop for ScalarBuildReservation {
    fn drop(&mut self) {
        self.free();
    }
}

/// Value-owned RAII reservation binding a retained value `T` directly to its
/// [`ScalarBuildReservation`].
///
/// Because the reservation lives inside the same struct as `T`, ownership
/// transitions (moving a batch into a stream state, moving page extrema from
/// an accumulator into a lookup buffer, or dropping on error/cancellation)
/// can never leak reserved bytes or leave `T` unreserved.
pub struct Accounted<T> {
    value: T,
    reservation: ScalarBuildReservation,
}

impl<T> Accounted<T> {
    /// Reserve `bytes` strictly from `pool` and bind the reservation to `value`.
    /// On failure, `value` is dropped before returning the error.
    pub fn try_new(
        value: T,
        bytes: usize,
        pool: Arc<dyn MemoryPool>,
        consumer_name: impl Into<String>,
        stats: Arc<ScalarMemoryStats>,
    ) -> Result<Self> {
        let mut reservation = ScalarBuildReservation::new(pool, consumer_name, stats);
        if let Err(e) = reservation.try_grow(bytes) {
            drop(value);
            return Err(e);
        }
        Ok(Self { value, reservation })
    }

    /// Bind `value` to a child reservation split off from `parent` (transferring
    /// `bytes` already reserved on `parent` without changing total pool usage).
    pub fn from_split(value: T, bytes: usize, parent: &mut ScalarBuildReservation) -> Self {
        let reservation = parent.split_off(bytes);
        Self { value, reservation }
    }

    #[inline]
    pub fn value(&self) -> &T {
        &self.value
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.reservation.size()
    }

    /// Transform the retained value `T -> U` while preserving its RAII
    /// reservation across the transformation (e.g., zero-copy moving an owned
    /// `ScalarValue` heap buffer into an Arrow `ArrayRef`).
    pub fn try_map<U, E>(
        self,
        f: impl FnOnce(T) -> std::result::Result<U, E>,
    ) -> std::result::Result<Accounted<U>, E> {
        let Self { value, reservation } = self;
        match f(value) {
            Ok(mapped) => Ok(Accounted {
                value: mapped,
                reservation,
            }),
            Err(e) => {
                drop(reservation);
                Err(e)
            }
        }
    }
}

/// Fallback byte-bounded rechunking stream that passes batches `<= max_bytes`
/// through at zero cost, and binds any retained oversized parent batch to an
/// [`Accounted<RecordBatch>`] on `memory_pool` while delegating slice sizing
/// and dictionary compaction to [`lance_arrow::stream::take_next_compact_slice`].
///
/// When `key_col_idx` is `Some(col)`, also bounds each output slice's estimated
/// `RowConverter` encoding bytes (via `estimate_key_column_row_encoding_bytes`)
/// and compacts 1-row dictionary singletons carrying unreferenced dictionary
/// values so high-repetition or sliced dictionary inputs stay within budget.
///
/// Used ONLY when an upstream reader cannot bound decoded batch size via
/// `IndexReader::with_batch_size_bytes` (legacy V1 / mock readers) or for
/// oversized `new_data` batches arriving at a merge.
pub fn accounted_rechunk_stream(
    input: SendableRecordBatchStream,
    max_bytes: usize,
    memory_pool: Arc<dyn MemoryPool>,
    consumer_name: &str,
    key_col_idx: Option<usize>,
) -> SendableRecordBatchStream {
    let schema = input.schema();
    let max_bytes = max_bytes.max(1);
    let stats = Arc::new(ScalarMemoryStats::default());

    struct State {
        input: SendableRecordBatchStream,
        pending: Option<(Accounted<RecordBatch>, usize)>,
        memory_pool: Arc<dyn MemoryPool>,
        consumer_name: String,
        stats: Arc<ScalarMemoryStats>,
        max_bytes: usize,
        key_col_idx: Option<usize>,
    }

    let state = State {
        input,
        pending: None,
        memory_pool,
        consumer_name: consumer_name.to_string(),
        stats,
        max_bytes,
        key_col_idx,
    };

    let out = stream::try_unfold(state, |mut st| async move {
        loop {
            if let Some((parent, offset)) = st.pending.take() {
                let total_rows = parent.value().num_rows();
                if offset >= total_rows {
                    drop(parent);
                    continue;
                }
                let (mut piece, mut next_offset) = lance_arrow::stream::take_next_compact_slice(
                    parent.value(),
                    offset,
                    st.max_bytes,
                )
                .map_err(DataFusionError::from)?;
                // Also enforce row-encoding budget (e.g., 4,096 rows repeating
                // one 16 KiB dictionary value has small physical size but
                // >64 MiB hydrated `RowConverter` size).
                if let Some(key_col_idx) = st.key_col_idx {
                    let mut attempts = 0usize;
                    while piece.num_rows() > 1 {
                        let piece_enc = estimate_key_column_row_encoding_bytes(
                            piece.column(key_col_idx),
                            piece.num_rows(),
                        );
                        if piece_enc <= st.max_bytes {
                            break;
                        }
                        let cur_len = piece.num_rows();
                        let prop = ((cur_len as u128 * st.max_bytes as u128) / piece_enc as u128)
                            .clamp(1, (cur_len - 1) as u128)
                            as usize;
                        let next_len = if attempts == 0 {
                            prop
                        } else {
                            prop.min((cur_len / 2).max(1))
                        };
                        attempts += 1;
                        let sub = parent.value().slice(offset, next_len);
                        let (shrunk, sub_next) =
                            lance_arrow::stream::take_next_compact_slice(&sub, 0, st.max_bytes)
                                .map_err(DataFusionError::from)?;
                        piece = shrunk;
                        next_offset = offset + sub_next;
                    }
                }
                if next_offset < total_rows {
                    st.pending = Some((parent, next_offset));
                } else {
                    drop(parent);
                }
                return Ok(Some((piece, st)));
            }

            match st.input.next().await {
                Some(Ok(batch)) if batch.num_rows() == 0 => continue,
                Some(Ok(batch)) => {
                    let batch_bytes = batch.get_array_memory_size();
                    let logical_bytes = batch_logical_memory_size(&batch);
                    let has_dict_col = batch
                        .columns()
                        .iter()
                        .any(|c| matches!(c.data_type(), arrow_schema::DataType::Dictionary(_, _)));
                    let encoded_bytes = st.key_col_idx.map_or(0, |idx| {
                        estimate_key_column_row_encoding_bytes(batch.column(idx), batch.num_rows())
                    });
                    // Detect batches whose physical backing allocation is
                    // materially larger than their logical payload (either >2x
                    // + 64 KiB excess backing, or over-cap physical backing
                    // with >64 KiB reclaimable excess), while never copying
                    // genuine unsliced singletons where compaction cannot
                    // materially reduce retained memory.
                    let has_oversized_backing = batch_bytes
                        > logical_bytes.saturating_mul(2).saturating_add(64 * 1024)
                        || (batch_bytes > st.max_bytes
                            && batch_bytes > logical_bytes.saturating_add(64 * 1024));

                    // Compact 1-row singletons that retain materially oversized
                    // parent or dictionary backing buffers before handoff so
                    // downstream cursors charging logical bytes never retain
                    // unaccounted multi-MiB parent allocations.
                    if batch.num_rows() == 1 {
                        if has_oversized_backing
                            || (has_dict_col
                                && (batch_bytes > st.max_bytes || encoded_bytes > st.max_bytes))
                        {
                            let (piece, _) = lance_arrow::stream::take_next_compact_slice(
                                &batch,
                                0,
                                st.max_bytes,
                            )
                            .map_err(DataFusionError::from)?;
                            drop(batch);
                            return Ok(Some((piece, st)));
                        }
                        return Ok(Some((batch, st)));
                    }

                    if batch_bytes <= st.max_bytes
                        && encoded_bytes <= st.max_bytes
                        && !has_oversized_backing
                    {
                        return Ok(Some((batch, st)));
                    }
                    // Retain parent batch while slicing; bind its lifetime to
                    // `Accounted<RecordBatch>` so drop/error/cancel releases 100%.
                    let accounted = Accounted::try_new(
                        batch,
                        batch_bytes,
                        Arc::clone(&st.memory_pool),
                        st.consumer_name.clone(),
                        Arc::clone(&st.stats),
                    )
                    .map_err(|e| DataFusionError::External(Box::new(e)))?;
                    st.pending = Some((accounted, 0));
                }
                Some(Err(e)) => return Err(e),
                None => return Ok(None),
            }
        }
    });

    Box::pin(RecordBatchStreamAdapter::new(schema, out))
}

struct AbortOnDrop(Option<tokio::task::JoinHandle<()>>);

impl AbortOnDrop {
    fn take(&mut self) -> Option<tokio::task::JoinHandle<()>> {
        self.0.take()
    }
}

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

struct SharedPrefetchReservation {
    reservation: std::sync::Mutex<ScalarBuildReservation>,
    notify: tokio::sync::Notify,
}

impl SharedPrefetchReservation {
    fn reserved(&self) -> usize {
        self.reservation.lock().unwrap().size()
    }

    fn try_grow(&self, bytes: usize) -> Result<()> {
        self.reservation.lock().unwrap().try_grow(bytes)
    }

    fn shrink(&self, bytes: usize) {
        self.reservation.lock().unwrap().shrink(bytes);
        self.notify.notify_waiters();
    }
}

struct PrefetchedBatch {
    batch: Option<RecordBatch>,
    bytes: usize,
    shared: Arc<SharedPrefetchReservation>,
}

impl PrefetchedBatch {
    fn into_batch(mut self) -> RecordBatch {
        self.batch.take().expect("prefetched batch present")
    }
}

impl Drop for PrefetchedBatch {
    fn drop(&mut self) {
        self.batch.take();
        if self.bytes > 0 {
            self.shared.shrink(self.bytes);
            self.bytes = 0;
        }
    }
}

/// Single-batch background prefetch wrapper for ample-memory merge input
/// streams so independent segment reads + deletion filters overlap across
/// Tokio worker threads using a single reusable [`ScalarBuildReservation`]
/// handle (which unregisters cleanly to zero when idle so spillable operators
/// are never penalized).
///
/// Rechunks divisible inputs (and compacts sliced singletons retaining
/// oversized backing buffers) to `max_batch_bytes` via
/// [`accounted_rechunk_stream`], strictly waits until the previously queued
/// batch has been consumed and released (`reserved() == 0`) before pulling the
/// next batch, accounts full retained backing allocation (`get_array_memory_size`),
/// propagates producer panics, and aborts cleanly on drop.
pub fn accounted_prefetch_stream(
    input: SendableRecordBatchStream,
    memory_pool: Arc<dyn MemoryPool>,
    consumer_name: &str,
    max_batch_bytes: usize,
) -> SendableRecordBatchStream {
    let schema = input.schema();
    let cap_bytes = max_batch_bytes.max(1);
    let mut input = accounted_rechunk_stream(
        input,
        cap_bytes,
        Arc::clone(&memory_pool),
        consumer_name,
        None,
    );
    let (tx, rx) =
        tokio::sync::mpsc::channel::<std::result::Result<PrefetchedBatch, DataFusionError>>(1);
    let stats = Arc::new(ScalarMemoryStats::default());
    let shared = Arc::new(SharedPrefetchReservation {
        reservation: std::sync::Mutex::new(ScalarBuildReservation::new(
            memory_pool,
            consumer_name,
            stats,
        )),
        notify: tokio::sync::Notify::new(),
    });
    let shared_producer = Arc::clone(&shared);
    let handle = tokio::spawn(async move {
        'outer: while let Ok(permit) = tx.reserve().await {
            loop {
                let notified = shared_producer.notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if shared_producer.reserved() == 0 {
                    break;
                }
                tokio::select! {
                    _ = &mut notified => {}
                    _ = tx.closed() => break 'outer,
                }
            }
            match input.try_next().await {
                Ok(Some(batch)) => {
                    let bytes = batch
                        .get_array_memory_size()
                        .max(batch_logical_memory_size(&batch));
                    match shared_producer.try_grow(bytes) {
                        Ok(()) => permit.send(Ok(PrefetchedBatch {
                            batch: Some(batch),
                            bytes,
                            shared: Arc::clone(&shared_producer),
                        })),
                        Err(e) => {
                            drop(batch);
                            permit.send(Err(DataFusionError::External(Box::new(e))));
                            break 'outer;
                        }
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    permit.send(Err(e));
                    break;
                }
            }
        }
    });
    let guard = AbortOnDrop(Some(handle));
    let out = stream::try_unfold((rx, guard), |(mut rx, mut guard)| async move {
        match rx.recv().await {
            Some(Ok(prefetched)) => Ok(Some((prefetched.into_batch(), (rx, guard)))),
            Some(Err(e)) => {
                drop(guard);
                Err(e)
            }
            None => {
                if let Some(handle) = guard.take()
                    && let Err(join_err) = handle.await
                {
                    return Err(DataFusionError::Execution(format!(
                        "prefetch producer task failed: {join_err}"
                    )));
                }
                Ok(None)
            }
        }
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{StringArray, UInt64Array};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_execution::memory_pool::{FairSpillPool, PeakRecordingPool};

    #[test]
    fn test_scalar_build_reservation_lazy_register_and_drop_on_zero() {
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(1024));
        let stats = Arc::new(ScalarMemoryStats::default());
        let mut res = ScalarBuildReservation::new(Arc::clone(&pool), "TestBuilder", stats.clone());

        assert_eq!(res.size(), 0);
        assert_eq!(pool.reserved(), 0);

        res.try_grow(512).unwrap();
        assert_eq!(res.size(), 512);
        assert_eq!(pool.reserved(), 512);

        // Exceeds 1024 -> fails cleanly, records failure, preserves 512.
        assert!(res.try_grow(600).is_err());
        assert_eq!(stats.try_grow_failures(), 1);
        assert_eq!(res.size(), 512);

        // Shrinking to 0 unregisters (`self.reservation = None`).
        res.shrink(512);
        assert_eq!(res.size(), 0);
        assert!(res.reservation.is_none());
        assert_eq!(pool.reserved(), 0);

        // Split-off child reservation releases automatically on drop.
        res.try_grow(256).unwrap();
        {
            let child = res.split_off(256);
            assert_eq!(res.size(), 0);
            assert!(res.reservation.is_none());
            assert_eq!(child.size(), 256);
            assert_eq!(pool.reserved(), 256);
        }
        assert_eq!(res.size(), 0);
        assert!(res.reservation.is_none());
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn test_accounted_rechunk_stream_reserves_parent_and_releases_on_finish() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Utf8, false),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));
        let values: Vec<String> = (0..64)
            .map(|i| format!("{i:04}-{}", "x".repeat(512)))
            .collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(values)),
                Arc::new(UInt64Array::from_iter_values(0..64u64)),
            ],
        )
        .unwrap();
        let pool = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            1024 * 1024,
        ))));
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();

        let input = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(batch)]),
        ));
        let mut out = accounted_rechunk_stream(input, 4096, pool_dyn.clone(), "TestRechunk", None);
        let mut rows = 0usize;
        let mut batches = 0usize;
        while let Some(piece) = out.next().await {
            let piece = piece.unwrap();
            assert!(piece.get_array_memory_size() <= 4096 || piece.num_rows() == 1);
            rows += piece.num_rows();
            batches += 1;
        }
        assert_eq!(rows, 64);
        assert!(batches > 1);
        assert!(pool.peak_reserved() > 0);
        assert_eq!(pool_dyn.reserved(), 0);
    }

    #[tokio::test]
    async fn test_accounted_rechunk_stream_compacts_dictionaries_under_24mib_pool() {
        use arrow_array::{DictionaryArray, Int32Array, types::Int32Type};

        // 9,216 distinct 1 KiB dictionary values (~9 MiB total dictionary).
        // Each compacted slice must stay within `max_bytes` rather than
        // retaining the entire 9 MiB dictionary on every slice.
        let dict_type = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", dict_type, true),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));
        let n = 9_216usize;
        let pad = "d".repeat(1024 - 8);
        let vals: Vec<String> = (0..n).map(|i| format!("{i:07}_{pad}")).collect();
        let values = Arc::new(StringArray::from(vals));
        let keys = Int32Array::from_iter_values(0..n as i32);
        let dict_arr = Arc::new(DictionaryArray::<Int32Type>::try_new(keys, values).unwrap());
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                dict_arr,
                Arc::new(UInt64Array::from_iter_values(0..n as u64)),
            ],
        )
        .unwrap();
        let parent_bytes = batch.get_array_memory_size();
        assert!(parent_bytes > 8 * 1024 * 1024);

        let max_slice_bytes = 512 * 1024;
        let pool_limit = 24 * 1024 * 1024;
        let pool = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            pool_limit,
        ))));
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();

        let input = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(batch)]),
        ));
        let mut out = accounted_rechunk_stream(
            input,
            max_slice_bytes,
            pool_dyn.clone(),
            "TestDictCompactRechunk",
            Some(0),
        );

        let mut total_rows = 0usize;
        let mut slice_count = 0usize;
        while let Some(piece) = out.next().await {
            let piece = piece.unwrap();
            assert!(
                piece.get_array_memory_size() <= max_slice_bytes,
                "dictionary slice must be compacted to <= {max_slice_bytes}, got {}",
                piece.get_array_memory_size()
            );
            assert!(
                estimate_key_column_row_encoding_bytes(piece.column(0), piece.num_rows())
                    <= max_slice_bytes,
                "dictionary slice encoded size must be <= {max_slice_bytes}"
            );
            total_rows += piece.num_rows();
            slice_count += 1;
        }
        assert_eq!(total_rows, n);
        assert!(slice_count >= 16);
        assert!(pool.peak_reserved() >= parent_bytes && pool.peak_reserved() <= pool_limit);
        assert_eq!(pool_dyn.reserved(), 0);
    }

    #[tokio::test]
    async fn test_accounted_rechunk_stream_splits_repeated_dict_and_compacts_singleton() {
        use arrow_array::{DictionaryArray, Int32Array, types::Int32Type};

        let dict_type = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", dict_type, true),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));

        // 4,096 rows repeating ONE 16 KiB dictionary value (~64 KiB physical,
        // >64 MiB hydrated in Arrow RowConverter).
        let repeated = "r".repeat(16 * 1024);
        let rep_dict = Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(vec![0i32; 4096]),
                Arc::new(StringArray::from(vec![repeated.as_str()])),
            )
            .unwrap(),
        );
        let rep_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                rep_dict,
                Arc::new(UInt64Array::from_iter_values(0..4096u64)),
            ],
        )
        .unwrap();

        // 1-row dictionary singleton referencing 1 entry inside a 9,216-entry (~9 MiB) dict.
        let pad_1k = "u".repeat(1024 - 8);
        let big_vals: Vec<String> = (0..9_216).map(|i| format!("{i:07}_{pad_1k}")).collect();
        let single_dict = Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(vec![42i32]),
                Arc::new(StringArray::from(big_vals)),
            )
            .unwrap(),
        );
        let single_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![single_dict, Arc::new(UInt64Array::from(vec![99_999u64]))],
        )
        .unwrap();
        assert!(single_batch.get_array_memory_size() > 8 * 1024 * 1024);

        let max_slice_bytes = 2 * 1024 * 1024;
        let pool = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            24 * 1024 * 1024,
        ))));
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();

        let input = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(rep_batch), Ok(single_batch)]),
        ));
        let mut out = accounted_rechunk_stream(
            input,
            max_slice_bytes,
            pool_dyn.clone(),
            "TestRepeatedAndSingletonDict",
            Some(0),
        );

        let mut total_rows = 0usize;
        let mut slices = 0usize;
        let mut last_size = 0usize;
        while let Some(piece) = out.next().await {
            let piece = piece.unwrap();
            last_size = piece.get_array_memory_size();
            assert!(last_size <= max_slice_bytes);
            assert!(
                estimate_key_column_row_encoding_bytes(piece.column(0), piece.num_rows())
                    <= max_slice_bytes
            );
            total_rows += piece.num_rows();
            slices += 1;
        }
        assert_eq!(total_rows, 4097);
        assert!(
            slices > 20,
            "expected repeated dict to split into >20 slices, got {slices}"
        );
        assert!(
            last_size < 16 * 1024,
            "1-row dictionary singleton should be compacted to ~1 KiB, got {last_size}"
        );
        assert_eq!(pool_dyn.reserved(), 0);
    }

    #[tokio::test]
    async fn test_accounted_prefetch_stream_accounts_and_aborts_on_drop() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::UInt64, false)]));
        let mk = |s: &Arc<Schema>, start: u64| {
            RecordBatch::try_new(
                Arc::clone(s),
                vec![Arc::new(UInt64Array::from(
                    (start..start + 64).collect::<Vec<_>>(),
                ))],
            )
            .unwrap()
        };
        let pool = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            4 * 1024 * 1024,
        ))));
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();

        // Full consumption preserves order and releases 100%.
        let input = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![
                Ok(mk(&schema, 0)),
                Ok(mk(&schema, 64)),
                Ok(mk(&schema, 128)),
            ]),
        ));
        let mut prefetched =
            accounted_prefetch_stream(input, Arc::clone(&pool_dyn), "TestPrefetch", 1024 * 1024);
        let mut seen = Vec::new();
        while let Some(b) = prefetched.next().await {
            let b = b.unwrap();
            let col = b.column(0).as_any().downcast_ref::<UInt64Array>().unwrap();
            seen.extend(col.values().iter().copied());
        }
        assert_eq!(seen, (0..192u64).collect::<Vec<_>>());
        assert!(pool.peak_reserved() > 0);
        assert_eq!(pool_dyn.reserved(), 0);

        // Early drop aborts producer and releases 100%.
        let schema2 = Arc::clone(&schema);
        let input2 = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter((0..100u64).map(move |i| {
                Ok(RecordBatch::try_new(
                    Arc::clone(&schema2),
                    vec![Arc::new(UInt64Array::from(
                        (i * 64..(i + 1) * 64).collect::<Vec<_>>(),
                    ))],
                )
                .unwrap())
            })),
        ));
        let mut prefetched2 = accounted_prefetch_stream(
            input2,
            Arc::clone(&pool_dyn),
            "TestPrefetchAbort",
            1024 * 1024,
        );
        let first = prefetched2.next().await.unwrap().unwrap();
        assert_eq!(first.num_rows(), 64);
        drop(prefetched2);
        // Yield briefly so the aborted task drops its owned state.
        for _ in 0..10 {
            if pool_dyn.reserved() == 0 {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert_eq!(pool_dyn.reserved(), 0);
    }

    #[tokio::test]
    async fn test_accounted_prefetch_stream_propagates_producer_panic_after_batch() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::UInt64, false)]));
        let schema_clone = Arc::clone(&schema);
        let input = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::unfold(0u8, move |step| {
                let schema = Arc::clone(&schema_clone);
                async move {
                    match step {
                        0 => {
                            let batch = RecordBatch::try_new(
                                schema,
                                vec![Arc::new(UInt64Array::from(vec![1u64, 2, 3]))],
                            )
                            .unwrap();
                            Some((Ok(batch), 1))
                        }
                        _ => panic!("simulated producer panic after first batch"),
                    }
                }
            }),
        ));
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(4 * 1024 * 1024));
        let mut prefetched =
            accounted_prefetch_stream(input, Arc::clone(&pool), "TestPrefetchPanic", 1024 * 1024);

        let first = prefetched.next().await.unwrap().unwrap();
        assert_eq!(first.num_rows(), 3);
        let err = prefetched
            .next()
            .await
            .expect("panic must propagate as Err, never silent EOF")
            .unwrap_err();
        assert!(
            err.to_string().contains("prefetch producer task failed"),
            "unexpected error: {err}"
        );
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn test_accounted_prefetch_stream_enforces_combined_byte_cap_and_recovers_from_pressure()
    {
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Utf8, false)]));
        let make_1_5mib = |tag: &str| {
            let s = format!("{tag}_{}", "x".repeat(1536 * 1024));
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(StringArray::from(vec![s]))],
            )
            .unwrap()
        };

        // Part A: Two consecutive ~1.5 MiB batches under a 2 MiB prefetch cap
        // must never pull or reserve batch 2 while batch 1 is queued (~3 MiB
        // live RAM / pool bytes prevented).
        let pool_cap = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            16 * 1024 * 1024,
        ))));
        let pool_cap_dyn: Arc<dyn MemoryPool> = pool_cap.clone();
        let pulls = Arc::new(AtomicUsize::new(0));
        let pulls_prod = Arc::clone(&pulls);
        let schema_a = Arc::clone(&schema);
        let input_cap = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(["a", "b"]).map(move |tag| {
                pulls_prod.fetch_add(1, Ordering::SeqCst);
                let s = format!("{tag}_{}", "x".repeat(1536 * 1024));
                Ok(RecordBatch::try_new(
                    Arc::clone(&schema_a),
                    vec![Arc::new(StringArray::from(vec![s]))],
                )
                .unwrap())
            }),
        ));
        let mut prefetched = accounted_prefetch_stream(
            input_cap,
            Arc::clone(&pool_cap_dyn),
            "TestPrefetchByteCap",
            2 * 1024 * 1024,
        );
        // Give producer a chance to prefetch ahead before consumer drains.
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
        assert!(
            pool_cap_dyn.reserved() > 1024 * 1024,
            "first 1.5 MiB batch should be queued and accounted before drain"
        );
        assert_eq!(
            pulls.load(Ordering::SeqCst),
            1,
            "producer must not pull second 1.5 MiB batch while first is queued"
        );
        assert!(
            pool_cap.peak_reserved() <= 2 * 1024 * 1024,
            "prefetch exceeded 2 MiB byte cap: peak={}",
            pool_cap.peak_reserved()
        );
        let mut count = 0usize;
        while let Some(b) = prefetched.next().await {
            count += b.unwrap().num_rows();
        }
        assert_eq!(count, 2);
        assert!(
            pool_cap.peak_reserved() <= 2 * 1024 * 1024,
            "prefetch exceeded 2 MiB byte cap after drain: peak={}",
            pool_cap.peak_reserved()
        );
        assert_eq!(pool_cap_dyn.reserved(), 0);

        // Part B: Asymmetric singleton (`0.75 MiB` followed by `1.5 MiB`
        // singleton under a strict `2 MiB` pool and `2 MiB` cap) must never
        // overlap in memory or require oversize grants.
        let pool_asym = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            2 * 1024 * 1024,
        ))));
        let pool_asym_dyn: Arc<dyn MemoryPool> = pool_asym.clone();
        let small_expected = format!("small_{}", "s".repeat(768 * 1024));
        let big_expected = format!("big_{}", "b".repeat(1536 * 1024));
        let asym_pulls = Arc::new(AtomicUsize::new(0));
        let asym_pulls_prod = Arc::clone(&asym_pulls);
        let b_small = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec![small_expected.clone()]))],
        )
        .unwrap();
        let b_big = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec![big_expected.clone()]))],
        )
        .unwrap();
        let input_asym = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![b_small, b_big]).map(move |batch| {
                asym_pulls_prod.fetch_add(1, Ordering::SeqCst);
                Ok(batch)
            }),
        ));
        let mut prefetched_asym = accounted_prefetch_stream(
            input_asym,
            Arc::clone(&pool_asym_dyn),
            "TestPrefetchAsymSingleton",
            2 * 1024 * 1024,
        );
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
        assert_eq!(
            asym_pulls.load(Ordering::SeqCst),
            1,
            "producer must wait for 0.75 MiB batch to drain before pulling 1.5 MiB singleton"
        );
        let a1 = prefetched_asym.next().await.unwrap().unwrap();
        let a1_col = a1.column(0).as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(a1_col.value(0), small_expected);
        let a2 = prefetched_asym.next().await.unwrap().unwrap();
        let a2_col = a2.column(0).as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(a2_col.value(0), big_expected);
        assert!(prefetched_asym.next().await.is_none());
        assert!(
            pool_asym.peak_reserved() <= 2 * 1024 * 1024,
            "asymmetric singleton exceeded 2 MiB cap: peak={}",
            pool_asym.peak_reserved()
        );
        assert_eq!(pool_asym_dyn.reserved(), 0);

        // Part C: Tight pool (`3 MiB`) with `0.75 MiB` followed by a physically
        // `1.5 MiB` divisible parent under `1 MiB` rechunk cap must succeed
        // because the queued batch drains completely before rechunking begins
        // (zero competition with any pre-reservation guard).
        let pool_tight = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            3 * 1024 * 1024,
        ))));
        let pool_tight_dyn: Arc<dyn MemoryPool> = pool_tight.clone();
        let div_rows: Vec<String> = (0..3)
            .map(|i| format!("div{i}_{}", "d".repeat(512 * 1024)))
            .collect();
        let b_small_tight = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec![small_expected.clone()]))],
        )
        .unwrap();
        let b_div_tight = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(div_rows.clone()))],
        )
        .unwrap();
        let input_tight = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(b_small_tight), Ok(b_div_tight)]),
        ));
        let mut prefetched_tight = accounted_prefetch_stream(
            input_tight,
            Arc::clone(&pool_tight_dyn),
            "TestPrefetchTightRechunk",
            1024 * 1024,
        );
        let mut got_tight = Vec::new();
        while let Some(b) = prefetched_tight.next().await {
            let b = b.unwrap();
            assert!(
                b.get_array_memory_size() <= 1024 * 1024,
                "rechunked output exceeded 1 MiB cap: physical={}",
                b.get_array_memory_size()
            );
            let col = b.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            for i in 0..b.num_rows() {
                got_tight.push(col.value(i).to_string());
            }
        }
        let mut expected_tight = vec![small_expected];
        expected_tight.extend(div_rows);
        assert_eq!(got_tight, expected_tight);
        assert!(pool_tight.peak_reserved() <= 3 * 1024 * 1024);
        assert_eq!(pool_tight_dyn.reserved(), 0);

        // Part D: Divisible `2.5 MiB` batch under a `2 MiB` cap must be
        // rechunked into `<= 2 MiB` pieces preserving exact row payloads.
        let pool_rechunk: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(16 * 1024 * 1024));
        let rows_512k: Vec<String> = (0..5)
            .map(|i| format!("r{i}_{}", "r".repeat(512 * 1024)))
            .collect();
        let divisible_2_5mib = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(rows_512k.clone()))],
        )
        .unwrap();
        assert!(divisible_2_5mib.get_array_memory_size() > 2 * 1024 * 1024);
        let input_rechunk = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(divisible_2_5mib)]),
        ));
        let mut prefetched_rechunk = accounted_prefetch_stream(
            input_rechunk,
            Arc::clone(&pool_rechunk),
            "TestPrefetchRechunkCap",
            2 * 1024 * 1024,
        );
        let mut chunk_count = 0usize;
        let mut got_rechunk = Vec::new();
        while let Some(b) = prefetched_rechunk.next().await {
            let b = b.unwrap();
            assert!(
                b.get_array_memory_size() <= 2 * 1024 * 1024,
                "rechunked prefetch batch exceeded 2 MiB physical cap: physical={}",
                b.get_array_memory_size()
            );
            let col = b.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            for i in 0..b.num_rows() {
                got_rechunk.push(col.value(i).to_string());
            }
            chunk_count += 1;
        }
        assert!(
            chunk_count >= 2,
            "expected divisible 2.5 MiB batch to split"
        );
        assert_eq!(got_rechunk, rows_512k);
        assert_eq!(pool_rechunk.reserved(), 0);

        // Part E: Sliced 1-row UTF-8 singletons retaining oversized parent
        // backing buffers:
        // E1 (> max_batch_bytes): compacted so multi-MiB parent is dropped.
        let pool_slice_big = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            16 * 1024 * 1024,
        ))));
        let pool_slice_big_dyn: Arc<dyn MemoryPool> = pool_slice_big.clone();
        let wide_3mib = format!("w_{}", "w".repeat(3 * 1024 * 1024));
        let parent_3mib = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec![wide_3mib.as_str(), "z"]))],
        )
        .unwrap();
        let tail_3mib = parent_3mib.slice(1, 1);
        drop(parent_3mib);
        assert!(tail_3mib.get_array_memory_size() > 3 * 1024 * 1024);
        let input_slice_big = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(tail_3mib)]),
        ));
        let mut prefetched_slice_big = accounted_prefetch_stream(
            input_slice_big,
            Arc::clone(&pool_slice_big_dyn),
            "TestPrefetchCompactSlicedSingleton",
            2 * 1024 * 1024,
        );
        let sb = prefetched_slice_big.next().await.unwrap().unwrap();
        assert_eq!(sb.num_rows(), 1);
        assert_eq!(
            sb.column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            "z"
        );
        assert!(
            sb.get_array_memory_size() < 4096,
            "oversized sliced 1-row UTF-8 singleton retained multi-MiB parent: physical={}",
            sb.get_array_memory_size()
        );
        assert!(
            pool_slice_big.peak_reserved() < 64 * 1024,
            "compacted sliced singleton should reserve tiny memory; peak={}",
            pool_slice_big.peak_reserved()
        );
        assert!(prefetched_slice_big.next().await.is_none());
        assert_eq!(pool_slice_big_dyn.reserved(), 0);

        // E2 (<= max_batch_bytes) fed into `byte_bounded_kway_merge`: a sliced
        // 1-row `"z"` retaining a 1.5 MiB parent under a 2 MiB cap must be
        // compacted BEFORE handoff so neither prefetch nor the merge cursor
        // (which accounts logical bytes) retains an unaccounted 1.5 MiB buffer.
        let pool_cursor = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            16 * 1024 * 1024,
        ))));
        let pool_cursor_dyn: Arc<dyn MemoryPool> = pool_cursor.clone();
        let merge_schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8, false),
            Field::new("id", DataType::UInt64, false),
        ]));
        let wide_1_5mib = format!("m_{}", "m".repeat(1536 * 1024));
        let parent_1_5mib = RecordBatch::try_new(
            Arc::clone(&merge_schema),
            vec![
                Arc::new(StringArray::from(vec![wide_1_5mib.as_str(), "z"])),
                Arc::new(UInt64Array::from(vec![10u64, 20])),
            ],
        )
        .unwrap();
        let tail_1_5mib = parent_1_5mib.slice(1, 1);
        drop(parent_1_5mib);
        assert!(tail_1_5mib.get_array_memory_size() >= 1536 * 1024);
        let s0_raw: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&merge_schema),
            stream::iter(vec![Ok(tail_1_5mib)]),
        ));
        let s0_prefetched = accounted_prefetch_stream(
            s0_raw,
            Arc::clone(&pool_cursor_dyn),
            "TestPrefetchCompactBeforeCursor",
            2 * 1024 * 1024,
        );
        let s1_batch = RecordBatch::try_new(
            Arc::clone(&merge_schema),
            vec![
                Arc::new(StringArray::from(vec!["a"])),
                Arc::new(UInt64Array::from(vec![1u64])),
            ],
        )
        .unwrap();
        let s1_raw: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&merge_schema),
            stream::iter(vec![Ok(s1_batch)]),
        ));
        let sort_expr = datafusion_physical_expr::PhysicalSortExpr {
            expr: Arc::new(datafusion_physical_expr::expressions::Column::new("k", 0)),
            options: arrow_schema::SortOptions {
                descending: false,
                nulls_first: true,
            },
        };
        let rt = runtime_env_with_memory_pool(Arc::clone(&pool_cursor_dyn), None).unwrap();
        let mut merged = lance_datafusion_exec::byte_bounded_sort::byte_bounded_kway_merge(
            vec![s0_prefetched, s1_raw],
            Arc::clone(&merge_schema),
            [sort_expr].into(),
            64 * 1024,
            1,
            Arc::clone(&pool_cursor_dyn),
            rt,
            "TestCursorCompact",
        )
        .await
        .unwrap();
        // After emitting `"a"`, `"z"` is still held live in stream 0's merge
        // cursor; live and peak reservations must reflect only the compacted
        // `"z"` batch, never the dropped 1.5 MiB parent.
        let m0 = merged.next().await.unwrap().unwrap();
        assert_eq!(
            m0.column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            "a"
        );
        assert!(
            pool_cursor_dyn.reserved() > 0 && pool_cursor_dyn.reserved() < 64 * 1024,
            "live cursor reservation for compacted 'z' should be >0 and <64 KiB; reserved={}",
            pool_cursor_dyn.reserved()
        );
        let m1 = merged.next().await.unwrap().unwrap();
        assert_eq!(
            m1.column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            "z"
        );
        assert!(
            m1.get_array_memory_size() < 4096,
            "cursor-output compacted 'z' retained wide parent: physical={}",
            m1.get_array_memory_size()
        );
        assert!(merged.next().await.is_none());
        assert!(
            pool_cursor.peak_reserved() < 64 * 1024,
            "compacted handoff should never retain 1.5 MiB parent in pool; peak={}",
            pool_cursor.peak_reserved()
        );
        assert_eq!(pool_cursor_dyn.reserved(), 0);

        // E3: Genuine unsliced 3 MiB 1-row UTF-8 singleton must NOT be
        // deep-copied (its buffer pointer must pass through unchanged).
        let pool_unsliced: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(16 * 1024 * 1024));
        let genuine_3mib_str = format!("g_{}", "g".repeat(3 * 1024 * 1024));
        let genuine_3mib = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec![genuine_3mib_str.clone()]))],
        )
        .unwrap();
        let orig_values_ptr = genuine_3mib.column(0).to_data().buffers()[1].as_ptr();
        let input_unsliced = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(genuine_3mib)]),
        ));
        let mut prefetched_unsliced = accounted_prefetch_stream(
            input_unsliced,
            Arc::clone(&pool_unsliced),
            "TestPrefetchNoCopyUnslicedSingleton",
            2 * 1024 * 1024,
        );
        let out_unsliced = prefetched_unsliced.next().await.unwrap().unwrap();
        let out_values_ptr = out_unsliced.column(0).to_data().buffers()[1].as_ptr();
        assert_eq!(
            out_values_ptr, orig_values_ptr,
            "genuine unsliced 3 MiB UTF-8 singleton must pass through zero-copy"
        );
        assert_eq!(
            out_unsliced
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            genuine_3mib_str
        );
        assert!(prefetched_unsliced.next().await.is_none());
        assert_eq!(pool_unsliced.reserved(), 0);

        // E4: Moderately oversized over-cap slice (`[1 MiB, 1.5 MiB]` sliced to
        // its `1.5 MiB` second row under a strict `2 MiB` pool and `2 MiB` cap)
        // must be compacted before admission so the 1 MiB unreferenced prefix
        // is dropped and the 1.5 MiB payload fits within the 2 MiB pool.
        let pool_mod = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            2 * 1024 * 1024,
        ))));
        let pool_mod_dyn: Arc<dyn MemoryPool> = pool_mod.clone();
        let prefix_1mib = format!("p_{}", "p".repeat(1024 * 1024));
        let suffix_1_5mib = format!("s_{}", "s".repeat(1536 * 1024));
        let parent_2_5mib = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec![
                prefix_1mib.as_str(),
                suffix_1_5mib.as_str(),
            ]))],
        )
        .unwrap();
        let tail_mod = parent_2_5mib.slice(1, 1);
        drop(parent_2_5mib);
        assert!(tail_mod.get_array_memory_size() > 2 * 1024 * 1024);
        let input_mod = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(tail_mod)]),
        ));
        let mut prefetched_mod = accounted_prefetch_stream(
            input_mod,
            Arc::clone(&pool_mod_dyn),
            "TestPrefetchCompactModerateSlice",
            2 * 1024 * 1024,
        );
        let out_mod = prefetched_mod.next().await.unwrap().unwrap();
        assert_eq!(out_mod.num_rows(), 1);
        assert!(
            out_mod.get_array_memory_size() <= 2 * 1024 * 1024,
            "over-cap moderate slice retained 1 MiB prefix: physical={}",
            out_mod.get_array_memory_size()
        );
        assert_eq!(
            out_mod
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            suffix_1_5mib
        );
        assert!(prefetched_mod.next().await.is_none());
        assert!(pool_mod.peak_reserved() <= 2 * 1024 * 1024);
        assert_eq!(pool_mod_dyn.reserved(), 0);

        // E5: Over-cap sliced singleton (`3 MiB` UTF-8 key sliced from a
        // `9 MiB` `[6 MiB, 3 MiB]` parent under a `2 MiB` cap) where
        // `logical > max_bytes` and `4 * logical >= physical` yet
        // `physical > 2 * logical + 64 KiB` MUST still be compacted so
        // downstream cursors charging logical bytes never retain 9 MiB.
        let pool_e5 = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            16 * 1024 * 1024,
        ))));
        let pool_e5_dyn: Arc<dyn MemoryPool> = pool_e5.clone();
        let prefix_6mib = format!("p6_{}", "a".repeat(6 * 1024 * 1024));
        let suffix_3mib = format!("s3_{}", "b".repeat(3 * 1024 * 1024));
        let parent_9mib = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec![
                prefix_6mib.as_str(),
                suffix_3mib.as_str(),
            ]))],
        )
        .unwrap();
        let sliced_3mib_from_9mib = parent_9mib.slice(1, 1);
        assert!(sliced_3mib_from_9mib.get_array_memory_size() >= 9 * 1024 * 1024);
        let input_e5 = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(sliced_3mib_from_9mib)]),
        ));
        let mut rechunked_e5 = accounted_rechunk_stream(
            input_e5,
            2 * 1024 * 1024,
            Arc::clone(&pool_e5_dyn),
            "TestRechunkOversizedSingleton3of9",
            Some(0),
        );
        let out_e5 = rechunked_e5.next().await.unwrap().unwrap();
        assert_eq!(out_e5.num_rows(), 1);
        assert!(
            out_e5.get_array_memory_size() <= 3 * 1024 * 1024 + 64 * 1024,
            "sliced 3 MiB singleton retained 9 MiB backing buffer: physical={}",
            out_e5.get_array_memory_size()
        );
        assert_eq!(
            out_e5
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            suffix_3mib
        );
        assert!(rechunked_e5.next().await.is_none());
        assert_eq!(pool_e5_dyn.reserved(), 0);

        // Multi-row `[6 MiB, 3 MiB]` parent passed directly to
        // `accounted_rechunk_stream` under a `2 MiB` cap must compact BOTH
        // emitted 1-row slices rather than pinning the 9 MiB parent.
        let input_e5_multi = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(parent_9mib)]),
        ));
        let mut rechunked_e5_multi = accounted_rechunk_stream(
            input_e5_multi,
            2 * 1024 * 1024,
            Arc::clone(&pool_e5_dyn),
            "TestRechunkOversizedMulti6and3",
            Some(0),
        );
        let out_r0 = rechunked_e5_multi.next().await.unwrap().unwrap();
        assert_eq!(out_r0.num_rows(), 1);
        assert!(
            out_r0.get_array_memory_size() <= 6 * 1024 * 1024 + 64 * 1024,
            "row 0 retained 9 MiB backing buffer: physical={}",
            out_r0.get_array_memory_size()
        );
        let out_r1 = rechunked_e5_multi.next().await.unwrap().unwrap();
        assert_eq!(out_r1.num_rows(), 1);
        assert!(
            out_r1.get_array_memory_size() <= 3 * 1024 * 1024 + 64 * 1024,
            "row 1 retained 9 MiB backing buffer: physical={}",
            out_r1.get_array_memory_size()
        );
        assert!(rechunked_e5_multi.next().await.is_none());
        assert_eq!(pool_e5_dyn.reserved(), 0);

        // E5b: Over-cap sliced singleton (`6 MiB` UTF-8 key sliced from a
        // `9 MiB` `[3 MiB, 6 MiB]` parent under a `2 MiB` cap) where
        // `logical > max_bytes` and `physical <= 2 * logical + 64 KiB` yet
        // `physical > logical + 64 KiB` MUST still be compacted so downstream
        // merge cursors charging logical bytes never retain the 3 MiB dead
        // prefix; meanwhile a genuine unsliced `6 MiB` singleton MUST still
        // pass through zero-copy.
        let prefix_3mib = format!("p3_{}", "c".repeat(3 * 1024 * 1024));
        let suffix_6mib = format!("s6_{}", "d".repeat(6 * 1024 * 1024));
        let parent_3_6mib = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec![
                prefix_3mib.as_str(),
                suffix_6mib.as_str(),
            ]))],
        )
        .unwrap();
        let sliced_6mib_from_9mib = parent_3_6mib.slice(1, 1);
        drop(parent_3_6mib);
        assert!(sliced_6mib_from_9mib.get_array_memory_size() >= 9 * 1024 * 1024);
        let input_e5b = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(sliced_6mib_from_9mib)]),
        ));
        let mut rechunked_e5b = accounted_rechunk_stream(
            input_e5b,
            2 * 1024 * 1024,
            Arc::clone(&pool_e5_dyn),
            "TestRechunkOversizedSingleton6of9",
            Some(0),
        );
        let out_e5b = rechunked_e5b.next().await.unwrap().unwrap();
        assert_eq!(out_e5b.num_rows(), 1);
        assert!(
            out_e5b.get_array_memory_size() <= 6 * 1024 * 1024 + 64 * 1024,
            "sliced 6 MiB singleton retained 3 MiB dead prefix: physical={}",
            out_e5b.get_array_memory_size()
        );
        assert_eq!(
            out_e5b
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            suffix_6mib
        );
        assert!(rechunked_e5b.next().await.is_none());
        assert_eq!(pool_e5_dyn.reserved(), 0);

        let genuine_6mib = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec![suffix_6mib.clone()]))],
        )
        .unwrap();
        let orig_6mib_ptr = genuine_6mib.column(0).to_data().buffers()[1].as_ptr();
        let input_e5b_unsliced = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(genuine_6mib)]),
        ));
        let mut rechunked_e5b_unsliced = accounted_rechunk_stream(
            input_e5b_unsliced,
            2 * 1024 * 1024,
            Arc::clone(&pool_e5_dyn),
            "TestRechunkUnslicedSingleton6MiB",
            Some(0),
        );
        let out_e5b_unsliced = rechunked_e5b_unsliced.next().await.unwrap().unwrap();
        assert_eq!(
            out_e5b_unsliced.column(0).to_data().buffers()[1].as_ptr(),
            orig_6mib_ptr,
            "genuine unsliced 6 MiB UTF-8 singleton must pass through zero-copy"
        );
        assert_eq!(
            out_e5b_unsliced
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            suffix_6mib
        );
        assert!(rechunked_e5b_unsliced.next().await.is_none());
        assert_eq!(pool_e5_dyn.reserved(), 0);

        // Part F: External pool pressure (`4 MiB` pool, `2 MiB` external hold,
        // two `1.5 MiB` batches): single-slot gating never pulls p2 while p1 is
        // queued, and draining p1 allows p2 to pull and succeed with exact
        // payload equality.
        let pool_press: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(4 * 1024 * 1024));
        let external = MemoryConsumer::new("ExternalHold").register(&pool_press);
        external.try_grow(2 * 1024 * 1024).unwrap();
        let pulls_press = Arc::new(AtomicUsize::new(0));
        let pulls_press_prod = Arc::clone(&pulls_press);
        let p1_expected = format!("p1_{}", "x".repeat(1536 * 1024));
        let p2_expected = format!("p2_{}", "x".repeat(1536 * 1024));
        let input_press = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![make_1_5mib("p1"), make_1_5mib("p2")]).map(move |batch| {
                pulls_press_prod.fetch_add(1, Ordering::SeqCst);
                Ok(batch)
            }),
        ));
        let mut prefetched_press = accounted_prefetch_stream(
            input_press,
            Arc::clone(&pool_press),
            "TestPrefetchPressure",
            4 * 1024 * 1024,
        );
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
        assert_eq!(
            pulls_press.load(Ordering::SeqCst),
            1,
            "producer must wait for p1 to drain before pulling p2"
        );
        let b1 = prefetched_press.next().await.unwrap().unwrap();
        assert_eq!(b1.num_rows(), 1);
        let b1_col = b1.column(0).as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(b1_col.value(0), p1_expected);
        let b2 = prefetched_press.next().await.unwrap().unwrap();
        assert_eq!(b2.num_rows(), 1);
        let b2_col = b2.column(0).as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(b2_col.value(0), p2_expected);
        assert!(prefetched_press.next().await.is_none());
        external.free();
        assert_eq!(pool_press.reserved(), 0);
    }
}
