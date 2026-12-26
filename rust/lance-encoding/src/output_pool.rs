// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Pluggable allocator and opt-in bounded buffer pool for decoded output buffers.
//!
//! 1. [`DecodeOutputAllocator`] / [`set_decode_output_allocator`]: host-provided allocator
//!    (e.g. pinned memory in `lance-cuvs`) for multi-page non-null `FixedSizeList<Float32>` batches.
//! 2. An opt-in, bounded, process-wide reusable `Vec<u8>` pool for large (`>= 1 MiB`) multi-page
//!    variable-width payload buffers (`Utf8`, `Binary`, `LargeUtf8`, `LargeBinary`), avoiding
//!    repeated `mmap`/page-fault/`munmap` cycles above glibc's 32 MiB mmap threshold.
//!
//!    Pooling is disabled by default (`DEFAULT_MAX_VAR_POOLED_BYTES = 0`) so processes without
//!    opt-in pay zero locking and receive standard Arrow `Buffer` allocations; set
//!    `LANCE_DECODE_BUFFER_POOL_BYTES` to `>= 1 MiB` (e.g. `268435456` for 256 MiB) to enable.
//!    When enabled, the pool enforces `idle_bytes + in_flight_slack_bytes <= max_pooled_bytes`
//!    (counting both idle buffers and uncounted Arrow custom-allocation slack `cap - len`). On
//!    `Vec` reservation failure in `checkout` or offset allocation, idle buffers are drained
//!    outside the lock and reservation is retried once. Pooling is scoped to multi-page
//!    `decode_variable` because custom allocations break zero-copy `Buffer::into_mutable`
//!    retention in byte-view and inverted-index readers.

use std::cmp::Reverse;
use std::collections::VecDeque;
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::{Arc, LazyLock, Mutex, RwLock};

use arrow_array::cast::AsArray;
use arrow_array::types::Float32Type;
use arrow_array::{Array, ArrayRef, FixedSizeListArray, Float32Array};
use arrow_buffer::{Buffer, ScalarBuffer};
use arrow_schema::DataType;
use lance_core::utils::parse::parse_env_int_or;
use lance_core::{Error, Result};

use crate::buffer::LanceBuffer;

/// Env var capping retained bytes in the variable-width decode pool (default `0`, disabled).
/// Set to `>= 1 MiB` to opt in; values in `1..MIN_VAR_POOL_BYTES` disable pooling with a warning.
const DECODE_BUFFER_POOL_BYTES_ENV: &str = "LANCE_DECODE_BUFFER_POOL_BYTES";

/// Minimum capacity eligible for pooling (1 MiB); smaller buffers use allocator thread caches.
const MIN_VAR_POOL_BYTES: usize = 1 << 20;

/// Default cap on retained bytes (`0`, disabled / explicit opt-in).
const DEFAULT_MAX_VAR_POOLED_BYTES: usize = 0;

#[derive(Default)]
struct VarBufPoolState {
    /// Idle buffers ordered LRU (front) to MRU (back).
    buffers: VecDeque<Vec<u8>>,
    /// Sum of `capacity()` across all buffers in `buffers`.
    idle_bytes: usize,
    /// Uncounted slack (`cap - len`) for checked-out and Arrow-owned pooled buffers.
    /// Invariant: `idle_bytes + in_flight_slack_bytes <= max_pooled_bytes`.
    in_flight_slack_bytes: usize,
}

impl VarBufPoolState {
    fn evict_idle_to(&mut self, max_idle: usize) -> Vec<Vec<u8>> {
        let mut evicted = Vec::new();
        while self.idle_bytes > max_idle {
            let Some(old) = self.buffers.pop_front() else {
                break;
            };
            self.idle_bytes -= old.capacity();
            evicted.push(old);
        }
        evicted
    }
}

struct VarBufPool {
    max_pooled_bytes: usize,
    state: Mutex<VarBufPoolState>,
}

impl VarBufPool {
    fn new(max_pooled_bytes: usize) -> Self {
        Self {
            max_pooled_bytes: if max_pooled_bytes >= MIN_VAR_POOL_BYTES {
                max_pooled_bytes
            } else {
                0
            },
            state: Mutex::default(),
        }
    }

    fn is_eligible(&self, bytes: usize) -> bool {
        (MIN_VAR_POOL_BYTES..=self.max_pooled_bytes).contains(&bytes)
    }

    fn drain_idle(&self) -> usize {
        if self.max_pooled_bytes == 0 {
            return 0;
        }
        let (drained, freed_bytes) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let freed_bytes = state.idle_bytes;
            state.idle_bytes = 0;
            (std::mem::take(&mut state.buffers), freed_bytes)
        };
        drop(drained); // Drop outside mutex so `munmap`/free finishes before retrying.
        freed_bytes
    }

    fn checkout(self: &Arc<Self>, min_cap: usize) -> Result<PooledVarBuf> {
        self.checkout_with_allocator(min_cap, |cap| {
            let mut buf = Vec::new();
            buf.try_reserve_exact(cap).map(|()| buf)
        })
    }

    fn checkout_with_allocator<E: std::fmt::Display>(
        self: &Arc<Self>,
        min_cap: usize,
        mut allocate: impl FnMut(usize) -> std::result::Result<Vec<u8>, E>,
    ) -> Result<PooledVarBuf> {
        let err_msg = |err: E| {
            Error::invalid_input(format!(
                "Cannot reserve {min_cap} decode buffer bytes: {err}"
            ))
        };
        if self.max_pooled_bytes == 0 {
            return Ok(PooledVarBuf {
                vec: Some(allocate(min_cap).map_err(err_msg)?),
                tracked_slack: 0,
                pool: None,
            });
        }
        if self.is_eligible(min_cap) {
            // Cap reuse slack at 2x requested capacity so small decodes never pin huge buffers.
            let max_cap = min_cap.saturating_mul(2);
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let best_idx = state
                .buffers
                .iter()
                .enumerate()
                .filter(|(_, b)| b.capacity() >= min_cap && b.capacity() <= max_cap)
                // Smallest fit first; break ties toward MRU at the back so LRU evicts cold ones.
                .min_by_key(|(idx, b)| (b.capacity(), Reverse(*idx)))
                .map(|(idx, _)| idx);
            if let Some(buf) = best_idx.and_then(|idx| state.buffers.remove(idx)) {
                let cap = buf.capacity();
                let slack = cap - min_cap;
                state.idle_bytes -= cap;
                state.in_flight_slack_bytes += slack;
                debug_assert!(
                    state.idle_bytes + state.in_flight_slack_bytes <= self.max_pooled_bytes
                );
                debug_assert!(buf.is_empty());
                return Ok(PooledVarBuf {
                    vec: Some(buf),
                    tracked_slack: slack,
                    pool: Some(Arc::clone(self)),
                });
            }
        }
        let buf = match allocate(min_cap) {
            Ok(buf) => buf,
            Err(first_err) => {
                if self.drain_idle() == 0 {
                    return Err(err_msg(first_err));
                }
                allocate(min_cap).map_err(err_msg)?
            }
        };
        Ok(PooledVarBuf {
            vec: Some(buf),
            tracked_slack: 0,
            pool: Some(Arc::clone(self)),
        })
    }

    fn release(&self, mut buf: Vec<u8>, slack: usize) {
        buf.clear();
        let cap = buf.capacity();
        let (evicted, rejected) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.in_flight_slack_bytes -= slack;
            let out = if self.is_eligible(cap)
                && let Some(total) = state.in_flight_slack_bytes.checked_add(cap)
                && total <= self.max_pooled_bytes
            {
                let evicted = state.evict_idle_to(self.max_pooled_bytes - total);
                state.buffers.push_back(buf);
                state.idle_bytes += cap;
                (evicted, None)
            } else {
                // Reject without evicting innocent idle buffers when remaining budget is too small.
                (Vec::new(), Some(buf))
            };
            debug_assert!(state.idle_bytes + state.in_flight_slack_bytes <= self.max_pooled_bytes);
            out
        };
        drop((rejected, evicted));
    }

    fn wrap_owned_vec(self: &Arc<Self>, vec: Vec<u8>, slack: usize) -> LanceBuffer {
        let (cap, len) = (vec.capacity(), vec.len());
        debug_assert!(self.is_eligible(cap) && cap.saturating_sub(len) == slack);
        let mut vec = ManuallyDrop::new(vec);
        let ptr = NonNull::new(vec.as_mut_ptr()).expect("Vec ptr is non-null");
        let owner = Arc::new(PooledVarVecOwner {
            ptr,
            cap,
            slack,
            pool: Arc::clone(self),
        });
        // SAFETY: `ptr` comes from `ManuallyDrop<Vec<u8>>`, is valid for `len <= cap` initialized
        // `u8` bytes, and `owner` keeps it alive and unmutated until the final Arrow drop.
        LanceBuffer::from(unsafe { Buffer::from_custom_allocation(ptr, len, owner) })
    }
}

/// RAII handle for a checked-out variable-width decode buffer; dropping before
/// [`Self::into_pooled_buffer`] (e.g. on error or unwind) restores tracked slack outside the lock.
pub(crate) struct PooledVarBuf {
    vec: Option<Vec<u8>>,
    tracked_slack: usize,
    pool: Option<Arc<VarBufPool>>,
}

impl PooledVarBuf {
    /// Converts into a [`LanceBuffer`] whose Arrow owner returns the allocation to the pool on
    /// drop (or a standard Arrow buffer if disabled, ineligible, or over budget).
    pub(crate) fn into_pooled_buffer(mut self) -> LanceBuffer {
        let vec = self.vec.take().expect("PooledVarBuf already taken");
        let tracked_slack = std::mem::take(&mut self.tracked_slack);
        // Zero-overhead fast path when pooling is disabled (`pool` is `None`).
        let Some(pool) = self.pool.take() else {
            debug_assert_eq!(tracked_slack, 0);
            return LanceBuffer::from(vec);
        };
        let cap = vec.capacity();
        let actual_slack = cap.saturating_sub(vec.len());
        let eligible = pool.is_eligible(cap);

        // Fast path: exact planned write needs no lock.
        if eligible && actual_slack == tracked_slack {
            return pool.wrap_owned_vec(vec, tracked_slack);
        }
        if !eligible && tracked_slack == 0 {
            return LanceBuffer::from(vec);
        }

        // Reconcile under-filled, over-filled, or grown buffers under lock; fall back to a
        // standard Arrow `Buffer::from_vec` if `actual_slack` cannot fit within budget.
        let (should_pool, evicted) = {
            let mut state = pool.state.lock().unwrap_or_else(|e| e.into_inner());
            state.in_flight_slack_bytes -= tracked_slack;
            let out = if eligible
                && let Some(new_in_flight) = state.in_flight_slack_bytes.checked_add(actual_slack)
                && new_in_flight <= pool.max_pooled_bytes
            {
                let evicted = state.evict_idle_to(pool.max_pooled_bytes - new_in_flight);
                state.in_flight_slack_bytes = new_in_flight;
                (true, evicted)
            } else {
                (false, Vec::new())
            };
            debug_assert!(state.idle_bytes + state.in_flight_slack_bytes <= pool.max_pooled_bytes);
            out
        };
        drop(evicted);
        if should_pool {
            pool.wrap_owned_vec(vec, actual_slack)
        } else {
            LanceBuffer::from(vec)
        }
    }
}

impl std::fmt::Debug for PooledVarBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PooledVarBuf(len={:?}, cap={:?}, slack={})",
            self.vec.as_ref().map(Vec::len),
            self.vec.as_ref().map(Vec::capacity),
            self.tracked_slack
        )
    }
}

impl Deref for PooledVarBuf {
    type Target = Vec<u8>;
    fn deref(&self) -> &Self::Target {
        self.vec.as_ref().expect("PooledVarBuf already taken")
    }
}

impl DerefMut for PooledVarBuf {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.vec.as_mut().expect("PooledVarBuf already taken")
    }
}

impl Drop for PooledVarBuf {
    fn drop(&mut self) {
        if self.tracked_slack > 0
            && let Some(pool) = &self.pool
        {
            let mut state = pool.state.lock().unwrap_or_else(|e| e.into_inner());
            state.in_flight_slack_bytes -= self.tracked_slack;
            debug_assert!(state.idle_bytes + state.in_flight_slack_bytes <= pool.max_pooled_bytes);
        }
    }
}

static VAR_BUF_POOL: LazyLock<Arc<VarBufPool>> = LazyLock::new(|| {
    let max_bytes = parse_env_int_or(
        DECODE_BUFFER_POOL_BYTES_ENV,
        DEFAULT_MAX_VAR_POOLED_BYTES,
        0,
    );
    if max_bytes > 0 && max_bytes < MIN_VAR_POOL_BYTES {
        log::warn!(
            "{DECODE_BUFFER_POOL_BYTES_ENV}={max_bytes} is below {MIN_VAR_POOL_BYTES} bytes, \
             so the decode buffer pool is disabled"
        );
    }
    Arc::new(VarBufPool::new(max_bytes))
});

struct PooledVarVecOwner {
    ptr: NonNull<u8>,
    cap: usize,
    slack: usize,
    pool: Arc<VarBufPool>,
}

// SAFETY: `PooledVarVecOwner` exclusively owns `(ptr, cap)` from a `Vec<u8>`; Arrow holds
// read-only access until `Drop` runs after the final `Arc` reference is released.
unsafe impl Send for PooledVarVecOwner {}
// SAFETY: Shared references never mutate the backing allocation.
unsafe impl Sync for PooledVarVecOwner {}

impl Drop for PooledVarVecOwner {
    fn drop(&mut self) {
        // SAFETY: `ptr`/`cap` came from `ManuallyDrop<Vec<u8>>`; `Arc` guarantees exclusive
        // ownership and `u8` has no drop glue, so reconstructing with `len = 0` is sound.
        let vec = unsafe { Vec::from_raw_parts(self.ptr.as_ptr(), 0, self.cap) };
        self.pool.release(vec, self.slack);
    }
}

/// Checks out a cleared [`PooledVarBuf`] with capacity `>= min_cap`, draining idle pooled buffers
/// and retrying once if `try_reserve_exact` fails.
pub(crate) fn checkout_var_buffer(min_cap: usize) -> Result<PooledVarBuf> {
    VAR_BUF_POOL.checkout(min_cap)
}

/// Reclaims all idle buffers from the variable-width decode pool outside its lock.
pub(crate) fn drain_var_buffer_pool() -> usize {
    VAR_BUF_POOL.drain_idle()
}

/// A buffer on loan from a pool. `release` is called exactly once when the last Arrow
/// reference to the buffer is dropped.
///
/// The fields are private: a buffer can only be created through [`OutputBuf::new`], whose
/// safety contract is the one described on [`DecodeOutputAllocator`].
pub struct OutputBuf {
    ptr: NonNull<u8>,
    release: Box<dyn FnOnce() + Send + Sync>,
}

impl OutputBuf {
    /// Wraps `ptr` and the `release` callback that gives it back to the pool.
    ///
    /// # Safety
    ///
    /// `ptr` must be aligned to at least 64 bytes and point to an allocation of at least the
    /// `len` that was passed to [`DecodeOutputAllocator::alloc`]. The allocation must stay
    /// valid, and must not be read or written through any other pointer, from now until
    /// `release` has been called, even if the allocator has been uninstalled or replaced in
    /// the meantime. `release` is called exactly once, after the last Arrow reference to the
    /// buffer is dropped, and is what gives the memory back.
    pub unsafe fn new(ptr: NonNull<u8>, release: Box<dyn FnOnce() + Send + Sync>) -> Self {
        Self { ptr, release }
    }
}

/// Supplies the contiguous destination buffer for a decoded batch.
///
/// # Safety
///
/// Lance copies page data into the returned buffer and then exposes it as an Arrow buffer,
/// so an implementation must uphold the contract of [`OutputBuf::new`] for every buffer it
/// returns from `alloc(len)`: the buffer is aligned to at least 64 bytes, spans at least
/// `len` bytes, is exclusively lance's until its `release` callback runs, and stays valid
/// until then. That holds through the final release, including after
/// [`set_decode_output_allocator`] has installed a different allocator or `None`; the
/// callback must therefore own, or keep alive, whatever it needs to free the memory.
pub unsafe trait DecodeOutputAllocator: Send + Sync {
    /// A buffer of at least `len` bytes, or `None` to fall back to the heap.
    fn alloc(&self, len: usize) -> Option<OutputBuf>;
}

static ALLOCATOR: RwLock<Option<Arc<dyn DecodeOutputAllocator>>> = RwLock::new(None);

/// Installs (or, with `None`, removes) the allocator used for decoded batch buffers.
///
/// No internal lock is held while an allocator runs or is dropped, so an allocator may call
/// this function from `alloc` or from its destructor.
pub fn set_decode_output_allocator(allocator: Option<Arc<dyn DecodeOutputAllocator>>) {
    let previous = std::mem::replace(
        &mut *ALLOCATOR.write().unwrap_or_else(|e| e.into_inner()),
        allocator,
    );
    // The write guard above is a temporary that is gone by now, so a destructor that calls
    // this function again does not deadlock.
    drop(previous);
}

/// Owner handed to Arrow: returns the buffer to its pool on drop.
struct PooledOwner {
    release: Mutex<Option<Box<dyn FnOnce() + Send + Sync>>>,
}

impl Drop for PooledOwner {
    fn drop(&mut self) {
        let release = self
            .release
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(release) = release {
            release();
        }
    }
}

/// Concatenates `arrays` into a buffer from the installed allocator, or returns `None` if no
/// allocator is installed, the type or nulls are unsupported, or the allocator declines.
pub(crate) fn try_pooled_concat(arrays: &[&dyn Array]) -> Option<ArrayRef> {
    // Small batches are not worth pooling.
    const MIN_BYTES: usize = 1 << 20;
    let DataType::FixedSizeList(child_field, dimension) = arrays.first()?.data_type() else {
        return None;
    };
    if child_field.data_type() != &DataType::Float32 || *dimension <= 0 {
        return None;
    }
    let allocator = ALLOCATOR
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()?;

    let mut lists = Vec::with_capacity(arrays.len());
    let mut rows = 0usize;
    for array in arrays {
        let list = array.as_fixed_size_list_opt()?;
        if list.null_count() != 0
            || list.values().null_count() != 0
            || list.value_length() != *dimension
        {
            return None;
        }
        list.values().as_primitive_opt::<Float32Type>()?;
        rows += list.len();
        lists.push(list);
    }
    let len_bytes = rows * (*dimension as usize) * std::mem::size_of::<f32>();
    if len_bytes < MIN_BYTES {
        return None;
    }
    let out = allocator.alloc(len_bytes)?;
    debug_assert_eq!(out.ptr.as_ptr() as usize % std::mem::align_of::<f32>(), 0);

    let mut offset = 0usize;
    for list in &lists {
        let values: &[f32] = list.values().as_primitive::<Float32Type>().values();
        // `values` is already restricted to this array's window.
        let n = list.len() * (*dimension as usize);
        // SAFETY: the destination holds `len_bytes` bytes, the sum of all `n * 4`, and the
        // source slice is a distinct allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr(),
                (out.ptr.as_ptr() as *mut f32).add(offset),
                n,
            );
        }
        offset += n;
    }

    let owner = Arc::new(PooledOwner {
        release: Mutex::new(Some(out.release)),
    });
    // SAFETY: `ptr` is valid for `len_bytes`, aligned for f32, and stays alive (and unaliased by
    // writers) until `owner` is dropped.
    let buffer = unsafe { Buffer::from_custom_allocation(out.ptr, len_bytes, owner) };
    let values = Float32Array::new(ScalarBuffer::from(buffer), None);
    Some(Arc::new(FixedSizeListArray::new(
        child_field.clone(),
        *dimension,
        Arc::new(values),
        None,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::LargeBinaryArray;

    use crate::constants::{
        COMPRESSION_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
    };
    use crate::testing::{TestCases, TestEncoding, check_round_trip_encoding_of_data};

    struct HeapAllocator {
        live: Arc<AtomicUsize>,
    }

    // SAFETY: the buffer is 4096-aligned, `len` bytes long, owned by the caller until `release`
    // runs, and `release` frees it with the layout it was allocated with.
    unsafe impl DecodeOutputAllocator for HeapAllocator {
        fn alloc(&self, len: usize) -> Option<OutputBuf> {
            let layout = std::alloc::Layout::from_size_align(len, 4096).unwrap();
            // SAFETY: non-zero size (callers pass at least 1 MiB).
            let ptr = NonNull::new(unsafe { std::alloc::alloc(layout) })?;
            self.live.fetch_add(1, Ordering::SeqCst);
            let live = self.live.clone();
            let addr = ptr.as_ptr() as usize;
            let release = Box::new(move || {
                // SAFETY: allocated above with the same layout.
                unsafe { std::alloc::dealloc(addr as *mut u8, layout) };
                live.fetch_sub(1, Ordering::SeqCst);
            });
            // SAFETY: see the impl; `ptr` stays valid until the release callback runs.
            Some(unsafe { OutputBuf::new(ptr, release) })
        }
    }

    // The allocator is process-global, so tests that install one must not overlap.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// Runs `f` on its own thread and reports whether it finished, so a deadlock fails the test
    /// instead of hanging it.
    fn finishes(f: impl FnOnce() + Send + 'static) -> bool {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            f();
            let _ = tx.send(());
        });
        rx.recv_timeout(std::time::Duration::from_secs(10)).is_ok()
    }

    /// Uninstalls itself from `alloc`, as a depleted pool might.
    struct DisablesItself;

    // SAFETY: never returns a buffer.
    unsafe impl DecodeOutputAllocator for DisablesItself {
        fn alloc(&self, _len: usize) -> Option<OutputBuf> {
            set_decode_output_allocator(None);
            None
        }
    }

    /// Uninstalls whatever is installed when it is dropped.
    struct UninstallsOnDrop;

    impl Drop for UninstallsOnDrop {
        fn drop(&mut self) {
            set_decode_output_allocator(None);
        }
    }

    // SAFETY: never returns a buffer.
    unsafe impl DecodeOutputAllocator for UninstallsOnDrop {
        fn alloc(&self, _len: usize) -> Option<OutputBuf> {
            None
        }
    }

    fn fsl(start: f32, rows: usize, dim: i32) -> ArrayRef {
        let values =
            Float32Array::from_iter_values((0..rows * dim as usize).map(|i| start + i as f32));
        Arc::new(FixedSizeListArray::new(
            Arc::new(arrow_schema::Field::new("item", DataType::Float32, false)),
            dim,
            Arc::new(values),
            None,
        ))
    }

    #[test]
    fn pooled_concat_matches_concat_and_releases() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let live = Arc::new(AtomicUsize::new(0));
        set_decode_output_allocator(Some(Arc::new(HeapAllocator { live: live.clone() })));
        let dim = 128;
        let a = fsl(0.0, 2000, dim);
        // A sliced array exercises the window handling.
        let b = fsl(1.0e6, 2500, dim).slice(100, 2000);
        let arrays = [a, b];
        let refs = arrays.iter().map(|a| a.as_ref()).collect::<Vec<_>>();
        let pooled = try_pooled_concat(&refs).expect("pooled");
        set_decode_output_allocator(None);

        let expected = arrow_select::concat::concat(&refs).unwrap();
        assert_eq!(pooled.as_ref(), expected.as_ref());
        assert_eq!(live.load(Ordering::SeqCst), 1);
        drop(pooled);
        assert_eq!(live.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn allocator_can_uninstall_itself_during_alloc() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        set_decode_output_allocator(Some(Arc::new(DisablesItself)));
        let arrays = [fsl(0.0, 2000, 128), fsl(1.0e6, 2000, 128)];
        assert!(finishes(move || {
            let refs = arrays.iter().map(|a| a.as_ref()).collect::<Vec<_>>();
            assert!(try_pooled_concat(&refs).is_none());
        }));
        let installed = ALLOCATOR
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_some();
        assert!(!installed, "the allocator should have removed itself");
    }

    #[test]
    fn replacing_an_allocator_drops_it_outside_the_lock() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        set_decode_output_allocator(Some(Arc::new(UninstallsOnDrop)));
        assert!(finishes(|| set_decode_output_allocator(None)));
    }

    #[test]
    fn declines_other_types() {
        let ints: ArrayRef = Arc::new(arrow_array::Int32Array::from(vec![1, 2, 3]));
        assert!(try_pooled_concat(&[ints.as_ref(), ints.as_ref()]).is_none());
    }

    const MIB: usize = MIN_VAR_POOL_BYTES;

    fn pool_stats(pool: &VarBufPool) -> (usize, usize) {
        let s = pool.state.lock().unwrap();
        (s.idle_bytes, s.in_flight_slack_bytes)
    }

    fn finish_buf(mut buf: PooledVarBuf, len: usize, fill: u8) -> Buffer {
        buf.resize(len, fill);
        buf.into_pooled_buffer().into_buffer()
    }

    fn seed_idle(pool: &Arc<VarBufPool>, bytes: usize) -> *const u8 {
        let buf = pool.checkout(bytes).unwrap();
        let ptr = buf.as_ptr();
        drop(finish_buf(buf, bytes, 0));
        ptr
    }

    fn fail_alloc(pool: &Arc<VarBufPool>, req: usize, errs: &[&str]) -> (usize, Error) {
        let mut attempts = 0;
        let err = pool
            .checkout_with_allocator(req, |_| -> std::result::Result<Vec<u8>, _> {
                let msg = errs[attempts.min(errs.len() - 1)];
                attempts += 1;
                Err(msg)
            })
            .unwrap_err();
        (attempts, err)
    }

    #[rstest::rstest]
    #[case::default_zero(DEFAULT_MAX_VAR_POOLED_BYTES)]
    #[case::below_min(MIN_VAR_POOL_BYTES - 1)]
    fn var_buf_pool_disabled_fast_path(#[case] cap: usize) {
        assert_eq!(DEFAULT_MAX_VAR_POOLED_BYTES, 0);
        let pool = Arc::new(VarBufPool::new(cap));
        assert_eq!((pool.max_pooled_bytes, pool.drain_idle()), (0, 0));

        let buf = finish_buf(pool.checkout(2 * MIB).unwrap(), 2 * MIB, 0x5A);
        assert_eq!(buf.as_slice()[0], 0x5A);
        assert!(buf.into_mutable().is_ok());
        assert_eq!(pool_stats(&pool), (0, 0));

        let (attempts, err) = fail_alloc(&pool, 2 * MIB, &["oom"]);
        assert_eq!(attempts, 1);
        assert!(matches!(err, Error::InvalidInput { .. }));
    }

    #[test]
    fn var_buf_pool_reuse_slack_cap_mru_lru_and_slice_lifetime() {
        let pool = Arc::new(VarBufPool::new(4 * MIB));
        seed_idle(&pool, 4096);
        assert_eq!(pool_stats(&pool), (0, 0));

        // Allocation returns only after final Arrow slice drops; oversized never evicts.
        let big = pool.checkout(3 * MIB).unwrap();
        let (ptr_big, cap_big) = (big.as_ptr(), big.capacity());
        let arrow_buf = finish_buf(big, 3 * MIB, 0xAB);
        let slice = arrow_buf.slice_with_length(1024, 4096);
        drop(arrow_buf);
        assert_eq!((pool_stats(&pool), slice.as_slice()[0]), ((0, 0), 0xAB));
        drop(slice);
        seed_idle(&pool, 5 * MIB);
        assert_eq!(pool_stats(&pool), (cap_big, 0));

        // 2x slack cap: 3 MiB misses 1 MiB, hits 2 MiB; exact 2x (2 MiB -> 1 MiB) hits.
        assert_ne!(pool.checkout(MIB).unwrap().as_ptr(), ptr_big);
        let reused = pool.checkout(2 * MIB).unwrap();
        assert!(reused.is_empty() && reused.as_ptr() == ptr_big);
        assert_eq!(pool_stats(&pool), (0, MIB));
        drop(reused);
        let p2x = seed_idle(&pool, 2 * MIB);
        let hit2x = pool.checkout(MIB).unwrap();
        assert_eq!((hit2x.as_ptr(), pool_stats(&pool)), (p2x, (0, MIB)));
        drop(hit2x);

        // MRU tie-break, LRU eviction, and best-fit beating recency.
        let lru = Arc::new(VarBufPool::new(6 * MIB));
        let [b0, b1, b2, b3] = std::array::from_fn(|_| lru.checkout(2 * MIB).unwrap());
        let [p0, p1, p2, p3] = [b0.as_ptr(), b1.as_ptr(), b2.as_ptr(), b3.as_ptr()];
        for b in [b0, b1, b2] {
            drop(finish_buf(b, 2 * MIB, 0));
        }
        for _ in 0..2 {
            let hit = lru.checkout(2 * MIB).unwrap();
            assert_eq!(hit.as_ptr(), p2);
            drop(finish_buf(hit, 2 * MIB, 0));
        }
        drop(finish_buf(b3, 2 * MIB, 0));
        {
            let s = lru.state.lock().unwrap();
            let ptrs: Vec<_> = s.buffers.iter().map(Vec::as_ptr).collect();
            assert_eq!(ptrs, vec![p1, p2, p3]);
            assert_ne!(p0, p1);
        }
        let p_big = seed_idle(&lru, 3 * MIB); // evicts p1 & p2, leaving [p3 (2 MiB), p_big (3 MiB)]
        let fit = lru.checkout(2 * MIB).unwrap();
        assert!(fit.as_ptr() == p3 && fit.as_ptr() != p_big);
    }

    #[test]
    fn var_buf_pool_bounds_repeated_in_flight_slack_and_preserves_innocent_idle() {
        let cap = 8 * MIB;
        let pool = Arc::new(VarBufPool::new(cap));
        let mut held: Vec<(Buffer, usize)> = Vec::new();
        let assert_budget = |held: &[(Buffer, usize)]| {
            let (idle, slack) = pool_stats(&pool);
            let uncounted: usize = held.iter().map(|(b, c)| c - b.capacity()).sum();
            assert!(slack == uncounted && idle + slack <= cap);
        };

        for i in 0..6u8 {
            seed_idle(&pool, 8 * MIB);
            assert_budget(&held);
            let half = pool.checkout(4 * MIB).unwrap();
            let actual_cap = half.capacity();
            held.push((finish_buf(half, 4 * MIB, i), actual_cap));
            assert_budget(&held);
        }

        // With 4 MiB slack held, 2 MiB pools and a 6 MiB release is rejected without evicting it.
        let small_ptr = seed_idle(&pool, 2 * MIB);
        seed_idle(&pool, 6 * MIB);
        {
            let s = pool.state.lock().unwrap();
            assert_eq!((s.idle_bytes, s.buffers.len()), (2 * MIB, 1));
            assert_eq!(s.buffers[0].as_ptr(), small_ptr);
        }
        assert_budget(&held);

        drop(held);
        let (idle, slack) = pool_stats(&pool);
        assert!(slack == 0 && idle <= cap);
    }

    #[test]
    fn var_buf_pool_raii_drop_and_slack_reconciliation() {
        let pool = Arc::new(VarBufPool::new(6 * MIB));
        let is_std = |b: Buffer| b.into_mutable().is_ok();

        // Error drop and panic unwind both restore tracked slack.
        seed_idle(&pool, 4 * MIB);
        {
            let _buf = pool.checkout(2 * MIB).unwrap();
            assert_eq!(pool_stats(&pool), (0, 2 * MIB));
        }
        assert_eq!(pool_stats(&pool), (0, 0));

        seed_idle(&pool, 4 * MIB);
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _buf = pool.checkout(2 * MIB).unwrap();
            assert_eq!(pool_stats(&pool), (0, 2 * MIB));
            panic!("unwind");
        }));
        assert!(unwind.is_err() && pool_stats(&pool) == (0, 0));

        // Under-filled misses reconcile slack, evict idle when needed, and fall back over cap.
        seed_idle(&pool, 4 * MIB);
        let held: Vec<_> = (0..3u8)
            .map(|i| finish_buf(pool.checkout(MIB + MIB / 2).unwrap(), MIB / 2, i))
            .collect();
        assert_eq!(pool_stats(&pool), (0, 3 * MIB)); // 3rd under-fill evicted 4 MiB idle buffer
        assert!(is_std(finish_buf(
            pool.checkout(5 * MIB).unwrap(),
            MIB,
            0x44
        )));
        assert_eq!(pool_stats(&pool), (0, 3 * MIB));
        drop(held);

        // Interleaved slack-bearing under-fill past budget falls back and restores tracked slack.
        seed_idle(&pool, 4 * MIB);
        let slack_under = pool.checkout(2 * MIB).unwrap();
        let other = finish_buf(pool.checkout(4 * MIB).unwrap(), MIB, 0x55);
        assert!(is_std(finish_buf(slack_under, MIB / 2, 0x66)));
        assert_eq!(pool_stats(&pool).1, 3 * MIB);
        drop(other);

        // Over-filled within cap reconciles slack down; growing past max_pooled_bytes falls back.
        seed_idle(&pool, 4 * MIB);
        let overfilled = finish_buf(pool.checkout(2 * MIB).unwrap(), 3 * MIB, 0x77);
        assert_eq!(pool_stats(&pool).1, MIB);
        drop(overfilled);
        assert!(is_std(finish_buf(
            pool.checkout(2 * MIB).unwrap(),
            7 * MIB,
            0x88
        )));
        assert_eq!(pool_stats(&pool).1, 0);
    }

    #[test]
    fn var_buf_pool_drain_idle_retries_on_reservation_failure() {
        let pool = Arc::new(VarBufPool::new(8 * MIB));
        seed_idle(&pool, 2 * MIB);
        let in_flight = pool.checkout(MIB).unwrap();
        seed_idle(&pool, 4 * MIB);
        assert_eq!(pool_stats(&pool), (4 * MIB, MIB));

        // Allocation failure drains idle (preserving in_flight_slack) and retries once.
        let mut attempts = 0;
        let retried = pool
            .checkout_with_allocator(5 * MIB, |cap| {
                attempts += 1;
                if attempts == 1 {
                    return Err("oom");
                }
                assert_eq!(pool_stats(&pool), (0, MIB));
                let mut buf = Vec::new();
                buf.try_reserve_exact(cap).map(|()| buf).map_err(|_| "oom")
            })
            .expect("retry after drain should succeed");
        assert_eq!((attempts, pool_stats(&pool)), (2, (0, MIB)));
        assert!(retried.capacity() >= 5 * MIB);

        // Empty pool does not retry; real `usize::MAX` and permanent failure drain & preserve slack.
        let (empty_attempts, err) = fail_alloc(&pool, 5 * MIB, &["oom"]);
        assert!(empty_attempts == 1 && matches!(err, Error::InvalidInput { .. }));

        seed_idle(&pool, 2 * MIB);
        let err = pool.checkout(usize::MAX).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("Cannot reserve")
        );
        assert_eq!(pool_stats(&pool), (0, MIB));

        seed_idle(&pool, 2 * MIB);
        let (perm_attempts, err) = fail_alloc(&pool, 3 * MIB, &["first", "retry OOM"]);
        assert_eq!((perm_attempts, pool_stats(&pool)), (2, (0, MIB)));
        assert!(err.to_string().contains("retry OOM"));

        drop((retried, in_flight));
        assert_eq!(pool_stats(&pool), (0, 0));
    }

    #[test]
    fn var_buf_pool_concurrent_acquire_and_drop() {
        let cap = 4 * MIB;
        let pool = Arc::new(VarBufPool::new(cap));
        let handles: Vec<_> = (0u8..4)
            .map(|tid| {
                let pool = Arc::clone(&pool);
                std::thread::spawn(move || {
                    for iter in 0u8..15 {
                        let req = if iter % 2 == 0 { 2 * MIB } else { MIB };
                        let buf = pool.checkout(req).unwrap();
                        assert!(buf.is_empty());
                        let m = tid.wrapping_mul(31).wrapping_add(iter);
                        let out = finish_buf(buf, req, m);
                        assert_eq!((out.as_slice()[0], out.as_slice()[req - 1]), (m, m));
                    }
                })
            })
            .collect();
        handles.into_iter().for_each(|h| h.join().unwrap());
        let (idle, slack) = pool_stats(&pool);
        assert!(slack == 0 && idle <= cap);
    }

    #[tokio::test]
    async fn var_buf_pool_decode_integration() {
        let rows: Vec<Vec<u8>> = (0..16u8)
            .map(|i| {
                let mut v = vec![i; 96 * 1024];
                v[0] = i.wrapping_add(1);
                v
            })
            .collect();
        let arr: ArrayRef = Arc::new(LargeBinaryArray::from_iter_values(
            rows.iter().map(Vec::as_slice),
        ));
        let codecs: &[&str] = if cfg!(feature = "zstd") {
            &["none", "zstd"]
        } else {
            &["none"]
        };
        for compression in codecs {
            let meta = HashMap::from([
                (
                    STRUCTURAL_ENCODING_META_KEY.into(),
                    STRUCTURAL_ENCODING_FULLZIP.into(),
                ),
                (COMPRESSION_META_KEY.into(), (*compression).into()),
            ]);
            for (page_size, multi) in [(512 * 1024, true), (4 * 1024 * 1024, false)] {
                let cases = TestCases::default()
                    .with_encoding(TestEncoding::StructuralU32)
                    .with_page_sizes(vec![page_size])
                    .with_max_page_size(page_size)
                    .with_verify_column_pages(Arc::new(move |cols| {
                        let n = cols[0].page_infos.len();
                        assert!(if multi { n > 1 } else { n == 1 }, "got {n} pages");
                    }))
                    .with_batch_size(16)
                    .with_range(0..16)
                    .with_range(2..14)
                    .with_indices(vec![0, 5, 11, 15])
                    .with_slicing_modes([false]);
                check_round_trip_encoding_of_data(vec![arr.clone()], &cases, meta.clone()).await;
            }
        }
    }
}
