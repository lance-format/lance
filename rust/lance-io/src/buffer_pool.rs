// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Pluggable allocator for the large aligned buffers
//! used by `O_DIRECT` reads (see `direct.rs`). A host (e.g. lance-cuvs) can
//! register a fixed pool (for instance of pinned memory) so these ~32 MiB page
//! buffers do not go through the global allocator.

use std::ptr::NonNull;
use std::sync::{Arc, RwLock};

/// A buffer on loan from a pool. `release` is called exactly once when the
/// buffer is dropped.
///
/// The fields are private: a buffer can only be created through [`PoolBuf::new`], whose
/// safety contract is the one described on [`DirectBufAllocator`].
pub struct PoolBuf {
    pub(crate) ptr: NonNull<u8>,
    /// Size of the block behind `ptr`, when the pool reported it.
    pub(crate) capacity: Option<usize>,
    pub(crate) release: Box<dyn FnOnce() + Send + Sync>,
}

impl PoolBuf {
    /// Wraps `ptr` and the `release` callback that gives it back to the pool, without saying
    /// how large the block behind `ptr` is.
    ///
    /// The pool contract only promises at least `len` bytes, so Lance cannot tell how much
    /// memory a slice of the buffer keeps alive and always copies results out of it instead of
    /// reusing it. Use [`PoolBuf::with_capacity`] to allow reuse.
    ///
    /// # Safety
    ///
    /// `ptr` must be aligned to 4096 bytes and point to an allocation of at least the `len`
    /// that was passed to [`DirectBufAllocator::alloc`]. The allocation must stay valid, and
    /// must not be read or written through any other pointer, from now until `release` has
    /// been called, even if the allocator has been uninstalled or replaced in the meantime.
    /// `release` is called exactly once, after the last use of the buffer, and is what gives
    /// the memory back.
    pub unsafe fn new(ptr: NonNull<u8>, release: Box<dyn FnOnce() + Send + Sync>) -> Self {
        Self {
            ptr,
            capacity: None,
            release,
        }
    }

    /// Like [`PoolBuf::new`], and also reports `capacity`, the size of the block the loan
    /// holds from the pool, which may be larger than the requested `len` (for example because
    /// of alignment padding).
    ///
    /// Lance uses it to decide whether a result that keeps a slice of the buffer alive would
    /// pin much more memory than it uses, and reuses the buffer instead of copying only when
    /// it would not. Report the whole block: a pool that reports less than it holds makes
    /// Lance keep pool memory alive longer than it accounts for.
    ///
    /// # Safety
    ///
    /// As for [`PoolBuf::new`], and the allocation must be at least `capacity` bytes, with
    /// `capacity` at least the requested `len`.
    pub unsafe fn with_capacity(
        ptr: NonNull<u8>,
        capacity: usize,
        release: Box<dyn FnOnce() + Send + Sync>,
    ) -> Self {
        Self {
            ptr,
            capacity: Some(capacity),
            release,
        }
    }
}

/// Supplies the large, aligned buffers used by `O_DIRECT` reads.
///
/// # Safety
///
/// Lance reads file data straight into the returned buffers and hands them on as `Bytes`, so
/// an implementation must uphold the contract of [`PoolBuf::new`] for every buffer it returns
/// from `alloc(len)`: the buffer is 4096-aligned, spans at least `len` bytes (and the `capacity` it reports, if any), is exclusively
/// lance's until its `release` callback runs, and stays valid until then. That holds through
/// the final release, including after [`set_direct_buf_allocator`] has installed a different
/// allocator or `None`; the callback must therefore own, or keep alive, whatever it needs to
/// free the memory.
pub unsafe trait DirectBufAllocator: Send + Sync {
    /// A 4096-aligned buffer of at least `len` bytes, or `None` to fall back
    /// to the heap.
    fn alloc(&self, len: usize) -> Option<PoolBuf>;
}

static ALLOCATOR: RwLock<Option<Arc<dyn DirectBufAllocator>>> = RwLock::new(None);

/// Installs (or, with `None`, removes) the allocator used for large direct reads.
///
/// No internal lock is held while an allocator runs or is dropped, so an allocator may call
/// this function from `alloc` (for example to disable itself once its pool is depleted) or
/// from its destructor.
pub fn set_direct_buf_allocator(allocator: Option<Arc<dyn DirectBufAllocator>>) {
    let previous = std::mem::replace(
        &mut *ALLOCATOR.write().unwrap_or_else(|e| e.into_inner()),
        allocator,
    );
    // The write guard above is a temporary that is gone by now, so a destructor that calls
    // this function again does not deadlock.
    drop(previous);
}

pub(crate) fn try_alloc(len: usize) -> Option<PoolBuf> {
    // Small reads (metadata, footers) stay on the heap.
    if len < (1 << 20) {
        return None;
    }
    // Clone the `Arc` and release the lock before calling the allocator, which may itself call
    // `set_direct_buf_allocator`.
    let allocator = ALLOCATOR
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()?;
    allocator.alloc(len)
}

/// Serializes tests that install or inspect the process-global allocator.
#[cfg(test)]
pub(crate) static TEST_ALLOCATOR_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    /// Runs `f` on its own thread and reports whether it finished, so a deadlock fails the test
    /// instead of hanging it.
    fn finishes(f: impl FnOnce() + Send + 'static) -> bool {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            f();
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(10)).is_ok()
    }

    /// Uninstalls itself from `alloc`, as a depleted pool might.
    struct DisablesItself;

    // SAFETY: never returns a buffer.
    unsafe impl DirectBufAllocator for DisablesItself {
        fn alloc(&self, _len: usize) -> Option<PoolBuf> {
            set_direct_buf_allocator(None);
            None
        }
    }

    /// Uninstalls whatever is installed when it is dropped.
    struct UninstallsOnDrop;

    impl Drop for UninstallsOnDrop {
        fn drop(&mut self) {
            set_direct_buf_allocator(None);
        }
    }

    // SAFETY: never returns a buffer.
    unsafe impl DirectBufAllocator for UninstallsOnDrop {
        fn alloc(&self, _len: usize) -> Option<PoolBuf> {
            None
        }
    }

    #[test]
    fn allocator_can_uninstall_itself_during_alloc() {
        let _serial = TEST_ALLOCATOR_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        set_direct_buf_allocator(Some(Arc::new(DisablesItself)));
        assert!(finishes(|| assert!(try_alloc(2 << 20).is_none())));
        let installed = ALLOCATOR
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_some();
        assert!(!installed, "the allocator should have removed itself");
    }

    #[test]
    fn replacing_an_allocator_drops_it_outside_the_lock() {
        let _serial = TEST_ALLOCATOR_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        set_direct_buf_allocator(Some(Arc::new(UninstallsOnDrop)));
        assert!(finishes(|| set_direct_buf_allocator(None)));
    }
}
