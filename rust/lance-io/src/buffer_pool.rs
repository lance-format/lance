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
    pub(crate) release: Box<dyn FnOnce() + Send + Sync>,
}

impl PoolBuf {
    /// Wraps `ptr` and the `release` callback that gives it back to the pool.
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
        Self { ptr, release }
    }
}

/// Supplies the large, aligned buffers used by `O_DIRECT` reads.
///
/// # Safety
///
/// Lance reads file data straight into the returned buffers and hands them on as `Bytes`, so
/// an implementation must uphold the contract of [`PoolBuf::new`] for every buffer it returns
/// from `alloc(len)`: the buffer is 4096-aligned, spans at least `len` bytes, is exclusively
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
pub fn set_direct_buf_allocator(allocator: Option<Arc<dyn DirectBufAllocator>>) {
    *ALLOCATOR.write().unwrap_or_else(|e| e.into_inner()) = allocator;
}

pub(crate) fn try_alloc(len: usize) -> Option<PoolBuf> {
    // Small reads (metadata, footers) stay on the heap.
    if len < (1 << 20) {
        return None;
    }
    let guard = ALLOCATOR.read().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().and_then(|a| a.alloc(len))
}
