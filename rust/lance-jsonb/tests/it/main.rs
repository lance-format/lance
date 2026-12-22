// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

mod compat;
mod functions;
mod jsonpath_parser;
mod parser;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    /// The largest single allocation requested on this thread since it was
    /// last reset. Per thread, so tests running in parallel do not disturb
    /// each other's readings.
    static LARGEST_ALLOC: Cell<usize> = const { Cell::new(0) };
}

/// The system allocator, noting the size of every request on the calling
/// thread.
struct CountingAllocator;

fn record(size: usize) {
    // A thread's locals are gone while it is being destroyed, which is also
    // when its last buffers are freed.
    let _ = LARGEST_ALLOC.try_with(|largest| largest.set(largest.get().max(size)));
}

// SAFETY: every method forwards to the system allocator with the arguments
// it was given, which meets this trait's contract.
unsafe impl GlobalAlloc for CountingAllocator {
    // SAFETY: the caller upholds the allocation contract for `layout`.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: forwarding the same layout to the system allocator.
        unsafe { System.alloc(layout) }
    }

    // SAFETY: the caller upholds the deallocation contract for `ptr` and `layout`.
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` was allocated by the system allocator with `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    // SAFETY: the caller upholds the reallocation contract for `ptr` and `layout`.
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        // SAFETY: forwarding the same arguments to the system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    // SAFETY: the caller upholds the allocation contract for `layout`.
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: forwarding the same layout to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// The largest single allocation requested on the current thread since the
/// last call to this function.
fn largest_allocation() -> usize {
    LARGEST_ALLOC.with(|largest| largest.replace(0))
}
