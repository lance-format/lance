// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A rewritten method must allocate exactly as often per call as under `async_trait`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

thread_local! { static ALLOCS: Cell<usize> = const { Cell::new(0) }; }

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[async_trait::async_trait]
trait Shapes {
    async fn plain(&self, value: u32) -> u32;
    async fn wrapped(&self, value: u32) -> u32;
    async fn borrowed(&self) -> &u32;
    async fn instrumented(&self, value: u32) -> u32;
}

struct Original(u32);
struct Rewritten(u32);

#[async_trait::async_trait]
impl Shapes for Original {
    async fn plain(&self, value: u32) -> u32 {
        value + self.0
    }
    #[inline]
    async fn wrapped(&self, value: u32) -> u32 {
        value + self.0
    }
    async fn borrowed(&self) -> &u32 {
        &self.0
    }
    #[tracing::instrument(skip_all)]
    async fn instrumented(&self, value: u32) -> u32 {
        value + self.0
    }
}

#[lance_derive::async_trait]
impl Shapes for Rewritten {
    async fn plain(&self, value: u32) -> u32 {
        value + self.0
    }
    #[inline]
    async fn wrapped(&self, value: u32) -> u32 {
        value + self.0
    }
    async fn borrowed(&self) -> &u32 {
        &self.0
    }
    #[tracing::instrument(skip_all)]
    async fn instrumented(&self, value: u32) -> u32 {
        value + self.0
    }
}

fn allocations<'a, T>(
    call: impl FnOnce() -> Pin<Box<dyn Future<Output = T> + Send + 'a>>,
) -> usize {
    ALLOCS.with(|n| n.set(0));
    let mut future = call();
    assert!(matches!(
        future
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop())),
        Poll::Ready(_)
    ));
    drop(future);
    ALLOCS.with(Cell::get)
}

#[test]
fn each_shape_allocates_once_per_call() {
    let (original, rewritten): (&dyn Shapes, &dyn Shapes) = (&Original(1), &Rewritten(1));
    assert_eq!(allocations(|| original.plain(1)), 1);
    assert_eq!(allocations(|| rewritten.plain(1)), 1);
    assert_eq!(allocations(|| original.wrapped(1)), 1);
    assert_eq!(allocations(|| rewritten.wrapped(1)), 1);
    assert_eq!(allocations(|| original.borrowed()), 1);
    assert_eq!(allocations(|| rewritten.borrowed()), 1);
    assert_eq!(allocations(|| original.instrumented(1)), 1);
    assert_eq!(allocations(|| rewritten.instrumented(1)), 1);
}
