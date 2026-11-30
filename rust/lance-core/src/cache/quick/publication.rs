// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cell::RefCell;
use std::future::{Future, poll_fn};
use std::sync::Arc;
use std::task::{Context, Wake, Waker};
use std::time::Duration;

use super::{
    InternalCacheKey, QuickEntry,
    shared::{LoadGuard, Store},
};

thread_local! {
    static PENDING: RefCell<Option<Vec<Arc<AfterPublish>>>> = const { RefCell::new(None) };
}

// Quick 0.6.24 calls user wakers synchronously from its placeholder insertion.
// Defer notifications on the publishing thread until it releases cache locks.
struct AfterPublish(Waker);

impl Wake for AfterPublish {
    fn wake(self: Arc<Self>) {
        let immediate = PENDING.with_borrow_mut(|pending| {
            if let Some(pending) = pending {
                pending.push(self);
                None
            } else {
                Some(self)
            }
        });
        if let Some(waker) = immediate {
            waker.0.wake_by_ref();
        }
    }
}

pub(super) struct WakeBatch(bool);

impl WakeBatch {
    pub(super) fn begin() -> Self {
        Self(PENDING.with_borrow_mut(|pending| {
            if pending.is_some() {
                return false;
            }
            *pending = Some(Vec::new());
            true
        }))
    }
}

impl Drop for WakeBatch {
    fn drop(&mut self) {
        if self.0 {
            let pending = PENDING.with_borrow_mut(Option::take).unwrap();
            for waker in pending {
                waker.0.wake_by_ref();
            }
        }
    }
}

pub(super) async fn join<'a>(
    store: &'a Store,
    key: &InternalCacheKey,
) -> Result<QuickEntry, LoadGuard<'a>> {
    use quick_cache::sync::GuardResult;
    match store.get_value_or_guard(key, Some(Duration::ZERO)) {
        GuardResult::Value(value) => return Ok(value),
        GuardResult::Guard(guard) => return Err(guard),
        GuardResult::Timeout => {}
    }

    // Only contended loads register a waker. The first caller and hits need
    // neither a waker allocation nor an additional placeholder directory.
    let mut registration = std::pin::pin!(store.get_value_or_guard_async(key));
    poll_fn(|cx| {
        let wake = Waker::from(Arc::new(AfterPublish(cx.waker().clone())));
        registration.as_mut().poll(&mut Context::from_waker(&wake))
    })
    .await
}
