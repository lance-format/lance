// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Experimental, unstable cross-crate resource API.
//!
//! Completion tracking for dispatched resource-owned work.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use tokio::sync::Notify;

use crate::{Error, Result};

/// One operation's actual CPU/I/O tasks, independently of their public awaits.
///
/// Keep task guards in async completion drivers or I/O workers. Releasing
/// the last guard can wake async waiters.
///
/// ```
/// # use std::sync::Arc;
/// # use lance_core::utils::tasks::ResourceTaskGroup;
/// let tasks = Arc::new(ResourceTaskGroup::default());
/// let running = tasks.start("encoding")?;
/// assert_eq!(tasks.active(), 1);
/// drop(running);
/// assert_eq!(tasks.active(), 0);
/// # Ok::<(), lance_core::Error>(())
/// ```
#[derive(Debug, Default)]
#[doc(hidden)]
pub struct ResourceTaskGroup {
    active: AtomicUsize,
    completed: Notify,
}

impl ResourceTaskGroup {
    /// Register a task before dispatching it.
    #[doc(hidden)]
    pub fn start(self: &Arc<Self>, stage: &str) -> Result<ResourceTask> {
        self.active
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |active| {
                active.checked_add(1)
            })
            .map_err(|_| Error::internal(format!("resource task count overflow: stage={stage}")))?;
        Ok(ResourceTask {
            group: self.clone(),
        })
    }

    /// Number of dispatched tasks whose actual completion is still pending.
    #[doc(hidden)]
    pub fn active(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    /// Await actual completion of dispatched tasks after dropping the pipeline
    /// futures. Ordinary model and data ownership can outlive those tasks.
    #[doc(hidden)]
    pub async fn wait(&self) {
        loop {
            let completed = self.completed.notified();
            tokio::pin!(completed);
            completed.as_mut().enable();
            if self.active() == 0 {
                return;
            }
            completed.await;
        }
    }
}

/// Completion ownership for one task. Drop only after its actual work stops.
#[doc(hidden)]
pub struct ResourceTask {
    group: Arc<ResourceTaskGroup>,
}

impl Drop for ResourceTask {
    fn drop(&mut self) {
        let previous = self.group.active.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(previous != 0, "resource task count underflow");
        if previous == 1 {
            self.group.completed.notify_waiters();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn resource_tasks_wait_for_the_last_guard() {
        let tasks = Arc::new(ResourceTaskGroup::default());
        let first = tasks.start("first").unwrap();
        let second = tasks.start("second").unwrap();
        assert_eq!(tasks.active(), 2);
        let wait = tasks.wait();
        tokio::pin!(wait);
        assert!(futures::poll!(&mut wait).is_pending());
        drop(first);
        assert_eq!(tasks.active(), 1);
        assert!(futures::poll!(&mut wait).is_pending());
        drop(second);
        assert!(futures::poll!(&mut wait).is_ready());
        assert_eq!(tasks.active(), 0);
    }
}
