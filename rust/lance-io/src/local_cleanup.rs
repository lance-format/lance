// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Retry deletion of resource-owned local files independently of async runtimes.

use std::{
    cmp::Ordering,
    collections::BinaryHeap,
    io,
    path::Path,
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

use lance_core::Result;

/// A file owned exclusively by the caller through cleanup. The implementation
/// retains its cleanup allowance and reclaims it when deletion succeeds.
#[doc(hidden)]
pub trait LocalArtifact: Send {
    fn path(&self) -> &Path;

    fn unlink(&self) -> io::Result<()> {
        remove_owned_file(self.path())
    }

    fn cleanup_failed(&self, error: &io::Error);
    fn reclaimed(self: Box<Self>);
}

const INITIAL_DELAY: Duration = Duration::from_millis(25);
const MAX_DELAY: Duration = Duration::from_secs(1);

struct Retry {
    at: Instant,
    delay: Duration,
    artifact: Box<dyn LocalArtifact>,
}

impl PartialEq for Retry {
    fn eq(&self, other: &Self) -> bool {
        self.at == other.at
    }
}

impl Eq for Retry {}

impl PartialOrd for Retry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Retry {
    fn cmp(&self, other: &Self) -> Ordering {
        other.at.cmp(&self.at)
    }
}

/// Process-wide retry queue. Initialize it before creating any file whose
/// reservation must survive failed deletion.
#[doc(hidden)]
pub struct LocalCleanupWorker {
    retries: Mutex<BinaryHeap<Retry>>,
    wake: Condvar,
}

impl LocalCleanupWorker {
    pub fn get() -> Result<Arc<Self>> {
        static WORKER: Mutex<Option<Arc<LocalCleanupWorker>>> = Mutex::new(None);
        let mut slot = WORKER.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(worker) = slot.as_ref() {
            return Ok(worker.clone());
        }
        let worker = Arc::new(Self {
            retries: Mutex::new(BinaryHeap::new()),
            wake: Condvar::new(),
        });
        let background = worker.clone();
        std::thread::Builder::new()
            .name("lance-local-cleanup".into())
            .spawn(move || background.run())?;
        *slot = Some(worker.clone());
        Ok(worker)
    }

    /// Enqueue an artifact after its initial unlink failed. The worker takes
    /// ownership until unlink succeeds or the path is already absent.
    pub fn retry(&self, artifact: Box<dyn LocalArtifact>) {
        self.enqueue(Retry {
            at: Instant::now() + INITIAL_DELAY,
            delay: INITIAL_DELAY,
            artifact,
        });
    }

    fn enqueue(&self, retry: Retry) {
        self.retries
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .push(retry);
        self.wake.notify_one();
    }

    fn run(&self) {
        loop {
            let mut retry = self.next();
            match retry.artifact.unlink() {
                Ok(()) => retry.artifact.reclaimed(),
                Err(error) => {
                    retry.artifact.cleanup_failed(&error);
                    retry.delay = (retry.delay * 2).min(MAX_DELAY);
                    retry.at = Instant::now() + retry.delay;
                    self.enqueue(retry);
                }
            }
        }
    }

    fn next(&self) -> Retry {
        let mut retries = self
            .retries
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        loop {
            let Some(retry) = retries.peek() else {
                retries = self
                    .wake
                    .wait(retries)
                    .unwrap_or_else(|error| error.into_inner());
                continue;
            };
            let remaining = retry.at.saturating_duration_since(Instant::now());
            if remaining.is_zero()
                && let Some(ready) = retries.pop()
            {
                return ready;
            }
            (retries, _) = self
                .wake
                .wait_timeout(retries, remaining)
                .unwrap_or_else(|error| error.into_inner());
        }
    }
}

/// Treat an already-removed file as successful cleanup.
#[doc(hidden)]
pub fn remove_owned_file(path: &Path) -> io::Result<()> {
    match std::fs::remove_file(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}
