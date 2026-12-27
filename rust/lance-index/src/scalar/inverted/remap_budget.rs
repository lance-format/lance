// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Provenance for FTS memory refusals that may be retried inside remap.

use std::future::Future;
use std::sync::Arc;

use lance_core::{Error, Result};
use tokio::sync::{OwnedRwLockReadGuard, RwLock};

tokio::task_local! {
    /// Whether remap dictionary opening is on its serialized attempt.
    pub(super) static ACTIVE: bool;
}

tokio::task_local! {
    static DICTIONARY_WORK: Arc<RwLock<()>>;
}

pub(super) async fn dictionary_work() -> Option<OwnedRwLockReadGuard<()>> {
    let work = DICTIONARY_WORK.try_with(Arc::clone).ok()?;
    Some(work.read_owned().await)
}

pub(super) async fn open<T, F, Fut>(mut open: F, serial: bool) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    let work = Arc::new(RwLock::new(()));
    let result = DICTIONARY_WORK
        .scope(work.clone(), ACTIVE.scope(serial, open()))
        .await;
    match result {
        Err(err) if !serial && is_refusal(&err) => {
            // Dropped partition futures let started dictionary reads finish in
            // the background. They still own reservations from this attempt.
            // Drain them before giving a new attempt a fresh budget.
            drop(work.write().await);
            DICTIONARY_WORK
                .scope(work, ACTIVE.scope(true, open()))
                .await
                .map_err(terminal)
        }
        result => result.map_err(terminal),
    }
}

#[derive(Debug)]
struct Refusal {
    message: String,
    upload: bool,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Refusal {}

pub(crate) fn active() -> bool {
    ACTIVE.try_with(|_| ()).is_ok()
}

pub(super) fn serial_open() -> bool {
    ACTIVE.try_with(|serial| *serial).unwrap_or(false)
}

fn cause(err: &Error) -> Option<&Refusal> {
    err.external_source()?.downcast_ref::<Refusal>()
}

pub(super) fn is_refusal(err: &Error) -> bool {
    cause(err).is_some()
}

pub(super) fn is_upload_refusal(err: &Error) -> bool {
    cause(err).is_some_and(|refusal| refusal.upload)
}

pub(crate) fn refusal(message: impl Into<String>) -> Error {
    scoped_refusal(message, active())
}

pub(super) fn scoped_refusal(message: impl Into<String>, remap: bool) -> Error {
    let message = message.into();
    if remap {
        Error::external(Box::new(Refusal {
            message,
            upload: false,
        }))
    } else {
        Error::backpressure(message)
    }
}

pub(super) fn terminal_refusal(message: impl Into<String>) -> Error {
    if active() {
        Error::index(message.into())
    } else {
        Error::backpressure(message)
    }
}

pub(crate) fn upload_refusal(message: String) -> Error {
    Error::external(Box::new(Refusal {
        message,
        upload: true,
    }))
}

pub(super) fn terminal(err: Error) -> Error {
    match cause(&err) {
        Some(refusal) => Error::index(refusal.message.clone()),
        None => err,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[tokio::test]
    async fn serial_retry_waits_for_abandoned_dictionary_workers() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let attempts = AtomicUsize::new(0);
        let (release, wait) = tokio::sync::oneshot::channel();
        let mut wait = Some(wait);
        let future = open(
            || {
                attempts.fetch_add(1, Ordering::SeqCst);
                let first_attempt = wait.take();
                async move {
                    if let Some(wait) = first_attempt {
                        assert!(!serial_open());
                        let guard = dictionary_work().await.unwrap();
                        tokio::spawn(async move {
                            let _guard = guard;
                            wait.await.unwrap();
                        });
                        Err(refusal("an overlapping decode exhausted its budget"))
                    } else {
                        assert!(serial_open());
                        Ok(())
                    }
                }
            },
            false,
        );
        tokio::pin!(future);
        assert!(futures::poll!(future.as_mut()).is_pending());
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
        release.send(()).unwrap();
        future.await.unwrap();
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn remap_budget_refusal_is_distinct_from_transient_pressure() {
        const MESSAGE: &str = "FTS strict budget exceeded";
        let transient = Error::backpressure(MESSAGE);
        assert!(!is_refusal(&transient));
        assert!(terminal(transient).is_backpressure());
        assert!(refusal(MESSAGE).is_backpressure());

        ACTIVE
            .scope(false, async {
                let shared = Error::Shared {
                    source: Arc::new(refusal(MESSAGE)),
                };
                assert!(is_refusal(&shared));
                assert!(!is_upload_refusal(&shared));
                let terminal = terminal(shared);
                assert!(!terminal.is_backpressure());
                assert!(matches!(terminal, Error::Index { message, .. } if message == MESSAGE));

                let upload = upload_refusal(MESSAGE.to_owned());
                assert!(is_refusal(&upload));
                assert!(is_upload_refusal(&upload));
            })
            .await;
    }
}
