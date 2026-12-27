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

pub(super) async fn with_dictionary_work<T>(work: impl Future<Output = T>) -> T {
    DICTIONARY_WORK.scope(Arc::new(RwLock::new(())), work).await
}

pub(super) async fn drain_dictionary_work() {
    if let Ok(work) = DICTIONARY_WORK.try_with(Arc::clone) {
        drop(work.write().await);
    }
}

pub(super) async fn open<T, F, Fut>(mut open: F, serial: bool) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    with_dictionary_work(async {
        let result = ACTIVE.scope(serial, open()).await;
        if let Err(err) = &result
            && is_refusal(err)
        {
            // Dropped partition futures let started dictionary reads finish in
            // the background. Drain them before allocating another open budget.
            drain_dictionary_work().await;
            if !serial && can_retry_serial_open(err) {
                let result = ACTIVE.scope(true, open()).await;
                if result.as_ref().is_err_and(is_refusal) {
                    drain_dictionary_work().await;
                }
                return result.map_err(terminal);
            }
        }
        result.map_err(terminal)
    })
    .await
}

#[derive(Debug)]
struct Refusal {
    message: String,
    upload: bool,
    serial_open_retry: bool,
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

pub(super) fn can_retry_serial_open(err: &Error) -> bool {
    cause(err).is_some_and(|refusal| refusal.serial_open_retry)
}

pub(crate) fn refusal(message: impl Into<String>) -> Error {
    scoped_refusal(message, active(), false)
}

pub(super) fn scoped_refusal(
    message: impl Into<String>,
    remap: bool,
    serial_open_retry: bool,
) -> Error {
    let message = message.into();
    if remap {
        Error::external(Box::new(Refusal {
            message,
            upload: false,
            serial_open_retry,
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
        serial_open_retry: false,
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
                        Err(scoped_refusal(
                            "an overlapping decode exhausted its budget",
                            true,
                            true,
                        ))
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
