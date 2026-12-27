// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Provenance for FTS memory refusals that may be retried inside remap.

use lance_core::Error;

tokio::task_local! {
    /// Whether remap dictionary opening is on its serialized attempt.
    pub(super) static ACTIVE: bool;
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
    let message = message.into();
    if active() {
        Error::external(Box::new(Refusal {
            message,
            upload: false,
        }))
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
