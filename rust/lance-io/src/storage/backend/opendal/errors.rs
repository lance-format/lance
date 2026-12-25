// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use opendal::ErrorKind;

use crate::storage::{Error, Path};

pub(super) fn unsupported(message: impl Into<String>) -> Error {
    Error::NotSupported {
        source: message.into().into(),
    }
}

pub(super) fn from_error(error: opendal::Error, path: &Path) -> Error {
    let kind = error.kind();
    let retryable = error.is_temporary();
    let source = Box::new(error);
    let path = path.to_string();
    match kind {
        ErrorKind::NotFound => Error::NotFound { path, source },
        ErrorKind::AlreadyExists => Error::AlreadyExists { path, source },
        ErrorKind::ConditionNotMatch => Error::Precondition { path, source },
        ErrorKind::PermissionDenied => Error::PermissionDenied { path, source },
        ErrorKind::Unsupported => Error::NotSupported { source },
        ErrorKind::ConfigInvalid
        | ErrorKind::IsADirectory
        | ErrorKind::NotADirectory
        | ErrorKind::IsSameFile => Error::InvalidInput { source },
        ErrorKind::RangeNotSatisfied => Error::InvalidRange { path, source },
        ErrorKind::RateLimited => Error::RateLimited {
            // In-budget HF delays have already elapsed at the HTTP boundary.
            retry_after: std::error::Error::source(source.as_ref())
                .and_then(|cause| {
                    cause.downcast_ref::<crate::storage::providers::opendal::RetryAfter>()
                })
                .map(|delay| delay.0),
            retryable,
            source,
        },
        // OpenDAL 0.59 exposes the HTTP response only as formatted context.
        _ => Error::Io {
            status: None,
            retryable,
            source,
        },
    }
}

pub(super) fn write_error(error: opendal::Error, path: &Path, create: bool) -> Error {
    match from_error(error, path) {
        Error::Precondition { path, source } if create => Error::AlreadyExists { path, source },
        other => other,
    }
}

pub(super) fn publication(error: opendal::Error, path: &Path, create: bool) -> Error {
    // Only explicit S3 contention codes prove the request lost a race.
    #[cfg(feature = "aws")]
    if std::error::Error::source(&error)
        .is_some_and(|e| e.is::<crate::storage::providers::aws::S3Contention>())
    {
        return Error::RetryableContention {
            path: path.to_string(),
            source: Box::new(error),
        };
    }
    match write_error(error, path, create) {
        Error::Io { source, .. } => Error::OutcomeUnknown {
            path: path.to_string(),
            source,
        },
        other => other,
    }
}
