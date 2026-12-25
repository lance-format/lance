// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::storage::{Error, Metadata, Path, Result, WritePayload};
use ::object_store as sdk;

pub fn to_path(path: &Path) -> Result<sdk::path::Path> {
    sdk::path::Path::parse(path.as_ref()).map_err(|source| Error::InvalidPath {
        source: Box::new(source),
    })
}

pub(super) fn metadata(value: sdk::ObjectMeta) -> Result<Metadata> {
    Ok(Metadata {
        location: Path::parse(value.location.as_ref())?,
        last_modified: value.last_modified,
        size: value.size,
        e_tag: value.e_tag,
        version: value.version,
    })
}

pub fn payload(value: WritePayload) -> sdk::PutPayload {
    value.iter().cloned().collect()
}

// The SDK's HTTP response error is private. Inspect only its protocol prefix,
// never numbers or error codes appearing in an object key.
pub(super) fn response(error: &sdk::Error) -> Option<(u16, String)> {
    let mut source = std::error::Error::source(error);
    while let Some(cause) = source {
        let message = cause.to_string();
        if let Some(status) = message.strip_prefix("Server returned non-2xx status code: ") {
            let code = status.split_whitespace().next()?.parse().ok()?;
            return Some((
                code,
                status
                    .split_once(": ")
                    .map_or("", |(_, body)| body)
                    .to_owned(),
            ));
        }
        source = cause.source();
    }
    None
}

/// Translate provider failures without assigning a path to request-wide failures.
pub fn from_error(error: sdk::Error) -> Error {
    at_path(error, "")
}

pub(super) fn at_path(error: sdk::Error, path: &str) -> Error {
    let response = response(&error);
    with_response(error, path, response)
}

pub(super) fn with_response(
    error: sdk::Error,
    path: &str,
    response: Option<(u16, String)>,
) -> Error {
    let status = response.as_ref().map(|(code, _)| *code);
    #[cfg(feature = "aws")]
    if let Some((409, body)) = &response
        && matches!(
            crate::storage::throttle::error_document_code(body).as_deref(),
            Some("ConditionalRequestConflict" | "OperationAborted")
        )
    {
        return Error::RetryableContention {
            path: match &error {
                sdk::Error::AlreadyExists { path, .. } => path.clone(),
                _ => path.into(),
            },
            source: Box::new(error),
        };
    }
    match status {
        Some(416) => {
            return Error::InvalidRange {
                path: path.into(),
                source: Box::new(error),
            };
        }
        Some(429) => {
            return Error::RateLimited {
                retry_after: None,
                retryable: true,
                source: Box::new(error),
            };
        }
        _ => {}
    }
    match error {
        sdk::Error::Generic { source, .. } => {
            // The SDK wraps its private InvalidGetRange in backend-specific errors.
            if source.to_string() == "Requested range was invalid"
                || source.to_string().starts_with("Invalid range: ")
            {
                return Error::InvalidRange {
                    path: path.into(),
                    source,
                };
            }
            #[cfg(any(
                feature = "aws",
                feature = "azure",
                feature = "gcp",
                feature = "huggingface",
                feature = "oss",
                feature = "goosefs",
                feature = "tos",
                feature = "tencent"
            ))]
            if let Some(e) = source.downcast_ref::<opendal::Error>() {
                return match e.kind() {
                    opendal::ErrorKind::RateLimited => Error::RateLimited {
                        retry_after: None,
                        retryable: e.is_temporary(),
                        source,
                    },
                    opendal::ErrorKind::RangeNotSatisfied => Error::InvalidRange {
                        path: path.into(),
                        source,
                    },
                    opendal::ErrorKind::Conflict => Error::RetryableContention {
                        path: path.into(),
                        source,
                    },
                    opendal::ErrorKind::PermissionDenied => Error::PermissionDenied {
                        path: path.into(),
                        source,
                    },
                    _ => Error::Io {
                        status,
                        retryable: e.is_temporary(),
                        source,
                    },
                };
            }
            if source
                .source()
                .and_then(|s| s.downcast_ref::<std::io::Error>())
                .is_some_and(|e| e.kind() == std::io::ErrorKind::PermissionDenied)
            {
                return Error::PermissionDenied {
                    path: path.into(),
                    source,
                };
            }
            Error::Io {
                status,
                retryable: status.is_none_or(|s| s == 408 || s >= 500),
                source,
            }
        }
        sdk::Error::InvalidPath { source } => Error::InvalidPath {
            source: Box::new(source),
        },
        error @ sdk::Error::NotImplemented { .. } => Error::NotSupported {
            source: Box::new(error),
        },
        sdk::Error::NotSupported { source } => Error::NotSupported { source },
        error @ sdk::Error::UnknownConfigurationKey { .. } => Error::InvalidInput {
            source: Box::new(error),
        },
        sdk::Error::NotFound { path, source } => Error::NotFound { path, source },
        sdk::Error::AlreadyExists { path, source } => Error::AlreadyExists { path, source },
        sdk::Error::Precondition { path, source } | sdk::Error::NotModified { path, source } => {
            Error::Precondition { path, source }
        }
        sdk::Error::PermissionDenied { path, source } => Error::PermissionDenied { path, source },
        sdk::Error::Unauthenticated { path, source } => Error::Unauthenticated { path, source },
        other => Error::Io {
            status,
            retryable: false,
            source: Box::new(other),
        },
    }
}

pub(super) fn publication(error: sdk::Error, path: &Path) -> Error {
    match at_path(error, path.as_ref()) {
        error @ Error::Io {
            status: None | Some(408 | 500..=599),
            ..
        } => Error::OutcomeUnknown {
            path: path.to_string(),
            source: Box::new(error),
        },
        other => other,
    }
}
