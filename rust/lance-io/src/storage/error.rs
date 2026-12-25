// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
//
// Adapted from Apache Arrow Object Store (object_store 0.14.2) `src/lib.rs`.

// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Backend-independent storage error categories.

use super::path;
use lance_core::Error as LanceError;
use lance_core::error::{MissingObject, OutcomeUnknown};
use std::time::Duration;

/// A specialized `Result` for storage errors
pub type Result<T> = std::result::Result<T, Error>;

/// Storage failures distinguish rejected operations from ambiguous publication.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    InvalidInput {
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    InvalidPath {
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    InvalidRange {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    NotFound {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    AlreadyExists {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    RetryableContention {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    Precondition {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    PermissionDenied {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    Unauthenticated {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    NotSupported {
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    RateLimited {
        retry_after: Option<Duration>,
        retryable: bool,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    Io {
        status: Option<u16>,
        retryable: bool,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    OutcomeUnknown {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput { source } => write!(f, "Invalid storage input: {source}"),
            Self::InvalidPath { source } => {
                write!(f, "Encountered object with invalid path: {source}")
            }
            Self::InvalidRange { path, source } => write!(f, "Invalid range for {path}: {source}"),
            Self::NotFound { path, source } => {
                write!(f, "Object at location {path} not found: {source}")
            }
            Self::AlreadyExists { path, source } => {
                write!(f, "Object at path {path} already exists: {source}")
            }
            Self::RetryableContention { path, source } => {
                write!(f, "Retryable contention for {path}: {source}")
            }
            Self::Precondition { path, source } => {
                write!(f, "Request precondition failure for path {path}: {source}")
            }
            Self::PermissionDenied { path, source } => {
                write!(f, "Permission denied for {path}: {source}")
            }
            Self::Unauthenticated { path, source } => {
                write!(f, "Unauthenticated for {path}: {source}")
            }
            Self::NotSupported { source } => write!(f, "Operation not supported: {source}"),
            Self::RateLimited { source, .. } => write!(f, "Rate limited: {source}"),
            Self::Io { source, .. } => write!(f, "Storage I/O error: {source}"),
            Self::OutcomeUnknown { path, source } => {
                write!(f, "Unknown outcome for {path}: {source}")
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        // These classifications must survive even when a caller boxes the
        // storage error directly, bypassing conversion to a Lance error.
        match self {
            Self::NotFound { source, .. } => Some(MissingObject::from_source(source)),
            Self::OutcomeUnknown { source, .. } => Some(OutcomeUnknown::from_source(source)),
            Self::InvalidInput { source, .. }
            | Self::InvalidPath { source, .. }
            | Self::InvalidRange { source, .. }
            | Self::AlreadyExists { source, .. }
            | Self::RetryableContention { source, .. }
            | Self::Precondition { source, .. }
            | Self::PermissionDenied { source, .. }
            | Self::Unauthenticated { source, .. }
            | Self::NotSupported { source, .. }
            | Self::RateLimited { source, .. }
            | Self::Io { source, .. } => Some(source.as_ref()),
        }
    }
}

/// Preserves [`Error::NotFound`], [`Error::InvalidInput`] and [`Error::NotSupported`].
/// All other storage errors, including invalid keys returned by the backend,
/// become [`LanceError::IO`] with the storage error as their source.
impl From<Error> for LanceError {
    #[track_caller]
    fn from(error: Error) -> Self {
        match error {
            Error::NotFound { path, .. } => Self::not_found(path),
            Error::InvalidInput { source } => Self::invalid_input_source(source),
            Error::NotSupported { source } => Self::not_supported_source(source),
            // Io can carry a shared reader failure. Keep it as I/O so a missing
            // backing file is not mistaken for a missing dataset.
            other => Self::io_source(Box::new(other)),
        }
    }
}

impl From<path::Error> for LanceError {
    #[track_caller]
    fn from(e: path::Error) -> Self {
        Self::io_source(Box::new(e))
    }
}

impl Error {
    /// Whether a failed read or listing request can be tried again.
    /// Reopening an interrupted body also requires a resume guard.
    pub fn is_retryable_read(&self) -> bool {
        matches!(
            self,
            Self::Io {
                retryable: true,
                ..
            } | Self::RateLimited {
                retryable: true,
                ..
            }
        )
    }

    pub(crate) fn io_kind(&self) -> std::io::ErrorKind {
        match self {
            Self::NotFound { .. } => std::io::ErrorKind::NotFound,
            _ => std::io::ErrorKind::Other,
        }
    }
}

impl From<Error> for std::io::Error {
    fn from(e: Error) -> Self {
        Self::new(e.io_kind(), e)
    }
}

impl From<path::Error> for Error {
    fn from(source: path::Error) -> Self {
        Self::InvalidPath {
            source: Box::new(source),
        }
    }
}

impl From<crate::Error> for Error {
    fn from(source: crate::Error) -> Self {
        match source {
            crate::Error::NotFound { ref uri, .. } => Self::NotFound {
                path: uri.clone(),
                source: Box::new(source),
            },
            other => Self::Io {
                status: None,
                retryable: false,
                source: Box::new(other),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::Path;

    #[test]
    fn test_caller_location_capture() {
        let current_fn = lance_core::error::get_caller_location();
        // make sure ? captures the correct location
        // .into() WILL NOT capture the correct location
        let f: Box<dyn Fn() -> lance_core::Result<()>> = Box::new(|| {
            Err(Error::Io {
                status: None,
                retryable: false,
                source: "".into(),
            })?;
            Ok(())
        });
        match f().unwrap_err() {
            LanceError::IO { location, .. } => {
                // +4 is the beginning of Error::Io...
                assert_eq!(location.line(), current_fn.line() + 4, "{}", location)
            }
            #[allow(unreachable_patterns)]
            _ => panic!("expected Storage error"),
        }
    }

    #[test]
    fn test_caller_location_capture_not_found() {
        let current_fn = lance_core::error::get_caller_location();
        let f: Box<dyn Fn() -> lance_core::Result<()>> = Box::new(|| {
            Err(Error::NotFound {
                path: "some/path".to_string(),
                source: "not found".into(),
            })?;
            Ok(())
        });
        match f().unwrap_err() {
            LanceError::NotFound { location, .. } => {
                // +2 is the beginning of Error::NotFound...
                assert_eq!(location.line(), current_fn.line() + 2, "{}", location)
            }
            #[allow(unreachable_patterns)]
            other => panic!("expected NotFound, got {:?}", other),
        }
    }

    #[test]
    fn test_invalid_backend_path_is_io() {
        let source = Path::parse("prefix//key").unwrap_err();
        let error = Error::from(source);
        assert!(matches!(error, Error::InvalidPath { .. }));
        assert!(matches!(LanceError::from(error), LanceError::IO { .. }));
    }

    #[test]
    fn test_storage_not_found_converts_to_not_found() {
        let os_err = Error::NotFound {
            path: "test/path".to_string(),
            source: "no such file".into(),
        };
        let lance_err: LanceError = os_err.into();
        match lance_err {
            LanceError::NotFound { uri, .. } => {
                assert_eq!(uri, "test/path");
            }
            other => panic!("Expected NotFound, got {:?}", other),
        }
    }

    #[test]
    fn rejected_operations_keep_their_lance_error_category() {
        let invalid = LanceError::from(Error::InvalidInput {
            source: "bad range".into(),
        });
        assert!(matches!(invalid, LanceError::InvalidInput { .. }));
        assert!(invalid.to_string().contains("bad range"));

        let unsupported = LanceError::from(Error::NotSupported {
            source: "atomic rename".into(),
        });
        assert!(matches!(unsupported, LanceError::NotSupported { .. }));
        assert!(unsupported.to_string().contains("atomic rename"));
    }

    #[test]
    fn storage_outcome_unknown_survives_conversion() {
        let error = LanceError::from(Error::OutcomeUnknown {
            path: "manifest".into(),
            source: Box::new(LanceError::not_found("upload")),
        });
        assert!(matches!(error, LanceError::IO { .. }));
        assert!(error.is_storage_outcome_unknown());
        assert!(error.to_string().contains("manifest"));
        assert!(!error.is_not_found());
        assert!(!LanceError::io("outcome unknown").is_storage_outcome_unknown());
    }

    #[test]
    fn nested_storage_failures_preserve_the_outer_io_category() {
        #[derive(Debug, thiserror::Error)]
        #[error("missing file")]
        struct BackendCause;

        fn assert_backend_cause(error: &LanceError) {
            let LanceError::IO { source, .. } = error else {
                panic!("expected I/O error, got {error:?}");
            };
            let storage = source.downcast_ref::<Error>().unwrap();
            let mut cause = std::error::Error::source(storage).unwrap();
            while let Some(next) = cause.source() {
                cause = next;
            }
            assert!(cause.is::<BackendCause>(), "unexpected cause: {cause:?}");
        }

        let missing = || Error::NotFound {
            path: "data.lance".into(),
            source: Box::new(BackendCause),
        };
        let wrapped = |source| {
            LanceError::from(Error::Io {
                status: None,
                retryable: false,
                source,
            })
        };
        let error = wrapped(Box::new(missing()));
        assert_backend_cause(&error);
        assert!(error.is_not_found());
        assert!(error.to_string().contains("data.lance"));
        assert!(LanceError::wrapped(Box::new(missing())).is_not_found());

        let error = wrapped(Box::new(LanceError::Shared {
            source: LanceError::not_found("metadata.lance").into(),
        }));
        assert!(matches!(error, LanceError::IO { .. }));
        assert!(error.is_not_found());

        let error = wrapped(Box::new(Error::OutcomeUnknown {
            path: "manifest".into(),
            source: Box::new(missing()),
        }));
        assert_backend_cause(&error);
        assert!(!error.is_not_found());
        assert!(!error.is_storage_outcome_unknown());
    }

    #[test]
    fn lance_not_found_preserves_not_found_category_and_io_kind() {
        let storage_err = Error::from(crate::Error::not_found("dataset/missing.lance"));
        assert!(
            matches!(&storage_err, Error::NotFound { path, .. } if path == "dataset/missing.lance"),
            "expected NotFound, got {storage_err:?}"
        );
        let io_err = std::io::Error::from(storage_err);
        assert_eq!(io_err.kind(), std::io::ErrorKind::NotFound);
    }

    #[test]
    fn other_lance_errors_convert_to_io() {
        for err in [
            crate::Error::not_supported("unsupported"),
            crate::Error::invalid_input("bad input"),
            crate::Error::io("boom"),
        ] {
            let storage_err = Error::from(err);
            assert!(
                matches!(&storage_err, Error::Io { .. }),
                "expected Io, got {storage_err:?}"
            );
            let io_err = std::io::Error::from(storage_err);
            assert_eq!(io_err.kind(), std::io::ErrorKind::Other);
        }
    }
}
