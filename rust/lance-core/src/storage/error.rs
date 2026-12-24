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
use std::time::Duration;

/// A specialized `Result` for storage errors
pub type Result<T> = std::result::Result<T, Error>;

/// Storage failures distinguish rejected operations from ambiguous publication.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("Invalid storage input: {source}")]
    InvalidInput {
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("Encountered object with invalid path: {source}")]
    InvalidPath {
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("Invalid range for {path}: {source}")]
    InvalidRange {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("Object at location {path} not found: {source}")]
    NotFound {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("Object at path {path} already exists: {source}")]
    AlreadyExists {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("Retryable contention for {path}: {source}")]
    RetryableContention {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("Request precondition failure for path {path}: {source}")]
    Precondition {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("Permission denied for {path}: {source}")]
    PermissionDenied {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("Unauthenticated for {path}: {source}")]
    Unauthenticated {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("Operation not supported: {source}")]
    NotSupported {
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("Rate limited: {source}")]
    RateLimited {
        retry_after: Option<Duration>,
        retryable: bool,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("Storage I/O error: {source}")]
    Io {
        status: Option<u16>,
        retryable: bool,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("Unknown outcome for {path}: {source}")]
    OutcomeUnknown {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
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
}

impl From<Error> for std::io::Error {
    fn from(e: Error) -> Self {
        let kind = match &e {
            Error::NotFound { .. } => std::io::ErrorKind::NotFound,
            _ => std::io::ErrorKind::Other,
        };
        Self::new(kind, e)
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
