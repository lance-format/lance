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

/// A specialized `Result` for storage errors
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// A specialized `Error` for storage errors
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A fallback error type when no variant matches
    #[error("Generic {} error: {}", store, source)]
    Generic {
        /// The store this error originated from
        store: &'static str,
        /// The wrapped error
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },

    /// Error when the object is not found at given location
    #[error("Object at location {} not found: {}", path, source)]
    NotFound {
        /// The path to file
        path: String,
        /// The wrapped error
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },

    /// Error for invalid path
    #[error("Encountered object with invalid path: {}", source)]
    InvalidPath {
        /// The wrapped error
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    /// Invalid request or provider configuration; retrying unchanged cannot succeed.
    #[error("Invalid storage input: {source}")]
    InvalidInput {
        /// The rejected value and validation context.
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },

    /// Error when the attempted operation is not supported
    #[error("Operation not supported: {}", source)]
    NotSupported {
        /// The wrapped error
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },

    /// Error when the object already exists
    #[error("Object at location {} already exists: {}", path, source)]
    AlreadyExists {
        /// The path to the
        path: String,
        /// The wrapped error
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },

    /// Error when the required conditions failed for the operation
    #[error("Request precondition failure for path {}: {}", path, source)]
    Precondition {
        /// The path to the file
        path: String,
        /// The wrapped error
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },

    /// Error when the object at the location isn't modified
    #[error("Object at location {} not modified: {}", path, source)]
    NotModified {
        /// The path to the file
        path: String,
        /// The wrapped error
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },

    /// Error when the used credentials don't have enough permission
    /// to perform the requested operation
    #[error(
        "The operation lacked the necessary privileges to complete for path {}: {}",
        path,
        source
    )]
    PermissionDenied {
        /// The path to the file
        path: String,
        /// The wrapped error
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },

    /// Error when the used credentials lack valid authentication
    #[error(
        "The operation lacked valid authentication credentials for path {}: {}",
        path,
        source
    )]
    Unauthenticated {
        /// The path to the file
        path: String,
        /// The wrapped error
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },

    /// Error originating outside the storage backend (for example, Lance callbacks or readers)
    #[error("External error: {source}")]
    External {
        /// The wrapped error
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },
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
            other => Self::External {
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
    fn other_lance_errors_convert_to_external() {
        for err in [
            crate::Error::not_supported("unsupported"),
            crate::Error::invalid_input("bad input"),
            crate::Error::io("boom"),
        ] {
            let storage_err = Error::from(err);
            assert!(
                matches!(&storage_err, Error::External { .. }),
                "expected External, got {storage_err:?}"
            );
            let io_err = std::io::Error::from(storage_err);
            assert_eq!(io_err.kind(), std::io::ErrorKind::Other);
        }
    }
}
