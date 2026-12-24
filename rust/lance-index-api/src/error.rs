// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt;

pub type Result<T> = std::result::Result<T, Error>;

/// Why a plugin or a host service failed.
///
/// The variants are the distinctions a caller acts on; everything else is text,
/// so an error can cross a C ABI.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The plugin does not do this. The host may answer another way.
    NotSupported(String),
    /// The caller's input is wrong.
    Invalid(String),
    /// Stored data is wrong.
    Corrupt(String),
    /// A named file does not exist.
    NotFound(String),
    Internal(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSupported(message) => write!(f, "not supported: {message}"),
            Self::Invalid(message) => write!(f, "invalid input: {message}"),
            Self::Corrupt(message) => write!(f, "corrupt index: {message}"),
            Self::NotFound(message) => write!(f, "not found: {message}"),
            Self::Internal(message) => write!(f, "internal error: {message}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<arrow_schema::ArrowError> for Error {
    fn from(error: arrow_schema::ArrowError) -> Self {
        Self::Internal(error.to_string())
    }
}

impl From<serde_json::Error> for Error {
    fn from(error: serde_json::Error) -> Self {
        Self::Invalid(error.to_string())
    }
}
