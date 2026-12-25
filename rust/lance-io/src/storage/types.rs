// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{Error, Path, Result};
use chrono::{DateTime, Utc};
use std::{
    num::{NonZeroU64, NonZeroUsize},
    ops::Range,
};

/// Guarantees of this binding after middleware has been applied.
#[derive(Debug, Clone, PartialEq, Eq, Copy, Default)]
pub struct Capabilities {
    pub cas: Cas,
    pub ordered_list: bool,
    pub pagination: Pagination,
    pub max_delete_batch: Option<NonZeroUsize>,
    pub directory_markers: bool,
}
/// Validator accepted by conditional publication. Only generation validators prevent ABA.
#[derive(Debug, Clone, PartialEq, Eq, Copy, Default)]
pub enum Cas {
    #[default]
    Unsupported,
    ContentETag,
    GenerationETag,
    GenerationVersion,
}
/// Whether a continuation token may be reused with a different page size.
#[derive(Debug, Clone, PartialEq, Eq, Copy, Default)]
pub enum Pagination {
    #[default]
    Stream,
    Fixed,
    Resizable,
}

/// A guard is checked before returning metadata. Only immutable objects are cacheable.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StatOptions {
    pub guard: Option<ReadGuard>,
    pub cacheable: bool,
}

/// Snapshot reads bind metadata and bytes to the same object. Mutable reads must bypass caches.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReadOptions {
    pub span: ReadSpan,
    pub guard: Option<ReadGuard>,
    pub cacheable: bool,
    pub snapshot: bool,
}
/// Exclusive-end byte range or the final bytes of an object.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ReadSpan {
    #[default]
    Full,
    Range(Range<u64>),
    Suffix(u64),
}

impl ReadSpan {
    /// Resolve the requested bytes against an object's size, clipping at EOF.
    /// Empty ranges, ranges starting at or past EOF and zero-length suffixes are invalid.
    ///
    /// ```
    /// use lance_io::storage::ReadSpan;
    /// assert_eq!(ReadSpan::Range(2..8).resolve(5), Some(2..5));
    /// assert_eq!(ReadSpan::Suffix(8).resolve(5), Some(0..5));
    /// ```
    pub fn resolve(&self, size: u64) -> Option<Range<u64>> {
        match self {
            Self::Full => Some(0..size),
            Self::Range(range) if !range.is_empty() && range.start < size => {
                Some(range.start..range.end.min(size))
            }
            Self::Suffix(n) if *n > 0 => Some(size.saturating_sub(*n)..size),
            _ => None,
        }
    }
}
/// A validator that must hold for every request, including resumed reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadGuard {
    IfMatch(String),
    Version(String),
}

/// Metadata for the complete object even when only a range was read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Metadata {
    pub location: Path,
    pub size: u64,
    pub last_modified: DateTime<Utc>,
    pub e_tag: Option<String>,
    pub version: Option<String>,
}

/// Atomic publication condition. A backend must reject conditions it cannot enforce.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum WriteCondition {
    #[default]
    Overwrite,
    Create,
    IfMatch(String),
    IfVersion(String),
}

/// Recursive objects or direct children including common prefixes.
#[derive(Debug, Clone, PartialEq, Eq, Copy, Default)]
pub enum ListMode {
    #[default]
    Recursive,
    Children,
}
/// The offset is exclusive. A continuation token is opaque and scoped to this listing.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ListRequest {
    pub prefix: Option<String>,
    pub mode: ListMode,
    /// Exclusive physical key, in the same spelling as [`ListEntry`]'s raw key.
    pub offset: Option<String>,
    pub page_token: Option<String>,
    pub limit: Option<NonZeroU64>,
}
/// A reopenable location and, where spelling differs, the physical key for ordering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ListEntry {
    Object {
        meta: Metadata,
        raw_key: Option<String>,
    },
    Prefix {
        location: Path,
        raw_key: Option<String>,
    },
}
/// One page. A continuation token is present when another request is required.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ListPage {
    pub entries: Vec<ListEntry>,
    pub next_token: Option<String>,
}

/// An object and a directory marker may coexist at the same logical path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeleteTarget {
    Object(Path),
    DirectoryMarker(Path),
}
/// One outcome per input in order, plus any failure of the request itself.
#[derive(Debug, Default)]
pub struct DeleteReport {
    pub outcomes: Vec<Result<()>>,
    pub request_error: Option<Error>,
}
