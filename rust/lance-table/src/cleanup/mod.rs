// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cleanup rules that need no storage: which versions a policy expires, and
//! which listed files the surviving versions still need.

pub mod expiry;
pub mod file_verdict;
pub mod retention;

use std::collections::HashSet;

use chrono::{DateTime, Utc};

use crate::format::Manifest;

/// Dataset-level cleanup filters and file-cleanup options.
///
/// This selects which manifests cleanup may consider and controls how files are
/// removed. It is distinct from [`RetentionPolicy`](retention::RetentionPolicy), which describes ordered
/// version expiry and thinning rules.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CleanupPolicy {
    /// If not none, cleanup all versions before the specified timestamp.
    pub before_timestamp: Option<DateTime<Utc>>,
    /// If not none, cleanup all versions before the specified version.
    pub before_version: Option<u64>,
    /// If not none, cleanup only the specified versions.
    pub versions: Option<HashSet<u64>>,
    /// If true, delete files that no manifest references, such as the data,
    /// transaction and deletion files of a failed commit, even if they are recent.
    /// Only safe when no other operation is in progress on the dataset.
    ///
    /// Exception: objects under `_blobs/` modified within the Blob v2 upload
    /// deadline (five minutes by default) before cleanup starts are kept
    /// regardless of this flag or the unverified minimum age, because a MemWAL
    /// writer may not have recorded them yet. On a table with a MemWAL, cleanup
    /// also keeps those that may belong to data not yet compacted into the
    /// table. Compact the MemWAL and run cleanup again to reclaim them.
    pub delete_unverified: bool,
    /// If true, return an Error if a tagged version is old
    pub error_if_tagged_old_versions: bool,
    /// If clean the referenced branches
    pub clean_referenced_branches: bool,
    /// Maximum number of delete paths per second. If None, no rate limiting is applied.
    ///
    /// Use this to avoid hitting S3 (or other object store) request rate limits during
    /// cleanup. Cleanup may coalesce paths into a bulk request (for example S3
    /// `DeleteObjects`), so this bounds the paths removed per second; the HTTP request
    /// rate can be lower. For example, `Some(100)` limits deletions to 100
    /// delete paths per second.
    /// The budget is shared by this cleanup and all cascaded branches, ignoring
    /// their own rate settings. `None` leaves deletes unthrottled unless overridden.
    /// An explicit `CleanupOperation::with_delete_rate_limit` overrides this value.
    pub delete_rate_limit: Option<u64>,
}

impl CleanupPolicy {
    /// Whether this policy's manifest filters select `manifest`.
    ///
    /// This checks only this policy's `before_timestamp`, `before_version` and
    /// `versions` filters. It does not decide by itself whether cleanup may
    /// remove a version: cleanup also protects the cleanup read version and later
    /// versions, tagged versions and branch dependencies, and the optional
    /// [`RetentionPolicy`](retention::RetentionPolicy) applies its own expiry and thinning rules.
    ///
    /// A policy with no filters matches every manifest.
    pub fn should_clean(&self, manifest: &Manifest) -> bool {
        self.before_timestamp
            .is_none_or(|timestamp| manifest.timestamp() < timestamp)
            && self.matches_version_filters(manifest.version)
    }

    pub fn matches_version_filters(&self, version: u64) -> bool {
        self.before_version.is_none_or(|before| version < before)
            && self
                .versions
                .as_ref()
                .is_none_or(|versions| versions.contains(&version))
    }
}

impl Default for CleanupPolicy {
    fn default() -> Self {
        Self {
            before_timestamp: None,
            before_version: None,
            versions: None,
            delete_unverified: false,
            error_if_tagged_old_versions: true,
            clean_referenced_branches: false,
            delete_rate_limit: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CleanupFileKind {
    Manifest,
    Data,
    Transaction,
    Index,
    Deletion,
    /// A leftover manifest from a failed transaction, either under
    /// `_versions/.tmp`, named `<manifest>-<uuid>`, or a local object-store
    /// staging file ending in `#<digits>`. These are deleted but
    /// excluded from per-kind `RemovalStats` counts and audit logs to match the
    /// long-standing cleanup behavior. Their bytes are still included in
    /// `bytes_removed`.
    TemporaryManifest,
}
