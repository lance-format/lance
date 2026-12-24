// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Protection for managed blobs under `_blobs/` that no base-table manifest names yet.
//!
//! A MemWAL shard can still serve or replay a write whose blobs only its WAL or
//! SSTables name. Only the MemWAL implementation can read that state, so cleanup
//! asks it through [`MemWalBlobProtection`]. Without an implementation, a table
//! with a MemWAL index keeps every `_blobs/` object.
//!
//! Without a MemWAL index the run's start less the default deadline still
//! protects unverified uploads in flight, in case a MemWAL is enabled during
//! the run.

use async_trait::async_trait;
use chrono::{DateTime, TimeDelta, Utc};
use lance_table::io::manifest::ManifestIndex;
use lance_table::system_index::mem_wal::{
    DEFAULT_BLOB_UPLOAD_DEADLINE, MEM_WAL_INDEX_NAME, MemWalIndexDetails,
    load_mem_wal_index_details,
};
use tracing::warn;

use crate::TableView;
use crate::commit::load_all_indices;

/// The MemWAL state to bound, and when the cleanup run asking for it started.
pub struct MemWalBlobs<'a> {
    pub table: TableView<'a>,
    /// Decoded from `table`'s MemWAL index.
    pub details: &'a MemWalIndexDetails,
    /// Uploads may have been in flight at this time.
    pub discovery_start: DateTime<Utc>,
    /// Age below which cleanup keeps unverified files anyway.
    pub unverified_min_age: TimeDelta,
}

/// Decides which `_blobs/` objects a table's MemWAL may still need.
#[async_trait]
pub trait MemWalBlobProtection: std::fmt::Debug + Send + Sync {
    /// The earliest modification time of a `_blobs/` object that a MemWAL shard
    /// may still name. Cleanup keeps every object modified at or after it, even
    /// one an expired manifest references.
    ///
    /// Return `None` if any shard's state is missing or unreadable: cleanup then
    /// keeps every `_blobs/` object for the run.
    async fn watermark(&self, blobs: MemWalBlobs<'_>) -> Option<DateTime<Utc>>;
}

/// Snapshot of MemWAL `_blobs/` protection computed for one cleanup owner.
#[derive(Clone, Debug)]
pub struct MemWalBlobsGuard {
    /// MemWAL `dir_id` inspected on the initiating snapshot (`None` if no MemWAL index).
    pub dir_id: Option<String>,
    /// `_blobs/` objects with `last_modified >= watermark` are kept.
    pub watermark: Option<DateTime<Utc>>,
    /// Fail-closed veto: keep every `_blobs/` object for this run.
    pub skip_orphan_gc: bool,
}

impl MemWalBlobsGuard {
    fn fail_closed(dir_id: Option<String>) -> Self {
        Self {
            dir_id,
            watermark: None,
            skip_orphan_gc: true,
        }
    }

    /// Whether the guard keeps a `_blobs/` object modified at `last_modified`
    /// even when only an expired manifest references it: a MemWAL WAL entry or
    /// SSTable may still name it. Without a MemWAL index nothing can.
    pub fn vetoes_verified(
        dir_id: Option<&str>,
        watermark: Option<DateTime<Utc>>,
        skip_orphan_gc: bool,
        last_modified: DateTime<Utc>,
    ) -> bool {
        (dir_id.is_some() || skip_orphan_gc)
            && Self::protects_blob(watermark, skip_orphan_gc, last_modified)
    }

    /// Whether a `_blobs/` object modified at `last_modified` must be kept by
    /// MemWAL protection (overriding `delete_unverified`).
    pub fn protects_blob(
        watermark: Option<DateTime<Utc>>,
        skip_orphan_gc: bool,
        last_modified: DateTime<Utc>,
    ) -> bool {
        skip_orphan_gc || watermark.is_some_and(|w| last_modified >= w)
    }

    /// The protection a run gets with no MemWAL index: the run-start floor.
    fn without_mem_wal(discovery_start: DateTime<Utc>) -> Self {
        let margin = TimeDelta::from_std(DEFAULT_BLOB_UPLOAD_DEADLINE).unwrap_or(TimeDelta::MAX);
        Self {
            dir_id: None,
            watermark: discovery_start.checked_sub_signed(margin),
            skip_orphan_gc: false,
        }
    }

    /// Compute `_blobs/` protection from `dataset`'s snapshot MemWAL state.
    pub async fn inspect(
        dataset: TableView<'_>,
        protection: Option<&dyn MemWalBlobProtection>,
        discovery_start: DateTime<Utc>,
        unverified_min_age: TimeDelta,
    ) -> Self {
        let indices = match load_all_indices(&dataset.to_table(), None).await {
            Ok(indices) => indices,
            Err(error) => {
                warn!(
                    target: "lance::dataset::cleanup",
                    %error,
                    "Failed to load dataset indices for MemWAL blob protection; skipping unverified _blobs/ orphan GC"
                );
                return Self::fail_closed(None);
            }
        };
        let Some(index_meta) = indices
            .iter()
            .find(|idx| idx.name == MEM_WAL_INDEX_NAME)
            .cloned()
        else {
            return Self::without_mem_wal(discovery_start);
        };
        let details = match load_mem_wal_index_details(index_meta) {
            Ok(details) => details,
            Err(error) => {
                warn!(
                    target: "lance::dataset::cleanup",
                    %error,
                    "Failed to decode MemWAL index details; skipping unverified _blobs/ orphan GC"
                );
                return Self::fail_closed(None);
            }
        };

        let watermark = match protection {
            Some(protection) => {
                protection
                    .watermark(MemWalBlobs {
                        table: dataset,
                        details: &details,
                        discovery_start,
                        unverified_min_age,
                    })
                    .await
            }
            None => {
                warn!(
                    target: "lance::dataset::cleanup",
                    dir_id = %details.dir_id,
                    "No MemWAL blob protection supplied for a table with a MemWAL index; skipping _blobs/ GC"
                );
                None
            }
        };
        Self {
            dir_id: Some(details.dir_id),
            watermark,
            skip_orphan_gc: watermark.is_none(),
        }
    }

    /// Check the MemWAL index entry of a retained manifest newer than the
    /// inspected snapshot against the `dir_id` inspected before manifest
    /// scanning. Returns `true` to fail closed if the
    /// index cannot be decoded or introduces an uninspected `dir_id`.
    pub fn check_retained_manifest_index(
        inspected_dir_id: Option<&str>,
        index: &ManifestIndex,
    ) -> bool {
        if index.summary.name != MEM_WAL_INDEX_NAME {
            return false;
        }
        let Some(metadata) = index.metadata.as_ref() else {
            warn!(
                target: "lance::dataset::cleanup",
                entry_uuid = %index.summary.uuid,
                "Selective index read omitted MemWAL metadata; skipping unverified _blobs/ orphan GC"
            );
            return true;
        };
        let details = match load_mem_wal_index_details(metadata.clone()) {
            Ok(details) => details,
            Err(error) => {
                warn!(
                    target: "lance::dataset::cleanup",
                    entry_uuid = %index.summary.uuid,
                    %error,
                    "Cannot decode retained manifest MemWAL index; skipping unverified _blobs/ orphan GC"
                );
                return true;
            }
        };
        if inspected_dir_id != Some(details.dir_id.as_str()) {
            warn!(
                target: "lance::dataset::cleanup",
                inspected_dir_id = ?inspected_dir_id,
                discovered_dir_id = %details.dir_id,
                "Discovered uninspected MemWAL directory in retained manifest; skipping unverified _blobs/ orphan GC"
            );
            return true;
        }
        false
    }
}
