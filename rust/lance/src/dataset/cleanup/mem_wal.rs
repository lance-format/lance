// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Age-based protection for uncompacted MemWAL managed blobs under `_blobs/`.
//!
//! Before scanning base-table manifests, cleanup bounds the oldest uncompacted
//! MemWAL write across all shards (live SSTables + unflushed WAL entries) and
//! subtracts [`CLOCK_SKEW_MARGIN`]. Unverified `_blobs/` objects at or after
//! that watermark are kept, even when `delete_unverified` is enabled. Any
//! missing stamp, unreadable shard state, or late-discovered MemWAL `dir_id`
//! fails closed and skips unverified `_blobs/` orphan collection for the run.

use std::collections::HashMap;
use std::sync::Arc;

use chrono::{DateTime, TimeDelta, Utc};
use futures::{StreamExt, stream};
use lance_core::{Error, Result};
use lance_io::object_store::ObjectStore;
use lance_table::io::manifest::ManifestIndex;
use lance_table::system_index::mem_wal::{MEM_WAL_INDEX_NAME, load_mem_wal_index_details};
use object_store::path::Path;
use tracing::warn;
use uuid::Uuid;

use crate::Dataset;
use crate::dataset::mem_wal::ShardManifestStore;
use crate::dataset::mem_wal::util::{mem_wal_path, parse_bit_reversed_filename, shard_wal_path};

/// Margin subtracted from the oldest uncompacted MemWAL timestamp to absorb
/// writer/storage clock skew and the bounded delay between `_blobs/` upload
/// completion and WAL entry persistence (default `max_wal_flush_interval` is
/// 100ms).
pub(super) const CLOCK_SKEW_MARGIN: TimeDelta = TimeDelta::hours(1);

/// Snapshot of MemWAL `_blobs/` protection computed for one cleanup owner.
#[derive(Clone, Debug, Default)]
pub(super) struct MemWalBlobsGuard {
    /// MemWAL `dir_id` inspected on the initiating snapshot (`None` if no MemWAL index).
    pub(super) dir_id: Option<String>,
    /// Unverified `_blobs/` objects with `last_modified >= watermark` are kept.
    pub(super) watermark: Option<DateTime<Utc>>,
    /// Fail-closed veto: skip unverified `_blobs/` orphan collection for this run.
    pub(super) skip_orphan_gc: bool,
}

enum ShardBound {
    Oldest(Option<DateTime<Utc>>),
    FailClosed,
}

impl MemWalBlobsGuard {
    fn fail_closed(dir_id: Option<String>) -> Self {
        Self {
            dir_id,
            watermark: None,
            skip_orphan_gc: true,
        }
    }

    /// Whether an unverified `_blobs/` object modified at `last_modified` must
    /// be kept by MemWAL protection (overriding `delete_unverified`).
    pub(super) fn protects_blob(
        watermark: Option<DateTime<Utc>>,
        skip_orphan_gc: bool,
        last_modified: DateTime<Utc>,
    ) -> bool {
        skip_orphan_gc || watermark.is_some_and(|w| last_modified >= w)
    }

    /// Compute `_blobs/` protection from `dataset`'s snapshot MemWAL state.
    pub(super) async fn inspect(dataset: &Dataset, discovery_start: DateTime<Utc>) -> Self {
        let indices = match crate::index::loading::load_all_indices(dataset).await {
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
            return Self::default();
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

        let dir_id = details.dir_id;
        let compacted_by_shard: HashMap<Uuid, u64> = details
            .compacted_sstables
            .into_iter()
            .map(|c| (c.shard_id, c.generation))
            .collect();

        let store = Arc::clone(&dataset.table_state.object_store);
        let base = &dataset.table_state.base;
        let shard_ids = match list_shard_ids(&store, base, &dir_id).await {
            Ok(ids) => ids,
            Err(error) => {
                warn!(
                    target: "lance::dataset::cleanup",
                    dir_id = %dir_id,
                    %error,
                    "Failed to list MemWAL shards; skipping unverified _blobs/ orphan GC"
                );
                return Self::fail_closed(Some(dir_id));
            }
        };

        let results: Vec<Result<ShardBound>> = stream::iter(shard_ids)
            .map(|shard_id| {
                let store = Arc::clone(&store);
                let compacted_gen = compacted_by_shard.get(&shard_id).copied().unwrap_or(0);
                let dir_id = dir_id.as_str();
                async move { inspect_shard(&store, base, dir_id, shard_id, compacted_gen).await }
            })
            .buffer_unordered(store.io_parallelism())
            .collect()
            .await;

        let mut oldest: Option<DateTime<Utc>> = None;
        for result in results {
            match result {
                Ok(ShardBound::Oldest(Some(ts))) => {
                    oldest = Some(oldest.map_or(ts, |cur| cur.min(ts)));
                }
                Ok(ShardBound::Oldest(None)) => {}
                Ok(ShardBound::FailClosed) => {
                    return Self::fail_closed(Some(dir_id));
                }
                Err(error) => {
                    warn!(
                        target: "lance::dataset::cleanup",
                        dir_id = %dir_id,
                        %error,
                        "Failed to inspect MemWAL shard; skipping unverified _blobs/ orphan GC"
                    );
                    return Self::fail_closed(Some(dir_id));
                }
            }
        }

        // Clamp against discovery_start so active MemWAL tables protect in-flight
        // blob uploads even when all shards are currently caught up.
        let floor = oldest.map_or(discovery_start, |ts| ts.min(discovery_start));
        let Some(watermark) = floor.checked_sub_signed(CLOCK_SKEW_MARGIN) else {
            warn!(
                target: "lance::dataset::cleanup",
                dir_id = %dir_id,
                "MemWAL blob watermark underflowed timestamp range; skipping unverified _blobs/ orphan GC"
            );
            return Self::fail_closed(Some(dir_id));
        };

        Self {
            dir_id: Some(dir_id),
            watermark: Some(watermark),
            skip_orphan_gc: false,
        }
    }

    /// Check a retained manifest's MemWAL index entry against the `dir_id`
    /// inspected before manifest scanning. Returns `true` to fail closed if the
    /// index cannot be decoded or introduces an uninspected `dir_id`.
    pub(super) fn check_retained_manifest_index(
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

async fn list_shard_ids(store: &ObjectStore, base: &Path, dir_id: &str) -> Result<Vec<Uuid>> {
    let prefix = mem_wal_path(base, dir_id);
    let list_result = match store.inner.list_with_delimiter(Some(&prefix)).await {
        Ok(result) => result,
        Err(object_store::Error::NotFound { .. }) => return Ok(Vec::new()),
        Err(error) => {
            return Err(Error::io(format!(
                "failed to list MemWAL shard directories at {prefix}: {error}"
            )));
        }
    };
    let mut ids = Vec::new();
    for shard_prefix in list_result.common_prefixes {
        if let Some(name) = shard_prefix.filename()
            && let Ok(shard_id) = Uuid::parse_str(name)
        {
            ids.push(shard_id);
        }
    }
    Ok(ids)
}

/// Inspect one shard for its oldest uncompacted write time.
///
/// Lists `wal/` *before* reading the latest shard manifest so a concurrent flush
/// that advances `replay_after_wal_entry_position` cannot hide both the WAL
/// entries and the SSTable that replaced them.
async fn inspect_shard(
    store: &Arc<ObjectStore>,
    base: &Path,
    dir_id: &str,
    shard_id: Uuid,
    compacted_gen: u64,
) -> Result<ShardBound> {
    let wal_dir = shard_wal_path(base, dir_id, &shard_id);
    let mut wal_entries: Vec<(u64, DateTime<Utc>)> = Vec::new();
    let mut wal_stream = store.read_dir_all(&wal_dir, None);
    while let Some(item) = wal_stream.next().await {
        match item {
            Ok(meta) => {
                if let Some(name) = meta.location.filename()
                    && name.ends_with(".arrow")
                    && let Some(pos) = parse_bit_reversed_filename(name)
                {
                    wal_entries.push((pos, meta.last_modified));
                }
            }
            Err(error) if error.is_not_found() => break,
            Err(error) => return Err(error),
        }
    }

    let manifest_store = ShardManifestStore::new(Arc::clone(store), base, dir_id, shard_id, 2);
    let manifest = manifest_store.latest().await?;
    let replay_after = manifest
        .as_ref()
        .map_or(0, |m| m.replay_after_wal_entry_position);

    let mut oldest: Option<DateTime<Utc>> = None;
    for (pos, last_modified) in wal_entries {
        if pos > replay_after {
            oldest = Some(oldest.map_or(last_modified, |cur| cur.min(last_modified)));
        }
    }

    if let Some(manifest) = manifest {
        for sstable in manifest.sstables {
            if sstable.generation <= compacted_gen {
                continue;
            }
            let Some(ts) = sstable
                .oldest_write_millis
                .and_then(DateTime::from_timestamp_millis)
            else {
                warn!(
                    target: "lance::dataset::cleanup",
                    %shard_id,
                    generation = sstable.generation,
                    "Live MemWAL SSTable lacks valid oldest_write_millis; skipping unverified _blobs/ orphan GC"
                );
                return Ok(ShardBound::FailClosed);
            };
            oldest = Some(oldest.map_or(ts, |cur| cur.min(ts)));
        }
    }

    Ok(ShardBound::Oldest(oldest))
}
