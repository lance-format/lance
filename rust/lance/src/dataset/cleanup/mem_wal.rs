// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Age-based protection for MemWAL managed blobs under `_blobs/`.
//!
//! Before scanning base-table manifests, cleanup bounds the oldest MemWAL write
//! a shard can still serve or replay across all shards (SSTables in the shard
//! manifest + unflushed WAL entries) and subtracts the table's
//! `blob_upload_deadline`. `_blobs/` objects at or after that watermark are
//! kept, even when `delete_unverified` is enabled and even when only an expired
//! manifest references them: a WAL entry or SSTable may still name them. Any
//! missing stamp, unreadable shard state, or late-discovered MemWAL `dir_id`
//! fails closed and keeps every `_blobs/` object for the run.
//!
//! Without a MemWAL index the run's start less the default deadline still
//! protects unverified uploads in flight, in case a MemWAL is enabled during
//! the run.

use std::sync::Arc;

use chrono::{DateTime, TimeDelta, Utc};
use futures::{StreamExt, stream};
use lance_core::{Error, Result};
use lance_io::storage::Storage;
use lance_io::storage::{GetOptions, Path};
use lance_table::io::manifest::ManifestIndex;
use lance_table::system_index::mem_wal::{MEM_WAL_INDEX_NAME, load_mem_wal_index_details};
use tracing::warn;
use uuid::Uuid;

use crate::dataset::mem_wal::util::{
    manifest_filename, mem_wal_path, shard_manifest_path, shard_wal_path, wal_entry_filename,
};
use crate::dataset::mem_wal::write::blob_table_settings;
use crate::dataset::mem_wal::{
    DEFAULT_BLOB_UPLOAD_DEADLINE, EntryStamp, ShardManifestStore, read_entry_stamp,
};
use lance_table_runtime::TableView;
use lance_table_runtime::commit::load_all_indices;

/// WAL positions a guard reads before failing closed. Each restart of a
/// caught-up shard leaves one more sentinel ahead of the first data entry.
const MAX_WAL_PROBE_POSITIONS: u64 = 1024;
/// Prefix of a WAL entry fetched to read its schema header. An entry whose
/// header does not fit fails closed rather than buffering record batches.
const WAL_HEADER_PROBE_BYTES: u64 = 1024 * 1024;

/// Snapshot of MemWAL `_blobs/` protection computed for one cleanup owner.
#[derive(Clone, Debug)]
pub(super) struct MemWalBlobsGuard {
    /// MemWAL `dir_id` inspected on the initiating snapshot (`None` if no MemWAL index).
    pub(super) dir_id: Option<String>,
    /// `_blobs/` objects with `last_modified >= watermark` are kept.
    pub(super) watermark: Option<DateTime<Utc>>,
    /// Fail-closed veto: keep every `_blobs/` object for this run.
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

    /// Whether the guard keeps a `_blobs/` object modified at `last_modified`
    /// even when only an expired manifest references it: a MemWAL WAL entry or
    /// SSTable may still name it. Without a MemWAL index nothing can.
    pub(super) fn vetoes_verified(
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
    pub(super) fn protects_blob(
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
    pub(super) async fn inspect(
        dataset: TableView<'_>,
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

        let dir_id = details.dir_id;
        let (deadline, max_in_flight_puts) =
            match blob_table_settings(&details.writer_config_defaults) {
                Ok(settings) => settings,
                Err(error) => {
                    warn!(
                        target: "lance::dataset::cleanup",
                        dir_id = %dir_id,
                        %error,
                        "Invalid MemWAL blob settings; skipping unverified _blobs/ orphan GC"
                    );
                    return Self::fail_closed(Some(dir_id));
                }
            };

        let store = Arc::clone(&dataset.state().storage);
        let base = &dataset.state().base;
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

        let results: Vec<(Uuid, Result<ShardBound>)> = stream::iter(shard_ids)
            .map(|shard_id| {
                let store = Arc::clone(&store);
                let dir_id = dir_id.as_str();
                async move {
                    (
                        shard_id,
                        inspect_shard(&store, base, dir_id, shard_id, max_in_flight_puts).await,
                    )
                }
            })
            .buffer_unordered(store.io_parallelism())
            .collect()
            .await;

        let mut oldest: Option<(DateTime<Utc>, Uuid)> = None;
        for (shard_id, result) in results {
            match result {
                Ok(ShardBound::Oldest(Some(ts))) => {
                    if oldest.is_none_or(|(cur, _)| ts < cur) {
                        oldest = Some((ts, shard_id));
                    }
                }
                Ok(ShardBound::Oldest(None)) => {}
                Ok(ShardBound::FailClosed) => {
                    return Self::fail_closed(Some(dir_id));
                }
                Err(error) => {
                    warn!(
                        target: "lance::dataset::cleanup",
                        dir_id = %dir_id,
                        %shard_id,
                        %error,
                        "Failed to inspect MemWAL shard; skipping unverified _blobs/ orphan GC"
                    );
                    return Self::fail_closed(Some(dir_id));
                }
            }
        }

        // Clamp against discovery_start so active MemWAL tables protect in-flight
        // blob uploads even when all shards are currently caught up.
        let floor = oldest.map_or(discovery_start, |(ts, _)| ts.min(discovery_start));
        let Some(watermark) = TimeDelta::from_std(deadline)
            .ok()
            .and_then(|margin| floor.checked_sub_signed(margin))
        else {
            warn!(
                target: "lance::dataset::cleanup",
                dir_id = %dir_id,
                "MemWAL blob watermark underflowed timestamp range; skipping unverified _blobs/ orphan GC"
            );
            return Self::fail_closed(Some(dir_id));
        };

        if let Some(threshold) = discovery_start.checked_sub_signed(unverified_min_age)
            && watermark < threshold
        {
            warn!(
                target: "lance::dataset::cleanup",
                dir_id = %dir_id,
                watermark = %watermark,
                unverified_threshold = %threshold,
                oldest_shard_id = ?oldest.map(|(_, shard_id)| shard_id),
                "MemWAL blob watermark is older than the unverified cleanup threshold; unverified _blobs/ orphans newer than the watermark will be retained until the oldest shard compacts"
            );
        }

        Self {
            dir_id: Some(dir_id),
            watermark: Some(watermark),
            skip_orphan_gc: false,
        }
    }

    /// Check the MemWAL index entry of a retained manifest newer than the
    /// inspected snapshot against the `dir_id` inspected before manifest
    /// scanning. Returns `true` to fail closed if the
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

async fn list_shard_ids(store: &Storage, base: &Path, dir_id: &str) -> Result<Vec<Uuid>> {
    let prefix = mem_wal_path(base, dir_id);
    let list_result = match store.list_with_delimiter(Some(&prefix)).await {
        Ok(result) => result,
        Err(lance_io::storage::Error::NotFound { .. }) => return Ok(Vec::new()),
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

/// Inspect one shard for the oldest write it can still serve or replay.
///
/// Reads the latest shard manifest and the WAL from
/// `replay_after_wal_entry_position + 1`, matching how WAL replay discovers
/// unflushed entries without listing `wal/`. Fence sentinels are skipped, and
/// up to `max_in_flight_puts` missing positions in a row are read past, since a
/// pipelined writer can land a later entry first. Writes are stamped in WAL
/// order, so the first data entry's `oldest_write_millis` bounds every later
/// entry; a put still in flight ahead of it is within its upload deadline. An
/// entry without the stamp fails closed.
///
/// A missing position may also mean a concurrent flush advanced `replay_after`
/// and WAL GC removed the entry, so when one is seen and a newer shard manifest
/// has a different `replay_after`, the shard is read again, twice at most.
///
/// Every SSTable in the manifest counts, compacted or not: a reader serves the
/// payloads of each until the shard manifest drops it.
async fn inspect_shard(
    store: &Arc<Storage>,
    base: &Path,
    dir_id: &str,
    shard_id: Uuid,
    max_in_flight_puts: usize,
) -> Result<ShardBound> {
    const MAX_MANIFEST_RACE_RETRIES: usize = 2;

    let wal_dir = shard_wal_path(base, dir_id, &shard_id);
    let manifest_dir = shard_manifest_path(base, dir_id, &shard_id);
    let manifest_store = ShardManifestStore::new(Arc::clone(store), base, dir_id, shard_id, 2);

    let mut manifest = manifest_store.latest().await?;
    let mut oldest: Option<DateTime<Utc>> = None;

    for attempt in 0..=MAX_MANIFEST_RACE_RETRIES {
        let replay_after = manifest
            .as_ref()
            .map_or(0, |m| m.replay_after_wal_entry_position);
        let Some(first_unflushed) = replay_after.checked_add(1) else {
            warn!(
                target: "lance::dataset::cleanup",
                %shard_id,
                replay_after,
                "Shard replay_after_wal_entry_position overflowed; skipping unverified _blobs/ orphan GC"
            );
            return Ok(ShardBound::FailClosed);
        };

        let Some(probe) = probe_wal(
            store,
            &wal_dir,
            shard_id,
            first_unflushed,
            max_in_flight_puts,
        )
        .await?
        else {
            return Ok(ShardBound::FailClosed);
        };
        oldest = probe.oldest;
        if !probe.saw_missing {
            break;
        }
        // Verify no concurrent flush advanced the manifest (and potentially
        // GC'd a probed entry) between reading the manifest and the probe.
        let Some(next_version) = manifest.as_ref().map_or(0, |m| m.version).checked_add(1) else {
            warn!(
                target: "lance::dataset::cleanup",
                %shard_id,
                "Shard manifest version overflowed; skipping unverified _blobs/ orphan GC"
            );
            return Ok(ShardBound::FailClosed);
        };
        let next_manifest_path = manifest_dir.clone().join(manifest_filename(next_version));
        match store.stat(&next_manifest_path).await {
            Err(lance_io::storage::Error::NotFound { .. }) => break,
            Ok(_) => {
                let latest = manifest_store.latest().await?;
                // Only a flush moves `replay_after`, and only then can WAL GC
                // have removed a position the probe read. A claim or a trim
                // leaves it, and the manifest already read lists every SSTable.
                if latest
                    .as_ref()
                    .map_or(0, |m| m.replay_after_wal_entry_position)
                    == replay_after
                {
                    break;
                }
                if attempt == MAX_MANIFEST_RACE_RETRIES {
                    warn!(
                        target: "lance::dataset::cleanup",
                        %shard_id,
                        "Shard manifest kept advancing during MemWAL WAL probe; skipping unverified _blobs/ orphan GC"
                    );
                    return Ok(ShardBound::FailClosed);
                }
                manifest = latest;
            }
            Err(error) => {
                return Err(Error::io(format!(
                    "failed to stat shard manifest version {next_version} for shard {shard_id}: {error}"
                )));
            }
        }
    }

    if let Some(manifest) = manifest {
        for sstable in manifest.sstables {
            let Some(ts) = sstable
                .oldest_write_millis
                .and_then(DateTime::from_timestamp_millis)
            else {
                warn!(
                    target: "lance::dataset::cleanup",
                    %shard_id,
                    generation = sstable.generation,
                    "MemWAL SSTable lacks valid oldest_write_millis; skipping unverified _blobs/ orphan GC"
                );
                return Ok(ShardBound::FailClosed);
            };
            oldest = Some(oldest.map_or(ts, |cur| cur.min(ts)));
        }
    }

    Ok(ShardBound::Oldest(oldest))
}

struct WalProbe {
    /// The stamp of the first data entry at or after the start position.
    oldest: Option<DateTime<Utc>>,
    /// A position before that entry, or before the end, was missing.
    saw_missing: bool,
}

/// Read the WAL from `start` to its first data entry. `None` fails closed.
async fn probe_wal(
    store: &Storage,
    wal_dir: &Path,
    shard_id: Uuid,
    start: u64,
    max_in_flight_puts: usize,
) -> Result<Option<WalProbe>> {
    let mut saw_missing = false;
    let mut missing_in_a_row = 0;
    for position in (start..).take(MAX_WAL_PROBE_POSITIONS as usize) {
        let wal_path = wal_dir.clone().join(wal_entry_filename(position));
        let header = GetOptions {
            range: Some(0..WAL_HEADER_PROBE_BYTES),
            ..Default::default()
        };
        let mut body = match store.read_object_stream(&wal_path, header).await {
            Ok((_, _, body)) => body,
            Err(lance_io::storage::Error::NotFound { .. }) => {
                saw_missing = true;
                missing_in_a_row += 1;
                if missing_in_a_row >= max_in_flight_puts {
                    return Ok(Some(WalProbe {
                        oldest: None,
                        saw_missing,
                    }));
                }
                continue;
            }
            Err(error) => {
                return Err(Error::io(format!(
                    "failed to read WAL entry {position} for shard {shard_id}: {error}"
                )));
            }
        };
        // Only a missing object can advance the probe. A body failure must stop GC.
        let mut bytes = bytes::BytesMut::new();
        while let Some(chunk) = body.next().await {
            let chunk = chunk.map_err(|error| {
                Error::io(format!(
                    "failed to read WAL entry {position} for shard {shard_id}: {error}"
                ))
            })?;
            bytes.extend_from_slice(&chunk);
        }
        missing_in_a_row = 0;
        let fetched = bytes.len() as u64;
        let stamp = match read_entry_stamp(bytes.freeze()) {
            Ok(stamp) => stamp,
            Err(_) if fetched >= WAL_HEADER_PROBE_BYTES => {
                warn!(
                    target: "lance::dataset::cleanup",
                    %shard_id,
                    position,
                    "MemWAL entry schema header exceeds {WAL_HEADER_PROBE_BYTES} bytes; skipping unverified _blobs/ orphan GC"
                );
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        match stamp {
            EntryStamp::Sentinel => {}
            EntryStamp::Data(stamp) => {
                let Some(ts) = stamp.and_then(DateTime::from_timestamp_millis) else {
                    warn!(
                        target: "lance::dataset::cleanup",
                        %shard_id,
                        position,
                        "Unflushed MemWAL entry lacks valid oldest_write_millis; skipping unverified _blobs/ orphan GC"
                    );
                    return Ok(None);
                };
                return Ok(Some(WalProbe {
                    oldest: Some(ts),
                    saw_missing,
                }));
            }
        }
    }
    warn!(
        target: "lance::dataset::cleanup",
        %shard_id,
        start,
        "MemWAL WAL probe found no data entry within {MAX_WAL_PROBE_POSITIONS} positions; skipping unverified _blobs/ orphan GC"
    );
    Ok(None)
}
