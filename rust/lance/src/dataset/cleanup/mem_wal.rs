// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Discovery and generation-based protection of managed blobs owned by live
//! MemWAL state.
//!
//! MemWAL writers (`ShardWriter`) store managed blob payloads directly under
//! the base table's `_blobs/` directory with generation-tagged filenames:
//!
//! ```text
//! {base}/_blobs/{blob_uuid}.mw.{shard_id}.{generation}.blob           (legacy dir_id == "")
//! {base}/_blobs/{blob_uuid}.mw_{dir_id}.{shard_id}.{generation}.blob  (named dir_id)
//! ```
//!
//! Each shard's minimum protected generation (`min_protected_generation`) is
//! computed in Phase 1 (before scanning base-table manifests) from a single
//! bulk listing of `{base}/{mem_wal_dir}/` plus one `ShardManifest` GET per
//! shard — requiring zero WAL entry reads and zero SSTable opens:
//!
//! - Generations `>= min_protected_generation` are unconditionally skipped
//!   during `_blobs/` GC (even when `delete_unverified = true`).
//! - Generations `< min_protected_generation` fall through to normal base-table
//!   `_blobs/` garbage collection (compacted blobs stay protected by retained
//!   base manifests and are reclaimed when those versions expire; unreferenced
//!   orphans follow normal `delete_unverified` / `UNVERIFIED_THRESHOLD_DAYS`
//!   rules).
//! - Any MemWAL directory discovered only during Phase 2 (`process_manifests`,
//!   e.g. from a dataset handle opened before MemWAL initialization) has all of
//!   its generation-tagged blobs skipped for this run.

use std::collections::{HashMap, HashSet};

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_index::mem_wal::{MEM_WAL_INDEX_NAME, ShardManifest};
use lance_io::object_store::ObjectStore;
use lance_table::format::pb;
use object_store::path::Path;
use prost::Message;
use tracing::warn;
use uuid::Uuid;

use super::{CleanupInspection, CleanupTask};
use crate::dataset::blob::field_contains_blob_v2;
use crate::dataset::mem_wal::ShardManifestStore;
use crate::dataset::mem_wal::util::{
    manifest_filename, mem_wal_path, parse_bit_reversed_filename, parse_mem_wal_managed_blob_path,
    shard_manifest_path,
};
use crate::index::DatasetIndexExt;
use crate::index::mem_wal::load_mem_wal_index_details;

/// MemWAL generation-level protection state for `_blobs/` garbage collection.
#[derive(Debug, Default)]
pub(super) struct MemWalBlobProtection {
    /// Per-`dir_id` protection state:
    /// - `Some(floors)`: inspected before Phase 2; skip generations `>= floors[shard_id]`.
    /// - `None`: discovered only during Phase 2 (`process_manifests`); skip all generations.
    dirs: HashMap<String, Option<HashMap<Uuid, u64>>>,
    /// Set on any unexpected error inspecting MemWAL metadata: skip `_blobs/`
    /// and sidecar GC for the run rather than risking live MemWAL payloads.
    pub(super) skip_gc: bool,
}

impl MemWalBlobProtection {
    fn record_inspected_dir(&mut self, dir_id: String, shard_floors: HashMap<Uuid, u64>) {
        self.dirs.insert(dir_id, Some(shard_floors));
    }

    /// Record a `dir_id` seen on a retained base manifest during Phase 2.
    ///
    /// Directories already inspected in Phase 1 keep their shard generation
    /// floors; late-discovered directories (e.g. from a stale handle) default
    /// to `None`, protecting all of their generation-tagged blobs for this run.
    pub(super) fn record_retained_dir(&mut self, dir_id: String) {
        self.dirs.entry(dir_id).or_insert(None);
    }

    /// Returns `true` when `relative_path` is a MemWAL generation-tagged blob
    /// owned by a live generation or a late-discovered MemWAL directory.
    pub(super) fn is_protected(&self, relative_path: &Path) -> bool {
        let Some((dir_id, shard_id, generation)) = parse_mem_wal_managed_blob_path(relative_path)
        else {
            return false;
        };
        match self.dirs.get(&dir_id) {
            Some(None) => true,
            Some(Some(floors)) => floors
                .get(&shard_id)
                .is_some_and(|&min_gen| generation >= min_gen),
            None => false,
        }
    }
}

/// Per-shard summary collected from a single bulk listing of `{base}/{mem_wal_dir}/`.
#[derive(Debug, Default)]
struct ShardListing {
    /// Highest manifest version found under `{shard_id}/manifest/*.binpb`.
    max_manifest_version: Option<u64>,
    /// Smallest generation `G` with a committed `{hash}_gen_{G}/_versions/...`
    /// directory still present on disk.
    min_on_disk_sstable_gen: Option<u64>,
}

/// Parse `{random_hash}_gen_{generation}` SSTable directory names into `generation`.
fn parse_sstable_generation(name: &str) -> Option<u64> {
    let (prefix, generation) = name.rsplit_once("_gen_")?;
    if prefix.is_empty() {
        return None;
    }
    generation.parse::<u64>().ok()
}

/// Read a specific shard manifest version directly (1 GET request).
/// Returns `Ok(None)` if that version was pruned concurrently (`NotFound`).
async fn read_shard_manifest_at_version(
    store: &ObjectStore,
    base: &Path,
    dir_id: &str,
    shard_id: Uuid,
    version: u64,
) -> Result<Option<ShardManifest>> {
    let path = shard_manifest_path(base, dir_id, &shard_id).join(manifest_filename(version));
    let data = match store.read_object(&path).await {
        Ok(data) => data,
        Err(object_store::Error::NotFound { .. }) => return Ok(None),
        Err(error) => {
            return Err(Error::io(format!(
                "Failed to read MemWAL manifest version {version} for shard {shard_id}: {error}"
            )));
        }
    };
    let bytes = data.bytes().await.map_err(|error| {
        Error::io(format!(
            "Failed to read MemWAL manifest bytes for shard {shard_id}: {error}"
        ))
    })?;
    let pb_manifest = pb::ShardManifest::decode(bytes).map_err(|error| {
        Error::io(format!(
            "Failed to decode MemWAL manifest protobuf for shard {shard_id}: {error}"
        ))
    })?;
    ShardManifest::try_from(pb_manifest).map(Some)
}

impl<'a> CleanupTask<'a> {
    /// Inspect live MemWAL directories referenced by the initiating dataset
    /// snapshot before Phase 2 `process_manifests`, populating
    /// `inspection.mem_wal_blobs`.
    ///
    /// Fails closed: any unexpected error loading indexes, listing MemWAL
    /// state, or reading a shard manifest sets `inspection.mem_wal_blobs.skip_gc`.
    pub(super) async fn inspect_mem_wal_managed_blobs(&self, inspection: &mut CleanupInspection) {
        let dir_ids = self.initial_mem_wal_dir_ids(inspection).await;
        if dir_ids.is_empty() || inspection.mem_wal_blobs.skip_gc {
            return;
        }
        if !self.should_inspect_mem_wal(inspection).await {
            return;
        }

        for dir_id in dir_ids {
            match self.inspect_mem_wal_dir(&dir_id).await {
                Ok(floors) => {
                    inspection
                        .mem_wal_blobs
                        .record_inspected_dir(dir_id, floors);
                }
                Err(error) => {
                    warn!(
                        target: "lance::dataset::cleanup",
                        dir_id = %dir_id,
                        error = %error,
                        "Cannot inspect MemWAL managed blob state; \
                         skipping managed blob garbage collection for this run"
                    );
                    inspection.mem_wal_blobs.skip_gc = true;
                    break;
                }
            }
        }
    }

    async fn initial_mem_wal_dir_ids(&self, inspection: &mut CleanupInspection) -> HashSet<String> {
        let mut dir_ids = HashSet::new();
        let indices = match self.dataset.load_indices().await {
            Ok(indices) => indices,
            Err(error) => {
                warn!(
                    target: "lance::dataset::cleanup",
                    error = %error,
                    "Cannot load dataset indexes to check MemWAL references; \
                     skipping managed blob garbage collection for this run"
                );
                inspection.mem_wal_blobs.skip_gc = true;
                return dir_ids;
            }
        };
        for index in indices.iter() {
            if index.name == MEM_WAL_INDEX_NAME {
                match load_mem_wal_index_details(index.clone()) {
                    Ok(details) => {
                        dir_ids.insert(details.dir_id);
                    }
                    Err(error) => {
                        warn!(
                            target: "lance::dataset::cleanup",
                            index_uuid = %index.uuid,
                            error = %error,
                            "Cannot decode MemWAL index details; \
                             skipping managed blob garbage collection for this run"
                        );
                        inspection.mem_wal_blobs.skip_gc = true;
                        return HashSet::new();
                    }
                }
            }
        }
        dir_ids
    }

    /// Skip MemWAL I/O on tables that have no blob columns and no existing
    /// files in `_blobs/`.
    async fn should_inspect_mem_wal(&self, inspection: &mut CleanupInspection) -> bool {
        if self
            .dataset
            .schema()
            .fields
            .iter()
            .any(field_contains_blob_v2)
        {
            return true;
        }
        let blobs_dir = self.dataset.table_state.base.clone().join("_blobs");
        let mut listing = self
            .dataset
            .table_state
            .object_store
            .read_dir_all(&blobs_dir, None);
        match listing.next().await {
            None => false,
            Some(Err(error)) if error.is_not_found() => false,
            Some(Ok(_)) => true,
            Some(Err(error)) => {
                warn!(
                    target: "lance::dataset::cleanup",
                    error = %error,
                    "Cannot check _blobs directory for MemWAL cleanup; \
                     skipping managed blob garbage collection for this run"
                );
                inspection.mem_wal_blobs.skip_gc = true;
                false
            }
        }
    }

    async fn inspect_mem_wal_dir(&self, dir_id: &str) -> Result<HashMap<Uuid, u64>> {
        let store = &self.dataset.table_state.object_store;
        let prefix = mem_wal_path(&self.dataset.table_state.base, dir_id);

        // Single bulk listing of `{base}/{mem_wal_dir}/` discovers every shard,
        // its highest manifest version, and its smallest committed on-disk
        // SSTable generation.
        let mut shards: HashMap<Uuid, ShardListing> = HashMap::new();
        let mut listing = store.read_dir_all(&prefix, None);
        while let Some(item) = listing.next().await {
            let meta = match item {
                Ok(meta) => meta,
                Err(error) if error.is_not_found() => return Ok(HashMap::new()),
                Err(error) => {
                    return Err(Error::io(format!(
                        "failed to list MemWAL directory at {prefix}: {error}"
                    )));
                }
            };
            let Some(mut rel_parts) = meta.location.prefix_match(&prefix) else {
                continue;
            };
            let Some(shard_part) = rel_parts.next() else {
                continue;
            };
            let Ok(shard_id) = Uuid::parse_str(shard_part.as_ref()) else {
                continue;
            };
            let entry = shards.entry(shard_id).or_default();
            let Some(sub_dir) = rel_parts.next() else {
                continue;
            };
            match sub_dir.as_ref() {
                "manifest" => {
                    if let Some(filename) = rel_parts.next()
                        && rel_parts.next().is_none()
                        && filename.as_ref().ends_with(".binpb")
                        && let Some(version) = parse_bit_reversed_filename(filename.as_ref())
                    {
                        entry.max_manifest_version = Some(
                            entry
                                .max_manifest_version
                                .map_or(version, |v| v.max(version)),
                        );
                    }
                }
                name => {
                    // Only treat an on-disk SSTable directory as committed when
                    // it contains `_versions/`, so crashed partial flushes do
                    // not pin closed generations indefinitely.
                    if let Some(generation) = parse_sstable_generation(name)
                        && rel_parts.next().is_some_and(|p| p.as_ref() == "_versions")
                    {
                        entry.min_on_disk_sstable_gen = Some(
                            entry
                                .min_on_disk_sstable_gen
                                .map_or(generation, |g| g.min(generation)),
                        );
                    }
                }
            }
        }

        let mut shard_entries: Vec<(Uuid, ShardListing)> = shards.into_iter().collect();
        shard_entries.sort_by_key(|(shard_id, _)| *shard_id);

        let concurrency = store.io_parallelism().max(1);
        let floors: HashMap<Uuid, u64> = stream::iter(shard_entries)
            .map(|(shard_id, shard_listing)| async move {
                let floor = self
                    .inspect_mem_wal_shard(dir_id, shard_id, shard_listing)
                    .await?;
                Ok::<_, Error>((shard_id, floor))
            })
            .buffer_unordered(concurrency)
            .try_collect()
            .await?;
        Ok(floors)
    }

    async fn inspect_mem_wal_shard(
        &self,
        dir_id: &str,
        shard_id: Uuid,
        listing: ShardListing,
    ) -> Result<u64> {
        let store = &self.dataset.table_state.object_store;
        let base = &self.dataset.table_state.base;

        let Some(max_version) = listing.max_manifest_version else {
            // A shard directory exists with no manifest yet; conservatively
            // protect all 1-based generations until a manifest lands.
            return Ok(1);
        };

        let manifest =
            match read_shard_manifest_at_version(store, base, dir_id, shard_id, max_version).await?
            {
                Some(manifest) => manifest,
                None => {
                    // Listed manifest version was pruned concurrently; fall back
                    // once to scanning the shard's current latest manifest.
                    let manifest_store =
                        ShardManifestStore::new(store.clone(), base, dir_id, shard_id, 2);
                    match manifest_store.refresh_latest().await? {
                        Some(manifest) => manifest,
                        None => return Ok(1),
                    }
                }
            };

        let min_manifest_sstable_gen = manifest.sstables.iter().map(|s| s.generation).min();
        let min_sstable_gen = match (min_manifest_sstable_gen, listing.min_on_disk_sstable_gen) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };

        // Always protect `current_generation` and above (even if `Sealed`,
        // because `drop_mem_wal` rollback can reactivate a sealed shard and
        // resume writing at `current_generation`).
        Ok(match min_sstable_gen {
            Some(sstable_gen) => sstable_gen.min(manifest.current_generation),
            None => manifest.current_generation,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_sstable_generation() {
        assert_eq!(parse_sstable_generation("a1b2c3d4_gen_1"), Some(1));
        assert_eq!(parse_sstable_generation("deadbeef_gen_42"), Some(42));
        assert_eq!(parse_sstable_generation("wal"), None);
        assert_eq!(parse_sstable_generation("manifest"), None);
        assert_eq!(parse_sstable_generation("blobs_1"), None);
        assert_eq!(parse_sstable_generation("_gen_1"), None);
        assert_eq!(parse_sstable_generation("a1b2c3d4_gen_abc"), None);
        assert_eq!(parse_sstable_generation("a1b2c3d4_gen_"), None);
    }
}
