// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Discovery and generation-based protection of managed blobs owned by live
//! MemWAL state.
//!
//! MemWAL writers store managed blob payloads in generation-scoped directories
//! under the base table's `_blobs/` tree:
//!
//! ```text
//! {base}/_blobs/{mem_wal_dir}/{shard_id}/gen_{generation}/{uuid}.blob
//! ```
//!
//! Each shard's generation high-water mark (`min_protected_generation`) is
//! derived from a single bulk listing of `{base}/{mem_wal_dir}/` plus one
//! manifest read per shard — requiring zero WAL entry reads and zero SSTable
//! opens or descriptor scans:
//!
//! - Any generation `>= min_protected_generation` is still potentially live in
//!   MemWAL (an uncompacted or on-disk SSTable, an unflushed WAL entry, or an
//!   in-flight writer) and is unconditionally protected from garbage collection
//!   (even when `delete_unverified = true`).
//! - Any generation `< min_protected_generation` has permanently finished its
//!   MemWAL lifecycle: its live rows were compacted into base-table manifests
//!   (which are scanned *after* Phase 1 MemWAL inspection) and no MemWAL writer
//!   or replay can target it again. Blobs in closed generations that are not
//!   referenced by any retained base manifest are proven safe to delete
//!   immediately without relying on `UNVERIFIED_THRESHOLD_DAYS`.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_index::mem_wal::{MEM_WAL_INDEX_NAME, ShardManifest, ShardStatus};
use lance_io::object_store::ObjectStore;
use lance_table::format::pb;
use object_store::path::Path;
use prost::Message;
use tracing::warn;
use uuid::Uuid;

use super::{CleanupInspection, CleanupTask};
use crate::dataset::blob::field_contains_blob;
use crate::dataset::mem_wal::ShardManifestStore;
use crate::dataset::mem_wal::util::{
    manifest_filename, mem_wal_path, parse_bit_reversed_filename, parse_mem_wal_managed_blob_path,
    shard_manifest_path, shard_wal_path, wal_entry_filename,
};
use crate::index::DatasetIndexExt;
use crate::index::mem_wal::load_mem_wal_index_details;

/// Generation-level protection computed for one MemWAL shard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MemWalShardProtection {
    /// Every generation `>= min_protected_generation` is protected from GC.
    /// `u64::MAX` means the shard is sealed and fully drained (no remaining
    /// SSTables or unflushed WAL entries), so no generation is protected.
    pub(super) min_protected_generation: u64,
    /// True when this shard was inspected *before* base-table manifests were
    /// scanned (Phase 1). Only then is every compacted blob from generations
    /// `< min_protected_generation` guaranteed to have been observed in
    /// base-table manifests, allowing immediate reclamation of unreferenced
    /// blobs in closed generations.
    pub(super) can_reclaim_closed_generations: bool,
}

/// Classification of a `_blobs/` object relative to discovered MemWAL state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MemWalBlobStatus {
    /// Not a MemWAL generation-scoped blob path, or from a shard/dir without a
    /// protection record (fall through to normal base-table verdict).
    Unclassified,
    /// Protected by live MemWAL state (`generation >= min_protected_generation`).
    Protected,
    /// Belongs to a closed generation observed before base-table manifest
    /// scanning; if no retained base manifest references it, it is verified
    /// safe to delete immediately without waiting for `UNVERIFIED_THRESHOLD_DAYS`.
    ClosedGeneration,
}

impl CleanupInspection {
    pub(super) fn mem_wal_blob_status(&self, relative_path: &Path) -> MemWalBlobStatus {
        let Some((dir_id, shard_id, generation)) = parse_mem_wal_managed_blob_path(relative_path)
        else {
            return MemWalBlobStatus::Unclassified;
        };
        let Some(protection) = self.mem_wal_protections.get(&(dir_id, shard_id)) else {
            return MemWalBlobStatus::Unclassified;
        };
        if generation >= protection.min_protected_generation {
            MemWalBlobStatus::Protected
        } else if protection.can_reclaim_closed_generations {
            MemWalBlobStatus::ClosedGeneration
        } else {
            MemWalBlobStatus::Unclassified
        }
    }
}

/// Per-shard summary collected from a single bulk listing of `{base}/{mem_wal_dir}/`.
#[derive(Debug, Default)]
struct ShardListing {
    /// Highest manifest version found under `{shard_id}/manifest/*.binpb`.
    max_manifest_version: Option<u64>,
    /// Highest WAL entry position found under `{shard_id}/wal/*.arrow`.
    max_wal_position: Option<u64>,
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
    /// Discover MemWAL `dir_id`s referenced by the initiating dataset snapshot
    /// so MemWAL state can be inspected before base-table manifests.
    pub(super) async fn initial_mem_wal_dir_ids(
        &self,
        inspection: &mut CleanupInspection,
    ) -> HashSet<String> {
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
                inspection.skip_managed_blob_gc = true;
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
                        inspection.skip_managed_blob_gc = true;
                        return HashSet::new();
                    }
                }
            }
        }
        dir_ids
    }

    /// Inspect live MemWAL directories in `dir_ids`, recording each shard's
    /// generation protection floor in `inspection.mem_wal_protections`.
    ///
    /// Fails closed: any unexpected error listing MemWAL state or reading a
    /// shard manifest sets `inspection.skip_managed_blob_gc`.
    pub(super) async fn inspect_mem_wal_managed_blobs(
        &self,
        dir_ids: &HashSet<String>,
        inspected_before_base_manifests: bool,
        mut inspection: CleanupInspection,
    ) -> CleanupInspection {
        if dir_ids.is_empty() || inspection.skip_managed_blob_gc {
            return inspection;
        }
        if !self.should_inspect_mem_wal(&mut inspection).await {
            return inspection;
        }

        let inspection = Mutex::new(inspection);
        for dir_id in dir_ids {
            if let Err(error) = self
                .inspect_mem_wal_dir(dir_id, inspected_before_base_manifests, &inspection)
                .await
            {
                warn!(
                    target: "lance::dataset::cleanup",
                    dir_id = %dir_id,
                    error = %error,
                    "Cannot inspect MemWAL managed blob state; \
                     skipping managed blob garbage collection for this run"
                );
                inspection.lock().unwrap().skip_managed_blob_gc = true;
                break;
            }
        }
        inspection.into_inner().unwrap()
    }

    /// Skip MemWAL I/O on tables that have no blob columns and no existing
    /// files in `_blobs/`.
    async fn should_inspect_mem_wal(&self, inspection: &mut CleanupInspection) -> bool {
        if inspection.any_retained_schema_has_blob
            || self.dataset.schema().fields.iter().any(field_contains_blob)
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
                inspection.skip_managed_blob_gc = true;
                false
            }
        }
    }

    async fn inspect_mem_wal_dir(
        &self,
        dir_id: &str,
        inspected_before_base_manifests: bool,
        inspection: &Mutex<CleanupInspection>,
    ) -> Result<()> {
        let store = &self.dataset.table_state.object_store;
        let prefix = mem_wal_path(&self.dataset.table_state.base, dir_id);

        // Single bulk listing of `{base}/{mem_wal_dir}/` discovers every shard,
        // its highest manifest version, its highest WAL entry position, and its
        // smallest committed on-disk SSTable generation.
        let mut shards: HashMap<Uuid, ShardListing> = HashMap::new();
        let mut listing = store.read_dir_all(&prefix, None);
        while let Some(item) = listing.next().await {
            let meta = match item {
                Ok(meta) => meta,
                Err(error) if error.is_not_found() => return Ok(()),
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
                "wal" => {
                    if let Some(filename) = rel_parts.next()
                        && rel_parts.next().is_none()
                        && filename.as_ref().ends_with(".arrow")
                        && let Some(pos) = parse_bit_reversed_filename(filename.as_ref())
                    {
                        entry.max_wal_position =
                            Some(entry.max_wal_position.map_or(pos, |p| p.max(pos)));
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
        stream::iter(shard_entries)
            .map(|(shard_id, shard_listing)| {
                self.inspect_mem_wal_shard(
                    dir_id,
                    shard_id,
                    shard_listing,
                    inspected_before_base_manifests,
                    inspection,
                )
            })
            .buffer_unordered(concurrency)
            .try_collect::<Vec<_>>()
            .await?;
        Ok(())
    }

    async fn inspect_mem_wal_shard(
        &self,
        dir_id: &str,
        shard_id: Uuid,
        listing: ShardListing,
        inspected_before_base_manifests: bool,
        inspection: &Mutex<CleanupInspection>,
    ) -> Result<()> {
        let store = &self.dataset.table_state.object_store;
        let base = &self.dataset.table_state.base;

        let Some(max_version) = listing.max_manifest_version else {
            // A shard directory exists with no manifest yet; conservatively
            // protect all 1-based generations until a manifest lands.
            inspection.lock().unwrap().mem_wal_protections.insert(
                (dir_id.to_string(), shard_id),
                MemWalShardProtection {
                    min_protected_generation: 1,
                    can_reclaim_closed_generations: false,
                },
            );
            return Ok(());
        };

        let mut used_fallback = false;
        let manifest =
            match read_shard_manifest_at_version(store, base, dir_id, shard_id, max_version).await?
            {
                Some(manifest) => manifest,
                None => {
                    // Listed manifest version was pruned concurrently; fall back
                    // once to scanning the shard's current latest manifest.
                    used_fallback = true;
                    let manifest_store =
                        ShardManifestStore::new(store.clone(), base, dir_id, shard_id, 2);
                    match manifest_store.refresh_latest().await? {
                        Some(manifest) => manifest,
                        None => {
                            inspection.lock().unwrap().mem_wal_protections.insert(
                                (dir_id.to_string(), shard_id),
                                MemWalShardProtection {
                                    min_protected_generation: 1,
                                    can_reclaim_closed_generations: false,
                                },
                            );
                            return Ok(());
                        }
                    }
                }
            };

        let min_manifest_sstable_gen = manifest.sstables.iter().map(|s| s.generation).min();
        let min_sstable_gen = match (min_manifest_sstable_gen, listing.min_on_disk_sstable_gen) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };

        // A sealed shard with no remaining SSTables and no unflushed WAL
        // entries above `replay_after_wal_entry_position` cannot reference any
        // generation anymore. Verify `replay_after + 1` is absent via a single
        // HEAD so unordered local listings cannot miss a WAL entry written just
        // before the seal.
        let current_generation_drained = if !used_fallback
            && min_sstable_gen.is_none()
            && manifest.status == ShardStatus::Sealed
            && manifest.wal_entry_position_last_seen <= manifest.replay_after_wal_entry_position
            && listing
                .max_wal_position
                .is_none_or(|pos| pos <= manifest.replay_after_wal_entry_position)
        {
            match manifest.replay_after_wal_entry_position.checked_add(1) {
                Some(next_pos) => {
                    let next_wal =
                        shard_wal_path(base, dir_id, &shard_id).join(wal_entry_filename(next_pos));
                    !store.exists(&next_wal).await?
                }
                None => false,
            }
        } else {
            false
        };

        let active_floor = if current_generation_drained {
            u64::MAX
        } else {
            manifest.current_generation
        };
        let min_protected_generation = match min_sstable_gen {
            Some(sstable_gen) => sstable_gen.min(active_floor),
            None => active_floor,
        };

        inspection.lock().unwrap().mem_wal_protections.insert(
            (dir_id.to_string(), shard_id),
            MemWalShardProtection {
                min_protected_generation,
                can_reclaim_closed_generations: inspected_before_base_manifests,
            },
        );
        Ok(())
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
