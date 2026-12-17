// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Removal of base paths flagged `remove_when_unreferenced`.
//!
//! A flagged base is removed by the commit whose manifest no longer references
//! it through any data file, the Managed blob descriptors a data file lists in
//! `managed_base_ids`, a deletion file, or an index segment, while the
//! manifest the commit was built on did. A flagged base that was never
//! referenced, registered for a MemWAL generation, is removed by any commit
//! whose MemWAL watermark covers that generation, so a plan that never
//! commits does not leave its bases behind. The first removal activates the
//! non-reusable base-ID high-water mark, so a removed base's ID is never bound
//! to another location: a transaction rebased past the removal can then only
//! find its base missing, never rebound, and is rejected as a retryable
//! conflict.

use std::collections::{HashMap, HashSet};

use lance_core::{Error, Result};
use uuid::Uuid;

use crate::feature_flags::FLAG_NON_REUSABLE_BASE_IDS;
use crate::format::{BasePath, IndexMetadata, Manifest};
use crate::system_index::mem_wal::{
    MEM_WAL_INDEX_NAME, is_mem_wal_base, load_mem_wal_index_details, parse_mem_wal_base_name,
};

/// Base IDs `manifest` and `indices` reference.
fn referenced_base_ids(manifest: &Manifest, indices: &[IndexMetadata]) -> HashSet<u32> {
    let mut ids = HashSet::new();
    for fragment in manifest.fragments.iter() {
        for file in fragment.referenced_lance_files() {
            ids.extend(file.base_id);
            ids.extend(file.managed_base_ids.iter().copied());
        }
        ids.extend(
            fragment
                .deletion_file
                .as_ref()
                .and_then(|deletion| deletion.base_id),
        );
    }
    ids.extend(indices.iter().filter_map(|index| index.base_id));
    ids
}

/// What the MemWAL index of a manifest says about pending generation bases.
enum Watermarks {
    /// The table has no MemWAL.
    NoMemWal,
    /// The MemWAL index could not be decoded: every pending base stays.
    Unknown,
    /// The MemWAL's `dir_id` and its shards' compaction watermarks.
    Known(String, HashMap<Uuid, u64>),
}

fn watermarks(indices: &[IndexMetadata]) -> Watermarks {
    let Some(index) = indices
        .iter()
        .find(|index| index.name == MEM_WAL_INDEX_NAME)
    else {
        return Watermarks::NoMemWal;
    };
    let Ok(details) = load_mem_wal_index_details(index.clone()) else {
        return Watermarks::Unknown;
    };
    let watermarks = details
        .compacted_sstables
        .iter()
        .map(|sstable| (sstable.shard_id, sstable.generation))
        .collect();
    Watermarks::Known(details.dir_id, watermarks)
}

/// Whether `base` was registered for a MemWAL generation that can no longer
/// be adopted: the shard's watermark covers it, or its MemWAL was replaced or
/// removed.
fn generation_is_covered(base: &BasePath, watermarks: &Watermarks) -> bool {
    if !base.remove_when_unreferenced || !is_mem_wal_base(base) {
        return false;
    }
    let Some((dir_id, shard_id, generation)) =
        base.name.as_deref().and_then(parse_mem_wal_base_name)
    else {
        return false;
    };
    match watermarks {
        Watermarks::NoMemWal => true,
        Watermarks::Unknown => false,
        Watermarks::Known(current, _) if *current != dir_id => true,
        Watermarks::Known(_, watermarks) => watermarks
            .get(&shard_id)
            .is_some_and(|watermark| *watermark >= generation),
    }
}

/// Apply base removal to `manifest`, built from `current` and `current_indices`.
///
/// A no-op unless `current` has a flagged base or has removed one before, so a
/// table that never used compaction by reference pays nothing.
pub(super) fn finish_base_paths(
    current: &Manifest,
    current_indices: &[IndexMetadata],
    manifest: &mut Manifest,
    indices: &[IndexMetadata],
) -> Result<()> {
    let activated = current.max_allocated_base_id.is_some();
    let flagged = current
        .base_paths
        .values()
        .any(|base| base.remove_when_unreferenced);
    if !activated && !flagged {
        return Ok(());
    }
    let after = referenced_base_ids(manifest, indices);
    let mut before = None;
    if activated && after.iter().any(|id| !manifest.base_paths.contains_key(id)) {
        // Only a reference this commit introduced: a manifest that already
        // had a dangling reference must stay committable.
        let before = before.get_or_insert_with(|| referenced_base_ids(current, current_indices));
        let mut dangling = after
            .iter()
            .copied()
            .filter(|id| !manifest.base_paths.contains_key(id))
            .filter(|id| !before.contains(id) || current.base_paths.contains_key(id))
            .collect::<Vec<_>>();
        if !dangling.is_empty() {
            dangling.sort_unstable();
            return Err(Error::retryable_commit_conflict_source(
                current.version,
                format!(
                    "base paths {dangling:?} were removed by a concurrent commit at version \
                     {}; the transaction must be planned again",
                    current.version
                )
                .into(),
            ));
        }
    }

    let unreferenced = manifest
        .base_paths
        .values()
        .filter(|base| base.remove_when_unreferenced && !after.contains(&base.id))
        .map(|base| base.id)
        .collect::<Vec<_>>();
    if !unreferenced.is_empty() {
        let before = before.get_or_insert_with(|| referenced_base_ids(current, current_indices));
        let bound = manifest.base_paths.keys().copied().max();
        let mut removed = false;
        let mut covered = None;
        for id in unreferenced {
            // A base no reference has reached yet, such as one registered
            // ahead of the commit that adopts into it, stays until the
            // shard's watermark covers its generation: nothing can adopt into
            // it after that.
            let remove = before.contains(&id) || {
                let covered = covered.get_or_insert_with(|| watermarks(indices));
                generation_is_covered(&manifest.base_paths[&id], covered)
            };
            if remove {
                manifest.base_paths.remove(&id);
                removed = true;
            }
        }
        if removed && manifest.max_allocated_base_id.is_none() {
            manifest.max_allocated_base_id = bound;
        }
    }

    if manifest.max_allocated_base_id.is_some() || activated {
        let mark = [
            manifest.max_allocated_base_id,
            current.max_allocated_base_id,
            current.base_paths.keys().copied().max(),
            manifest.base_paths.keys().copied().max(),
        ]
        .into_iter()
        .flatten()
        .max();
        manifest.max_allocated_base_id = mark;
        // Feature flags were derived before this step.
        manifest.writer_feature_flags |= FLAG_NON_REUSABLE_BASE_IDS;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use lance_core::Error;
    use lance_file::version::ConcreteFileVersion;

    use super::*;
    use crate::feature_flags::{
        FLAG_MEM_WAL_GENERATION_ROOT_BASES, apply_feature_flags, ensure_can_read_manifest,
        ensure_can_write_manifest, validate_mem_wal_generation_root_base_flags,
        validate_non_reusable_base_id_flags,
    };
    use crate::format::{BasePath, DataFile, Fragment};
    use crate::system_index::mem_wal::{
        CompactedSsTable, MemWalIndexDetails, mem_wal_base_name, new_mem_wal_index_meta,
    };
    use crate::transaction::test_support::{default_build_config, sample_manifest};
    use crate::transaction::{Operation, Transaction};

    /// Base 1 is flagged and holds fragment 1's file. Base 2 is a user base
    /// holding fragment 2's file. Base 3 is flagged and not yet referenced.
    fn adopted_manifest() -> Manifest {
        let mut manifest = sample_manifest();
        let fragment = |id: u64, base_id: Option<u32>| {
            let mut fragment = Fragment::new(id);
            fragment.physical_rows = Some(10);
            let mut file = DataFile::new(
                format!("{id}.lance"),
                vec![0],
                vec![0],
                ConcreteFileVersion::V2_0,
                None,
                None,
            );
            file.base_id = base_id;
            fragment.files.push(file);
            fragment
        };
        manifest.fragments = Arc::new(vec![
            fragment(0, None),
            fragment(1, Some(1)),
            fragment(2, Some(2)),
        ]);
        manifest.max_fragment_id = Some(2);
        for base in [
            BasePath::new(
                1,
                "memory://t/_mem_wal/s/g1/data".into(),
                Some("g1".into()),
                false,
            )
            .removed_when_unreferenced(),
            BasePath::new(2, "memory://user".into(), Some("user".into()), false),
            BasePath::new(
                3,
                "memory://t/_mem_wal/s/g3/data".into(),
                Some("g3".into()),
                false,
            )
            .removed_when_unreferenced(),
        ] {
            manifest.base_paths.insert(base.id, base);
        }
        manifest
    }

    fn commit(manifest: &Manifest, operation: Operation) -> lance_core::Result<Manifest> {
        Transaction::new(manifest.version, operation, None)
            .build_manifest(Some(manifest), vec![], "tx.txn", &default_build_config())
            .map(|(manifest, _)| manifest)
    }

    fn delete(manifest: &Manifest, fragment_ids: Vec<u64>) -> Manifest {
        commit(
            manifest,
            Operation::Delete {
                updated_fragments: vec![],
                deleted_fragment_ids: fragment_ids,
                predicate: "true".into(),
            },
        )
        .unwrap()
    }

    fn register(manifest: &Manifest, path: &str) -> lance_core::Result<Manifest> {
        commit(
            manifest,
            Operation::UpdateBases {
                new_bases: vec![BasePath::new(0, path.into(), None, false)],
            },
        )
    }

    /// Binding a MemWAL generation at its root sets the writer-only flag,
    /// which stays after the base is gone.
    #[test]
    fn test_a_generation_root_base_sets_a_sticky_writer_flag() {
        let manifest = sample_manifest();
        let name = mem_wal_base_name("d1", &Uuid::new_v4(), "abc_gen_1");
        let next = commit(
            &manifest,
            Operation::UpdateBases {
                new_bases: vec![
                    BasePath::new(
                        0,
                        "memory://t/_d1_mem_wal/s/abc_gen_1".into(),
                        Some(name),
                        true,
                    )
                    .removed_when_unreferenced(),
                ],
            },
        )
        .unwrap();
        assert_ne!(
            next.writer_feature_flags & FLAG_MEM_WAL_GENERATION_ROOT_BASES,
            0
        );
        assert_eq!(
            next.reader_feature_flags & FLAG_MEM_WAL_GENERATION_ROOT_BASES,
            0
        );
        ensure_can_read_manifest(&next).unwrap();
        ensure_can_write_manifest(&next).unwrap();

        let mut removed = next.clone();
        removed.base_paths.clear();
        apply_feature_flags(&mut removed, false, false).unwrap();
        assert_ne!(
            removed.writer_feature_flags & FLAG_MEM_WAL_GENERATION_ROOT_BASES,
            0
        );

        let mut unflagged = next.clone();
        unflagged.writer_feature_flags &= !FLAG_MEM_WAL_GENERATION_ROOT_BASES;
        validate_mem_wal_generation_root_base_flags(&unflagged).unwrap_err();
        let mut reader = next;
        reader.reader_feature_flags |= FLAG_MEM_WAL_GENERATION_ROOT_BASES;
        validate_mem_wal_generation_root_base_flags(&reader).unwrap_err();
    }

    #[test]
    fn test_the_commit_dropping_the_last_reference_removes_a_flagged_base() {
        let manifest = adopted_manifest();
        assert!(manifest.max_allocated_base_id.is_none());

        let next = delete(&manifest, vec![1, 2]);
        // Base 1 lost its last reference; base 2 is a user base; base 3 was
        // never referenced, as between registering a base and adopting into it.
        assert!(!next.base_paths.contains_key(&1));
        assert!(next.base_paths.contains_key(&2));
        assert!(next.base_paths.contains_key(&3));
        assert_eq!(next.max_allocated_base_id, Some(3));
        assert_ne!(next.writer_feature_flags & FLAG_NON_REUSABLE_BASE_IDS, 0);
        assert_eq!(next.reader_feature_flags & FLAG_NON_REUSABLE_BASE_IDS, 0);
        validate_non_reusable_base_id_flags(&next).unwrap();
        ensure_can_write_manifest(&next).unwrap();

        // A commit that leaves the reference alone removes nothing.
        let next = delete(&manifest, vec![0]);
        assert_eq!(next.base_paths.len(), 3);
        assert!(next.max_allocated_base_id.is_none());
        assert_eq!(next.writer_feature_flags & FLAG_NON_REUSABLE_BASE_IDS, 0);
    }

    #[test]
    fn test_a_pending_generation_base_goes_once_the_watermark_covers_it() {
        let shard = Uuid::new_v4();
        let mut manifest = adopted_manifest();
        let pending = BasePath::new(
            4,
            format!("memory://t/_d_mem_wal/{shard}/ab_gen_3/data"),
            Some(mem_wal_base_name("d", &shard, "ab_gen_3")),
            false,
        )
        .removed_when_unreferenced();
        manifest.base_paths.insert(pending.id, pending);
        let mem_wal = |dir_id: &str, watermark: u64| {
            new_mem_wal_index_meta(
                manifest.version,
                MemWalIndexDetails {
                    dir_id: dir_id.to_string(),
                    compacted_sstables: vec![CompactedSsTable::new(shard, watermark)],
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let delete_fragment_0 = |indices: Vec<IndexMetadata>| {
            Transaction::new(
                manifest.version,
                Operation::Delete {
                    updated_fragments: vec![],
                    deleted_fragment_ids: vec![0],
                    predicate: "true".into(),
                },
                None,
            )
            .build_manifest(Some(&manifest), indices, "tx.txn", &default_build_config())
            .unwrap()
            .0
        };

        // Generation 3 can still be adopted: the plan's base stays.
        let next = delete_fragment_0(vec![mem_wal("d", 2)]);
        assert!(next.base_paths.contains_key(&4));
        assert!(next.base_paths.contains_key(&3));
        // Compacted another way, by a merge-insert compaction or another
        // compactor, or its MemWAL replaced or removed: it goes. Base 3, not a
        // MemWAL generation's, stays.
        for indices in [vec![mem_wal("d", 3)], vec![mem_wal("e", 0)], vec![]] {
            let next = delete_fragment_0(indices);
            assert!(!next.base_paths.contains_key(&4));
            assert!(next.base_paths.contains_key(&3));
            assert_eq!(next.max_allocated_base_id, Some(4));
        }
    }

    #[test]
    fn test_a_removed_base_id_is_not_allocated_again() {
        let mut manifest = adopted_manifest();
        // The highest id goes, so the smallest-free and highest-plus-one
        // allocators would both hand it out again.
        manifest.base_paths.remove(&3);
        let removed = delete(&manifest, vec![1]);
        assert!(!removed.base_paths.contains_key(&1));
        assert_eq!(removed.max_allocated_base_id, Some(2));

        let next = register(&removed, "memory://new").unwrap();
        let id = next
            .base_paths
            .values()
            .find(|base| base.path == "memory://new")
            .unwrap()
            .id;
        assert_eq!(id, 3);
        // The mark follows every id a commit binds.
        assert_eq!(next.max_allocated_base_id, Some(3));
        assert_eq!(
            BasePath::next_id(next.max_allocated_base_id, [2, 3]).unwrap(),
            4
        );
        // Before the first removal, the smallest free id is still taken.
        assert_eq!(BasePath::next_id(None, [0, 2, 3]).unwrap(), 1);
    }

    #[test]
    fn test_a_commit_referencing_a_removed_base_is_a_retryable_conflict() {
        let removed = delete(&adopted_manifest(), vec![1]);
        let mut fragment = Fragment::new(0);
        fragment.physical_rows = Some(10);
        let mut file = DataFile::new(
            "late.lance",
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
            None,
        );
        // Planned while base 1 still existed.
        file.base_id = Some(1);
        fragment.files.push(file);
        let error = commit(
            &removed,
            Operation::Append {
                fragments: vec![fragment],
            },
        )
        .unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
    }

    #[test]
    fn test_the_mark_and_writer_flag_go_together() {
        let mut manifest = delete(&adopted_manifest(), vec![1]);
        apply_feature_flags(&mut manifest, false, false).unwrap();
        assert_ne!(
            manifest.writer_feature_flags & FLAG_NON_REUSABLE_BASE_IDS,
            0
        );

        manifest.writer_feature_flags &= !FLAG_NON_REUSABLE_BASE_IDS;
        validate_non_reusable_base_id_flags(&manifest).unwrap_err();
        manifest.writer_feature_flags |= FLAG_NON_REUSABLE_BASE_IDS;
        manifest.reader_feature_flags |= FLAG_NON_REUSABLE_BASE_IDS;
        validate_non_reusable_base_id_flags(&manifest).unwrap_err();
        manifest.reader_feature_flags &= !FLAG_NON_REUSABLE_BASE_IDS;
        manifest.max_allocated_base_id = None;
        validate_non_reusable_base_id_flags(&manifest).unwrap_err();
    }
}
