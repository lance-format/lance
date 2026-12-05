// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Record which MemWAL SSTables have been compacted into the base table.

use super::Footprint;
use super::Ref;
use super::apply::ApplyState;
use crate::format::pb;
use crate::format::pb_actions;
use crate::system_index::mem_wal::{
    CompactedSsTable, MEM_WAL_INDEX_NAME, MemWalFragmentProvenance,
};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use uuid::Uuid;

/// Mark MemWAL SSTables as compacted into the base table.
///
/// The rows were already readable through the WAL, so this records where they
/// are rather than changing them. A shard's generation may only move forward,
/// and the table must already carry a MemWAL index: progress against a shard
/// nothing corroborates is rejected rather than invented.
///
/// This is the one action that edits the MemWAL system index rather than the
/// data, which is why it exists at all: the index is a segment like any other,
/// but its contents are compaction bookkeeping that no
/// [`AddIndexSegment`](super::AddIndexSegment) could express as a delta.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct UpdateCompactedSsTables {
    /// The generation each shard has been compacted through. A shard's
    /// generation must not go backwards.
    pub compacted_sstables: Vec<CompactedSsTable>,
    /// The `dir_id` of the MemWAL the operation was built for. Apply rejects
    /// the operation unless the table's MemWAL index carries it, so a
    /// compaction of a disabled or replaced MemWAL cannot commit.
    pub mem_wal_dir_id: Option<String>,
    /// The SSTable range every row of some of this operation's fragments came
    /// from, recorded in `MemWalIndexDetails::fragment_provenance`.
    pub sstable_source: Option<SsTableSource>,
}

/// The SSTable range a compaction folded into `fragments`.
#[derive(Debug, Clone, PartialEq)]
pub struct SsTableSource {
    pub shard_id: Uuid,
    pub min_generation: u64,
    /// Directory name of the oldest generation's SSTable,
    /// `{random_hash}_gen_{generation}`, which pins one MemWAL incarnation.
    pub min_sstable_path: String,
    pub max_generation: u64,
    /// Committed fragments, or ones an earlier action of the operation added.
    pub fragments: Vec<Ref>,
}

impl DeepSizeOf for SsTableSource {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.min_sstable_path.deep_size_of_children(context)
            + self.fragments.deep_size_of_children(context)
    }
}

impl UpdateCompactedSsTables {
    pub(super) fn apply(&self, state: &mut ApplyState) -> Result<()> {
        if self.compacted_sstables.is_empty()
            && self.mem_wal_dir_id.is_none()
            && self.sstable_source.is_none()
        {
            return Err(Error::invalid_input(
                "UpdateCompactedSsTables names no SSTable, MemWAL or source range, so there is \
                 nothing to record",
            ));
        }
        if let Some(dir_id) = &self.mem_wal_dir_id {
            state.check_mem_wal_dir_id(dir_id)?;
        }
        if !self.compacted_sstables.is_empty() {
            state.update_compacted_sstables(self.compacted_sstables.clone())?;
        }
        if let Some(source) = &self.sstable_source {
            let fragment_ids = source
                .fragments
                .iter()
                .map(|fragment| {
                    let id = state.resolve_fragment(*fragment)?;
                    u32::try_from(id).map_err(|_| {
                        Error::invalid_input(format!(
                            "fragment {id} does not fit the MemWAL provenance's 32-bit ids"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            state.record_mem_wal_fragment_provenance(MemWalFragmentProvenance {
                shard_id: source.shard_id,
                min_generation: source.min_generation,
                min_sstable_path: source.min_sstable_path.clone(),
                max_generation: source.max_generation,
                fragment_ids,
            })?;
        }
        Ok(())
    }

    pub(super) fn is_data_change(&self) -> bool {
        false
    }

    /// A rewrite of the whole MemWAL index. Unlike a segment joining an
    /// ordinary index, this restates the index entry outright, so a concurrent
    /// writer touching that index at all would lose what this recorded --
    /// which is what an unstated reach claims. A bare `mem_wal_dir_id` check
    /// only reads the index, but claims the same so a concurrent disable or
    /// replace cannot slip past it.
    pub(super) fn footprint(&self, footprint: &mut Footprint) {
        footprint.rewrite_index(MEM_WAL_INDEX_NAME.to_string());
    }
}

impl From<&UpdateCompactedSsTables> for pb_actions::UpdateCompactedSsTables {
    fn from(value: &UpdateCompactedSsTables) -> Self {
        Self {
            compacted_sstables: value
                .compacted_sstables
                .iter()
                .map(pb::CompactedSsTable::from)
                .collect(),
            mem_wal_dir_id: value.mem_wal_dir_id.clone(),
            sstable_source: value
                .sstable_source
                .as_ref()
                .map(|source| pb_actions::SsTableSource {
                    shard_id: Some((&source.shard_id).into()),
                    min_generation: source.min_generation,
                    min_sstable_path: source.min_sstable_path.clone(),
                    max_generation: source.max_generation,
                    fragments: source.fragments.iter().map(|f| (*f).into()).collect(),
                }),
        }
    }
}

impl TryFrom<pb_actions::UpdateCompactedSsTables> for UpdateCompactedSsTables {
    type Error = Error;

    fn try_from(message: pb_actions::UpdateCompactedSsTables) -> Result<Self> {
        let sstable_source = message
            .sstable_source
            .map(|source| -> Result<SsTableSource> {
                let shard_id = source
                    .shard_id
                    .as_ref()
                    .map(Uuid::try_from)
                    .ok_or_else(|| Error::invalid_input("SsTableSource has no shard_id"))??;
                Ok(SsTableSource {
                    shard_id,
                    min_generation: source.min_generation,
                    min_sstable_path: source.min_sstable_path,
                    max_generation: source.max_generation,
                    fragments: source
                        .fragments
                        .into_iter()
                        .map(Ref::try_from)
                        .collect::<Result<Vec<_>>>()?,
                })
            })
            .transpose()?;
        Ok(Self {
            compacted_sstables: message
                .compacted_sstables
                .into_iter()
                .map(CompactedSsTable::try_from)
                .collect::<Result<Vec<_>>>()?,
            mem_wal_dir_id: message.mem_wal_dir_id,
            sstable_source,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system_index::mem_wal::{
        MemWalIndexDetails, load_mem_wal_index_details, new_mem_wal_index_meta,
    };
    use crate::transaction::action::test_support::{
        apply_with_indices, backed_manifest, footprint,
    };
    use crate::transaction::action::{Action, AddIndexSegment, FieldRef, Ref};
    use crate::transaction::test_support::sample_index_metadata;
    use uuid::Uuid;

    fn update(sstables: Vec<(u128, u64)>) -> Action {
        Action::UpdateCompactedSsTables(UpdateCompactedSsTables {
            compacted_sstables: sstables
                .into_iter()
                .map(|(shard, generation)| {
                    CompactedSsTable::new(Uuid::from_u128(shard), generation)
                })
                .collect(),
            mem_wal_dir_id: None,
            sstable_source: None,
        })
    }

    /// The compaction progress the MemWAL index records, as (shard, generation)
    /// pairs sorted by shard.
    fn progress(indices: &[crate::format::IndexMetadata]) -> Vec<(u128, u64)> {
        let mem_wal = indices
            .iter()
            .find(|index| index.name == MEM_WAL_INDEX_NAME)
            .expect("the MemWAL index should be there");
        let details = load_mem_wal_index_details(mem_wal.clone()).unwrap();
        let mut progress = details
            .compacted_sstables
            .iter()
            .map(|sstable| (sstable.shard_id.as_u128(), sstable.generation))
            .collect::<Vec<_>>();
        progress.sort();
        progress
    }

    /// A MemWAL index recording no compaction progress yet, which recording
    /// progress requires the table to already have.
    fn empty_mem_wal_index() -> crate::format::IndexMetadata {
        new_mem_wal_index_meta(1, MemWalIndexDetails::default()).unwrap()
    }

    #[test]
    fn test_recording_progress_without_a_mem_wal_index_is_rejected() {
        let error = apply_with_indices(&backed_manifest(), vec![update(vec![(1, 7)])], Vec::new())
            .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("does not exist on this table"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_a_later_generation_supersedes_the_one_recorded_for_that_shard() {
        let manifest = backed_manifest();
        let (_, indices) = apply_with_indices(
            &manifest,
            vec![update(vec![(1, 3)])],
            vec![empty_mem_wal_index()],
        )
        .unwrap();
        let (_, indices) =
            apply_with_indices(&manifest, vec![update(vec![(1, 9)])], indices).unwrap();

        assert_eq!(progress(&indices), vec![(1, 9)]);
    }

    #[test]
    fn test_an_earlier_generation_is_rejected_rather_than_walking_a_shard_backwards() {
        let manifest = backed_manifest();
        let (_, indices) = apply_with_indices(
            &manifest,
            vec![update(vec![(1, 9)])],
            vec![empty_mem_wal_index()],
        )
        .unwrap();
        let error = apply_with_indices(&manifest, vec![update(vec![(1, 3)])], indices).unwrap_err();

        assert!(
            error.to_string().contains("Stale SSTable compaction"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_shards_are_tracked_independently() {
        let manifest = backed_manifest();
        let (_, indices) = apply_with_indices(
            &manifest,
            vec![update(vec![(1, 3)])],
            vec![empty_mem_wal_index()],
        )
        .unwrap();
        let (_, indices) =
            apply_with_indices(&manifest, vec![update(vec![(2, 5)])], indices).unwrap();

        assert_eq!(progress(&indices), vec![(1, 3), (2, 5)]);
    }

    #[test]
    fn test_recording_no_sstables_is_rejected() {
        let error = apply_with_indices(
            &backed_manifest(),
            vec![update(vec![])],
            vec![empty_mem_wal_index()],
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("names no SSTable"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_recording_progress_leaves_other_indices_alone() {
        let kept = sample_index_metadata("by_a");
        let (_, indices) = apply_with_indices(
            &backed_manifest(),
            vec![update(vec![(1, 7)])],
            vec![kept.clone(), empty_mem_wal_index()],
        )
        .unwrap();

        assert!(indices.iter().any(|index| index.uuid == kept.uuid));
    }

    #[test]
    fn test_two_writers_recording_progress_conflict() {
        let ours = footprint(vec![update(vec![(1, 3)])]);
        let theirs = footprint(vec![update(vec![(2, 5)])]);

        assert!(ours.conflicts_with(&theirs));
    }

    #[test]
    fn test_recording_progress_conflicts_with_rebuilding_the_memwal_index() {
        // Recording progress rewrites the whole MemWAL entry, so it collides
        // with a concurrent writer replacing that entry -- unlike a regular
        // index, where two writers may hold disjoint segments.
        let progress = footprint(vec![update(vec![(1, 3)])]);
        let rebuild = footprint(vec![Action::AddIndexSegment(AddIndexSegment {
            uuid: Uuid::from_u128(20),
            name: MEM_WAL_INDEX_NAME.into(),
            fields: vec![FieldRef::Committed(0)],
            covering_fields: Vec::new(),
            index_details: None,
            index_version: 1,
            covered_fragments: None,
            files: Vec::new(),
            base: None,
            created_at: None,
            dataset_version: None,
            data_change: true,
        })]);

        assert!(progress.conflicts_with(&rebuild));
        assert!(rebuild.conflicts_with(&progress));
    }

    #[test]
    fn test_recording_progress_does_not_conflict_with_an_ordinary_index() {
        let progress = footprint(vec![update(vec![(1, 3)])]);
        let segment = footprint(vec![Action::AddIndexSegment(AddIndexSegment {
            uuid: Uuid::from_u128(21),
            name: "by_a".into(),
            fields: vec![FieldRef::Committed(0)],
            covering_fields: Vec::new(),
            index_details: None,
            index_version: 1,
            covered_fragments: Some(vec![Ref::Committed(0)]),
            files: Vec::new(),
            base: None,
            created_at: None,
            dataset_version: None,
            data_change: false,
        })]);

        assert!(!progress.conflicts_with(&segment));
        assert!(!segment.conflicts_with(&progress));
    }
}
