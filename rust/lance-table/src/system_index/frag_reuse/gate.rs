// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The write gate of a table carrying a tagged fragment reuse history.
//!
//! Every commit entrance (`CommitBuilder`, `apply_commit`, detached commits,
//! retries) funnels through `Transaction::prepare_indices`, which runs
//! [`classify`] once per attempt before anything is derived from the index
//! list (and the builder runs it again as its own chokepoint). The
//! classifier names why an operation is admitted, so that every `Operation`
//! variant has a stated verdict for every table state, and refuses with a
//! reason that says what to do instead.

use super::FRAG_REUSE_INDEX_NAME;
use super::metadata::{is_tagged, uses_tagged_fri};
use crate::format::{IndexMetadata, Manifest};
use crate::system_index::mem_wal::MEM_WAL_INDEX_NAME;
use crate::transaction::{FragReuseUpdate, Operation};
use lance_core::{Error, Result};
use roaring::RoaringBitmap;

/// Why the gate lets an operation through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    /// No tagged entry: the operation is the table's ordinary business.
    Untagged,
    /// A rewrite appending transitions: the history's own maintenance.
    AppendsTransitions,
    /// A bare rewrite of fragments no index, the entry included, covers.
    RewritesUncoveredFragments,
    /// Moves no row and rewrites no column: deletion vectors, new
    /// fragments, the schema, the config, or the whole table.
    MovesNoRows,
    /// Restore copies an earlier manifest whole; it never reaches
    /// `build_manifest`, classified here so the table is complete.
    RestoresManifest,
    /// The trim `cleanup_frag_reuse_index` derives against the current
    /// entry at commit time: exactly the entry replaced or removed.
    TrimsEntry,
    /// Creates, replaces or drops user indices; the entry is untouched.
    MaintainsUserIndices,
    /// Records MemWAL compaction progress: replaces the MemWAL system
    /// index's own entry and nothing else (no fragment, no user segment,
    /// not the history).
    MaintainsMemWalState,
    /// An action-based transaction, in any table state. Its fragment reuse
    /// actions are merged onto the current history at every attempt and apply
    /// enforces the history's rules, and no index action may name the
    /// history, so there is no snapshot here for the gate to refuse.
    AppliesActions,
}

/// Classify `operation` against the table's current state.
///
/// `frag_reuse` is what the commit path settled about the entry for this
/// attempt; `migration_next_row_id` marks the stable row id migration.
/// `Err` refuses the commit: `InvalidInput` for a malformed intent, or
/// `NotSupported` for a shape a tagged table does not admit.
pub fn classify(
    operation: &Operation,
    current_manifest: Option<&Manifest>,
    current_indices: &[IndexMetadata],
    frag_reuse: &FragReuseUpdate,
    migration_next_row_id: Option<u64>,
) -> Result<Admission> {
    let uses_tagged_fri_flag = current_manifest.is_some_and(|manifest| {
        uses_tagged_fri(
            manifest,
            current_indices
                .iter()
                .find(|index| index.name == FRAG_REUSE_INDEX_NAME),
        )
    });
    classify_with_tagged_fri_flag(
        operation,
        uses_tagged_fri_flag,
        current_indices,
        frag_reuse,
        migration_next_row_id,
    )
}

/// Manifest-free version of [`classify`] for pure logical operation
/// preparation that receives only the parent header's tagged-FRI flag bit
/// (`manifest.reader_feature_flags & FLAG_FRAGMENT_REUSE_INDEX != 0`).
pub(crate) fn classify_with_tagged_fri_flag(
    operation: &Operation,
    uses_tagged_fri_flag: bool,
    current_indices: &[IndexMetadata],
    frag_reuse: &FragReuseUpdate,
    migration_next_row_id: Option<u64>,
) -> Result<Admission> {
    if matches!(operation, Operation::CompositeOperation(_)) {
        return Ok(Admission::AppliesActions);
    }

    // A tagged entry may only reach the manifest through the commit path's
    // assembly, which merges the records the operation's entry adds onto
    // the CURRENT entry at every attempt and validates them; the assembly
    // rides in `FragReuseUpdate::Rewrite`. A tagged `frag_reuse_index`
    // arriving without one is a pre-assembled snapshot: it has bypassed
    // binding, conservation, folding and ledger validation, may be stale,
    // and splicing it would silently drop records a concurrent writer
    // appended.
    let appends_transitions = matches!(operation, Operation::Rewrite { .. })
        && matches!(frag_reuse, FragReuseUpdate::Rewrite(_));
    if let Operation::Rewrite {
        frag_reuse_index: Some(entry),
        ..
    } = operation
        && is_tagged(entry)
        && !appends_transitions
    {
        return Err(Error::invalid_input(
            "tagged fragment reuse entries must be assembled by the commit path, which \
             merges the records the entry adds onto the current entry; a pre-assembled \
             tagged snapshot bypasses validation and may splice away concurrent records",
        ));
    }

    // A `CreateIndex` touching a tagged entry is only safe in one shape:
    // the trim the maintenance path derives against the CURRENT entry at
    // commit time, exactly the FRI entry replaced (or removed outright),
    // nothing else mixed in, and the removed identity matching the entry
    // this manifest actually carries. The in-memory intent
    // (`config.tagged_frag_reuse_trim`) distinguishes that derivation from
    // a hand-built entry, whose snapshot may be stale: splicing it would
    // silently drop records a concurrent writer appended.
    let trims_tagged_entry = if let Operation::CreateIndex {
        new_indices,
        removed_indices,
        ..
    } = operation
    {
        let touches_fri = new_indices
            .iter()
            .chain(removed_indices.iter())
            .any(|idx| idx.name == FRAG_REUSE_INDEX_NAME);
        let tagged_involved = new_indices.iter().any(is_tagged)
            || removed_indices.iter().any(is_tagged)
            || (touches_fri && current_indices.iter().any(is_tagged));
        if tagged_involved {
            if !matches!(frag_reuse, FragReuseUpdate::Trim) {
                return Err(Error::invalid_input(
                    "a tagged fragment reuse entry may only be replaced or removed by \
                     the trim `cleanup_frag_reuse_index` derives against the current \
                     entry at commit time; a hand-built entry may splice away \
                     concurrent records",
                ));
            }
            let current_entry = current_indices
                .iter()
                .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME);
            let removed_matches_current = matches!(
                (removed_indices.as_slice(), current_entry),
                ([removed], Some(current))
                    if removed.name == FRAG_REUSE_INDEX_NAME && removed.uuid == current.uuid
            );
            let new_is_tagged_entry_or_empty = match new_indices.as_slice() {
                [] => true,
                [entry] => is_tagged(entry),
                _ => false,
            };
            if !removed_matches_current || !new_is_tagged_entry_or_empty {
                return Err(Error::invalid_input(
                    "a tagged fragment reuse trim must replace or remove exactly the \
                     current FRI entry and carry nothing else; the entry it removes \
                     no longer matches the current manifest, so it was derived \
                     against a stale version",
                ));
            }
        }
        tagged_involved
    } else {
        false
    };

    let replaces_entry = matches!(
        operation,
        Operation::Rewrite {
            frag_reuse_index: Some(_),
            ..
        }
    ) && !appends_transitions;
    if !current_indices.iter().any(is_tagged) {
        // The sticky flag is the final authority on the record form
        // (`uses_tagged_fri`): once a manifest carries
        // FLAG_FRAGMENT_REUSE_INDEX every fragment reuse write is tagged,
        // even after a trim removed a fully drained entry. A v0 snapshot
        // would silently downgrade the table back to whole-history
        // replacement; the commit path converts a stale v0 intent into
        // transitions before this point (`finish_rewrite`), so only a
        // writer that skipped that conversion arrives here.
        if replaces_entry && uses_tagged_fri_flag {
            return Err(Error::invalid_input(
                "a v0 fragment reuse snapshot cannot be published onto a table using \
                 the tagged fragment reuse format: the sticky feature flag makes the \
                 tagged format permanent, even after a drained entry is trimmed away, \
                 so the rewrite must append transitions instead",
            ));
        }
        return Ok(Admission::Untagged);
    }

    // The history's own maintenance operation.
    if appends_transitions {
        return Ok(Admission::AppendsTransitions);
    }
    if trims_tagged_entry {
        return Ok(Admission::TrimsEntry);
    }
    // Creating, replacing or dropping user indices leaves the tagged entry
    // untouched (it is carried through unchanged), and draining index
    // coverage onto a rewrite's destinations is exactly how tagged
    // histories become trimmable, so this shape is safe and necessary.
    // Only a `CreateIndex` touching the FRI entry needs the trim rules
    // above.
    if let Operation::CreateIndex {
        new_indices,
        removed_indices,
        ..
    } = operation
        && new_indices
            .iter()
            .chain(removed_indices.iter())
            .all(|idx| idx.name != FRAG_REUSE_INDEX_NAME)
    {
        return Ok(Admission::MaintainsUserIndices);
    }

    // A rewrite that carries neither an entry nor transition intent is still
    // safe when no current index, the entry included (its bitmap holds the
    // recorded lineage), covers any rewritten fragment: it cannot invalidate
    // stored provenance or the lineage, and bitmap maintenance is a no-op for
    // fragments no bitmap contains. Deferred compaction of never-covered data
    // commits this shape instead of growing the history with untrimmable
    // transitions. Fragment ids beyond the row-address range can never appear
    // in an index bitmap, so they are uncovered by definition. Only histories
    // this writer understands (index_version 1) qualify: a future entry
    // version may change what its bitmap means. Empty rewrites stay refused.
    if let Operation::Rewrite {
        frag_reuse_index: None,
        rewritten_indices,
        groups,
    } = operation
        && rewritten_indices.is_empty()
        && !groups.is_empty()
        && current_indices
            .iter()
            .filter(|index| index.name == FRAG_REUSE_INDEX_NAME)
            .all(|index| matches!(index.index_version, 0 | 1))
    {
        let rewritten: RoaringBitmap = groups
            .iter()
            .flat_map(|group| group.old_fragments.iter())
            .filter_map(|fragment| u32::try_from(fragment.id).ok())
            .collect();
        let fragments = || {
            groups
                .iter()
                .flat_map(|group| group.old_fragments.iter().map(|fragment| fragment.id))
                .collect::<Vec<_>>()
        };
        return match covered_bare_rewrite(&rewritten, current_indices) {
            None => Ok(Admission::RewritesUncoveredFragments),
            Some(BareRewriteRefusal::Covered { index, overlap }) => {
                Err(Error::invalid_input(format!(
                    "rewrite of fragments {:?} carries no fragment reuse transition but index \
                     {index} covers fragments {:?} of it; record a transition for the group or \
                     rebuild the index before the rewrite",
                    fragments(),
                    overlap.iter().collect::<Vec<_>>(),
                )))
            }
            Some(BareRewriteRefusal::UnknownCoverage { index }) => {
                Err(Error::invalid_input(format!(
                    "rewrite of fragments {:?} carries no fragment reuse transition and index \
                     {index} has no fragment bitmap, so its coverage is unknown; record a \
                     transition for the group or rebuild the index before the rewrite",
                    fragments(),
                )))
            }
        };
    }

    // The migration (a `Merge` committed with `migration_next_row_id`)
    // changes the domain the table's identifiers live in while a tagged
    // history records row moves, which this release does not carry across.
    // A tagged history is allowed on a table that already has stable row ids.
    if migration_next_row_id.is_some() {
        return Err(Error::not_supported(
            "stable row id migration is not supported while the table carries a tagged \
             fragment reuse history: the migration changes the table's row identifiers, and \
             carrying the recorded row moves across it is not implemented. Trim the history \
             first",
        ));
    }

    // An in-place column rewrite (an update with `fields_modified`, that is
    // `MergeInsertWriteMode::RewriteColumns`; a merge that swaps a column's
    // data file, as `alter_columns` does; a data replacement) is admitted:
    // the commit preparation withdraws every affected segment's
    // contribution (`Transaction::withdraw_in_place_rewrites`, fed by
    // `Transaction::rewritten_physical_columns`), a whole transition's
    // sources for a translating segment, so the reader scans those rows
    // until `optimize_indices` rebuilds them.
    // Creating, replacing or dropping user indices leaves the tagged entry
    // untouched (it is carried through unchanged). An index built on a
    // tagged table covers live fragments directly; one built before a
    // rewrite and rebased across it by the conflict resolver lands with its
    // provenance and translates. Only a `CreateIndex` touching the entry
    // itself has no tagged semantics here.
    if let Operation::CreateIndex {
        new_indices,
        removed_indices,
        ..
    } = operation
        && new_indices
            .iter()
            .chain(removed_indices.iter())
            .all(|idx| idx.name != FRAG_REUSE_INDEX_NAME)
    {
        return Ok(Admission::MaintainsUserIndices);
    }

    match operation {
        // Deletion vectors, new fragments, the config, the schema
        // (`retain_relevant_indices` still drops an index on a removed
        // field) or the whole table (Overwrite discards every index, the
        // entry included; the sticky flag keeps the tagged record form).
        Operation::Append { .. }
        | Operation::ReserveFragments { .. }
        | Operation::Delete { .. }
        | Operation::Update { .. }
        | Operation::UpdateConfig { .. }
        | Operation::Overwrite { .. }
        | Operation::Project { .. }
        | Operation::Merge { .. }
        | Operation::DataReplacement { .. }
        | Operation::UpdateBases { .. } => Ok(Admission::MovesNoRows),
        Operation::Restore { .. } => Ok(Admission::RestoresManifest),
        // Replaces only the MemWAL entry; fragments, user segments and the
        // history are carried through unchanged.
        Operation::UpdateMemWalState { .. } => Ok(Admission::MaintainsMemWalState),
        Operation::CompositeOperation(_) => Ok(Admission::AppliesActions),
        // A bare rewrite beside an entry of a newer version or carrying
        // rewritten indices, or a v0 snapshot, would misinterpret the
        // history; overlays, clones and base changes have no tagged
        // semantics yet. A CreateIndex reaching here touches the entry
        // without being its trim.
        Operation::Rewrite { .. }
        | Operation::CreateIndex { .. }
        | Operation::DataOverlay { .. }
        | Operation::Clone { .. }
        | Operation::Unknown { .. } => Err(Error::not_supported(
            "Tagged FRI history maintenance is not implemented for this operation; upgrade to a writer supporting tagged histories",
        )),
    }
}

/// Why a rewrite recording no transition for `rewritten` is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BareRewriteRefusal {
    /// `index`'s bitmap contains `overlap`, a subset of the rewritten fragments.
    Covered {
        index: String,
        overlap: RoaringBitmap,
    },
    /// `index` carries no bitmap; unknown coverage is not empty coverage.
    UnknownCoverage { index: String },
}

/// The bare-rewrite rule shared by the gate and the per-group check of a
/// transition-carrying rewrite: every current index bitmap, the fragment
/// reuse entry's included, must be disjoint from `rewritten`, and an index
/// without a bitmap refuses. The MemWAL entry carries no bitmap by design
/// and covers no fragment, so it is skipped. The first offending index is
/// returned.
pub fn covered_bare_rewrite(
    rewritten: &RoaringBitmap,
    indices: &[IndexMetadata],
) -> Option<BareRewriteRefusal> {
    indices
        .iter()
        .filter(|index| index.name != MEM_WAL_INDEX_NAME)
        .find_map(|index| match index.fragment_bitmap.as_ref() {
            Some(bitmap) if bitmap.is_disjoint(rewritten) => None,
            Some(bitmap) => Some(BareRewriteRefusal::Covered {
                index: index.name.clone(),
                overlap: bitmap & rewritten,
            }),
            None => Some(BareRewriteRefusal::UnknownCoverage {
                index: index.name.clone(),
            }),
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
    use crate::format::{BasePath, DataFile, Fragment};
    use crate::transaction::test_support::{
        overlay_with_field, sample_index_metadata, sample_manifest,
    };
    use crate::transaction::{DataOverlayGroup, DataReplacementGroup, RewriteGroup};
    use lance_core::datatypes::FieldId;
    use lance_file::version::ConcreteFileVersion;
    use std::collections::HashMap;
    use std::sync::Arc;

    /// What the table looks like: fragment 0 carries field 0 in `a.lance`;
    /// a tagged table also has the entry (lineage {0, 5}: fragment 5 was
    /// rewritten into fragment 0) and, optionally, a user index on field 0.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Table {
        Untagged,
        Tagged,
        /// A segment built from fragment 5, translating to fragment 0.
        TaggedWithTranslatingIndex,
        /// A segment built on fragment 0 directly.
        TaggedWithDirectIndex,
    }

    fn table(state: Table) -> (Manifest, Vec<IndexMetadata>) {
        let mut manifest = sample_manifest();
        manifest.fragments = Arc::new(vec![Fragment::new(0).with_file(
            "a.lance",
            vec![FieldId::from(0)],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
        )]);
        let mut indices = Vec::new();
        if state != Table::Untagged {
            manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
            manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
            let mut entry = sample_index_metadata(FRAG_REUSE_INDEX_NAME);
            entry.fields.clear();
            entry.fragment_bitmap = Some([0u32, 5].into_iter().collect());
            indices.push(entry);
        }
        match state {
            Table::TaggedWithTranslatingIndex => {
                let mut segment = sample_index_metadata("id_idx");
                segment.fragment_bitmap = Some([5u32].into_iter().collect());
                indices.push(segment);
            }
            Table::TaggedWithDirectIndex => indices.push(sample_index_metadata("id_idx")),
            _ => {}
        }
        (manifest, indices)
    }

    fn update(fields_modified: Vec<i32>) -> Operation {
        let mut update = crate::transaction::test_support::update_txn(vec![]);
        let Operation::Update {
            updated_fragments,
            fields_modified: modified,
            ..
        } = &mut update.operation
        else {
            unreachable!()
        };
        *updated_fragments = vec![Fragment::new(0)];
        *modified = fields_modified.into_iter().map(FieldId::from).collect();
        update.operation
    }

    fn rewrite(old: u64, frag_reuse_index: Option<IndexMetadata>) -> Operation {
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: vec![Fragment::new(old)],
                new_fragments: vec![Fragment::new(10)],
            }],
            rewritten_indices: vec![],
            frag_reuse_index,
        }
    }

    /// The tagged entry a rewrite appending transitions carries: the same
    /// entry the commit path's assembly puts in the config for that case.
    fn appended_entry() -> IndexMetadata {
        let mut entry = sample_index_metadata(FRAG_REUSE_INDEX_NAME);
        entry.fields.clear();
        entry
    }

    /// What the commit path settled for the attempt:
    /// `rewrite_appends_transitions` is the one shape whose verdict depends
    /// on the commit path having assembled the entry.
    fn frag_reuse_for(kind: &str) -> FragReuseUpdate {
        if kind == "rewrite_appends_transitions" {
            FragReuseUpdate::Rewrite(std::sync::Arc::new(
                crate::transaction::TaggedRewriteAssembly {
                    entry: appended_entry(),
                    base_entry_version: None,
                    reordered_sources: RoaringBitmap::new(),
                    undeferrable_segments: Vec::new(),
                },
            ))
        } else {
            FragReuseUpdate::None
        }
    }

    /// One sample per `Operation` variant (several for the variants whose
    /// verdict depends on their payload).
    fn sample(kind: &str, manifest: &Manifest) -> Operation {
        match kind {
            "append" => Operation::Append {
                fragments: vec![Fragment::new(1)],
            },
            "delete" => Operation::Delete {
                updated_fragments: vec![],
                deleted_fragment_ids: vec![0],
                predicate: "true".into(),
            },
            "overwrite" => Operation::Overwrite {
                fragments: vec![Fragment::new(0)],
                schema: manifest.schema.clone(),
                config_upsert_values: None,
                initial_bases: None,
            },
            "create_index" => Operation::CreateIndex {
                new_indices: vec![sample_index_metadata("new_idx")],
                removed_indices: vec![],
            },
            // Replaces the current entry by a hand-built tagged one: only the
            // trim intent may do that.
            "create_index_replacing_entry" => {
                let mut entry = sample_index_metadata(FRAG_REUSE_INDEX_NAME);
                entry.fields.clear();
                Operation::CreateIndex {
                    new_indices: vec![entry],
                    removed_indices: vec![],
                }
            }
            "rewrite_bare_covered" => rewrite(0, None),
            "rewrite_bare_uncovered" => rewrite(7, None),
            "rewrite_appends_transitions" => rewrite(0, Some(appended_entry())),
            "rewrite_v0_snapshot" => {
                let mut entry = appended_entry();
                entry.index_version = 0;
                rewrite(0, Some(entry))
            }
            "rewrite_tagged_snapshot" => rewrite(0, Some(appended_entry())),
            "data_replacement" => Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(
                    0,
                    DataFile::new(
                        "b.lance",
                        vec![FieldId::from(0)],
                        vec![0],
                        ConcreteFileVersion::V2_0,
                        None,
                        None,
                    ),
                )],
                data_change: true,
            },
            "data_overlay" => Operation::DataOverlay {
                groups: vec![DataOverlayGroup {
                    fragment_id: 0,
                    overlays: vec![overlay_with_field(0, 1)],
                }],
            },
            "merge_new_column" => Operation::Merge {
                fragments: manifest.fragments.as_ref().clone(),
                schema: manifest.schema.clone(),
                preserves_nullability: true,
            },
            "merge_rewrites_column" => Operation::Merge {
                fragments: vec![Fragment::new(0).with_file(
                    "b.lance",
                    vec![FieldId::from(0)],
                    vec![0],
                    ConcreteFileVersion::V2_0,
                    None,
                )],
                schema: manifest.schema.clone(),
                preserves_nullability: true,
            },
            "restore" => Operation::Restore { version: 1 },
            "reserve_fragments" => Operation::ReserveFragments { num_fragments: 2 },
            "update_rewrites_rows" => update(vec![]),
            "update_rewrites_column" => update(vec![0]),
            "update_rewrites_unindexed_column" => update(vec![1]),
            "project" => Operation::Project {
                schema: manifest.schema.clone(),
                preserves_nullability: true,
            },
            "update_config" => Operation::UpdateConfig {
                config_updates: None,
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: HashMap::new(),
            },
            "update_mem_wal_state" => Operation::UpdateMemWalState {
                dir_id: String::new(),
                compacted_sstables: vec![],
            },
            "clone" => Operation::Clone {
                is_shallow: true,
                ref_name: None,
                ref_version: 1,
                ref_path: "memory://source".into(),
                branch_name: None,
            },
            "update_bases" => Operation::UpdateBases {
                new_bases: vec![BasePath {
                    id: 1,
                    name: None,
                    is_dataset_root: false,
                    path: "memory://base".into(),
                }],
            },
            "composite" => Operation::CompositeOperation(
                crate::transaction::action::CompositeOperation::default(),
            ),
            _ => unreachable!("{kind}"),
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Verdict {
        Admit(Admission),
        NotSupported,
        InvalidInput,
    }

    fn verdict(result: Result<Admission>) -> Verdict {
        match result {
            Ok(admission) => Verdict::Admit(admission),
            Err(Error::NotSupported { .. }) => Verdict::NotSupported,
            Err(Error::InvalidInput { .. }) => Verdict::InvalidInput,
            Err(other) => panic!("unexpected error kind: {other}"),
        }
    }

    /// Every `Operation` variant against every table state. A new variant
    /// must add its rows here; a new state must add its column.
    #[rstest::rstest]
    // Untagged tables: everything is ordinary business, except a tagged
    // snapshot, which is malformed anywhere.
    #[case("append", Table::Untagged, Verdict::Admit(Admission::Untagged))]
    #[case("delete", Table::Untagged, Verdict::Admit(Admission::Untagged))]
    #[case("overwrite", Table::Untagged, Verdict::Admit(Admission::Untagged))]
    #[case("create_index", Table::Untagged, Verdict::Admit(Admission::Untagged))]
    #[case("create_index_replacing_entry", Table::Untagged, Verdict::InvalidInput)]
    #[case(
        "rewrite_bare_covered",
        Table::Untagged,
        Verdict::Admit(Admission::Untagged)
    )]
    #[case(
        "rewrite_v0_snapshot",
        Table::Untagged,
        Verdict::Admit(Admission::Untagged)
    )]
    #[case("rewrite_tagged_snapshot", Table::Untagged, Verdict::InvalidInput)]
    #[case(
        "data_replacement",
        Table::Untagged,
        Verdict::Admit(Admission::Untagged)
    )]
    #[case("data_overlay", Table::Untagged, Verdict::Admit(Admission::Untagged))]
    #[case(
        "merge_rewrites_column",
        Table::Untagged,
        Verdict::Admit(Admission::Untagged)
    )]
    #[case("restore", Table::Untagged, Verdict::Admit(Admission::Untagged))]
    #[case(
        "reserve_fragments",
        Table::Untagged,
        Verdict::Admit(Admission::Untagged)
    )]
    #[case(
        "update_rewrites_column",
        Table::Untagged,
        Verdict::Admit(Admission::Untagged)
    )]
    #[case("project", Table::Untagged, Verdict::Admit(Admission::Untagged))]
    #[case("update_config", Table::Untagged, Verdict::Admit(Admission::Untagged))]
    #[case(
        "update_mem_wal_state",
        Table::Untagged,
        Verdict::Admit(Admission::Untagged)
    )]
    #[case("clone", Table::Untagged, Verdict::Admit(Admission::Untagged))]
    #[case("update_bases", Table::Untagged, Verdict::Admit(Admission::Untagged))]
    // Tagged tables.
    #[case("append", Table::Tagged, Verdict::Admit(Admission::MovesNoRows))]
    #[case("delete", Table::Tagged, Verdict::Admit(Admission::MovesNoRows))]
    #[case("overwrite", Table::Tagged, Verdict::Admit(Admission::MovesNoRows))]
    #[case(
        "create_index",
        Table::Tagged,
        Verdict::Admit(Admission::MaintainsUserIndices)
    )]
    #[case("create_index_replacing_entry", Table::Tagged, Verdict::InvalidInput)]
    #[case("rewrite_bare_covered", Table::Tagged, Verdict::InvalidInput)]
    #[case(
        "rewrite_bare_uncovered",
        Table::Tagged,
        Verdict::Admit(Admission::RewritesUncoveredFragments)
    )]
    #[case(
        "rewrite_appends_transitions",
        Table::Tagged,
        Verdict::Admit(Admission::AppendsTransitions)
    )]
    #[case("rewrite_v0_snapshot", Table::Tagged, Verdict::NotSupported)]
    #[case("rewrite_tagged_snapshot", Table::Tagged, Verdict::InvalidInput)]
    #[case(
        "data_replacement",
        Table::Tagged,
        Verdict::Admit(Admission::MovesNoRows)
    )]
    #[case(
        "data_replacement",
        Table::TaggedWithDirectIndex,
        Verdict::Admit(Admission::MovesNoRows)
    )]
    #[case(
        "data_replacement",
        Table::TaggedWithTranslatingIndex,
        Verdict::Admit(Admission::MovesNoRows)
    )]
    #[case("data_overlay", Table::Tagged, Verdict::NotSupported)]
    #[case(
        "merge_new_column",
        Table::Tagged,
        Verdict::Admit(Admission::MovesNoRows)
    )]
    #[case(
        "merge_rewrites_column",
        Table::TaggedWithDirectIndex,
        Verdict::Admit(Admission::MovesNoRows)
    )]
    #[case(
        "merge_rewrites_column",
        Table::TaggedWithTranslatingIndex,
        Verdict::Admit(Admission::MovesNoRows)
    )]
    #[case("restore", Table::Tagged, Verdict::Admit(Admission::RestoresManifest))]
    #[case(
        "reserve_fragments",
        Table::Tagged,
        Verdict::Admit(Admission::MovesNoRows)
    )]
    #[case(
        "update_rewrites_rows",
        Table::TaggedWithTranslatingIndex,
        Verdict::Admit(Admission::MovesNoRows)
    )]
    #[case(
        "update_rewrites_column",
        Table::TaggedWithDirectIndex,
        Verdict::Admit(Admission::MovesNoRows)
    )]
    #[case(
        "update_rewrites_column",
        Table::TaggedWithTranslatingIndex,
        Verdict::Admit(Admission::MovesNoRows)
    )]
    #[case(
        "update_rewrites_unindexed_column",
        Table::TaggedWithTranslatingIndex,
        Verdict::Admit(Admission::MovesNoRows)
    )]
    #[case("project", Table::Tagged, Verdict::Admit(Admission::MovesNoRows))]
    #[case("update_config", Table::Tagged, Verdict::Admit(Admission::MovesNoRows))]
    #[case(
        "update_mem_wal_state",
        Table::Tagged,
        Verdict::Admit(Admission::MaintainsMemWalState)
    )]
    #[case("clone", Table::Tagged, Verdict::NotSupported)]
    #[case("update_bases", Table::Tagged, Verdict::Admit(Admission::MovesNoRows))]
    // Action-based transactions are admitted in every state; apply enforces
    // the history's rules.
    #[case(
        "composite",
        Table::Untagged,
        Verdict::Admit(Admission::AppliesActions)
    )]
    #[case("composite", Table::Tagged, Verdict::Admit(Admission::AppliesActions))]
    #[case(
        "composite",
        Table::TaggedWithDirectIndex,
        Verdict::Admit(Admission::AppliesActions)
    )]
    #[case(
        "composite",
        Table::TaggedWithTranslatingIndex,
        Verdict::Admit(Admission::AppliesActions)
    )]
    fn every_operation_has_a_verdict(
        #[case] kind: &str,
        #[case] state: Table,
        #[case] expected: Verdict,
    ) {
        let (manifest, indices) = table(state);
        let operation = sample(kind, &manifest);
        let got = verdict(classify(
            &operation,
            Some(&manifest),
            &indices,
            &frag_reuse_for(kind),
            None,
        ));
        assert_eq!(got, expected, "{kind} on {state:?}");
    }

    /// Admitting MemWAL state updates does not widen the gate: an overlay
    /// and a clone are still refused on every tagged table state.
    #[rstest::rstest]
    #[case(Table::Tagged)]
    #[case(Table::TaggedWithDirectIndex)]
    #[case(Table::TaggedWithTranslatingIndex)]
    fn overlay_and_clone_stay_refused_on_a_tagged_table(#[case] state: Table) {
        let (manifest, indices) = table(state);
        for kind in ["data_overlay", "clone"] {
            let got = verdict(classify(
                &sample(kind, &manifest),
                Some(&manifest),
                &indices,
                &frag_reuse_for(kind),
                None,
            ));
            assert_eq!(got, Verdict::NotSupported, "{kind} on {state:?}");
        }
        let got = verdict(classify(
            &sample("update_mem_wal_state", &manifest),
            Some(&manifest),
            &indices,
            &frag_reuse_for("update_mem_wal_state"),
            None,
        ));
        assert_eq!(
            got,
            Verdict::Admit(Admission::MaintainsMemWalState),
            "update_mem_wal_state on {state:?}"
        );
    }

    /// The trim intent may replace exactly the current entry, and nothing
    /// else.
    #[test]
    fn trim_replaces_exactly_the_current_entry() {
        let (manifest, indices) = table(Table::Tagged);
        let mut replacement = sample_index_metadata(FRAG_REUSE_INDEX_NAME);
        replacement.fields.clear();
        let trim = Operation::CreateIndex {
            new_indices: vec![replacement.clone()],
            removed_indices: vec![indices[0].clone()],
        };
        assert_eq!(
            classify(
                &trim,
                Some(&manifest),
                &indices,
                &FragReuseUpdate::Trim,
                None
            )
            .unwrap(),
            Admission::TrimsEntry
        );
        let stale = Operation::CreateIndex {
            new_indices: vec![replacement],
            removed_indices: vec![sample_index_metadata(FRAG_REUSE_INDEX_NAME)],
        };
        let error = classify(
            &stale,
            Some(&manifest),
            &indices,
            &FragReuseUpdate::Trim,
            None,
        )
        .unwrap_err();
        assert!(error.to_string().contains("no longer matches"), "{error}");
    }

    /// The stable row id migration is a `Merge` with the activation marker.
    /// The MemWAL entry carries no fragment bitmap by design; it is not
    /// unknown coverage, so a bare rewrite of uncovered fragments is still
    /// admitted beside it, and a covered one still refused. A user index
    /// without a bitmap remains unknown coverage.
    #[test]
    fn mem_wal_entry_without_a_bitmap_does_not_block_a_bare_rewrite() {
        let (manifest, mut indices) = table(Table::Tagged);
        let mut mem_wal = sample_index_metadata(MEM_WAL_INDEX_NAME);
        mem_wal.fields.clear();
        mem_wal.fragment_bitmap = None;
        indices.push(mem_wal);
        let classify_bare = |old: u64, indices: &[IndexMetadata]| {
            classify(
                &rewrite(old, None),
                Some(&manifest),
                indices,
                &FragReuseUpdate::None,
                None,
            )
        };
        assert_eq!(
            classify_bare(7, &indices).unwrap(),
            Admission::RewritesUncoveredFragments
        );
        let error = classify_bare(0, &indices).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(FRAG_REUSE_INDEX_NAME), "{error}");

        let mut without_bitmap = sample_index_metadata("id_idx");
        without_bitmap.fragment_bitmap = None;
        indices.push(without_bitmap);
        let error = classify_bare(7, &indices).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("id_idx"), "{error}");
        assert!(error.to_string().contains("no fragment bitmap"), "{error}");
    }

    /// A trim may delete a drained entry while the sticky flag keeps the
    /// table tagged. That state once let a composite through as untagged;
    /// it is admitted as one now, like every other state.
    #[test]
    fn composite_is_admitted_on_a_flagged_table_without_an_entry() {
        let (mut manifest, _) = table(Table::Untagged);
        manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        let got = verdict(classify(
            &sample("composite", &manifest),
            Some(&manifest),
            &[],
            &FragReuseUpdate::None,
            None,
        ));
        assert_eq!(got, Verdict::Admit(Admission::AppliesActions));
    }

    #[test]
    fn migration_is_refused_on_a_tagged_table() {
        let (manifest, indices) = table(Table::Tagged);
        let error = classify(
            &sample("merge_new_column", &manifest),
            Some(&manifest),
            &indices,
            &FragReuseUpdate::None,
            Some(100),
        )
        .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(
            error.to_string().contains("stable row id migration"),
            "{error}"
        );
        // Tagged histories are allowed on stable row id tables; only carrying
        // one across the migration is missing.
        assert!(error.to_string().contains("not implemented"), "{error}");
    }
}
