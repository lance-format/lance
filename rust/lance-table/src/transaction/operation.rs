// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The vocabulary of changes a transaction can describe.
//!
//! Each [`Operation`] variant names one kind of change and carries exactly the
//! inputs needed to apply it: the fragments to add, the fields that were
//! rewritten, the indices that were rebuilt. Applying them is
//! [`super::manifest_build`]; deciding whether two of them collide is
//! [`super::conflicts`].

use crate::format::key_existence::KeyExistenceFilter;
use crate::format::overlay::DataOverlayFile;
use crate::format::{BasePath, DataFile, Fragment, IndexFile, IndexMetadata};
use crate::rowids::version::{
    DEFAULT_ROW_VERSION, SpilledRowLineage,
    refresh_row_latest_update_meta_for_full_frag_rewrite_cols,
    refresh_row_latest_update_meta_for_partial_frag_rewrite_cols,
};
use crate::system_index::mem_wal::CompactedSsTable;
use crate::transaction::UpdateMap;
use crate::transaction::action::CompositeOperation;
use crate::transaction::action::TOMBSTONED_FIELD;
use lance_core::Result;
use lance_core::datatypes::{Field, Schema};
use lance_core::deepsize::DeepSizeOf;
use roaring::RoaringBitmap;
use std::collections::HashMap;
use std::sync::Arc;
use uuid::Uuid;

#[derive(Debug, Clone, DeepSizeOf, PartialEq)]
pub struct DataReplacementGroup(pub u64, pub DataFile);

/// Overlay files to append to a single fragment, in order (the last entry is
/// newest). The overlays are appended to the fragment's existing `overlays`
/// list rather than replacing it, so overlays written by concurrent commits are
/// preserved. Each overlay's `committed_version` is stamped to the new dataset
/// version at commit time (re-stamped on retry).
#[derive(Debug, Clone, DeepSizeOf, PartialEq)]
pub struct DataOverlayGroup {
    pub fragment_id: u64,
    pub overlays: Vec<DataOverlayFile>,
}

/// An operation on a dataset.
#[derive(Debug, Clone, DeepSizeOf)]
pub enum Operation {
    /// Adding new fragments to the dataset. The fragments contained within
    /// haven't yet been assigned a final ID.
    Append { fragments: Vec<Fragment> },
    /// Updated fragments contain those that have been modified with new deletion
    /// files. The deleted fragment IDs are those that should be removed from
    /// the manifest.
    Delete {
        updated_fragments: Vec<Fragment>,
        deleted_fragment_ids: Vec<u64>,
        predicate: String,
    },
    /// Overwrite the entire dataset with the given fragments. This is also
    /// used when initially creating a table.
    ///
    /// The fragments are newly written ones and are assigned fresh ids at commit
    /// time, continuing from the dataset's highest id ever used; the ids they
    /// arrive with are ignored.
    ///
    /// A fragment carrying a deletion file is rejected. A deletion file's path
    /// embeds the fragment id, so it cannot follow its fragment to the new id:
    /// minting a fragment and giving it a deletion file are mutually exclusive in
    /// one transaction. Use [`Self::Delete`] to commit deletions against existing
    /// fragments, or [`Self::Merge`] to change their schema.
    Overwrite {
        fragments: Vec<Fragment>,
        schema: Schema,
        config_upsert_values: Option<HashMap<String, String>>,
        initial_bases: Option<Vec<BasePath>>,
    },
    /// A new index has been created.
    CreateIndex {
        /// Segments to publish. A matching UUID replaces the old segment.
        /// Other segments of the same name remain unless explicitly removed.
        new_indices: Vec<IndexMetadata>,
        /// Segments to remove by UUID before publishing the new segments.
        removed_indices: Vec<IndexMetadata>,
    },
    /// Data is rewritten but *not* modified. This is used for things like
    /// compaction or re-ordering. Contains the old fragments and the new
    /// ones that have been replaced.
    ///
    /// This operation will modify the row addresses of existing rows and
    /// so any existing index covering a rewritten fragment will need to be
    /// remapped.
    Rewrite {
        /// Groups of fragments that have been modified
        groups: Vec<RewriteGroup>,
        /// Indices that have been updated with the new row addresses
        rewritten_indices: Vec<RewrittenIndex>,
        /// The fragment reuse index entry to be created or updated to: the
        /// complete entry the caller wants installed, that is a base entry
        /// plus this rewrite's own records.
        ///
        /// On a v0 history (`index_version` 0) it must be the entry of the dataset
        /// the rewrite is committed through plus one version; a latest entry that
        /// is neither that entry nor a trim of it is a retryable conflict.
        ///
        /// On a tagged history (`index_version` 1) the commit path does not
        /// splice this entry as it is. It works out which records the entry
        /// adds relative to the entry at the transaction's read version, so
        /// the entry must be built from that same snapshot (its
        /// `dataset_version` is the read version; an entry built from a
        /// later snapshot is refused, since it would fold other writers'
        /// records in between into this rewrite's additions). It then
        /// validates them against `groups` (binding, row conservation,
        /// deletion folding, the ledger), and merges them onto the entry
        /// current at commit, so a rewrite never overwrites history another
        /// writer recorded concurrently. A rewrite only appends: an entry
        /// that drops a recorded transition, or carries a recorded transition
        /// with different content, is refused; history is retired through
        /// the reuse index cleanup instead.
        ///
        /// In-memory only, never serialized into the transaction file: other
        /// writers' conflict decisions only need the fragment sets in
        /// `groups`, and the manifest is the durable record of the history.
        frag_reuse_index: Option<IndexMetadata>,
    },
    /// Replace the data files backing some fields of existing fragments with
    /// new files, without moving rows. Each group names a fragment and one new
    /// data file for it; a fragment can take several groups, applied in order
    /// to the fragment as it stands at commit. [`Fragment::replace_files`]
    /// says what happens to its files. Used for null column population, and
    /// by compaction to repack columns into fewer files.
    ///
    /// [`Fragment::replace_files`]: crate::format::Fragment::replace_files
    DataReplacement {
        replacements: Vec<DataReplacementGroup>,
        /// Whether the new files change any value. `false` means the values
        /// were only moved to new files (a compaction repack): indices keep
        /// their coverage of the replaced fields, overlays keep shadowing, and
        /// no row is stamped as updated.
        data_change: bool,
    },
    /// Attach overlay files to fragments, supplying new values for a subset of
    /// `(physical offset, field)` cells without rewriting the fragments' base
    /// data files. See [`DataOverlayFile`] and the Data Overlay Files
    /// specification for resolution, coverage, and versioning rules.
    DataOverlay { groups: Vec<DataOverlayGroup> },
    /// Merge a new column in
    /// 'fragments' is the final fragment list: the merged version of every existing
    /// fragment (aligned with the old one at rows) and, optionally, brand-new fragments
    /// listed after them. New fragments use id 0 (assigned a fresh id at commit time) or
    /// a pre-reserved id; either way, on stable row id datasets they are also assigned
    /// row ids at commit time, like Append. New fragments must not carry row id metadata.
    /// 'schema' is not forced to include existed columns, which means we could use Merge to drop column data
    Merge {
        fragments: Vec<Fragment>,
        schema: Schema,
        /// Set when this merge makes no nullability-affecting schema change:
        /// it introduces no field that data staged against an earlier schema
        /// could not safely omit. Without the assertion the merge conflicts
        /// with concurrent appends in either commit order, since a stale
        /// append omits new columns entirely and its rows read as null.
        preserves_nullability: bool,
    },
    /// Restore an old version of the database
    Restore { version: u64 },
    /// Reserves fragment ids for future use
    /// This can be used when row ids need to be known before a transaction
    /// has been committed.  It is used during a rewrite operation to allow
    /// indices to be remapped to the new row ids as part of the operation.
    ReserveFragments { num_fragments: u32 },

    /// Update values in the dataset.
    ///
    /// Updates are generally vertical or horizontal.
    ///
    /// A vertical update adds new rows.  In this case, the updated_fragments
    /// will only have existing rows deleted and will not have any new fields added.
    /// All new data will be contained in new_fragments.
    /// This is what is used by a merge_insert that matches the whole schema and what
    /// is used by the dataset updater.
    ///
    /// A horizontal update adds new columns.  In this case, the updated fragments
    /// may have fields removed or added.  It is even possible for a field to be tombstoned
    /// and then added back in the same update. (which is a field modification).  If any
    /// fields are modified in this way then they need to be added to the fields_modified list.
    /// This way we can correctly update the indices.
    /// This is what is used by a merge insert that does not match the whole schema.
    Update {
        /// Ids of fragments that have been moved
        removed_fragment_ids: Vec<u64>,
        /// Fragments that have been updated
        updated_fragments: Vec<Fragment>,
        /// Fragments that have been added
        new_fragments: Vec<Fragment>,
        /// The fields that have been modified
        fields_modified: Vec<u32>,
        /// MemWAL SSTables to mark as compacted after this transaction.
        compacted_sstables: Vec<CompactedSsTable>,
        /// The `dir_id` of the MemWAL `compacted_sstables` belongs to; required
        /// when it is non-empty.
        mem_wal_dir_id: Option<String>,
        /// The fields that used to judge whether to preserve the new frag's id into
        /// the frag bitmap of the specified indices.
        fields_for_preserving_frag_bitmap: Vec<u32>,
        /// The mode of update
        update_mode: Option<UpdateMode>,
        /// Optional filter for detecting conflicts on inserted row keys.
        /// Only tracks keys from INSERT operations during merge insert, not updates.
        inserted_rows_filter: Option<KeyExistenceFilter>,
        /// Physical row offsets (per fragment) that matched `update_columns` for RewriteColumns.
        /// `None` means callers did not supply offsets; `build_manifest` skips partial refresh then.
        updated_fragment_offsets: Option<UpdatedFragmentOffsets>,
    },

    /// Project to a new schema.
    Project {
        schema: Schema,
        /// Set when this projection makes no nullability-affecting schema
        /// change, as a rename or a drop does not. A nullability tightening
        /// must not set this: its producer proved the claim by scanning at its
        /// read version, so a concurrent write can falsify it and the
        /// projection conflicts with value-writes in either commit order.
        preserves_nullability: bool,
    },

    /// Update the dataset configuration and metadata.
    ///
    /// Schema or field metadata updates conflict with a concurrent
    /// [`Self::Merge`] or [`Self::Project`] in either commit order. Merge and
    /// Project carry complete schema state from their read version, so rebasing
    /// the operations could discard metadata installed by the other transaction.
    UpdateConfig {
        config_updates: Option<UpdateMap>,
        table_metadata_updates: Option<UpdateMap>,
        schema_metadata_updates: Option<UpdateMap>,
        field_metadata_updates: HashMap<i32, UpdateMap>,
    },
    /// Update SSTable compaction progress in the MemWAL index.
    ///
    /// This is used during merge-insert to atomically record which
    /// SSTables have been compacted into the base table.
    UpdateMemWalState {
        compacted_sstables: Vec<CompactedSsTable>,
        /// The `dir_id` of the MemWAL this update was built for; rejected with
        /// [`lance_core::Error::StaleMemWal`] unless the manifest carries it.
        dir_id: String,
    },

    /// Clone a dataset.
    ///
    /// Only a shallow clone can be committed through `CommitBuilder`. A deep
    /// clone (`is_shallow = false`) must copy the source files first, so
    /// committing one returns an invalid input error; use
    /// `Dataset::deep_clone` instead.
    Clone {
        is_shallow: bool,
        ref_name: Option<String>,
        ref_version: u64,
        ref_path: String,
        branch_name: Option<String>,
    },

    // Update base paths in the dataset (currently only supports adding new bases).
    UpdateBases {
        /// The new base paths to add to the manifest.
        new_bases: Vec<BasePath>,
    },

    /// An operation written by a newer version of Lance that this version does
    /// not recognize. It can be read but never re-encoded or committed, and it
    /// is assumed to conflict with everything.
    #[non_exhaustive]
    Unknown {},

    /// A Transaction V2 operation: an ordered list of granular actions that
    /// commit atomically as one manifest change.
    ///
    /// Unlike the variants above, this one is not a single named change -- it is
    /// the composable form the others decompose into. See
    /// [`super::action`] for the vocabulary and its stability caveats.
    CompositeOperation(CompositeOperation),
}

#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub enum UpdateMode {
    /// rows are deleted in current fragments and rewritten in new fragments.
    /// This is most optimal when the majority of columns are being rewritten
    /// or only a few rows are being updated.
    RewriteRows,

    /// within each fragment, columns are fully rewritten and inserted as new data files.
    /// Old versions of columns are tombstoned. This is most optimal when most rows are affected
    /// but a small subset of columns are affected.
    RewriteColumns,
}

/// Matched physical row offsets per fragment for a partial [`UpdateMode::RewriteColumns`] update.
///
/// Used with stable row IDs so `build_manifest` can refresh row-level version
/// metadata only for rows that were rewritten.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct UpdatedFragmentOffsets(pub HashMap<u64, RoaringBitmap>);

impl DeepSizeOf for UpdatedFragmentOffsets {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.0.iter().fold(0_usize, |acc, (frag_id, bitmap)| {
            acc + frag_id.deep_size_of_children(context)
                + (bitmap.len() as usize).saturating_mul(std::mem::size_of::<u32>())
        })
    }
}

/// Physical column-rewrite output for a single existing fragment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FragmentColumnRewrite {
    pub fragment_id: u64,
    pub tombstoned_fields: Vec<i32>,
    pub added_files: Vec<DataFile>,
    /// Physical row offsets rewritten in this fragment (populated when stable row IDs are enabled).
    pub updated_row_offsets: RoaringBitmap,
    /// True when the entire deletion-free fragment was rewritten in full coverage.
    pub full_coverage: bool,
}

impl FragmentColumnRewrite {
    /// Apply field tombstones, added column files, and row-version refreshes to a legacy V1 fragment.
    pub fn apply_to_fragment(
        self,
        fragment: &mut Fragment,
        current_version: u64,
        spilled_lineage: &SpilledRowLineage,
        stable_row_ids: bool,
    ) -> Result<()> {
        if !self.tombstoned_fields.is_empty() {
            for data_file in &mut fragment.files {
                if !data_file
                    .fields
                    .iter()
                    .any(|field| self.tombstoned_fields.contains(field))
                {
                    continue;
                }
                let new_fields: Arc<[i32]> = data_file
                    .fields
                    .iter()
                    .map(|field| {
                        if self.tombstoned_fields.contains(field) {
                            TOMBSTONED_FIELD
                        } else {
                            *field
                        }
                    })
                    .collect::<Vec<_>>()
                    .into();
                data_file.fields = new_fields;
            }
        }
        fragment.files.extend(self.added_files);

        if stable_row_ids {
            if self.full_coverage {
                refresh_row_latest_update_meta_for_full_frag_rewrite_cols(
                    fragment,
                    current_version,
                )?;
            } else if !self.updated_row_offsets.is_empty() {
                let updated_offsets: Vec<usize> = self
                    .updated_row_offsets
                    .iter()
                    .map(|offset| offset as usize)
                    .collect();
                refresh_row_latest_update_meta_for_partial_frag_rewrite_cols(
                    fragment,
                    &updated_offsets,
                    current_version,
                    DEFAULT_ROW_VERSION,
                    spilled_lineage,
                )?;
            }
        }

        Ok(())
    }
}

impl std::fmt::Display for Operation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Append { .. } => write!(f, "Append"),
            Self::Delete { .. } => write!(f, "Delete"),
            Self::Overwrite { .. } => write!(f, "Overwrite"),
            Self::CreateIndex { .. } => write!(f, "CreateIndex"),
            Self::Rewrite { .. } => write!(f, "Rewrite"),
            Self::Merge { .. } => write!(f, "Merge"),
            Self::Restore { .. } => write!(f, "Restore"),
            Self::ReserveFragments { .. } => write!(f, "ReserveFragments"),
            Self::Update { .. } => write!(f, "Update"),
            Self::Project { .. } => write!(f, "Project"),
            Self::UpdateConfig { .. } => write!(f, "UpdateConfig"),
            Self::DataReplacement { .. } => write!(f, "DataReplacement"),
            Self::DataOverlay { .. } => write!(f, "DataOverlay"),
            Self::Unknown { .. } => write!(f, "Unknown"),
            Self::Clone { .. } => write!(f, "Clone"),
            Self::UpdateMemWalState { .. } => write!(f, "UpdateMemWalState"),
            Self::UpdateBases { .. } => write!(f, "UpdateBases"),
            Self::CompositeOperation(_) => write!(f, "CompositeOperation"),
        }
    }
}

/// What the commit path assembled for a rewrite on a tagged fragment reuse
/// history: the complete entry to install, merged against the manifest the
/// commit attempt builds on. Supplied through
/// [`FragReuseUpdate::Rewrite`](crate::transaction::FragReuseUpdate) on the
/// prepared index list once per attempt, while the operation's
/// `frag_reuse_index` stays what the caller supplied, so every retry works
/// from the same intent.
#[derive(Debug, Clone)]
pub struct TaggedRewriteAssembly {
    /// The entry to install, assembled against the manifest being built.
    pub entry: IndexMetadata,
    /// `dataset_version` of the entry the assembly appended onto (`None`
    /// when this rewrite creates the entry). The manifest build refuses the
    /// splice when the manifest's entry is a different one.
    pub base_entry_version: Option<u64>,
    /// The source fragments of the transitions this rewrite appended. Their
    /// rewrite groups redistribute rows, so index bitmaps keep the retired
    /// source ids as provenance instead of following the rewrite.
    pub reordered_sources: RoaringBitmap,
    /// The segments the commit layer classified as unable to translate their
    /// stored addresses through this history, by uuid. Their coverage of the
    /// rewritten sources is withdrawn in this same commit instead of being
    /// left pointing at provenance they can never translate; every other
    /// segment keeps its provenance and translates as usual. Established per
    /// attempt against the manifest the attempt builds on, like the entry
    /// itself, because a concurrent commit can add such a segment.
    pub undeferrable_segments: Vec<uuid::Uuid>,
}

impl TaggedRewriteAssembly {
    /// Bundle an assembled entry with the transitions it appended and the
    /// segments whose coverage of their sources this rewrite withdraws.
    pub fn new(
        entry: IndexMetadata,
        base_entry_version: Option<u64>,
        transitions: &[crate::format::pb::fragment_reuse_index_details::Transition],
        undeferrable_segments: Vec<uuid::Uuid>,
    ) -> lance_core::Result<Self> {
        Ok(Self {
            entry,
            base_entry_version,
            reordered_sources: reordered_sources(transitions)?,
            undeferrable_segments,
        })
    }
}

/// The union of `transitions`' source fragment ids. Rewrite groups covered
/// by this set skip index-bitmap maintenance: their bitmaps keep the retired
/// source ids as provenance.
///
/// Fragment ids in the reuse domain are bounded by the row-address fragment
/// space (u32); the ledger's digest validation is the authoritative
/// enforcement, but it only runs during entry assembly, so an out-of-range
/// id is rejected here too rather than silently truncated into an alias of
/// another fragment.
pub fn reordered_sources(
    transitions: &[crate::format::pb::fragment_reuse_index_details::Transition],
) -> lance_core::Result<RoaringBitmap> {
    transitions
        .iter()
        .flat_map(|transition| transition.sources.iter().map(|source| source.id))
        .map(|id| {
            u32::try_from(id).map_err(|_| {
                lance_core::Error::invalid_input(format!(
                    "transition source fragment id {id} is outside the row-address range"
                ))
            })
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub struct RewrittenIndex {
    pub old_id: Uuid,
    pub new_id: Uuid,
    pub new_index_details: prost_types::Any,
    pub new_index_version: u32,
    /// Files in the new index with their sizes.
    /// Empty list from older writers that didn't persist this field.
    pub new_index_files: Option<Vec<IndexFile>>,
    /// Minor version of the new segment's layout. `None` from writers that
    /// did not state one; the segment then records minor version 0.
    pub new_minor_version: Option<u32>,
}

impl DeepSizeOf for RewrittenIndex {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.new_index_details
            .type_url
            .deep_size_of_children(context)
            + self.new_index_details.value.deep_size_of_children(context)
    }
}

#[derive(Debug, Clone, DeepSizeOf)]
pub struct RewriteGroup {
    pub old_fragments: Vec<Fragment>,
    pub new_fragments: Vec<Fragment>,
}

impl PartialEq for RewriteGroup {
    fn eq(&self, other: &Self) -> bool {
        fn compare_vec<T: PartialEq>(a: &[T], b: &[T]) -> bool {
            a.len() == b.len() && a.iter().all(|f| b.contains(f))
        }
        compare_vec(&self.old_fragments, &other.old_fragments)
            && compare_vec(&self.new_fragments, &other.new_fragments)
    }
}

impl Operation {
    pub fn name(&self) -> &str {
        match self {
            Self::Append { .. } => "Append",
            Self::Delete { .. } => "Delete",
            Self::Overwrite { .. } => "Overwrite",
            Self::CreateIndex { .. } => "CreateIndex",
            Self::Rewrite { .. } => "Rewrite",
            Self::Merge { .. } => "Merge",
            Self::ReserveFragments { .. } => "ReserveFragments",
            Self::Restore { .. } => "Restore",
            Self::Update { .. } => "Update",
            Self::Project { .. } => "Project",
            Self::UpdateConfig { .. } => "UpdateConfig",
            Self::DataReplacement { .. } => "DataReplacement",
            Self::DataOverlay { .. } => "DataOverlay",
            Self::Unknown { .. } => "Unknown",
            Self::UpdateMemWalState { .. } => "UpdateMemWalState",
            Self::Clone { .. } => "Clone",
            Self::UpdateBases { .. } => "UpdateBases",
            Self::CompositeOperation(_) => "CompositeOperation",
        }
    }

    /// The fragment ids a `Rewrite` retires, in group order; empty for every
    /// other operation.
    pub fn rewritten_source_fragments(&self) -> impl Iterator<Item = u64> + '_ {
        let groups = match self {
            Self::Rewrite { groups, .. } => groups.as_slice(),
            _ => &[],
        };
        groups
            .iter()
            .flat_map(|group| group.old_fragments.iter().map(|fragment| fragment.id))
    }
}

/// Whether `merged` introduces a field that data staged against `old` cannot
/// safely omit. The first new node on each path decides: a non-nullable new
/// field beneath an existing ancestor reads as unmasked null for stale rows,
/// which do supply the ancestor, while a nullable new field masks its whole
/// subtree whatever the nullability inside, the same rule the AllNulls
/// transform enforces at the top level.
///
/// A new node under a non-nullable top-level column claims even when the node
/// itself is nullable. The reader can synthesize such a child for stale
/// fragments, so this is deliberately conservative: it keeps the
/// conflict-resolution rule independent of how the reader fills the gap.
///
/// A `Merge` whose schema introduces none may set `preserves_nullability`.
pub fn merge_introduces_required_field(old: &Schema, merged: &Schema) -> bool {
    /// (any node in `merged` is new, any first-new node is non-nullable)
    fn subtree_new_nodes(old: &[Field], merged: &[Field]) -> (bool, bool) {
        let mut any_new = false;
        let mut any_required = false;
        for field in merged {
            match old.iter().find(|o| o.name == field.name) {
                Some(old_field) => {
                    let (new, required) = subtree_new_nodes(&old_field.children, &field.children);
                    any_new |= new;
                    any_required |= required;
                }
                None => {
                    any_new = true;
                    any_required |= !field.nullable;
                }
            }
        }
        (any_new, any_required)
    }

    merged.fields.iter().any(
        |field| match old.fields.iter().find(|o| o.name == field.name) {
            Some(old_field) => {
                let (any_new, any_required) =
                    subtree_new_nodes(&old_field.children, &field.children);
                any_required || (any_new && !field.nullable)
            }
            None => !field.nullable,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::{
        DataType, Field as ArrowField, Fields as ArrowFields, Schema as ArrowSchema,
    };

    #[test]
    fn test_merge_introduces_required_field() {
        let schema = |fields: Vec<ArrowField>| Schema::try_from(&ArrowSchema::new(fields)).unwrap();
        let strukt = |name: &str, nullable: bool, children: Vec<ArrowField>| {
            ArrowField::new(
                name,
                DataType::Struct(ArrowFields::from(children)),
                nullable,
            )
        };
        let int = |name: &str, nullable: bool| ArrowField::new(name, DataType::Int32, nullable);

        let old = schema(vec![
            strukt("s", true, vec![int("a", true)]),
            strukt("r", false, vec![int("a", true)]),
        ]);
        // The first new node on each path decides, at any depth; any new node
        // under a non-nullable top-level column claims regardless.
        for (merged, expected) in [
            // A nullable new child under a non-nullable top-level column claims
            // by design, even though the reader can synthesize it.
            (
                schema(vec![
                    strukt("s", true, vec![int("a", true)]),
                    strukt("r", false, vec![int("a", true), int("b", true)]),
                ]),
                true,
            ),
            // Required new child under an existing parent: stale rows supply
            // the parent, so the child would read as unmasked null.
            (
                schema(vec![strukt(
                    "s",
                    true,
                    vec![int("a", true), int("b", false)],
                )]),
                true,
            ),
            (
                schema(vec![strukt(
                    "s",
                    true,
                    vec![int("a", true), int("b", true)],
                )]),
                false,
            ),
            // A wholly new nullable container masks its required inside.
            (
                schema(vec![
                    strukt("s", true, vec![int("a", true)]),
                    strukt("t", true, vec![int("c", false)]),
                ]),
                false,
            ),
            // Same, when the new container hangs under an existing parent.
            (
                schema(vec![strukt(
                    "s",
                    true,
                    vec![int("a", true), strukt("t", true, vec![int("c", false)])],
                )]),
                false,
            ),
            (
                schema(vec![
                    strukt("s", true, vec![int("a", true)]),
                    int("b", false),
                ]),
                true,
            ),
            (schema(vec![strukt("s", true, vec![int("a", true)])]), false),
        ] {
            assert_eq!(
                merge_introduces_required_field(&old, &merged),
                expected,
                "merged={merged:?}"
            );
        }
    }
}
