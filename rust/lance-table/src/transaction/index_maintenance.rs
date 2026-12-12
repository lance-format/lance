// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Keeping index metadata honest about what the new fragment list contains.
//!
//! An index entry claims coverage of a set of fragments and fields. Any operation
//! that rewrites data can invalidate part of that claim, so a commit has to either
//! narrow the entry's fragment bitmap, drop the fields it no longer describes, or
//! drop the index. Getting this wrong does not fail the commit -- it silently
//! returns stale rows from the index -- so each rule here is paired with a test.

use crate::format::clustering::ChangedReferences;
use crate::format::overlay::staleness::{collect_overlay_stale_frags, field_affects_index};
use crate::format::{Fragment, IndexMetadata};
use crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use crate::system_index::frag_reuse::lineage::TaggedLineage;
use crate::system_index::frag_reuse::metadata::is_tagged;
use crate::system_index::is_system_index;
use crate::transaction::{
    DataReplacementGroup, Operation, RewriteGroup, RewrittenIndex, Transaction,
};
use lance_core::datatypes::{FieldId, Schema};
use lance_core::{Error, Result};
use roaring::RoaringBitmap;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use uuid::Uuid;

/// What invalidated the coverage a withdrawal is computed for, and which
/// segments it applies to.
#[derive(Clone, Copy)]
enum Withdrawal<'a> {
    /// Every retired fragment of every non-system segment, unknown coverage
    /// included.
    AllRetired,
    /// An in-place rewrite of the listed fields per live fragment; applies to
    /// the segments indexing one of those fields.
    Columns {
        rewrites: &'a [(u64, Vec<FieldId>)],
        /// Whether to also remove live rewritten fragments directly. `false`
        /// when the caller already pruned live fragments in action order and
        /// only needs retired provenance withdrawn along the lineage.
        include_live: bool,
    },
    /// A compaction whose source fragments the listed segments cannot
    /// translate through the deferred history.
    UndeferrableSegments {
        segments: &'a [Uuid],
        rewritten: &'a RoaringBitmap,
    },
}

impl Withdrawal<'_> {
    fn reason(&self) -> &'static str {
        match self {
            Self::AllRetired => "transaction cleanup left retired provenance unverified",
            Self::Columns { .. } => "an in-place rewrite of an indexed column",
            Self::UndeferrableSegments { .. } => {
                "its type cannot translate stored addresses through the deferred history \
                 of this compaction"
            }
        }
    }
}

impl Transaction {
    /// Reject any touched logical index whose segments mix row-ID and
    /// row-address result domains.
    ///
    /// A format migration can change the result domain without changing the
    /// index type, so both V1 (`Operation::CreateIndex`) and V2
    /// (`validate_index_segment_sets`) run this check on the final segment set.
    pub(super) fn validate_index_segment_result_domains(
        indices: &[IndexMetadata],
        is_touched: impl Fn(&str) -> bool,
    ) -> std::result::Result<(), String> {
        let mut first_segments: HashMap<&str, &IndexMetadata> = HashMap::new();
        for index in indices {
            if !is_touched(index.name.as_str()) {
                continue;
            }
            if let Some(first) = first_segments.get(index.name.as_str()) {
                if first.results_are_row_addrs() != index.results_are_row_addrs() {
                    return Err(format!(
                        "Index '{}' mixes row-ID and row-address segments {} (version {}) \
                         and {} (version {}); rebuild every segment in one commit",
                        index.name,
                        first.uuid,
                        first.index_version,
                        index.uuid,
                        index.index_version,
                    ));
                }
            } else {
                first_segments.insert(index.name.as_str(), index);
            }
        }
        Ok(())
    }

    pub(super) fn register_pure_rewrite_rows_update_frags_in_indices(
        indices: &mut [IndexMetadata],
        pure_update_frag_ids: &[u64],
        original_fragment_ids: &[u64],
        fields_for_preserving_frag_bitmap: &[FieldId],
        original_overlaid_frags: &HashMap<u32, &Fragment>,
        schema: &Schema,
    ) -> Result<()> {
        if pure_update_frag_ids.is_empty() {
            return Ok(());
        }

        for index in indices.iter_mut() {
            // Only known stable row IDs can follow moved rows into a new
            // fragment. Unknown plugin domains must leave it for the scanner.
            if !index.can_follow_stable_row_ids() {
                continue;
            }
            let index_covers_modified_field =
                Self::index_depends_on_any(index, fields_for_preserving_frag_bitmap, schema);
            if index_covers_modified_field {
                continue;
            }
            let Some(fragment_bitmap) = index.fragment_bitmap.as_ref() else {
                continue;
            };

            // Check that all the original fragments containing the updated rows are covered by
            // the index. If not, some updated rows were not indexed, so we cannot index them.
            let index_covers_all_original_fragments = original_fragment_ids
                .iter()
                .all(|&fragment_id| fragment_bitmap.contains(fragment_id as u32));
            if !index_covers_all_original_fragments {
                continue;
            }

            // A rewrite materializes overlays.  If any of those overlays touched the
            // column being indexed then the rewrite will modify that column.  As a
            // result, that index will no longer cover the fragment and it does not
            // count as a pure rewrite and we must exclude it from the index's fragment
            // bitmap.
            let mut overlay_stale = RoaringBitmap::new();
            collect_overlay_stale_frags(
                index,
                original_overlaid_frags,
                &mut overlay_stale,
                schema,
            )?;
            if !overlay_stale.is_empty() {
                continue;
            }

            if let Some(fragment_bitmap) = index.fragment_bitmap.as_mut() {
                for fragment_id in pure_update_frag_ids.iter().map(|f| *f as u32) {
                    fragment_bitmap.insert(fragment_id);
                }
            }
        }
        Ok(())
    }

    /// Withdraw what an in-place column rewrite invalidates from every index
    /// on a table with a tagged fragment reuse history.
    ///
    /// The physical columns `operation` rewrites in place, per live fragment
    /// id, unexpanded: an update with `fields_modified` rewrites those
    /// fields in every updated fragment; a merge rewrites, in each fragment
    /// present in `previous_fragments`, the fields whose backing data file
    /// changed (`merge_rewritten_fields`); a data replacement that changes
    /// data rewrites the fields its new files carry, read through `schema`.
    /// Any other operation rewrites nothing. `previous_fragments` is the caller's
    /// "before" list: the current manifest's for a commit, the read
    /// version's for a rebase.
    pub fn rewritten_physical_columns(
        operation: &Operation,
        schema: &Schema,
        previous_fragments: &[Fragment],
    ) -> Vec<(u64, Vec<FieldId>)> {
        match operation {
            Operation::Update {
                updated_fragments,
                fields_modified,
                ..
            } if !fields_modified.is_empty() => updated_fragments
                .iter()
                .map(|fragment| (fragment.id, fields_modified.clone()))
                .collect(),
            Operation::Merge { fragments, .. } => {
                Self::merge_rewritten_fields(previous_fragments, fragments)
            }
            // Values that only moved to new files invalidate no index.
            Operation::DataReplacement {
                replacements,
                data_change: true,
            } => replacements
                .iter()
                .map(|DataReplacementGroup(fragment_id, new_file)| {
                    let mut fields: Vec<FieldId> = new_file
                        .schema(schema)
                        .field_ids()
                        .into_iter()
                        .chain(new_file.fields.iter().copied())
                        .filter(|field_id| field_id.get() >= 0)
                        .collect();
                    fields.sort_unstable();
                    fields.dedup();
                    (*fragment_id, fields)
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    /// The one implementation of an in-place column rewrite's effect on
    /// index coverage, shared by the commit preparation (on the list read
    /// from the current manifest) and by the conflict resolver rebasing a
    /// new index over a committed rewrite (on the index being created).
    ///
    /// `rewrites` comes from [`Self::rewritten_physical_columns`]. With a
    /// walkable tagged history (`lineage`), every rewritten field id is
    /// expanded to its descendants through `schema` (a packed struct is one
    /// physical column while an index on `s.x` records the child's id) and
    /// the coverage is withdrawn along the lineage
    /// ([`Self::withdraw_rewritten_coverage`]). Without a tagged history the
    /// rewritten fragments are pruned from every index that depends on a
    /// rewritten field: the field itself, a field nested under it, or a field
    /// containing it ([`field_affects_index`]), so a rewrite reported against
    /// a struct `s` withdraws coverage from an index on `s.x` here too.
    pub fn withdraw_in_place_rewrites(
        indices: &mut Vec<IndexMetadata>,
        rewrites: Vec<(u64, Vec<FieldId>)>,
        schema: &Schema,
        live: &RoaringBitmap,
        lineage: Option<&TaggedLineage>,
    ) {
        if rewrites.is_empty() {
            return;
        }
        match lineage {
            Some(lineage) => {
                let rewrites = Self::expand_rewritten_fields(schema, rewrites);
                Self::withdraw_rewritten_coverage(indices, Some(lineage), live, &rewrites);
            }
            None => {
                for (fragment, fields) in rewrites {
                    let Ok(fragment) = u32::try_from(fragment) else {
                        continue;
                    };
                    for index in indices.iter_mut() {
                        if Self::index_depends_on_any(index, &fields, schema)
                            && let Some(fragment_bitmap) = &mut index.fragment_bitmap
                        {
                            fragment_bitmap.remove(fragment);
                        }
                    }
                }
            }
        }
    }

    /// Withdraw only retired provenance reaching `rewrites` through `lineage`.
    ///
    /// Used by `WorkingManifest`, which already prunes live fragments as each
    /// action applies so segments added after a rebind keep their live
    /// coverage while still seeing newly added siblings during retirement.
    pub(crate) fn withdraw_retired_in_place_rewrites(
        indices: &mut Vec<IndexMetadata>,
        rewrites: Vec<(u64, Vec<FieldId>)>,
        schema: &Schema,
        live: &RoaringBitmap,
        lineage: &TaggedLineage,
    ) {
        if rewrites.is_empty() {
            return;
        }
        let rewrites = Self::expand_rewritten_fields(schema, rewrites);
        Self::withdraw_coverage(
            indices,
            Some(lineage),
            live,
            Withdrawal::Columns {
                rewrites: &rewrites,
                include_live: false,
            },
        );
    }

    /// Whether `index` depends on any of `field_ids`: one of its fields, a
    /// field nested under one of them, or a field containing one of them.
    /// Index maintenance must decide dependency on whole subtrees, never by
    /// exact id, or a change reported against a struct (or one of its
    /// children) misses an index on a related nested field.
    fn index_depends_on_any(index: &IndexMetadata, field_ids: &[FieldId], schema: &Schema) -> bool {
        let dependency_fields = index.dependency_fields();
        field_ids
            .iter()
            .filter(|field_id| field_id.get() >= 0)
            .any(|field_id| field_affects_index(*field_id, &dependency_fields, schema))
    }

    /// Expand every rewritten field id in `rewrites` to the field and all
    /// its descendants through `schema`, the form
    /// `withdraw_rewritten_coverage` compares against index fields.
    fn expand_rewritten_fields(
        schema: &Schema,
        rewrites: Vec<(u64, Vec<FieldId>)>,
    ) -> Vec<(u64, Vec<FieldId>)> {
        rewrites
            .into_iter()
            .map(|(fragment, fields)| (fragment, Self::with_descendants(schema, fields)))
            .collect()
    }

    /// `fields` plus every field nested under them, deduplicated.
    pub fn with_descendants(schema: &Schema, fields: Vec<FieldId>) -> Vec<FieldId> {
        let mut expanded = Vec::with_capacity(fields.len());
        for field_id in fields {
            expanded.push(field_id);
            if field_id.get() < 0 {
                continue;
            }
            let mut pending: Vec<&lance_core::datatypes::Field> = schema
                .field_by_id(field_id)
                .map(|field| field.children.iter().collect())
                .unwrap_or_default();
            while let Some(child) = pending.pop() {
                if child.id.get() >= 0 {
                    expanded.push(child.id);
                }
                pending.extend(child.children.iter());
            }
        }
        // Keep the ordering of the unsigned field lists carried by update transactions.
        expanded.sort_unstable_by_key(|field_id| field_id.get() as u32);
        expanded.dedup();
        expanded
    }

    /// `rewrites` lists each rewritten live fragment with the fields
    /// rewritten in it (expanded to their descendants, see
    /// [`Self::withdraw_in_place_rewrites`]). For every
    /// non-system segment that indexes one of those fields (keyed or
    /// carried), with bitmap `B`:
    /// - a rewritten fragment named in `B` is removed, as on an untagged
    ///   table;
    /// - every retired fragment `r` of `B` (not in `live`) whose rows the
    ///   history moves into the rewritten fragment (`destinations_of`,
    ///   transitively, so mixed provenance holding intermediates is
    ///   covered) is removed. The sources of one transition all reach the
    ///   same destinations, so the transition's sources go whole: the
    ///   segment derives no coverage of its destinations and those rows are
    ///   scanned until `optimize_indices` rebuilds them;
    /// - without a walkable history every retired fragment of `B` goes;
    /// - a segment without a bitmap is untouched here: commit preparation
    ///   rejects rewrites of its indexed fields when it is a user index,
    ///   because unknown coverage cannot be narrowed safely.
    ///
    /// What a withdrawal leaves is then settled per logical index name:
    /// - coverage partly left: the segment stays and serves what is left,
    ///   provided the reader will still translate it. The file keeps the
    ///   withdrawn rows; the translating load drops them (they resolve
    ///   outside the derived coverage), but a segment whose remaining
    ///   bitmap is live-only and disjoint from the history is loaded as it
    ///   is, and would serve the withdrawn retired rows raw. So when a
    ///   RETIRED fragment was withdrawn and the remainder would be loaded
    ///   as it is, the remainder is withdrawn too (the segment empties and
    ///   is rebuilt). Withdrawing only live fragments leaves the remainder
    ///   alone: rows of fragments that still exist are masked by the
    ///   ordinary per-segment ownership filter;
    /// - coverage emptied while a same-name sibling still has coverage (or
    ///   an unknown one): the segment's metadata leaves the manifest in this
    ///   commit; its files are reclaimed by the ordinary index cleanup once
    ///   no retained version references them;
    /// - coverage emptied and it is the last segment of its name: it stays
    ///   as the record of what index to build (queries never use it, since
    ///   the reader lists nothing for it; maintenance rebuilds it from the
    ///   live fragments).
    ///
    /// Every withdrawal is logged at warn level.
    pub fn withdraw_rewritten_coverage(
        indices: &mut Vec<IndexMetadata>,
        lineage: Option<&TaggedLineage>,
        live: &RoaringBitmap,
        rewrites: &[(u64, Vec<FieldId>)],
    ) {
        Self::withdraw_coverage(
            indices,
            lineage,
            live,
            Withdrawal::Columns {
                rewrites,
                include_live: true,
            },
        );
    }

    /// Withdraw, from the listed segments only, their coverage of the
    /// fragments a compaction rewrites, when the segment's type cannot
    /// translate its stored addresses through the deferred (tagged) history.
    ///
    /// The selection is by segment, not by rewritten column: a compaction
    /// rewrites no column, and which segments can defer is a per-segment
    /// capability the commit layer establishes (it has to open the index
    /// details). A deferring segment is not listed and keeps its retired
    /// provenance, which the reader translates through the history.
    ///
    /// `rewritten` is the compaction's source fragments, still live in the
    /// manifest the withdrawal is computed against; the subtraction rules,
    /// the retired-ancestor closure and the segment retirement rules are
    /// exactly [`Self::withdraw_rewritten_coverage`]'s. The index definition
    /// always stays: an emptied last segment of its name is kept as the
    /// record of what to rebuild.
    pub fn withdraw_undeferrable_rewrite_coverage(
        indices: &mut Vec<IndexMetadata>,
        lineage: Option<&TaggedLineage>,
        live: &RoaringBitmap,
        segments: &[Uuid],
        rewritten: &RoaringBitmap,
    ) {
        if segments.is_empty() || rewritten.is_empty() {
            return;
        }
        Self::withdraw_coverage(
            indices,
            lineage,
            live,
            Withdrawal::UndeferrableSegments {
                segments,
                rewritten,
            },
        );
    }

    /// Withdraw retired index provenance whose values cannot be verified after
    /// transaction cleanup. Live coverage survives when the reader can still
    /// filter out withdrawn rows; see [`Self::withdraw_rewritten_coverage`].
    /// Unknown coverage is withdrawn in full. Empty segments follow the same
    /// retirement rules as rewritten coverage, retaining the last segment as
    /// the definition to rebuild.
    ///
    /// ```
    /// # use lance_table::{format::IndexMetadata, transaction::Transaction};
    /// # use lance_table::system_index::frag_reuse::lineage::TaggedLineage;
    /// # use roaring::RoaringBitmap;
    /// # fn withdraw(indices: &mut Vec<IndexMetadata>, lineage: &TaggedLineage, live: &RoaringBitmap) {
    /// Transaction::withdraw_unverified_retired_coverage(indices, lineage, live);
    /// # }
    /// ```
    pub fn withdraw_unverified_retired_coverage(
        indices: &mut Vec<IndexMetadata>,
        lineage: &TaggedLineage,
        live: &RoaringBitmap,
    ) {
        Self::withdraw_coverage(indices, Some(lineage), live, Withdrawal::AllRetired);
    }

    /// The one withdrawal algorithm, driven by what invalidated the coverage
    /// (see [`Withdrawal`]).
    fn withdraw_coverage(
        indices: &mut Vec<IndexMetadata>,
        lineage: Option<&TaggedLineage>,
        live: &RoaringBitmap,
        withdrawal: Withdrawal<'_>,
    ) {
        let reason = withdrawal.reason();
        let mut emptied = Vec::new();
        for index in indices.iter_mut().filter(|index| !is_system_index(index)) {
            // Rewritten fragments this segment must give up, with the fields
            // selection already applied; `None` leaves the segment alone.
            let (rewritten_for_segment, include_live): (Option<Vec<u32>>, bool) = match withdrawal {
                Withdrawal::AllRetired => (None, true),
                Withdrawal::Columns {
                    rewrites,
                    include_live,
                } => {
                    let indexed: HashSet<FieldId> = index
                        .dependency_fields()
                        .iter()
                        .copied()
                        .filter(|field_id| field_id.get() >= 0)
                        .collect();
                    let rewritten: Vec<u32> = rewrites
                        .iter()
                        .filter(|(_, fields)| fields.iter().any(|field| indexed.contains(field)))
                        .filter_map(|(fragment, _)| u32::try_from(*fragment).ok())
                        .collect();
                    if rewritten.is_empty() {
                        // The segment indexes none of the rewritten columns,
                        // so no rewrite reached its rows.
                        continue;
                    }
                    (Some(rewritten), include_live)
                }
                Withdrawal::UndeferrableSegments {
                    segments,
                    rewritten,
                } => {
                    if !segments.contains(&index.uuid) {
                        continue;
                    }
                    (Some(rewritten.iter().collect()), true)
                }
            };
            let Some(bitmap) = index.fragment_bitmap.as_mut() else {
                if rewritten_for_segment.is_none() {
                    index.fragment_bitmap = Some(RoaringBitmap::new());
                    emptied.push(index.uuid);
                    log::warn!(
                        "index {} (segment {}): withdrew unknown coverage because {reason}; \
                         its rows are scanned until the index is optimized",
                        index.name,
                        index.uuid,
                    );
                }
                continue;
            };
            let retired = &*bitmap - live;
            let mut withdrawn = if let Some(rewritten_for_segment) = rewritten_for_segment {
                let rewritten_for_segment: RoaringBitmap =
                    rewritten_for_segment.into_iter().collect();
                let mut withdrawn = if include_live {
                    &*bitmap & &rewritten_for_segment
                } else {
                    RoaringBitmap::new()
                };
                // Every retired source whose rows reach any rewritten fragment
                // goes; the sources of one transition all reach the same
                // destinations, so the transition is withdrawn whole. Each
                // source is walked once and its destinations intersected with
                // the rewritten set, rather than once per rewritten fragment.
                for source in retired.iter() {
                    match lineage.and_then(|lineage| lineage.destinations_of(source)) {
                        Some(destinations) => {
                            if destinations
                                .iter()
                                .any(|destination| rewritten_for_segment.contains(*destination))
                            {
                                withdrawn.insert(source);
                            }
                        }
                        None => {
                            withdrawn.insert(source);
                        }
                    }
                }
                withdrawn
            } else {
                retired.clone()
            };
            if withdrawn.is_empty() {
                continue;
            }
            *bitmap -= &withdrawn;
            let withdrew_retired = !(&withdrawn & &retired).is_empty();
            if withdrew_retired && !bitmap.is_empty() {
                // Would the reader still translate what is left? Only a
                // bitmap naming a retired fragment or one the history
                // mentions is translated (and filtered to its derived
                // coverage); a live-only remainder the history does not
                // mention is loaded as it is, which would serve the
                // withdrawn rows the file still holds. A history that
                // cannot be walked holds transitions this build cannot
                // read, and the reader then translates every segment, so
                // the remainder is safe in that case.
                let reader_translates = !bitmap.is_subset(live)
                    || bitmap.iter().any(|fragment| {
                        lineage
                            .and_then(|lineage| lineage.mentions(fragment))
                            .unwrap_or(true)
                    });
                if !reader_translates {
                    log::warn!(
                        "index {} (segment {}): its remaining coverage {:?} would be loaded \
                         as it is while its file still holds rows of the withdrawn retired \
                         fragments; withdrawing it whole so the segment is rebuilt",
                        index.name,
                        index.uuid,
                        bitmap.iter().collect::<Vec<_>>()
                    );
                    withdrawn |= &*bitmap;
                    bitmap.clear();
                }
            }
            if bitmap.is_empty() {
                emptied.push(index.uuid);
            }
            log::warn!(
                "index {} (segment {}): withdrew {} fragment(s) of coverage because {reason}; \
                 the rows they covered are scanned until the index \
                 is optimized",
                index.name,
                index.uuid,
                withdrawn.len()
            );
        }
        Self::retire_emptied_segments(indices, &emptied);
    }

    /// Drop the metadata of every segment in `emptied` whose logical index
    /// still has another segment with coverage (or with unknown coverage).
    /// The last segment of a name is kept, empty, as the record of what to
    /// rebuild.
    fn retire_emptied_segments(indices: &mut Vec<IndexMetadata>, emptied: &[Uuid]) {
        let removable: Vec<Uuid> = emptied
            .iter()
            .copied()
            .filter(|uuid| {
                let Some(name) = indices
                    .iter()
                    .find(|index| index.uuid == *uuid)
                    .map(|index| index.name.as_str())
                else {
                    return false;
                };
                indices.iter().any(|sibling| {
                    sibling.name == name
                        && sibling.uuid != *uuid
                        && sibling
                            .fragment_bitmap
                            .as_ref()
                            .is_none_or(|bitmap| !bitmap.is_empty())
                })
            })
            .collect();
        if removable.is_empty() {
            return;
        }
        indices.retain(|index| {
            let retired = removable.contains(&index.uuid);
            if retired {
                log::info!(
                    "index {} (segment {}): every fragment of its coverage was withdrawn and a \
                     sibling segment still serves the index; the segment leaves the manifest and \
                     its files are reclaimed by index cleanup",
                    index.name,
                    index.uuid
                );
            }
            !retired
        });
    }

    /// If an operation modifies one or more fields in a fragment then we need to remove
    /// that fragment from any indices that cover one of the modified fields.
    pub fn prune_updated_fields_from_indices(
        indices: &mut [IndexMetadata],
        updated_fragments: &[Fragment],
        fields_modified: &[FieldId],
    ) {
        if fields_modified.is_empty() {
            return;
        }

        let fragment_ids = updated_fragments.iter().map(|f| f.id as u32).collect();
        Self::prune_updated_fragment_ids_from_indices(indices, &fragment_ids, fields_modified);
    }

    /// [`Self::prune_updated_fields_from_indices`] by fragment id.
    pub fn prune_updated_fragment_ids_from_indices(
        indices: &mut [IndexMetadata],
        fragment_ids: &RoaringBitmap,
        fields_modified: &[FieldId],
    ) {
        if fields_modified.is_empty() || fragment_ids.is_empty() {
            return;
        }
        // If we modified any fields in the fragments then we need to remove those fragments
        // from the index if the index covers one of those modified fields.
        // Update transactions carry unsigned field IDs on the wire. Values above
        // i32::MAX must not alias reserved negative index fields.
        let fields_modified_set = fields_modified
            .iter()
            .copied()
            .filter(|field_id| field_id.get() >= 0)
            .collect::<HashSet<_>>();
        for index in indices.iter_mut() {
            if index
                .dependency_fields()
                .iter()
                .any(|field_id| fields_modified_set.contains(field_id))
                && let Some(fragment_bitmap) = &mut index.fragment_bitmap
            {
                *fragment_bitmap -= fragment_ids;
            }
        }
    }

    /// Map each (non-tombstoned) field id in a fragment to the path of the data
    /// file that backs it.
    fn fragment_field_paths(frag: &Fragment) -> HashMap<FieldId, &str> {
        let mut map = HashMap::new();
        for file in &frag.files {
            for &field_id in file.fields.iter() {
                if field_id.get() >= 0 {
                    map.insert(field_id, file.path.as_str());
                }
            }
        }
        map
    }

    /// The columns a `Merge` rewrote in place: for each fragment present in
    /// both lists, the fields still present whose backing data file path
    /// changed. Brand-new fragments carry nothing stale.
    pub fn merge_rewritten_fields(
        prev_fragments: &[Fragment],
        new_fragments: &[Fragment],
    ) -> Vec<(u64, Vec<FieldId>)> {
        let prev_by_id: HashMap<u64, &Fragment> =
            prev_fragments.iter().map(|f| (f.id, f)).collect();
        // Only the first occurrence of a previous id is that fragment's merged
        // version; later ones are staged fragments still carrying placeholder
        // id 0, which must not be mistaken for a rewrite of fragment 0.
        let mut seen_prev_ids = HashSet::new();
        new_fragments
            .iter()
            .filter_map(|new_frag| {
                let prev = prev_by_id.get(&new_frag.id)?;
                if !seen_prev_ids.insert(new_frag.id) {
                    return None;
                }
                let prev_paths = Self::fragment_field_paths(prev);
                let new_paths = Self::fragment_field_paths(new_frag);
                let mut changed: Vec<FieldId> = prev_paths
                    .iter()
                    .filter(|(field_id, prev_path)| {
                        new_paths
                            .get(*field_id)
                            .is_some_and(|new_path| new_path != *prev_path)
                    })
                    .map(|(field_id, _)| *field_id)
                    .collect();
                changed.sort_unstable();
                (!changed.is_empty()).then_some((new_frag.id, changed))
            })
            .collect()
    }

    /// After a `Rewrite` fully compacts a fragment, its data overlays are baked
    /// into the new fragment's base data. An index built *before* one of those
    /// overlays (`overlay.committed_version > index.dataset_version`) indexed the
    /// stale pre-overlay values -- and unlike a live overlay, the compacted
    /// fragment no longer signals that staleness to the query path. Drop the
    /// group's fragments from the coverage of any index covering a field such
    /// an overlay supplied (or a field nested under or containing one, see
    /// [`field_affects_index`]), so those rows fall back to a flat scan.
    ///
    /// Both the old and the new ids are dropped: an eager remap has already
    /// moved the bitmap to the new ids, while a deferred remap leaves the old
    /// ids for the fragment reuse index to translate at load time.
    pub(super) fn prune_overlay_stale_fields_from_indices(
        indices: &mut [IndexMetadata],
        groups: &[RewriteGroup],
        schema: &Schema,
    ) {
        for group in groups {
            // field id -> newest overlay committed_version supplying that field
            let mut overlaid_field_versions: HashMap<FieldId, u64> = HashMap::new();
            for old_frag in &group.old_fragments {
                for overlay in &old_frag.overlays {
                    for &field_id in overlay.data_file.fields.iter() {
                        if field_id.get() < 0 {
                            // Tombstoned (obsolete) overlay field: supplies nothing.
                            continue;
                        }
                        let entry = overlaid_field_versions.entry(field_id).or_insert(0);
                        *entry = (*entry).max(overlay.committed_version);
                    }
                }
            }
            if overlaid_field_versions.is_empty() {
                continue;
            }

            let fragment_ids = group
                .old_fragments
                .iter()
                .chain(group.new_fragments.iter())
                .map(|f| f.id as u32)
                .collect::<Vec<_>>();
            for index in indices.iter_mut() {
                let dependency_fields = index.dependency_fields();
                let is_stale =
                    overlaid_field_versions
                        .iter()
                        .any(|(&field_id, &overlay_version)| {
                            overlay_version > index.dataset_version
                                && field_affects_index(field_id, &dependency_fields, schema)
                        });
                if is_stale && let Some(fragment_bitmap) = &mut index.fragment_bitmap {
                    for id in &fragment_ids {
                        fragment_bitmap.remove(*id);
                    }
                }
            }
        }
    }

    pub(crate) fn retain_relevant_indices(
        indices: &mut Vec<IndexMetadata>,
        schema: &Schema,
        fragments: &[Fragment],
    ) {
        let field_ids = schema
            .fields_pre_order()
            .map(|f| f.id)
            .collect::<HashSet<_>>();

        // Reserved fields never belong to the user schema, so their absence
        // does not mean a column was dropped.
        indices.retain(|existing_index| {
            existing_index
                .dependency_fields()
                .iter()
                .all(|field_id| field_id.get() < 0 || field_ids.contains(field_id))
                || is_system_index(existing_index)
        });

        let mut indices_by_name: std::collections::HashMap<String, Vec<&IndexMetadata>> =
            std::collections::HashMap::new();

        for index in indices.iter() {
            if index.name != FRAG_REUSE_INDEX_NAME {
                indices_by_name
                    .entry(index.name.clone())
                    .or_default()
                    .push(index);
            }
        }

        let mut uuids_to_keep = std::collections::HashSet::new();

        let existing_fragments = fragments
            .iter()
            .map(|f| f.id as u32)
            .collect::<RoaringBitmap>();

        // Under a tagged fragment reuse history a segment's stored bitmap is
        // its provenance (the retired source fragments it was built from),
        // not the fragments it serves: its live coverage is derived at query
        // time by translating through the history, and is empty against the
        // live fragments by construction once its sources were rewritten.
        // Measuring such a segment here would drop it. Every segment is kept
        // instead; superseded segments are pruned by the tagged maintenance
        // path, which reasons on derived coverage.
        let tagged = indices.iter().any(is_tagged);

        for (_, same_name_indices) in indices_by_name {
            if tagged {
                for index in same_name_indices {
                    uuids_to_keep.insert(index.uuid);
                }
                continue;
            }
            // Unknown coverage is not empty coverage: a segment whose bitmap is
            // missing has never been measured, and dropping it deletes an index
            // that migration could not open yet.
            let (unknown_coverage, same_name_indices): (Vec<_>, Vec<_>) = same_name_indices
                .into_iter()
                .partition(|index| index.fragment_bitmap.is_none());
            for index in unknown_coverage {
                uuids_to_keep.insert(index.uuid);
            }

            if same_name_indices.len() > 1 {
                let (empty_indices, non_empty_indices): (Vec<_>, Vec<_>) =
                    same_name_indices.iter().partition(|index| {
                        index
                            .effective_fragment_bitmap(&existing_fragments)
                            .as_ref()
                            .is_none_or(|bitmap| bitmap.is_empty())
                    });

                if non_empty_indices.is_empty() {
                    // All indices are empty -- keep only the earliest-created definition.
                    //
                    // An empty index definition is still correct: the scanner
                    // falls back to scanning unindexed fragments, and normal
                    // index maintenance rebuilds coverage once rows accrue.
                    // Dropping the definition instead would silently lose the
                    // index whenever an operation replaces every fragment it
                    // covered (e.g. a full table rewrite), leaving the dataset
                    // without its declared index.
                    //
                    // `dataset_version` is a watermark, not a creation time:
                    // merges take the minimum of their sources and remaps raise
                    // it. Order by `created_at` instead, with segments that lack
                    // one after those that have one, and break ties on the
                    // lowest `dataset_version`.
                    let mut sorted_indices = empty_indices;
                    sorted_indices.sort_by_key(|index: &&IndexMetadata| {
                        (
                            index.created_at.is_none(),
                            index.created_at,
                            index.dataset_version,
                        )
                    });

                    if let Some(oldest) = sorted_indices.first() {
                        uuids_to_keep.insert(oldest.uuid);
                    }
                } else {
                    for index in non_empty_indices {
                        uuids_to_keep.insert(index.uuid);
                    }
                }
            } else {
                // Single index whose column is still in schema: keep it, even
                // when its coverage is empty (see the all-empty note above).
                if let Some(index) = same_name_indices.first() {
                    uuids_to_keep.insert(index.uuid);
                }
            }
        }

        indices.retain(|index| {
            index.name == FRAG_REUSE_INDEX_NAME || uuids_to_keep.contains(&index.uuid)
        });
    }

    /// The rewrite groups whose index bitmaps follow the rewrite (source ids
    /// swapped for destination ids). Groups covered by the stable-partition
    /// transitions' sources are excluded: they redistribute rows, so their
    /// bitmaps keep the retired source ids as provenance and the tagged
    /// fragment reuse index entry records the row-level translation. A group
    /// must be entirely reordered or entirely order-preserving.
    pub(super) fn ordered_rewrite_groups(
        groups: &[RewriteGroup],
        reordered_sources: Option<&RoaringBitmap>,
    ) -> Result<Vec<RewriteGroup>> {
        let Some(sources) = reordered_sources else {
            return Ok(groups.to_vec());
        };
        let mut ordered = Vec::new();
        for group in groups {
            let covered = group
                .old_fragments
                .iter()
                .filter(|frag| sources.contains(frag.id as u32))
                .count();
            if covered == 0 {
                ordered.push(group.clone());
            } else if covered != group.old_fragments.len() {
                return Err(Error::invalid_input(
                    "a rewrite group mixes transition-covered and order-preserving source fragments",
                ));
            }
        }
        Ok(ordered)
    }

    pub(super) fn recalculate_fragment_bitmap(
        old: &RoaringBitmap,
        groups: &[RewriteGroup],
    ) -> Result<RoaringBitmap> {
        let mut new_bitmap = old.clone();
        for group in groups {
            let any_in_index = group
                .old_fragments
                .iter()
                .any(|frag| old.contains(frag.id as u32));
            let all_in_index = group
                .old_fragments
                .iter()
                .all(|frag| old.contains(frag.id as u32));
            // Any rewrite group may or may not be covered by the index.  However, if any fragment
            // in a rewrite group was previously covered by the index then all fragments in the rewrite
            // group must have been previously covered by the index.  plan_compaction takes care of
            // this for us so this should be safe to assume.
            if any_in_index {
                if all_in_index {
                    for frag_id in group.old_fragments.iter().map(|frag| frag.id as u32) {
                        new_bitmap.remove(frag_id);
                    }
                    new_bitmap.extend(group.new_fragments.iter().map(|frag| frag.id as u32));
                } else {
                    return Err(Error::invalid_input(
                        "The compaction plan included a rewrite group that was a split of indexed and non-indexed data",
                    ));
                }
            }
        }
        Ok(new_bitmap)
    }

    pub(super) fn handle_rewrite_indices(
        indices: &mut Vec<IndexMetadata>,
        rewritten_indices: &[RewrittenIndex],
        groups: &[RewriteGroup],
    ) -> Result<()> {
        let mut modified_indices = HashSet::new();
        for rewritten_index in rewritten_indices {
            if !modified_indices.insert(rewritten_index.old_id) {
                return Err(Error::invalid_input(format!(
                    "An invalid compaction plan must have been generated because multiple tasks modified the same index: {}",
                    rewritten_index.old_id
                )));
            }
        }

        let mut handled_new_ids = HashSet::new();
        for rewritten_index in rewritten_indices {
            if !handled_new_ids.insert(rewritten_index.new_id) {
                continue;
            }

            let replacements = rewritten_indices
                .iter()
                .filter(|candidate| candidate.new_id == rewritten_index.new_id)
                .collect::<Vec<_>>();
            if replacements.iter().any(|replacement| {
                replacement.new_index_details != rewritten_index.new_index_details
                    || replacement.new_index_version != rewritten_index.new_index_version
                    || replacement.new_index_files != rewritten_index.new_index_files
            }) {
                return Err(Error::invalid_input(format!(
                    "Compaction produced inconsistent metadata for replacement index {}",
                    rewritten_index.new_id
                )));
            }

            let old_ids = replacements
                .iter()
                .map(|replacement| replacement.old_id)
                .collect::<HashSet<_>>();
            let mut source_indices = indices
                .iter()
                .enumerate()
                .filter(|(_, index)| old_ids.contains(&index.uuid))
                .map(|(position, index)| (position, index.clone()))
                .collect::<Vec<_>>();

            // Skip indices that no longer exist (may have been removed by concurrent operation)
            if source_indices.is_empty() {
                continue;
            }
            if source_indices.len() != replacements.len() {
                return Err(Error::invalid_input(format!(
                    "Cannot partially apply merged index replacement {}: found {} of {} source segments",
                    rewritten_index.new_id,
                    source_indices.len(),
                    replacements.len()
                )));
            }

            let first_source = &source_indices[0].1;
            if source_indices.iter().any(|(_, source)| {
                source.name != first_source.name
                    || source.fields != first_source.fields
                    || source.covering_fields != first_source.covering_fields
            }) {
                return Err(Error::invalid_input(format!(
                    "Cannot merge index segments with different names or fields into {}",
                    rewritten_index.new_id
                )));
            }

            let mut old_fragment_bitmap = RoaringBitmap::new();
            for (_, source) in &source_indices {
                old_fragment_bitmap |= source.fragment_bitmap.as_ref().ok_or_else(|| {
                    Error::invalid_input(format!(
                        "Cannot rewrite index {} which did not store fragment bitmap",
                        source.uuid
                    ))
                })?;
            }

            let mut replacement = first_source.clone();
            replacement.fragment_bitmap = Some(Self::recalculate_fragment_bitmap(
                &old_fragment_bitmap,
                groups,
            )?);
            replacement.uuid = rewritten_index.new_id;
            if replacements
                .iter()
                .any(|replacement| replacement.old_id != replacement.new_id)
            {
                replacement.base_id = None;
                replacement.local_fragment_aliases.clear();
            }
            // Independent remaps preserve the source's historical metadata. Only
            // a physical merge publishes a new segment's details and version,
            // and a merged segment is a new object: it carries neither the
            // first source's clustering reference nor its metadata.
            if replacements.len() > 1 {
                replacement.index_details =
                    Some(Arc::new(rewritten_index.new_index_details.clone()));
                replacement.index_version = rewritten_index.new_index_version as i32;
                replacement.clustering_id = None;
                replacement.metadata = Default::default();
            }
            // A remapped segment has the minor version its writer stated, not
            // the one it inherited from the segment it was copied from.
            if rewritten_index.new_id != rewritten_index.old_id || replacements.len() > 1 {
                replacement.minor_version = replacements
                    .iter()
                    .map(|replacement| replacement.new_minor_version.unwrap_or(0))
                    .min()
                    .unwrap_or(0);
            }
            replacement.dataset_version = source_indices
                .iter()
                .map(|(_, source)| source.dataset_version)
                .min()
                .unwrap_or(replacement.dataset_version);
            // Update file sizes to match the new index files. When not available
            // (e.g., from older writers), clear the old file sizes to avoid
            // using stale sizes from the pre-remap index.
            replacement.files = rewritten_index.new_index_files.clone();

            source_indices.sort_by_key(|(position, _)| *position);
            let insert_at = source_indices[0].0;
            indices.retain(|index| !old_ids.contains(&index.uuid));
            indices.insert(insert_at.min(indices.len()), replacement);
        }
        Ok(())
    }

    fn duplicate_rewrite_error(version: u64, fragment_id: u64) -> Error {
        Error::commit_conflict_source(
            version,
            format!(
                "a rewrite operation attempts to replace fragment id={} more than once",
                fragment_id
            )
            .into(),
        )
    }

    pub(super) fn handle_rewrite_fragments(
        final_fragments: &mut Vec<Fragment>,
        groups: &[RewriteGroup],
        fragment_id: &mut u64,
        version: u64,
        _next_row_id: Option<&u64>,
        changed_clustering_references: &mut ChangedReferences,
    ) -> Result<()> {
        // Index fragment positions up front so each rewrite group is located in
        // O(1). Scanning and splicing/retaining the fragment list per group is
        // O(groups * fragments) and dominates commit time on manifests with
        // millions of fragments.
        let positions: HashMap<u64, usize> = final_fragments
            .iter()
            .enumerate()
            .map(|(position, fragment)| (fragment.id, position))
            .collect();

        // Contiguous groups have their new fragments spliced in at the position
        // of their first old fragment; non-contiguous groups have their new
        // fragments appended at the end.
        let mut removed = vec![false; final_fragments.len()];
        let mut replacements: HashMap<usize, Vec<Fragment>> = HashMap::new();
        let mut appended: Vec<Fragment> = Vec::new();

        for group in groups {
            let start = *positions.get(&group.old_fragments[0].id).ok_or_else(|| {
                Error::commit_conflict_source(
                    version,
                    format!(
                        "dataset does not contain a fragment a rewrite operation wants to replace: id={}",
                        group.old_fragments[0].id
                    )
                    .into(),
                )
            })?;

            let contiguous = start + group.old_fragments.len() <= final_fragments.len()
                && group
                    .old_fragments
                    .iter()
                    .enumerate()
                    .all(|(i, old)| final_fragments[start + i].id == old.id);

            let new_fragments = Self::fragments_with_ids(group.new_fragments.clone(), fragment_id)
                .collect::<Result<Vec<_>>>()?;
            // These are this commit's outputs, whichever path places them.
            for fragment in &new_fragments {
                changed_clustering_references.fragment(fragment);
            }

            // Version metadata for rewritten fragments is handled by the compaction code
            // (recalc_versions_for_rewritten_fragments) which preserves version information
            // from the original fragments. We don't modify it here.

            if contiguous {
                for (i, old_fragment) in group.old_fragments.iter().enumerate() {
                    let position = start + i;
                    if removed[position] {
                        return Err(Self::duplicate_rewrite_error(version, old_fragment.id));
                    }
                    removed[position] = true;
                }
                replacements.insert(start, new_fragments);
            } else {
                for old_fragment in group.old_fragments.iter() {
                    let position = positions.get(&old_fragment.id).ok_or_else(|| {
                        Error::commit_conflict_source(
                            version,
                            format!(
                                "dataset does not contain a fragment a rewrite operation wants to replace: id={}",
                                old_fragment.id
                            )
                            .into(),
                        )
                    })?;
                    if removed[*position] {
                        return Err(Self::duplicate_rewrite_error(version, old_fragment.id));
                    }
                    removed[*position] = true;
                }
                appended.extend(new_fragments);
            }
        }

        let mut rewritten = Vec::with_capacity(final_fragments.len() + appended.len());
        for (position, fragment) in std::mem::take(final_fragments).into_iter().enumerate() {
            if let Some(new_fragments) = replacements.remove(&position) {
                rewritten.extend(new_fragments);
            }
            if !removed[position] {
                rewritten.push(fragment);
            }
        }
        rewritten.extend(appended);
        *final_fragments = rewritten;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::overlay::staleness::{
        collect_overlay_stale_rows_for_segment, remove_overlay_stale_frags,
    };
    use crate::transaction::FragReuseUpdate;
    use crate::transaction::test_support::{
        default_build_config, overlay_with_field, sample_manifest, tagged_entry, update_txn,
    };
    use chrono::{TimeZone, Utc};
    use rstest::rstest;
    use uuid::Uuid;

    #[test]
    fn test_ordered_rewrite_groups_split_and_mixed() {
        use crate::format::pb::fragment_reuse_index_details as pb_fri;
        let group = |old_ids: &[u64], new_ids: &[u64]| RewriteGroup {
            old_fragments: old_ids.iter().map(|&id| Fragment::new(id)).collect(),
            new_fragments: new_ids.iter().map(|&id| Fragment::new(id)).collect(),
        };
        let groups = vec![group(&[0, 1], &[10]), group(&[2], &[11])];

        // No stable partition: every group takes part in bitmap maintenance.
        assert_eq!(
            Transaction::ordered_rewrite_groups(&groups, None)
                .unwrap()
                .len(),
            2
        );

        // Group [0, 1] is reordered: only group [2] remains ordered.
        let digest = |id: u64| pb_fri::FragmentDigest {
            id,
            physical_rows: 4,
            num_deleted_rows: 0,
        };
        let reordered = crate::transaction::reordered_sources(&[pb_fri::Transition {
            sources: vec![digest(0), digest(1)],
            destinations: vec![digest(10), digest(10)],
            mapping: None,
        }])
        .unwrap();
        let ordered = Transaction::ordered_rewrite_groups(&groups, Some(&reordered)).unwrap();
        assert_eq!(ordered.len(), 1);
        assert_eq!(ordered[0].old_fragments[0].id, 2);

        // A group straddling reordered and order-preserving sources is
        // rejected.
        let mixed = vec![group(&[1, 2], &[10])];
        assert!(Transaction::ordered_rewrite_groups(&mixed, Some(&reordered)).is_err());
    }

    #[test]
    fn test_rewrite_fragments() {
        let existing_fragments: Vec<Fragment> = (0..10).map(Fragment::new).collect();

        let mut final_fragments = existing_fragments;
        let rewrite_groups = vec![
            // Since these are contiguous, they will be put in the same location
            // as 1 and 2.
            RewriteGroup {
                old_fragments: vec![Fragment::new(1), Fragment::new(2)],
                // These two fragments were previously reserved
                new_fragments: vec![Fragment::new(15), Fragment::new(16)],
            },
            // These are not contiguous, so they will be inserted at the end.
            RewriteGroup {
                old_fragments: vec![Fragment::new(5), Fragment::new(8)],
                // We pretend this id was not reserved.  Does not happen in practice today
                // but we want to leave the door open.
                new_fragments: vec![Fragment::new(0)],
            },
        ];

        let mut fragment_id = 20;
        let version = 0;

        Transaction::handle_rewrite_fragments(
            &mut final_fragments,
            &rewrite_groups,
            &mut fragment_id,
            version,
            None,
            &mut ChangedReferences::default(),
        )
        .unwrap();

        assert_eq!(fragment_id, 21);

        let expected_fragments: Vec<Fragment> = vec![
            Fragment::new(0),
            Fragment::new(15),
            Fragment::new(16),
            Fragment::new(3),
            Fragment::new(4),
            Fragment::new(6),
            Fragment::new(7),
            Fragment::new(9),
            Fragment::new(20),
        ];

        assert_eq!(final_fragments, expected_fragments);
    }

    #[test]
    fn test_rewrite_fragments_missing_fragment() {
        let mut final_fragments: Vec<Fragment> = (0..4).map(Fragment::new).collect();
        let rewrite_groups = vec![RewriteGroup {
            old_fragments: vec![Fragment::new(7)],
            new_fragments: vec![Fragment::new(0)],
        }];

        let mut fragment_id = 10;
        let result = Transaction::handle_rewrite_fragments(
            &mut final_fragments,
            &rewrite_groups,
            &mut fragment_id,
            42,
            None,
            &mut ChangedReferences::default(),
        );

        let error = result.unwrap_err();
        assert!(matches!(error, Error::CommitConflict { .. }));
        assert!(error.to_string().contains("id=7"));
    }

    #[test]
    fn test_rewrite_fragments_non_contiguous_missing_fragment() {
        // The group's first old fragment (1) exists, but it is not adjacent to
        // the second old fragment (7), which does not exist. The group takes
        // the non-contiguous path, which must still error instead of silently
        // dropping fragment 7 from the rewrite.
        let mut final_fragments: Vec<Fragment> = (0..4).map(Fragment::new).collect();
        let rewrite_groups = vec![RewriteGroup {
            old_fragments: vec![Fragment::new(1), Fragment::new(7)],
            new_fragments: vec![Fragment::new(0)],
        }];

        let mut fragment_id = 10;
        let result = Transaction::handle_rewrite_fragments(
            &mut final_fragments,
            &rewrite_groups,
            &mut fragment_id,
            42,
            None,
            &mut ChangedReferences::default(),
        );

        let error = result.unwrap_err();
        assert!(matches!(error, Error::CommitConflict { .. }));
        assert!(error.to_string().contains("id=7"));
    }

    #[test]
    fn test_rewrite_fragments_past_the_end() {
        // The group's old fragments start near the end of the list and would
        // index past it if the contiguity check were not bounds-checked.
        let mut final_fragments: Vec<Fragment> = (0..4).map(Fragment::new).collect();
        let rewrite_groups = vec![RewriteGroup {
            old_fragments: vec![Fragment::new(3), Fragment::new(0)],
            new_fragments: vec![Fragment::new(10)],
        }];

        let mut fragment_id = 11;
        Transaction::handle_rewrite_fragments(
            &mut final_fragments,
            &rewrite_groups,
            &mut fragment_id,
            42,
            None,
            &mut ChangedReferences::default(),
        )
        .unwrap();

        // Non-contiguous: fragments 3 and 0 are removed, new fragment 10 is
        // appended at the end.
        let expected_fragments: Vec<Fragment> =
            vec![Fragment::new(1), Fragment::new(2), Fragment::new(10)];
        assert_eq!(final_fragments, expected_fragments);
    }

    #[test]
    fn test_rewrite_fragments_duplicate_fragment() {
        let mut final_fragments: Vec<Fragment> = (0..4).map(Fragment::new).collect();
        let rewrite_groups = vec![
            RewriteGroup {
                old_fragments: vec![Fragment::new(1), Fragment::new(2)],
                new_fragments: vec![Fragment::new(0)],
            },
            RewriteGroup {
                old_fragments: vec![Fragment::new(2), Fragment::new(3)],
                new_fragments: vec![Fragment::new(0)],
            },
        ];

        let mut fragment_id = 10;
        let result = Transaction::handle_rewrite_fragments(
            &mut final_fragments,
            &rewrite_groups,
            &mut fragment_id,
            42,
            None,
            &mut ChangedReferences::default(),
        );

        let error = result.unwrap_err();
        assert!(matches!(error, Error::CommitConflict { .. }));
        assert!(error.to_string().contains("id=2"));
    }

    #[rstest]
    #[case::missing_user_field(vec![99], false)]
    #[case::row_id(vec![crate::format::ROW_ID_FIELD_ID.get()], true)]
    #[case::unknown_reserved_field(vec![-100], true)]
    #[case::reserved_and_present_user_field(vec![-3, 1], true)]
    #[case::reserved_and_missing_user_field(vec![-3, 99], false)]
    fn test_retain_indices_removes_missing_fields(
        #[case] fields: Vec<i32>,
        #[case] is_retained: bool,
    ) {
        let schema = create_test_schema(&[1, 2]);
        let fragments = vec![Fragment::new(1), Fragment::new(2)];

        let mut indices = vec![
            create_test_index("idx1", 1, 1, Some(RoaringBitmap::from_iter([1])), false),
            create_test_index("idx2", 2, 1, Some(RoaringBitmap::from_iter([1])), false),
            create_test_index("idx3", 99, 1, Some(RoaringBitmap::from_iter([1])), false), // Field doesn't exist
        ];
        indices[2].fields = fields.into_iter().map(FieldId::from).collect();

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        assert_eq!(indices.len(), 2 + usize::from(is_retained));
        assert_eq!(indices.iter().any(|idx| idx.name == "idx3"), is_retained);
    }

    #[rstest]
    #[case::all_fields(&["s.x", "s.y", "b"], true)]
    #[case::indexed_child_dropped(&["s.y", "b"], false)]
    #[case::unindexed_sibling_dropped(&["s.x", "b"], true)]
    fn test_retain_unknown_plugin_nested_dependencies(
        #[case] retained_paths: &[&str],
        #[case] is_retained: bool,
    ) {
        let schema = create_nested_test_schema().project(retained_paths).unwrap();
        let mut index =
            create_test_index("external", 0, 1, Some(RoaringBitmap::from_iter([1])), false);
        index.fields = vec![FieldId::from(0), FieldId::from(1)];
        index.index_details = Some(Arc::new(prost_types::Any {
            type_url: "type.googleapis.com/example.ExternalIndexDetails".to_string(),
            // Generic schema maintenance must not decode plugin-specific bytes.
            value: vec![0xff],
        }));
        let mut indices = vec![index];
        Transaction::retain_relevant_indices(&mut indices, &schema, &[Fragment::new(1)]);
        assert_eq!(indices.len(), usize::from(is_retained));
    }

    #[test]
    fn test_retain_indices_keeps_system_indices() {
        use crate::system_index::mem_wal::MEM_WAL_INDEX_NAME;

        let schema = create_test_schema(&[1, 2]);
        let fragments = vec![Fragment::new(1)];

        let mut indices = vec![
            legacy_frag_reuse_index(99), // Field doesn't exist but should be kept
            create_system_index(MEM_WAL_INDEX_NAME, 99), // Field doesn't exist but should be kept
            create_test_index("regular_idx", 99, 1, Some(RoaringBitmap::new()), false), // Should be removed
        ];

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        assert_eq!(indices.len(), 2);
        assert!(indices.iter().any(|idx| idx.name == FRAG_REUSE_INDEX_NAME));
        assert!(indices.iter().any(|idx| idx.name == MEM_WAL_INDEX_NAME));
    }

    #[test]
    fn test_retain_indices_keeps_fragment_reuse_index() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1)];

        let mut indices = vec![
            legacy_frag_reuse_index(1),
            create_test_index("other_idx", 1, 1, Some(RoaringBitmap::new()), false),
        ];

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        // Fragment reuse index should always be kept
        assert!(indices.iter().any(|idx| idx.name == FRAG_REUSE_INDEX_NAME));
    }

    #[test]
    fn test_retain_single_empty_scalar_index() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1)];

        let mut indices = vec![create_test_index(
            "scalar_idx",
            1,
            1,
            Some(RoaringBitmap::new()), // Empty bitmap
            false,
        )];

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        // Single empty scalar index should be kept
        assert_eq!(indices.len(), 1);
    }

    #[test]
    fn test_retain_single_empty_vector_index_is_kept() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1)];

        let mut indices = vec![create_test_index(
            "vector_idx",
            1,
            1,
            Some(RoaringBitmap::new()), // Empty bitmap
            true,
        )];

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        // The empty definition is retained: coverage is empty but the index
        // declaration must survive operations that replace every fragment.
        assert_eq!(indices.len(), 1);
    }

    #[test]
    fn test_retain_single_nonempty_index() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1)];

        let mut scalar_indices = vec![create_test_index(
            "scalar_idx",
            1,
            1,
            Some(RoaringBitmap::from_iter([1])),
            false,
        )];

        let mut vector_indices = vec![create_test_index(
            "vector_idx",
            1,
            1,
            Some(RoaringBitmap::from_iter([1])),
            true,
        )];

        Transaction::retain_relevant_indices(&mut scalar_indices, &schema, &fragments);
        Transaction::retain_relevant_indices(&mut vector_indices, &schema, &fragments);

        // Both should be kept
        assert_eq!(scalar_indices.len(), 1);
        assert_eq!(vector_indices.len(), 1);
    }

    #[test]
    fn test_retain_single_index_with_none_bitmap() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1)];

        let mut scalar_indices = vec![create_test_index("scalar_idx", 1, 1, None, false)];
        let mut vector_indices = vec![create_test_index("vector_idx", 1, 1, None, true)];

        Transaction::retain_relevant_indices(&mut scalar_indices, &schema, &fragments);
        Transaction::retain_relevant_indices(&mut vector_indices, &schema, &fragments);

        // Both kept: a None bitmap is unknown coverage, not empty coverage, and
        // an unmeasured segment is retained regardless of index type.
        assert_eq!(scalar_indices.len(), 1);
        assert_eq!(vector_indices.len(), 1);
    }

    #[test]
    fn test_retain_unknown_coverage_alongside_nonempty_sibling() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1), Fragment::new(2)];

        let mut indices = vec![
            create_test_index("idx", 1, 1, None, false), // Coverage never measured
            create_test_index("idx", 1, 2, Some(RoaringBitmap::from_iter([2])), false),
        ];

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        // The unmeasured segment must survive its non-empty sibling: its bitmap
        // is missing because migration could not open the index, and deleting
        // the segment would take the only record of it with it.
        assert_eq!(indices.len(), 2);
        assert!(indices.iter().any(|idx| idx.fragment_bitmap.is_none()));
    }

    #[test]
    fn test_retain_multiple_empty_scalar_indices_keeps_oldest() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1)];

        let mut indices = vec![
            create_test_index("idx", 1, 3, Some(RoaringBitmap::new()), false),
            create_test_index("idx", 1, 1, Some(RoaringBitmap::new()), false), // Oldest
            create_test_index("idx", 1, 2, Some(RoaringBitmap::new()), false),
        ];

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        // Should keep only the oldest (dataset_version = 1)
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].dataset_version, 1);
    }

    #[test]
    fn test_retain_multiple_empty_vector_indices_keeps_oldest() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1)];

        let mut indices = vec![
            create_test_index("vec_idx", 1, 1, Some(RoaringBitmap::new()), true),
            create_test_index("vec_idx", 1, 2, Some(RoaringBitmap::new()), true),
            create_test_index("vec_idx", 1, 3, Some(RoaringBitmap::new()), true),
        ];

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        // Same as the scalar case: all deltas are empty, so only the oldest
        // definition survives.
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].dataset_version, 1);
    }

    #[test]
    fn test_retain_multiple_empty_indices_keeps_earliest_created() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1)];
        let at = |secs| Some(Utc.timestamp_opt(secs, 0).unwrap());

        // The lowest `dataset_version` is not the earliest-created segment
        // (e.g. a merged segment that took the minimum version of its sources).
        let mut indices = vec![
            create_test_index("idx", 1, 1, Some(RoaringBitmap::new()), false),
            create_test_index("idx", 1, 2, Some(RoaringBitmap::new()), false),
            create_test_index("idx", 1, 3, Some(RoaringBitmap::new()), false),
        ];
        indices[0].created_at = at(300);
        indices[1].created_at = None;
        indices[2].created_at = at(100);

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].dataset_version, 3);
        assert_eq!(indices[0].created_at, at(100));

        // Segments without `created_at` sort after those with one, and ties
        // go to the lowest `dataset_version`.
        let mut indices = vec![
            create_test_index("idx", 1, 1, Some(RoaringBitmap::new()), false),
            create_test_index("idx", 1, 5, Some(RoaringBitmap::new()), false),
            create_test_index("idx", 1, 4, Some(RoaringBitmap::new()), false),
        ];
        indices[0].created_at = None;
        indices[1].created_at = at(200);
        indices[2].created_at = at(200);

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].dataset_version, 4);
    }

    #[test]
    fn test_retain_mixed_empty_nonempty_keeps_nonempty() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1)];

        let mut indices = vec![
            create_test_index("idx", 1, 1, Some(RoaringBitmap::new()), false), // Empty
            create_test_index("idx", 1, 2, Some(RoaringBitmap::from_iter([1])), false), // Non-empty
            create_test_index("idx", 1, 3, Some(RoaringBitmap::new()), false), // Empty
            create_test_index("idx", 1, 4, Some(RoaringBitmap::from_iter([1])), false), // Non-empty
        ];

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        // Should keep only non-empty indices
        assert_eq!(indices.len(), 2);
        assert!(
            indices
                .iter()
                .all(|idx| idx.dataset_version == 2 || idx.dataset_version == 4)
        );
    }

    #[test]
    fn test_retain_mixed_empty_nonempty_vector_keeps_nonempty() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1)];

        let mut indices = vec![
            create_test_index("vec_idx", 1, 1, Some(RoaringBitmap::new()), true), // Empty
            create_test_index("vec_idx", 1, 2, Some(RoaringBitmap::from_iter([1])), true), // Non-empty
            create_test_index("vec_idx", 1, 3, Some(RoaringBitmap::new()), true),          // Empty
        ];

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        // Should keep only non-empty index
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].dataset_version, 2);
    }

    #[test]
    fn test_retain_fragment_bitmap_with_nonexistent_fragments() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1), Fragment::new(2)]; // Only fragments 1 and 2 exist

        let mut indices = vec![create_test_index(
            "idx",
            1,
            1,
            Some(RoaringBitmap::from_iter([1, 2, 3, 4])), // References non-existent fragments 3, 4
            false,
        )];

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        // Should still keep the index (effective bitmap will be intersection with existing)
        assert_eq!(indices.len(), 1);
        // Original bitmap should be unchanged
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([1, 2, 3, 4])
        );
    }

    #[test]
    fn test_retain_effective_empty_bitmap_single_index() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(5), Fragment::new(6)];

        // Bitmap references fragments that don't exist, so effective bitmap is empty
        let mut scalar_indices = vec![create_test_index(
            "scalar_idx",
            1,
            1,
            Some(RoaringBitmap::from_iter([1, 2, 3])),
            false,
        )];

        let mut vector_indices = vec![create_test_index(
            "vector_idx",
            1,
            1,
            Some(RoaringBitmap::from_iter([1, 2, 3])),
            true,
        )];

        Transaction::retain_relevant_indices(&mut scalar_indices, &schema, &fragments);
        Transaction::retain_relevant_indices(&mut vector_indices, &schema, &fragments);

        // Both kept: a single index whose column is still in schema is
        // retained even when its effective coverage is empty.
        assert_eq!(scalar_indices.len(), 1);
        assert_eq!(vector_indices.len(), 1);
    }

    #[test]
    fn test_retain_different_index_names() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1)];

        let mut indices = vec![
            create_test_index("idx_a", 1, 1, Some(RoaringBitmap::new()), false),
            create_test_index("idx_b", 1, 1, Some(RoaringBitmap::new()), true),
            create_test_index("idx_c", 1, 1, Some(RoaringBitmap::from_iter([1])), false),
        ];

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        // All three kept: empty definitions are retained for scalar and
        // vector indexes alike.
        assert_eq!(indices.len(), 3);
        assert!(indices.iter().any(|idx| idx.name == "idx_a"));
        assert!(indices.iter().any(|idx| idx.name == "idx_b"));
        assert!(indices.iter().any(|idx| idx.name == "idx_c"));
    }

    #[test]
    fn test_retain_empty_indices_vec() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1)];

        let mut indices: Vec<IndexMetadata> = vec![];

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        assert_eq!(indices.len(), 0);
    }

    #[test]
    fn test_retain_all_indices_removed() {
        let schema = create_test_schema(&[1]);
        let fragments = vec![Fragment::new(1)];

        let mut indices = vec![
            create_test_index("vec1", 1, 1, Some(RoaringBitmap::new()), true),
            create_test_index("vec2", 1, 1, Some(RoaringBitmap::new()), true),
            create_test_index("idx3", 99, 1, Some(RoaringBitmap::from_iter([1])), false), // Bad field
        ];

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        // Only the bad-field index is dropped; the empty vector definitions
        // are retained.
        assert_eq!(indices.len(), 2);
        assert!(!indices.iter().any(|idx| idx.name == "idx3"));
    }

    #[test]
    fn test_retain_complex_scenario() {
        let schema = create_test_schema(&[1, 2]);
        let fragments = vec![Fragment::new(1), Fragment::new(2)];

        let mut indices = vec![
            // System index - should always be kept
            legacy_frag_reuse_index(1),
            // Group "idx_a" - all empty scalars, keep oldest
            create_test_index("idx_a", 1, 3, Some(RoaringBitmap::new()), false),
            create_test_index("idx_a", 1, 1, Some(RoaringBitmap::new()), false), // Oldest
            create_test_index("idx_a", 1, 2, Some(RoaringBitmap::new()), false),
            // Group "vec_b" - all empty vectors, keep oldest definition
            create_test_index("vec_b", 1, 1, Some(RoaringBitmap::new()), true),
            create_test_index("vec_b", 1, 2, Some(RoaringBitmap::new()), true),
            // Group "idx_c" - mixed empty/non-empty, keep non-empty
            create_test_index("idx_c", 2, 1, Some(RoaringBitmap::new()), false),
            create_test_index("idx_c", 2, 2, Some(RoaringBitmap::from_iter([1])), false), // Keep
            create_test_index("idx_c", 2, 3, Some(RoaringBitmap::from_iter([2])), false), // Keep
            // Single non-empty - keep
            create_test_index("idx_d", 1, 1, Some(RoaringBitmap::from_iter([1, 2])), false),
            // Index with bad field - remove
            create_test_index("idx_e", 99, 1, Some(RoaringBitmap::from_iter([1])), false),
        ];

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        // Expected: frag_reuse, idx_a (oldest), vec_b (oldest), idx_c (2
        // non-empty), idx_d = 6 total
        assert_eq!(indices.len(), 6);

        // Verify system index kept
        assert!(indices.iter().any(|idx| idx.name == FRAG_REUSE_INDEX_NAME));

        // Verify idx_a kept oldest only
        let idx_a_indices: Vec<_> = indices.iter().filter(|idx| idx.name == "idx_a").collect();
        assert_eq!(idx_a_indices.len(), 1);
        assert_eq!(idx_a_indices[0].dataset_version, 1);

        // Verify vec_b kept oldest definition only
        let vec_b_indices: Vec<_> = indices.iter().filter(|idx| idx.name == "vec_b").collect();
        assert_eq!(vec_b_indices.len(), 1);
        assert_eq!(vec_b_indices[0].dataset_version, 1);

        // Verify idx_c kept non-empty only
        let idx_c_indices: Vec<_> = indices.iter().filter(|idx| idx.name == "idx_c").collect();
        assert_eq!(idx_c_indices.len(), 2);
        assert!(
            idx_c_indices
                .iter()
                .all(|idx| idx.dataset_version == 2 || idx.dataset_version == 3)
        );

        // Verify idx_d kept
        assert!(indices.iter().any(|idx| idx.name == "idx_d"));

        // Verify idx_e removed (bad field)
        assert!(!indices.iter().any(|idx| idx.name == "idx_e"));
    }

    #[test]
    fn test_handle_rewrite_indices_skips_missing_index() {
        // Create an empty indices list
        let mut indices = vec![];

        // Create rewritten_indices referring to a non-existent index
        let rewritten_indices = vec![RewrittenIndex {
            old_id: Uuid::new_v4(),
            new_id: Uuid::new_v4(),
            new_index_details: prost_types::Any {
                type_url: String::new(),
                value: vec![],
            },
            new_index_version: 1,
            new_index_files: None,
            new_minor_version: None,
        }];

        // Should succeed (skip missing index) instead of error
        let result = Transaction::handle_rewrite_indices(&mut indices, &rewritten_indices, &[]);
        assert!(result.is_ok());
        assert!(indices.is_empty());
    }

    #[rstest::rstest]
    #[case::complete(None)]
    #[case::inconsistent(Some("inconsistent metadata"))]
    #[case::missing(Some("source segments"))]
    #[case::incomplete_coverage(Some("split of indexed and non-indexed"))]
    fn test_handle_rewrite_indices_merges_source_segments(#[case] expected_error: Option<&str>) {
        let mut first = create_test_index(
            "vector_idx",
            1,
            3,
            Some(RoaringBitmap::from_iter([1])),
            true,
        );
        let mut second = create_test_index(
            "vector_idx",
            1,
            4,
            Some(RoaringBitmap::from_iter([2])),
            true,
        );
        first.base_id = Some(0);
        second.base_id = Some(0);
        // Differently labelled sources: the merged segment inherits neither.
        first.clustering_id = Some(1);
        first.metadata = HashMap::from([("org.example.k".to_string(), "a".to_string())]);
        second.clustering_id = Some(2);
        second.metadata = HashMap::from([("org.example.k".to_string(), "b".to_string())]);
        first.minor_version = 2;
        second.minor_version = 1;
        let first_id = first.uuid;
        let second_id = second.uuid;
        let merged_id = Uuid::new_v4();
        let details = prost_types::Any {
            type_url: "type.googleapis.com/lance.index.VectorIndexDetails".to_string(),
            value: vec![1, 2, 3],
        };
        let mut rewritten_indices = vec![
            RewrittenIndex {
                old_id: first_id,
                new_id: merged_id,
                new_index_details: details.clone(),
                new_index_version: 2,
                new_index_files: None,
                new_minor_version: Some(1),
            },
            RewrittenIndex {
                old_id: second_id,
                new_id: merged_id,
                new_index_details: details.clone(),
                new_index_version: 2,
                new_index_files: None,
                new_minor_version: Some(1),
            },
        ];
        let groups = vec![RewriteGroup {
            old_fragments: vec![Fragment::new(1), Fragment::new(2)],
            new_fragments: vec![Fragment::new(5)],
        }];
        let mut indices = vec![first, second];

        match expected_error {
            Some("inconsistent metadata") => rewritten_indices[1].new_index_version += 1,
            Some("source segments") => {
                indices.pop();
            }
            Some("split of indexed and non-indexed") => {
                rewritten_indices.pop();
            }
            _ => {}
        }
        if let Some(expected) = expected_error {
            let error =
                Transaction::handle_rewrite_indices(&mut indices, &rewritten_indices, &groups)
                    .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains(expected), "{error}");
            return;
        }

        Transaction::handle_rewrite_indices(&mut indices, &rewritten_indices, &groups).unwrap();

        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].uuid, merged_id);
        assert_eq!(indices[0].dataset_version, 3);
        assert_eq!(indices[0].index_version, 2);
        assert_eq!(indices[0].base_id, None);
        assert_eq!(indices[0].index_details.as_deref(), Some(&details));
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([5])
        );
        assert_eq!(
            indices[0].clustering_id, None,
            "a merged segment is a new object"
        );
        // Its minor version is the one the remapping writer stated.
        assert_eq!(indices[0].minor_version, 1);
        assert!(indices[0].metadata.is_empty());
    }

    /// A single-source remap is the same segment under a new UUID: it keeps
    /// its clustering reference and metadata.
    #[test]
    fn test_handle_rewrite_indices_single_source_remap_keeps_labels() {
        let mut source = create_test_index(
            "vector_idx",
            1,
            3,
            Some(RoaringBitmap::from_iter([1])),
            true,
        );
        source.clustering_id = Some(1);
        source.metadata = HashMap::from([("org.example.k".to_string(), "a".to_string())]);
        let old_id = source.uuid;
        let new_id = Uuid::new_v4();
        let rewritten_indices = vec![RewrittenIndex {
            old_id,
            new_id,
            new_index_details: prost_types::Any {
                type_url: "type.googleapis.com/lance.index.VectorIndexDetails".to_string(),
                value: vec![],
            },
            new_index_version: 1,
            new_index_files: None,
            new_minor_version: None,
        }];
        let groups = vec![RewriteGroup {
            old_fragments: vec![Fragment::new(1)],
            new_fragments: vec![Fragment::new(5)],
        }];
        let mut indices = vec![source];
        Transaction::handle_rewrite_indices(&mut indices, &rewritten_indices, &groups).unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].uuid, new_id);
        assert_eq!(indices[0].clustering_id, Some(1));
        assert_eq!(
            indices[0].metadata,
            HashMap::from([("org.example.k".to_string(), "a".to_string())])
        );
    }

    /// A remapped segment records the minor version its transaction states, and
    /// 0 when it states none: the remapping writer may not know the layout.
    #[rstest::rstest]
    #[case::stated(Some(2), 2)]
    #[case::unstated(None, 0)]
    fn test_handle_rewrite_indices_records_the_stated_minor_version(
        #[case] stated: Option<u32>,
        #[case] expected: u32,
    ) {
        let mut source = create_test_index(
            "vector_idx",
            1,
            3,
            Some(RoaringBitmap::from_iter([1])),
            true,
        );
        source.minor_version = 3;
        let rewritten = |new_id| RewrittenIndex {
            old_id: source.uuid,
            new_id,
            new_index_details: prost_types::Any::default(),
            new_index_version: 1,
            new_index_files: None,
            new_minor_version: stated,
        };
        let groups = vec![RewriteGroup {
            old_fragments: vec![Fragment::new(1)],
            new_fragments: vec![Fragment::new(5)],
        }];

        let mut indices = vec![source.clone()];
        let remapped = [rewritten(Uuid::new_v4())];
        Transaction::handle_rewrite_indices(&mut indices, &remapped, &groups).unwrap();
        assert_eq!(indices[0].minor_version, expected);

        // A segment kept under its own id keeps what it recorded.
        let mut indices = vec![source.clone()];
        let kept = [rewritten(source.uuid)];
        Transaction::handle_rewrite_indices(&mut indices, &kept, &groups).unwrap();
        assert_eq!(indices[0].minor_version, 3);
    }

    #[rstest::rstest]
    #[case::missing(None)]
    #[case::opaque(Some(prost_types::Any {
        type_url: "future.index".into(),
        value: vec![0x98, 0x06, 0x01],
    }))]
    // JsonIndexDetails { path: "x", target_details: {}, target_data_type: 999 }.
    #[case::json_future_type(Some(prost_types::Any {
        type_url: "type.googleapis.com/lance.index.pb.JsonIndexDetails".into(),
        value: vec![0x0a, 0x01, b'x', 0x12, 0x00, 0x18, 0xe7, 0x07],
    }))]
    fn test_handle_rewrite_indices_preserves_single_source_metadata(
        #[case] details: Option<prost_types::Any>,
    ) {
        let mut index =
            create_test_index("idx", 1, 3, Some(RoaringBitmap::from_iter([1, 2])), true);
        index.index_details = details.map(Arc::new);
        index.index_version = 0;
        index.base_id = Some(7);
        index.local_fragment_aliases.insert(17, 1);
        let source_details = index.index_details.clone();
        let new_id = Uuid::new_v4();
        let replacement = RewrittenIndex {
            old_id: index.uuid,
            new_id,
            new_index_details: prost_types::Any {
                type_url: "different".into(),
                value: vec![],
            },
            new_index_version: 2,
            new_index_files: Some(vec![]),
            new_minor_version: None,
        };
        let mut indices = vec![index];
        Transaction::handle_rewrite_indices(
            &mut indices,
            &[replacement],
            &[RewriteGroup {
                old_fragments: vec![Fragment::new(1), Fragment::new(2)],
                new_fragments: vec![Fragment::new(3)],
            }],
        )
        .unwrap();
        assert_eq!(indices[0].index_details, source_details);
        assert_eq!(indices[0].index_version, 0);
        assert_eq!(indices[0].uuid, new_id);
        assert_eq!(indices[0].base_id, None);
        assert!(indices[0].local_fragment_aliases.is_empty());
        assert_eq!(indices[0].files, Some(vec![]));
        assert_eq!(
            indices[0].fragment_bitmap,
            Some(RoaringBitmap::from_iter([3]))
        );
    }

    #[test]
    fn test_handle_rewrite_indices_keeps_identity_routing() {
        let mut index = create_test_index(
            "vector_idx",
            1,
            3,
            Some(RoaringBitmap::from_iter([1])),
            true,
        );
        index.base_id = Some(7);
        index.local_fragment_aliases.insert(17, 1);
        let replacement = RewrittenIndex {
            old_id: index.uuid,
            new_id: index.uuid,
            new_index_details: index.index_details.as_ref().unwrap().as_ref().clone(),
            new_index_version: index.index_version as u32,
            new_index_files: index.files.clone(),
            new_minor_version: None,
        };
        let mut indices = vec![index];
        Transaction::handle_rewrite_indices(&mut indices, &[replacement], &[]).unwrap();
        assert_eq!(indices[0].base_id, Some(7));
        assert_eq!(indices[0].local_fragment_aliases.get(&17), Some(&1));
    }

    #[test]
    fn test_prune_overlay_stale_fields_from_indices() {
        // Fragment 0 carried an overlay on field 1 committed at v5, and was
        // fully compacted into new fragment 7.
        let mut old_frag = Fragment::new(0);
        old_frag.overlays = vec![overlay_with_field(1, 5)];
        let groups = vec![RewriteGroup {
            old_fragments: vec![old_frag],
            new_fragments: vec![Fragment::new(7)],
        }];

        // Post-remap state: every index already covers the new fragment (7).
        let covering = || Some(RoaringBitmap::from_iter([7u32]));
        let mut indices = vec![
            // Stale: covers the overlaid field 1, built (v2) before the overlay.
            create_test_index("stale", 1, 2, covering(), false),
            // Not stale: covers field 1 but built at the overlay's version (v5);
            // `committed_version > dataset_version` is false at equality.
            create_test_index("fresh", 1, 5, covering(), false),
            // Unrelated: covers field 2, which the overlay never touched.
            create_test_index("unrelated", 2, 2, covering(), false),
            // Stale, after a deferred remap: still covers the old fragment (0).
            create_test_index(
                "deferred",
                1,
                2,
                Some(RoaringBitmap::from_iter([0u32])),
                false,
            ),
        ];

        Transaction::prune_overlay_stale_fields_from_indices(
            &mut indices,
            &groups,
            &create_test_schema(&[1, 2]),
        );

        assert!(
            !indices[0].fragment_bitmap.as_ref().unwrap().contains(7),
            "stale index must drop the rewritten fragment from its coverage"
        );
        assert!(
            indices[1].fragment_bitmap.as_ref().unwrap().contains(7),
            "an index built at/after the overlay is not stale"
        );
        assert!(
            indices[2].fragment_bitmap.as_ref().unwrap().contains(7),
            "an index on an un-overlaid field is unaffected"
        );
        assert!(
            indices[3].fragment_bitmap.as_ref().unwrap().is_empty(),
            "stale index must drop the old fragment when the remap is deferred"
        );
    }

    /// `s: struct<x: int32, y: int32>, b: int32`, ids assigned pre-order:
    /// `s` = 0, `s.x` = 1, `s.y` = 2, `b` = 3.
    fn create_nested_test_schema() -> Schema {
        use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};

        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new(
                "s",
                DataType::Struct(Fields::from(vec![
                    ArrowField::new("x", DataType::Int32, true),
                    ArrowField::new("y", DataType::Int32, true),
                ])),
                true,
            ),
            ArrowField::new("b", DataType::Int32, true),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        assert_eq!(schema.field_by_id(0).unwrap().name, "s");
        assert_eq!(schema.field_by_id(1).unwrap().name, "x");
        assert_eq!(schema.field_by_id(2).unwrap().name, "y");
        assert_eq!(schema.field_by_id(3).unwrap().name, "b");
        schema
    }

    #[test]
    fn test_prune_overlay_stale_fields_matches_nested_fields() {
        let schema = create_nested_test_schema();
        // Fragment 0 carried an overlay on the struct `s` (id 0) and fragment
        // 1 one on `s.y` (id 2), both committed at v5; both were compacted
        // into new fragments.
        let mut on_parent = Fragment::new(0);
        on_parent.overlays = vec![overlay_with_field(0, 5)];
        let mut on_child = Fragment::new(1);
        on_child.overlays = vec![overlay_with_field(2, 5)];
        let groups = vec![
            RewriteGroup {
                old_fragments: vec![on_parent],
                new_fragments: vec![Fragment::new(7)],
            },
            RewriteGroup {
                old_fragments: vec![on_child],
                new_fragments: vec![Fragment::new(8)],
            },
        ];

        let covering = || Some(RoaringBitmap::from_iter([7u32, 8]));
        let mut indices = vec![
            // On `s.x`: the overlay on its parent `s` supplied it.
            create_test_index("child", 1, 2, covering(), false),
            // On `s`: the overlay on its child `s.y` changed part of it.
            create_test_index("parent", 0, 2, covering(), false),
            // On `b`: unrelated to either overlay.
            create_test_index("unrelated", 3, 2, covering(), false),
        ];

        Transaction::prune_overlay_stale_fields_from_indices(&mut indices, &groups, &schema);

        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([8u32]),
            "an overlay on a struct makes an index on its child stale"
        );
        assert!(
            indices[1].fragment_bitmap.as_ref().unwrap().is_empty(),
            "overlays on a struct or its child make an index on the struct stale"
        );
        assert_eq!(
            indices[2].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([7u32, 8]),
            "an index on an unrelated field is unaffected"
        );
    }

    #[rstest::rstest]
    #[case::parent(0, vec![1], false)]
    #[case::child(1, vec![0], false)]
    #[case::sibling(1, vec![2], true)]
    #[case::unrelated(3, vec![1], true)]
    #[case::carried(0, vec![3, 1], false)]
    fn test_pure_row_rewrite_reuses_only_unchanged_dependencies(
        #[case] changed: u32,
        #[case] fields: Vec<i32>,
        #[case] can_reuse: bool,
    ) {
        let schema = create_nested_test_schema();
        let mut index =
            create_test_index("idx", fields[0], 2, Some([0].into_iter().collect()), true);
        if fields.len() > 1 {
            index.covering_fields = fields[1..].iter().copied().map(FieldId::from).collect();
        }
        index.fields = fields.into_iter().map(FieldId::from).collect();
        let mut indices = vec![index];
        Transaction::register_pure_rewrite_rows_update_frags_in_indices(
            &mut indices,
            &[1],
            &[0],
            &[FieldId::from(changed as i32)],
            &HashMap::new(),
            &schema,
        )
        .unwrap();
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap().contains(1),
            can_reuse
        );
    }

    #[test]
    fn test_untagged_in_place_rewrite_withdraws_nested_fields() {
        let schema = create_nested_test_schema();
        let covering = || Some(RoaringBitmap::from_iter([4u32, 5]));
        let mut indices = vec![
            create_test_index("child", 1, 2, covering(), false),
            create_test_index("parent", 0, 2, covering(), false),
            create_test_index("unrelated", 3, 2, covering(), false),
        ];
        let live = RoaringBitmap::from_iter([4u32, 5]);

        // Fragment 4 rewrote the packed struct `s` in place (reported by the
        // parent id); fragment 5 rewrote only `s.y`.
        Transaction::withdraw_in_place_rewrites(
            &mut indices,
            vec![(4, vec![FieldId::from(0)]), (5, vec![FieldId::from(2)])],
            &schema,
            &live,
            None,
        );

        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([5u32]),
            "a rewrite of a struct withdraws coverage from an index on its child"
        );
        assert!(
            indices[1].fragment_bitmap.as_ref().unwrap().is_empty(),
            "a rewrite of a struct or its child withdraws coverage from an index on the struct"
        );
        assert_eq!(
            indices[2].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([4u32, 5]),
            "an index on an unrelated field is unaffected"
        );
    }

    // Helper functions for retain_relevant_indices tests
    fn create_test_index(
        name: &str,
        field_id: i32,
        dataset_version: u64,
        fragment_bitmap: Option<RoaringBitmap>,
        is_vector: bool,
    ) -> IndexMetadata {
        use prost_types::Any;
        use std::sync::Arc;

        let index_details = if is_vector {
            Some(Arc::new(Any {
                type_url: "type.googleapis.com/lance.index.VectorIndexDetails".to_string(),
                value: vec![],
            }))
        } else {
            Some(Arc::new(Any {
                type_url: "type.googleapis.com/lance.index.ScalarIndexDetails".to_string(),
                value: vec![],
            }))
        };

        IndexMetadata {
            uuid: Uuid::new_v4(),
            fields: vec![FieldId::from(field_id)],
            covering_fields: vec![],
            name: name.to_string(),
            dataset_version,
            fragment_bitmap,
            index_details,
            index_version: 1,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        }
    }

    /// A version-0 fragment reuse entry: the pre-tagged history whose
    /// presence leaves coverage-based retention as it always was.
    fn legacy_frag_reuse_index(field_id: i32) -> IndexMetadata {
        let mut index = create_system_index(FRAG_REUSE_INDEX_NAME, field_id);
        index.index_version = 0;
        index
    }

    /// Under a tagged history a translating segment's stored bitmap is its
    /// retired provenance, empty against the live fragments by construction,
    /// so retention must keep every segment: only a segment on a field that
    /// left the schema is dropped.
    #[test]
    fn test_retain_keeps_every_segment_under_tagged_history() {
        let schema = create_test_schema(&[1, 2]);
        let fragments = vec![Fragment::new(10), Fragment::new(11)];
        let mut indices = vec![
            create_system_index(FRAG_REUSE_INDEX_NAME, 1),
            // Two translating segments: provenance {0} and {1} are both dead.
            create_test_index("idx_a", 1, 1, Some(RoaringBitmap::from_iter([0])), false),
            create_test_index("idx_a", 1, 2, Some(RoaringBitmap::from_iter([1])), false),
            // A rebuilt sibling directly covering a live destination.
            create_test_index("idx_a", 1, 3, Some(RoaringBitmap::from_iter([10])), false),
            // An all-dead group and an all-empty group: every member kept.
            create_test_index("vec_b", 1, 1, Some(RoaringBitmap::from_iter([0])), true),
            create_test_index("vec_b", 1, 2, Some(RoaringBitmap::from_iter([1])), true),
            create_test_index("idx_c", 2, 1, Some(RoaringBitmap::new()), false),
            create_test_index("idx_c", 2, 2, Some(RoaringBitmap::new()), false),
            // Field left the schema: dropped as always.
            create_test_index("idx_e", 99, 1, Some(RoaringBitmap::from_iter([10])), false),
        ];
        assert!(indices.iter().any(is_tagged));

        Transaction::retain_relevant_indices(&mut indices, &schema, &fragments);

        assert_eq!(indices.len(), 8);
        assert!(!indices.iter().any(|idx| idx.name == "idx_e"));
        assert_eq!(indices.iter().filter(|idx| idx.name == "idx_a").count(), 3);
        assert_eq!(indices.iter().filter(|idx| idx.name == "vec_b").count(), 2);
        assert_eq!(indices.iter().filter(|idx| idx.name == "idx_c").count(), 2);
    }

    fn create_system_index(name: &str, field_id: i32) -> IndexMetadata {
        use prost_types::Any;
        use std::sync::Arc;

        IndexMetadata {
            uuid: Uuid::new_v4(),
            fields: vec![FieldId::from(field_id)],
            covering_fields: vec![],
            name: name.to_string(),
            dataset_version: 1,
            fragment_bitmap: Some(RoaringBitmap::from_iter([1, 2])),
            index_details: Some(Arc::new(Any {
                type_url: "type.googleapis.com/lance.index.SystemIndexDetails".to_string(),
                value: vec![],
            })),
            index_version: 1,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        }
    }

    fn create_test_schema(field_ids: &[i32]) -> Schema {
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_core::datatypes::Schema as LanceSchema;

        let fields: Vec<ArrowField> = field_ids
            .iter()
            .map(|id| ArrowField::new(format!("field_{}", id), DataType::Int32, false))
            .collect();

        let arrow_schema = ArrowSchema::new(fields);
        let mut lance_schema = LanceSchema::try_from(&arrow_schema).unwrap();

        // Assign field IDs
        for (i, field_id) in field_ids.iter().enumerate() {
            lance_schema.mut_field_by_id(i as i32).unwrap().id = FieldId::from(*field_id);
        }

        lance_schema
    }

    const KEYED: i32 = 1;
    const CARRIED: i32 = 2;
    const UNRELATED: i32 = 3;

    /// Released writers repeat each carried column at the end of `fields`;
    /// the keys-only shape lists it in `covering_fields` alone.
    #[derive(Debug, Clone, Copy)]
    enum CoveringShape {
        Suffix,
        KeysOnly,
    }

    impl CoveringShape {
        fn index(self, keyed: i32, carried: i32) -> IndexMetadata {
            let mut index =
                create_test_index("covered", keyed, 2, Some(RoaringBitmap::from([0])), false);
            if matches!(self, Self::Suffix) {
                index.fields.push(FieldId::from(carried));
            }
            index.covering_fields = vec![FieldId::from(carried)];
            index
        }
    }

    #[derive(Debug, Clone, Copy)]
    enum DependencySite {
        PruneUpdatedFragmentIds,
        RegisterPureRewrite,
        WithdrawUntaggedRewrite,
        WithdrawTaggedRewrite,
        PruneOverlayStaleFields,
        RetainRelevantIndices,
        CollectOverlayStaleFrags,
        CollectOverlayStaleRows,
        RemoveOverlayStaleFrags,
        RejectUnknownCoverageRewrite,
    }

    impl DependencySite {
        fn marks_stale(self, index: IndexMetadata, schema: &Schema, changed: i32) -> bool {
            let mut indices = vec![index];
            let live = RoaringBitmap::from([0]);
            let rewrites = vec![(0, vec![FieldId::from(changed)])];
            let mut overlaid = Fragment::new(0);
            overlaid.overlays = vec![overlay_with_field(changed, 5)];
            let covers = |indices: &[IndexMetadata], fragment: u64| {
                indices[0]
                    .fragment_bitmap
                    .as_ref()
                    .unwrap()
                    .contains(fragment as u32)
            };
            match self {
                Self::PruneUpdatedFragmentIds => {
                    Transaction::prune_updated_fragment_ids_from_indices(
                        &mut indices,
                        &live,
                        &[FieldId::from(changed)],
                    );
                    !covers(&indices, 0)
                }
                Self::RegisterPureRewrite => {
                    indices[0].index_details = None;
                    let pure_update_frag_id = 10;
                    Transaction::register_pure_rewrite_rows_update_frags_in_indices(
                        &mut indices,
                        &[pure_update_frag_id],
                        &[0],
                        &[FieldId::from(changed)],
                        &HashMap::new(),
                        schema,
                    )
                    .unwrap();
                    !covers(&indices, pure_update_frag_id)
                }
                Self::WithdrawUntaggedRewrite => {
                    Transaction::withdraw_in_place_rewrites(
                        &mut indices,
                        rewrites,
                        schema,
                        &live,
                        None,
                    );
                    !covers(&indices, 0)
                }
                Self::WithdrawTaggedRewrite => {
                    let history = tagged_entry(&[(&[5], &[6])]);
                    let lineage = TaggedLineage::from_indices_with_ledger(
                        std::slice::from_ref(&history),
                        None,
                    )
                    .unwrap()
                    .unwrap();
                    Transaction::withdraw_in_place_rewrites(
                        &mut indices,
                        rewrites,
                        schema,
                        &live,
                        Some(&lineage),
                    );
                    !covers(&indices, 0)
                }
                Self::PruneOverlayStaleFields => {
                    let groups = [RewriteGroup {
                        old_fragments: vec![overlaid],
                        new_fragments: vec![Fragment::new(7)],
                    }];
                    Transaction::prune_overlay_stale_fields_from_indices(
                        &mut indices,
                        &groups,
                        schema,
                    );
                    !covers(&indices, 0)
                }
                Self::RetainRelevantIndices => {
                    let remaining = schema
                        .fields_pre_order()
                        .map(|field| field.id.get())
                        .filter(|field| *field != changed)
                        .collect::<Vec<_>>();
                    Transaction::retain_relevant_indices(
                        &mut indices,
                        &create_test_schema(&remaining),
                        &[Fragment::new(0)],
                    );
                    indices.is_empty()
                }
                Self::CollectOverlayStaleFrags => {
                    let mut stale = RoaringBitmap::new();
                    collect_overlay_stale_frags(
                        &indices[0],
                        &HashMap::from([(0, &overlaid)]),
                        &mut stale,
                        schema,
                    )
                    .unwrap();
                    stale.contains(0)
                }
                Self::CollectOverlayStaleRows => {
                    let mut stale = HashMap::new();
                    collect_overlay_stale_rows_for_segment(
                        &indices[0],
                        &HashMap::from([(0, &overlaid)]),
                        &mut stale,
                        schema,
                    )
                    .unwrap();
                    stale.contains_key(&0)
                }
                Self::RemoveOverlayStaleFrags => {
                    let mut coverage = RoaringBitmap::from([0]);
                    remove_overlay_stale_frags(&mut coverage, &[overlaid], &indices[0], schema);
                    !coverage.contains(0)
                }
                Self::RejectUnknownCoverageRewrite => {
                    indices[0].fragment_bitmap = None;
                    let mut manifest = sample_manifest();
                    manifest.schema = schema.clone();
                    let mut update = update_txn(vec![]);
                    let Operation::Update {
                        updated_fragments,
                        fields_modified,
                        ..
                    } = &mut update.operation
                    else {
                        unreachable!()
                    };
                    *updated_fragments = vec![Fragment::new(0)];
                    *fields_modified = vec![FieldId::from(changed)];
                    match update.prepare_indices(
                        Some(&manifest),
                        indices,
                        &default_build_config(),
                        None,
                        FragReuseUpdate::None,
                    ) {
                        Ok(_) => false,
                        Err(error) => {
                            assert!(
                                error.to_string().contains("unknown fragment coverage"),
                                "{error}"
                            );
                            true
                        }
                    }
                }
            }
        }
    }

    /// An index goes stale on a change to its keyed or carried column, and not
    /// on a change to another column, whether or not `fields` repeats the
    /// carried column.
    #[rstest]
    #[case::prune_updated_fragment_ids(DependencySite::PruneUpdatedFragmentIds)]
    #[case::register_pure_rewrite(DependencySite::RegisterPureRewrite)]
    #[case::withdraw_untagged_rewrite(DependencySite::WithdrawUntaggedRewrite)]
    #[case::withdraw_tagged_rewrite(DependencySite::WithdrawTaggedRewrite)]
    #[case::prune_overlay_stale_fields(DependencySite::PruneOverlayStaleFields)]
    #[case::retain_relevant_indices(DependencySite::RetainRelevantIndices)]
    #[case::collect_overlay_stale_frags(DependencySite::CollectOverlayStaleFrags)]
    #[case::collect_overlay_stale_rows(DependencySite::CollectOverlayStaleRows)]
    #[case::remove_overlay_stale_frags(DependencySite::RemoveOverlayStaleFrags)]
    #[case::reject_unknown_coverage_rewrite(DependencySite::RejectUnknownCoverageRewrite)]
    fn test_covering_dependency(#[case] site: DependencySite) {
        let schema = create_test_schema(&[KEYED, CARRIED, UNRELATED]);
        for shape in [CoveringShape::Suffix, CoveringShape::KeysOnly] {
            for (column, changed, stale) in [
                ("keyed", KEYED, true),
                ("carried", CARRIED, true),
                ("unrelated", UNRELATED, false),
            ] {
                assert_eq!(
                    site.marks_stale(shape.index(KEYED, CARRIED), &schema, changed),
                    stale,
                    "{site:?}, {shape:?}: a change to the {column} column"
                );
            }
        }
    }

    /// Where a check matches whole subtrees, a carried struct goes stale on a
    /// change to its child and a carried child on a change to its struct.
    #[rstest]
    #[case::withdraw_untagged_rewrite(DependencySite::WithdrawUntaggedRewrite)]
    #[case::prune_overlay_stale_fields(DependencySite::PruneOverlayStaleFields)]
    #[case::collect_overlay_stale_frags(DependencySite::CollectOverlayStaleFrags)]
    #[case::collect_overlay_stale_rows(DependencySite::CollectOverlayStaleRows)]
    #[case::remove_overlay_stale_frags(DependencySite::RemoveOverlayStaleFrags)]
    #[case::reject_unknown_coverage_rewrite(DependencySite::RejectUnknownCoverageRewrite)]
    fn test_nested_covering_dependency(#[case] site: DependencySite) {
        let schema = create_nested_test_schema();
        let (s, s_x, s_y, b) = (0, 1, 2, 3);
        for shape in [CoveringShape::Suffix, CoveringShape::KeysOnly] {
            for (carried, changed, stale) in [(s, s_y, true), (s_x, s, true), (s_x, s_y, false)] {
                assert_eq!(
                    site.marks_stale(shape.index(b, carried), &schema, changed),
                    stale,
                    "{site:?}, {shape:?}: carrying field {carried}, a change to field {changed}"
                );
            }
        }
    }
}

#[cfg(test)]
mod withdrawal_tests {
    use super::*;
    use crate::format::DataFile;
    use crate::transaction::test_support::{sample_index_metadata, sample_manifest, tagged_entry};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_file::version::ConcreteFileVersion;

    fn segment(bitmap: Option<&[u32]>, fields: Vec<i32>) -> IndexMetadata {
        let mut segment = sample_index_metadata("idx");
        segment.fields = fields.into_iter().map(FieldId::from).collect();
        segment.fragment_bitmap = bitmap.map(|ids| ids.iter().copied().collect());
        segment
    }

    #[rstest::rstest]
    #[case::user_field(vec![0], vec![FieldId::from(0)], true)]
    #[case::other_user_field(vec![1], vec![FieldId::from(0)], false)]
    #[case::row_id(vec![-3], vec![FieldId::from(0)], false)]
    #[case::mixed_fields(vec![-3, 0], vec![FieldId::from(0)], true)]
    #[case::no_unsigned_alias(vec![-1], vec![FieldId::from(u32::MAX as i32)], false)]
    #[case::no_lineage_alias(vec![-3], vec![FieldId::ROW_ID], false)]
    #[case::no_unknown_reserved_alias(vec![-100], vec![FieldId::from(-100)], false)]
    #[case::largest_field(vec![i32::MAX], vec![FieldId::from(i32::MAX)], true)]
    #[test]
    fn prune_updated_fields_preserves_system_fields(
        #[case] fields: Vec<i32>,
        #[case] modified: Vec<FieldId>,
        #[case] is_modified: bool,
        #[values(false, true)] tagged: bool,
    ) {
        let index = segment(Some(&[0, 1, 2]), fields);
        let expected = Some(RoaringBitmap::from_iter(if is_modified {
            vec![0, 2]
        } else {
            vec![0, 1, 2]
        }));
        let mut indices = vec![index.clone()];
        Transaction::prune_updated_fragment_ids_from_indices(
            &mut indices,
            &RoaringBitmap::from_iter([1]),
            &modified,
        );
        assert_eq!(indices[0].fragment_bitmap, expected);

        let mut indices = vec![index];
        let history = history();
        let tagged_lineage = tagged.then(|| lineage(&history));
        Transaction::withdraw_in_place_rewrites(
            &mut indices,
            vec![(1, modified)],
            &Schema::default(),
            &RoaringBitmap::from_iter([0, 1, 2]),
            tagged_lineage.as_ref(),
        );
        assert_eq!(indices[0].fragment_bitmap, expected);
    }

    #[rstest::rstest]
    #[case::unassigned(-1)]
    #[case::tombstone(-2)]
    #[case::row_id(-3)]
    #[case::created_at(-4)]
    #[case::last_updated_at(-5)]
    #[case::unknown_reserved(-100)]
    #[case::minimum(i32::MIN)]
    fn replacement_rewrites_only_schema_fields(#[case] reserved: i32) {
        let replacement = DataFile::new(
            "replacement.lance",
            [0, reserved, i32::MAX].map(FieldId::from).to_vec(),
            vec![0, 1, 2],
            ConcreteFileVersion::V2_0,
            None,
            None,
        );
        let rewrites = Transaction::rewritten_physical_columns(
            &Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(7, replacement)],
                data_change: true,
            },
            &sample_manifest().schema,
            &[],
        );
        assert_eq!(
            rewrites,
            vec![(7, [0, i32::MAX].map(FieldId::from).to_vec())]
        );
    }

    #[rstest::rstest]
    #[case::schema_field(0, 1, vec![0, 1, -1])]
    #[case::reserved_input(-1, 1, vec![0, -1])]
    #[case::reserved_child(0, -3, vec![0, -1])]
    fn descendants_preserve_unsigned_input_boundaries(
        #[case] parent_id: i32,
        #[case] child_id: i32,
        #[case] expected: Vec<i32>,
    ) {
        let mut schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "parent",
            DataType::Struct(vec![ArrowField::new("child", DataType::Int32, true)].into()),
            true,
        )]))
        .unwrap();
        schema.fields[0].id = FieldId::from(parent_id);
        schema.fields[0].children[0].id = FieldId::from(child_id);
        schema.fields[0].children[0].parent_id = FieldId::from(parent_id);
        assert_eq!(
            Transaction::with_descendants(
                &schema,
                [u32::MAX as i32, 0].map(FieldId::from).to_vec(),
            ),
            expected.into_iter().map(FieldId::from).collect::<Vec<_>>(),
        );
    }

    fn lineage(entry: &IndexMetadata) -> TaggedLineage {
        TaggedLineage::from_indices_with_ledger(std::slice::from_ref(entry), None)
            .unwrap()
            .unwrap()
    }

    /// F1, F2 -> F3 then F3 -> F4 (F4 live), plus an unrelated F6 -> F8.
    fn history() -> IndexMetadata {
        tagged_entry(&[(&[1, 2], &[3]), (&[3], &[4]), (&[6], &[8])])
    }

    #[rstest::rstest]
    #[case::retired(Some(&[1, 2, 3, 6][..]), &[])]
    #[case::live_only_remainder(Some(&[1, 2, 9][..]), &[])]
    #[case::translating_remainder(Some(&[1, 2, 8][..]), &[8])]
    #[case::unchanged_live(Some(&[8, 9][..]), &[8, 9])]
    #[case::unknown(None, &[])]
    #[test]
    fn withdraws_unverified_retired_provenance(
        #[case] bitmap: Option<&[u32]>,
        #[case] expected: &[u32],
    ) {
        let entry = history();
        let live = RoaringBitmap::from_iter([4u32, 8, 9]);
        let mut indices = vec![segment(bitmap, vec![0]), entry.clone()];
        Transaction::withdraw_unverified_retired_coverage(&mut indices, &lineage(&entry), &live);
        assert_eq!(indices.len(), 2, "the last segment is kept for rebuilding");
        assert_eq!(
            indices[0].fragment_bitmap,
            Some(expected.iter().copied().collect())
        );
        assert_eq!(indices[1].fragment_bitmap, entry.fragment_bitmap);
    }

    #[test]
    fn unverified_retired_segment_leaves_a_serving_sibling() {
        let entry = history();
        let live = RoaringBitmap::from_iter([4u32, 8, 9]);
        let sibling = segment(Some(&[8, 9]), vec![0]);
        let mut indices = vec![segment(Some(&[1, 2]), vec![0]), sibling.clone()];
        Transaction::withdraw_unverified_retired_coverage(&mut indices, &lineage(&entry), &live);
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].uuid, sibling.uuid);
        assert_eq!(indices[0].fragment_bitmap, sibling.fragment_bitmap);
    }

    #[test]
    fn withdraws_the_whole_transition_reaching_the_rewritten_fragment() {
        let entry = history();
        let live: RoaringBitmap = [4u32, 8, 9].into_iter().collect();
        // Provenance {1, 2} reaches F4 through F3; F6 (retired, on the
        // unrelated F6 -> F8 lineage) is untouched and keeps the segment on
        // the translating path, so it survives with {6}.
        let mut indices = vec![segment(Some(&[1, 2, 6]), vec![0]), entry.clone()];
        Transaction::withdraw_rewritten_coverage(
            &mut indices,
            Some(&lineage(&entry)),
            &live,
            &[(4, vec![FieldId::from(0)])],
        );
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([6u32])
        );
        // The entry itself is never touched.
        assert_eq!(indices[1].fragment_bitmap, entry.fragment_bitmap);
    }

    /// The file of a segment whose retired sources were withdrawn still
    /// holds their rows. A remainder that is live-only and unknown to the
    /// history would be loaded as it is and serve those rows raw, so it is
    /// withdrawn whole (the segment empties and is rebuilt).
    #[test]
    fn live_only_remainder_after_withdrawing_retired_sources_goes_whole() {
        let entry = history();
        let live: RoaringBitmap = [4u32, 8, 9].into_iter().collect();
        let mut indices = vec![segment(Some(&[1, 2, 9]), vec![0]), entry.clone()];
        Transaction::withdraw_rewritten_coverage(
            &mut indices,
            Some(&lineage(&entry)),
            &live,
            &[(4, vec![FieldId::from(0)])],
        );
        assert!(
            indices[0].fragment_bitmap.as_ref().unwrap().is_empty(),
            "{:?}",
            indices[0].fragment_bitmap
        );
    }

    /// A remainder the history mentions (F8 is a destination) is translated
    /// and filtered by the reader, so partial survival is safe there.
    #[test]
    fn remainder_the_history_mentions_survives() {
        let entry = history();
        let live: RoaringBitmap = [4u32, 8, 9].into_iter().collect();
        let mut indices = vec![segment(Some(&[1, 2, 8]), vec![0])];
        Transaction::withdraw_rewritten_coverage(
            &mut indices,
            Some(&lineage(&entry)),
            &live,
            &[(4, vec![FieldId::from(0)])],
        );
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([8u32])
        );
    }

    /// Withdrawing only a live fragment (an index built after the rewrite
    /// that produced F4) leaves the remainder alone: rows of fragments that
    /// still exist are masked by the ordinary per-segment ownership filter.
    #[test]
    fn withdrawing_only_a_live_fragment_keeps_the_remainder() {
        let entry = history();
        let live: RoaringBitmap = [4u32, 8, 9].into_iter().collect();
        let mut indices = vec![segment(Some(&[4, 9]), vec![0])];
        Transaction::withdraw_rewritten_coverage(
            &mut indices,
            Some(&lineage(&entry)),
            &live,
            &[(4, vec![FieldId::from(0)])],
        );
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([9u32])
        );
    }

    #[test]
    fn mixed_provenance_loses_the_direct_id_and_the_sources() {
        let entry = history();
        let live: RoaringBitmap = [4u32, 8].into_iter().collect();
        // {3} is an intermediate the merge kept beside the live F4.
        let mut indices = vec![segment(Some(&[3, 4]), vec![0])];
        Transaction::withdraw_rewritten_coverage(
            &mut indices,
            Some(&lineage(&entry)),
            &live,
            &[(4, vec![FieldId::from(0)])],
        );
        assert!(indices[0].fragment_bitmap.as_ref().unwrap().is_empty());
    }

    #[test]
    fn unrelated_lineage_unindexed_field_and_missing_bitmap_are_untouched() {
        let entry = history();
        let live: RoaringBitmap = [4u32, 8].into_iter().collect();
        let mut indices = vec![
            segment(Some(&[6]), vec![0]),
            segment(Some(&[1, 2]), vec![1]),
            segment(None, vec![0]),
        ];
        Transaction::withdraw_rewritten_coverage(
            &mut indices,
            Some(&lineage(&entry)),
            &live,
            &[(4, vec![FieldId::from(0)])],
        );
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([6u32])
        );
        assert_eq!(
            indices[1].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([1u32, 2])
        );
        assert!(indices[2].fragment_bitmap.is_none());
    }

    /// A segment indexing none of the rewritten columns is outside the
    /// rewrite, so an unwalkable history must not cost it its retired
    /// coverage: the rewrite cannot have touched its rows.
    #[test]
    fn without_a_walkable_history_an_unindexed_field_is_untouched() {
        let entry = history();
        let live: RoaringBitmap = [4u32, 8, 9].into_iter().collect();
        let on_x = segment(Some(&[1, 2]), vec![0]);
        let on_y = segment(Some(&[1, 2]), vec![1]);
        let mut indices = vec![on_x.clone(), on_y.clone()];
        // The rewrite of F4 touches field 0 (column X) only.
        Transaction::withdraw_rewritten_coverage(
            &mut indices,
            Some(&TaggedLineage::new(&entry, None)),
            &live,
            &[(4, vec![FieldId::from(0)])],
        );
        let kept = indices
            .iter()
            .find(|index| index.uuid == on_y.uuid)
            .expect("the segment on an unrewritten column is kept");
        assert_eq!(
            kept.fragment_bitmap, on_y.fragment_bitmap,
            "the segment on an unrewritten column keeps its coverage"
        );
        // The segment on the rewritten column gives up its retired sources,
        // empties, and is retired because its sibling still serves.
        assert!(
            !indices.iter().any(|index| index.uuid == on_x.uuid),
            "the emptied segment on the rewritten column is retired behind its sibling"
        );
    }

    #[test]
    fn without_a_walkable_history_every_retired_fragment_goes() {
        let entry = history();
        let live: RoaringBitmap = [4u32, 8, 9].into_iter().collect();
        let mut indices = vec![segment(Some(&[6, 9]), vec![0])];
        Transaction::withdraw_rewritten_coverage(
            &mut indices,
            Some(&TaggedLineage::new(&entry, None)),
            &live,
            &[(4, vec![FieldId::from(0)])],
        );
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([9u32])
        );
    }
}

/// Feasibility probes for the compaction withdrawal described in
/// planner-007: what the existing helper already decides, with no change to
/// persisted semantics. These assert current behavior only.
#[cfg(test)]
mod withdrawal_feasibility {
    use super::*;
    use crate::system_index::frag_reuse::lineage::TaggedLineage;
    use crate::transaction::test_support::{sample_index_metadata, tagged_entry};

    fn walkable(entry: &IndexMetadata) -> TaggedLineage {
        TaggedLineage::from_indices_with_ledger(std::slice::from_ref(entry), None)
            .unwrap()
            .unwrap()
    }

    fn coverage(indices: &[IndexMetadata]) -> RoaringBitmap {
        indices
            .iter()
            .find(|index| index.name == "vec_idx")
            .unwrap()
            .fragment_bitmap
            .clone()
            .unwrap()
    }

    /// Direct case: S1 stores {F1, F2}; F1 is rewritten into F1'. F1 is still
    /// LIVE in the manifest the withdrawal is computed against (the rewrite
    /// retires it in the same commit), so `retired = bitmap - live` is empty,
    /// `withdrew_retired` is false, and the unsafe-raw-Identity fallback that
    /// clears the whole remainder never fires. F2 survives.
    #[test]
    fn direct_withdrawal_keeps_f2_and_never_clears_the_remainder() {
        // The history already records an unrelated transition so the table is
        // tagged; F1(1) and F2(2) are original fragments on it.
        let entry = tagged_entry(&[(&[90], &[91])]);
        let mut segment = sample_index_metadata("vec_idx");
        segment.fragment_bitmap = Some([1u32, 2].into_iter().collect());
        // F1 and F2 are both live before the rewrite commits.
        let live: RoaringBitmap = [1u32, 2, 91].into_iter().collect();

        let mut indices = vec![segment];
        Transaction::withdraw_rewritten_coverage(
            &mut indices,
            Some(&walkable(&entry)),
            &live,
            &[(1, vec![FieldId::from(0)])],
        );
        assert_eq!(
            coverage(&indices),
            [2u32].into_iter().collect::<RoaringBitmap>(),
            "only F1 goes; F2's coverage is preserved"
        );
    }

    /// Historical case: S1 stores {P}; an earlier tagged rewrite split
    /// P -> F1 + F2; now F1 is rewritten. `destinations_of(P)` contains F1,
    /// so P is withdrawn whole, which gives up derived coverage of F2 as
    /// well. This is the planner-007 tradeoff, asserted rather than assumed.
    #[test]
    fn historical_withdrawal_of_p_gives_up_f2_as_well() {
        // P(0) -> F1(1) + F2(2).
        let entry = tagged_entry(&[(&[0], &[1, 2])]);
        let mut segment = sample_index_metadata("vec_idx");
        segment.fragment_bitmap = Some([0u32].into_iter().collect());
        // P is retired by the earlier split; F1 and F2 are live.
        let live: RoaringBitmap = [1u32, 2].into_iter().collect();

        let lineage = walkable(&entry);
        assert_eq!(lineage.destinations_of(0), Some(vec![1, 2]));

        let mut indices = vec![segment];
        Transaction::withdraw_rewritten_coverage(
            &mut indices,
            Some(&lineage),
            &live,
            &[(1, vec![FieldId::from(0)])],
        );
        assert!(
            coverage(&indices).is_empty(),
            "withdrawing P loses F2's derived coverage too: {:?}",
            coverage(&indices)
        );
    }

    /// The information the existing representation lacks, as the smallest
    /// example: {P} cannot say "P's rows reaching F2 still count, P's rows
    /// reaching F1 do not". Removing F1 is a no-op (F1 is not in the bitmap)
    /// and removing P takes F2 with it.
    #[test]
    fn removing_f1_from_a_p_bitmap_is_a_no_op() {
        let entry = tagged_entry(&[(&[0], &[1, 2])]);
        let mut segment = sample_index_metadata("vec_idx");
        segment.fragment_bitmap = Some([0u32].into_iter().collect());
        let mut projected = segment.fragment_bitmap.unwrap();
        projected.remove(1);
        assert_eq!(
            projected,
            [0u32].into_iter().collect::<RoaringBitmap>(),
            "the stored bitmap holds P, not F1, so removing F1 changes nothing"
        );
        let _ = walkable(&entry);
    }

    /// The whole-remainder fallback fires only when a RETIRED fragment was
    /// withdrawn AND the live-only remainder is absent from the history, in
    /// which case the reader would load it raw. With the remainder still on
    /// the history it is translated and filtered, so it is retained.
    #[test]
    fn the_remainder_fallback_fires_only_for_an_untranslated_live_remainder() {
        // P(0) -> F1(1); unrelated Q(5) -> F3(6). The segment stores P and an
        // original live fragment F9 the history never mentions.
        let entry = tagged_entry(&[(&[0], &[1]), (&[5], &[6])]);
        let live: RoaringBitmap = [1u32, 6, 9].into_iter().collect();
        let lineage = walkable(&entry);

        let mut untranslated = sample_index_metadata("vec_idx");
        untranslated.fragment_bitmap = Some([0u32, 9].into_iter().collect());
        let mut indices = vec![untranslated];
        Transaction::withdraw_rewritten_coverage(
            &mut indices,
            Some(&lineage),
            &live,
            &[(1, vec![FieldId::from(0)])],
        );
        assert!(
            coverage(&indices).is_empty(),
            "F9 is live and off the history, so the remainder would load raw \
             and is withdrawn whole: {:?}",
            coverage(&indices)
        );

        // The same withdrawal with the remainder ON the history keeps it.
        let mut translated = sample_index_metadata("vec_idx");
        translated.fragment_bitmap = Some([0u32, 5].into_iter().collect());
        let mut indices = vec![translated];
        Transaction::withdraw_rewritten_coverage(
            &mut indices,
            Some(&lineage),
            &live,
            &[(1, vec![FieldId::from(0)])],
        );
        assert_eq!(
            coverage(&indices),
            [5u32].into_iter().collect::<RoaringBitmap>(),
            "Q is retired and on the history, so it is translated and retained"
        );
    }

    /// The compaction entry point selects by SEGMENT, not by rewritten
    /// column: an undeferrable segment gives up the rewritten sources while
    /// a deferrable sibling over the SAME column and fragments keeps its
    /// provenance for the reader to translate.
    #[test]
    fn undeferrable_withdrawal_touches_only_the_listed_segments() {
        let entry = tagged_entry(&[(&[90], &[91])]);
        let mut undeferrable = sample_index_metadata("vec_idx");
        undeferrable.fragment_bitmap = Some([1u32, 2, 3].into_iter().collect());
        let mut deferrable = sample_index_metadata("i_idx");
        deferrable.fragment_bitmap = Some([1u32, 2, 3].into_iter().collect());
        let live: RoaringBitmap = [1u32, 2, 3, 91].into_iter().collect();
        let rewritten: RoaringBitmap = [1u32, 2].into_iter().collect();

        let mut indices = vec![undeferrable.clone(), deferrable.clone()];
        Transaction::withdraw_undeferrable_rewrite_coverage(
            &mut indices,
            Some(&walkable(&entry)),
            &live,
            &[undeferrable.uuid],
            &rewritten,
        );
        assert_eq!(
            coverage(&indices),
            [3u32].into_iter().collect::<RoaringBitmap>(),
            "the undeferrable segment gives up the rewritten sources only"
        );
        assert_eq!(
            indices
                .iter()
                .find(|index| index.name == "i_idx")
                .unwrap()
                .fragment_bitmap,
            deferrable.fragment_bitmap,
            "the deferrable sibling is untouched"
        );
    }

    /// An empty selection, or a compaction rewriting nothing, is a no-op: no
    /// bitmap is touched and no segment is retired.
    #[test]
    fn undeferrable_withdrawal_of_nothing_is_a_no_op() {
        let entry = tagged_entry(&[(&[90], &[91])]);
        let mut segment = sample_index_metadata("vec_idx");
        segment.fragment_bitmap = Some([1u32, 2].into_iter().collect());
        let live: RoaringBitmap = [1u32, 2, 91].into_iter().collect();
        let original = vec![segment.clone()];

        let mut indices = original.clone();
        Transaction::withdraw_undeferrable_rewrite_coverage(
            &mut indices,
            Some(&walkable(&entry)),
            &live,
            &[],
            &[1u32].into_iter().collect(),
        );
        assert_eq!(coverage(&indices), coverage(&original));

        let mut indices = original.clone();
        Transaction::withdraw_undeferrable_rewrite_coverage(
            &mut indices,
            Some(&walkable(&entry)),
            &live,
            &[segment.uuid],
            &RoaringBitmap::new(),
        );
        assert_eq!(coverage(&indices), coverage(&original));
    }

    /// The historical closure applies here too: a segment storing the
    /// ancestor P of a now-rewritten F1 gives up P, and with it the derived
    /// coverage of P's other destination F2. The accepted extra loss.
    #[test]
    fn undeferrable_withdrawal_follows_the_retired_ancestor() {
        // P(0) -> F1(1) + F2(2); F1 is now rewritten.
        let entry = tagged_entry(&[(&[0], &[1, 2])]);
        let mut segment = sample_index_metadata("vec_idx");
        segment.fragment_bitmap = Some([0u32].into_iter().collect());
        let live: RoaringBitmap = [1u32, 2].into_iter().collect();

        let mut indices = vec![segment.clone()];
        Transaction::withdraw_undeferrable_rewrite_coverage(
            &mut indices,
            Some(&walkable(&entry)),
            &live,
            &[segment.uuid],
            &[1u32].into_iter().collect(),
        );
        assert!(
            coverage(&indices).is_empty(),
            "P is withdrawn, giving up F2's derived coverage as well"
        );
        assert_eq!(
            indices.len(),
            1,
            "the last segment of a name stays as the definition to rebuild"
        );
    }
}
