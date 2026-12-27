// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Add an index segment.

use super::apply::column_group::describe_base;
use super::apply::{ApplyError, ApplyResult, WorkingManifest, reject_frag_reuse_history};
use super::footprint::IndexIdentity;
use super::proto::{non_empty, required};
use super::{FieldRef, Footprint, Ref};
use crate::format::{
    CONTENT_DIGEST_LEN, IndexFile, IndexMetadata, content_digest_of, pb, pb_actions,
    top_level_owner_map,
};
use crate::system_index::mem_wal::MEM_WAL_INDEX_NAME;
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::{Error, Result};
use roaring::RoaringBitmap;
use std::collections::{HashMap, HashSet};
use std::num::NonZero;
use std::sync::Arc;
use uuid::Uuid;

/// The contents of an [`AddIndexSegment`], before its caller certifies them with
/// [`AddIndexSegment::try_new_unchecked`].
#[derive(Debug, Clone, PartialEq)]
pub struct AddIndexSegmentParts {
    /// Identifies the segment, and names the directory its files live in.
    pub uuid: Uuid,
    /// The logical index this segment belongs to.
    pub name: String,
    /// The fields the segment is keyed on -- the columns it can be searched
    /// by. Empty only for a system index keyed on no column at all, such as
    /// `mem_wal`.
    ///
    /// Keys only, unlike [`IndexMetadata::fields`] under the legacy contract,
    /// where it means keyed columns followed by carried ones. `apply` derives
    /// that representation.
    pub fields: Vec<FieldRef>,
    /// The fields whose values the segment carries but is not necessarily
    /// keyed on, independent of [`Self::fields`] rather than a subset of it.
    /// Empty for a segment that carries no extra column.
    ///
    /// A field in both lists is one the segment is keyed on *and* carries.
    /// That needs `FLAG_INDEPENDENT_COVERING_FIELDS`, which no release
    /// implements, so `apply` rejects it for now.
    pub covering_fields: Vec<FieldRef>,
    /// Index-type-specific metadata, opaque to the transaction layer.
    pub index_details: Option<Arc<prost_types::Any>>,
    /// The version of the index type's on-disk format the segment was written
    /// in, as [`IndexMetadata::index_version`] records it.
    pub index_version: i32,
    /// The fragments this segment covers. An empty list says the segment
    /// covers nothing.
    ///
    /// `None` says no coverage is recorded, which only the MemWAL system index
    /// (`__lance_mem_wal`) may say: it is not served per fragment. A user index
    /// segment must state its coverage, and the constructor rejects one that
    /// does not.
    pub covered_fragments: Option<Vec<Ref>>,
    /// The segment's files and their sizes, empty when the writer did not
    /// record them.
    pub files: Vec<IndexFile>,
    /// The base path the files live under, for a segment imported from another
    /// dataset. `None` means the dataset's own index directory.
    pub base: Option<Ref>,
    /// The column group that owns this segment, or `None` for a root/global
    /// segment.
    ///
    /// A `Committed` reference names a group visible at the read version and
    /// still live at apply; a `Local` reference names an earlier
    /// [`AddColumnGroup`](super::AddColumnGroup) in the same operation. The
    /// owner is independent of `base`: a group-owned segment may live on any
    /// registered `is_dataset_root=false` base (its group's data base, or an
    /// explicit fast base); a root group's segment may also stay at the
    /// dataset root. Root/global segments may sit on the dataset root or a
    /// data-only base.
    pub column_group: Option<Ref>,
    /// When the segment was built, or `None` when the writer did not record
    /// it. Carried rather than derived, because it describes a build that
    /// replaying this action does not redo.
    pub created_at: Option<chrono::DateTime<chrono::Utc>>,
    /// The dataset version whose data this segment reflects, or `None` for the
    /// version the operation reads -- what a freshly built segment reflects.
    ///
    /// When present it must equal the version the operation reads: a segment
    /// built from an older snapshot is rejected, because nothing would catch a
    /// rewrite between that snapshot and the read.
    ///
    /// The field stays on the wire, although today it can only restate the
    /// read version, so that accepting a segment built from an older snapshot
    /// later needs no format change -- see the TODO on `reflected_version`.
    pub dataset_version: Option<u64>,
    /// The clustering definition used for this object. A committed reference
    /// must be allocated by the read version and exist at apply; a local reference names an
    /// earlier [`AddClustering`](super::AddClustering) in the same operation.
    /// `None` makes no clustering claim. Replay re-resolves local references.
    pub clustering_id: Option<Ref>,
    /// Generic metadata supplied by the writer, preserved without interpreting
    /// its keys. Empty means no metadata; replacement segments do not inherit
    /// entries from their sources.
    pub metadata: Arc<HashMap<String, String>>,
    /// See [`AddFragmentParts::data_change`](super::AddFragmentParts::data_change).
    pub data_change: bool,
    /// The minor version of the segment's layout, as
    /// [`IndexMetadata::minor_version`] records it.
    pub minor_version: u32,
}

/// Add an index segment.
///
/// The format has no first-class "index" apart from its segments: a logical
/// index is the set of segments sharing a `name`, and a brand-new index is
/// written as its first segment. So this one action covers both creating an
/// index and extending an existing one -- the difference is only whether any
/// segment already carries the name.
///
/// The segment's `uuid` is chosen by the writer rather than minted from a
/// counter, so unlike a fragment or a field it needs no [`Ref`]: two writers
/// cannot pick the same one, and replaying the action onto another version
/// leaves it untouched.
///
/// The fragment reuse history (`__lance_frag_reuse`) is not an index here,
/// and `apply` rejects a segment carrying its name, as it does for the other
/// index actions.
///
/// What the segment covers is a claim about its files, so it can only be
/// built with [`try_new_unchecked`](Self::try_new_unchecked).
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct AddIndexSegment {
    parts: AddIndexSegmentParts,
}

impl AddIndexSegment {
    /// Add the segment `parts` describes.
    ///
    /// # Contract
    ///
    /// The caller certifies, and nothing downstream checks, that:
    ///
    /// * `files` exist in the segment's directory under `base`, readable as
    ///   the index type `index_details` names, at `index_version`.
    /// * The segment indexes every row of `covered_fragments` as the version it
    ///   reflects holds them, keyed on `fields` and carrying the values of
    ///   `covering_fields`, and no other rows.
    /// * If `data_change` is `false`, the segment holds no rows a reader can
    ///   see. That is true of an ordinary index, which is derived state, and
    ///   not of the MemWAL index.
    ///
    /// Breaking the contract is not undefined behavior, but queries the index
    /// serves miss rows or return the wrong ones.
    ///
    /// # Errors
    ///
    /// Rejects an empty `name`, unset `covered_fragments` on any index but
    /// the MemWAL system index, and `covering_fields` that repeat a field or
    /// come with no `fields` to key on.
    pub fn try_new_unchecked(mut parts: AddIndexSegmentParts) -> Result<Self> {
        parts.name = non_empty(parts.name, "AddIndexSegment.name")?;
        for file in &parts.files {
            file.validate_digest(&parts.name)?;
        }
        if parts.covered_fragments.is_none() && parts.name != MEM_WAL_INDEX_NAME {
            return Err(Error::invalid_input(format!(
                "AddIndexSegment for index '{}' leaves covered_fragments unset; only the system \
                 index '{MEM_WAL_INDEX_NAME}' may omit its coverage",
                parts.name
            )));
        }
        let mut seen = HashSet::with_capacity(parts.covering_fields.len());
        if let Some(repeated) = parts
            .covering_fields
            .iter()
            .find(|field| !seen.insert(**field))
        {
            return Err(Error::invalid_input(format!(
                "AddIndexSegment for index '{}' declares covering field {repeated:?} more than \
                 once in {:?}",
                parts.name, parts.covering_fields
            )));
        }
        if !parts.covering_fields.is_empty() && parts.fields.is_empty() {
            return Err(Error::invalid_input(format!(
                "AddIndexSegment for index '{}' declares covering fields {:?} but no fields; \
                 at least one field must remain indexed",
                parts.name, parts.covering_fields
            )));
        }
        Ok(Self { parts })
    }

    /// What the segment was built from.
    pub fn parts(&self) -> &AddIndexSegmentParts {
        &self.parts
    }

    /// Take the parts back, e.g. to change one and certify the result again
    /// with [`try_new_unchecked`](Self::try_new_unchecked).
    pub fn into_parts(self) -> AddIndexSegmentParts {
        self.parts
    }

    /// Construct an [`AddIndexSegment`] from [`IndexMetadata`], preserving
    /// keyed vs covering field separation and build provenance.
    ///
    /// The caller must uphold the file and coverage preconditions documented on
    /// [`Self::try_new_unchecked`].
    pub fn from_metadata_unchecked(metadata: &IndexMetadata) -> Result<Self> {
        Self::try_new_unchecked(AddIndexSegmentParts::try_from(metadata)?)
    }

    pub(super) fn apply(&self, state: &mut WorkingManifest) -> ApplyResult<()> {
        reject_frag_reuse_history("AddIndexSegment", &self.parts.name)?;
        let fields = self
            .parts
            .fields
            .iter()
            .map(|field| state.resolve_schema_field(*field, "AddIndexSegment"))
            .collect::<ApplyResult<Vec<_>>>()?;
        let fragment_bitmap = self
            .parts
            .covered_fragments
            .as_ref()
            .map(|fragments| self.resolve_coverage(fragments, state))
            .transpose()?;
        let base_id = self
            .parts
            .base
            .map(|base| state.resolve_base(base))
            .transpose()?;
        let column_group_id = self
            .parts
            .column_group
            .map(|reference| state.resolve_group(reference))
            .transpose()?;
        if column_group_id.is_some() && self.parts.name == MEM_WAL_INDEX_NAME {
            return Err(ApplyError::rejected(format!(
                "AddIndexSegment for the system index '{MEM_WAL_INDEX_NAME}' names a column \
                 group; system indices are not owned by a column group"
            )));
        }

        let covering_fields = self
            .parts
            .covering_fields
            .iter()
            .map(|field| state.resolve_schema_field(*field, "AddIndexSegment"))
            .collect::<ApplyResult<Vec<_>>>()?;
        self.validate_group_ownership(state, column_group_id, base_id, &fields, &covering_fields)?;
        let (fields, covering_fields) =
            Self::lower_covering(&self.parts.name, fields, covering_fields)?;
        let content_digest =
            self.content_digest(column_group_id, state.is_column_group_layout())?;

        let metadata = IndexMetadata {
            uuid: self.parts.uuid,
            name: self.parts.name.clone(),
            fields,
            covering_fields,
            dataset_version: self.reflected_version(state.read_version())?,
            fragment_bitmap,
            index_details: self.parts.index_details.clone(),
            index_version: self.parts.index_version,
            created_at: self.parts.created_at,
            base_id,
            files: (!self.parts.files.is_empty()).then(|| self.parts.files.clone()),
            column_group_id,
            content_digest,
            clustering_id: self
                .parts
                .clustering_id
                .map(|reference| state.resolve_clustering(reference))
                .transpose()?,
            metadata: self.parts.metadata.as_ref().clone(),
            local_fragment_aliases: Default::default(),
            minor_version: self.parts.minor_version,
        };
        // Cannot fail: the constructor refused repeated or keyless covering
        // fields, and distinct references resolve to distinct fields.
        metadata
            .validate_covering_fields()
            .map_err(ApplyError::Internal)?;
        // File digests were checked when the action was constructed; this
        // keeps the apply path from losing or bypassing that check.
        metadata
            .validate_content_digests()
            .map_err(ApplyError::Internal)?;
        state.check_index_beside_tagged_history("AddIndexSegment", &metadata)?;

        state.add_index_segment(metadata)
    }

    /// Check the owner, base and dependency rules of a column-group-owned
    /// segment.
    ///
    /// Ownership and placement are independent. A group-owned segment may live
    /// on any registered `is_dataset_root=false` base: the group's own data
    /// base (a co-located index) or a different false base (an explicit fast
    /// base), and it need not equal `Definition.base_id`. A non-root group
    /// requires its segment to name such a base explicitly; a root group may
    /// keep `base_id=None` (co-located at the dataset root) or use a false
    /// base. A dataset-root-layout (`is_dataset_root = true`) base is never a
    /// valid write target on the column-group layout.
    ///
    /// Every field the segment depends on must belong to the owning group:
    /// nested fields count through their top-level ancestor, and a dependency
    /// that is not a schema field (for example a reserved hidden column)
    /// cannot be covered by any group. Root/global segments keep upstream
    /// behavior, except that the column-group layout does not write new index
    /// files into a true base.
    fn validate_group_ownership(
        &self,
        state: &WorkingManifest,
        owner: Option<u32>,
        base_id: Option<u32>,
        fields: &[i32],
        covering_fields: &[i32],
    ) -> ApplyResult<()> {
        if let Some(target) = base_id
            && let Some(base) = state.bases().find(|base| base.id == target)
            && base.is_dataset_root
            && (owner.is_some() || state.is_column_group_layout())
        {
            return Err(ApplyError::rejected(format!(
                "AddIndexSegment for index '{}' targets base {target} at '{}', which is a \
                 dataset-root-layout (is_dataset_root=true) base; the column-group layout does \
                 not write or move index files into a true base. Use the dataset root or a \
                 registered is_dataset_root=false base, or keep the table in the legacy layout.",
                self.parts.name, base.path
            )));
        }

        let Some(group_id) = owner else {
            return Ok(());
        };
        let Some(definition) = state.group_by_id(group_id) else {
            return Err(ApplyError::Internal(lance_core::Error::internal(format!(
                "AddIndexSegment resolved column group {group_id}, which is not in the working \
                 definitions"
            ))));
        };
        // Placement: `resolve_base` already proved an explicit base is
        // registered, and the true-base guard above rejected a dataset-root
        // layout base. A non-root group has no root placement, so its segment
        // must name a base; an explicit fast base may differ from the group's
        // data base.
        if base_id.is_none()
            && let Some(group_base) = definition.base_id
        {
            return Err(ApplyError::rejected(format!(
                "AddIndexSegment for index '{}' names non-root column group {group_id}, which \
                 lives on {}; a segment of a non-root group must name a registered \
                 is_dataset_root=false base explicitly (its group's base or an explicit fast \
                 base)",
                self.parts.name,
                describe_base(Some(group_base))
            )));
        }

        let owners = top_level_owner_map(&state.schema().fields);
        let (mapped, unmapped) = IndexMetadata::dependency_owners(&owners, fields, covering_fields);
        if let Some(field_id) = unmapped.first().copied() {
            return Err(ApplyError::rejected(format!(
                "AddIndexSegment for index '{}' depends on field {field_id}, which is not a \
                 schema field of the table; column group {group_id} cannot cover it",
                self.parts.name
            )));
        }
        if let Some((field_id, top_level)) = mapped
            .iter()
            .copied()
            .find(|(_, top_level)| !definition.field_ids.contains(top_level))
        {
            return Err(ApplyError::rejected(format!(
                "AddIndexSegment for index '{}' depends on field {field_id} (top-level field \
                 {top_level}), which is not a member of column group {group_id} (members \
                 {:?}); a group-owned index may only depend on its group's fields",
                self.parts.name, definition.field_ids
            )));
        }
        Ok(())
    }

    /// Compute the segment's canonical `content_digest` from its files.
    ///
    /// A group-owned segment must record at least one file and every file must
    /// carry a digest, so a relocation can prove the bytes are unchanged.
    ///
    /// The column-group layout applies the same rule to every new segment,
    /// root/global included: a new segment without per-file digests cannot be
    /// pinned, cached, or relocated, and digest-less data is only readable as
    /// pre-existing legacy/imported metadata. On the legacy layout, a
    /// root/global segment that records no files or leaves any file without a
    /// digest carries no `content_digest`; when every file records a digest,
    /// its digest is recorded too.
    fn content_digest(
        &self,
        owner: Option<u32>,
        column_group_layout: bool,
    ) -> ApplyResult<Option<Vec<u8>>> {
        let files = &self.parts.files;
        if let Some(group_id) = owner {
            if files.is_empty() {
                return Err(ApplyError::rejected(format!(
                    "AddIndexSegment for column-group {group_id} owned index '{}' records no \
                     files; a group-owned segment must record at least one file with a \
                     {CONTENT_DIGEST_LEN}-byte BLAKE3-256 digest so its content_digest can be \
                     computed",
                    self.parts.name
                )));
            }
            if let Some(file) = files.iter().find(|file| file.digest.is_none()) {
                return Err(ApplyError::rejected(format!(
                    "AddIndexSegment for column-group {group_id} owned index '{}' leaves file \
                     '{}' without a digest; every group-owned segment file must record its \
                     {CONTENT_DIGEST_LEN}-byte BLAKE3-256 digest",
                    self.parts.name, file.path
                )));
            }
        } else if column_group_layout {
            if files.is_empty() {
                return Err(ApplyError::rejected(format!(
                    "AddIndexSegment for index '{}' on the column-group layout records no files; \
                     every new segment, root/global included, must record at least one file \
                     with a {CONTENT_DIGEST_LEN}-byte BLAKE3-256 digest so its content_digest \
                     can be computed",
                    self.parts.name
                )));
            }
            if let Some(file) = files.iter().find(|file| file.digest.is_none()) {
                return Err(ApplyError::rejected(format!(
                    "AddIndexSegment for index '{}' on the column-group layout leaves file '{}' \
                     without a digest; every new segment file, root/global included, must \
                     record its {CONTENT_DIGEST_LEN}-byte BLAKE3-256 digest",
                    self.parts.name, file.path
                )));
            }
        } else if files.is_empty() || files.iter().any(|file| file.digest.is_none()) {
            return Ok(None);
        }
        content_digest_of(files)
            .map(Some)
            .map_err(ApplyError::rejection)
    }

    /// Render the action's independent key/covering declaration as the
    /// `IndexMetadata` form a manifest can carry today.
    ///
    /// The action names keys and carried columns separately (the contract in
    /// lance-format/lance#9159), while a manifest without
    /// `FLAG_INDEPENDENT_COVERING_FIELDS` carries the legacy form: one
    /// `fields` list of keyed columns followed by carried ones, with
    /// `covering_fields` naming that trailing subset.
    ///
    /// A disjoint declaration converts exactly. An overlapping one -- a column
    /// both keyed and carried -- has no legacy representation and is rejected
    /// rather than silently flattened, which would drop the fact that the
    /// column is carried. Both this lowering and the rejection come out when a
    /// release implements the flag; the action's own shape does not change.
    pub(super) fn lower_covering(
        name: &str,
        keys: Vec<i32>,
        covering: Vec<i32>,
    ) -> ApplyResult<(Vec<i32>, Vec<i32>)> {
        if covering.is_empty() {
            return Ok((keys, covering));
        }

        let overlapping: Vec<i32> = covering
            .iter()
            .copied()
            .filter(|field| keys.contains(field))
            .collect();
        if !overlapping.is_empty() {
            return Err(ApplyError::Unsupported(Error::not_supported(format!(
                "index '{name}' declares fields {overlapping:?} as both keyed and \
                 covering; that requires FLAG_INDEPENDENT_COVERING_FIELDS, which no \
                 release implements yet (keys {keys:?}, covering {covering:?})"
            ))));
        }

        let mut lowered = keys;
        lowered.extend_from_slice(&covering);
        Ok((lowered, covering))
    }

    /// The version this segment reflects: the one the operation reads, whether
    /// stated or left out.
    ///
    /// A footprint only compares against commits after the read, so nothing
    /// would catch a rewrite landing between an older build and the read, and
    /// the format cannot detect an in-place column rewrite from metadata alone.
    /// Letting the segment name an older version would publish its coverage of
    /// data that has since changed.
    ///
    /// TODO: a segment built elsewhere, from an older snapshot, could be
    /// accepted by pruning its coverage at commit time with
    /// `prune_stale_segment_coverage`, replaying the fragment reuse index. The
    /// `dataset_version` field is kept on the wire for this.
    fn reflected_version(&self, read_version: u64) -> ApplyResult<u64> {
        let Some(version) = self.parts.dataset_version else {
            return Ok(read_version);
        };
        if version > read_version {
            return Err(ApplyError::rejected(format!(
                "AddIndexSegment for index '{}' reflects dataset version {version}, which is \
                 newer than the version {read_version} this operation reads; a segment cannot \
                 reflect data it could not have seen",
                self.parts.name
            )));
        }
        if version < read_version {
            return Err(ApplyError::rejected(format!(
                "AddIndexSegment for index '{}' reflects dataset version {version}, but this \
                 operation reads version {read_version}; compose the transaction against the \
                 segment's build snapshot so that nothing rewritten since is indexed as it was",
                self.parts.name
            )));
        }
        Ok(version)
    }

    fn resolve_coverage(
        &self,
        fragments: &[Ref],
        state: &mut WorkingManifest,
    ) -> ApplyResult<RoaringBitmap> {
        fragments
            .iter()
            .map(|fragment| {
                // Physical index segments built over a locally staged fragment embed
                // provisional fragment IDs (row addresses), so rebasing across a concurrent
                // commit that shifts local fragment allocation would misaddress rows.
                if fragment.local().is_some() {
                    state.note_pins_base_version();
                }
                let id = state.resolve_fragment(*fragment)?;
                u32::try_from(id).map_err(|_| {
                    ApplyError::rejected(format!(
                        "AddIndexSegment for index '{}' covers fragment {id}, which is beyond the \
                         largest fragment id an index can record ({})",
                        self.parts.name,
                        u32::MAX
                    ))
                })
            })
            .collect()
    }

    /// Left to the writer. An index is derived state, so building one normally
    /// changes nothing a reader sees -- but the MemWAL index holds real
    /// unflushed rows, so the answer is not the same for every segment.
    pub(super) fn is_data_change(&self) -> bool {
        self.parts.data_change
    }

    /// A claim on the logical index (what it is, and which fragments the new
    /// segment describes), plus a record of the data it was built from.
    ///
    /// An index is derived state whose segments the query path unions, so two
    /// writers may extend the same index at once. What they may not do is
    /// describe the same fragment twice, which would double-count rows, or
    /// disagree about what the index is.
    ///
    /// A rewrite prunes the fragment from every segment the manifest carries,
    /// but a segment landing after it is not pruned and a reader cannot tell,
    /// so it conflicts (see
    /// [`Part::IndexedFieldData`](super::footprint::Part::IndexedFieldData)).
    /// Deletions, overlays and whole-fragment removals leave a trace a reader
    /// can act on, so they may still run alongside a build.
    pub(super) fn footprint(&self, footprint: &mut Footprint) {
        // A segment owned by an existing group depends on that group's
        // definition and data/index state staying as the writer saw them: a
        // concurrent Update/Drop of the owner, or another write into the same
        // group object, must conflict. A group minted in this operation is
        // covered by the group action's own conservative footprint; a new
        // definition has no committed part to depend on. A V2 group-owned
        // index action does not touch the whole group set: a committed group
        // change elsewhere must not block it.
        let (column_group_id, minted_group) = match self.parts.column_group {
            None => (None, false),
            Some(Ref::Committed(id)) => match u32::try_from(id) {
                Ok(group_id) => (Some(group_id), false),
                // An out-of-range committed group id cannot name a live group;
                // treating it as an unresolvable owner keeps it distinct from
                // root/global rather than merging the two identities.
                Err(_) => (None, true),
            },
            Some(Ref::Local(_)) => (None, true),
        };
        if let Some(group_id) = column_group_id {
            footprint.touch_column_group_definition(group_id);
            footprint.touch_column_group_data(group_id);
        }
        // A group-owned logical index keeps one base; root/global segments may
        // sit on different bases, so their base is left out of the identity and
        // compared per segment.
        let (base_id, base_minted) = if column_group_id.is_some() || minted_group {
            match self.parts.base {
                None => (None, false),
                Some(Ref::Committed(id)) => match u32::try_from(id) {
                    Ok(base_id) => (Some(base_id), false),
                    Err(_) => (None, true),
                },
                Some(Ref::Local(_)) => (None, true),
            }
        } else {
            (None, false)
        };
        footprint.claim_index_segment(
            self.parts.name.clone(),
            IndexIdentity {
                fields: self.parts.fields.clone(),
                covering_fields: self.parts.covering_fields.clone(),
                index_details: self.parts.index_details.clone(),
                column_group_id,
                minted_group,
                base_id,
                base_minted,
            },
            self.parts.covered_fragments.clone(),
        );

        // Keyed and carried columns alike: a carried column can be rewritten
        // while the keyed one is untouched, and the segment would then answer
        // from an obsolete carried value.
        let dependencies: Vec<FieldRef> = self
            .parts
            .fields
            .iter()
            .chain(self.parts.covering_fields.iter())
            .copied()
            .collect();
        // A drop landing first would leave the segment over a field the
        // manifest no longer has. Landing second, it discards the segment as it
        // applies.
        for field in dependencies.iter().copied() {
            footprint.require_field(field);
        }
        for fragment in self
            .parts
            .covered_fragments
            .iter()
            .flatten()
            .filter_map(|fragment| fragment.committed())
        {
            footprint.require_indexed_field_data(fragment, dependencies.iter().copied());
        }
    }
}

impl DeepSizeOf for AddIndexSegmentParts {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        // `prost_types::Any` does not implement DeepSizeOf, but it is only a
        // type url and a byte string, so both are measured directly.
        let index_details = self.index_details.as_ref().map_or(0, |details| {
            std::mem::size_of::<prost_types::Any>()
                + details.type_url.capacity()
                + details.value.capacity()
        });
        self.uuid.as_bytes().deep_size_of_children(context)
            + self.name.deep_size_of_children(context)
            + self.fields.deep_size_of_children(context)
            + self.covering_fields.deep_size_of_children(context)
            + index_details
            + self.covered_fragments.deep_size_of_children(context)
            + self.files.deep_size_of_children(context)
            + self.metadata.deep_size_of_children(context)
    }
}

impl From<&AddIndexSegment> for pb_actions::AddIndexSegment {
    fn from(value: &AddIndexSegment) -> Self {
        Self {
            uuid: Some((&value.parts.uuid).into()),
            name: value.parts.name.clone(),
            fields: value
                .parts
                .fields
                .iter()
                .map(|field| (*field).into())
                .collect(),
            covering_fields: value
                .parts
                .covering_fields
                .iter()
                .map(|field| (*field).into())
                .collect(),
            index_details: value
                .parts
                .index_details
                .as_ref()
                .map(|details| details.as_ref().clone()),
            index_version: Some(value.parts.index_version),
            covered_fragments: value.parts.covered_fragments.as_ref().map(|fragments| {
                pb_actions::FragmentCoverage {
                    fragments: fragments.iter().map(|id| (*id).into()).collect(),
                }
            }),
            files: value
                .parts
                .files
                .iter()
                .map(|file| pb::IndexFile {
                    path: file.path.clone(),
                    size_bytes: file.size_bytes,
                    file_metadata_size_bytes: file.file_metadata_size_bytes.map_or(0, NonZero::get),
                    digest: file.digest.clone(),
                })
                .collect(),
            data_unchanged: !value.parts.data_change,
            base: value.parts.base.map(pb_actions::Ref::from),
            column_group: value.parts.column_group.map(pb_actions::Ref::from),
            created_at: value
                .parts
                .created_at
                .map(|created_at| created_at.timestamp_millis() as u64),
            dataset_version: value.parts.dataset_version,
            minor_version: (value.parts.minor_version != 0).then_some(value.parts.minor_version),
            clustering_id: value.parts.clustering_id.map(Into::into),
            metadata: value.parts.metadata.as_ref().clone(),
        }
    }
}

impl TryFrom<pb_actions::AddIndexSegment> for AddIndexSegment {
    type Error = Error;

    fn try_from(message: pb_actions::AddIndexSegment) -> Result<Self> {
        let created_at = message
            .created_at
            .map(|millis| {
                i64::try_from(millis)
                    .ok()
                    .and_then(chrono::DateTime::from_timestamp_millis)
                    .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "AddIndexSegment.created_at is {millis}ms since the epoch, which is not a \
                         representable timestamp"
                    ))
                })
            })
            .transpose()?;

        Self::try_new_unchecked(AddIndexSegmentParts {
            uuid: Uuid::try_from(&required(message.uuid, "AddIndexSegment.uuid")?)?,
            name: message.name,
            fields: message
                .fields
                .into_iter()
                .map(FieldRef::try_from)
                .collect::<Result<Vec<_>>>()?,
            covering_fields: message
                .covering_fields
                .into_iter()
                .map(FieldRef::try_from)
                .collect::<Result<Vec<_>>>()?,
            index_details: message.index_details.map(Arc::new),
            index_version: message.index_version.unwrap_or_default(),
            covered_fragments: message
                .covered_fragments
                .map(|coverage| {
                    coverage
                        .fragments
                        .into_iter()
                        .map(Ref::try_from)
                        .collect::<Result<Vec<_>>>()
                })
                .transpose()?,
            files: message
                .files
                .into_iter()
                .map(|file| IndexFile {
                    path: file.path,
                    size_bytes: file.size_bytes,
                    file_metadata_size_bytes: NonZero::new(file.file_metadata_size_bytes),
                    digest: file.digest,
                })
                .collect(),
            base: message.base.map(Ref::try_from).transpose()?,
            column_group: message.column_group.map(Ref::try_from).transpose()?,
            created_at,
            dataset_version: message.dataset_version,
            minor_version: message.minor_version.unwrap_or_default(),
            data_change: !message.data_unchanged,
            clustering_id: message.clustering_id.map(Ref::try_from).transpose()?,
            metadata: Arc::new(message.metadata),
        })
    }
}

impl TryFrom<&IndexMetadata> for AddIndexSegmentParts {
    type Error = Error;

    fn try_from(metadata: &IndexMetadata) -> Result<Self> {
        if !metadata.local_fragment_aliases.is_empty() {
            return Err(Error::not_supported(format!(
                "Index segment {} stores provisional fragment ids. Rewrite the index files before \
                 converting to AddIndexSegment",
                metadata.uuid
            )));
        }
        // `AddIndexSegment` carries ownership and per-file digests; apply
        // recomputes the segment digest from those files. A recorded
        // `content_digest` can therefore only be preserved when the files are
        // present and hash to it.
        let files = metadata.files.clone().unwrap_or_default();
        if let Some(content_digest) = &metadata.content_digest {
            if metadata.files.is_none() {
                return Err(Error::not_supported(format!(
                    "Index segment {} records a content_digest but no files; AddIndexSegment \
                     recomputes the digest from its files, so the digest cannot be preserved \
                     without them",
                    metadata.uuid
                )));
            }
            let computed = content_digest_of(&files)?;
            if computed != *content_digest {
                return Err(Error::invalid_input(format!(
                    "Index segment {} records a content_digest that does not match its files; \
                     converting to AddIndexSegment would publish a different digest",
                    metadata.uuid
                )));
            }
        }
        metadata.validate_covering_fields()?;
        metadata.validate_content_digests()?;
        let fields = metadata
            .keyed_fields()
            .iter()
            .copied()
            .map(FieldRef::Committed)
            .collect();
        let covering_fields = metadata
            .covering_fields
            .iter()
            .copied()
            .map(FieldRef::Committed)
            .collect();
        let covered_fragments = metadata
            .fragment_bitmap
            .as_ref()
            .map(|ids| ids.iter().map(|id| Ref::Committed(u64::from(id))).collect());
        Ok(Self {
            uuid: metadata.uuid,
            name: metadata.name.clone(),
            fields,
            covering_fields,
            index_details: metadata.index_details.clone(),
            index_version: metadata.index_version,
            covered_fragments,
            files,
            base: metadata.base_id.map(|id| Ref::Committed(u64::from(id))),
            column_group: metadata
                .column_group_id
                .map(|id| Ref::Committed(u64::from(id))),
            created_at: metadata.created_at,
            dataset_version: Some(metadata.dataset_version),
            clustering_id: metadata
                .clustering_id
                .map(|id| Ref::Committed(u64::from(id))),
            metadata: Arc::new(metadata.metadata.clone()),
            data_change: metadata.name == MEM_WAL_INDEX_NAME,
            minor_version: metadata.minor_version,
        })
    }
}

impl TryFrom<IndexMetadata> for AddIndexSegmentParts {
    type Error = Error;

    fn try_from(metadata: IndexMetadata) -> Result<Self> {
        Self::try_from(&metadata)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature_flags::FLAG_OBJECT_METADATA;
    use crate::format::{BasePath, ClusteringDefinition, DataFile};
    use crate::system_index::mem_wal::{MemWalIndexDetails, new_mem_wal_index_meta};
    use crate::transaction::action::test_support::frag_reuse::{
        btree_details, history, table, tagged_history, vector_details,
    };
    use crate::transaction::action::test_support::{
        added_field, apply, apply_with_indices, backed_manifest, unbacked_manifest,
    };
    use crate::transaction::action::{
        Action, AddBase, AddColumnGroup, AddDataFile, AddField, AddFragment, AddFragmentParts,
        AdjustIndexCoverage, AdjustIndexCoverageParts, CompositeOperation, DropColumnGroup,
        DropField, RemoveIndexSegment, ResetTable, TombstoneFieldData, UserStep,
    };
    use crate::transaction::test_support::{default_build_config, sample_index_metadata};
    use crate::transaction::{Operation, ReadVersionState, Transaction};
    use lance_core::ROW_ID_FIELD_ID;
    use lance_file::version::ConcreteFileVersion;
    use rstest::rstest;

    fn segment(name: &str, fields: Vec<FieldRef>) -> AddIndexSegment {
        AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            uuid: Uuid::new_v4(),
            name: name.into(),
            fields,
            covering_fields: Vec::new(),
            index_details: None,
            index_version: 1,
            covered_fragments: Some(vec![Ref::Committed(0)]),
            files: Vec::new(),
            base: None,
            column_group: None,
            created_at: None,
            dataset_version: None,
            clustering_id: None,
            metadata: Default::default(),
            data_change: false,
            minor_version: 0,
        })
        .unwrap()
    }

    #[rstest]
    #[case::plain(None, false)]
    #[case::clustering(Some(7), false)]
    #[case::metadata(None, true)]
    #[case::both(Some(7), true)]
    fn test_add_index_segment_records_coverage_and_the_version_it_describes(
        #[case] clustering_id: Option<u32>,
        #[case] has_metadata: bool,
    ) {
        let mut manifest = backed_manifest();
        if let Some(id) = clustering_id {
            manifest.clustering.push(ClusteringDefinition {
                id,
                columns: vec![0],
                provider: "org.example.cluster".into(),
                version: 1,
            });
            manifest.max_clustering_id = id;
        }
        let metadata = if has_metadata {
            HashMap::from([("org.example.unknown".into(), "segment".into())])
        } else {
            HashMap::new()
        };
        let action = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            clustering_id: clustering_id.map(|id| Ref::Committed(u64::from(id))),
            metadata: Arc::new(metadata.clone()),
            files: vec![IndexFile {
                path: "index.idx".into(),
                size_bytes: 1024,
                file_metadata_size_bytes: None,
                digest: None,
            }],
            ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
        })
        .unwrap();

        let (next, indices) = apply_with_indices(
            &manifest,
            vec![Action::AddIndexSegment(action.clone())],
            Vec::new(),
        )
        .unwrap();

        assert_eq!(indices.len(), 1);
        let index = &indices[0];
        assert_eq!(index.uuid, action.parts().uuid);
        assert_eq!(index.name, "by_a");
        assert_eq!(index.fields, vec![0]);
        assert_eq!(index.fragment_bitmap, Some([0].into_iter().collect()));
        assert_eq!(index.files, Some(action.parts().files.clone()));
        // A segment that does not say what it reflects reflects the version the
        // operation read, so replaying it elsewhere restamps it.
        assert_eq!(index.dataset_version, manifest.version);
        assert!(index.dataset_version < next.version);
        assert_eq!(index.clustering_id, clustering_id);
        assert_eq!(index.metadata, metadata);
        assert_eq!(
            next.writer_feature_flags & FLAG_OBJECT_METADATA != 0,
            clustering_id.is_some() || has_metadata
        );
        assert_eq!(next.reader_feature_flags & FLAG_OBJECT_METADATA, 0);
    }

    /// An owner named on the wire survives decoding and encoding in both
    /// reference forms; a root/global segment keeps `column_group` absent.
    #[test]
    fn test_add_index_segment_column_group_roundtrips_on_the_wire() {
        let base =
            pb_actions::AddIndexSegment::from(&segment("by_a", vec![FieldRef::Committed(0)]));
        assert!(base.column_group.is_none());

        for reference in [Ref::Committed(3), Ref::Local(0)] {
            let message = pb_actions::AddIndexSegment {
                column_group: Some(pb_actions::Ref::from(reference)),
                ..pb_actions::AddIndexSegment::from(&segment("by_a", vec![FieldRef::Committed(0)]))
            };
            let decoded = AddIndexSegment::try_from(message).unwrap();
            assert_eq!(decoded.parts().column_group, Some(reference));
            let roundtrip = pb_actions::AddIndexSegment::from(&decoded);
            assert_eq!(
                roundtrip.column_group,
                Some(pb_actions::Ref::from(reference))
            );
        }
    }

    /// Per-file digests survive the action wire and apply. A root/global
    /// segment that leaves a file digest-less stays digest-less; a segment
    /// whose files all record digests gets a computed `content_digest`.
    #[test]
    fn test_add_index_segment_preserves_file_digests() {
        let file = |digest: Option<Vec<u8>>| IndexFile {
            path: "index.idx".into(),
            size_bytes: 1024,
            file_metadata_size_bytes: None,
            digest,
        };
        let digest = vec![0x5A; crate::format::CONTENT_DIGEST_LEN];
        let action = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            files: vec![file(Some(digest.clone())), file(None)],
            ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
        })
        .unwrap();

        let message = pb_actions::AddIndexSegment::from(&action);
        assert_eq!(message.files[0].digest, Some(digest.clone()));
        assert_eq!(message.files[1].digest, None);
        let decoded = AddIndexSegment::try_from(message).unwrap();
        assert_eq!(decoded, action);
        assert_eq!(decoded.parts().files[0].digest, Some(digest.clone()));

        let (_, indices) = apply_with_indices(
            &backed_manifest(),
            vec![Action::AddIndexSegment(decoded)],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices[0].files, Some(action.parts().files.clone()));
        assert_eq!(indices[0].column_group_id, None);
        assert_eq!(indices[0].content_digest, None);

        let digested = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            files: vec![file(Some(digest))],
            ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
        })
        .unwrap();
        let (_, indices) = apply_with_indices(
            &backed_manifest(),
            vec![Action::AddIndexSegment(digested)],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices[0].column_group_id, None);
        assert_eq!(
            indices[0].content_digest,
            Some(content_digest_of(&indices[0].files.clone().unwrap()).unwrap())
        );
    }

    #[rstest]
    #[case::empty(0)]
    #[case::short(31)]
    #[case::long(33)]
    fn test_add_index_segment_rejects_malformed_file_digests(#[case] len: usize) {
        let bad = IndexFile {
            path: "index.idx".into(),
            size_bytes: 1024,
            file_metadata_size_bytes: None,
            digest: Some(vec![0xAB; len]),
        };
        let error = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            files: vec![bad],
            ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
        })
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("file 'index.idx' digest"),
            "{error}"
        );
        assert!(
            error.to_string().contains(&format!("{len} bytes")),
            "{error}"
        );

        // The wire path reaches the same check when the action is constructed.
        let message = pb_actions::AddIndexSegment {
            files: vec![pb::IndexFile {
                path: "index.idx".into(),
                size_bytes: 1024,
                file_metadata_size_bytes: 0,
                digest: Some(vec![0xAB; len]),
            }],
            ..pb_actions::AddIndexSegment::from(&segment("by_a", vec![FieldRef::Committed(0)]))
        };
        let error = AddIndexSegment::try_from(message).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("file 'index.idx' digest"),
            "{error}"
        );
    }

    /// Converting an `IndexMetadata` to this action preserves the owner and
    /// per-file digests. A recorded `content_digest` can only be represented
    /// when its files are present and hash to it; apply recomputes it.
    #[test]
    fn test_metadata_owner_and_digest_convert_to_add_index_segment() {
        let files = vec![IndexFile {
            path: "index.idx".into(),
            size_bytes: 16,
            file_metadata_size_bytes: None,
            digest: Some(vec![0x22; crate::format::CONTENT_DIGEST_LEN]),
        }];
        let content_digest = content_digest_of(&files).unwrap();
        let mut owned = sample_index_metadata("by_a");
        owned.column_group_id = Some(3);
        owned.files = Some(files.clone());
        owned.content_digest = Some(content_digest);
        let action = AddIndexSegment::from_metadata_unchecked(&owned).unwrap();
        assert_eq!(action.parts().column_group, Some(Ref::Committed(3)));
        assert_eq!(action.parts().files, files);

        // Ownership is carried even when the legacy entry has no files; apply
        // enforces the group-owned digest requirement, not the conversion.
        let mut owner_only = sample_index_metadata("by_a");
        owner_only.column_group_id = Some(3);
        let action = AddIndexSegment::from_metadata_unchecked(&owner_only).unwrap();
        assert_eq!(action.parts().column_group, Some(Ref::Committed(3)));

        // A content_digest without files cannot be preserved.
        let mut digested = sample_index_metadata("by_a");
        digested.content_digest = Some(vec![0x11; crate::format::CONTENT_DIGEST_LEN]);
        let error = AddIndexSegment::from_metadata_unchecked(&digested).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
        assert!(error.to_string().contains("no files"), "{error}");
        assert!(error.to_string().contains("content_digest"), "{error}");

        // A content_digest that disagrees with the files cannot be preserved.
        let mut mismatched = sample_index_metadata("by_a");
        mismatched.files = Some(files.clone());
        mismatched.content_digest = Some(vec![0x11; crate::format::CONTENT_DIGEST_LEN]);
        let error = AddIndexSegment::from_metadata_unchecked(&mismatched).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("does not match its files"),
            "{error}"
        );

        // Per-file digests without a recorded content_digest still convert;
        // apply computes the digest from the files.
        let mut with_file_digest = sample_index_metadata("by_a");
        with_file_digest.files = Some(files.clone());
        let action = AddIndexSegment::from_metadata_unchecked(&with_file_digest).unwrap();
        assert_eq!(action.parts().files, files);
    }

    /// The stated minor version is recorded on a table that tracks minor
    /// versions, including one that opts in within the same operation, and
    /// dropped on one that does not.
    #[rstest::rstest]
    #[case::tracked(true, false, 3)]
    #[case::opted_in_together(false, true, 3)]
    #[case::untracked(false, false, 0)]
    fn test_add_index_segment_records_its_minor_version(
        #[case] tracked: bool,
        #[case] opt_in: bool,
        #[case] expected: u32,
    ) {
        let mut manifest = backed_manifest();
        if tracked {
            manifest.writer_feature_flags |= crate::feature_flags::FLAG_INDEX_MINOR_VERSIONS;
        }
        let mut actions = Vec::new();
        if opt_in {
            actions.push(Action::ConfigUpdate(
                crate::transaction::action::ConfigUpdate::default().with_config(
                    crate::transaction::UpdateMap {
                        update_entries: vec![
                            (crate::feature_flags::INDEX_MINOR_VERSIONS_KEY, Some("true")).into(),
                        ],
                        replace: false,
                    },
                ),
            ));
        }
        actions.push(Action::AddIndexSegment(
            AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                minor_version: 3,
                ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
            })
            .unwrap(),
        ));
        let (next, indices) = apply_with_indices(&manifest, actions, Vec::new()).unwrap();
        assert_eq!(indices[0].minor_version, expected);
        assert_eq!(
            crate::feature_flags::tracks_index_minor_versions(&next),
            expected != 0
        );
    }

    /// A segment that does not say what it reflects reflects the version its
    /// writer read -- not whatever version the set ends up landing on. The two
    /// are the same only when the commit is uncontended; after a lost race the
    /// manifest has moved on while the segment has not.
    #[test]
    fn test_a_relocated_segment_reflects_the_version_it_was_built_against() {
        // Stand in for a retry: the set was built against `read_version` and is
        // being applied to a manifest two commits further along.
        let read = backed_manifest();
        let mut manifest = read.clone();
        manifest.version += 2;
        let read_version = read.version;

        let transaction = Transaction::new(
            read_version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "step",
                vec![Action::AddIndexSegment(segment(
                    "by_a",
                    vec![FieldRef::Committed(0)],
                ))],
            )])),
            None,
        );
        let (_, indices) = transaction
            .build_manifest_with_read_version(
                Some(&manifest),
                Vec::new(),
                "tx.txn",
                &default_build_config(),
                Some(ReadVersionState {
                    manifest: &read,
                    indices: &[],
                }),
            )
            .unwrap();

        assert_eq!(indices[0].dataset_version, read_version);
    }

    /// The bound on an explicit `dataset_version` is the version the set read,
    /// for the same reason: a segment cannot reflect data its writer could not
    /// have seen, however far the manifest has moved since.
    #[test]
    fn test_a_segment_cannot_reflect_a_version_committed_after_the_one_it_read() {
        let read = backed_manifest();
        let mut manifest = read.clone();
        manifest.version += 2;
        let read_version = read.version;

        let transaction = Transaction::new(
            read_version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "step",
                vec![Action::AddIndexSegment(
                    AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                        dataset_version: Some(read_version + 1),
                        ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                    })
                    .unwrap(),
                )],
            )])),
            None,
        );
        let error = transaction
            .build_manifest_with_read_version(
                Some(&manifest),
                Vec::new(),
                "tx.txn",
                &default_build_config(),
                Some(ReadVersionState {
                    manifest: &read,
                    indices: &[],
                }),
            )
            .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("could not have seen"), "{error}");
    }

    /// The footprint only compares against commits after the read, so nothing
    /// would catch a rewrite between the build and the read; a segment has to
    /// have been built from the snapshot the operation reads.
    /// A segment indexes schema fields; a reserved id names a column of one
    /// data file, which no index can be keyed on or carry.
    #[rstest]
    #[case::keyed(segment("idx", vec![FieldRef::Committed(ROW_ID_FIELD_ID)]))]
    #[case::carried(AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
        covering_fields: vec![FieldRef::Committed(ROW_ID_FIELD_ID)],
        ..segment("idx", vec![FieldRef::Committed(0)]).into_parts()
    }).unwrap())]
    fn test_a_segment_over_a_reserved_field_id_is_rejected(#[case] action: AddIndexSegment) {
        let error = apply_with_indices(
            &backed_manifest(),
            vec![Action::AddIndexSegment(action)],
            Vec::new(),
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("names reserved field id -3"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_a_segment_built_before_the_version_read_is_rejected() {
        let manifest = backed_manifest();
        let error = apply_with_indices(
            &manifest,
            vec![Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    dataset_version: Some(manifest.version - 1),
                    ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                })
                .unwrap(),
            )],
            Vec::new(),
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("build snapshot"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_a_segment_stating_the_version_read_commits() {
        let manifest = backed_manifest();
        let (_, indices) = apply_with_indices(
            &manifest,
            vec![Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    dataset_version: Some(manifest.version),
                    ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                })
                .unwrap(),
            )],
            Vec::new(),
        )
        .unwrap();

        assert_eq!(indices[0].dataset_version, manifest.version);
    }

    #[test]
    fn test_a_segment_reflecting_a_future_version_is_rejected() {
        let manifest = backed_manifest();
        let error = apply_with_indices(
            &manifest,
            vec![Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    dataset_version: Some(manifest.version + 1),
                    ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                })
                .unwrap(),
            )],
            Vec::new(),
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("could not have seen"),
            "unexpected error: {error}"
        );
    }

    /// The action names keys and carried columns independently, but a manifest
    /// can only carry the legacy form -- one `fields` list with the carried
    /// columns as its tail -- until a release implements
    /// `FLAG_INDEPENDENT_COVERING_FIELDS`. Apply converts between the two.
    #[test]
    fn test_a_disjoint_covering_declaration_lowers_to_the_legacy_form() {
        let (next, indices) = apply_with_indices(
            &backed_manifest(),
            vec![
                Action::AddField(AddField::new(0, added_field("carried"))),
                Action::AddIndexSegment(
                    AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                        covering_fields: vec![FieldRef::Local(0)],
                        ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                    })
                    .unwrap(),
                ),
            ],
            Vec::new(),
        )
        .unwrap();

        let carried = next.schema.field("carried").unwrap().id;
        assert_eq!(indices[0].fields, vec![0, carried]);
        assert_eq!(indices[0].covering_fields, vec![carried]);
    }

    /// A column both keyed and carried has no legacy representation: dropping
    /// it from `covering_fields` would leave the manifest claiming only that
    /// the index is keyed on the column, losing the fact that it also serves
    /// the column's values. Reject rather than publish the weaker claim.
    #[test]
    fn test_a_covering_field_that_is_also_a_key_is_rejected_for_now() {
        let error = apply_with_indices(
            &backed_manifest(),
            vec![Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    covering_fields: vec![FieldRef::Committed(0)],
                    ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                })
                .unwrap(),
            )],
            Vec::new(),
        )
        .unwrap_err();

        assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("FLAG_INDEPENDENT_COVERING_FIELDS"),
            "unexpected error: {error}"
        );
    }

    #[rstest]
    #[case::carried_twice(
        vec![FieldRef::Committed(0)],
        vec![FieldRef::Committed(1), FieldRef::Committed(1)],
        "more than once"
    )]
    #[case::carried_without_keys(Vec::new(), vec![FieldRef::Committed(1)], "no fields")]
    fn test_a_malformed_covering_declaration_is_refused_on_construction(
        #[case] fields: Vec<FieldRef>,
        #[case] covering_fields: Vec<FieldRef>,
        #[case] message: &str,
    ) {
        let error = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            covering_fields,
            ..segment("idx", fields).into_parts()
        })
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains(message),
            "unexpected error: {error}"
        );
    }

    #[rstest]
    #[case::plain(false)]
    #[case::metadata(true)]
    fn test_a_second_segment_extends_the_same_index(#[case] has_metadata: bool) {
        let manifest = two_fragment_manifest();
        let mut existing = sample_index_metadata("by_a");
        existing
            .metadata
            .insert("org.example.unknown".into(), "old".into());
        let added = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            covered_fragments: Some(vec![Ref::Committed(1)]),
            metadata: Arc::new(if has_metadata {
                HashMap::from([("org.example.unknown".into(), "new".into())])
            } else {
                HashMap::new()
            }),
            ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
        })
        .unwrap();

        let (_, indices) = apply_with_indices(
            &manifest,
            vec![Action::AddIndexSegment(added.clone())],
            vec![existing.clone()],
        )
        .unwrap();

        // A logical index is the set of segments sharing a name, so adding one
        // leaves the other in place rather than replacing it.
        assert_eq!(indices.len(), 2);
        let uuids = indices.iter().map(|index| index.uuid).collect::<Vec<_>>();
        assert!(uuids.contains(&existing.uuid));
        assert!(uuids.contains(&added.parts().uuid));
        assert_eq!(
            indices.iter().find(|index| index.uuid == existing.uuid),
            Some(&existing)
        );
        let new_segment = indices
            .iter()
            .find(|index| index.uuid == added.parts().uuid)
            .unwrap();
        assert_eq!(&new_segment.metadata, added.parts().metadata.as_ref());
    }

    fn two_fragment_manifest() -> crate::format::Manifest {
        let mut manifest = backed_manifest();
        let mut second = manifest.fragments[0].clone();
        second.id = 1;
        second.files[0].path = "data/1.lance".into();
        manifest.fragments = Arc::new(vec![manifest.fragments[0].clone(), second]);
        manifest
    }

    fn type_url(url: &str) -> Option<Arc<prost_types::Any>> {
        details(url, Vec::new())
    }

    fn details(url: &str, value: Vec<u8>) -> Option<Arc<prost_types::Any>> {
        Some(Arc::new(prost_types::Any {
            type_url: url.into(),
            value,
        }))
    }

    /// The query path unions a logical index's segments, so they have to agree
    /// on what the index is and not describe a fragment twice.
    #[rstest]
    #[case::different_keyed_field(
        |added: &mut AddIndexSegmentParts| added.fields = vec![FieldRef::Committed(1)],
        Some("fields")
    )]
    #[case::different_carried_field(
        |added: &mut AddIndexSegmentParts| added.covering_fields = vec![FieldRef::Committed(1)],
        Some("fields")
    )]
    #[case::different_index_type(
        |added: &mut AddIndexSegmentParts| added.index_details = type_url("other.Type"),
        Some("type")
    )]
    #[case::overlapping_coverage(
        |added: &mut AddIndexSegmentParts| added.covered_fragments = Some(vec![Ref::Committed(0)]),
        Some("fragment 0")
    )]
    #[case::compatible_and_disjoint(
        |_: &mut AddIndexSegmentParts| {},
        None
    )]
    // Rejections here are permanent, and segments of one index legitimately
    // differ in details: a per-build training knob, say, or a different metric
    // that only the query path can judge.
    #[case::different_details_payload(
        |added: &mut AddIndexSegmentParts| added.index_details = details("btree.Details", vec![1, 2]),
        None
    )]
    fn test_a_segment_must_be_compatible_with_the_rest_of_its_index(
        #[case] change: fn(&mut AddIndexSegmentParts),
        #[case] rejected_for: Option<&str>,
    ) {
        let mut manifest = two_fragment_manifest();
        manifest.schema =
            lance_core::datatypes::Schema::try_from(&arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("a", arrow_schema::DataType::Int32, false),
                arrow_schema::Field::new("b", arrow_schema::DataType::Int32, false),
            ]))
            .unwrap();
        let existing = IndexMetadata {
            index_details: type_url("btree.Details"),
            ..sample_index_metadata("shared")
        };
        let mut added = AddIndexSegmentParts {
            index_details: type_url("btree.Details"),
            covered_fragments: Some(vec![Ref::Committed(1)]),
            ..segment("shared", vec![FieldRef::Committed(0)]).into_parts()
        };
        change(&mut added);
        let added = AddIndexSegment::try_new_unchecked(added).unwrap();

        let result = apply_with_indices(
            &manifest,
            vec![Action::AddIndexSegment(added)],
            vec![existing],
        );

        match rejected_for {
            None => {
                result.unwrap();
            }
            Some(reason) => {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
                let message = error.to_string();
                assert!(message.contains("shared"), "{message}");
                assert!(message.contains(reason), "{message}");
            }
        }
    }

    /// Two segments added by one operation are checked against each other just
    /// as a segment is checked against one already committed.
    #[rstest]
    #[case::overlapping_coverage(
        |second: &mut AddIndexSegmentParts| {
            second.covered_fragments = Some(vec![Ref::Committed(0)])
        },
        "fragment 0"
    )]
    #[case::different_index_type(
        |second: &mut AddIndexSegmentParts| second.index_details = type_url("bitmap.Details"),
        "type"
    )]
    fn test_two_segments_added_by_one_operation_must_agree(
        #[case] change: fn(&mut AddIndexSegmentParts),
        #[case] rejected_for: &str,
    ) {
        let first = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            index_details: type_url("btree.Details"),
            ..segment("shared", vec![FieldRef::Committed(0)]).into_parts()
        })
        .unwrap();
        let mut second = AddIndexSegmentParts {
            index_details: type_url("btree.Details"),
            covered_fragments: Some(vec![Ref::Committed(1)]),
            ..segment("shared", vec![FieldRef::Committed(0)]).into_parts()
        };
        change(&mut second);
        let second = AddIndexSegment::try_new_unchecked(second).unwrap();

        let error = apply_with_indices(
            &two_fragment_manifest(),
            vec![
                Action::AddIndexSegment(first),
                Action::AddIndexSegment(second),
            ],
            Vec::new(),
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains(rejected_for), "{error}");
    }

    /// An operation is only answerable for the indices it adds to or adjusts.
    /// Removing a segment leaves the rest of the index as it was, so it does
    /// not count.
    #[test]
    fn test_only_indices_the_operation_adds_to_or_adjusts_are_validated() {
        let mut manifest = two_fragment_manifest();
        let mut third = manifest.fragments[1].clone();
        third.id = 2;
        third.files[0].path = "data/2.lance".into();
        manifest.fragments = Arc::new(manifest.fragments.iter().cloned().chain([third]).collect());
        let inconsistent = |details: &str, fragment: u32| IndexMetadata {
            index_details: type_url(details),
            fragment_bitmap: Some([fragment].into_iter().collect()),
            ..sample_index_metadata("mixed")
        };
        let existing = vec![
            inconsistent("btree.Details", 0),
            inconsistent("bitmap.Details", 1),
            inconsistent("inverted.Details", 2),
        ];
        let removed = existing[0].uuid;
        let adjusted = existing[1].uuid;

        let (_, indices) = apply_with_indices(
            &manifest,
            vec![
                Action::AddIndexSegment(segment("other", vec![FieldRef::Committed(0)])),
                Action::RemoveIndexSegment(
                    RemoveIndexSegment::try_new_unchecked(removed, "mixed", false).unwrap(),
                ),
            ],
            existing.clone(),
        )
        .unwrap();
        assert_eq!(indices.len(), 3);

        let error = apply_with_indices(
            &manifest,
            vec![Action::AdjustIndexCoverage(
                AdjustIndexCoverage::try_new_unchecked(AdjustIndexCoverageParts {
                    uuid: adjusted,
                    name: "mixed".into(),
                    add_fragments: Vec::new(),
                    remove_fragments: Vec::new(),
                    fields: vec![FieldRef::Committed(0)],
                    covering_fields: Vec::new(),
                })
                .unwrap(),
            )],
            existing,
        )
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("mixed"), "{error}");
    }

    /// A reset discards the segments that were there and the ones added before
    /// it; a segment added after it describes the new table.
    #[test]
    fn test_a_reset_keeps_only_segments_added_after_it() {
        let (next, indices) = apply_with_indices(
            &backed_manifest(),
            vec![
                Action::AddIndexSegment(segment("early", vec![FieldRef::Committed(0)])),
                Action::ResetTable(ResetTable),
                Action::AddField(AddField::new(0, added_field("fresh"))),
                Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                    id: Ref::Local(0),
                    physical_rows: 4,
                    row_id_meta: None,
                    last_updated_at_version_meta: None,
                    created_at_version_meta: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    data_change: true,
                })),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Local(0),
                        DataFile::new_unstarted("data/fresh.lance", ConcreteFileVersion::V2_0),
                        vec![FieldRef::Local(0)],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
                Action::AddIndexSegment(
                    AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                        covered_fragments: Some(vec![Ref::Local(0)]),
                        ..segment("fresh", vec![FieldRef::Local(0)]).into_parts()
                    })
                    .unwrap(),
                ),
            ],
            vec![sample_index_metadata("old")],
        )
        .unwrap();

        let field = next.schema.field("fresh").unwrap().id;
        let fragment = next.fragments[0].id as u32;
        assert_eq!(indices.len(), 1, "{indices:?}");
        assert_eq!(indices[0].name, "fresh");
        assert_eq!(indices[0].fields, vec![field]);
        assert_eq!(
            indices[0].fragment_bitmap,
            Some([fragment].into_iter().collect())
        );
    }

    #[test]
    fn test_a_fragment_id_an_index_cannot_record_is_rejected() {
        let beyond = u64::from(u32::MAX) + 1;
        let error = apply_with_indices(
            &backed_manifest(),
            vec![Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    covered_fragments: Some(vec![Ref::Committed(beyond)]),
                    ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                })
                .unwrap(),
            )],
            Vec::new(),
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains(&beyond.to_string()), "{error}");
    }

    #[rstest]
    #[case::beyond_chrono(i64::MAX as u64)]
    #[case::beyond_i64(u64::MAX)]
    fn test_an_unrepresentable_created_at_is_rejected(#[case] millis: u64) {
        let message = pb_actions::AddIndexSegment {
            created_at: Some(millis),
            ..pb_actions::AddIndexSegment::from(&segment("by_a", vec![FieldRef::Committed(0)]))
        };

        let error = AddIndexSegment::try_from(message).unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("AddIndexSegment.created_at"),
            "{error}"
        );
    }

    /// `Local(0)` is a different field in each operation that mints one, so the
    /// check has to compare what the tokens resolved to.
    #[test]
    fn test_local_tokens_from_separate_operations_are_different_fields() {
        let mint_and_index = |fragment: u64| {
            vec![
                Action::AddField(AddField::new(0, added_field("c"))),
                Action::AddIndexSegment(
                    AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                        covered_fragments: Some(vec![Ref::Committed(fragment)]),
                        ..segment("shared", vec![FieldRef::Local(0)]).into_parts()
                    })
                    .unwrap(),
                ),
            ]
        };
        let manifest = two_fragment_manifest();
        let (next, indices) = apply_with_indices(&manifest, mint_and_index(0), Vec::new()).unwrap();

        let mut second = mint_and_index(1);
        second[0] = Action::AddField(AddField::new(0, added_field("d")));
        let error = apply_with_indices(&next, second, indices).unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("fields"), "{error}");
    }

    #[test]
    fn test_a_segment_base_resolves_to_a_committed_or_minted_base() {
        let mut manifest = backed_manifest();
        manifest.base_paths = [(
            3,
            BasePath::new(3, "s3://bucket/committed".into(), None, false),
        )]
        .into_iter()
        .collect();
        let (next, indices) = apply_with_indices(
            &manifest,
            vec![
                Action::AddBase(AddBase::new(
                    0,
                    BasePath::new(0, "s3://bucket/minted".into(), None, false),
                )),
                Action::AddIndexSegment(
                    AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                        base: Some(Ref::Committed(3)),
                        ..segment("committed", vec![FieldRef::Committed(0)]).into_parts()
                    })
                    .unwrap(),
                ),
                Action::AddIndexSegment(
                    AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                        base: Some(Ref::Local(0)),
                        ..segment("minted", vec![FieldRef::Committed(0)]).into_parts()
                    })
                    .unwrap(),
                ),
            ],
            Vec::new(),
        )
        .unwrap();

        let base_of = |name: &str| {
            indices
                .iter()
                .find(|index| index.name == name)
                .unwrap()
                .base_id
        };
        let minted = next
            .base_paths
            .values()
            .find(|base| base.path == "s3://bucket/minted")
            .unwrap()
            .id;
        assert_eq!(base_of("committed"), Some(3));
        assert_eq!(base_of("minted"), Some(minted));
    }

    #[rstest]
    #[case::unbound_local_token(Ref::Local(0), "local base token 0")]
    #[case::committed_id_the_manifest_lacks(Ref::Committed(0), "base id 0")]
    fn test_a_segment_base_must_exist(#[case] base: Ref, #[case] expected: &str) {
        let error = apply_with_indices(
            &backed_manifest(),
            vec![Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    base: Some(base),
                    ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                })
                .unwrap(),
            )],
            Vec::new(),
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains(expected), "{error}");
    }

    #[test]
    fn test_re_adding_a_segment_is_rejected() {
        let existing = sample_index_metadata("by_a");
        let error = apply_with_indices(
            &backed_manifest(),
            vec![Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    uuid: existing.uuid,
                    ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                })
                .unwrap(),
            )],
            vec![existing],
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("cannot be replaced"),
            "unexpected error: {error}"
        );
        assert!(
            error.to_string().contains("content_digest"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_unrecorded_coverage_is_not_the_same_as_covering_nothing() {
        let manifest = backed_manifest();
        let mem_wal =
            new_mem_wal_index_meta(manifest.version, MemWalIndexDetails::default()).unwrap();
        let unknown = AddIndexSegment::try_new_unchecked(mem_wal.try_into().unwrap()).unwrap();
        let empty = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            covered_fragments: Some(Vec::new()),
            ..segment("empty", vec![]).into_parts()
        })
        .unwrap();

        let (_, indices) = apply_with_indices(
            &manifest,
            vec![
                Action::AddIndexSegment(unknown),
                Action::AddIndexSegment(empty),
            ],
            Vec::new(),
        )
        .unwrap();

        let bitmap_of = |name: &str| {
            indices
                .iter()
                .find(|index| index.name == name)
                .unwrap()
                .fragment_bitmap
                .clone()
        };
        assert_eq!(bitmap_of(MEM_WAL_INDEX_NAME), None);
        assert_eq!(bitmap_of("empty"), Some(RoaringBitmap::new()));
    }

    /// Only the system indices go without recorded coverage. A user index
    /// segment that does not say which fragments it describes would be served
    /// for every fragment, including ones it has no entries for.
    #[test]
    fn test_a_user_index_segment_must_record_its_coverage() {
        let error = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            covered_fragments: None,
            ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
        })
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("by_a"), "{message}");
        assert!(message.contains("covered_fragments"), "{message}");
    }

    #[test]
    fn test_a_segment_can_cover_a_fragment_minted_in_the_same_operation() {
        // Indexing what an operation just wrote is the point of composing the
        // two, and the fragment has no committed id until this apply runs.
        let (_, indices) = apply_with_indices(
            &backed_manifest(),
            vec![
                Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                    id: Ref::Local(0),
                    physical_rows: 10,
                    row_id_meta: None,
                    last_updated_at_version_meta: None,
                    created_at_version_meta: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    data_change: true,
                })),
                Action::AddIndexSegment(
                    AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                        covered_fragments: Some(vec![Ref::Committed(0), Ref::Local(0)]),
                        ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                    })
                    .unwrap(),
                ),
            ],
            Vec::new(),
        )
        .unwrap();

        assert_eq!(
            indices[0].fragment_bitmap,
            Some([0, 1].into_iter().collect())
        );
    }

    #[test]
    fn test_a_segment_can_index_a_field_minted_in_the_same_operation() {
        let (next, indices) = apply_with_indices(
            &backed_manifest(),
            vec![
                Action::AddField(AddField::new(0, added_field("added"))),
                Action::AddIndexSegment(segment("by_added", vec![FieldRef::Local(0)])),
            ],
            Vec::new(),
        )
        .unwrap();

        let field = next.schema.field("added").unwrap();
        assert_eq!(indices[0].fields, vec![field.id]);
    }

    /// A rewrite prunes the segments that were there when it ran. One added
    /// after it, in the same operation, was built over the rewritten data and
    /// keeps its coverage; one added before it describes the replaced values.
    /// A re-encode with `data_change` false replaces no values, so it prunes
    /// neither.
    #[rstest]
    #[case::segment_after_the_rewrite(true, true, Some([0].into_iter().collect()))]
    #[case::segment_before_the_rewrite(false, true, Some(RoaringBitmap::new()))]
    #[case::segment_before_a_reencode(false, false, Some([0].into_iter().collect()))]
    fn test_a_rewrite_prunes_only_segments_added_before_it(
        #[case] segment_after_rewrite: bool,
        #[case] data_change: bool,
        #[case] expected_bitmap: Option<RoaringBitmap>,
    ) {
        let rewrite = vec![
            Action::TombstoneFieldData(TombstoneFieldData::new_unchecked(
                Ref::Committed(0),
                vec![FieldRef::Committed(0)],
                data_change,
            )),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Committed(0),
                    DataFile::new_unstarted("data/new.lance", ConcreteFileVersion::V2_0),
                    vec![FieldRef::Committed(0)],
                    None,
                    data_change,
                )
                .unwrap(),
            ),
        ];
        let build = Action::AddIndexSegment(segment("by_a", vec![FieldRef::Committed(0)]));
        let actions = if segment_after_rewrite {
            rewrite.into_iter().chain([build]).collect()
        } else {
            [build].into_iter().chain(rewrite).collect()
        };

        let (_, indices) = apply_with_indices(&backed_manifest(), actions, Vec::new()).unwrap();

        assert_eq!(indices[0].fragment_bitmap, expected_bitmap);
    }

    #[test]
    fn test_a_segment_over_a_dropped_field_does_not_survive_the_commit() {
        // The assembly prunes indices whose fields left the schema, so an
        // operation that drops a field and indexes it cannot smuggle one in.
        let (_, indices) = apply_with_indices(
            &backed_manifest(),
            vec![
                Action::DropField(DropField::new(FieldRef::Committed(0))),
                Action::AddIndexSegment(segment("by_a", vec![FieldRef::Committed(0)])),
            ],
            Vec::new(),
        )
        .unwrap();

        assert!(indices.is_empty());
    }

    /// A struct is dropped children first; landing after a segment over a
    /// child, the drop discards the segment as it applies.
    #[test]
    fn test_a_struct_drop_discards_a_segment_over_its_child() {
        let mut manifest = backed_manifest();
        manifest.schema =
            lance_core::datatypes::Schema::try_from(&arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("id", arrow_schema::DataType::Int32, false),
                arrow_schema::Field::new(
                    "s",
                    arrow_schema::DataType::Struct(
                        vec![arrow_schema::Field::new(
                            "a",
                            arrow_schema::DataType::Int32,
                            true,
                        )]
                        .into(),
                    ),
                    true,
                ),
            ]))
            .unwrap();
        let committed_segment = IndexMetadata {
            fields: vec![2],
            ..sample_index_metadata("by_a")
        };
        let (_, indices) = apply_with_indices(
            &manifest,
            vec![
                Action::DropField(DropField::new(FieldRef::Committed(2))),
                Action::DropField(DropField::new(FieldRef::Committed(1))),
            ],
            vec![committed_segment],
        )
        .unwrap();
        assert!(indices.is_empty(), "{indices:?}");
    }

    /// The tagged history translates row addresses, so on a table with stable
    /// row ids a segment storing stable row ids cannot join it.
    #[rstest]
    #[case::without_details(None, 1, false)]
    #[case::legacy_vector(vector_details(), 3, false)]
    #[case::vector(vector_details(), 4, true)]
    #[case::legacy_btree(btree_details(), 0, false)]
    #[case::btree(btree_details(), 1, true)]
    fn test_a_segment_beside_a_tagged_history_must_store_row_addresses(
        #[case] index_details: Option<Arc<prost_types::Any>>,
        #[case] index_version: i32,
        #[case] is_allowed: bool,
    ) {
        let action = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            index_details,
            index_version,
            ..segment("idx", vec![FieldRef::Committed(0)]).into_parts()
        })
        .unwrap();
        let uuid = action.parts().uuid;

        let result = apply_with_indices(
            &table(3, true),
            vec![Action::AddIndexSegment(action)],
            vec![tagged_history()],
        );

        if is_allowed {
            result.unwrap();
            return;
        }
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("stores stable row ids"), "{message}");
        assert!(message.contains("'idx'"), "{message}");
        assert!(message.contains(&uuid.to_string()), "{message}");
    }

    /// Only a tagged history on a table with stable row ids refuses a segment
    /// of stable row ids: a legacy history is not bound by the rule, and
    /// without stable row ids a row id is a row address.
    #[rstest]
    #[case::no_history(true, None)]
    #[case::legacy_history(true, Some(history(0, Vec::new(), Vec::new())))]
    #[case::row_addresses(false, Some(tagged_history()))]
    fn test_a_row_id_segment_is_admitted_unless_beside_a_tagged_history_on_stable_row_ids(
        #[case] stable_row_ids: bool,
        #[case] history: Option<IndexMetadata>,
    ) {
        let action = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            index_details: vector_details(),
            index_version: 3,
            ..segment("idx", vec![FieldRef::Committed(0)]).into_parts()
        })
        .unwrap();

        apply_with_indices(
            &table(3, stable_row_ids),
            vec![Action::AddIndexSegment(action)],
            history.into_iter().collect(),
        )
        .unwrap();
    }

    fn manifest_with_bases(bases: &[(u32, &str, bool)]) -> crate::format::Manifest {
        let mut manifest = unbacked_manifest();
        for (id, path, is_dataset_root) in bases {
            manifest.base_paths.insert(
                *id,
                BasePath::new(*id, (*path).into(), None, *is_dataset_root),
            );
        }
        manifest
    }

    fn rooted_group(local: u32, fields: Vec<FieldRef>) -> Action {
        Action::AddColumnGroup(
            AddColumnGroup::try_new(local, String::new(), String::new(), fields, None).unwrap(),
        )
    }

    fn group_on_base(local: u32, fields: Vec<FieldRef>, base: Ref) -> Action {
        Action::AddColumnGroup(
            AddColumnGroup::try_new(local, String::new(), String::new(), fields, Some(base))
                .unwrap(),
        )
    }

    fn digest_file(path: &str, digest: u8) -> IndexFile {
        IndexFile {
            path: path.into(),
            size_bytes: 16,
            file_metadata_size_bytes: None,
            digest: Some(vec![digest; CONTENT_DIGEST_LEN]),
        }
    }

    fn owned_segment(
        name: &str,
        fields: Vec<FieldRef>,
        owner: Option<Ref>,
        base: Option<Ref>,
        files: Vec<IndexFile>,
    ) -> AddIndexSegment {
        AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            files,
            column_group: owner,
            base,
            ..segment(name, fields).into_parts()
        })
        .unwrap()
    }

    fn segment_covering(
        name: &str,
        uuid: Uuid,
        covered: Vec<Ref>,
        base: Option<Ref>,
        files: Vec<IndexFile>,
    ) -> AddIndexSegment {
        AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            uuid,
            covered_fragments: Some(covered),
            base,
            files,
            column_group: None,
            ..segment(name, vec![FieldRef::Committed(0)]).into_parts()
        })
        .unwrap()
    }

    fn committed_segment(
        uuid: Uuid,
        name: &str,
        covered: u32,
        base: Option<u32>,
        files: Option<Vec<IndexFile>>,
        owner: Option<u32>,
    ) -> IndexMetadata {
        let mut metadata = sample_index_metadata(name);
        metadata.uuid = uuid;
        metadata.dataset_version = 1;
        metadata.created_at = None;
        metadata.fragment_bitmap = Some([covered].into_iter().collect());
        metadata.base_id = base;
        metadata.column_group_id = owner;
        if let Some(files) = files {
            metadata.content_digest = Some(content_digest_of(&files).unwrap());
            metadata.files = Some(files);
        }
        metadata
    }

    #[test]
    fn test_group_owned_segment_resolves_local_and_committed_owners() {
        let files = vec![digest_file("index.idx", 0x11)];
        let (next, indices) = apply_with_indices(
            &unbacked_manifest(),
            vec![
                rooted_group(0, vec![FieldRef::Committed(0)]),
                Action::AddIndexSegment(owned_segment(
                    "by_a",
                    vec![FieldRef::Committed(0)],
                    Some(Ref::Local(0)),
                    None,
                    files.clone(),
                )),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].column_group_id, Some(0));
        assert_eq!(indices[0].base_id, None);
        assert_eq!(indices[0].files, Some(files.clone()));
        assert_eq!(
            indices[0].content_digest,
            Some(content_digest_of(&files).unwrap())
        );
        assert_eq!(next.column_groups.len(), 1);
        assert_eq!(next.max_column_group_id, Some(0));

        // A later operation names the committed group by id.
        let (_, indices) = apply_with_indices(
            &next,
            vec![Action::AddIndexSegment(owned_segment(
                "by_b",
                vec![FieldRef::Committed(0)],
                Some(Ref::Committed(0)),
                None,
                files,
            ))],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].column_group_id, Some(0));
    }

    #[test]
    fn test_root_global_segment_keeps_upstream_behavior() {
        let files = vec![digest_file("index.idx", 0x21)];
        // Root/global with digest-bearing files records content_digest.
        let (_, indices) = apply_with_indices(
            &backed_manifest(),
            vec![Action::AddIndexSegment(segment_covering(
                "by_a",
                Uuid::from_u128(1),
                vec![Ref::Committed(0)],
                None,
                files.clone(),
            ))],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices[0].column_group_id, None);
        assert_eq!(indices[0].base_id, None);
        assert_eq!(
            indices[0].content_digest,
            Some(content_digest_of(&files).unwrap())
        );

        // Root/global without digests stays allowed on the legacy layout.
        let (_, indices) = apply_with_indices(
            &backed_manifest(),
            vec![Action::AddIndexSegment(segment_covering(
                "by_a",
                Uuid::from_u128(2),
                vec![Ref::Committed(0)],
                None,
                Vec::new(),
            ))],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices[0].column_group_id, None);
        assert_eq!(indices[0].content_digest, None);
    }

    /// Placement is independent of ownership: a group-owned segment may live
    /// on its group's data base or on any other registered false base (an
    /// explicit fast base). A non-root group has no root placement; a root
    /// group may keep the root or use a false base.
    #[test]
    fn test_group_owned_segment_placement_allows_explicit_fast_bases() {
        let manifest = manifest_with_bases(&[
            (1, "s3://bucket/base1", false),
            (2, "s3://bucket/base2", false),
        ]);
        let files = vec![digest_file("index.idx", 0x31)];

        // A non-root group requires the base to be named explicitly: no root
        // placement.
        let error = apply_with_indices(
            &manifest,
            vec![
                group_on_base(0, vec![FieldRef::Committed(0)], Ref::Committed(1)),
                Action::AddIndexSegment(owned_segment(
                    "by_a",
                    vec![FieldRef::Committed(0)],
                    Some(Ref::Local(0)),
                    None,
                    files.clone(),
                )),
            ],
            Vec::new(),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("non-root group must name a registered is_dataset_root=false base"),
            "{error}"
        );

        // Naming the group's base succeeds (co-located).
        let (_, indices) = apply_with_indices(
            &manifest,
            vec![
                group_on_base(0, vec![FieldRef::Committed(0)], Ref::Committed(1)),
                Action::AddIndexSegment(owned_segment(
                    "by_a",
                    vec![FieldRef::Committed(0)],
                    Some(Ref::Local(0)),
                    Some(Ref::Committed(1)),
                    files.clone(),
                )),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices[0].column_group_id, Some(0));
        assert_eq!(indices[0].base_id, Some(1));

        // A different registered false base is an explicit fast base and is
        // accepted: ownership and placement are independent.
        let (_, indices) = apply_with_indices(
            &manifest,
            vec![
                group_on_base(0, vec![FieldRef::Committed(0)], Ref::Committed(1)),
                Action::AddIndexSegment(owned_segment(
                    "by_a",
                    vec![FieldRef::Committed(0)],
                    Some(Ref::Local(0)),
                    Some(Ref::Committed(2)),
                    files.clone(),
                )),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices[0].column_group_id, Some(0));
        assert_eq!(indices[0].base_id, Some(2));

        // A root group may place its segment at the dataset root.
        let (_, indices) = apply_with_indices(
            &manifest,
            vec![
                rooted_group(0, vec![FieldRef::Committed(0)]),
                Action::AddIndexSegment(owned_segment(
                    "by_a",
                    vec![FieldRef::Committed(0)],
                    Some(Ref::Local(0)),
                    None,
                    files.clone(),
                )),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices[0].column_group_id, Some(0));
        assert_eq!(indices[0].base_id, None);

        // A root group may also use a registered false base (explicit fast).
        let (_, indices) = apply_with_indices(
            &manifest,
            vec![
                rooted_group(0, vec![FieldRef::Committed(0)]),
                Action::AddIndexSegment(owned_segment(
                    "by_a",
                    vec![FieldRef::Committed(0)],
                    Some(Ref::Local(0)),
                    Some(Ref::Committed(2)),
                    files,
                )),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices[0].column_group_id, Some(0));
        assert_eq!(indices[0].base_id, Some(2));
    }

    #[test]
    fn test_group_owned_segment_dependencies_must_be_members() {
        let files = vec![digest_file("index.idx", 0x41)];
        // Add field 1; a group over field 0 cannot own an index over field 1.
        let error = apply_with_indices(
            &unbacked_manifest(),
            vec![
                Action::AddField(AddField::new(0, added_field("b"))),
                rooted_group(0, vec![FieldRef::Committed(0)]),
                Action::AddIndexSegment(owned_segment(
                    "by_b",
                    vec![FieldRef::Local(0)],
                    Some(Ref::Local(0)),
                    None,
                    files.clone(),
                )),
            ],
            Vec::new(),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("not a member of column group 0"),
            "{error}"
        );
        assert!(error.to_string().contains("top-level field 1"), "{error}");

        // A covering dependency counts too.
        let error = apply_with_indices(
            &unbacked_manifest(),
            vec![
                Action::AddField(AddField::new(0, added_field("b"))),
                rooted_group(0, vec![FieldRef::Committed(0)]),
                Action::AddIndexSegment(
                    AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                        covering_fields: vec![FieldRef::Local(0)],
                        files: files.clone(),
                        column_group: Some(Ref::Local(0)),
                        ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                    })
                    .unwrap(),
                ),
            ],
            Vec::new(),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("not a member of column group 0"),
            "{error}"
        );

        // Both fields in the group: the covering dependency is covered.
        let (_, indices) = apply_with_indices(
            &unbacked_manifest(),
            vec![
                Action::AddField(AddField::new(0, added_field("b"))),
                rooted_group(0, vec![FieldRef::Committed(0), FieldRef::Local(0)]),
                Action::AddIndexSegment(
                    AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                        covering_fields: vec![FieldRef::Local(0)],
                        files,
                        column_group: Some(Ref::Local(0)),
                        ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
                    })
                    .unwrap(),
                ),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices[0].column_group_id, Some(0));
        assert_eq!(indices[0].covering_fields, vec![1]);

        // A nested field counts through its top-level ancestor.
        let mut nested = unbacked_manifest();
        nested.schema = lance_core::datatypes::Schema::try_from(&arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("id", arrow_schema::DataType::Int32, true),
            arrow_schema::Field::new(
                "s",
                arrow_schema::DataType::Struct(
                    vec![arrow_schema::Field::new(
                        "child",
                        arrow_schema::DataType::Int32,
                        true,
                    )]
                    .into(),
                ),
                true,
            ),
        ]))
        .unwrap();
        let parent_id = nested.schema.field("s").unwrap().id;
        let child_id = nested.schema.field("s").unwrap().children[0].id;
        let (_, indices) = apply_with_indices(
            &nested,
            vec![
                rooted_group(0, vec![FieldRef::Committed(parent_id)]),
                Action::AddIndexSegment(owned_segment(
                    "by_child",
                    vec![FieldRef::Committed(child_id)],
                    Some(Ref::Local(0)),
                    None,
                    vec![digest_file("index.idx", 0x42)],
                )),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices[0].column_group_id, Some(0));
        assert_eq!(indices[0].fields, vec![child_id]);
    }

    #[test]
    fn test_group_owned_segment_requires_files_and_digests() {
        // No files: there is nothing to digest or relocate.
        let error = apply_with_indices(
            &unbacked_manifest(),
            vec![
                rooted_group(0, vec![FieldRef::Committed(0)]),
                Action::AddIndexSegment(owned_segment(
                    "by_a",
                    vec![FieldRef::Committed(0)],
                    Some(Ref::Local(0)),
                    None,
                    Vec::new(),
                )),
            ],
            Vec::new(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("records no files"), "{error}");

        // A file without a digest is rejected.
        let error = apply_with_indices(
            &unbacked_manifest(),
            vec![
                rooted_group(0, vec![FieldRef::Committed(0)]),
                Action::AddIndexSegment(owned_segment(
                    "by_a",
                    vec![FieldRef::Committed(0)],
                    Some(Ref::Local(0)),
                    None,
                    vec![IndexFile {
                        path: "index.idx".into(),
                        size_bytes: 16,
                        file_metadata_size_bytes: None,
                        digest: None,
                    }],
                )),
            ],
            Vec::new(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("without a digest"), "{error}");
        assert!(error.to_string().contains("index.idx"), "{error}");

        // A malformed digest is rejected when the action is built.
        let error = AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            files: vec![IndexFile {
                path: "index.idx".into(),
                size_bytes: 16,
                file_metadata_size_bytes: None,
                digest: Some(vec![0xAB; 31]),
            }],
            column_group: Some(Ref::Local(0)),
            ..segment("by_a", vec![FieldRef::Committed(0)]).into_parts()
        })
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    }

    #[test]
    fn test_column_group_layout_root_global_segment_requires_digests() {
        // An empty LB (a group was created and dropped) is still the
        // column-group layout; root/global segments it adds are new writes and
        // must carry the full content identity.
        let b_layout = apply(
            &unbacked_manifest(),
            vec![rooted_group(0, vec![FieldRef::Committed(0)])],
        )
        .unwrap();
        let empty_lb = apply(
            &b_layout,
            vec![Action::DropColumnGroup(DropColumnGroup::new(
                Ref::Committed(0),
            ))],
        )
        .unwrap();
        assert!(empty_lb.has_column_groups(), "dropping the group keeps LB");

        // No files recorded: rejected.
        let error = apply_with_indices(
            &b_layout,
            vec![Action::AddIndexSegment(segment_covering(
                "by_a",
                Uuid::from_u128(10),
                vec![Ref::Committed(0)],
                None,
                Vec::new(),
            ))],
            Vec::new(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("records no files"), "{error}");
        assert!(error.to_string().contains("column-group layout"), "{error}");

        // A file without a digest: rejected.
        let error = apply_with_indices(
            &b_layout,
            vec![Action::AddIndexSegment(segment_covering(
                "by_a",
                Uuid::from_u128(11),
                vec![Ref::Committed(0)],
                None,
                vec![IndexFile {
                    path: "index.idx".into(),
                    size_bytes: 16,
                    file_metadata_size_bytes: None,
                    digest: None,
                }],
            ))],
            Vec::new(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("without a digest"), "{error}");
        assert!(error.to_string().contains("index.idx"), "{error}");

        // The same rejection applies after every group is dropped (empty LB).
        let error = apply_with_indices(
            &empty_lb,
            vec![Action::AddIndexSegment(segment_covering(
                "by_a",
                Uuid::from_u128(12),
                vec![Ref::Committed(0)],
                None,
                Vec::new(),
            ))],
            Vec::new(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("records no files"), "{error}");
        assert!(error.to_string().contains("column-group layout"), "{error}");

        // Digest-bearing root/global files are accepted and pinned.
        let files = vec![digest_file("index.idx", 0x77)];
        let (_, indices) = apply_with_indices(
            &b_layout,
            vec![Action::AddIndexSegment(segment_covering(
                "by_a",
                Uuid::from_u128(13),
                vec![Ref::Committed(0)],
                None,
                files.clone(),
            ))],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices[0].column_group_id, None);
        assert_eq!(
            indices[0].content_digest,
            Some(content_digest_of(&files).unwrap())
        );
    }

    #[test]
    fn test_true_base_target_is_rejected_on_column_group_layout() {
        let files = vec![digest_file("index.idx", 0x51)];
        let b_layout = apply(
            &unbacked_manifest(),
            vec![rooted_group(0, vec![FieldRef::Committed(0)])],
        )
        .unwrap();
        let true_base = Action::AddBase(AddBase::new(
            0,
            BasePath::new(0, "s3://bucket/root-base".into(), None, true),
        ));
        let error = apply_with_indices(
            &b_layout,
            vec![
                true_base,
                Action::AddIndexSegment(owned_segment(
                    "by_a",
                    vec![FieldRef::Committed(0)],
                    None,
                    Some(Ref::Local(0)),
                    files.clone(),
                )),
            ],
            Vec::new(),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("is_dataset_root=true"),
            "{error}"
        );
        assert!(error.to_string().contains("true base"), "{error}");

        // A column-group layout root/global segment may still target a false base.
        let b_with_false = apply(
            &manifest_with_bases(&[(1, "s3://bucket/base1", false)]),
            vec![rooted_group(0, vec![FieldRef::Committed(0)])],
        )
        .unwrap();
        let (_, indices) = apply_with_indices(
            &b_with_false,
            vec![Action::AddIndexSegment(owned_segment(
                "by_a",
                vec![FieldRef::Committed(0)],
                None,
                Some(Ref::Committed(1)),
                files,
            ))],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices[0].column_group_id, None);
        assert_eq!(indices[0].base_id, Some(1));

        // The legacy layout keeps its existing true-base behavior.
        let l0 = manifest_with_bases(&[(1, "s3://bucket/root-base", true)]);
        let (_, indices) = apply_with_indices(
            &l0,
            vec![Action::AddIndexSegment(owned_segment(
                "by_a",
                vec![FieldRef::Committed(0)],
                None,
                Some(Ref::Committed(1)),
                vec![digest_file("index.idx", 0x52)],
            ))],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(indices[0].base_id, Some(1));
    }

    #[test]
    fn test_relocation_reuses_committed_uuid_only_for_same_content() {
        let manifest = manifest_with_bases(&[(1, "s3://bucket/base1", false)]);
        let files = vec![digest_file("index.idx", 0x61)];
        let uuid = Uuid::from_u128(0x61);
        let existing = committed_segment(uuid, "by_a", 0, None, Some(files.clone()), None);

        // Same UUID, same content/owner, base moved: allowed.
        let (_, indices) = apply_with_indices(
            &manifest,
            vec![Action::AddIndexSegment(segment_covering(
                "by_a",
                uuid,
                vec![Ref::Committed(0)],
                Some(Ref::Committed(1)),
                files.clone(),
            ))],
            vec![existing.clone()],
        )
        .unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].uuid, uuid);
        assert_eq!(indices[0].base_id, Some(1));
        assert_eq!(
            indices[0].content_digest,
            Some(content_digest_of(&files).unwrap())
        );
        assert_eq!(indices[0].fragment_bitmap, existing.fragment_bitmap);

        // Same UUID, different content: rejected.
        let error = apply_with_indices(
            &manifest,
            vec![Action::AddIndexSegment(segment_covering(
                "by_a",
                uuid,
                vec![Ref::Committed(0)],
                Some(Ref::Committed(1)),
                vec![digest_file("index.idx", 0x62)],
            ))],
            vec![existing.clone()],
        )
        .unwrap_err();
        assert!(error.to_string().contains("cannot be replaced"), "{error}");
        assert!(
            error.to_string().contains("content_digest changed"),
            "{error}"
        );

        // Same UUID, different owner: rejected.
        let b_manifest = apply(
            &manifest,
            vec![rooted_group(0, vec![FieldRef::Committed(0)])],
        )
        .unwrap();
        let error = apply_with_indices(
            &b_manifest,
            vec![Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    uuid,
                    name: "by_a".into(),
                    fields: vec![FieldRef::Committed(0)],
                    covering_fields: Vec::new(),
                    index_details: None,
                    index_version: 1,
                    covered_fragments: Some(vec![Ref::Committed(0)]),
                    files: files.clone(),
                    base: None,
                    column_group: Some(Ref::Committed(0)),
                    created_at: None,
                    dataset_version: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    data_change: false,
                    minor_version: 0,
                })
                .unwrap(),
            )],
            vec![existing.clone()],
        )
        .unwrap_err();
        assert!(error.to_string().contains("cannot be replaced"), "{error}");
        assert!(error.to_string().contains("owner changed"), "{error}");

        // Same UUID, a non-placement field changed: rejected.
        let error = apply_with_indices(
            &manifest,
            vec![Action::AddIndexSegment(
                AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                    metadata: Arc::new(HashMap::from([("k".into(), "v".into())])),
                    ..segment_covering(
                        "by_a",
                        uuid,
                        vec![Ref::Committed(0)],
                        Some(Ref::Committed(1)),
                        files.clone(),
                    )
                    .into_parts()
                })
                .unwrap(),
            )],
            vec![existing.clone()],
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("fields other than base_id and files changed"),
            "{error}"
        );

        // Removing the segment and re-adding the same UUID is held to the same rule.
        let (_, indices) = apply_with_indices(
            &manifest,
            vec![
                Action::RemoveIndexSegment(
                    RemoveIndexSegment::try_new_unchecked(uuid, "by_a", false).unwrap(),
                ),
                Action::AddIndexSegment(segment_covering(
                    "by_a",
                    uuid,
                    vec![Ref::Committed(0)],
                    Some(Ref::Committed(1)),
                    files.clone(),
                )),
            ],
            vec![existing.clone()],
        )
        .unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].base_id, Some(1));

        let error = apply_with_indices(
            &manifest,
            vec![
                Action::RemoveIndexSegment(
                    RemoveIndexSegment::try_new_unchecked(uuid, "by_a", false).unwrap(),
                ),
                Action::AddIndexSegment(segment_covering(
                    "by_a",
                    uuid,
                    vec![Ref::Committed(0)],
                    Some(Ref::Committed(1)),
                    vec![digest_file("index.idx", 0x63)],
                )),
            ],
            vec![existing.clone()],
        )
        .unwrap_err();
        assert!(error.to_string().contains("cannot be replaced"), "{error}");

        // Re-adding the exact same location/content is not a relocation.
        let error = apply_with_indices(
            &manifest,
            vec![
                Action::RemoveIndexSegment(
                    RemoveIndexSegment::try_new_unchecked(uuid, "by_a", false).unwrap(),
                ),
                Action::AddIndexSegment(segment_covering(
                    "by_a",
                    uuid,
                    vec![Ref::Committed(0)],
                    None,
                    files.clone(),
                )),
            ],
            vec![existing.clone()],
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("neither base_id nor files changed"),
            "{error}"
        );

        // A fresh UUID still adds normally alongside the old segment.
        let mut two = two_fragment_manifest();
        two.base_paths
            .insert(1, BasePath::new(1, "s3://bucket/base1".into(), None, false));
        let (_, indices) = apply_with_indices(
            &two,
            vec![Action::AddIndexSegment(segment_covering(
                "by_a",
                Uuid::from_u128(0x64),
                vec![Ref::Committed(1)],
                None,
                files,
            ))],
            vec![existing],
        )
        .unwrap();
        assert_eq!(indices.len(), 2);
    }

    #[test]
    fn test_segment_sets_must_agree_on_owner_and_base() {
        let files = vec![digest_file("index.idx", 0x71)];

        // Owner mismatch: a root/global segment and a group-owned one under the
        // same logical index name.
        let two = two_fragment_manifest();
        let b_layout = apply(&two, vec![rooted_group(0, vec![FieldRef::Committed(0)])]).unwrap();
        let root_segment = committed_segment(
            Uuid::from_u128(0x71),
            "by_a",
            0,
            None,
            Some(vec![digest_file("index.idx", 0x72)]),
            None,
        );
        let error = apply_with_indices(
            &b_layout,
            vec![Action::AddIndexSegment(owned_segment(
                "by_a",
                vec![FieldRef::Committed(0)],
                Some(Ref::Committed(0)),
                None,
                files.clone(),
            ))],
            vec![root_segment],
        )
        .unwrap_err();
        assert!(error.to_string().contains("same owner"), "{error}");

        // Base mismatch: two group-owned segments of one index on different
        // bases (a Q4 intermediate state before the index relocation lands).
        let manifest = manifest_with_bases(&[
            (1, "s3://bucket/base1", false),
            (2, "s3://bucket/base2", false),
        ]);
        let b_on_base2 = apply(
            &manifest,
            vec![group_on_base(
                0,
                vec![FieldRef::Committed(0)],
                Ref::Committed(2),
            )],
        )
        .unwrap();
        let old_group_segment = committed_segment(
            Uuid::from_u128(0x73),
            "by_a",
            0,
            Some(1),
            Some(vec![digest_file("index.idx", 0x74)]),
            Some(0),
        );
        let error = apply_with_indices(
            &b_on_base2,
            vec![Action::AddIndexSegment(owned_segment(
                "by_a",
                vec![FieldRef::Committed(0)],
                Some(Ref::Committed(0)),
                Some(Ref::Committed(2)),
                files.clone(),
            ))],
            vec![old_group_segment],
        )
        .unwrap_err();
        assert!(error.to_string().contains("must share one base"), "{error}");

        // Root/global segments may sit on different bases.
        let mut l0 = two_fragment_manifest();
        l0.base_paths
            .insert(1, BasePath::new(1, "s3://bucket/base1".into(), None, false));
        let root_on_root = committed_segment(
            Uuid::from_u128(0x75),
            "by_a",
            0,
            None,
            Some(vec![digest_file("index.idx", 0x76)]),
            None,
        );
        let (_, indices) = apply_with_indices(
            &l0,
            vec![Action::AddIndexSegment(segment_covering(
                "by_a",
                Uuid::from_u128(0x77),
                vec![Ref::Committed(1)],
                Some(Ref::Committed(1)),
                files,
            ))],
            vec![root_on_root],
        )
        .unwrap();
        assert_eq!(indices.len(), 2);
        assert_eq!(indices[0].base_id, None);
        assert_eq!(indices[1].base_id, Some(1));
    }

    /// `AdjustIndexCoverage` stays a coverage-only exception: it keeps the
    /// owner, base, files and content digest of a group-owned segment.
    #[test]
    fn test_coverage_only_adjustment_keeps_owner_base_and_digest() {
        let two = two_fragment_manifest();
        let b_layout = apply(&two, vec![rooted_group(0, vec![FieldRef::Committed(0)])]).unwrap();
        let files = vec![digest_file("index.idx", 0x81)];
        let existing = committed_segment(
            Uuid::from_u128(0x82),
            "by_a",
            0,
            None,
            Some(files.clone()),
            Some(0),
        );
        let digest = existing.content_digest.clone();
        let action = Action::AdjustIndexCoverage(
            AdjustIndexCoverage::try_new_unchecked(AdjustIndexCoverageParts {
                uuid: existing.uuid,
                name: "by_a".into(),
                add_fragments: vec![],
                remove_fragments: vec![0],
                fields: vec![FieldRef::Committed(0)],
                covering_fields: vec![],
            })
            .unwrap(),
        );
        let (_, indices) = apply_with_indices(&b_layout, vec![action], vec![existing]).unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].column_group_id, Some(0));
        assert_eq!(indices[0].base_id, None);
        assert_eq!(indices[0].files, Some(files));
        assert_eq!(indices[0].content_digest, digest);
        assert_eq!(indices[0].fragment_bitmap, Some(Default::default()));
    }
}
