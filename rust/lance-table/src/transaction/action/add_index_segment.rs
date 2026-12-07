// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Add an index segment.

use super::apply::{ApplyError, ApplyResult, WorkingManifest, reject_frag_reuse_history};
use super::footprint::IndexIdentity;
use super::proto::{non_empty, required};
use super::{FieldRef, Footprint, Ref};
use crate::format::{IndexFile, IndexMetadata, pb, pb_actions};
use crate::system_index::mem_wal::MEM_WAL_INDEX_NAME;
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};
use roaring::RoaringBitmap;
use std::collections::{BTreeMap, BTreeSet, HashSet};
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
    /// For [`Ref::Local`], the index files store each fragment's local id, and
    /// `apply` builds [`IndexMetadata::local_fragment_aliases`] when the
    /// committed id differs. A local id must not collide with any
    /// [`Ref::Committed`] id in the same segment.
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
    /// * When `covered_fragments` contains [`Ref::Local`] references, the
    ///   segment's files store each fragment's local id as its fragment id.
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
    /// the MemWAL system index, `covering_fields` that repeat a field or
    /// come with no `fields` to key on, duplicate [`Ref::Local`] ids,
    /// [`Ref::Local`] colliding with a [`Ref::Committed`] id in the same
    /// segment, and [`Ref::Local`] carrying [`RowAddress::TOMBSTONE_FRAG`].
    pub fn try_new_unchecked(mut parts: AddIndexSegmentParts) -> Result<Self> {
        parts.name = non_empty(parts.name, "AddIndexSegment.name")?;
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
        if let Some(covered) = &parts.covered_fragments {
            let mut committed_ids = BTreeSet::new();
            let mut local_ids = BTreeSet::new();
            for &reference in covered {
                match reference {
                    Ref::Committed(id) => {
                        committed_ids.insert(id);
                    }
                    Ref::Local(local_id) => {
                        if local_id == RowAddress::TOMBSTONE_FRAG {
                            return Err(Error::invalid_input(format!(
                                "AddIndexSegment for index '{}' covers reserved local fragment id {local_id}",
                                parts.name
                            )));
                        }
                        if !local_ids.insert(local_id) {
                            return Err(Error::invalid_input(format!(
                                "AddIndexSegment for index '{}' covers local fragment {local_id} more than once",
                                parts.name
                            )));
                        }
                    }
                }
            }
            if let Some(&local_id) = local_ids
                .iter()
                .find(|&&local_id| committed_ids.contains(&u64::from(local_id)))
            {
                return Err(Error::invalid_input(format!(
                    "AddIndexSegment for index '{}' uses fragment id {local_id} as both committed and local in covered_fragments",
                    parts.name
                )));
            }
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

        let covering_fields = self
            .parts
            .covering_fields
            .iter()
            .map(|field| state.resolve_schema_field(*field, "AddIndexSegment"))
            .collect::<ApplyResult<Vec<_>>>()?;
        let (fields, covering_fields) =
            Self::lower_covering(&self.parts.name, fields, covering_fields)?;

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
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: self.resolve_local_fragment_aliases(state)?,
            minor_version: self.parts.minor_version,
        };
        // Cannot fail: the constructor refused repeated or keyless covering
        // fields, and distinct references resolve to distinct fields.
        metadata
            .validate_covering_fields()
            .map_err(ApplyError::Internal)?;
        if !metadata.local_fragment_aliases.is_empty()
            && !metadata.supports_local_fragment_aliases()
        {
            return Err(ApplyError::Unsupported(Error::not_supported(format!(
                "AddIndexSegment for index '{}' cannot carry local fragment aliases without supported scalar index details",
                metadata.name
            ))));
        }

        state.add_index_segment(metadata)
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

    fn resolve_local_fragment_aliases(
        &self,
        state: &WorkingManifest,
    ) -> ApplyResult<BTreeMap<u32, u32>> {
        let Some(covered) = &self.parts.covered_fragments else {
            return Ok(BTreeMap::new());
        };
        let mut aliases = BTreeMap::new();
        let mut committed_ids = BTreeSet::new();
        for &reference in covered {
            let Ref::Local(local_id) = reference else {
                continue;
            };
            let committed = state.resolve_fragment(reference)?;
            if !state.has_live_fragment(committed) {
                return Err(ApplyError::rejected(format!(
                    "AddIndexSegment for index '{}' covers {reference:?}, which was removed earlier in this operation",
                    self.parts.name
                )));
            }
            let committed = u32::try_from(committed).map_err(|_| {
                ApplyError::rejected(format!(
                    "AddIndexSegment for index '{}' covers fragment {committed}, which does not fit in a fragment id",
                    self.parts.name
                ))
            })?;
            if committed == RowAddress::TOMBSTONE_FRAG {
                return Err(ApplyError::rejected(format!(
                    "AddIndexSegment for index '{}' resolves local fragment {local_id} to {committed}, which is reserved",
                    self.parts.name
                )));
            }
            if !committed_ids.insert(committed) {
                return Err(ApplyError::rejected(format!(
                    "AddIndexSegment for index '{}' resolves more than one local fragment to committed fragment {committed}",
                    self.parts.name
                )));
            }
            if local_id != committed {
                aliases.insert(local_id, committed);
            }
        }
        Ok(aliases)
    }

    fn resolve_coverage(
        &self,
        fragments: &[Ref],
        state: &WorkingManifest,
    ) -> ApplyResult<RoaringBitmap> {
        fragments
            .iter()
            .map(|fragment| {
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
        footprint.claim_index_segment(
            self.parts.name.clone(),
            IndexIdentity {
                fields: self.parts.fields.clone(),
                covering_fields: self.parts.covering_fields.clone(),
                index_details: self.parts.index_details.clone(),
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
                })
                .collect(),
            data_unchanged: !value.parts.data_change,
            base: value.parts.base.map(pb_actions::Ref::from),
            created_at: value
                .parts
                .created_at
                .map(|created_at| created_at.timestamp_millis() as u64),
            dataset_version: value.parts.dataset_version,
            minor_version: (value.parts.minor_version != 0).then_some(value.parts.minor_version),
            clustering_id: None,
            metadata: Default::default(),
        }
    }
}

impl TryFrom<pb_actions::AddIndexSegment> for AddIndexSegment {
    type Error = Error;

    fn try_from(message: pb_actions::AddIndexSegment) -> Result<Self> {
        if message.clustering_id.is_some() || !message.metadata.is_empty() {
            return Err(Error::not_supported(
                "AddIndexSegment actions with clustering_id or metadata are not supported by this version of Lance",
            ));
        }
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

        // A committed transaction file carries the certification of the
        // writer that staged it.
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
                })
                .collect(),
            base: message.base.map(Ref::try_from).transpose()?,
            created_at,
            dataset_version: message.dataset_version,
            minor_version: message.minor_version.unwrap_or_default(),
            data_change: !message.data_unchanged,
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
        if metadata.clustering_id.is_some() {
            return Err(Error::not_supported(format!(
                "Index segment {} has a clustering_id, which AddIndexSegment cannot represent",
                metadata.uuid
            )));
        }
        if !metadata.metadata.is_empty() {
            return Err(Error::not_supported(format!(
                "Index segment {} carries segment metadata, which AddIndexSegment cannot represent",
                metadata.uuid
            )));
        }
        metadata.validate_covering_fields()?;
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
            files: metadata.files.clone().unwrap_or_default(),
            base: metadata.base_id.map(|id| Ref::Committed(u64::from(id))),
            created_at: metadata.created_at,
            dataset_version: Some(metadata.dataset_version),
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
mod tests;
