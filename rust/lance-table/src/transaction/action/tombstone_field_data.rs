// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Tombstone the data-file binding of committed fields within one fragment.

use super::apply::{ApplyError, ApplyResult, TOMBSTONED_FIELD, WorkingManifest};
use super::proto::required;
use super::{FieldRef, Footprint, Ref};
use crate::format::pb_actions;
use lance_core::datatypes::FieldId;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use std::collections::HashSet;

/// Tombstone the data-file binding of committed fields within one fragment.
///
/// Each field's slot in whatever file currently backs it is marked tombstoned,
/// and a file left with no live field is pruned at apply. Data files have no id
/// of their own and a live field is backed by exactly one file, so this is how a
/// column's data is dropped or superseded: re-encoding a column is a tombstone
/// followed by an [`AddDataFile`](super::AddDataFile) for the same field.
///
/// A legacy V1 data file is tombstoned whole: one action must name every one
/// of its fields still in the schema.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct TombstoneFieldData {
    fragment: Ref,
    field_ids: Vec<FieldRef>,
    data_change: bool,
}

impl TombstoneFieldData {
    /// Tombstone the current backing of `field_ids` in `fragment`, dropping
    /// their values: the fields are tombstoned out of the fragment's overlays
    /// and every index on them is withdrawn from the fragment.
    pub fn new(fragment: Ref, field_ids: Vec<FieldRef>) -> Self {
        Self::new_unchecked(fragment, field_ids, true)
    }

    /// Tombstone the current backing of `field_ids` in `fragment`, saying
    /// whether their values change. `data_change = true` is the same as
    /// [`new`](Self::new).
    ///
    /// `false` marks one half of a re-encode. Such a tombstone keeps the
    /// fields' overlays and index coverage, the way a `DataReplacement` with
    /// `data_change` false does.
    ///
    /// # Contract
    ///
    /// With `data_change = false` the caller certifies, and nothing downstream
    /// checks, that each field is re-bound in this fragment by an
    /// [`AddDataFile`](super::AddDataFile) in the same operation, also not a
    /// data change, holding the same base values. Apply checks the re-binding
    /// exists, not what it holds.
    pub fn new_unchecked(fragment: Ref, field_ids: Vec<FieldRef>, data_change: bool) -> Self {
        Self {
            fragment,
            field_ids,
            data_change,
        }
    }

    /// The fragment whose fields are tombstoned.
    pub fn fragment(&self) -> Ref {
        self.fragment
    }

    /// The fields whose current backing is tombstoned.
    pub fn field_ids(&self) -> &[FieldRef] {
        &self.field_ids
    }

    pub(super) fn apply(&self, state: &mut WorkingManifest) -> ApplyResult<()> {
        let fragment_id = state.resolve_fragment(self.fragment)?;
        if self.data_change {
            state.reject_data_change_to_rearranged(fragment_id, "TombstoneFieldData")?;
        }
        let field_ids = self
            .field_ids
            .iter()
            .map(|field| state.resolve_schema_field(*field, "TombstoneFieldData"))
            .collect::<ApplyResult<Vec<_>>>()?;
        let schema_field_ids: HashSet<FieldId> = state
            .schema()
            .fields_pre_order()
            .map(|field| field.id)
            .collect();
        let (read_version, new_version) = (state.read_version(), state.new_version());
        let fragment = state.fragment_mut(fragment_id, "TombstoneFieldData")?;

        let mut found: HashSet<FieldId> = HashSet::with_capacity(field_ids.len());
        for file in fragment.files.iter_mut() {
            if !file.fields.iter().any(|id| field_ids.contains(id)) {
                continue;
            }
            found.extend(file.fields.iter().filter(|id| field_ids.contains(id)));
            // A V1 reader finds a field's pages by its position among the
            // file's fields, so tombstoning one slot would decode its siblings
            // from the wrong pages. Like `DataReplacement`, a V1 file is only
            // replaced whole.
            if file.file_version().map_err(ApplyError::Unsupported)? == ConcreteFileVersion::V1 {
                if let Some(live) = file
                    .fields
                    .iter()
                    .find(|id| !field_ids.contains(id) && schema_field_ids.contains(id))
                {
                    return Err(ApplyError::rejected(format!(
                        "TombstoneFieldData for fragment {fragment_id} names fields {:?} of \
                         legacy V1 file {}, which also backs live field {live}; a V1 file's \
                         fields can only be tombstoned all together",
                        field_ids.iter().map(|id| id.get()).collect::<Vec<_>>(),
                        file.path
                    )));
                }
                file.fields = vec![TOMBSTONED_FIELD; file.fields.len()].into();
            } else {
                file.fields = file
                    .fields
                    .iter()
                    .map(|id| {
                        if field_ids.contains(id) {
                            TOMBSTONED_FIELD
                        } else {
                            *id
                        }
                    })
                    .collect::<Vec<_>>()
                    .into();
            }
        }
        if let Some(field_id) = field_ids.iter().find(|id| !found.contains(*id)) {
            return Err(ApplyError::rejected(format!(
                "TombstoneFieldData names field {field_id}, which no data file in fragment \
                 {fragment_id} backs"
            )));
        }

        if self.data_change {
            // New values for these fields supersede the overlays this operation
            // read, and any it added itself, so the drop is not silently masked
            // by stale overlay cells. An overlay committed concurrently is newer
            // than what this operation read and stays on top, as it does over a
            // legacy DataReplacement. The AddDataFile installing the new values
            // still tombstones it, so footprints keep the two from commuting.
            let mut overlays = Vec::with_capacity(fragment.overlays.len());
            for overlay in fragment.overlays.drain(..) {
                let mut one = vec![overlay];
                if one[0].committed_version <= read_version
                    || one[0].committed_version == new_version
                {
                    crate::format::overlay::tombstone_overlay_fields(&mut one, &field_ids);
                }
                overlays.extend(one);
            }
            fragment.overlays = overlays;
            state.rebind_fields(fragment_id, field_ids.iter().copied())?;
            state.note_value_change(fragment_id);
        }
        // A re-encode leaves both alone: the overlays are newer than the base
        // values it moves, and an index over the fields still describes them.
        for field_id in field_ids {
            state.note_tombstone(fragment_id, field_id, self.data_change);
        }
        Ok(())
    }

    /// Whether the fields' values change. See
    /// [`new_unchecked`](Self::new_unchecked).
    pub(super) fn is_data_change(&self) -> bool {
        self.data_change
    }

    /// The data of each named field in this fragment, and nothing else: another
    /// field's data in the same fragment is untouched. New values also
    /// supersede the fields' overlays; see [`Footprint::supersede_overlays`].
    pub(super) fn footprint(&self, footprint: &mut Footprint) {
        footprint.write_field_data(
            self.fragment,
            self.field_ids.iter().copied(),
            self.data_change,
        );
        if self.data_change {
            footprint.supersede_overlays(self.fragment, self.field_ids.iter().copied());
        }
    }
}

impl From<&TombstoneFieldData> for pb_actions::TombstoneFieldData {
    fn from(value: &TombstoneFieldData) -> Self {
        Self {
            fragment: Some(value.fragment.into()),
            field_ids: value.field_ids.iter().map(|id| (*id).into()).collect(),
            data_unchanged: !value.data_change,
        }
    }
}

impl TryFrom<pb_actions::TombstoneFieldData> for TombstoneFieldData {
    type Error = Error;

    fn try_from(message: pb_actions::TombstoneFieldData) -> Result<Self> {
        Ok(Self::new_unchecked(
            required(message.fragment, "TombstoneFieldData.fragment")?.try_into()?,
            message
                .field_ids
                .into_iter()
                .map(FieldRef::try_from)
                .collect::<Result<Vec<_>>>()?,
            !message.data_unchanged,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::DataFile;
    use crate::transaction::action::test_support::{
        added_field, apply, apply_with_indices, backed_manifest, one_column_file,
    };
    use crate::transaction::action::{Action, AddDataFile, AddField, CompositeOperation, UserStep};
    use crate::transaction::test_support::{
        default_build_config, overlay_with_field, sample_index_metadata,
    };
    use crate::transaction::{Operation, ReadVersionState, Transaction};
    use lance_file::version::ConcreteFileVersion;
    use rstest::rstest;
    use std::sync::Arc;

    fn tombstone_field_zero(data_change: bool) -> Action {
        Action::TombstoneFieldData(TombstoneFieldData::new_unchecked(
            Ref::Committed(0),
            vec![FieldRef::Committed(FieldId::from(0))],
            data_change,
        ))
    }

    fn rebind_field_zero(data_change: bool) -> Action {
        Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                Ref::Committed(0),
                one_column_file("data/reencoded.lance"),
                vec![FieldRef::Committed(FieldId::from(0))],
                None,
                data_change,
            )
            .unwrap(),
        )
    }

    #[test]
    fn test_tombstone_field_data_drops_the_backing_file() {
        let next = apply(&backed_manifest(), vec![tombstone_field_zero(true)]).unwrap();

        // The file backed only field 0, so tombstoning it leaves nothing behind.
        assert!(next.fragments[0].files.is_empty());
    }

    /// A legacy V1 file's reader finds a field's pages by its position among
    /// the file's fields, so tombstoning one slot would decode its siblings
    /// from the wrong pages. As with `DataReplacement`, a V1 file is replaced
    /// whole: its live fields are tombstoned together or not at all.
    #[rstest]
    #[case::v2(
        DataFile::new("data/0.lance", vec![FieldId::from(0), FieldId::from(1)], vec![0, 1], ConcreteFileVersion::V2_0, None, None),
        &[0],
        Ok(Some(&[TOMBSTONED_FIELD, FieldId::from(1)][..]))
    )]
    #[case::v1_one_of_its_fields(
        DataFile::new_legacy_from_fields("data/0.lance", [0, 1].map(FieldId::from).to_vec(), None),
        &[0],
        Err("legacy V1 file data/0.lance")
    )]
    #[case::v1_every_field(
        DataFile::new_legacy_from_fields("data/0.lance", [0, 1].map(FieldId::from).to_vec(), None),
        &[0, 1],
        Ok(None)
    )]
    fn test_tombstone_field_data_keeps_a_file_with_a_live_field(
        #[case] file: DataFile,
        #[case] tombstoned: &[i32],
        #[case] expected: std::result::Result<Option<&[FieldId]>, &str>,
    ) {
        let mut manifest = backed_manifest();
        let mut schema_field = added_field("keep");
        schema_field.id = FieldId::from(1);
        manifest.schema.fields.push(schema_field);
        let mut fragment = manifest.fragments[0].clone();
        fragment.files[0] = file;
        manifest.fragments = Arc::new(vec![fragment]);

        let result = apply(
            &manifest,
            vec![Action::TombstoneFieldData(TombstoneFieldData::new(
                Ref::Committed(0),
                tombstoned
                    .iter()
                    .copied()
                    .map(|id| FieldRef::Committed(FieldId::from(id)))
                    .collect(),
            ))],
        );

        match expected {
            Ok(expected_fields) => {
                let next = result.unwrap();
                let fields: Option<Vec<FieldId>> = next.fragments[0]
                    .files
                    .first()
                    .map(|file| file.fields.to_vec());
                assert_eq!(fields.as_deref(), expected_fields);
            }
            Err(message) => {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
                assert!(error.to_string().contains(message), "{error}");
            }
        }
    }

    /// New base values supersede the overlays the writer read, but an overlay
    /// committed after it read is the newer value and stays, as legacy
    /// `DataReplacement` keeps it.
    #[test]
    fn test_tombstone_field_data_keeps_overlays_committed_after_the_read_version() {
        let mut read = backed_manifest();
        read.version = 2;
        let mut fragment = read.fragments[0].clone();
        fragment.overlays = vec![overlay_with_field(0, 2)];
        read.fragments = Arc::new(vec![fragment.clone()]);
        let mut manifest = read.clone();
        manifest.version = 3;
        fragment.overlays.push(overlay_with_field(0, 3));
        manifest.fragments = Arc::new(vec![fragment]);
        let read_at_two = Transaction::new(
            2,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "step",
                vec![tombstone_field_zero(true)],
            )])),
            None,
        );

        let (next, _) = read_at_two
            .build_manifest_with_read_version(
                Some(&manifest),
                vec![],
                "tx.txn",
                &default_build_config(),
                Some(ReadVersionState {
                    manifest: &read,
                    indices: &[],
                }),
            )
            .unwrap();

        let versions: Vec<u64> = next.fragments[0]
            .overlays
            .iter()
            .map(|overlay| overlay.committed_version)
            .collect();
        assert_eq!(versions, vec![3]);
    }

    #[test]
    fn test_tombstone_field_data_prunes_the_fragment_from_covering_indices() {
        let (_, indices) = apply_with_indices(
            &backed_manifest(),
            vec![tombstone_field_zero(true)],
            vec![sample_index_metadata("idx")],
        )
        .unwrap();

        // The index covers field 0, whose data in fragment 0 is now gone.
        assert!(indices[0].fragment_bitmap.as_ref().unwrap().is_empty());
    }

    #[rstest]
    #[case::moving_the_values(false, true)]
    #[case::changing_the_values(true, false)]
    fn test_a_reencode_keeps_overlays_and_index_coverage_only_if_values_do_not_change(
        #[case] data_change: bool,
        #[case] kept: bool,
    ) {
        let mut manifest = backed_manifest();
        let mut fragment = manifest.fragments[0].clone();
        fragment.overlays = vec![overlay_with_field(0, manifest.version)];
        manifest.fragments = Arc::new(vec![fragment]);

        let (next, indices) = apply_with_indices(
            &manifest,
            vec![
                tombstone_field_zero(data_change),
                rebind_field_zero(data_change),
            ],
            vec![sample_index_metadata("idx")],
        )
        .unwrap();

        // Only the overlay's field is tombstoned, which leaves it with none
        // live, so a data change drops it outright.
        assert_eq!(next.fragments[0].overlays.len(), usize::from(kept));
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap().contains(0),
            kept
        );
    }

    #[rstest]
    #[case::a_tombstone_left_unbound(
        vec![tombstone_field_zero(false)],
        "without a data file"
    )]
    #[case::a_rebind_that_changes_data(
        vec![tombstone_field_zero(false), rebind_field_zero(true)],
        "must agree"
    )]
    #[case::a_rebind_of_a_data_changing_tombstone(
        vec![tombstone_field_zero(true), rebind_field_zero(false)],
        "must agree"
    )]
    fn test_a_reencode_without_a_data_change_must_rebind_what_it_tombstones(
        #[case] actions: Vec<Action>,
        #[case] message: &str,
    ) {
        let error = apply(&backed_manifest(), actions).unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn test_tombstone_field_data_rejects_a_field_no_file_backs() {
        let error = apply(
            &backed_manifest(),
            vec![Action::TombstoneFieldData(TombstoneFieldData::new(
                Ref::Committed(0),
                vec![FieldRef::Committed(FieldId::from(7))],
            ))],
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("field 7"), "{error}");
    }

    #[test]
    fn test_tombstone_field_data_can_name_a_field_minted_in_the_same_operation() {
        // A squash of "add column with data" and "re-encode that column" lowers
        // to exactly this, and has no committed id to name the field by.
        let next = apply(
            &backed_manifest(),
            vec![
                Action::AddField(AddField::new(0, added_field("fresh"))),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Committed(0),
                        DataFile::new_unstarted("data/fresh.lance", ConcreteFileVersion::V1),
                        vec![FieldRef::Local(0)],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
                Action::TombstoneFieldData(TombstoneFieldData::new(
                    Ref::Committed(0),
                    vec![FieldRef::Local(0)],
                )),
            ],
        )
        .unwrap();

        // The file that backed only the minted field is left backing nothing
        // and is pruned, so the fragment keeps just its original file.
        assert_eq!(next.fragments[0].files.len(), 1);
        assert!(
            !next.fragments[0]
                .files
                .iter()
                .any(|file| file.path == "data/fresh.lance")
        );
    }
}
