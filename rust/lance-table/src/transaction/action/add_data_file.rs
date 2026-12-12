// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Add a data file to a fragment.

use super::apply::{ApplyError, ApplyResult, WorkingManifest};
use super::proto::required;
use super::{FieldRef, Footprint, Ref};
use crate::format::{DataFile, pb, pb_actions};
use lance_core::datatypes::FieldId;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use std::collections::HashMap;
use std::hash::Hash;

/// Add a data file to a fragment.
///
/// The action claims things about bytes in storage that it cannot check
/// without reading them, so it can only be built with
/// [`try_new_unchecked`](Self::try_new_unchecked), whose caller certifies those
/// claims.
/// Most code should not build one directly, and should instead go through a
/// writer that produces the file and the action together.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct AddDataFile {
    fragment: Ref,
    file: DataFile,
    field_ids: Vec<FieldRef>,
    data_change: bool,
    base: Option<Ref>,
}

impl AddDataFile {
    /// Attach `file` to `fragment`, backing `field_ids`.
    ///
    /// * `fragment` is committed, or a fragment minted earlier in the same
    ///   operation.
    /// * `file` has `fields` and `base_id` unset: apply stamps both from the
    ///   other arguments.
    /// * `field_ids` has one entry per column in `file`, in column order, and is
    ///   the file's only field list.
    /// * `base` is the base path the file lives under: committed, or one minted
    ///   earlier in the same operation. `None` for the dataset's own data
    ///   directory.
    /// * `data_change` says whether the file changes the values its fields
    ///   hold. See [`AddFragmentParts::data_change`](super::AddFragmentParts::data_change).
    ///
    /// # Contract
    ///
    /// "Unchecked" refers to the claims below, which are about bytes in
    /// storage. The caller certifies, and nothing downstream checks, that:
    ///
    /// * `file.path`, resolved against `base`, names a Lance file that exists
    ///   and is readable at the file version `file` declares.
    /// * The file holds exactly as many rows as the fragment's physical rows,
    ///   in the same order.
    /// * The file's columns are `field_ids`, in order, and each holds data of
    ///   its field's type.
    /// * If `data_change` is `false`, every row of the file holds the value the
    ///   fragment already holds for that row and field.
    ///
    /// Breaking the contract is not undefined behavior, but it commits a table
    /// whose reads fail or return the wrong rows.
    ///
    /// # Errors
    ///
    /// Rejects a `file` whose `fields` or `base_id` is set, whose
    /// `column_indices` disagree in length with `field_ids`, or that binds a
    /// field or a column twice.
    pub fn try_new_unchecked(
        fragment: Ref,
        file: DataFile,
        field_ids: Vec<FieldRef>,
        base: Option<Ref>,
        data_change: bool,
    ) -> Result<Self> {
        if !file.fields.is_empty() {
            return Err(Error::invalid_input(format!(
                "AddDataFile for {} carries file.fields {:?}; file.fields must be empty, since \
                 field_ids is the file's field list",
                fragment.display("fragment"),
                file.fields
            )));
        }
        if let Some(base_id) = file.base_id {
            return Err(Error::invalid_input(format!(
                "AddDataFile for {} carries file.base_id {base_id}; file.base_id must be unset, \
                 since the action's base names where the file lives",
                fragment.display("fragment")
            )));
        }
        if !file.column_indices.is_empty() && file.column_indices.len() != field_ids.len() {
            return Err(Error::invalid_input(format!(
                "AddDataFile for {} lists {} field ids but the file has {} columns",
                fragment.display("fragment"),
                field_ids.len(),
                file.column_indices.len()
            )));
        }
        reject_repeat(fragment, &field_ids, |_| true, FieldRef::to_string)?;
        // -1 marks a field with no top-level column of its own, so it may repeat.
        reject_repeat(
            fragment,
            &file.column_indices,
            |column| *column >= 0,
            |column| format!("column {column}"),
        )?;
        Ok(Self {
            fragment,
            file,
            field_ids,
            data_change,
            base,
        })
    }

    /// The fragment the file is added to.
    pub fn fragment(&self) -> Ref {
        self.fragment
    }

    /// The file, with `fields` and `base_id` unset.
    pub fn file(&self) -> &DataFile {
        &self.file
    }

    /// The fields the file backs, one per column, in column order.
    pub fn field_ids(&self) -> &[FieldRef] {
        &self.field_ids
    }

    /// The base path the file lives under, or `None` for the dataset's own
    /// data directory.
    pub fn base(&self) -> Option<Ref> {
        self.base
    }

    pub(super) fn apply(&self, state: &mut WorkingManifest) -> ApplyResult<()> {
        let fragment_id = state.resolve_fragment(self.fragment)?;
        if self.data_change {
            state.reject_data_change_to_rearranged(fragment_id, "AddDataFile")?;
        }
        let resolved = self
            .field_ids
            .iter()
            .map(|field| state.resolve_field(*field))
            .collect::<ApplyResult<Vec<_>>>()?;
        let field_ids = resolved;
        let numeric_field_ids = field_ids.iter().map(|id| id.get()).collect::<Vec<_>>();
        let spilled_lineage = state
            .fragment_mut(fragment_id, "AddDataFile")?
            .spilled_row_lineage_field_ids();
        for id in &field_ids {
            if id.is_schema() {
                // A column for a field the schema does not have is data no
                // reader can see, such as one dropped earlier in the operation.
                if state.schema().field_by_id(*id).is_none() {
                    return Err(ApplyError::rejected(format!(
                        "AddDataFile for fragment {fragment_id} names field {id}, which does \
                         not exist (field ids {numeric_field_ids:?})"
                    )));
                }
            } else if id.is_row_lineage() {
                // The column only means something to a fragment whose metadata
                // points at it, and only a fragment added here can still be
                // given one: a committed fragment's sequences are settled.
                if !state.is_new_fragment(fragment_id) || !spilled_lineage.contains(id) {
                    return Err(ApplyError::rejected(format!(
                        "AddDataFile for fragment {fragment_id} binds row lineage field {id}, \
                         but the fragment is not one this operation adds with that sequence \
                         spilled (field ids {numeric_field_ids:?})"
                    )));
                }
            } else {
                return Err(ApplyError::rejected(format!(
                    "AddDataFile for fragment {fragment_id} names reserved field id {id}; a data \
                     file binds schema fields and its fragment's spilled row lineage columns \
                     only (field ids {numeric_field_ids:?})"
                )));
            }
        }

        let mut file = self.file.clone();
        file.base_id = self.base.map(|base| state.resolve_base(base)).transpose()?;
        // A field's values live in exactly one file, so a second file for the
        // same field is ambiguous. A struct's own id is the exception: a file
        // adding a child under a committed struct lists the parent too, and the
        // parent holds no values of its own unless it is packed. Re-encoding a
        // column goes through TombstoneFieldData first, which frees the slot.
        let exclusive_fields: Vec<FieldId> = field_ids
            .iter()
            .copied()
            .filter(|id| {
                state
                    .schema()
                    .field_by_id(*id)
                    .is_some_and(|field| field.children.is_empty() || field.is_packed_struct())
            })
            .collect();
        file.fields = field_ids.into();

        let fragment = state.fragment_mut(fragment_id, "AddDataFile")?;
        for &field_id in &exclusive_fields {
            if let Some(existing) = fragment
                .files
                .iter()
                .find(|existing| existing.fields.contains(&field_id))
            {
                return Err(ApplyError::rejected(format!(
                    "AddDataFile for fragment {fragment_id} backs field {field_id}, which is \
                     already backed by {}; tombstone the field's data with TombstoneFieldData \
                     first to replace it",
                    existing.path
                )));
            }
        }
        let bound_fields = file.fields.clone();
        fragment.files.push(file);
        // New values supersede an overlay still shadowing the field, which no
        // tombstone precedes them to drop when the fragment had no file for it.
        // A struct parent listed only to place a new child is left out, the
        // same as for index coverage below.
        if self.data_change {
            crate::format::overlay::tombstone_overlay_fields(
                &mut fragment.overlays,
                &exclusive_fields,
            );
        }
        for field_id in bound_fields.iter() {
            state.note_rebind(fragment_id, *field_id, self.data_change)?;
        }
        // A field with no file in this fragment reads as null, and an index
        // may cover the fragment having recorded those nulls; no tombstone
        // precedes the new values to withdraw that coverage. A struct parent
        // listed only to place a new child holds no values, so it is left out:
        // invalidating it would also prune indices on its other children.
        if self.data_change {
            state.rebind_fields(fragment_id, exclusive_fields)?;
            state.note_value_change(fragment_id);
        }
        Ok(())
    }

    /// Whether the file changes the values its fields hold.
    pub(super) fn is_data_change(&self) -> bool {
        self.data_change
    }

    /// Stop binding the fields `dropped` names, if the file can be adapted to
    /// a drop (see [`Self::footprint`]). Returns whether the file still binds
    /// any field.
    pub(super) fn forget_dropped(&mut self, dropped: impl Fn(&FieldRef) -> bool) -> bool {
        if !self.adapts_to_drops() {
            return true;
        }
        let fields: Vec<FieldRef> = self.field_ids.iter().copied().filter(dropped).collect();
        for field in fields {
            self.forget_field(field);
        }
        !self.field_ids.is_empty()
    }

    /// Stop binding `field`, leaving its column in the file unread, the way a
    /// drop leaves the column of a fragment it finds already committed.
    fn forget_field(&mut self, field: FieldRef) {
        let kept = |position: usize| self.field_ids.get(position) != Some(&field);
        // Columns past the field list are bound by no field, and stay.
        let column_indices: Vec<i32> = (0..self.file.column_indices.len())
            .filter(|position| kept(*position))
            .map(|position| self.file.column_indices[position])
            .collect();
        self.file.column_indices = column_indices.into();
        self.field_ids.retain(|id| *id != field);
    }

    /// The data of every committed field the file backs, in the fragment it is
    /// attached to. A file backing only minted fields writes nothing.
    ///
    /// Where [`Self::adapts_to_drops`], the field need not still exist: a drop
    /// landing first is adapted to after the check (see
    /// [`CompositeOperation::forget_dropped_fields`](super::CompositeOperation::forget_dropped_fields)).
    /// Otherwise, in a fragment this set mints, it must.
    ///
    /// New values also supersede the field's overlays in a committed fragment;
    /// see [`Footprint::supersede_overlays`].
    pub(super) fn footprint(&self, footprint: &mut Footprint) {
        if self.fragment.committed().is_none() && !self.adapts_to_drops() {
            for field in self.field_ids.iter().copied() {
                footprint.require_field(field);
            }
        }
        footprint.write_field_data(
            self.fragment,
            self.field_ids.iter().copied(),
            self.data_change,
        );
        if self.data_change {
            footprint.supersede_overlays(self.fragment, self.field_ids.iter().copied());
        }
    }

    /// Whether a drop landing first can be adapted to by leaving the field
    /// out: only in a fragment this set mints, and not in a legacy V1 file,
    /// whose reader places columns by field position. An unparsable version
    /// counts as V1.
    fn adapts_to_drops(&self) -> bool {
        self.fragment.committed().is_none()
            && !matches!(
                self.file.file_version(),
                Ok(ConcreteFileVersion::V1) | Err(_)
            )
    }
}

/// Reject a value that appears twice among the `values` that `counts`, naming
/// both positions so the writer can find the pair.
fn reject_repeat<T: Copy + Eq + Hash>(
    fragment: Ref,
    values: &[T],
    counts: impl Fn(&T) -> bool,
    describe: impl Fn(&T) -> String,
) -> Result<()> {
    let mut first_seen = HashMap::with_capacity(values.len());
    for (position, value) in values.iter().enumerate() {
        if !counts(value) {
            continue;
        }
        if let Some(first) = first_seen.insert(*value, position) {
            return Err(Error::invalid_input(format!(
                "AddDataFile for {} binds {} at positions {first} and {position}; each field \
                 and column is bound at most once per file",
                fragment.display("fragment"),
                describe(value)
            )));
        }
    }
    Ok(())
}

impl From<&AddDataFile> for pb_actions::AddDataFile {
    fn from(value: &AddDataFile) -> Self {
        Self {
            fragment: Some(value.fragment.into()),
            file: Some(pb::DataFile::from(&value.file)),
            field_ids: value.field_ids.iter().map(|id| (*id).into()).collect(),
            data_unchanged: !value.data_change,
            base: value.base.map(Into::into),
        }
    }
}

impl TryFrom<pb_actions::AddDataFile> for AddDataFile {
    type Error = Error;

    fn try_from(message: pb_actions::AddDataFile) -> Result<Self> {
        Self::try_new_unchecked(
            required(message.fragment, "AddDataFile.fragment")?.try_into()?,
            DataFile::try_from(required(message.file, "AddDataFile.file")?)?,
            message
                .field_ids
                .into_iter()
                .map(FieldRef::try_from)
                .collect::<Result<Vec<_>>>()?,
            message.base.map(Ref::try_from).transpose()?,
            !message.data_unchanged,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{IndexMetadata, RowIdMeta};
    use crate::rowids::write_row_ids;
    use crate::transaction::action::test_support::{
        added_field, apply, apply_with_indices, backed_manifest, manifest_with_base, mint_base,
        one_column_file, unbacked_manifest,
    };
    use crate::transaction::action::{
        Action, AddField, AddFragment, AddFragmentParts, CompositeOperation, DropField,
        TombstoneFieldData, UserStep,
    };
    use crate::transaction::test_support::{
        default_build_config, make_stable_row_id_manifest, overlay_with_field,
        sample_index_metadata,
    };
    use crate::transaction::{Operation, ReadVersionState, Transaction};
    use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
    use lance_core::ROW_ID_FIELD_ID;
    use lance_file::version::ConcreteFileVersion;
    use rstest::rstest;
    use std::sync::Arc;

    #[test]
    fn test_add_data_file_rejects_an_unbound_local_token() {
        let manifest = unbacked_manifest();
        let error = apply(
            &manifest,
            vec![Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Local(3),
                    one_column_file("data/x.lance"),
                    vec![FieldRef::Committed(FieldId::from(0))],
                    None,
                    true,
                )
                .unwrap(),
            )],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("local fragment token 3"),
            "unexpected error: {error}"
        );
    }

    /// A drop that landed after an append read is adapted to by leaving the
    /// field out of the append's new file, whose column then sits unread. A
    /// V1 file is left whole: its reader places columns by field position.
    #[test]
    fn test_adapting_to_a_drop_leaves_the_field_out_of_new_files() {
        let read = apply(
            &unbacked_manifest(),
            vec![Action::AddField(AddField::new(0, added_field("dropped")))],
        )
        .unwrap();
        let current = apply(
            &read,
            vec![Action::DropField(DropField::new(FieldRef::Committed(
                FieldId::from(1),
            )))],
        )
        .unwrap();
        let file = |fields: &[i32]| {
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Local(0),
                    DataFile {
                        column_indices: (0..).take(fields.len()).collect(),
                        ..DataFile::new_unstarted("data/new.lance", ConcreteFileVersion::V2_0)
                    },
                    fields
                        .iter()
                        .copied()
                        .map(FieldId::from)
                        .map(FieldRef::Committed)
                        .collect(),
                    None,
                    true,
                )
                .unwrap(),
            )
        };
        let append = CompositeOperation::new(vec![UserStep::new(
            "append",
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
                file(&[0, 1]),
                file(&[1]),
            ],
        )]);
        let land = |append: &CompositeOperation| {
            Transaction::new(
                read.version,
                Operation::CompositeOperation(append.clone()),
                None,
            )
            .build_manifest_with_read_version(
                Some(&current),
                vec![],
                "tx.txn",
                &default_build_config(),
                Some(ReadVersionState {
                    manifest: &read,
                    indices: &[],
                }),
            )
            .map(|(manifest, _)| manifest)
        };

        let error = land(&append).unwrap_err();
        assert!(
            error.to_string().contains("which does not exist"),
            "unexpected error: {error}"
        );

        let mut v1_append = append.clone();
        for action in v1_append.steps[0].actions.iter_mut() {
            if let Action::AddDataFile(file) = action {
                file.file = DataFile::new_unstarted("data/new.lance", ConcreteFileVersion::V1);
            }
        }
        v1_append.forget_dropped_fields(&std::collections::HashSet::from([FieldId::from(1)]));
        assert!(land(&v1_append).is_err(), "a V1 file is not adapted");

        let mut append = append;
        append.forget_dropped_fields(&std::collections::HashSet::from([FieldId::from(1)]));
        let manifest = land(&append).unwrap();
        let added = manifest.fragments.last().unwrap();
        assert_eq!(
            added.files.len(),
            1,
            "a file left binding nothing is dropped"
        );
        assert_eq!(added.files[0].fields.as_ref(), &[FieldId::from(0)]);
        assert_eq!(added.files[0].column_indices.as_ref(), &[0]);
    }

    /// `field_ids` is the only field list on the wire; a second one in the
    /// embedded file could only disagree with it.
    #[test]
    fn test_add_data_file_rejects_a_file_carrying_its_own_field_ids() {
        let mut file = one_column_file("data/x.lance");
        file.fields = vec![FieldId::from(0)].into();
        file.column_indices = vec![0].into();

        let error = AddDataFile::try_new_unchecked(
            Ref::Local(0),
            file,
            vec![FieldRef::Committed(FieldId::from(0))],
            None,
            true,
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("file.fields must be empty"),
            "unexpected error: {error}"
        );
    }

    /// `base` is where the file lives; the embedded `base_id` is stamped from
    /// it, so a writer that sets that too has said it twice.
    #[rstest]
    #[case::own_directory(None, None, false, Ok(None))]
    #[case::committed_base(None, Some(Ref::Committed(1)), false, Ok(Some(1)))]
    #[case::base_minted_earlier(None, Some(Ref::Local(0)), true, Ok(Some(2)))]
    #[case::embedded_base_id(Some(1), None, false, Err("file.base_id must be unset"))]
    #[case::embedded_base_id_beside_base(
        Some(1),
        Some(Ref::Committed(1)),
        false,
        Err("file.base_id must be unset")
    )]
    #[case::committed_base_the_dataset_lacks(
        None,
        Some(Ref::Committed(0)),
        false,
        Err("base id 0 in an action names no base path of the dataset")
    )]
    #[case::base_not_minted(
        None,
        Some(Ref::Local(0)),
        false,
        Err("local base token 0, which no earlier action in this operation minted")
    )]
    fn test_add_data_file_stamps_its_base(
        #[case] embedded_base_id: Option<u32>,
        #[case] base: Option<Ref>,
        #[case] mint_base_first: bool,
        #[case] expected: std::result::Result<Option<u32>, &str>,
    ) {
        let mut file = one_column_file("data/x.lance");
        file.base_id = embedded_base_id;
        let mut actions = Vec::new();
        if mint_base_first {
            actions.push(mint_base());
        }
        actions.push(Action::AddField(AddField::new(0, added_field("added"))));
        // An embedded base_id is rejected when the action is built, the rest
        // when it is applied.
        let result = AddDataFile::try_new_unchecked(
            Ref::Committed(0),
            file,
            vec![FieldRef::Local(0)],
            base,
            true,
        )
        .and_then(|action| {
            actions.push(Action::AddDataFile(action));
            apply(&manifest_with_base(), actions)
        });

        match expected {
            Ok(base_id) => {
                let next = result.unwrap();
                assert_eq!(next.fragments[0].files.last().unwrap().base_id, base_id);
            }
            Err(message) => {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
                assert!(
                    error.to_string().contains(message),
                    "unexpected error: {error}"
                );
            }
        }
    }

    fn new_fragment(row_id_meta: Option<RowIdMeta>) -> Action {
        Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
            id: Ref::Local(0),
            physical_rows: 10,
            row_id_meta,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
            data_change: true,
        }))
    }

    fn file_binding(fragment: Ref, field_ids: &[FieldId]) -> Action {
        Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                fragment,
                DataFile {
                    column_indices: (0..).take(field_ids.len()).collect(),
                    ..DataFile::new_unstarted("data/x.lance", ConcreteFileVersion::V2_0)
                },
                field_ids.iter().copied().map(FieldRef::Committed).collect(),
                None,
                true,
            )
            .unwrap(),
        )
    }

    /// A file binds schema fields, plus the hidden lineage column of a
    /// sequence its own fragment declared spilled in this operation. Every
    /// other negative id is a sentinel of the stored format, not a column.
    #[rstest]
    #[case::unassigned_placeholder(
        vec![new_fragment(None), file_binding(Ref::Local(0), &[FieldId::from(0), FieldId::from(-1)])],
        Some("reserved field id -1")
    )]
    #[case::tombstone(
        vec![new_fragment(None), file_binding(Ref::Local(0), &[FieldId::from(0), FieldId::from(-2)])],
        Some("reserved field id -2")
    )]
    #[case::unknown_negative(
        vec![new_fragment(None), file_binding(Ref::Local(0), &[FieldId::from(0), FieldId::from(-6)])],
        Some("reserved field id -6")
    )]
    #[case::lineage_in_a_committed_fragment(
        vec![file_binding(Ref::Committed(0), &[ROW_ID_FIELD_ID])],
        Some("row lineage field -3")
    )]
    #[case::lineage_the_fragment_keeps_inline(
        vec![
            new_fragment(Some(RowIdMeta::Inline(write_row_ids(&(10..20).into()).into()))),
            file_binding(Ref::Local(0), &[FieldId::from(0), ROW_ID_FIELD_ID]),
        ],
        Some("row lineage field -3")
    )]
    #[case::lineage_the_fragment_spills(
        vec![
            new_fragment(Some(RowIdMeta::Column)),
            file_binding(Ref::Local(0), &[FieldId::from(0), ROW_ID_FIELD_ID]),
        ],
        None
    )]
    #[case::lineage_in_a_file_of_its_own(
        vec![
            new_fragment(Some(RowIdMeta::Column)),
            file_binding(Ref::Local(0), &[FieldId::from(0)]),
            file_binding(Ref::Local(0), &[ROW_ID_FIELD_ID]),
        ],
        None
    )]
    #[case::spilled_lineage_no_file_carries(
        vec![new_fragment(Some(RowIdMeta::Column)), file_binding(Ref::Local(0), &[FieldId::from(0)])],
        Some("spills row lineage field -3 but no AddDataFile binds it")
    )]
    #[case::spilled_lineage_two_files_carry(
        vec![
            new_fragment(Some(RowIdMeta::Column)),
            file_binding(Ref::Local(0), &[FieldId::from(0), ROW_ID_FIELD_ID]),
            file_binding(Ref::Local(0), &[ROW_ID_FIELD_ID]),
        ],
        Some("binds row lineage field -3 in more than one data file")
    )]
    fn test_add_data_file_binds_only_schema_and_declared_lineage_fields(
        #[case] actions: Vec<Action>,
        #[case] expected_error: Option<&str>,
    ) {
        // Spilling row ids takes a dataset that has them.
        let mut fragment = backed_manifest().fragments[0].clone();
        fragment.row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&(0..10).into()).into()));
        let manifest = make_stable_row_id_manifest(vec![fragment]);

        let result = apply(&manifest, actions);
        match expected_error {
            None => {
                result.unwrap();
            }
            Some(message) => {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
                assert!(
                    error.to_string().contains(message),
                    "unexpected error: {error}"
                );
            }
        }
    }

    /// A data file maps each field to one column and each column to one field,
    /// so a repeat in either list leaves a reader two answers. A column index
    /// of -1 (a field with no top-level column) is not a column, and a v1 file
    /// has no column indices at all.
    #[rstest]
    #[case::distinct(&[0, 1], &[0, 1], None)]
    #[case::repeated_field(&[0, 0], &[0, 1], Some("binds field 0 at positions 0 and 1"))]
    #[case::repeated_column(&[0, 1], &[2, 2], Some("binds column 2 at positions 0 and 1"))]
    #[case::repeated_unplaced_column(&[0, 1], &[-1, -1], None)]
    #[case::no_column_indices(&[0, 1], &[], None)]
    fn test_add_data_file_rejects_a_repeated_binding(
        #[case] field_ids: &[i32],
        #[case] column_indices: &[i32],
        #[case] expected_error: Option<&str>,
    ) {
        let mut manifest = backed_manifest();
        manifest.schema =
            lance_core::datatypes::Schema::try_from(&arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("a", arrow_schema::DataType::Int32, true),
                arrow_schema::Field::new("b", arrow_schema::DataType::Int32, true),
            ]))
            .unwrap();
        let mut file = one_column_file("data/x.lance");
        file.column_indices = column_indices.into();

        let result = AddDataFile::try_new_unchecked(
            Ref::Local(0),
            file,
            field_ids
                .iter()
                .copied()
                .map(|id| FieldRef::Committed(FieldId::from(id)))
                .collect(),
            None,
            true,
        )
        .and_then(|action| {
            apply(
                &manifest,
                vec![new_fragment(None), Action::AddDataFile(action)],
            )
        });

        match expected_error {
            None => {
                result.unwrap();
            }
            Some(message) => {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
                assert!(
                    error.to_string().contains(message),
                    "unexpected error: {error}"
                );
            }
        }
    }

    #[test]
    fn test_add_data_file_rejects_a_column_count_mismatch() {
        let mut file = one_column_file("data/x.lance");
        file.column_indices = vec![0, 1].into();

        let error = AddDataFile::try_new_unchecked(
            Ref::Committed(0),
            file,
            vec![FieldRef::Committed(FieldId::from(0))],
            None,
            true,
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("1 field ids"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_add_data_file_rejects_a_missing_fragment() {
        let manifest = unbacked_manifest();
        let error = apply(
            &manifest,
            vec![Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Committed(7),
                    one_column_file("data/x.lance"),
                    vec![FieldRef::Committed(FieldId::from(0))],
                    None,
                    true,
                )
                .unwrap(),
            )],
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("fragment 7"), "{error}");
    }

    fn add_file_for_field_zero() -> Action {
        Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                Ref::Committed(0),
                one_column_file("data/new.lance"),
                vec![FieldRef::Committed(FieldId::from(0))],
                None,
                true,
            )
            .unwrap(),
        )
    }

    #[test]
    fn test_add_data_file_rejects_a_field_another_file_already_backs() {
        let error = apply(&backed_manifest(), vec![add_file_for_field_zero()]).unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("already backed by data/0.lance"),
            "unexpected error: {error}"
        );
    }

    /// Field 0 has no file in fragment 0, so it reads as null there, and the
    /// index recorded those nulls. Filling it in changes the values unless the
    /// writer says otherwise, and new values supersede an overlay shadowing
    /// the field, as they do for a `DataReplacement`.
    #[rstest]
    #[case::new_values(true, false)]
    #[case::unchanged_values(false, true)]
    fn test_add_data_file_supersedes_overlays_and_index_coverage_only_on_a_data_change(
        #[case] data_change: bool,
        #[case] kept: bool,
    ) {
        let mut manifest = unbacked_manifest();
        let mut fragment = manifest.fragments[0].clone();
        fragment.overlays = vec![overlay_with_field(0, manifest.version)];
        manifest.fragments = Arc::new(vec![fragment]);

        let (next, indices) = apply_with_indices(
            &manifest,
            vec![Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Committed(0),
                    one_column_file("data/x.lance"),
                    vec![FieldRef::Committed(FieldId::from(0))],
                    None,
                    data_change,
                )
                .unwrap(),
            )],
            vec![sample_index_metadata("idx")],
        )
        .unwrap();

        assert_eq!(next.fragments[0].overlays.len(), usize::from(kept));
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap().contains(0),
            kept
        );
    }

    /// A file adding `s.y` lists the struct `s` too, but `s` holds no values of
    /// its own, so an index or overlay on its other child `s.x` still describes
    /// the data.
    #[test]
    fn test_add_data_file_keeps_coverage_of_a_sibling_under_a_listed_parent() {
        let mut manifest = backed_manifest();
        manifest.schema =
            lance_core::datatypes::Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
                "s",
                DataType::Struct(Fields::from(vec![ArrowField::new(
                    "x",
                    DataType::Int32,
                    true,
                )])),
                true,
            )]))
            .unwrap();
        let mut fragment = manifest.fragments[0].clone();
        fragment.files[0].fields = [0, 1].map(FieldId::from).to_vec().into();
        fragment.files[0].column_indices = vec![-1, 0].into();
        fragment.overlays = vec![overlay_with_field(1, manifest.version)];
        manifest.fragments = Arc::new(vec![fragment]);
        let index_on_x = IndexMetadata {
            fields: vec![FieldId::from(1)],
            ..sample_index_metadata("idx")
        };
        let mut file = one_column_file("data/y.lance");
        file.column_indices = vec![-1, 0].into();

        let (next, indices) = apply_with_indices(
            &manifest,
            vec![
                Action::AddField(
                    AddField::new(0, added_field("y"))
                        .with_parent(FieldRef::Committed(FieldId::from(0))),
                ),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Committed(0),
                        file,
                        vec![FieldRef::Committed(FieldId::from(0)), FieldRef::Local(0)],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
            ],
            vec![index_on_x],
        )
        .unwrap();

        assert!(indices[0].fragment_bitmap.as_ref().unwrap().contains(0));
        assert_eq!(next.fragments[0].overlays.len(), 1);
    }

    #[test]
    fn test_add_data_file_may_back_a_field_tombstoned_earlier_in_the_set() {
        let next = apply(
            &backed_manifest(),
            vec![
                Action::TombstoneFieldData(TombstoneFieldData::new(
                    Ref::Committed(0),
                    vec![FieldRef::Committed(FieldId::from(0))],
                )),
                add_file_for_field_zero(),
            ],
        )
        .unwrap();

        let backing: Vec<&str> = next.fragments[0]
            .files
            .iter()
            .filter(|file| file.fields.contains(&FieldId::from(0)))
            .map(|file| file.path.as_str())
            .collect();
        assert_eq!(backing, ["data/new.lance"]);
    }
}
