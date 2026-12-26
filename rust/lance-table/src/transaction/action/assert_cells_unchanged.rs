// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Assert that the cells an operation read are unchanged.

use super::apply::{ApplyError, ApplyResult, WorkingManifest};
use super::row_selection::{reject_repeated_fragments, row_selections_from_proto};
use super::{FieldRef, Footprint, Ref, RowSelection};
use crate::format::pb_actions;
use lance_core::datatypes::Field;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};

/// A precondition rather than a delta: the declared cells -- every field in
/// [`Self::fields`] at every row in [`Self::rows`] -- hold the values they held
/// at the version the operation read.
///
/// Conflict detection otherwise compares only what two operations write, which
/// is snapshot isolation: `UPDATE t SET a = b` and `UPDATE t SET b = a` from one
/// snapshot write disjoint columns, so both commit and the columns end up
/// swapped -- a result neither serial order produces, since either leaves the
/// two columns equal. A writer whose values depend on what it read declares
/// the read here, and a concurrent commit that changed those cells makes it
/// conflict.
///
/// "Changed" follows the cell preconditions proposed for the legacy
/// transaction (#9121): a field dropped or redefined, a selected fragment
/// removed, a data file carrying a declared field replaced, or an overlay
/// written over it. A change to the deletion vector does not count: a deleted
/// row's value is invisible. The check may over-reject but never under-reject;
/// for now it works at fragment granularity, so a row selection narrower than
/// the whole fragment is honored as the whole fragment.
///
/// Only top-level leaf columns, and packed structs, can be declared. A
/// footprint has no schema to relate a field to its descendants, so a write to
/// a struct child or a list item would go unnoticed by an assertion over its
/// parent, and the reverse.
///
/// With no rows, there are no cells to compare, and the assertion is only that
/// each field is still in the schema. A rename or any other change to the field
/// is allowed, and any schema field can be declared, nested ones included.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct AssertCellsUnchanged {
    fields: Vec<FieldRef>,
    rows: Vec<RowSelection>,
}

impl AssertCellsUnchanged {
    /// Declare that the operation read `fields` at `rows`. With no `rows`,
    /// declare only that `fields` still exist.
    ///
    /// # Errors
    ///
    /// Rejects a field minted in the same operation, which has no value at the
    /// version read, and a fragment selected twice.
    pub fn try_new(fields: Vec<FieldRef>, rows: Vec<RowSelection>) -> Result<Self> {
        if let Some(token) = fields.iter().find_map(FieldRef::local) {
            return Err(Error::invalid_input(format!(
                "AssertCellsUnchanged names a field minted in the same operation (local \
                 token {token}), which has no value at the version read"
            )));
        }
        reject_repeated_fragments(&rows, "AssertCellsUnchanged")?;
        Ok(Self { fields, rows })
    }

    /// The fields read, all committed.
    pub fn fields(&self) -> &[FieldRef] {
        &self.fields
    }

    /// The rows read, one selection per committed fragment.
    pub fn rows(&self) -> &[RowSelection] {
        &self.rows
    }

    /// Nothing to apply -- the assertion is checked when two operations are
    /// compared. What it names is still checked against the version it lands
    /// on, so an assertion over something that is not there fails rather than
    /// silently guarding nothing.
    pub(super) fn apply(&self, state: &mut WorkingManifest) -> ApplyResult<()> {
        for field in &self.fields {
            let field_id = state.resolve_schema_field(*field, "AssertCellsUnchanged")?;
            let field = state.schema().field_by_id(field_id).ok_or_else(|| {
                ApplyError::rejected(format!(
                    "AssertCellsUnchanged names field {field_id}, which is not in the schema"
                ))
            })?;
            if !self.rows.is_empty() {
                check_assertable(field, "AssertCellsUnchanged")?;
            }
        }
        for selection in &self.rows {
            let fragment_id =
                state.resolve_fragment(Ref::Committed(u64::from(selection.fragment_id)))?;
            // A read-only lookup, so an assertion neither copies the fragment
            // nor marks it as written by the step.
            if !state.has_live_fragment(fragment_id) {
                return Err(ApplyError::rejected(format!(
                    "AssertCellsUnchanged targets fragment {fragment_id}, which does not exist"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn is_data_change(&self) -> bool {
        false
    }

    /// The cells of the declared fields in the selected fragments, at fragment
    /// granularity, or the fields' existence if no rows are declared. A minted
    /// field names nothing a concurrent set could write, and `try_new` rejects
    /// it anyway.
    pub(super) fn footprint(&self, footprint: &mut Footprint) {
        if self.rows.is_empty() {
            for field in &self.fields {
                footprint.require_field(*field);
            }
            return;
        }
        let fields: Vec<i32> = self
            .fields
            .iter()
            .filter_map(|field| field.committed())
            .collect();
        let fragments: Vec<u64> = self
            .rows
            .iter()
            .map(|selection| u64::from(selection.fragment_id))
            .collect();
        footprint.assert_cells_unchanged(&fields, &fragments);
    }
}

/// Returns whether `field` can be named in cell/key assertions (top-level leaf or packed struct).
pub fn is_assertable_field(field: &Field) -> bool {
    let has_own_values = field.children.is_empty() || field.is_packed_struct();
    field.parent_id < 0 && has_own_values
}

/// Footprints match the fields an assertion names to the field ids a write
/// records, exactly and without a schema. A write to a nested value is
/// recorded under its descendants' ids -- a V2.1 list overlay under its item's,
/// a struct rewrite under its children's -- so an assertion over a field with
/// children, or over a child, would not see it. Only a top-level leaf column,
/// or a packed struct, whose values live under its own id, can be asserted.
pub(super) fn check_assertable(field: &Field, action: &str) -> ApplyResult<()> {
    if is_assertable_field(field) {
        return Ok(());
    }
    Err(ApplyError::rejected(format!(
        "{action} names field {} ('{}'), which is nested or holds nested fields; only \
         top-level leaf columns and packed structs can be asserted, because conflict \
         detection matches field ids exactly and a write to a nested value is recorded \
         under its descendants' ids",
        field.id, field.name
    )))
}

impl From<&AssertCellsUnchanged> for pb_actions::AssertCellsUnchanged {
    fn from(value: &AssertCellsUnchanged) -> Self {
        Self {
            fields: value.fields.iter().map(|field| (*field).into()).collect(),
            rows: value.rows.iter().map(Into::into).collect(),
        }
    }
}

impl TryFrom<pb_actions::AssertCellsUnchanged> for AssertCellsUnchanged {
    type Error = Error;

    fn try_from(message: pb_actions::AssertCellsUnchanged) -> Result<Self> {
        Self::try_new(
            message
                .fields
                .into_iter()
                .map(FieldRef::try_from)
                .collect::<Result<Vec<_>>>()?,
            row_selections_from_proto(message.rows, "AssertCellsUnchanged")?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transaction::action::Action;
    use crate::transaction::action::SelectedRows;
    use crate::transaction::action::test_support::{apply, backed_manifest};
    use arrow_schema::{DataType, Field as ArrowField, Fields};
    use rstest::rstest;
    use std::sync::Arc;

    fn read(fields: &[i32], fragments: &[u32]) -> Action {
        Action::AssertCellsUnchanged(
            AssertCellsUnchanged::try_new(
                fields.iter().copied().map(FieldRef::Committed).collect(),
                fragments
                    .iter()
                    .map(|fragment_id| RowSelection {
                        fragment_id: *fragment_id,
                        rows: SelectedRows::Full,
                    })
                    .collect(),
            )
            .unwrap(),
        )
    }

    fn nested_manifest() -> crate::format::Manifest {
        let mut manifest = backed_manifest();
        manifest.schema =
            lance_core::datatypes::Schema::try_from(&arrow_schema::Schema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new(
                    "s",
                    DataType::Struct(Fields::from(vec![ArrowField::new(
                        "x",
                        DataType::Int32,
                        true,
                    )])),
                    true,
                ),
                ArrowField::new(
                    "tags",
                    DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))),
                    true,
                ),
            ]))
            .unwrap();
        manifest
    }

    /// What an assertion names is checked against the version it lands on.
    /// `nested_manifest` holds fragment 0, a top-level `id` (0), an unpacked
    /// struct `s` (1) with child `x` (2), and a list `tags` (3) with item (4).
    #[rstest]
    #[case::a_top_level_column(read(&[0], &[0]), None)]
    #[case::no_cells(read(&[], &[]), None)]
    #[case::a_field_beyond_the_read_version(read(&[9], &[0]), Some("names field 9 by a Committed ref"))]
    #[case::a_fragment_beyond_the_read_version(read(&[0], &[7]), Some("fragment 7 by a Committed ref"))]
    #[case::an_unpacked_struct(read(&[1], &[0]), Some("names field 1 ('s'), which is nested or holds nested fields"))]
    #[case::a_struct_child(read(&[2], &[0]), Some("names field 2 ('x'), which is nested or holds nested fields"))]
    #[case::a_list(read(&[3], &[0]), Some("names field 3 ('tags'), which is nested or holds nested fields"))]
    #[case::a_list_item(read(&[4], &[0]), Some("names field 4 ('item'), which is nested or holds nested fields"))]
    #[case::a_reserved_id(read(&[-3], &[0]), Some("names reserved field id -3"))]
    #[case::existence_of_nested_fields(read(&[1, 2, 3, 4], &[]), None)]
    #[case::existence_of_a_missing_field(read(&[9], &[]), Some("names field 9 by a Committed ref"))]
    fn test_an_assertion_names_cells_that_exist(
        #[case] assertion: Action,
        #[case] expected_error: Option<&str>,
    ) {
        let result = apply(&nested_manifest(), vec![assertion]);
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

    /// A field minted in the same operation has no value at the version read.
    #[test]
    fn test_an_assertion_rejects_a_minted_field() {
        let error = AssertCellsUnchanged::try_new(
            vec![FieldRef::Local(0)],
            vec![RowSelection {
                fragment_id: 0,
                rows: SelectedRows::Full,
            }],
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("names a field minted in the same operation"),
            "unexpected error: {error}"
        );
    }

    #[rstest]
    #[case::repeated_fragment(
        vec![
            pb_actions::RowSelection {
                fragment_id: 0,
                coverage: Some(pb_actions::row_selection::Coverage::Full(())),
            },
            pb_actions::RowSelection {
                fragment_id: 0,
                coverage: Some(pb_actions::row_selection::Coverage::Full(())),
            },
        ],
        "selects rows of fragment 0 more than once"
    )]
    #[case::bad_bitmap(
        vec![pb_actions::RowSelection {
            fragment_id: 0,
            coverage: Some(pb_actions::row_selection::Coverage::Bitmap(vec![1, 2, 3])),
        }],
        "not a portable Roaring bitmap"
    )]
    #[case::no_coverage(
        vec![pb_actions::RowSelection { fragment_id: 0, coverage: None }],
        "without saying which"
    )]
    fn test_decoding_rejects_a_malformed_row_selection(
        #[case] rows: Vec<pb_actions::RowSelection>,
        #[case] expected: &str,
    ) {
        let error = AssertCellsUnchanged::try_from(pb_actions::AssertCellsUnchanged {
            fields: vec![FieldRef::Committed(0).into()],
            rows,
        })
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains(expected),
            "unexpected error: {error}"
        );
    }
}
