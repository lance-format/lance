// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Planning for steps that append, delete, or update rows.
//!
//! Names resolve to field ids once, in [`RowChangePlan`]. The caller then does
//! the IO and hands the results back to [`StagedChanges::stage_row_changes`].

use std::collections::HashSet;

use lance_core::datatypes::Schema;
use lance_core::{Error, ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID, Result};

use super::decisions::{FieldRole, StepDecisions};
use super::{StagedChanges, StagedStep};
use crate::format::{DeletionFile, Fragment};
use crate::transaction::action::{RowSelection, SelectedRows};

/// The fields a delete or update reads and writes, resolved to field ids.
///
/// ```
/// # use arrow_schema::{DataType, Field, Schema as ArrowSchema};
/// # use lance_core::datatypes::Schema;
/// # use lance_table::transaction::staged::{RowChangePlan, RowChanges};
/// # use lance_table::transaction::StagedChanges;
/// # fn example(changes: &mut StagedChanges, schema: &Schema) -> lance_core::Result<()> {
/// // UPDATE t SET total = price * 2 WHERE id = 5
/// let plan = RowChangePlan::update(schema, ["id"], ["total"], ["price"])?;
/// // Scan, write the new rows and deletion files, then stage what was written.
/// changes.stage_row_changes(plan, vec![RowChanges::default()])?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct RowChangePlan {
    label: &'static str,
    fields: Vec<(FieldRole, i32)>,
    /// Fields whose values must not change in the fragments the step touches.
    guarded_field_ids: Vec<i32>,
    has_unresolved_predicate: bool,
}

impl RowChangePlan {
    /// Plan a delete whose WHERE clause reads `predicate_columns`.
    ///
    /// Predicate columns match case-insensitively. One that does not resolve is
    /// not an error, but pins the base version if the step touches a committed
    /// fragment.
    pub fn delete<'a>(
        schema: &Schema,
        predicate_columns: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        let mut plan = Self {
            label: "delete",
            fields: Vec::new(),
            guarded_field_ids: Vec::new(),
            has_unresolved_predicate: false,
        };
        for name in predicate_columns {
            if let Some(field) = schema
                .resolve_case_insensitive(name)
                .and_then(|path| path.first().copied())
            {
                plan.fields.push((FieldRole::Predicate, field.id));
                plan.guarded_field_ids.push(field.id);
            } else if ![ROW_ID, ROW_ADDR, ROW_CREATED_AT_VERSION]
                .iter()
                .any(|system_column| name.eq_ignore_ascii_case(system_column))
            {
                plan.has_unresolved_predicate = true;
            }
        }
        plan
    }

    /// Plan an update that moves each matched row to a new fragment.
    ///
    /// `assigned_paths` are the fields SET assigns, which may be nested.
    /// `read_columns` are the top-level columns the assigned values read.
    pub fn update<'a>(
        schema: &Schema,
        predicate_columns: impl IntoIterator<Item = &'a str>,
        assigned_paths: impl IntoIterator<Item = &'a str>,
        read_columns: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self> {
        let Self {
            mut fields,
            has_unresolved_predicate,
            ..
        } = Self::delete(schema, predicate_columns);
        let missing = |name: &str| {
            Error::invalid_input(format!(
                "Update names column '{name}', which does not exist in the schema"
            ))
        };

        let mut assigned_ids = HashSet::new();
        for path in assigned_paths {
            let target = schema.field(path).ok_or_else(|| missing(path))?;
            fields.push((FieldRole::SetTarget, target.id));
            assigned_ids.insert(target.id);
        }
        for name in read_columns {
            let column = schema
                .fields
                .iter()
                .find(|field| field.name == name)
                .ok_or_else(|| missing(name))?;
            fields.push((FieldRole::SetInput, column.id));
        }
        // Assigning a field replaces everything nested in it. Parents come first
        // in this order, so the set grows down each assigned subtree.
        for field in schema.fields_pre_order() {
            if assigned_ids.contains(&field.parent_id) {
                assigned_ids.insert(field.id);
            }
            if !assigned_ids.contains(&field.id) {
                fields.push((FieldRole::Copied, field.id));
            }
        }

        Ok(Self {
            label: "update",
            fields,
            // An update reads the predicate and SET inputs and copies the other
            // columns, so it guards every column that a guard can name. A
            // column with children is left out rather than pinning the version.
            guarded_field_ids: schema
                .fields
                .iter()
                .filter(|field| field.children.is_empty() || field.is_packed_struct())
                .map(|field| field.id)
                .collect(),
            has_unresolved_predicate,
        })
    }
}

/// Fragments one pass of a delete or update changed.
#[derive(Debug, Clone, Default)]
pub struct RowChanges {
    /// Fragments with no rows left.
    pub removed_fragment_ids: Vec<u64>,
    /// Fragments that lost rows, with the new deletion file if one was written.
    pub updated_fragments: Vec<(u64, Option<DeletionFile>)>,
    /// Fragments holding the rewritten rows.
    pub new_fragments: Vec<Fragment>,
}

impl RowChanges {
    /// Every row of each committed fragment these changes touch.
    fn committed_selections(&self, step: &StagedStep<'_>) -> Result<Vec<RowSelection>> {
        let mut fragment_ids: Vec<u64> = self
            .removed_fragment_ids
            .iter()
            .copied()
            .chain(self.updated_fragments.iter().map(|(id, _)| *id))
            .filter(|&id| step.fragment_ref(id).committed().is_some())
            .collect();
        fragment_ids.sort_unstable();
        fragment_ids.dedup();
        fragment_ids
            .into_iter()
            .map(|id| {
                let fragment_id = u32::try_from(id).map_err(|_| {
                    Error::invalid_input(format!(
                        "Committed fragment id {id} exceeds u32 selection range"
                    ))
                })?;
                Ok(RowSelection {
                    fragment_id,
                    rows: SelectedRows::Full,
                })
            })
            .collect()
    }

    fn stage(self, step: &mut StagedStep<'_>) -> Result<()> {
        for id in self.removed_fragment_ids {
            step.remove_fragment(id);
        }
        for (id, deletion_file) in self.updated_fragments {
            if let Some(deletion_file) = deletion_file {
                step.set_deletion_file(id, deletion_file)?;
            }
        }
        step.add_fragments(self.new_fragments)?;
        Ok(())
    }
}

impl StagedChanges {
    /// Stage an append of `fragments`, written with `written_schema`.
    ///
    /// `written_schema` is the input schema already bound to this table's field
    /// ids. With no fragments, nothing is staged.
    pub fn stage_append(
        &mut self,
        written_schema: &Schema,
        fragments: Vec<Fragment>,
    ) -> Result<()> {
        let staged_schema = self.working.schema();
        // Promoting a legacy blob column gives it children that the table does
        // not have until the append applies. They are not columns of the input.
        let fields = written_schema
            .fields_pre_order()
            .filter(|field| staged_schema.field_by_id(field.id).is_some())
            .map(|field| (FieldRole::AppendInput, field.id))
            .collect::<Vec<_>>();
        let decisions = self.step_decisions(fields);

        let mut step = self.step("append");
        step.add_fragments(fragments)?;
        step.commit()?;
        self.decisions.push(decisions);
        Ok(())
    }

    /// Stage the fragments that a planned delete or update changed.
    ///
    /// Asserts that the values the step read in committed fragments have not
    /// changed, or pins the base version where an assertion cannot say so. With
    /// no changes, nothing is staged. On error, `self` is left unchanged.
    pub fn stage_row_changes(
        &mut self,
        plan: RowChangePlan,
        changes: Vec<RowChanges>,
    ) -> Result<()> {
        let decisions = StepDecisions {
            has_unresolved_predicate: plan.has_unresolved_predicate,
            ..self.step_decisions(plan.fields)
        };

        let mut step = self.step(plan.label);
        let mut selections = Vec::new();
        for change in &changes {
            selections.extend(change.committed_selections(&step)?);
        }
        step.pins_base_version = plan.has_unresolved_predicate && !selections.is_empty();
        step.assert_cells_unchanged(plan.guarded_field_ids, selections)?;
        for change in changes {
            change.stage(&mut step)?;
        }
        step.commit()?;
        self.decisions.push(decisions);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{legacy_blob_manifest, new_fragment, sample_manifest};
    use super::*;
    use crate::format::{DeletionFileType, Manifest, ManifestBuildConfig};
    use crate::transaction::action::{Action, FieldRef};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_core::datatypes::{OnMissing, OnTypeMismatch};
    use lance_file::version::ConcreteFileVersion;
    use rstest::rstest;
    use std::sync::Arc;

    /// One fragment of `id: 0, s: 1 { x: 2, y: 3 }, Total: 4, tags: 5 [6]`.
    fn manifest() -> Arc<Manifest> {
        let int = |name: &str| ArrowField::new(name, DataType::Int32, true);
        let mut schema = Schema::try_from(&ArrowSchema::new(vec![
            int("id"),
            ArrowField::new("s", DataType::Struct(vec![int("x"), int("y")].into()), true),
            int("Total"),
            ArrowField::new("tags", DataType::List(Arc::new(int("item"))), true),
        ]))
        .unwrap();
        schema.set_field_id(None);
        let mut manifest = Arc::unwrap_or_clone(sample_manifest(false, 1));
        manifest.schema = schema;
        Arc::new(manifest)
    }

    fn staged() -> StagedChanges {
        StagedChanges::new(manifest(), Vec::new(), &ManifestBuildConfig::default()).unwrap()
    }

    fn committed(role: FieldRole, ids: &[i32]) -> Vec<(FieldRole, FieldRef)> {
        ids.iter()
            .map(|&id| (role, FieldRef::Committed(id)))
            .collect()
    }

    fn deletion_file() -> DeletionFile {
        DeletionFile {
            read_version: 3,
            id: 1,
            file_type: DeletionFileType::Array,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: None,
        }
    }

    fn touch_fragment_zero() -> Vec<RowChanges> {
        vec![RowChanges {
            updated_fragments: vec![(0, Some(deletion_file()))],
            ..Default::default()
        }]
    }

    #[rstest]
    #[case::exact("id", &[0], false)]
    #[case::other_case("TOTAL", &[4], false)]
    #[case::nested_path("s.x", &[1], false)]
    #[case::row_id("_RowId", &[], false)]
    #[case::row_address("_rowaddr", &[], false)]
    #[case::created_at("_row_created_at_version", &[], false)]
    #[case::last_updated_at("_row_last_updated_at_version", &[], true)]
    #[case::unknown("gone", &[], true)]
    fn test_predicate_resolution(
        #[case] column: &str,
        #[case] expected: &[i32],
        #[case] unresolved: bool,
    ) {
        let mut changes = staged();
        let plan = RowChangePlan::delete(changes.working_manifest().schema(), [column]);
        assert_eq!(plan.guarded_field_ids, expected);

        // Matching no rows stages nothing and pins nothing, but the step still
        // reports what it resolved.
        changes.stage_row_changes(plan.clone(), Vec::new()).unwrap();
        assert!(changes.is_empty());
        assert!(!changes.requires_original_version());

        changes
            .stage_row_changes(plan, touch_fragment_zero())
            .unwrap();
        // A container column cannot be asserted, so it pins as well.
        assert_eq!(
            changes.requires_original_version(),
            unresolved || column == "s.x"
        );

        let expected = StepDecisions {
            fields: committed(FieldRole::Predicate, expected)
                .into_iter()
                .collect(),
            has_unresolved_predicate: unresolved,
        };
        assert_eq!(changes.decisions(), [expected.clone(), expected]);
    }

    #[rstest]
    #[case::nested_field("s.x", 2, &[0, 1, 3, 4, 5, 6])]
    #[case::whole_struct("s", 1, &[0, 4, 5, 6])]
    fn test_update_records_every_role_and_guards_columns_without_children(
        #[case] assigned: &str,
        #[case] assigned_id: i32,
        #[case] copied: &[i32],
    ) {
        let mut changes = staged();
        let plan = RowChangePlan::update(
            changes.working_manifest().schema(),
            ["id"],
            [assigned],
            ["Total"],
        )
        .unwrap();
        let mut rewritten = touch_fragment_zero();
        rewritten[0].new_fragments =
            vec![new_fragment("data/new.lance", 1, ConcreteFileVersion::V2_1)];
        changes.stage_row_changes(plan, rewritten).unwrap();

        let fields = [
            committed(FieldRole::Predicate, &[0]),
            committed(FieldRole::SetTarget, &[assigned_id]),
            committed(FieldRole::SetInput, &[4]),
            committed(FieldRole::Copied, copied),
        ]
        .concat()
        .into_iter()
        .collect();
        assert_eq!(
            changes.decisions(),
            [StepDecisions {
                fields,
                has_unresolved_predicate: false
            }]
        );

        let actions = &changes.steps()[0].actions;
        assert!(
            matches!(
                actions.as_slice(),
                [
                    Action::AssertCellsUnchanged(guard),
                    Action::SetDeletionFile(_),
                    Action::AddFragment(_),
                    Action::AddDataFile(_),
                ] if guard.fields() == [FieldRef::Committed(0), FieldRef::Committed(4)]
            ),
            "{actions:?}"
        );
        assert!(!changes.requires_original_version());
    }

    #[rstest]
    #[case::assigned("gone", "id")]
    #[case::read("id", "gone")]
    fn test_update_rejects_a_missing_column(#[case] assigned: &str, #[case] read: &str) {
        let error = RowChangePlan::update(&manifest().schema, [], [assigned], [read]).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("'gone'"), "{error}");
    }

    #[test]
    fn test_changes_to_a_staged_fragment_need_no_guard() {
        let mut changes = staged();
        let schema = changes.working_manifest().schema().clone();
        changes
            .stage_append(
                &schema,
                vec![new_fragment("data/new.lance", 2, ConcreteFileVersion::V2_1)],
            )
            .unwrap();
        let plan = RowChangePlan::delete(&schema, ["id", "gone"]);
        let removed = RowChanges {
            removed_fragment_ids: vec![1],
            ..Default::default()
        };
        changes.stage_row_changes(plan, vec![removed]).unwrap();

        let actions = &changes.steps()[1].actions;
        assert!(
            matches!(actions.as_slice(), [Action::RemoveFragment(_)]),
            "{actions:?}"
        );
        assert!(!changes.requires_original_version());
    }

    #[test]
    fn test_append_records_the_columns_its_input_bound() {
        let mut changes = staged();
        let input = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "Total",
            DataType::Int32,
            true,
        )]))
        .unwrap();
        let written = changes
            .working_manifest()
            .schema()
            .project_by_schema(&input, OnMissing::Error, OnTypeMismatch::Error)
            .unwrap();
        changes.stage_append(&written, Vec::new()).unwrap();

        assert!(changes.is_empty());
        assert_eq!(
            changes.decisions(),
            [StepDecisions {
                fields: committed(FieldRole::AppendInput, &[4])
                    .into_iter()
                    .collect(),
                has_unresolved_predicate: false
            }]
        );
    }

    #[test]
    fn test_a_failed_step_records_nothing() {
        let mut changes = staged();
        let schema = changes.working_manifest().schema().clone();
        let plan = RowChangePlan::delete(&schema, ["gone"]);
        let missing = RowChanges {
            removed_fragment_ids: vec![9],
            ..Default::default()
        };
        let error = changes.stage_row_changes(plan, vec![missing]).unwrap_err();
        assert!(error.to_string().contains('9'), "{error}");

        changes
            .stage_append(&schema, vec![Fragment::new(0)])
            .unwrap_err();
        assert!(changes.is_empty());
        assert!(changes.decisions().is_empty());
        assert!(!changes.requires_original_version());
    }

    /// Decisions of `stage` on a table whose columns are `names`, with ids 0, 1, ...
    fn decisions_on(names: &[&str], stage: fn(&mut StagedChanges)) -> Vec<StepDecisions> {
        let mut schema = Schema::try_from(&ArrowSchema::new(
            names
                .iter()
                .map(|name| ArrowField::new(*name, DataType::Int32, true))
                .collect::<Vec<_>>(),
        ))
        .unwrap();
        schema.set_field_id(None);
        let mut manifest = Arc::unwrap_or_clone(sample_manifest(false, 1));
        manifest.schema = schema;
        let config = ManifestBuildConfig::default();
        let mut changes = StagedChanges::new(Arc::new(manifest), Vec::new(), &config).unwrap();
        stage(&mut changes);
        changes.decisions().to_vec()
    }

    fn delete_reading_a_and_b(changes: &mut StagedChanges) {
        let plan = RowChangePlan::delete(changes.working_manifest().schema(), ["a", "b"]);
        changes.stage_row_changes(plan, Vec::new()).unwrap();
    }

    fn set_a_and_b(changes: &mut StagedChanges) {
        let schema = changes.working_manifest().schema();
        let plan = RowChangePlan::update(schema, [], ["a", "b"], []).unwrap();
        changes.stage_row_changes(plan, Vec::new()).unwrap();
    }

    fn append_a_and_b(changes: &mut StagedChanges) {
        let schema = changes.working_manifest().schema();
        let written = schema.project(&["a", "b"]).unwrap();
        changes.stage_append(&written, Vec::new()).unwrap();
    }

    #[rstest]
    #[case::swapped_predicates(&["b", "a", "c"], delete_reading_a_and_b)]
    #[case::swapped_set_targets(&["b", "a", "c"], set_a_and_b)]
    #[case::swapped_append_input(&["b", "a", "c"], append_a_and_b)]
    fn test_decisions_differ_when_names_swap_fields(
        #[case] later: &[&str],
        #[case] stage: fn(&mut StagedChanges),
    ) {
        let planned = decisions_on(&["a", "b", "c"], stage);
        assert_ne!(decisions_on(later, stage), planned);
        // Renaming a column that the step does not name is no change to it.
        assert_eq!(decisions_on(&["a", "b", "renamed"], stage), planned);
    }

    #[test]
    fn test_decisions_differ_when_a_rename_moves_the_unresolved_name() {
        assert_ne!(
            decisions_on(&["a", "c"], delete_reading_a_and_b),
            decisions_on(&["b", "c"], delete_reading_a_and_b)
        );
    }

    #[test]
    fn test_update_after_a_blob_promotion_ignores_the_provisional_children() {
        let config = ManifestBuildConfig::default();
        let mut changes = StagedChanges::new(legacy_blob_manifest(), Vec::new(), &config).unwrap();
        let schema = changes.working_manifest().schema().clone();
        let fragment = new_fragment("data/v22.lance", 1, ConcreteFileVersion::V2_2);
        changes.stage_append(&schema, vec![fragment]).unwrap();
        let (promoted, _) = changes.built_manifest().unwrap();
        assert!(!promoted.schema.fields[0].children.is_empty());

        let update_blob = |changes: &mut StagedChanges, schema: &Schema| {
            let plan = RowChangePlan::update(schema, [], [], []).unwrap();
            changes.stage_row_changes(plan, Vec::new()).unwrap();
            changes.decisions().last().cloned()
        };
        // The children get ids that depend on the version planned against, so
        // recording them would make equal plans differ.
        let before_promotion = update_blob(&mut changes, &schema);
        assert_eq!(
            update_blob(&mut changes, &promoted.schema),
            before_promotion
        );
    }
}
