// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Planning for steps that append, delete, or update rows.
//!
//! Names resolve to field ids once, in [`RowChangePlan`]. The caller then does
//! the IO and hands the results back to [`StagedChanges::stage_row_changes`].

use std::collections::HashSet;

use lance_core::datatypes::{Field, Schema, format_field_path_minimal, parse_field_path};
use lance_core::{
    Error, ROW_ADDR, ROW_CREATED_AT_VERSION_FIELD_ID, ROW_ID_FIELD_ID, Result, row_lineage_field_id,
};

use super::decisions::FieldRole;
use super::{StagedChanges, StagedStep};
use crate::format::{DeletionFile, Fragment};
use crate::transaction::action::{RowSelection, SelectedRows, is_assertable_field};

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
    /// Each name given, with the ids from its top-level column down to the
    /// field it names. Empty if it names no field.
    named_fields: Vec<(FieldRole, String, Vec<i32>)>,
    copied_field_ids: Vec<i32>,
    /// Fields whose values must not change in the fragments the step touches.
    guarded_field_ids: Vec<i32>,
    predicate_pins_version: bool,
}

impl RowChangePlan {
    /// Plan a delete whose WHERE clause reads `predicate_columns`.
    ///
    /// Predicate columns may be nested, and match case-insensitively. A path
    /// that goes below a column's schema fields, such as a map key, names the
    /// deepest field it reaches. A column that is not in `schema` is not an
    /// error, but pins the base version if the step touches a committed
    /// fragment, unless it is a system column whose values cannot change in
    /// place.
    pub fn delete<'a>(
        schema: &Schema,
        predicate_columns: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        let mut plan = Self {
            label: "delete",
            named_fields: Vec::new(),
            copied_field_ids: Vec::new(),
            guarded_field_ids: Vec::new(),
            predicate_pins_version: false,
        };
        for name in predicate_columns {
            let stored_path = deepest_field(name, |path| schema.resolve_case_insensitive(path));
            let lineage_id = row_lineage_field_id(&name.to_ascii_lowercase());
            let path = match &stored_path {
                Some(path) => field_ids(path),
                None => lineage_id.into_iter().collect(),
            };
            plan.named_fields
                .push((FieldRole::Read, name.to_string(), path));
            // A row in a given fragment keeps its id, address, and created-at
            // version. A concurrent write in place changes its last-updated-at
            // version. The address has no field id, so it is known by name.
            let is_fixed_system_column = matches!(
                lineage_id,
                Some(ROW_ID_FIELD_ID | ROW_CREATED_AT_VERSION_FIELD_ID)
            ) || name.eq_ignore_ascii_case(ROW_ADDR);
            if let Some(path) = stored_path {
                plan.guarded_field_ids.push(path[0].id);
            } else if !is_fixed_system_column {
                plan.predicate_pins_version = true;
            }
        }
        plan
    }

    /// Plan an update that moves each matched row to a new fragment.
    ///
    /// `assigned_paths` are the fields SET assigns, which may be nested.
    /// `read_columns` are the columns the assigned values read, which may be too.
    /// Predicate columns resolve as in [`Self::delete`]. The other names must
    /// match exactly.
    ///
    /// # Errors
    ///
    /// Returns an error if an assigned path or read column is not in `schema`.
    pub fn update<'a>(
        schema: &Schema,
        predicate_columns: impl IntoIterator<Item = &'a str>,
        assigned_paths: impl IntoIterator<Item = &'a str>,
        read_columns: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self> {
        let Self {
            mut named_fields,
            predicate_pins_version,
            ..
        } = Self::delete(schema, predicate_columns);
        let missing = |name: &str| {
            Error::invalid_input(format!(
                "Update names column '{name}', which does not exist in the schema"
            ))
        };

        let mut assigned_ids = HashSet::new();
        for path in assigned_paths {
            let target = field_ids(&schema.resolve(path).ok_or_else(|| missing(path))?);
            assigned_ids.extend(target.last());
            named_fields.push((FieldRole::SetTarget, path.to_string(), target));
        }
        for name in read_columns {
            let column =
                deepest_field(name, |path| schema.resolve(path)).ok_or_else(|| missing(name))?;
            named_fields.push((FieldRole::Read, name.to_string(), field_ids(&column)));
        }
        let mut copied_field_ids = Vec::new();
        // Assigning a field replaces everything nested in it. Parents come first
        // in this order, so the set grows down each assigned subtree.
        for field in schema.fields_pre_order() {
            if assigned_ids.contains(&field.parent_id) {
                assigned_ids.insert(field.id);
            }
            if !assigned_ids.contains(&field.id) {
                copied_field_ids.push(field.id);
            }
        }

        Ok(Self {
            label: "update",
            named_fields,
            copied_field_ids,
            // An update copies every column it does not assign, so it guards
            // every column that a guard can name. Lists and unpacked structs
            // are left out rather than pinning the version: moving rows out of
            // a fragment already conflicts with a concurrent write to that
            // fragment's columns.
            guarded_field_ids: schema
                .fields
                .iter()
                .filter(|field| is_assertable_field(field))
                .map(|field| field.id)
                .collect(),
            predicate_pins_version,
        })
    }
}

/// Resolve `name` to the fields from its top-level column down, dropping
/// trailing segments that are not schema fields.
fn deepest_field<'a>(
    name: &str,
    resolve: impl Fn(&str) -> Option<Vec<&'a Field>>,
) -> Option<Vec<&'a Field>> {
    let segments = parse_field_path(name).ok()?;
    let segments: Vec<&str> = segments.iter().map(String::as_str).collect();
    (1..=segments.len())
        .rev()
        .find_map(|depth| resolve(&format_field_path_minimal(&segments[..depth])))
}

fn field_ids(path: &[&Field]) -> Vec<i32> {
    path.iter().map(|field| field.id).collect()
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
        let columns = written_schema
            .fields
            .iter()
            .map(|field| (FieldRole::AppendInput, field.name.clone(), Some(field.id)));
        let field_ids = written_schema.fields_pre_order().map(|field| field.id);
        let decisions = self.step_decisions(columns, field_ids);

        let mut step = self.step("append");
        step.add_fragments(fragments)?;
        step.commit()?;
        self.decisions.push(decisions);
        Ok(())
    }

    /// Stage the fragments that a planned delete or update changed.
    ///
    /// Asserts that every field the plan names in WHERE or SET still exists, so
    /// a concurrent drop of one conflicts. This holds even if the step only
    /// changes rows that this transaction added.
    ///
    /// In the committed fragments touched, also asserts that the fields the
    /// plan guards have not changed. Pins the base version instead for a guarded
    /// field that an assertion cannot name, or a predicate column outside the
    /// schema whose values may change. With no changes, nothing is staged. On
    /// error, `self` is left unchanged.
    pub fn stage_row_changes(
        &mut self,
        plan: RowChangePlan,
        changes: Vec<RowChanges>,
    ) -> Result<()> {
        // A promoted blob column has children that only the built manifest
        // holds, so a name that reaches one stands for the column.
        let schema = self.working.schema();
        let named_fields: Vec<_> = plan
            .named_fields
            .into_iter()
            .map(|(role, name, path)| {
                let id = path
                    .into_iter()
                    .rev()
                    .find(|&id| id < 0 || schema.field_by_id(id).is_some());
                (role, name, id)
            })
            .collect();
        let stored_field_ids: Vec<i32> = named_fields
            .iter()
            .filter_map(|(_, _, id)| id.filter(|&id| id >= 0))
            .collect();
        let decisions = self.step_decisions(named_fields, plan.copied_field_ids);

        let mut step = self.step(plan.label);
        let mut selections = Vec::new();
        for change in &changes {
            selections.extend(change.committed_selections(&step)?);
        }
        step.pins_base_version = plan.predicate_pins_version && !selections.is_empty();
        step.assert_cells_unchanged(plan.guarded_field_ids, selections)?;
        for change in changes {
            change.stage(&mut step)?;
        }
        if !step.actions.is_empty() {
            step.assert_fields_exist(stored_field_ids)?;
        }
        step.commit()?;
        self.decisions.push(decisions);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::decisions::StepDecisions;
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

    fn decisions(named: &[(FieldRole, &str, Option<i32>)], unnamed: &[i32]) -> StepDecisions {
        StepDecisions {
            named: named
                .iter()
                .map(|(role, name, id)| ((*role, name.to_string()), id.map(FieldRef::Committed)))
                .collect(),
            unnamed: unnamed.iter().copied().map(FieldRef::Committed).collect(),
        }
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
    #[case::exact("id", Some(0), &[0], false)]
    #[case::other_case("TOTAL", Some(4), &[4], false)]
    // A container column cannot be asserted, so its guard pins instead.
    #[case::nested_path("s.x", Some(2), &[1], true)]
    #[case::below_the_schema("Total.key", Some(4), &[4], false)]
    #[case::row_id("_RowId", Some(-3), &[], false)]
    #[case::row_address("_RowAddr", None, &[], false)]
    #[case::created_at("_row_created_at_version", Some(-4), &[], false)]
    #[case::last_updated_at("_row_last_updated_at_version", Some(-5), &[], true)]
    #[case::unknown("gone", None, &[], true)]
    fn test_predicate_resolution(
        #[case] column: &str,
        #[case] resolved: Option<i32>,
        #[case] guarded: &[i32],
        #[case] pins: bool,
    ) {
        let mut changes = staged();
        let plan = RowChangePlan::delete(changes.working_manifest().schema(), [column]);
        assert_eq!(plan.guarded_field_ids, guarded);

        // Matching no rows stages nothing and pins nothing, but the step still
        // reports what it resolved.
        changes.stage_row_changes(plan.clone(), Vec::new()).unwrap();
        assert!(changes.is_empty());
        assert!(!changes.requires_original_version());

        changes
            .stage_row_changes(plan, touch_fragment_zero())
            .unwrap();
        assert_eq!(changes.requires_original_version(), pins);

        let expected = decisions(&[(FieldRole::Read, column, resolved)], &[]);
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

        let named = [
            (FieldRole::Read, "id", Some(0)),
            (FieldRole::SetTarget, assigned, Some(assigned_id)),
            (FieldRole::Read, "Total", Some(4)),
        ];
        assert_eq!(changes.decisions(), [decisions(&named, copied)]);

        let actions = &changes.steps()[0].actions;
        assert!(
            matches!(
                actions.as_slice(),
                [
                    Action::AssertCellsUnchanged(guard),
                    Action::SetDeletionFile(_),
                    Action::AddFragment(_),
                    Action::AddDataFile(_),
                    Action::AssertCellsUnchanged(existence),
                ] if guard.fields() == [FieldRef::Committed(0), FieldRef::Committed(4)]
                    && existence.fields() == [FieldRef::Committed(assigned_id)]
                    && existence.rows().is_empty()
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
    fn test_changes_to_a_staged_fragment_assert_only_that_the_columns_exist() {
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
            matches!(
                actions.as_slice(),
                [Action::RemoveFragment(_), Action::AssertCellsUnchanged(existence)]
                    if existence.fields() == [FieldRef::Committed(0)] && existence.rows().is_empty()
            ),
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
            [decisions(
                &[(FieldRole::AppendInput, "Total", Some(4))],
                &[4]
            )]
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
