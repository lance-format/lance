// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Steps that change the schema without reading or writing data.

use lance_core::datatypes::Field;
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;

use super::StagedChanges;
use super::decisions::{FieldRole, StepDecisions};
use crate::format::{ColumnAlteration, plan_drop_columns, plan_metadata_alter_columns};
use crate::transaction::action::{Action, AddField, AlterField, DropField, FieldRef, UserStep};

impl StagedChanges {
    /// Stage dropping `columns`, each with everything nested in it.
    pub fn stage_drop_columns(&mut self, columns: &[&str]) -> Result<()> {
        let (manifest, _) = self.built_manifest()?;
        let remaining = plan_drop_columns(&manifest, columns)?;
        // Ids come from the working schema, which is what the actions apply to.
        // It lacks the children that the built manifest gives a promoted blob.
        let schema = self.working.schema();
        let mut dropped = schema
            .fields_pre_order()
            .map(|field| field.id)
            .filter(|&id| remaining.field_by_id(id).is_none())
            .collect::<Vec<_>>();
        // `DropField` takes only a field with no children left.
        dropped.reverse();
        let actions = dropped
            .iter()
            .map(|&id| Action::DropField(DropField::new(self.working.field_ref_for_id(id))))
            .collect();
        let named = columns.iter().map(|name| {
            let id = schema.field(name).map(|field| field.id);
            (FieldRole::Dropped, name.to_string(), id)
        });
        let decisions = self.step_decisions(named, dropped);
        self.stage_schema_step("drop columns", actions, decisions)
    }

    /// Stage renaming columns or making them nullable.
    ///
    /// Rejects a type change, or making a column required, because both depend
    /// on the values in the column. Each rename applies in schema order and
    /// must not take a name that is still in use, so two columns cannot swap
    /// names in one call.
    pub fn stage_alter_columns(&mut self, alterations: &[ColumnAlteration]) -> Result<()> {
        let schema = self.working.schema();
        let altered = plan_metadata_alter_columns(schema, alterations)?;
        let mut actions = Vec::new();
        for (before, after) in schema.fields_pre_order().zip(altered.fields_pre_order()) {
            let mut alter = AlterField::new(self.working.field_ref_for_id(before.id));
            if after.name != before.name {
                alter = alter.with_name(&after.name);
            }
            if after.nullable != before.nullable {
                alter = alter.with_nullable(after.nullable);
            }
            if alter.name().is_some() || alter.nullable().is_some() {
                actions.push(Action::AlterField(alter));
            }
        }
        let named = alterations.iter().map(|alteration| {
            let id = schema.field(&alteration.path).map(|field| field.id);
            (FieldRole::Altered, alteration.path.clone(), id)
        });
        let decisions = self.step_decisions(named, []);
        self.stage_schema_step("alter columns", actions, decisions)
    }

    /// Stage adding `column`, which reads as null in every existing row.
    pub fn stage_add_null_column(&mut self, column: Field) -> Result<()> {
        if !column.nullable {
            return Err(Error::invalid_input(format!(
                "All-null columns must be nullable, but field '{}' is not.",
                column.name
            )));
        }
        let (manifest, _) = self.built_manifest()?;
        if manifest.data_storage_format.lance_file_format() == ConcreteFileVersion::V1 {
            return Err(Error::not_supported(
                "Cannot add all-null columns to legacy dataset version.",
            ));
        }

        let mut next_token = self.working.next_field_token()?;
        let mut decisions = StepDecisions::default();
        decisions.named.insert(
            (FieldRole::Added, column.name.clone()),
            Some(FieldRef::Local(next_token)),
        );
        let mut actions = Vec::new();
        let mut pending = vec![(None, column)];
        while let Some((parent, mut field)) = pending.pop() {
            let token = next_token;
            next_token = token.checked_add(1).ok_or_else(|| {
                Error::invalid_input(format!("Staged local field token {token} overflows u32"))
            })?;
            decisions.unnamed.insert(FieldRef::Local(token));
            let children = std::mem::take(&mut field.children);
            // Reversed, because the last one pushed is added first.
            pending.extend(
                children
                    .into_iter()
                    .rev()
                    .map(|child| (Some(FieldRef::Local(token)), child)),
            );
            let mut add = AddField::new(token, field);
            if let Some(parent) = parent {
                add = add.with_parent(parent);
            }
            actions.push(Action::AddField(add));
        }
        self.stage_schema_step("add column", actions, decisions)
    }

    /// Stage `actions` as one step, if there are any, and record its decisions.
    fn stage_schema_step(
        &mut self,
        label: &str,
        actions: Vec<Action>,
        decisions: StepDecisions,
    ) -> Result<()> {
        if !actions.is_empty() {
            self.apply_step(UserStep::new(label, actions))?;
        }
        self.decisions.push(decisions);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::rows::{RowChangePlan, RowChanges};
    use super::super::tests::{legacy_blob_manifest, new_fragment, sample_manifest};
    use super::*;
    use crate::format::{DataStorageFormat, ManifestBuildConfig};
    use arrow_schema::{DataType, Field as ArrowField};
    use rstest::rstest;
    use std::sync::Arc;

    /// A table with the single column `id`, field 0.
    fn staged() -> StagedChanges {
        StagedChanges::new(
            sample_manifest(false, 1),
            Vec::new(),
            &ManifestBuildConfig::default(),
        )
        .unwrap()
    }

    fn column(name: &str, data_type: DataType) -> Field {
        Field::try_from(&ArrowField::new(name, data_type, true)).unwrap()
    }

    /// Path and nullability of every field, in schema order.
    fn fields(changes: &StagedChanges) -> Vec<(String, bool)> {
        let schema = changes.working_manifest().schema();
        schema
            .fields_pre_order()
            .map(|field| (schema.field_path(field.id).unwrap(), field.nullable))
            .collect()
    }

    fn decisions(named: &[(FieldRole, &str, FieldRef)], unnamed: &[FieldRef]) -> StepDecisions {
        StepDecisions {
            named: named
                .iter()
                .map(|(role, name, field)| ((*role, name.to_string()), Some(*field)))
                .collect(),
            unnamed: unnamed.iter().copied().collect(),
        }
    }

    #[test]
    fn test_added_column_can_be_altered_guarded_and_dropped() {
        let mut changes = staged();
        let nested = DataType::Struct(
            vec![
                ArrowField::new("a", DataType::Int32, true),
                ArrowField::new("b", DataType::Int32, true),
            ]
            .into(),
        );
        changes
            .stage_add_null_column(column("extra", DataType::Int32))
            .unwrap();
        changes.stage_add_null_column(column("s", nested)).unwrap();
        assert_eq!(
            fields(&changes),
            [
                ("id".to_string(), false),
                ("extra".to_string(), true),
                ("s".to_string(), true),
                ("s.a".to_string(), true),
                ("s.b".to_string(), true),
            ]
        );

        changes
            .stage_alter_columns(&[ColumnAlteration::new("extra".into()).rename("more".into())])
            .unwrap();

        // A delete that reads the added column guards only the committed one.
        let plan = RowChangePlan::delete(changes.working_manifest().schema(), ["id", "more"]);
        let removed = RowChanges {
            removed_fragment_ids: vec![0],
            ..Default::default()
        };
        changes.stage_row_changes(plan, vec![removed]).unwrap();
        let guards = changes.steps()[3]
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::AssertCellsUnchanged(guard) => Some(guard.fields()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(guards, [[FieldRef::Committed(0)]]);
        assert!(!changes.requires_original_version());

        changes.stage_drop_columns(&["s", "more"]).unwrap();
        assert_eq!(fields(&changes), [("id".to_string(), false)]);

        let local = FieldRef::Local;
        assert_eq!(
            changes.decisions(),
            [
                decisions(&[(FieldRole::Added, "extra", local(0))], &[local(0)]),
                decisions(
                    &[(FieldRole::Added, "s", local(1))],
                    &[local(1), local(2), local(3)]
                ),
                decisions(&[(FieldRole::Altered, "extra", local(0))], &[]),
                decisions(
                    &[
                        (FieldRole::Predicate, "id", FieldRef::Committed(0)),
                        (FieldRole::Predicate, "more", local(0)),
                    ],
                    &[]
                ),
                decisions(
                    &[
                        (FieldRole::Dropped, "s", local(1)),
                        (FieldRole::Dropped, "more", local(0)),
                    ],
                    &[local(0), local(1), local(2), local(3)]
                ),
            ]
        );
    }

    #[test]
    fn test_alter_stages_only_what_changes() {
        let mut changes = staged();
        let nullable = || [ColumnAlteration::new("id".into()).set_nullable(true)];
        changes.stage_alter_columns(&nullable()).unwrap();
        changes.stage_alter_columns(&nullable()).unwrap();

        let id = FieldRef::Committed(0);
        let [step] = changes.steps() else {
            panic!("expected one step, got {:?}", changes.steps());
        };
        assert_eq!(
            step.actions,
            [Action::AlterField(AlterField::new(id).with_nullable(true))]
        );
        let altered = decisions(&[(FieldRole::Altered, "id", id)], &[]);
        assert_eq!(changes.decisions(), [altered.clone(), altered]);
    }

    #[rstest]
    #[case::drop_missing(
        |changes: &mut StagedChanges| changes.stage_drop_columns(&["gone"]),
        "Column gone does not exist"
    )]
    #[case::alter_missing(
        |changes: &mut StagedChanges| {
            changes.stage_alter_columns(&[ColumnAlteration::new("gone".into())])
        },
        "Column \"gone\" does not exist"
    )]
    #[case::cast(
        |changes: &mut StagedChanges| {
            changes.stage_alter_columns(&[
                ColumnAlteration::new("id".into()).cast_to(DataType::Int64),
            ])
        },
        "Cannot plan type cast"
    )]
    #[case::add_existing_name(
        |changes: &mut StagedChanges| {
            changes.stage_add_null_column(column("id", DataType::Int32))
        },
        "unique among siblings"
    )]
    #[case::add_required(
        |changes: &mut StagedChanges| {
            let mut required = column("extra", DataType::Int32);
            required.nullable = false;
            changes.stage_add_null_column(required)
        },
        "must be nullable, but field 'extra' is not"
    )]
    fn test_rejected_schema_step_changes_nothing(
        #[case] stage: fn(&mut StagedChanges) -> Result<()>,
        #[case] message: &str,
    ) {
        let mut changes = staged();
        let error = stage(&mut changes).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains(message), "{error}");
        assert!(changes.is_empty());
        assert!(changes.decisions().is_empty());
    }

    #[test]
    fn test_add_null_column_rejects_legacy_storage() {
        let mut manifest = Arc::unwrap_or_clone(sample_manifest(false, 0));
        manifest.data_storage_format = DataStorageFormat::new(ConcreteFileVersion::V1);
        let mut changes = StagedChanges::new(
            Arc::new(manifest),
            Vec::new(),
            &ManifestBuildConfig::default(),
        )
        .unwrap();
        let error = changes
            .stage_add_null_column(column("extra", DataType::Int32))
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
        assert!(error.to_string().contains("legacy"), "{error}");
        assert!(changes.is_empty());
    }

    #[test]
    fn test_drop_a_blob_column_promoted_in_the_transaction() {
        let mut manifest = Arc::unwrap_or_clone(legacy_blob_manifest());
        let mut other = column("other", DataType::Int32);
        other.id = 1;
        manifest.schema.fields.push(other);
        let config = ManifestBuildConfig::default();
        let mut changes = StagedChanges::new(Arc::new(manifest), Vec::new(), &config).unwrap();
        let schema = changes.working_manifest().schema().clone();
        let fragment = new_fragment("data/v22.lance", 1, ConcreteFileVersion::V2_2);
        changes.stage_append(&schema, vec![fragment]).unwrap();

        changes.stage_drop_columns(&["blob"]).unwrap();
        assert_eq!(
            changes.steps()[1].actions,
            [Action::DropField(DropField::new(FieldRef::Committed(0)))]
        );
        assert_eq!(fields(&changes), [("other".to_string(), true)]);
    }
}
