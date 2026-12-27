// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Planning and V2 action construction for `add_columns` on a table carrying
//! column-group state (the complete B layout).
//!
//! `add_columns` keeps the legacy `Merge`/`MergeDelta` path on L0 tables. On a
//! B table the group placement of the new top-level columns is planned before
//! any data file is written, so the writer can split and place files by group
//! and base. The plan is then turned into one atomic `CompositeOperation`:
//!
//! * `AddField` mints every new top-level and nested field;
//! * `AddColumnGroup` mints anonymous or named groups, `UpdateColumnGroup`
//!   appends fields to existing ones;
//! * `AddFragment` / `AddDataFile` attach the data files the writer produced.
//!
//! Group ids, field ids and fragment ids are never baked into the transaction:
//! every newly minted group, field and fragment is named by a local token, so
//! conflict replay re-allocates them on the newer version.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use lance_core::datatypes::{Field, Schema};
use lance_core::{Error, Result};
use lance_table::format::{
    ColumnGroupDefinition, DataFile, Fragment, MAX_COLUMN_GROUP_FILES_PER_FRAGMENT, Manifest,
};
use lance_table::transaction::action::{
    Action, AddColumnGroup, AddDataFile, AddField, AddFragment, AddFragmentParts,
    CompositeOperation, FieldRef, Ref, RefreshRowVersionMetadata, RowSelection, SelectedRows,
    UpdateColumnGroup, UserStep,
};
use lance_table_runtime::write::ColumnGroupMode;

use super::schema_evolution::{ColumnGroupSpec, ColumnGroupWriteMode};
use super::updater::ColumnGroupWriteTarget;

/// How one `add_columns` call delivers its new columns to the storage layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AddColumnsGrouping {
    /// L0 tables and the fragment-level staging API: legacy `Merge`/`MergeDelta`.
    Legacy,
    /// B table without explicit group specs: route by [`ColumnGroupMode`].
    Plain(ColumnGroupMode),
    /// B table with explicit `Append`/`Ensure`/`NewGeneration` specs.
    Specs,
}

impl AddColumnsGrouping {
    pub(super) fn is_v2(self) -> bool {
        !matches!(self, Self::Legacy)
    }
}

/// One group-level placement planned for the new top-level columns of a call.
#[derive(Debug, Clone)]
pub(super) struct PlannedGroupWrite {
    /// New top-level column names that join this group, in output order.
    pub columns: Vec<String>,
    /// Existing group to append to, or `None` to mint a new anonymous/named
    /// group with the given key and base.
    pub existing_group: Option<u32>,
    /// Key of a group this call mints; both empty for an anonymous group.
    pub name: String,
    pub version: String,
    /// Data base for this group's newly written files (`None` = dataset root).
    pub base_id: Option<u32>,
}

/// Plan the groups a B-table `add_columns` call creates or grows.
///
/// Returns one entry per group that receives new top-level columns, in the
/// order the call groups them (spec order, or output order for plain routing).
/// A call that adds no top-level columns (for example one that only adds a
/// child under an existing struct) creates no groups and returns an empty plan;
/// the nested child inherits its top-level parent's group.
pub(super) fn plan_group_writes(
    manifest: &Manifest,
    new_top_names: &[String],
    specs: &[ColumnGroupSpec],
    grouping: AddColumnsGrouping,
) -> Result<Vec<PlannedGroupWrite>> {
    match grouping {
        AddColumnsGrouping::Legacy => Err(Error::internal(
            "the legacy add_columns path does not plan column groups",
        )),
        AddColumnsGrouping::Plain(mode) => plan_plain_writes(manifest, new_top_names, mode),
        AddColumnsGrouping::Specs => plan_spec_writes(manifest, new_top_names, specs),
    }
}

/// Plan where the writer must place each output top-level column.
///
/// Every top-level field of `output_schema` gets exactly one target: a new
/// top-level column belongs to its planned group, and an existing top-level
/// field that is only gaining nested children is written to the base of the
/// group that already owns it (or the root when it is ungrouped).
pub(super) fn plan_writer_targets(
    manifest: &Manifest,
    output_top_names: &[String],
    specs: &[ColumnGroupSpec],
    grouping: AddColumnsGrouping,
) -> Result<Vec<ColumnGroupWriteTarget>> {
    let old_top_ids: HashMap<&str, i32> = manifest
        .schema
        .fields
        .iter()
        .map(|field| (field.name.as_str(), field.id))
        .collect();
    let new_top_names: Vec<String> = output_top_names
        .iter()
        .filter(|name| !old_top_ids.contains_key(name.as_str()))
        .cloned()
        .collect();

    let writes = plan_group_writes(manifest, &new_top_names, specs, grouping)?;
    let definitions = manifest.effective_column_groups()?;
    let mut targets = Vec::with_capacity(writes.len() + output_top_names.len());
    let mut assigned: HashSet<&str> = HashSet::with_capacity(output_top_names.len());

    for write in &writes {
        for column in &write.columns {
            if !assigned.insert(column.as_str()) {
                return Err(Error::internal(format!(
                    "new column `{column}` was planned into more than one writer target"
                )));
            }
        }
        targets.push(ColumnGroupWriteTarget {
            columns: write.columns.iter().cloned().collect(),
            base_id: write.base_id,
        });
    }

    // A new nested field inherits the top-level field's membership. Its file
    // must therefore land on the base that top-level field's group owns.
    for name in output_top_names {
        let Some(field_id) = old_top_ids.get(name.as_str()) else {
            continue;
        };
        if !assigned.insert(name.as_str()) {
            continue;
        }
        let base_id = definitions
            .iter()
            .find(|definition| definition.field_ids.contains(field_id))
            .and_then(|definition| definition.base_id);
        targets.push(ColumnGroupWriteTarget {
            columns: HashSet::from([name.clone()]),
            base_id,
        });
    }

    if let Some(unassigned) = output_top_names
        .iter()
        .find(|name| !assigned.contains(name.as_str()))
    {
        return Err(Error::internal(format!(
            "output column `{unassigned}` was not assigned to a writer target"
        )));
    }
    Ok(targets)
}

fn plan_plain_writes(
    manifest: &Manifest,
    new_top_names: &[String],
    mode: ColumnGroupMode,
) -> Result<Vec<PlannedGroupWrite>> {
    if new_top_names.is_empty() {
        // A plain call that only adds nested fields under existing top-level
        // columns mints no group: those children inherit the parent's group.
        return Ok(Vec::new());
    }
    let writes = match mode {
        ColumnGroupMode::Disabled => {
            return Err(Error::not_supported(
                "ColumnGroupMode::Disabled leaves new columns ungrouped, which the column-group \
                 layout does not support yet; add them with ColumnGroupMode::Auto or Fixed, or \
                 place them in a named group with add_columns_with_groups"
                    .to_string(),
            ));
        }
        ColumnGroupMode::Auto => vec![anonymous_write(new_top_names.to_vec())],
        ColumnGroupMode::Fixed(width) => {
            if width == 0 {
                return Err(Error::invalid_input(
                    "column group pack size must be at least 1",
                ));
            }
            new_top_names
                .chunks(width)
                .map(|chunk| anonymous_write(chunk.to_vec()))
                .collect()
        }
    };
    let created = writes
        .iter()
        .filter(|write| write.existing_group.is_none())
        .count();
    check_group_count(manifest, created)?;
    Ok(writes)
}

fn anonymous_write(columns: Vec<String>) -> PlannedGroupWrite {
    PlannedGroupWrite {
        columns,
        existing_group: None,
        name: String::new(),
        version: String::new(),
        base_id: None,
    }
}

fn plan_spec_writes(
    manifest: &Manifest,
    new_top_names: &[String],
    specs: &[ColumnGroupSpec],
) -> Result<Vec<PlannedGroupWrite>> {
    if specs.is_empty() {
        return Err(Error::invalid_input(
            "add_columns_with_groups requires at least one column group spec".to_string(),
        ));
    }
    if new_top_names.is_empty() {
        // Point at the first column the caller named when there is one, so an
        // existing-field typo is reported as such rather than as an empty call.
        if let Some(column) = specs.iter().flat_map(|spec| spec.columns.iter()).next() {
            return Err(Error::invalid_input(format!(
                "column `{column}` was not added by this call"
            )));
        }
        return Err(Error::invalid_input(
            "add_columns_with_groups requires at least one new top-level column".to_string(),
        ));
    }

    let existing_by_key: HashMap<(String, String), ColumnGroupDefinition> = manifest
        .effective_column_groups()?
        .into_iter()
        .filter_map(|definition| {
            (!definition.is_anonymous()).then(|| {
                (
                    (definition.name.clone(), definition.version.clone()),
                    definition,
                )
            })
        })
        .collect();
    let new_top_set: HashSet<&str> = new_top_names.iter().map(String::as_str).collect();

    let mut covered: HashSet<String> = HashSet::with_capacity(new_top_names.len());
    let mut writes = Vec::with_capacity(specs.len());
    for spec in specs {
        let key = (spec.key.name.clone(), spec.key.version.clone());
        let existing = match spec.mode {
            ColumnGroupWriteMode::Append => {
                Some(existing_by_key.get(&key).cloned().ok_or_else(|| {
                    Error::invalid_input(format!(
                        "column group `{}` version `{}` does not exist; use NewGeneration or \
                             Ensure",
                        spec.key.name, spec.key.version
                    ))
                })?)
            }
            ColumnGroupWriteMode::Ensure => existing_by_key.get(&key).cloned(),
            ColumnGroupWriteMode::NewGeneration => {
                if existing_by_key.contains_key(&key) {
                    return Err(Error::invalid_input(format!(
                        "column group `{}` version `{}` already exists; use Append or Ensure",
                        spec.key.name, spec.key.version
                    )));
                }
                None
            }
        };
        // An existing group keeps its key and base; an omitted base means the
        // group's current base, an explicit base must agree with it.
        let base_id = match &existing {
            Some(definition) => {
                if let Some(base_id) = definition.base_id {
                    check_writable_group_base(manifest, base_id)?;
                }
                match (spec.base_id, definition.base_id) {
                    (None, base) => base,
                    (Some(base), current) if current == Some(base) => Some(base),
                    (Some(base), current) => {
                        return Err(Error::invalid_input(format!(
                            "column group `{}` version `{}` lives on base {:?}, but the append \
                             targets base {base}",
                            spec.key.name, spec.key.version, current
                        )));
                    }
                }
            }
            None => match spec.base_id {
                Some(base_id) => {
                    check_writable_group_base(manifest, base_id)?;
                    Some(base_id)
                }
                None => None,
            },
        };
        let columns = if spec.columns.is_empty() {
            // A single spec may leave its column list empty, meaning every new
            // top-level column of the call; a multi-spec call must list them.
            if specs.len() != 1 {
                return Err(Error::invalid_input(
                    "when adding multiple column groups in one call, every group must list its \
                     columns"
                        .to_string(),
                ));
            }
            new_top_names.to_vec()
        } else {
            spec.columns.clone()
        };
        for column in &columns {
            if !new_top_set.contains(column.as_str()) {
                return Err(Error::invalid_input(format!(
                    "column `{column}` was not added by this call"
                )));
            }
            if !covered.insert(column.clone()) {
                return Err(Error::invalid_input(format!(
                    "column `{column}` is listed in more than one column group"
                )));
            }
        }
        writes.push(PlannedGroupWrite {
            columns,
            existing_group: existing.map(|definition| definition.group_id),
            name: spec.key.name.clone(),
            version: spec.key.version.clone(),
            base_id,
        });
    }

    if let Some(missing) = new_top_names.iter().find(|name| !covered.contains(*name)) {
        return Err(Error::invalid_input(format!(
            "new column `{missing}` is not assigned to a column group"
        )));
    }
    let created = writes
        .iter()
        .filter(|write| write.existing_group.is_none())
        .count();
    check_group_count(manifest, created)?;
    Ok(writes)
}

fn check_writable_group_base(manifest: &Manifest, base_id: u32) -> Result<()> {
    let base = manifest.base_paths.get(&base_id).ok_or_else(|| {
        Error::invalid_input(format!(
            "column group base id {base_id} is not registered on this dataset"
        ))
    })?;
    if base.is_dataset_root {
        return Err(Error::invalid_input(format!(
            "base {base_id} ('{}') is a dataset root (is_dataset_root=true) and cannot store \
             column-group data, group manifests, or indices; use a data-only base \
             (is_dataset_root=false) or the dataset root instead, or migrate the group to a \
             supported base before writing",
            base.path
        )));
    }
    Ok(())
}

fn check_group_count(manifest: &Manifest, created: usize) -> Result<()> {
    let existing = manifest.effective_column_groups()?.len();
    if existing.saturating_add(created) > MAX_COLUMN_GROUP_FILES_PER_FRAGMENT {
        return Err(Error::invalid_input(format!(
            "adding these column groups would exceed the limit of \
             {MAX_COLUMN_GROUP_FILES_PER_FRAGMENT} groups per fragment; use a wider pack size, \
             or explicitly regroup or drop existing groups first"
        )));
    }
    Ok(())
}

/// Turn the schema diff, the written fragments and the group plan into the
/// ordered action list of one `add_columns` composite.
///
/// The action order follows apply's dependencies: fields are minted before any
/// group or data action names them, groups are defined before the data files
/// they place, and a new fragment is added before its files.
pub(super) fn build_add_columns_actions(
    manifest: &Manifest,
    new_schema: &Schema,
    new_fragments: &[Fragment],
    specs: &[ColumnGroupSpec],
    grouping: AddColumnsGrouping,
) -> Result<Vec<Action>> {
    if !grouping.is_v2() {
        return Err(Error::internal(
            "the legacy add_columns path does not build V2 actions",
        ));
    }
    let old_schema = &manifest.schema;
    let old_field_ids: HashSet<i32> = old_schema.field_ids().into_iter().collect();
    let old_top_ids: HashSet<i32> = old_schema.fields.iter().map(|field| field.id).collect();

    let mut field_tokens: HashMap<i32, u32> = HashMap::new();
    let mut add_fields: Vec<Action> = Vec::new();
    let mut next_field_token = 0u32;
    collect_new_fields(
        &new_schema.fields,
        None,
        &old_field_ids,
        &mut field_tokens,
        &mut add_fields,
        &mut next_field_token,
    );

    let new_tops: Vec<(String, u32)> = new_schema
        .fields
        .iter()
        .filter(|field| !old_top_ids.contains(&field.id))
        .map(|field| {
            let token = field_tokens.get(&field.id).copied().ok_or_else(|| {
                Error::internal(format!(
                    "new top-level field '{}' has no local token",
                    field.name
                ))
            })?;
            Ok((field.name.clone(), token))
        })
        .collect::<Result<Vec<_>>>()?;
    let new_top_names: Vec<String> = new_tops.iter().map(|(name, _)| name.clone()).collect();
    let writes = plan_group_writes(manifest, &new_top_names, specs, grouping)?;

    let mut group_actions = Vec::with_capacity(writes.len());
    let mut next_group_token = 0u32;
    for write in &writes {
        let mut field_refs = Vec::with_capacity(write.columns.len());
        for column in &write.columns {
            let (_, token) = new_tops
                .iter()
                .find(|(name, _)| name == column)
                .ok_or_else(|| {
                    Error::internal(format!(
                        "planned column `{column}` is not a new top-level field"
                    ))
                })?;
            field_refs.push(FieldRef::Local(*token));
        }
        match write.existing_group {
            Some(group_id) => {
                let update = UpdateColumnGroup::try_new(
                    Ref::Committed(u64::from(group_id)),
                    None,
                    None,
                    field_refs,
                    Vec::new(),
                    None,
                    false,
                )?;
                group_actions.push(Action::UpdateColumnGroup(update));
            }
            None => {
                let base = write.base_id.map(|base| Ref::Committed(u64::from(base)));
                let add = AddColumnGroup::try_new(
                    next_group_token,
                    write.name.clone(),
                    write.version.clone(),
                    field_refs,
                    base,
                )?;
                next_group_token += 1;
                group_actions.push(Action::AddColumnGroup(add));
            }
        }
    }

    let old_fragments: HashMap<u64, &Fragment> = manifest
        .fragments
        .iter()
        .map(|fragment| (fragment.id, fragment))
        .collect();
    let mut add_fragments: Vec<Action> = Vec::new();
    let mut add_data_files: Vec<Action> = Vec::new();
    let mut restamped_fragments: Vec<RowSelection> = Vec::new();
    let mut next_fragment_token = 0u32;
    for fragment in new_fragments {
        let old = old_fragments.get(&fragment.id).copied();
        let fragment_ref = match old {
            Some(_) => Ref::Committed(fragment.id),
            None => {
                let token = next_fragment_token;
                next_fragment_token += 1;
                let fragment_ref = Ref::Local(token);
                if fragment.deletion_file.is_some() || !fragment.overlays.is_empty() {
                    return Err(Error::internal(format!(
                        "add_columns produced a new fragment {} with deletions or overlays",
                        fragment.id
                    )));
                }
                add_fragments.push(Action::AddFragment(AddFragment::new_unchecked(
                    AddFragmentParts {
                        id: fragment_ref,
                        physical_rows: fragment.physical_rows.unwrap_or(0) as u64,
                        row_id_meta: fragment.row_id_meta.clone(),
                        last_updated_at_version_meta: fragment.last_updated_at_version_meta.clone(),
                        created_at_version_meta: fragment.created_at_version_meta.clone(),
                        clustering_id: fragment
                            .clustering_id
                            .map(|id| Ref::Committed(u64::from(id))),
                        metadata: Arc::new(fragment.metadata.clone()),
                        data_change: true,
                    },
                )));
                fragment_ref
            }
        };
        for file in &fragment.files {
            let existed = old.is_some_and(|old| {
                old.files
                    .iter()
                    .any(|existing| existing.path == file.path && existing.base_id == file.base_id)
            });
            if existed {
                continue;
            }
            if old.is_some() && manifest.uses_stable_row_ids() {
                // `AddDataFile` with `data_change = true` marks a committed
                // fragment's values changed, which a stable-row-id table needs
                // reflected in the per-row version sequence. Adding a column
                // gives every row of the fragment a value for it, so the whole
                // fragment is restamped.
                let fragment_id = u32::try_from(fragment.id).map_err(|_| {
                    Error::invalid_input(format!(
                        "fragment id {} exceeds the row-selection range",
                        fragment.id
                    ))
                })?;
                if !restamped_fragments
                    .iter()
                    .any(|selection| selection.fragment_id == fragment_id)
                {
                    restamped_fragments.push(RowSelection {
                        fragment_id,
                        rows: SelectedRows::Full,
                    });
                }
            }
            add_data_files.push(Action::AddDataFile(new_data_file_action(
                &field_tokens,
                &old_field_ids,
                fragment_ref,
                file,
            )?));
        }
    }

    let mut actions = Vec::with_capacity(
        add_fields.len() + group_actions.len() + add_fragments.len() + add_data_files.len(),
    );
    actions.extend(add_fields);
    actions.extend(group_actions);
    actions.extend(add_fragments);
    actions.extend(add_data_files);
    if !restamped_fragments.is_empty() {
        actions.push(Action::RefreshRowVersionMetadata(
            RefreshRowVersionMetadata::try_new(restamped_fragments)?,
        ));
    }
    Ok(actions)
}

fn collect_new_fields(
    fields: &[Field],
    parent: Option<FieldRef>,
    old_field_ids: &HashSet<i32>,
    field_tokens: &mut HashMap<i32, u32>,
    actions: &mut Vec<Action>,
    next_token: &mut u32,
) {
    for field in fields {
        if old_field_ids.contains(&field.id) {
            // An existing field keeps its id; only newly introduced descendants
            // become AddField actions, parented to this committed field.
            if !field.children.is_empty() {
                collect_new_fields(
                    &field.children,
                    Some(FieldRef::Committed(field.id)),
                    old_field_ids,
                    field_tokens,
                    actions,
                    next_token,
                );
            }
            continue;
        }
        let token = *next_token;
        *next_token += 1;
        field_tokens.insert(field.id, token);
        let mut action = AddField::new(token, field.clone());
        if let Some(parent) = parent {
            action = action.with_parent(parent);
        }
        actions.push(Action::AddField(action));
        if !field.children.is_empty() {
            collect_new_fields(
                &field.children,
                Some(FieldRef::Local(token)),
                old_field_ids,
                field_tokens,
                actions,
                next_token,
            );
        }
    }
}

fn new_data_file_action(
    field_tokens: &HashMap<i32, u32>,
    old_field_ids: &HashSet<i32>,
    fragment: Ref,
    file: &DataFile,
) -> Result<AddDataFile> {
    if file.base_id.is_some_and(|base_id| base_id == 0) {
        return Err(Error::internal(format!(
            "data file '{}' carries base id 0; the dataset root is represented by no base id",
            file.path
        )));
    }
    let field_ids = file
        .fields
        .iter()
        .map(|field_id| {
            if let Some(token) = field_tokens.get(field_id) {
                Ok(FieldRef::Local(*token))
            } else if old_field_ids.contains(field_id) {
                // A new file may list a committed struct parent to place a new
                // child; leaf committed fields are rejected by apply.
                Ok(FieldRef::Committed(*field_id))
            } else {
                Err(Error::internal(format!(
                    "data file '{}' binds field id {field_id}, which is neither a committed \
                     field nor a field this operation mints",
                    file.path
                )))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let mut stripped = file.clone();
    stripped.fields = Arc::from([]);
    stripped.base_id = None;
    let base = file
        .base_id
        .map(|base_id| Ref::Committed(u64::from(base_id)));
    AddDataFile::try_new_unchecked(fragment, stripped, field_ids, base, true)
}

/// Compose one `add_columns` step from its action list.
pub(super) fn add_columns_operation(actions: Vec<Action>) -> lance_table::transaction::Operation {
    lance_table::transaction::Operation::CompositeOperation(CompositeOperation::new(vec![
        UserStep::new("add columns", actions),
    ]))
}
