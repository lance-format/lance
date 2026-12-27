// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Column-group planning for the explicit layouts of a grouped write.
//!
//! A grouped table is created in one atomic V2 composite: `AddBase` mints the
//! requested initial bases, `AddField` mints every schema field, `AddColumnGroup`
//! mints the initial definitions, and `AddFragment`/`AddDataFile` attach the
//! per-group files the writer already placed on each group's base. No group id,
//! field id, fragment id or base id is baked into the transaction: every one is
//! a local token that apply resolves against the landing version.
//!
//! A grouped overwrite uses the same plan: the explicit specs are the complete
//! new layout, `ResetTable` clears the old schema, fragments, group state and
//! indices while keeping config, base paths, clustering and the id high-water
//! marks, and the fresh fields, files and definitions are rebuilt under new
//! ids. Unlike a create, an overwrite never derives a layout from
//! `WriteParams::column_groups` and never registers new bases.
//!
//! The same plan drives the writer (which files to produce and on which base)
//! and the transaction builder (which actions to emit), so the persisted
//! definitions, group objects and data files agree by construction.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use humantime::format_duration;
use lance_core::datatypes::{Field, Schema};
use lance_core::{Error, Result};
use lance_table::format::column_manifest::{
    COLUMN_GROUPS_PACK_SIZE_KEY, default_column_group_pack_size, field_contains_blob,
};
use lance_table::format::{BasePath, DataFile, Fragment, MAX_COLUMN_GROUP_FILES_PER_FRAGMENT};
use lance_table::transaction::action::{
    Action, AddBase, AddColumnGroup, AddDataFile, AddField, AddFragment, AddFragmentParts,
    CompositeOperation, ConfigUpdate, FieldRef, Ref, ResetTable, UserStep,
};
use lance_table::transaction::{Operation, UpdateMap};

use super::params::{ColumnGroupMode, CreateColumnGroupSpec, WriteMode};
use crate::Table;
use crate::write::WriteParams;

/// One initial group planned for a create.
#[derive(Debug, Clone)]
pub(super) struct PlannedCreateGroup {
    /// Top-level column names owned by the group, in membership order.
    pub columns: Vec<String>,
    /// Business key; both empty for an anonymous group.
    pub name: String,
    pub version: String,
    /// Caller id (in `WriteParams::initial_bases`) of the group's data base;
    /// `None` for the dataset root.
    pub base_id: Option<u32>,
}

/// The complete initial layout planned for a create.
#[derive(Debug, Clone)]
pub(super) struct CreateGroupPlan {
    pub groups: Vec<PlannedCreateGroup>,
    /// Pack size to persist as `lance.column_groups.pack_size`; `None` when the
    /// request only names explicit specs.
    pub pack_size: Option<usize>,
}

/// Whether this write creates a grouped (B-layout) dataset.
///
/// `Disabled` with no explicit specs keeps the legacy un-grouped `Overwrite`
/// create; every other create mode commits one V2 composite.
pub fn is_v2_create(params: &WriteParams) -> bool {
    matches!(params.mode, WriteMode::Create)
        && (!matches!(params.column_groups, ColumnGroupMode::Disabled)
            || !params.column_group_specs.is_empty())
}

/// Whether this write overwrites an existing grouped (B-layout) dataset with
/// an explicit group layout.
///
/// The write entry rejects an overwrite of a grouped table without specs (the
/// old groups and indices are cleared, so the new layout must be stated) and
/// rejects specs on a plain (L0) table. This predicate is only true for the
/// supported combination: an existing B-layout table and a non-empty spec list.
pub fn is_v2_overwrite(params: &WriteParams, dataset: Option<&Table>) -> bool {
    matches!(params.mode, WriteMode::Overwrite)
        && dataset.is_some_and(|table| table.manifest.has_column_groups())
        && !params.column_group_specs.is_empty()
}

/// Top-level fields that may live inside a column group.
///
/// Blob files carry sidecars and spilled row lineage must stay in the root, so
/// neither can share (or own) a group file.
pub fn is_groupable_top_level(field: &Field) -> bool {
    !field_contains_blob(field) && lance_core::row_lineage_field_id(&field.name) != Some(field.id)
}

/// Fields the writer stores in a data file but never in the manifest schema.
fn is_hidden_row_lineage(field: &Field) -> bool {
    lance_core::row_lineage_field_id(&field.name) == Some(field.id)
}

/// Plan and validate the initial groups of a create.
///
/// Returns `None` when the write is not a grouped create (including non-create
/// modes without specs). Callers must validate `column_group_specs` for the
/// non-create modes before relying on the `None`.
pub(super) fn plan_create_groups(
    params: &WriteParams,
    schema: &Schema,
) -> Result<Option<CreateGroupPlan>> {
    if !is_v2_create(params) {
        if !params.column_group_specs.is_empty() {
            return Err(Error::invalid_input(
                "column_group_specs are only supported when creating a dataset or when \
                 overwriting a column-group dataset (WriteMode::Create or a grouped \
                 WriteMode::Overwrite)",
            ));
        }
        return Ok(None);
    }

    let plan = if !params.column_group_specs.is_empty() {
        let initial_bases: &[BasePath] = params.initial_bases.as_deref().unwrap_or(&[]);
        let groups = plan_spec_groups(
            &params.column_group_specs,
            schema,
            &SpecBaseScope::InitialBases(initial_bases),
        )?;
        let pack_size = explicit_spec_pack_size(params, schema)?;
        CreateGroupPlan { groups, pack_size }
    } else {
        plan_mode_groups(params, schema)?
    };
    check_file_budget(schema, &plan)?;
    Ok(Some(plan))
}

/// Plan and validate the explicit group layout of a grouped overwrite.
///
/// The spec list is the whole new layout: it must be non-empty and cover every
/// groupable top-level column exactly once. The storage split no longer packs
/// uncovered columns into groups, so an uncovered groupable column is rejected
/// here rather than silently left ungrouped at the root (blob and row-lineage
/// columns stay ungrouped and are not named by a spec). Every spec base must
/// already be registered as a data-only base on the dataset: an overwrite
/// preserves `base_paths` and cannot register new bases.
/// `WriteParams::column_groups` does not apply to overwrite.
pub(super) fn plan_overwrite_groups(
    params: &WriteParams,
    schema: &Schema,
    registered_bases: &HashMap<u32, BasePath>,
) -> Result<CreateGroupPlan> {
    if !matches!(params.mode, WriteMode::Overwrite) {
        return Err(Error::internal(
            "planning a grouped overwrite for a write that is not in Overwrite mode",
        ));
    }
    if params.initial_bases.is_some() {
        return Err(Error::invalid_input(
            "cannot register new bases while overwriting an existing column-group dataset; \
             place groups on the dataset root or a registered is_dataset_root=false base_path",
        ));
    }
    if params.column_group_specs.is_empty() {
        return Err(Error::invalid_input(
            "overwriting a column-group dataset requires explicit WriteParams.column_group_specs; \
             groups are never cleared or re-created implicitly. Pass one spec per group (the \
             column_groups mode does not apply to overwrite)",
        ));
    }
    let groups = plan_spec_groups(
        &params.column_group_specs,
        schema,
        &SpecBaseScope::RegisteredBases(registered_bases),
    )?;
    let plan = CreateGroupPlan {
        groups,
        pack_size: None,
    };
    check_file_budget(schema, &plan)?;
    Ok(plan)
}

/// Where an explicit spec's `base_id` is resolved.
enum SpecBaseScope<'a> {
    /// A create: the id must appear in `WriteParams::initial_bases`, which
    /// `AddBase` mints in list order.
    InitialBases(&'a [BasePath]),
    /// A grouped overwrite: the id must already be registered on the dataset.
    RegisteredBases(&'a HashMap<u32, BasePath>),
}

impl SpecBaseScope<'_> {
    fn resolve(&self, base_id: u32) -> Option<&BasePath> {
        match self {
            Self::InitialBases(bases) => bases.iter().find(|base| base.id == base_id),
            Self::RegisteredBases(bases) => bases.get(&base_id),
        }
    }
}

/// The pack size a create persists when it combines explicit specs with
/// `Auto`/`Fixed` routing. An explicit-spec-only create keeps no routing
/// configuration; an overwrite never persists a pack size.
fn explicit_spec_pack_size(params: &WriteParams, schema: &Schema) -> Result<Option<usize>> {
    match params.column_groups {
        ColumnGroupMode::Disabled => Ok(None),
        ColumnGroupMode::Auto => Ok(Some(default_column_group_pack_size(schema))),
        ColumnGroupMode::Fixed(pack_size) => {
            if pack_size == 0 {
                return Err(Error::invalid_input(
                    "column group pack size must be positive",
                ));
            }
            Ok(Some(pack_size))
        }
    }
}

fn plan_mode_groups(params: &WriteParams, schema: &Schema) -> Result<CreateGroupPlan> {
    let pack_size = match params.column_groups {
        ColumnGroupMode::Disabled => {
            return Err(Error::internal(
                "planning create-time groups without explicit specs requires a group mode",
            ));
        }
        ColumnGroupMode::Auto => default_column_group_pack_size(schema),
        ColumnGroupMode::Fixed(pack_size) => {
            if pack_size == 0 {
                return Err(Error::invalid_input(
                    "column group pack size must be positive",
                ));
            }
            pack_size
        }
    };
    let columns: Vec<String> = schema
        .fields
        .iter()
        .filter(|field| is_groupable_top_level(field))
        .map(|field| field.name.clone())
        .collect();
    if columns.is_empty() {
        return Err(Error::invalid_input(
            "cannot create column groups: the schema has no groupable top-level columns \
             (blob and row-lineage columns stay ungrouped at the dataset root)",
        ));
    }
    let groups = columns
        .chunks(pack_size)
        .map(|chunk| PlannedCreateGroup {
            columns: chunk.to_vec(),
            name: String::new(),
            version: String::new(),
            base_id: None,
        })
        .collect();
    Ok(CreateGroupPlan {
        groups,
        pack_size: Some(pack_size),
    })
}

fn plan_spec_groups(
    specs: &[CreateColumnGroupSpec],
    schema: &Schema,
    bases: &SpecBaseScope<'_>,
) -> Result<Vec<PlannedCreateGroup>> {
    let top_fields: HashMap<&str, &Field> = schema
        .fields
        .iter()
        .filter(|field| !is_hidden_row_lineage(field))
        .map(|field| (field.name.as_str(), field))
        .collect();
    let groupable: Vec<&str> = schema
        .fields
        .iter()
        .filter(|field| is_groupable_top_level(field))
        .map(|field| field.name.as_str())
        .collect();

    let mut covered: HashSet<&str> = HashSet::with_capacity(groupable.len());
    let mut keys: HashSet<(&str, &str)> = HashSet::with_capacity(specs.len());
    let mut groups = Vec::with_capacity(specs.len());
    for spec in specs {
        let name = spec.name.as_deref().unwrap_or_default();
        let version = spec.version.as_deref().unwrap_or_default();
        if name.is_empty() != version.is_empty() {
            return Err(Error::invalid_input(format!(
                "column group spec {:?} must give both name and version, or neither for an \
                 anonymous group",
                (spec.name.as_deref(), spec.version.as_deref())
            )));
        }
        if spec.columns.is_empty() {
            return Err(Error::invalid_input(format!(
                "column group spec {:?} must list at least one top-level column",
                (name, version)
            )));
        }
        let base_id = match spec.base_id {
            None => None,
            Some(base_id) => {
                if base_id == 0 {
                    return Err(Error::invalid_input(match bases {
                        SpecBaseScope::InitialBases(_) => {
                            "column group spec base_id must name an explicit non-zero base id in \
                             initial_bases"
                        }
                        SpecBaseScope::RegisteredBases(_) => {
                            "column group spec base_id must name a registered non-zero base id; \
                             base id 0 is reserved for the dataset's primary storage"
                        }
                    }));
                }
                let base = bases.resolve(base_id).ok_or_else(|| {
                    Error::invalid_input(match bases {
                        SpecBaseScope::InitialBases(initial_bases) => format!(
                            "column group spec {:?} names base id {base_id}, which is not in \
                             initial_bases ({:?})",
                            (name, version),
                            initial_bases.iter().map(|base| base.id).collect::<Vec<_>>()
                        ),
                        SpecBaseScope::RegisteredBases(registered_bases) => {
                            let mut ids: Vec<u32> = registered_bases.keys().copied().collect();
                            ids.sort_unstable();
                            format!(
                                "column group spec {:?} names base id {base_id}, which is not a \
                                 registered base_path of this dataset ({ids:?}); a grouped \
                                 overwrite cannot register new bases, so place the group on the \
                                 dataset root or an existing is_dataset_root=false base",
                                (name, version)
                            )
                        }
                    })
                })?;
                if base.is_dataset_root {
                    return Err(Error::invalid_input(format!(
                        "column group spec {:?} names base {base_id} ('{}') with \
                         is_dataset_root=true; group data must live at the dataset root or on a \
                         data-only (is_dataset_root=false) base",
                        (name, version),
                        base.path
                    )));
                }
                Some(base_id)
            }
        };
        for column in &spec.columns {
            let Some(field) = top_fields.get(column.as_str()) else {
                return Err(Error::invalid_input(format!(
                    "column group spec {:?} names column '{column}', which is not a top-level \
                     column of this schema; nested columns follow their top-level parent",
                    (name, version)
                )));
            };
            if !is_groupable_top_level(field) {
                return Err(Error::invalid_input(format!(
                    "column '{column}' is a blob or row-lineage column and must stay ungrouped \
                     at the dataset root; it cannot be a column group member"
                )));
            }
            let column = column.as_str();
            if !covered.insert(column) {
                return Err(Error::invalid_input(format!(
                    "column '{column}' is listed in more than one column group"
                )));
            }
        }
        // A named key must be unique across the request; anonymous groups carry
        // no key, so several may exist.
        if !name.is_empty() && !keys.insert((name, version)) {
            return Err(Error::invalid_input(format!(
                "column group '{name}' version '{version}' is listed more than once"
            )));
        }
        groups.push(PlannedCreateGroup {
            columns: spec.columns.clone(),
            name: name.to_string(),
            version: version.to_string(),
            base_id,
        });
    }

    let missing: Vec<&str> = groupable
        .iter()
        .copied()
        .filter(|column| !covered.contains(column))
        .collect();
    if !missing.is_empty() {
        return Err(Error::invalid_input(format!(
            "column_group_specs must cover every groupable top-level column exactly once; \
             uncovered columns: {missing:?}"
        )));
    }

    Ok(groups)
}

/// Every group writes its own file and ungrouped fields add a root file; the
/// writer refuses layouts past this limit.
fn check_file_budget(schema: &Schema, plan: &CreateGroupPlan) -> Result<()> {
    let grouped: HashSet<&str> = plan
        .groups
        .iter()
        .flat_map(|group| group.columns.iter().map(String::as_str))
        .collect();
    let root_bucket = usize::from(
        schema
            .fields
            .iter()
            .filter(|field| !is_hidden_row_lineage(field))
            .any(|field| !grouped.contains(field.name.as_str())),
    );
    let files_per_fragment = plan.groups.len() + root_bucket;
    if files_per_fragment > MAX_COLUMN_GROUP_FILES_PER_FRAGMENT {
        return Err(Error::invalid_input(format!(
            "column group layout needs {files_per_fragment} files per fragment, which exceeds \
             the limit of {MAX_COLUMN_GROUP_FILES_PER_FRAGMENT}; use a wider pack size"
        )));
    }
    Ok(())
}

/// The top-level member field ids of each planned group, in plan order.
pub(super) fn plan_group_field_ids(
    schema: &Schema,
    plan: &CreateGroupPlan,
) -> Result<Vec<Vec<i32>>> {
    plan.groups
        .iter()
        .map(|group| {
            group
                .columns
                .iter()
                .map(|column| {
                    schema.field(column).map(|field| field.id).ok_or_else(|| {
                        Error::internal(format!(
                            "planned column group column '{column}' is missing from the \
                                 write schema"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect()
}

/// The caller base id each planned group writes to, aligned with the planned
/// groups (`None` = dataset root).
pub(super) fn plan_group_base_ids(plan: &CreateGroupPlan) -> Vec<Option<u32>> {
    plan.groups.iter().map(|group| group.base_id).collect()
}

/// Build the ordered action list of one create composite.
///
/// `fragments` are the writer's output (per-group files already placed on each
/// group's base). `initial_bases` are the ids the writer used, in the order
/// `AddBase` mints them: the first base gets id 1, and so on. Every reference
/// is a local token so apply re-allocates ids on the landing version.
pub(super) fn build_create_actions(
    schema: &Schema,
    fragments: &[Fragment],
    plan: &CreateGroupPlan,
    params: &WriteParams,
) -> Result<Vec<Action>> {
    let initial_bases: &[BasePath] = params.initial_bases.as_deref().unwrap_or(&[]);
    let mut actions: Vec<Action> = Vec::new();

    // Mint every requested base. `AddBase` ignores the caller's id and allocates
    // from the base high-water mark (starting at 1), so the token is the base's
    // position in `initial_bases`.
    let mut base_tokens: HashMap<u32, u32> = HashMap::with_capacity(initial_bases.len());
    for (index, base) in initial_bases.iter().enumerate() {
        if base.id == 0 {
            return Err(Error::internal(
                "an initial base reached the create transaction without an assigned id",
            ));
        }
        let token = u32::try_from(index)
            .map_err(|_| Error::invalid_input("too many initial bases for one create"))?;
        if base_tokens.insert(base.id, token).is_some() {
            return Err(Error::invalid_input(format!(
                "base id {} appears more than once in initial_bases",
                base.id
            )));
        }
        actions.push(Action::AddBase(AddBase::new(token, base.clone())));
    }

    // Mint every schema field, parent before child. Hidden row-lineage columns
    // are not manifest fields; a create cannot carry them.
    let field_tokens = push_fields(&mut actions, schema)?;

    // Persist the same create-time configuration the legacy create recorded:
    // the routing pack size (when requested) and auto-cleanup settings.
    let mut config_entries: Vec<(String, String)> = Vec::new();
    if let Some(pack_size) = plan.pack_size {
        config_entries.push((
            COLUMN_GROUPS_PACK_SIZE_KEY.to_string(),
            pack_size.to_string(),
        ));
    }
    if let Some(auto_cleanup) = params.auto_cleanup.as_ref() {
        config_entries.push((
            String::from("lance.auto_cleanup.interval"),
            auto_cleanup.interval.to_string(),
        ));
        let duration = auto_cleanup
            .older_than
            .to_std()
            .map_err(|e| Error::invalid_input_source(e.into()))?;
        config_entries.push((
            String::from("lance.auto_cleanup.older_than"),
            format_duration(duration).to_string(),
        ));
    }
    push_config_update(&mut actions, config_entries, &schema.metadata);

    // Mint the initial definitions. A group base is a local token to the base
    // minted above; anonymous root groups carry no base.
    push_group_actions(&mut actions, schema, plan, &field_tokens, |base_id| {
        base_tokens
            .get(&base_id)
            .copied()
            .map(Ref::Local)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "column group names base id {base_id}, which is not one of the \
                     initial_bases being created"
                ))
            })
    })?;

    // Attach the written fragments and their per-group files.
    push_fragment_actions(&mut actions, fragments, &field_tokens, |base_id, file| {
        base_tokens
            .get(&base_id)
            .copied()
            .map(Ref::Local)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "data file '{}' is on base id {base_id}, which is not one of the \
                     initial_bases being created",
                    file.path
                ))
            })
    })?;

    Ok(actions)
}

/// Build the ordered action list of one grouped overwrite composite.
///
/// The order matches the B layout contract: `ResetTable` empties the schema,
/// fragments and indices while keeping the table config, table metadata, base
/// paths, clustering and the id high-water marks; the fresh fields, data files
/// and definitions then rebuild the table under new ids. `ResetTable` never
/// rewinds the group high-water mark, so the `AddColumnGroup`s cannot reuse an
/// old group id. Spec bases are already registered on the dataset, so they are
/// committed base references (an overwrite never registers new bases).
pub(super) fn build_overwrite_actions(
    schema: &Schema,
    fragments: &[Fragment],
    plan: &CreateGroupPlan,
) -> Result<Vec<Action>> {
    let mut actions: Vec<Action> = Vec::new();
    actions.push(Action::ResetTable(ResetTable));

    let field_tokens = push_fields(&mut actions, schema)?;
    // `ResetTable` clears the schema metadata and `AddField` does not carry it:
    // restore the written schema's map wholesale through the same action a
    // create uses. Table config is kept by the reset, so only schema metadata
    // is written here.
    push_config_update(&mut actions, Vec::new(), &schema.metadata);

    push_fragment_actions(&mut actions, fragments, &field_tokens, |base_id, _file| {
        Ok(Ref::Committed(u64::from(base_id)))
    })?;
    push_group_actions(&mut actions, schema, plan, &field_tokens, |base_id| {
        Ok(Ref::Committed(u64::from(base_id)))
    })?;
    Ok(actions)
}

/// Mint every schema field, parent before child, as `AddField` actions.
fn push_fields(actions: &mut Vec<Action>, schema: &Schema) -> Result<HashMap<i32, u32>> {
    let mut field_tokens: HashMap<i32, u32> = HashMap::new();
    let mut next_field_token = 0u32;
    collect_fields(
        &schema.fields,
        None,
        &mut field_tokens,
        actions,
        &mut next_field_token,
    )?;
    Ok(field_tokens)
}

/// Restore schema metadata and/or update table config through one
/// `ConfigUpdate`. `AddField` does not carry either, and `ResetTable` clears
/// the schema metadata, so both create and overwrite route them through here.
fn push_config_update(
    actions: &mut Vec<Action>,
    config_entries: Vec<(String, String)>,
    schema_metadata: &HashMap<String, String>,
) {
    if config_entries.is_empty() && schema_metadata.is_empty() {
        return;
    }
    let mut update = ConfigUpdate::default();
    if !config_entries.is_empty() {
        update = update.with_config(UpdateMap {
            update_entries: config_entries
                .into_iter()
                .map(|(key, value)| (key, Some(value)).into())
                .collect(),
            replace: false,
        });
    }
    if !schema_metadata.is_empty() {
        update = update.with_schema_metadata(UpdateMap {
            update_entries: schema_metadata
                .iter()
                .map(|(key, value)| (key.clone(), Some(value.clone())).into())
                .collect(),
            replace: true,
        });
    }
    actions.push(Action::ConfigUpdate(update));
}

/// Attach the written fragments and their per-group data files.
///
/// `base_ref` maps a data file's caller base id to the reference form the
/// composite uses: a local `AddBase` token for a create, or a committed base id
/// for an overwrite of an existing dataset.
fn push_fragment_actions(
    actions: &mut Vec<Action>,
    fragments: &[Fragment],
    field_tokens: &HashMap<i32, u32>,
    base_ref: impl Fn(u32, &DataFile) -> Result<Ref>,
) -> Result<()> {
    for (index, fragment) in fragments.iter().enumerate() {
        if fragment.deletion_file.is_some() || !fragment.overlays.is_empty() {
            return Err(Error::internal(format!(
                "a grouped write produced fragment {} with deletions or overlays",
                fragment.id
            )));
        }
        let fragment_ref = Ref::Local(
            u32::try_from(index)
                .map_err(|_| Error::invalid_input("too many fragments for one write"))?,
        );
        actions.push(Action::AddFragment(AddFragment::new_unchecked(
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
        for file in &fragment.files {
            actions.push(Action::AddDataFile(data_file_action(
                field_tokens,
                &fragment_ref,
                file,
                &base_ref,
            )?));
        }
    }
    Ok(())
}

/// Mint the planned definitions as `AddColumnGroup` actions.
///
/// `base_ref` maps a group's caller base id to a local `AddBase` token (create)
/// or a committed base id (grouped overwrite); `None` keeps the group at the
/// dataset root.
fn push_group_actions(
    actions: &mut Vec<Action>,
    schema: &Schema,
    plan: &CreateGroupPlan,
    field_tokens: &HashMap<i32, u32>,
    base_ref: impl Fn(u32) -> Result<Ref>,
) -> Result<()> {
    for (index, group) in plan.groups.iter().enumerate() {
        let mut field_refs = Vec::with_capacity(group.columns.len());
        for column in &group.columns {
            let field = schema.field(column).ok_or_else(|| {
                Error::internal(format!(
                    "planned column group column '{column}' is missing from the write schema"
                ))
            })?;
            let token = field_tokens.get(&field.id).copied().ok_or_else(|| {
                Error::internal(format!(
                    "planned column group column '{column}' has no local field token"
                ))
            })?;
            field_refs.push(FieldRef::Local(token));
        }
        let base = group.base_id.map(&base_ref).transpose()?;
        let token = u32::try_from(index)
            .map_err(|_| Error::invalid_input("too many column groups for one write"))?;
        actions.push(Action::AddColumnGroup(AddColumnGroup::try_new(
            token,
            group.name.clone(),
            group.version.clone(),
            field_refs,
            base,
        )?));
    }
    Ok(())
}

fn collect_fields(
    fields: &[Field],
    parent: Option<FieldRef>,
    tokens: &mut HashMap<i32, u32>,
    actions: &mut Vec<Action>,
    next_token: &mut u32,
) -> Result<()> {
    for field in fields {
        if is_hidden_row_lineage(field) {
            return Err(Error::not_supported(
                "writing a grouped dataset with hidden row-lineage columns is not supported",
            ));
        }
        let token = *next_token;
        *next_token = next_token
            .checked_add(1)
            .ok_or_else(|| Error::invalid_input("too many fields for one write"))?;
        tokens.insert(field.id, token);
        let mut action = AddField::new(token, field.clone());
        if let Some(parent) = parent {
            action = action.with_parent(parent);
        }
        actions.push(Action::AddField(action));
        collect_fields(
            &field.children,
            Some(FieldRef::Local(token)),
            tokens,
            actions,
            next_token,
        )?;
    }
    Ok(())
}

fn data_file_action(
    field_tokens: &HashMap<i32, u32>,
    fragment: &Ref,
    file: &DataFile,
    base_ref: &impl Fn(u32, &DataFile) -> Result<Ref>,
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
            field_tokens
                .get(field_id)
                .copied()
                .map(FieldRef::Local)
                .ok_or_else(|| {
                    Error::internal(format!(
                        "data file '{}' binds field id {field_id}, which this write does not mint",
                        file.path
                    ))
                })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut stripped = file.clone();
    stripped.fields = Arc::from([]);
    stripped.base_id = None;
    let base = file
        .base_id
        .map(|base_id| base_ref(base_id, file))
        .transpose()?;
    AddDataFile::try_new_unchecked(*fragment, stripped, field_ids, base, true)
}

/// Compose one create step from its action list.
pub(super) fn create_operation(actions: Vec<Action>) -> Operation {
    Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
        "create dataset with column groups",
        actions,
    )]))
}

/// Compose one grouped-overwrite step from its action list.
pub(super) fn overwrite_operation(actions: Vec<Action>) -> Operation {
    Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
        "overwrite dataset with column groups",
        actions,
    )]))
}
