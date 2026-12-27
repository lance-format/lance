// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: The Lance Authors

//! Explicit column-group regroup plans (3A: split, merge, rename, rebase).
//!
//! A regroup is a caller-stated plan: which existing groups take part
//! (`source_groups`), and how their fields are partitioned into result groups,
//! each optionally retaining a source group's id/key/base. Nothing is inferred
//! (no default retention, no width-based packing, no name derivation); every
//! validation runs before any data file is written, and the whole plan commits
//! as one atomic V2 composite.
//!
//! This module owns the public request types and the pure plan validation /
//! data-migration planning. [`super::optimize::regroup`] executes the plan
//! (repack without committing, then one composite of data and group actions).

use std::collections::{BTreeSet, HashMap, HashSet};

use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_table::format::column_manifest::{field_contains_blob, top_level_owner_map};
use lance_table::format::overlay::TOMBSTONE_FIELD_ID;
use lance_table::format::{
    ColumnGroupDefinition, IndexMetadata, MAX_COLUMN_GROUP_FILES_PER_FRAGMENT, Manifest,
};

/// One result group of an explicit regroup plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegroupGroup {
    /// The result group's top-level column names. Nested fields follow their
    /// top-level column. Together the result groups must partition exactly the
    /// fields of `source_groups`.
    pub columns: Vec<String>,
    /// `Some(source_group_id)` keeps that source group (same id); `None` mints
    /// a new group with a fresh id allocated by the commit.
    pub retain: Option<u32>,
    /// Result name: absent (with `version` absent) keeps a retained group's key
    /// and means anonymous for a new group; `Some("")`/`Some("")` anonymizes a
    /// retained group; a non-empty pair renames/names it. Setting only one of
    /// the two is rejected.
    pub name: Option<String>,
    /// Result version; see [`Self::name`].
    pub version: Option<String>,
    /// For a new group: `None` places it at the dataset root and `Some(id)`
    /// on a registered `is_dataset_root=false` base. For a retained group:
    /// `None` keeps its current base and `Some(id)` moves it.
    pub base_id: Option<u32>,
    /// Retained group only: move it back to the dataset root. Mutually
    /// exclusive with `base_id`.
    pub clear_base: bool,
}

impl RegroupGroup {
    /// A new result group holding `columns`, placed at the dataset root.
    pub fn new<I, S>(columns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            columns: columns.into_iter().map(Into::into).collect(),
            retain: None,
            name: None,
            version: None,
            base_id: None,
            clear_base: false,
        }
    }

    /// A result group that keeps `source_group_id` (its id and, unless
    /// overridden, its key and base).
    pub fn retain<I, S>(source_group_id: u32, columns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            retain: Some(source_group_id),
            ..Self::new(columns)
        }
    }

    /// Name the result group (both fields non-empty), or anonymize a retained
    /// group by passing empty strings.
    pub fn with_key(mut self, name: impl Into<String>, version: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self.version = Some(version.into());
        self
    }

    /// Place the result group on a registered `is_dataset_root=false` base.
    pub fn with_base(mut self, base_id: u32) -> Self {
        self.base_id = Some(base_id);
        self
    }

    /// Move a retained group back to the dataset root.
    pub fn clearing_base(mut self) -> Self {
        self.clear_base = true;
        self
    }
}

/// An explicit regroup/split/merge request for a grouped (B-layout) dataset.
///
/// See [`crate::Dataset::regroup_column_groups`] for the rules: result groups
/// must partition exactly the source groups' fields, every source group is
/// either retained by exactly one result group or dropped (its fields still
/// partitioned), and group-owned indices must keep their owner, members and
/// base.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegroupColumnGroupsRequest {
    /// Existing group ids taking part in the regroup. At least one, no
    /// duplicates, each must exist.
    pub source_groups: Vec<u32>,
    /// Result groups; their `columns` form an exact partition of the source
    /// groups' member fields.
    pub groups: Vec<RegroupGroup>,
}

impl RegroupColumnGroupsRequest {
    /// A request with no source groups or result groups; fill it in to plan a
    /// regroup.
    pub fn new() -> Self {
        Self {
            source_groups: Vec::new(),
            groups: Vec::new(),
        }
    }
}

impl Default for RegroupColumnGroupsRequest {
    fn default() -> Self {
        Self::new()
    }
}

/// One result group after validation.
#[derive(Debug, Clone)]
pub(super) struct PlannedResultGroup {
    pub(super) field_ids: Vec<i32>,
    pub(super) retain: Option<u32>,
    pub(super) name: String,
    pub(super) version: String,
    pub(super) base_id: Option<u32>,
}

/// One new data file a rewritten fragment needs.
#[derive(Debug, Clone)]
pub(super) struct RegroupRepackFile {
    /// Top-level field ids written together into this file.
    pub(super) columns: Vec<i32>,
    /// Registered base for the file (`None` = dataset root).
    pub(super) output_base_id: Option<u32>,
}

/// A fragment the plan rewrites into per-result-group files.
#[derive(Debug, Clone)]
pub(super) struct RegroupRewrite {
    pub(super) fragment_id: u64,
    /// Live field ids (as stored in the fragment's files) to tombstone before
    /// re-binding them to the new files.
    pub(super) tombstone_fields: Vec<i32>,
    /// New files to write, in result-group order.
    pub(super) files: Vec<RegroupRepackFile>,
}

/// A validated regroup plan, ready to execute.
#[derive(Debug, Clone)]
pub(super) struct RegroupPlan {
    pub(super) sources: Vec<ColumnGroupDefinition>,
    pub(super) results: Vec<PlannedResultGroup>,
    /// Source group ids this plan drops (their fields move into other result
    /// groups). Sorted by id.
    pub(super) drops: Vec<u32>,
    pub(super) rewrites: Vec<RegroupRewrite>,
    /// Whether any definition (members, key or base) changes.
    pub(super) changes_definitions: bool,
}

impl RegroupPlan {
    /// Whether the plan is the identity on the current layout and needs no
    /// data rewrite: nothing to commit.
    pub(super) fn is_noop(&self) -> bool {
        !self.changes_definitions && self.rewrites.is_empty()
    }

    /// The source definition for `group_id`.
    pub(super) fn source(&self, group_id: u32) -> Option<&ColumnGroupDefinition> {
        self.sources
            .iter()
            .find(|definition| definition.group_id == group_id)
    }
}

/// Human-readable label for a column group in errors.
fn describe_definition(definition: &ColumnGroupDefinition) -> String {
    if definition.is_anonymous() {
        format!("column group {} (anonymous)", definition.group_id)
    } else {
        format!(
            "column group {} (`{}` version `{}`)",
            definition.group_id, definition.name, definition.version
        )
    }
}

fn describe_result(index: usize) -> String {
    format!("result group {index}")
}

/// Resolve the final `(name, version)` of one result group.
fn resolve_result_key(
    group: &RegroupGroup,
    retained: Option<&ColumnGroupDefinition>,
    index: usize,
) -> Result<(String, String)> {
    let label = describe_result(index);
    let pair = match (&group.name, &group.version) {
        (None, None) => match retained {
            Some(definition) => return Ok((definition.name.clone(), definition.version.clone())),
            None => return Ok((String::new(), String::new())),
        },
        (Some(name), Some(version)) => (name.clone(), version.clone()),
        (Some(name), None) => {
            return Err(Error::invalid_input(format!(
                "{label} sets column-group name {name:?} without a version; a named group sets \
                 both a non-empty name and version, and an anonymous group leaves both empty"
            )));
        }
        (None, Some(version)) => {
            return Err(Error::invalid_input(format!(
                "{label} sets column-group version {version:?} without a name; a named group \
                 sets both a non-empty name and version, and an anonymous group leaves both empty"
            )));
        }
    };
    if pair.0.is_empty() != pair.1.is_empty() {
        return Err(Error::invalid_input(format!(
            "{label} sets column-group name {:?} and version {:?}; a named group sets both a \
             non-empty name and version, and an anonymous group leaves both empty",
            pair.0, pair.1
        )));
    }
    Ok(pair)
}

/// Validate a target base id: registered, and a data-only (`is_dataset_root =
/// false`) base rather than the dataset root.
fn validate_false_base(manifest: &Manifest, base_id: u32, label: &str) -> Result<()> {
    let Some(base) = manifest.base_paths.get(&base_id) else {
        return Err(Error::invalid_input(format!(
            "{label} names column-group base id {base_id}, which is not registered on this \
             dataset; register a data-only base or use the dataset root (omit the base)"
        )));
    };
    if base.is_dataset_root {
        return Err(Error::invalid_input(format!(
            "{label} names base {base_id} at '{}', which is a dataset-root-layout \
             (is_dataset_root=true) base; the column-group layout only allows the dataset root \
             or a registered is_dataset_root=false base as a group's data base. Migrate the \
             data to a false base, or keep the group at the root",
            base.path
        )));
    }
    Ok(())
}

/// Validate an explicit regroup request against the manifest, schema and live
/// indices, and plan the data rewrites it needs. Writes nothing.
pub(super) fn plan_regroup(
    manifest: &Manifest,
    schema: &Schema,
    indices: &[IndexMetadata],
    request: &RegroupColumnGroupsRequest,
) -> Result<RegroupPlan> {
    let all_definitions = manifest.effective_column_groups()?;

    // 1. Source groups: non-empty, unique, existing, members live and top-level.
    if request.source_groups.is_empty() {
        return Err(Error::invalid_input(
            "regroup needs at least one source group in source_groups".to_string(),
        ));
    }
    let mut sources: Vec<ColumnGroupDefinition> = Vec::with_capacity(request.source_groups.len());
    let mut source_by_id: HashMap<u32, usize> = HashMap::new();
    for &group_id in &request.source_groups {
        if source_by_id.contains_key(&group_id) {
            return Err(Error::invalid_input(format!(
                "source_groups lists column group {group_id} more than once"
            )));
        }
        let definition = all_definitions
            .iter()
            .find(|definition| definition.group_id == group_id)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "source_groups names column group {group_id}, which does not exist; list the \
                     current groups with Dataset::list_column_groups"
                ))
            })?;
        for field_id in &definition.field_ids {
            if !schema.fields.iter().any(|field| field.id == *field_id) {
                return Err(Error::invalid_input(format!(
                    "{} lists field {field_id}, which is not a top-level schema field; fix the \
                     group membership before regrouping",
                    describe_definition(definition)
                )));
            }
        }
        source_by_id.insert(group_id, sources.len());
        sources.push(definition.clone());
    }
    let source_fields: HashSet<i32> = sources
        .iter()
        .flat_map(|definition| definition.field_ids.iter().copied())
        .collect();
    let owners = top_level_owner_map(&schema.fields);

    // 2. Result groups: columns resolve to top-level source members and form an
    // exact partition, each source is retained at most once, and keys, bases
    // and membership rules hold.
    if request.groups.is_empty() {
        return Err(Error::invalid_input(
            "regroup needs at least one result group in groups; pass one group per resulting \
             column group"
                .to_string(),
        ));
    }
    let mut result_by_field: HashMap<i32, usize> = HashMap::new();
    let mut results: Vec<PlannedResultGroup> = Vec::with_capacity(request.groups.len());
    let mut retained_by: HashMap<u32, usize> = HashMap::new();
    let field_names: HashMap<i32, &str> = schema
        .fields
        .iter()
        .map(|field| (field.id, field.name.as_str()))
        .collect();
    for (index, group) in request.groups.iter().enumerate() {
        let label = describe_result(index);
        if group.columns.is_empty() {
            return Err(Error::invalid_input(format!(
                "{label} lists no columns; every result group must hold at least one field"
            )));
        }
        let mut seen_columns: HashSet<&str> = HashSet::with_capacity(group.columns.len());
        let mut field_ids = Vec::with_capacity(group.columns.len());
        for column in &group.columns {
            if !seen_columns.insert(column.as_str()) {
                return Err(Error::invalid_input(format!(
                    "{label} lists column `{column}` more than once"
                )));
            }
            let Some(field_id) = schema
                .fields
                .iter()
                .find(|field| field.name == *column)
                .map(|field| field.id)
            else {
                return Err(Error::invalid_input(format!(
                    "{label} names column `{column}`, which is not a top-level column of the \
                     dataset schema"
                )));
            };
            if !source_fields.contains(&field_id) {
                return Err(Error::invalid_input(format!(
                    "{label} names column `{column}`, which is not a member of any source group; \
                     a regroup can only repartition the fields of source_groups"
                )));
            }
            if result_by_field.insert(field_id, index).is_some() {
                return Err(Error::invalid_input(format!(
                    "column `{column}` appears in more than one result group; result groups must \
                     partition the source groups' fields, each field exactly once"
                )));
            }
            field_ids.push(field_id);
        }

        let retained_definition = match group.retain {
            Some(group_id) => {
                let Some(&source_index) = source_by_id.get(&group_id) else {
                    return Err(Error::invalid_input(format!(
                        "{label} retains column group {group_id}, which is not one of \
                         source_groups {:?}",
                        request.source_groups
                    )));
                };
                if let Some(other) = retained_by.insert(group_id, index) {
                    return Err(Error::invalid_input(format!(
                        "source column group {group_id} is retained by both result group {other} \
                         and result group {index}; a source group can be retained at most once \
                         (merge by retaining one source and dropping the other)"
                    )));
                }
                Some(&sources[source_index])
            }
            None => None,
        };

        // A retained group keeps its identity; it cannot hand all of its own
        // fields away and still claim to be that group.
        if let Some(definition) = retained_definition
            && !field_ids
                .iter()
                .any(|field_id| definition.field_ids.contains(field_id))
        {
            return Err(Error::invalid_input(format!(
                "{label} retains {} but keeps none of its fields; a retained group must keep at \
                 least one of its current members. Use retain=None for a fresh group and drop \
                 the source, or keep one of its fields",
                describe_definition(definition)
            )));
        }

        let (name, version) = resolve_result_key(group, retained_definition, index)?;

        // Base: retained groups keep their base unless told otherwise; new
        // groups default to the root. Merging fields from more than one source
        // requires an explicit base choice.
        let mut contributing_sources: HashSet<u32> = HashSet::new();
        for field_id in &field_ids {
            for definition in &sources {
                if definition.field_ids.contains(field_id) {
                    contributing_sources.insert(definition.group_id);
                    break;
                }
            }
        }
        let merged = contributing_sources.len() > 1;
        let target_base = match retained_definition {
            Some(definition) => {
                if group.clear_base {
                    if group.base_id.is_some() {
                        return Err(Error::invalid_input(format!(
                            "{label} sets both base_id={:?} and clear_base; set a base or clear \
                             it, not both",
                            group.base_id
                        )));
                    }
                    None
                } else if let Some(base_id) = group.base_id {
                    validate_false_base(manifest, base_id, &label)?;
                    Some(base_id)
                } else {
                    definition.base_id
                }
            }
            None => {
                if group.clear_base {
                    return Err(Error::invalid_input(format!(
                        "{label} sets clear_base without retain; only a retained group can clear \
                         its base. A new group at the root simply omits base_id"
                    )));
                }
                match group.base_id {
                    Some(base_id) => {
                        validate_false_base(manifest, base_id, &label)?;
                        Some(base_id)
                    }
                    None => None,
                }
            }
        };
        if merged {
            let explicit = match retained_definition {
                Some(_) => group.base_id.is_some() || group.clear_base,
                None => group.base_id.is_some(),
            };
            if !explicit {
                return Err(Error::invalid_input(format!(
                    "{label} merges fields from source groups {:?} but does not state a base; a \
                     multi-source result group must set base_id (or clear_base on a retained \
                     group) explicitly, never inherit a base implicitly",
                    {
                        let mut ids: Vec<u32> = contributing_sources.iter().copied().collect();
                        ids.sort_unstable();
                        ids
                    }
                )));
            }
        }
        // Blob fields stay at the dataset root.
        if let Some(base_id) = target_base {
            for field_id in &field_ids {
                if let Some(field) = schema.fields.iter().find(|field| field.id == *field_id)
                    && field_contains_blob(field)
                {
                    return Err(Error::invalid_input(format!(
                        "{label} places blob field `{}` (id {field_id}) on base {base_id}; blob \
                         sidecars and managed blobs stay at the dataset root, so a group with \
                         blob fields must use the root base (omit base_id)",
                        field.name
                    )));
                }
            }
        }
        results.push(PlannedResultGroup {
            field_ids,
            retain: group.retain,
            name,
            version,
            base_id: target_base,
        });
    }

    // 3. Exact partition: every source member is claimed once.
    if result_by_field.len() != source_fields.len() {
        let mut missing: Vec<String> = source_fields
            .iter()
            .filter(|field_id| !result_by_field.contains_key(field_id))
            .map(|field_id| {
                field_names
                    .get(field_id)
                    .map(|name| format!("`{name}`"))
                    .unwrap_or_else(|| format!("field {field_id}"))
            })
            .collect();
        missing.sort();
        return Err(Error::invalid_input(format!(
            "the result groups do not cover every field of source_groups {:?}; missing fields {}; \
             result groups must form an exact partition of the source fields",
            request.source_groups,
            missing.join(", ")
        )));
    }

    // 4. Final named keys are unique across untouched groups and result groups.
    let mut keys: HashMap<(String, String), String> = HashMap::new();
    for definition in &all_definitions {
        if source_by_id.contains_key(&definition.group_id) || definition.is_anonymous() {
            continue;
        }
        keys.insert(
            (definition.name.clone(), definition.version.clone()),
            describe_definition(definition),
        );
    }
    for (index, result) in results.iter().enumerate() {
        if result.name.is_empty() && result.version.is_empty() {
            continue;
        }
        let key = (result.name.clone(), result.version.clone());
        if let Some(existing) = keys.insert(key, describe_result(index)) {
            return Err(Error::invalid_input(format!(
                "{} would use column-group key `{}` version `{}`, which is already used by \
                 {existing}; each named group must keep a unique (name, version) pair",
                describe_result(index),
                result.name,
                result.version
            )));
        }
    }

    // 5. Result layout limit: one file per group per fragment plus the root
    // bucket for any ungrouped top-level field. An existing layout above the
    // limit may be brought back under it by a regroup.
    let final_covered: HashSet<i32> = results
        .iter()
        .flat_map(|result| result.field_ids.iter().copied())
        .chain(
            all_definitions
                .iter()
                .filter(|definition| !source_by_id.contains_key(&definition.group_id))
                .flat_map(|definition| definition.field_ids.iter().copied()),
        )
        .collect();
    let root_bucket = schema
        .fields
        .iter()
        .any(|field| !final_covered.contains(&field.id));
    let files_per_fragment = results.len() + usize::from(root_bucket);
    if files_per_fragment > MAX_COLUMN_GROUP_FILES_PER_FRAGMENT {
        let existing = all_definitions.len();
        let hint = if existing > MAX_COLUMN_GROUP_FILES_PER_FRAGMENT {
            format!(
                "the table already has {existing} column groups, above the limit of \
                 {MAX_COLUMN_GROUP_FILES_PER_FRAGMENT}; drop or merge enough groups in the same \
                 plan, or recreate the table with a wider width"
            )
        } else {
            "drop or merge groups in the same plan, or use a wider initial layout".to_string()
        };
        return Err(Error::invalid_input(format!(
            "regrouping would create {files_per_fragment} data files per fragment, one per column \
             group plus the root bucket, above the limit of \
             {MAX_COLUMN_GROUP_FILES_PER_FRAGMENT}; {hint}"
        )));
    }

    // 6. Index pre-check: group-owned indices keep their owner, dependency
    // fields and base. Root/global indices are not touched by a regroup.
    let result_index_by_field = result_by_field;
    for index in indices {
        let Some(owner_group) = index.column_group_id else {
            continue;
        };
        if !source_by_id.contains_key(&owner_group) {
            continue;
        }
        let Some(retained_index) = retained_by.get(&owner_group).copied() else {
            return Err(Error::invalid_input(format!(
                "column group {owner_group} owns index '{}' (uuid {}), but this plan drops the \
                 group; drop the index first (or retain the group in a result group) before \
                 regrouping. Regrouping never moves an index to a new owner implicitly",
                index.name, index.uuid
            )));
        };
        let retained = &results[retained_index];
        let dependencies = index.dependency_fields();
        if dependencies.is_empty() {
            return Err(Error::invalid_input(format!(
                "column group {owner_group} owns index '{}' (uuid {}), which declares no \
                 dependency fields; a regroup cannot verify which result group its data belongs \
                 to, so it refuses the plan. Drop the index first or retain the group unchanged",
                index.name, index.uuid
            )));
        }
        for field_id in dependencies.iter() {
            let Some(top) = owners.get(field_id).copied() else {
                return Err(Error::invalid_input(format!(
                    "column group {owner_group} owns index '{}' (uuid {}), which depends on field \
                     {field_id} outside the schema's top-level columns; refusing to regroup while \
                     the index dependency set cannot be resolved. Drop the index first",
                    index.name, index.uuid
                )));
            };
            let Some(&result_index) = result_index_by_field.get(&top) else {
                return Err(Error::invalid_input(format!(
                    "column group {owner_group} owns index '{}' (uuid {}), which depends on \
                     column `{}`; that column is not part of this plan's result groups. Include \
                     it in the retained group or drop the index first",
                    index.name,
                    index.uuid,
                    field_names.get(&top).copied().unwrap_or("?")
                )));
            };
            if result_index != retained_index {
                return Err(Error::invalid_input(format!(
                    "column group {owner_group} owns index '{}' (uuid {}), which depends on \
                     column `{}`; that column moves to {}, so the index would change owner or \
                     coverage. Drop the index first, or keep all of its dependency columns in \
                     the retained group",
                    index.name,
                    index.uuid,
                    field_names.get(&top).copied().unwrap_or("?"),
                    describe_result(result_index)
                )));
            }
        }
        let Some(source) = sources.get(source_by_id[&owner_group]) else {
            return Err(Error::internal(format!(
                "source column group {owner_group} disappeared while planning a regroup"
            )));
        };
        if retained.base_id != source.base_id {
            return Err(Error::invalid_input(format!(
                "column group {owner_group} owns index '{}' (uuid {}) and this plan changes its \
                 base from {:?} to {:?}; relocating group-owned indices is not part of an \
                 explicit regroup. Keep the group on its current base, or drop the index first",
                index.name, index.uuid, source.base_id, retained.base_id
            )));
        }
    }

    // 7. Data migration plan: rewrite every fragment whose source-group files
    // are not already one file per result group on the result group's base.
    // A fragment holding live fields of an unretained source is always
    // rewritten: dropping that group requires its fields to be tombstoned out
    // of the old files and re-bound to a result group in the same operation.
    let dropped_fields: HashSet<i32> = sources
        .iter()
        .filter(|definition| !retained_by.contains_key(&definition.group_id))
        .flat_map(|definition| definition.field_ids.iter().copied())
        .collect();
    let mut rewrites = Vec::new();
    for fragment in manifest.fragments.iter() {
        let mut tombstone_fields: BTreeSet<i32> = BTreeSet::new();
        let mut fragment_tops: BTreeSet<i32> = BTreeSet::new();
        let mut needs_rewrite = false;
        let mut carries_lineage = false;
        for file in &fragment.files {
            let mut file_tops: BTreeSet<i32> = BTreeSet::new();
            let mut has_source_field = false;
            let mut has_foreign_field = false;
            let mut file_carries_lineage = false;
            let mut has_dropped_source_field = false;
            for field_id in file.fields.iter() {
                if *field_id == TOMBSTONE_FIELD_ID {
                    continue;
                }
                if *field_id < 0 {
                    // Hidden row-lineage columns are not schema fields and are
                    // not part of a group; rewriting the file would need to
                    // carry them over, which an explicit regroup refuses.
                    file_carries_lineage = true;
                    continue;
                }
                let Some(top) = owners.get(field_id).copied() else {
                    return Err(Error::invalid_input(format!(
                        "fragment {} data file '{}' carries field id {field_id}, which is not a \
                         live schema field; the fragment layout is not a clean group layout, so \
                         an explicit regroup cannot rewrite it. Compact or rebuild the table \
                         first",
                        fragment.id, file.path
                    )));
                };
                if source_fields.contains(&top) {
                    has_source_field = true;
                    file_tops.insert(top);
                    if dropped_fields.contains(&top) {
                        has_dropped_source_field = true;
                    }
                } else {
                    has_foreign_field = true;
                }
            }
            if !has_source_field {
                continue;
            }
            if has_foreign_field {
                return Err(Error::invalid_input(format!(
                    "fragment {} data file '{}' mixes fields of source_groups with fields outside \
                     them; an explicit regroup only rewrites files that belong entirely to the \
                     source groups. Include the other groups in source_groups, or rewrite the \
                     mixed layout first",
                    fragment.id, file.path
                )));
            }
            if file_carries_lineage {
                carries_lineage = true;
            }
            if has_dropped_source_field {
                // The source group this field belongs to is dropped; its old
                // file must be tombstoned and re-bound to a result group.
                needs_rewrite = true;
            }
            tombstone_fields.extend(
                file.fields
                    .iter()
                    .copied()
                    .filter(|field_id| *field_id >= 0),
            );
            fragment_tops.extend(file_tops.iter().copied());

            // Already aligned: every live top-level field of this file belongs
            // to one result group and the file already lives on its base.
            let mut file_result: Option<usize> = None;
            for top in &file_tops {
                let Some(&result_index) = result_index_by_field.get(top) else {
                    return Err(Error::internal(format!(
                        "source field {top} of fragment {} has no result group",
                        fragment.id
                    )));
                };
                match file_result {
                    Some(previous) if previous != result_index => needs_rewrite = true,
                    _ => file_result = Some(result_index),
                }
            }
            if let Some(result_index) = file_result
                && file.base_id != results[result_index].base_id
            {
                needs_rewrite = true;
            }
        }
        if tombstone_fields.is_empty() || !needs_rewrite {
            continue;
        }
        if carries_lineage {
            return Err(Error::not_supported(format!(
                "regroup cannot rewrite fragment {} because one of its data files carries a \
                 spilled row-lineage column; rewriting the fragment without moving rows is not \
                 supported for spilled lineage. Compact the fragment first, or keep it on the \
                 root base",
                fragment.id
            )));
        }
        let mut files = Vec::new();
        for result in &results {
            let columns: Vec<i32> = result
                .field_ids
                .iter()
                .copied()
                .filter(|field_id| fragment_tops.contains(field_id))
                .collect();
            if columns.is_empty() {
                continue;
            }
            files.push(RegroupRepackFile {
                columns,
                output_base_id: result.base_id,
            });
        }
        if files.is_empty() {
            return Err(Error::internal(format!(
                "fragment {} needs a regroup rewrite but no result group covers its fields",
                fragment.id
            )));
        }
        rewrites.push(RegroupRewrite {
            fragment_id: fragment.id,
            tombstone_fields: tombstone_fields.into_iter().collect(),
            files,
        });
    }

    // 8. Identity check: every retained source keeps its member set, key and
    // base, every source is retained, and no data needs rewriting.
    let mut changes_definitions = results.len() != sources.len();
    if !changes_definitions {
        for result in &results {
            let Some(group_id) = result.retain else {
                changes_definitions = true;
                break;
            };
            let Some(source) = sources.get(source_by_id[&group_id]) else {
                changes_definitions = true;
                break;
            };
            let old: HashSet<i32> = source.field_ids.iter().copied().collect();
            let new: HashSet<i32> = result.field_ids.iter().copied().collect();
            if old != new
                || result.name != source.name
                || result.version != source.version
                || result.base_id != source.base_id
            {
                changes_definitions = true;
                break;
            }
        }
    }

    let drops: Vec<u32> = {
        let mut ids: Vec<u32> = sources
            .iter()
            .map(|definition| definition.group_id)
            .filter(|group_id| !retained_by.contains_key(group_id))
            .collect();
        ids.sort_unstable();
        ids
    };

    Ok(RegroupPlan {
        sources,
        results,
        drops,
        rewrites,
        changes_definitions,
    })
}
