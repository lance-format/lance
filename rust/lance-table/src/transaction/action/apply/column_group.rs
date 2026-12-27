// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Column-group working state for the V2 group actions: id allocation and
//! resolution, plus the member, key, and base/placement checks that
//! `AddColumnGroup`, `UpdateColumnGroup`, and `DropColumnGroup` share.
//!
//! Definitions are applied here and finalised by `WorkingManifest::finish`;
//! group objects are still written at publish, not by apply.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use lance_core::is_system_column;

use super::super::{FieldRef, Ref};
use super::{ApplyError, ApplyResult, TOMBSTONED_FIELD, WorkingManifest};
use crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
use crate::format::column_group::{
    validate_column_group_high_water, validate_column_group_high_water_not_decreased,
    validate_definitions, validate_definitions_against_schema, validate_definitions_and_refs,
};
use crate::format::column_manifest::{
    field_contains_blob, top_level_owner_map, validate_no_column_group_placement_policy,
};
use crate::format::{ColumnGroupDefinition, ColumnManifestRef, IndexMetadata, Manifest};

/// A live data file that carries at least one member field of a candidate
/// column group, as the synchronous placement checks see it.
#[derive(Debug, Clone)]
struct GroupFilePlacement {
    path: String,
    base_id: Option<u32>,
    /// Every live top-level schema field in the file belongs to the group.
    owned: bool,
    /// The file carries a hidden row-lineage column (a reserved negative id).
    carries_lineage: bool,
}

/// Check that a group's `(name, version)` pair is either anonymous (both
/// empty) or named (both non-empty).
pub(in crate::transaction::action) fn validate_group_name_version(
    name: &str,
    version: &str,
    action: &str,
) -> ApplyResult<()> {
    if name.is_empty() != version.is_empty() {
        return Err(ApplyError::rejected(format!(
            "{action} sets column-group name {name:?} and version {version:?}; a named group \
             sets both a non-empty name and version, and an anonymous group leaves both empty"
        )));
    }
    Ok(())
}

pub(in crate::transaction::action) fn describe_base(base_id: Option<u32>) -> String {
    match base_id {
        Some(id) => format!("base {id}"),
        None => "the dataset root".to_string(),
    }
}

impl WorkingManifest {
    /// Whether the working table is in the column-group layout.
    ///
    /// True when the landing manifest already carries group state (definitions,
    /// refs, the high-water mark or the paired layout flag) or when a group
    /// action in this operation put it there. An empty LB still counts: dropping
    /// every group leaves the high-water mark and sticky layout flag behind.
    pub(in crate::transaction::action) fn is_column_group_layout(&self) -> bool {
        self.current_manifest.has_column_groups()
            || !self.column_groups.is_empty()
            || self.group_high_water.is_some()
            || !self.new_group_ids.is_empty()
            || !self.removed_group_ids.is_empty()
    }

    /// Look up a live working definition by its group id.
    pub(in crate::transaction::action) fn group_by_id(
        &self,
        group_id: u32,
    ) -> Option<&ColumnGroupDefinition> {
        self.column_groups
            .iter()
            .find(|definition| definition.group_id == group_id)
    }

    /// Whether this operation minted `group_id` (rather than inheriting it).
    pub(in crate::transaction::action) fn group_is_new(&self, group_id: u32) -> bool {
        self.new_group_ids.contains(&group_id)
    }

    /// The group that owns `field_id` in the working definitions, if any.
    pub(in crate::transaction::action) fn field_group_id(&self, field_id: i32) -> Option<u32> {
        self.column_groups.iter().find_map(|definition| {
            definition
                .field_ids
                .contains(&field_id)
                .then_some(definition.group_id)
        })
    }

    /// The group that already uses the non-empty `(name, version)` key.
    pub(in crate::transaction::action) fn group_key_owner(
        &self,
        name: &str,
        version: &str,
    ) -> Option<u32> {
        if name.is_empty() && version.is_empty() {
            return None;
        }
        self.column_groups
            .iter()
            .find(|definition| definition.name == name && definition.version == version)
            .map(|definition| definition.group_id)
    }

    /// Reject a key that another live group already holds; `except` is the
    /// group being updated, which may keep its own key.
    pub(in crate::transaction::action) fn check_group_key_free(
        &self,
        name: &str,
        version: &str,
        except: Option<u32>,
    ) -> ApplyResult<()> {
        if let Some(owner) = self.group_key_owner(name, version)
            && Some(owner) != except
        {
            return Err(ApplyError::rejected(format!(
                "column group key `{name}` version `{version}` is already used by column group \
                 {owner}; each named group must be unique"
            )));
        }
        Ok(())
    }

    /// Mint the next stable group id for the local token `token`.
    ///
    /// `None` starts at 0 (the first allocation); `Some(mark)` continues at
    /// `mark + 1`. `u32::MAX` is refused rather than wrapped or reused, and a
    /// token may only be minted once per operation.
    pub(in crate::transaction::action) fn mint_group(&mut self, token: u32) -> ApplyResult<u32> {
        if self.group_tokens.contains_key(&token) {
            return Err(super::duplicate_token_err("column group", token));
        }
        let id = match self.group_high_water {
            None => 0,
            Some(mark) => mark
                .checked_add(1)
                .ok_or_else(|| super::exhausted_err("column group id", u32::MAX))?,
        };
        self.group_high_water = Some(id);
        Arc::make_mut(&mut self.group_tokens).insert(token, id);
        Ok(id)
    }

    /// Resolve a column-group reference against the working state.
    ///
    /// A `Committed` id must have been visible at the read version (at or
    /// below the group high-water mark, where `Some(0)` is a real group and
    /// `None` means no id had been handed out) and must still be live. A
    /// `Local` token must have been minted by an earlier AddColumnGroup in this
    /// operation and its group must not have been dropped since.
    pub(in crate::transaction::action) fn resolve_group(&self, reference: Ref) -> ApplyResult<u32> {
        match reference {
            Ref::Committed(id) => {
                let mark = self.read_marks.group;
                if mark.is_none_or(|mark| id > u64::from(mark)) {
                    return Err(super::beyond_read_mark_err(
                        "column group",
                        id,
                        super::display_mark(mark.map(u64::from)),
                    ));
                }
                let id = u32::try_from(id).map_err(|_| {
                    ApplyError::rejected(format!(
                        "column group id {id} in an action is outside the u32 id range"
                    ))
                })?;
                if !self.read_marks.group_ids.contains(&id) {
                    return Err(ApplyError::rejected(format!(
                        "column group id {id} in an action names no column group of the read \
                         version; a committed group reference must name a group the writer saw \
                         (a group minted later, or restored from another version, is not one)"
                    )));
                }
                if self.group_by_id(id).is_none() {
                    return Err(ApplyError::rejected(format!(
                        "column group id {id} in an action names no column group of the dataset; \
                         it may have been dropped since the operation read it"
                    )));
                }
                Ok(id)
            }
            Ref::Local(token) => {
                let id = self
                    .group_tokens
                    .get(&token)
                    .copied()
                    .ok_or_else(|| super::unbound_token_err("column group", token))?;
                if self.group_by_id(id).is_none() {
                    return Err(ApplyError::rejected(format!(
                        "an action references local column group token {token}, which was minted \
                         for column group {id}, but that group was dropped earlier in this \
                         operation"
                    )));
                }
                Ok(id)
            }
        }
    }

    /// Resolve a base reference for a group action and enforce the B base
    /// policy: a group's data base is the dataset root (omitted) or a
    /// registered `is_dataset_root=false` base. A dataset-root-layout
    /// (`is_dataset_root=true`) extra base is refused with a migration hint.
    pub(in crate::transaction::action) fn resolve_group_base(
        &self,
        reference: Ref,
        action: &str,
    ) -> ApplyResult<u32> {
        let id = self.resolve_base(reference)?;
        let base = self.bases().find(|base| base.id == id).ok_or_else(|| {
            ApplyError::Internal(lance_core::Error::internal(format!(
                "resolved base id {id} is not registered in the working state"
            )))
        })?;
        if base.is_dataset_root {
            return Err(ApplyError::rejected(format!(
                "{action} names base {id} at '{}', which is a dataset-root-layout \
                 (is_dataset_root=true) base; the column-group layout only allows the dataset \
                 root (omit base) or a registered is_dataset_root=false base as a group's data \
                 base. Migrate the data to a false base, or keep the table in the legacy layout.",
                base.path
            )));
        }
        Ok(id)
    }

    /// Resolve member field references (Committed schema fields or Local
    /// fields minted earlier in this operation), rejecting reserved ids and
    /// duplicates. Existence in the schema is checked separately so a remove
    /// list may name a field dropped earlier in the same operation.
    pub(in crate::transaction::action) fn resolve_group_fields(
        &self,
        references: &[FieldRef],
        action: &str,
    ) -> ApplyResult<Vec<i32>> {
        let mut seen = HashSet::with_capacity(references.len());
        let mut resolved = Vec::with_capacity(references.len());
        for reference in references {
            let id = self.resolve_schema_field(*reference, action)?;
            if !seen.insert(id) {
                return Err(ApplyError::rejected(format!(
                    "{action} lists field {id} more than once"
                )));
            }
            resolved.push(id);
        }
        Ok(resolved)
    }

    /// Check that every field in `fields` is a live top-level, non-system
    /// schema field. (A dropped or nested field is refused.)
    pub(in crate::transaction::action) fn check_group_members_exist(
        &self,
        fields: &[i32],
        action: &str,
    ) -> ApplyResult<()> {
        for field_id in fields {
            let Some(field) = self
                .schema
                .fields
                .iter()
                .find(|field| field.id == *field_id)
            else {
                return Err(ApplyError::rejected(format!(
                    "{action} names field {field_id}, which is not a top-level schema field of \
                     the table"
                )));
            };
            if is_system_column(&field.name) {
                return Err(ApplyError::rejected(format!(
                    "{action} names field '{}' (id {field_id}), which is a system column; system \
                     columns cannot belong to a column group",
                    field.name
                )));
            }
        }
        Ok(())
    }

    /// Check that every field in `fields` belongs to no live group.
    pub(in crate::transaction::action) fn check_members_ungrouped(
        &self,
        fields: &[i32],
        action: &str,
    ) -> ApplyResult<()> {
        for field_id in fields {
            if let Some(group_id) = self.field_group_id(*field_id) {
                return Err(ApplyError::rejected(format!(
                    "{action} names field {field_id}, which already belongs to column group \
                     {group_id}; a field belongs to at most one column group"
                )));
            }
        }
        Ok(())
    }

    /// The index segments in the working index list that are owned by
    /// `group_id`.
    pub(in crate::transaction::action) fn indices_owned_by_group(
        &self,
        group_id: u32,
    ) -> impl Iterator<Item = &IndexMetadata> {
        self.indices
            .iter()
            .filter(move |index| index.column_group_id == Some(group_id))
    }

    /// Whether any index segment in the working index list is owned by
    /// `group_id`.
    pub(in crate::transaction::action) fn group_has_owned_index(&self, group_id: u32) -> bool {
        self.indices_owned_by_group(group_id).next().is_some()
    }

    /// The live data files that carry any field of a candidate group, by path.
    ///
    /// Used by `DropColumnGroup` to refuse a group that still has data files.
    pub(in crate::transaction::action) fn group_data_file_paths(
        &self,
        field_ids: &[i32],
    ) -> ApplyResult<Vec<String>> {
        let group: HashSet<i32> = field_ids.iter().copied().collect();
        Ok(self
            .live_group_file_placements(&group)?
            .into_iter()
            .map(|placement| placement.path)
            .collect())
    }

    /// Check that a group's member fields may live at `base_id`:
    ///
    /// * blob columns (and their nested children) and spilled row-lineage data
    ///   stay at the dataset root, so a group on a false base may not carry
    ///   them;
    /// * every data file made up only of the group's members must already be on
    ///   `base_id` (a base change is only valid when the same operation moved
    ///   the group's data, e.g. Q4's tombstone + add-data-file pair);
    /// * a data file mixing the group's members with other fields (a cross-group
    ///   file) is only tolerated on the root layout, never for a false-base
    ///   group.
    pub(in crate::transaction::action) fn check_group_placement(
        &self,
        field_ids: &[i32],
        base_id: Option<u32>,
        action: &str,
    ) -> ApplyResult<()> {
        let group: HashSet<i32> = field_ids.iter().copied().collect();
        if let Some(target) = base_id {
            for field_id in field_ids {
                let Some(field) = self
                    .schema
                    .fields
                    .iter()
                    .find(|field| field.id == *field_id)
                else {
                    continue;
                };
                if field_contains_blob(field) {
                    return Err(ApplyError::rejected(format!(
                        "{action} places column group containing blob field '{}' (id {field_id}) \
                         on base {target}; blob v2 sidecars and managed blobs stay at the dataset \
                         root, so a group with blob fields must use the root base (omit base)",
                        field.name
                    )));
                }
            }
        }
        let placements = self.live_group_file_placements(&group)?;
        for placement in &placements {
            match base_id {
                Some(target) => {
                    if placement.carries_lineage {
                        return Err(ApplyError::rejected(format!(
                            "{action} places column group on base {target}, but data file '{}' \
                             carries a spilled row-lineage column; row-lineage data stays at the \
                             dataset root, so a group with lineage data must use the root base \
                             (omit base)",
                            placement.path
                        )));
                    }
                    if !placement.owned {
                        return Err(ApplyError::rejected(format!(
                            "{action} places column group on base {target}, but data file '{}' \
                             mixes the group's fields with fields of other groups; a false-base \
                             group cannot keep a cross-group file (rewrite or regroup the data \
                             into per-group files first)",
                            placement.path
                        )));
                    }
                    if placement.base_id != Some(target) {
                        return Err(ApplyError::rejected(format!(
                            "{action} places column group on base {target}, but its data file \
                             '{}' is on {}; rebind or move the group's data files to the target \
                             base in the same operation (for example TombstoneFieldData followed \
                             by AddDataFile on the target base), or keep the group on the base \
                             holding its data",
                            placement.path,
                            describe_base(placement.base_id)
                        )));
                    }
                }
                None => {
                    if placement.base_id.is_some() {
                        return Err(ApplyError::rejected(format!(
                            "{action} gives the column group the dataset root as its data base, \
                             but its data file '{}' is on {}; move the data to the root or set \
                             the group's base to the base holding it",
                            placement.path,
                            describe_base(placement.base_id)
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    fn live_group_file_placements(
        &self,
        group: &HashSet<i32>,
    ) -> ApplyResult<Vec<GroupFilePlacement>> {
        let fragments = self.live_fragments().map_err(ApplyError::rejection)?;
        let owners = top_level_owner_map(&self.schema.fields);
        let mut placements = Vec::new();
        for fragment in &fragments {
            for file in &fragment.files {
                let mut file_owners: HashSet<i32> = HashSet::new();
                let mut carries_lineage = false;
                for field in file.fields.iter() {
                    if *field == TOMBSTONED_FIELD {
                        continue;
                    }
                    if *field < 0 {
                        // Hidden row lineage columns are not schema fields.
                        carries_lineage = true;
                        continue;
                    }
                    if let Some(owner) = owners.get(field) {
                        file_owners.insert(*owner);
                    }
                }
                if file_owners.is_empty() || !file_owners.iter().any(|owner| group.contains(owner))
                {
                    continue;
                }
                let owned = file_owners.iter().all(|owner| group.contains(owner));
                placements.push(GroupFilePlacement {
                    path: file.path.clone(),
                    base_id: file.base_id,
                    owned,
                    carries_lineage,
                });
            }
        }
        Ok(placements)
    }

    /// Append a newly minted definition to the working list.
    pub(in crate::transaction::action) fn push_group(&mut self, definition: ColumnGroupDefinition) {
        Arc::make_mut(&mut self.new_group_ids).insert(definition.group_id);
        Arc::make_mut(&mut self.column_groups).push(definition);
    }

    /// Replace the working definition with the same group id.
    pub(in crate::transaction::action) fn replace_group(
        &mut self,
        definition: ColumnGroupDefinition,
    ) -> ApplyResult<()> {
        let Some(position) = self
            .column_groups
            .iter()
            .position(|existing| existing.group_id == definition.group_id)
        else {
            return Err(ApplyError::Internal(lance_core::Error::internal(format!(
                "column group {} is not in the working definitions",
                definition.group_id
            ))));
        };
        Arc::make_mut(&mut self.column_groups)[position] = definition;
        Ok(())
    }

    /// Remove a live definition and record that this operation dropped it.
    pub(in crate::transaction::action) fn remove_group(
        &mut self,
        group_id: u32,
    ) -> ApplyResult<()> {
        let Some(position) = self
            .column_groups
            .iter()
            .position(|existing| existing.group_id == group_id)
        else {
            return Err(ApplyError::Internal(lance_core::Error::internal(format!(
                "column group {group_id} is not in the working definitions"
            ))));
        };
        Arc::make_mut(&mut self.column_groups).remove(position);
        Arc::make_mut(&mut self.removed_group_ids).insert(group_id);
        Ok(())
    }

    /// The high-water mark the next manifest must publish: the maximum of the
    /// inherited mark, any id this operation minted, and the live definitions.
    /// Never decreases.
    pub(in crate::transaction::action) fn finished_group_high_water(
        &self,
        inherited: Option<u32>,
    ) -> Option<u32> {
        self.group_high_water
            .into_iter()
            .chain(inherited)
            .chain(
                self.column_groups
                    .iter()
                    .map(|definition| definition.group_id),
            )
            .max()
    }
}

/// Finalise the column-group state of a manifest produced by an action set.
///
/// The working definitions are authoritative; publish writes the group objects
/// and fills in the ref paths. Refs inherited from the landing manifest are kept
/// for groups that still exist (so publish can reuse unchanged objects and read
/// previous group indices), and newly minted groups get empty placeholder refs
/// for publish to fill in. The high-water mark never decreases, and a group
/// placed on a base must name a registered `is_dataset_root=false` base.
pub(in crate::transaction::action) fn finalize_manifest_column_groups(
    manifest: &mut Manifest,
    definitions: Vec<ColumnGroupDefinition>,
    high_water: Option<u32>,
    inherited_high_water: Option<u32>,
) -> ApplyResult<()> {
    let inherited_refs: HashMap<u32, &ColumnManifestRef> = manifest
        .column_manifests
        .iter()
        .map(|reference| (reference.group_id, reference))
        .collect();
    let mut refs = Vec::with_capacity(definitions.len());
    for definition in &definitions {
        let reference = match inherited_refs.get(&definition.group_id) {
            Some(reference) => (*reference).clone(),
            None => ColumnManifestRef {
                group_id: definition.group_id,
                manifest_path: String::new(),
                manifest_size: None,
                has_indices: None,
            },
        };
        refs.push(reference);
    }

    validate_definitions(&definitions).map_err(ApplyError::rejection)?;
    validate_definitions_against_schema(&manifest.schema, &definitions)
        .map_err(ApplyError::rejection)?;
    let schema_fields: HashMap<i32, &lance_core::datatypes::Field> = manifest
        .schema
        .fields
        .iter()
        .map(|field| (field.id, field))
        .collect();
    for definition in &definitions {
        let Some(base_id) = definition.base_id else {
            continue;
        };
        let Some(base) = manifest.base_paths.get(&base_id) else {
            return Err(ApplyError::rejected(format!(
                "column group {} names base {base_id}, which is not registered in base_paths",
                definition.group_id
            )));
        };
        if base.is_dataset_root {
            return Err(ApplyError::rejected(format!(
                "column group {} uses base {base_id} at '{}', a dataset-root-layout \
                 (is_dataset_root=true) base; the column-group layout only allows the dataset \
                 root or a registered is_dataset_root=false base as a group's data base",
                definition.group_id, base.path
            )));
        }
        // A group on a false base must not hold blob fields, including a blob
        // added as a nested child of an existing member. Checking here makes a
        // metadata-only AddField/AlterField fail at apply instead of surviving
        // until publish validation.
        for field_id in &definition.field_ids {
            if let Some(field) = schema_fields.get(field_id).copied()
                && field_contains_blob(field)
            {
                return Err(ApplyError::rejected(format!(
                    "column group {} places blob field '{}' on {}; blob fields and their \
                     sidecars must stay at the dataset root",
                    definition.group_id,
                    field.name,
                    describe_base(Some(base_id)),
                )));
            }
        }
    }
    validate_definitions_and_refs(&definitions, &refs).map_err(ApplyError::rejection)?;
    validate_column_group_high_water(high_water, &definitions, &refs)
        .map_err(ApplyError::rejection)?;
    validate_column_group_high_water_not_decreased(inherited_high_water, high_water)
        .map_err(ApplyError::rejection)?;

    let is_b_layout = !definitions.is_empty()
        || high_water.is_some()
        || !refs.is_empty()
        || (manifest.reader_feature_flags | manifest.writer_feature_flags)
            & FLAG_COLUMN_GROUP_LAYOUT
            != 0;
    // The B layout has one placement authority (the definitions). Switching a
    // table that still carries the #12148 placement policy would leave two
    // authorities that can disagree, so the first group action on such a
    // manifest is refused until the policy is migrated and removed.
    if is_b_layout {
        validate_no_column_group_placement_policy(&manifest.table_metadata)
            .map_err(ApplyError::rejection)?;
    }
    validate_group_file_placement(manifest, &definitions, is_b_layout)?;
    manifest.column_groups = definitions;
    manifest.column_manifests = refs;
    manifest.max_column_group_id = high_water;
    if is_b_layout {
        // The layout flag is paired and sticky: a first group action on an L0
        // manifest activates it, and later versions keep it even if every
        // group is dropped (the high-water mark remains).
        manifest.reader_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
    }
    Ok(())
}

/// Check that every live data file's fields sit on the base their group (or,
/// for an ungrouped field, the dataset root) requires.
///
/// This is the finish-side form of I5/I6 for action-built manifests: group
/// data lives on the group's base, ungrouped fields' data only at the root, and
/// a cross-group file is tolerated only at the root when every group it carries
/// also lives at the root. Files holding only hidden row-lineage columns carry
/// no schema field and are ignored (lineage files stay at the root).
fn validate_group_file_placement(
    manifest: &Manifest,
    definitions: &[ColumnGroupDefinition],
    is_b_layout: bool,
) -> ApplyResult<()> {
    // A plain (L0) table may put data files on extra bases without any group;
    // the group placement rules apply only once the table is in the B layout.
    if !is_b_layout {
        return Ok(());
    }
    let owners = top_level_owner_map(&manifest.schema.fields);
    let field_group: HashMap<i32, u32> = definitions
        .iter()
        .flat_map(|definition| {
            definition
                .field_ids
                .iter()
                .map(move |field_id| (*field_id, definition.group_id))
        })
        .collect();
    let base_by_group: HashMap<u32, Option<u32>> = definitions
        .iter()
        .map(|definition| (definition.group_id, definition.base_id))
        .collect();
    for fragment in manifest.fragments.iter() {
        for file in &fragment.files {
            let mut file_groups: HashSet<u32> = HashSet::new();
            for field in file.fields.iter() {
                if *field == TOMBSTONED_FIELD || *field < 0 {
                    continue;
                }
                let Some(owner) = owners.get(field) else {
                    continue;
                };
                match field_group.get(owner) {
                    Some(group_id) => {
                        let group_base = base_by_group.get(group_id).copied().flatten();
                        if file.base_id != group_base {
                            return Err(ApplyError::rejected(format!(
                                "data file '{}' is on {} but carries field {owner} of column \
                                 group {group_id}, whose data base is {}; group data files must \
                                 live on their group's base",
                                file.path,
                                describe_base(file.base_id),
                                describe_base(group_base),
                            )));
                        }
                        file_groups.insert(*group_id);
                    }
                    None => {
                        if file.base_id.is_some() {
                            return Err(ApplyError::rejected(format!(
                                "data file '{}' carries ungrouped field {owner}, but is on {}; \
                                 ungrouped fields' data files must stay at the dataset root (or \
                                 the field must belong to a group on that base)",
                                file.path,
                                describe_base(file.base_id),
                            )));
                        }
                    }
                }
            }
            if file_groups.len() > 1 && file.base_id.is_some() {
                return Err(ApplyError::rejected(format!(
                    "data file '{}' on {} carries fields from {} column groups; a false base \
                     may not hold a cross-group file (rewrite or regroup it into per-group \
                     files first)",
                    file.path,
                    describe_base(file.base_id),
                    file_groups.len(),
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::BasePath;
    use crate::transaction::test_support::sample_manifest;
    use arrow_schema::{DataType, Field as ArrowField, Fields};
    use lance_arrow::BLOB_META_KEY;
    use lance_core::datatypes::Field;

    /// A group on a false base cannot acquire a nested blob member through a
    /// later schema-only action; the finish check rejects it before publish.
    #[test]
    fn nested_blob_member_on_a_false_base_is_rejected_at_apply() {
        let mut manifest = sample_manifest();
        let mut struct_field = Field::try_from(ArrowField::new(
            "s",
            DataType::Struct(Fields::from(vec![ArrowField::new(
                "blob",
                DataType::LargeBinary,
                true,
            )])),
            true,
        ))
        .unwrap();
        struct_field.id = 0;
        for (index, child) in struct_field.children.iter_mut().enumerate() {
            child.id = index as i32 + 1;
            child
                .metadata
                .insert(BLOB_META_KEY.to_string(), "true".to_string());
        }
        manifest.schema.fields = vec![struct_field];
        manifest
            .base_paths
            .insert(1, BasePath::new(1, "s3://bucket/group".into(), None, false));
        let mut definition = ColumnGroupDefinition::anonymous(0, vec![0]);
        definition.base_id = Some(1);
        let error = finalize_manifest_column_groups(&mut manifest, vec![definition], Some(0), None)
            .expect_err("a blob field in a false-base group must be rejected");
        let message = format!("{error:?}");
        assert!(message.contains("blob field"), "{message}");

        // A root group may still hold the field (the blob stays at the root).
        let mut root_definition = ColumnGroupDefinition::anonymous(0, vec![0]);
        root_definition.base_id = None;
        finalize_manifest_column_groups(&mut manifest, vec![root_definition], Some(0), None)
            .expect("a root group may hold a nested blob member");
    }
}
