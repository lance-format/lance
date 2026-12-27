// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Pre-commit validation of an operation against the manifest it applies to.
//!
//! These checks reject transactions that could not produce a coherent manifest —
//! a fragment list that disagrees with the schema, a merge that silently dropped
//! or rewrote data files — before any manifest is written.

use crate::format::{Fragment, Manifest, validate_packed_struct_drop};
use crate::io::deletion::relative_deletion_file_path;
use crate::transaction::action::Action;
use crate::transaction::{Operation, UpdateMode, UpdatedFragmentOffsets};
use lance_arrow::{ARROW_EXT_NAME_KEY, BLOB_META_KEY};
use lance_core::datatypes::{Field, Schema};
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use std::collections::{HashMap, HashSet};

type DataFileIdentity = (Option<u32>, String);

/// Resolve an Arrow-derived operation against the dataset it was read from.
///
/// Overwrite assigns new IDs to every field, except that a new table keeps the
/// IDs its fields carry. Merge matches fields by name and type, not positional
/// Arrow IDs.
/// Fragments of an Overwrite may also have been staged as appends, which use the
/// table's own field IDs; those are matched to the new schema by name.
/// Project may use explicit IDs for renames; its conversion must leave missing
/// IDs unassigned. New file mappings follow the resolved schema; retained files
/// are unchanged. Call this at the conversion boundary, before committing the
/// resulting Lance operation. Commit-time allocation still handles retries.
///
/// ```no_run
/// # use lance_table::{format::Manifest, transaction::{Operation, resolve_arrow_field_ids}};
/// # fn convert(manifest: &Manifest, operation: &mut Operation) -> lance_core::Result<()> {
/// resolve_arrow_field_ids(Some(manifest), operation)?;
/// # Ok(())
/// # }
/// ```
pub fn resolve_arrow_field_ids(
    manifest: Option<&Manifest>,
    operation: &mut Operation,
) -> Result<()> {
    if let Some(manifest) = manifest
        && let Operation::Overwrite {
            schema, fragments, ..
        } = operation
    {
        resolve_append_staged_field_ids(&manifest.schema, schema, fragments)?;
    }

    if manifest.is_some_and(|manifest| !manifest.uses_non_reusable_field_ids()) {
        match operation {
            Operation::Overwrite { schema, .. }
            | Operation::Project { schema, .. }
            | Operation::Merge { schema, .. }
            | Operation::MergeDelta { schema, .. } => {
                schema.try_set_field_id(None)?;
                schema.validate()?;
                schema.verify_primary_key()?;
            }
            _ => {}
        }
        return Ok(());
    }

    match operation {
        Operation::Overwrite {
            schema, fragments, ..
        } => {
            let Some(manifest) = manifest else {
                schema.try_assign_new_table_field_ids()?;
                return schema.verify_primary_key();
            };
            let field_id_remap = canonicalize_schema(Some(manifest), schema, None, true)?;
            resolve_fragment_field_ids(fragments, &field_id_remap, &HashSet::new(), schema)?;
        }
        Operation::Project { schema, .. } => {
            let Some(manifest) = manifest else {
                return Ok(());
            };
            canonicalize_raw_project_schema(manifest, schema)?;
        }
        Operation::Merge {
            schema, fragments, ..
        }
        | Operation::MergeDelta {
            schema, fragments, ..
        } => {
            let Some(manifest) = manifest else {
                return Ok(());
            };
            let retained_files = manifest
                .fragments
                .iter()
                .flat_map(|fragment| fragment.referenced_lance_files())
                .map(|file| (file.base_id, file.path.clone()))
                .collect();
            let field_id_remap =
                canonicalize_schema(Some(manifest), schema, Some(&manifest.schema), true)?;
            resolve_fragment_field_ids(fragments, &field_id_remap, &retained_files, schema)?;
        }
        _ => {}
    }
    Ok(())
}

/// Assign IDs and update new file mappings before committing a Lance operation.
///
/// `manifest` is the latest version. Overwrite assigns new IDs to every field.
/// For Merge, `read_schema` identifies existing fields when the transaction was
/// prepared; `None` uses the manifest's schema. New fields are allocated above
/// the latest high-water mark, without binding their provisional IDs to fields introduced
/// by a concurrent commit. Arrow inputs must first use [`resolve_arrow_field_ids`].
///
/// ```no_run
/// # use lance_table::{format::Manifest, transaction::{Operation, canonicalize_non_reusable_field_ids}};
/// # fn commit(read: &Manifest, latest: &Manifest, operation: &mut Operation) -> lance_core::Result<()> {
/// canonicalize_non_reusable_field_ids(Some(latest), operation, Some(&read.schema))?;
/// # Ok(())
/// # }
/// ```
pub fn canonicalize_non_reusable_field_ids(
    manifest: Option<&Manifest>,
    operation: &mut Operation,
    read_schema: Option<&Schema>,
) -> Result<()> {
    if manifest.is_some_and(|manifest| !manifest.uses_non_reusable_field_ids()) {
        return Ok(());
    }
    match operation {
        Operation::Overwrite {
            schema, fragments, ..
        } => {
            let remap = canonicalize_schema(manifest, schema, None, false)?;
            resolve_fragment_field_ids(fragments, &remap, &HashSet::new(), schema)?;
        }
        Operation::Merge {
            schema, fragments, ..
        }
        | Operation::MergeDelta {
            schema, fragments, ..
        } => {
            if let Some(manifest) = manifest {
                let retained_files = manifest
                    .fragments
                    .iter()
                    .flat_map(|fragment| fragment.referenced_lance_files())
                    .map(|file| (file.base_id, file.path.clone()))
                    .collect();
                canonicalize_merge_replacements(
                    manifest,
                    schema,
                    fragments,
                    &retained_files,
                    read_schema.unwrap_or(&manifest.schema),
                )?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn canonicalize_merge_replacements(
    manifest: &Manifest,
    schema: &mut Schema,
    fragments: &mut [Fragment],
    retained_files: &HashSet<DataFileIdentity>,
    read_schema: &Schema,
) -> Result<()> {
    let mut replaced_field_ids = HashSet::new();
    for fragment in fragments.iter() {
        let retained_field_ids = fragment
            .referenced_lance_files()
            .filter(|file| retained_files.contains(&(file.base_id, file.path.clone())))
            .flat_map(|file| file.fields.iter().copied())
            .collect::<HashSet<_>>();
        replaced_field_ids.extend(
            fragment
                .referenced_lance_files()
                .filter(|file| !retained_files.contains(&(file.base_id, file.path.clone())))
                .flat_map(|file| file.fields.iter().copied())
                .filter(|field_id| retained_field_ids.contains(field_id)),
        );
    }
    let original = schema.clone();
    for field in &mut schema.fields {
        clear_replaced_and_new_field_ids(field, read_schema, &replaced_field_ids);
    }
    schema.try_set_field_id(Some(manifest.max_field_id()))?;
    schema.validate()?;
    schema.verify_primary_key()?;

    let field_id_remap = original
        .fields_pre_order()
        .zip(schema.fields_pre_order())
        .filter(|(original, _)| original.id >= 0)
        .map(|(original, canonical)| (original.id, canonical.id))
        .collect();
    remap_fragment_field_ids(fragments, &field_id_remap, retained_files);
    Ok(())
}

fn clear_replaced_and_new_field_ids(
    field: &mut Field,
    base_schema: &Schema,
    replaced_field_ids: &HashSet<i32>,
) {
    if base_schema.field_by_id(field.id).is_none() || replaced_field_ids.contains(&field.id) {
        clear_field_ids(field);
        return;
    }
    for child in &mut field.children {
        clear_replaced_and_new_field_ids(child, base_schema, replaced_field_ids);
    }
}

fn canonicalize_raw_project_schema(manifest: &Manifest, schema: &mut Schema) -> Result<()> {
    let mut unmatched_fields = Vec::new();
    for field in &mut schema.fields {
        if !canonicalize_field(field, -1, &manifest.schema, None, Some(&manifest.schema)) {
            unmatched_fields.push(field.name.clone());
        }
    }
    if !unmatched_fields.is_empty() {
        return Err(Error::invalid_input(format!(
            "Raw Arrow Project fields [{}] do not match existing field identities; Project cannot allocate new identities because it writes no data",
            unmatched_fields.join(", ")
        )));
    }
    schema.validate()?;
    schema.verify_primary_key()?;
    Ok(())
}

/// Renumber overwrite fragments that carry the table's field IDs.
///
/// Fragments written in append mode, the default for staged writes, use the IDs
/// `table_schema` gives their columns. An Arrow `schema` has no IDs and is
/// numbered by position, so committing those fragments unchanged reads a column
/// from another column's data, or as null, whenever the two numberings differ.
///
/// Writers store fields in schema order, so a numbering explains a fragment only
/// if it knows every ID in the fragment's files and puts them in that order. A
/// fragment is rejected if both numberings explain it but disagree, or if it mixes
/// the table's IDs with IDs that the new schema does not have.
fn resolve_append_staged_field_ids(
    table_schema: &Schema,
    schema: &Schema,
    fragments: &mut [Fragment],
) -> Result<()> {
    let mut positional = schema.clone();
    positional.try_set_field_id(None)?;
    let mut by_position = schema.clone();
    by_position.try_reassign_field_ids(None)?;
    if !positional
        .fields_pre_order()
        .map(|field| field.id)
        .eq(by_position.fields_pre_order().map(|field| field.id))
    {
        // The caller supplied field IDs, so they are not positional.
        return Ok(());
    }

    let mut table_to_positional = HashMap::new();
    for field in &positional.fields {
        let table_field = table_schema
            .fields
            .iter()
            .find(|table_field| table_field.name == field.name);
        if let Some(table_field) = table_field {
            match_field_ids_by_name(table_field, field, &mut table_to_positional);
        }
    }
    let positional_ids = positional
        .fields_pre_order()
        .map(|field| (field.id, field.id))
        .collect::<HashMap<_, _>>();

    let explains = |fragment: &Fragment, ids: &HashMap<i32, i32>| {
        fragment.referenced_lance_files().all(|file| {
            // Positional IDs ascend in schema order.
            let mut previous = -1;
            file.fields.iter().filter(|id| **id >= 0).all(|id| {
                ids.get(id)
                    .is_some_and(|&position| std::mem::replace(&mut previous, position) < position)
            })
        })
    };

    for fragment in fragments {
        let field_ids = fragment
            .referenced_lance_files()
            .flat_map(|file| file.fields.iter().copied())
            .filter(|id| *id >= 0)
            .collect::<HashSet<_>>();
        let changes_ids = field_ids.iter().any(|id| {
            table_to_positional
                .get(id)
                .is_some_and(|position| position != id)
        });
        if !changes_ids {
            continue;
        }

        let from_table = explains(fragment, &table_to_positional);
        if from_table && explains(fragment, &positional_ids) {
            return Err(Error::invalid_input(format!(
                "Fragment {} has ambiguous field IDs: it omits columns of the overwrite schema, \
                 and its files can be read as using either the table's IDs or the new schema's. \
                 Pass a LanceSchema with explicit field IDs",
                fragment.id
            )));
        }
        if !from_table {
            if field_ids.iter().all(|id| positional_ids.contains_key(id)) {
                continue;
            }
            return Err(Error::invalid_input(format!(
                "Fragment {} uses the table's field IDs together with IDs that are not in the \
                 overwrite schema, so its columns cannot be matched to an Arrow schema. \
                 Pass a LanceSchema with explicit field IDs",
                fragment.id
            )));
        }
        check_renumbered_files_readable(fragment, table_schema, &positional, &table_to_positional)?;
        remap_fragment_field_ids(
            std::slice::from_mut(fragment),
            &table_to_positional,
            &HashSet::new(),
        );
    }
    Ok(())
}

/// Reject renumbering a fragment whose files would not read back under the new IDs.
///
/// A file keeps the layout it was written with, so each renumbered field must
/// decode the same way under the new schema, for example both packed or both
/// not. A legacy file locates columns in its page table by their offset from
/// the smallest field ID, so its IDs can only move together.
fn check_renumbered_files_readable(
    fragment: &Fragment,
    table_schema: &Schema,
    schema: &Schema,
    table_to_positional: &HashMap<i32, i32>,
) -> Result<()> {
    let reject = |reason: String| {
        Err(Error::invalid_input(format!(
            "Fragment {} was written with the table's field IDs and cannot be matched to \
             the overwrite schema by name: {reason}. Write the fragments with \
             mode=\"overwrite\" or pass a LanceSchema with explicit field IDs",
            fragment.id
        )))
    };
    for file in fragment.referenced_lance_files() {
        let ids = file.fields.iter().filter(|id| **id >= 0);
        for id in ids.clone() {
            let (Some(before), Some(after)) = (
                table_schema.field_by_id(*id),
                table_to_positional
                    .get(id)
                    .and_then(|new_id| schema.field_by_id(*new_id)),
            ) else {
                continue;
            };
            if let Some(key) = changed_decoding_key(before, after) {
                return reject(format!(
                    "the table's field `{}` and the new field `{}` differ in `{key}`, \
                     so the stored data has another layout",
                    before.name, after.name
                ));
            }
        }
        if matches!(file.file_version(), Ok(ConcreteFileVersion::V1)) {
            let mut shifts = ids.filter_map(|id| table_to_positional.get(id).map(|new| new - id));
            if let Some(shift) = shifts.next()
                && shifts.any(|other| other != shift)
            {
                return reject(format!(
                    "its legacy file {} stores columns by their offset from the smallest \
                     field ID, and the new IDs do not keep those offsets",
                    file.path
                ));
            }
        }
    }
    Ok(())
}

/// Record the ID in `field` for each ID in `table_field`, matching children by name.
fn match_field_ids_by_name(table_field: &Field, field: &Field, ids: &mut HashMap<i32, i32>) {
    let both_blobs = (table_field.is_blob() || table_field.is_blob_v2())
        && (field.is_blob() || field.is_blob_v2());
    if table_field.logical_type != field.logical_type && !both_blobs {
        return;
    }
    ids.insert(table_field.id, field.id);
    for child in &field.children {
        if let Some(table_child) = table_field.child(&child.name) {
            match_field_ids_by_name(table_child, child, ids);
        }
    }
}

fn canonicalize_schema(
    manifest: Option<&Manifest>,
    schema: &mut Schema,
    matching_schema: Option<&Schema>,
    remap_raw_source_ids: bool,
) -> Result<HashMap<i32, i32>> {
    let mut original = schema.clone();
    if remap_raw_source_ids {
        original.try_set_field_id(None)?;
    }

    let max_existing_id = manifest.map(Manifest::max_field_id);
    if let Some(matching_schema) = matching_schema {
        for field in &mut schema.fields {
            canonicalize_field(field, -1, matching_schema, None, None);
        }
        schema.try_set_field_id(max_existing_id)?;
    } else {
        schema.try_reassign_field_ids(max_existing_id)?;
    }
    schema.validate()?;
    schema.verify_primary_key()?;

    Ok(original
        .fields_pre_order()
        .zip(schema.fields_pre_order())
        .filter(|(original, _)| original.id >= 0)
        .map(|(original, canonical)| (original.id, canonical.id))
        .collect())
}

fn canonicalize_field(
    field: &mut Field,
    parent_id: i32,
    base_schema: &Schema,
    base_parent: Option<&Field>,
    identity_schema: Option<&Schema>,
) -> bool {
    let same_name = match base_parent {
        Some(parent) => parent.children.iter().find(|base| base.name == field.name),
        None => base_schema
            .fields
            .iter()
            .find(|base| base.name == field.name),
    };
    let allow_id_binding =
        identity_schema.is_some_and(|schema| schema.field_by_id(field.id).is_some());
    let by_id = (allow_id_binding && field.id >= 0)
        .then(|| base_schema.field_by_id(field.id))
        .flatten()
        .filter(|base| base.parent_id == parent_id);
    let base_field = if allow_id_binding && field.id >= 0 {
        by_id
            .filter(|base| base.logical_type == field.logical_type)
            .or_else(|| same_name.filter(|base| base.logical_type == field.logical_type))
    } else {
        same_name.filter(|base| base.logical_type == field.logical_type)
    };

    let Some(base_field) = base_field else {
        clear_field_ids(field);
        return false;
    };

    field.id = base_field.id;
    field.parent_id = parent_id;
    let mut all_children_match = true;
    for child in &mut field.children {
        if !canonicalize_field(
            child,
            field.id,
            base_schema,
            Some(base_field),
            identity_schema,
        ) {
            all_children_match = false;
        }
    }
    all_children_match
}

fn clear_field_ids(field: &mut Field) {
    field.id = -1;
    field.parent_id = -1;
    for child in &mut field.children {
        clear_field_ids(child);
    }
}

fn resolve_fragment_field_ids(
    fragments: &mut [Fragment],
    field_id_remap: &HashMap<i32, i32>,
    retained_files: &HashSet<DataFileIdentity>,
    schema: &Schema,
) -> Result<()> {
    let canonical_ids = schema.field_ids();
    for fragment in fragments {
        // Overwrite fragments may have been written either with the schema's
        // own IDs or with the replacement IDs. Decide once for the whole
        // fragment so split files cannot disagree. If both readings are
        // possible and give different IDs, there is no safe mapping.
        let fragment_field_ids = fragment
            .referenced_lance_files()
            .filter(|file| !retained_files.contains(&(file.base_id, file.path.clone())))
            .flat_map(|file| file.fields.iter().copied())
            .filter(|field_id| *field_id >= 0)
            .collect::<HashSet<_>>();
        let canonical_source = fragment_field_ids
            .iter()
            .all(|field_id| canonical_ids.contains(field_id));
        let raw_source = fragment_field_ids
            .iter()
            .all(|field_id| field_id_remap.contains_key(field_id));
        let raw_changes_identity = fragment_field_ids
            .iter()
            .any(|field_id| field_id_remap.get(field_id) != Some(field_id));

        match (canonical_source, raw_source, raw_changes_identity) {
            (true, true, true) => {
                return Err(Error::invalid_input(format!(
                    "Fragment {} has ambiguous field IDs: its files can be read as using either the schema's IDs or the replacement IDs",
                    fragment.id
                )));
            }
            (true, _, _) => continue,
            (false, true, _) => {}
            (false, false, _) => {
                return Err(Error::invalid_input(format!(
                    "Fragment {} field IDs do not match either the raw Arrow source schema or the canonical replacement schema",
                    fragment.id
                )));
            }
        }
        remap_fragment_field_ids(
            std::slice::from_mut(fragment),
            field_id_remap,
            retained_files,
        );
    }
    Ok(())
}

fn remap_fragment_field_ids(
    fragments: &mut [Fragment],
    field_id_remap: &HashMap<i32, i32>,
    retained_files: &HashSet<DataFileIdentity>,
) {
    for fragment in fragments {
        for file in fragment.referenced_lance_files_mut() {
            if retained_files.contains(&(file.base_id, file.path.clone())) {
                continue;
            }
            for field_id in std::sync::Arc::make_mut(&mut file.fields) {
                if let Some(canonical_id) = field_id_remap.get(field_id) {
                    *field_id = *canonical_id;
                }
            }
        }
    }
}

/// Validate the operation is valid for the given manifest.
pub fn validate_operation(manifest: Option<&Manifest>, operation: &Operation) -> Result<()> {
    if let Operation::MergeDelta {
        fragments,
        schema,
        preserves_nullability,
    } = operation
    {
        let manifest = manifest
            .ok_or_else(|| Error::invalid_input("a delta merge requires an existing manifest"))?;
        let expanded = crate::transaction::merge_delta::apply_merge_delta(manifest, fragments)?;
        let normalized = Operation::Merge {
            fragments: expanded,
            schema: schema.clone(),
            preserves_nullability: *preserves_nullability,
        };
        return validate_operation(Some(manifest), &normalized);
    }

    let manifest = match (manifest, operation) {
        (
            None,
            Operation::Overwrite {
                fragments, schema, ..
            },
        ) => {
            // Validate here because we are going to return early.
            overwrite_fragments_valid(fragments)?;
            schema_fragments_valid(None, schema, fragments)?;

            return Ok(());
        }
        (None, Operation::Clone { .. }) => return Ok(()),
        (Some(manifest), _) => manifest,
        (None, _) => {
            return Err(Error::invalid_input(format!(
                "Cannot apply operation {} to non-existent dataset",
                operation.name()
            )));
        }
    };

    let result = match operation {
        Operation::Append { fragments } => {
            // Fragments must contain all fields in the schema
            schema_fragments_valid(Some(manifest), &manifest.schema, fragments)
        }
        Operation::Rewrite { groups, .. } => groups.iter().try_for_each(|group| {
            schema_fragments_valid(Some(manifest), &manifest.schema, &group.new_fragments)
        }),
        Operation::Project { schema, .. } => {
            // Recheck the actual input files after rebasing over other commits.
            validate_packed_struct_drop(manifest, schema)?;
            schema_fragments_valid(Some(manifest), schema, manifest.fragments.as_ref())
        }
        Operation::Merge {
            fragments, schema, ..
        } => {
            merge_fragments_valid(manifest, fragments)?;
            merge_schema_valid(manifest, schema, fragments)?;
            schema_fragments_valid(Some(manifest), schema, fragments)
        }
        Operation::MergeDelta { .. } => Err(Error::internal(
            "a delta merge must be normalized before validation",
        )),
        Operation::Overwrite {
            fragments, schema, ..
        } => {
            overwrite_fragments_valid(fragments)?;
            // Pass None for manifest because Overwrite replaces all fragments.
            // The old manifest's storage format is irrelevant for validating
            // the new fragments (e.g., LEGACY→STABLE transitions).
            schema_fragments_valid(None, schema, fragments)
        }
        Operation::Update {
            updated_fragments,
            new_fragments,
            updated_fragment_offsets,
            update_mode,
            ..
        } => {
            schema_fragments_valid(Some(manifest), &manifest.schema, updated_fragments)?;
            schema_fragments_valid(Some(manifest), &manifest.schema, new_fragments)?;
            // Key-presence check only applies to RewriteColumns: that is the only
            // mode where build_manifest stamps version metadata using off_map keys,
            // so a stray key can corrupt an unrelated fragment's metadata.
            // Other modes (e.g. rewrite_rows) may supply offsets for fragments
            // outside updated_fragments for their own purposes.
            if matches!(update_mode, Some(UpdateMode::RewriteColumns))
                && let Some(UpdatedFragmentOffsets(off_map)) = updated_fragment_offsets
            {
                let updated_ids: HashSet<u64> = updated_fragments.iter().map(|f| f.id).collect();
                for &frag_id in off_map.keys() {
                    if !updated_ids.contains(&frag_id) {
                        return Err(Error::invalid_input(format!(
                            "updatedFragmentOffsets key {} is not in updated_fragments; \
                             offsets must reference only fragments being rewritten",
                            frag_id
                        )));
                    }
                }
            }
            Ok(())
        }
        _ => Ok(()),
    };
    result?;
    validate_non_reusable_field_id_operation(manifest, operation)
}

/// Validate non-reusable-field-ID invariants that are independent of one operation.
fn validate_non_reusable_field_id_manifest(manifest: &Manifest) -> Result<()> {
    let Some(max_allocated_field_id) = manifest.max_allocated_field_id else {
        return Ok(());
    };
    let max_referenced_field_id = manifest.max_referenced_field_id();
    if max_allocated_field_id < max_referenced_field_id {
        return Err(Error::invalid_input(format!(
            "Non-reusable field-ID high-water mark {} is below referenced field ID {}",
            max_allocated_field_id, max_referenced_field_id
        )));
    }
    Ok(())
}

/// Validate newly referenced field IDs before advancing the high-water mark.
///
/// A data-only operation must not manufacture allocator state by putting an
/// otherwise unknown ID in a data-file or overlay mapping. IDs above the parent
/// high-water mark are legal only when the canonical successor schema contains
/// that newly allocated identity. Overwrite has no retained physical state, so
/// every non-negative reference must belong to its replacement schema.
pub fn validate_non_reusable_field_id_transition(
    parent: &Manifest,
    successor: &Manifest,
    operation: &Operation,
) -> Result<()> {
    let Some(parent_max_field_id) = parent.max_allocated_field_id else {
        return Ok(());
    };
    let Some(successor_max_field_id) = successor.max_allocated_field_id else {
        return Err(Error::invalid_input(
            "Non-reusable field-ID activation marker is missing from the successor manifest",
        ));
    };
    if successor_max_field_id < parent_max_field_id {
        return Err(Error::invalid_input(format!(
            "Non-reusable field-ID high-water mark decreases from {parent_max_field_id} to {successor_max_field_id}"
        )));
    }
    let successor_schema_ids = successor
        .schema
        .fields_pre_order()
        .map(|field| field.id)
        .collect::<HashSet<_>>();

    if !matches!(operation, Operation::Restore { .. }) {
        validate_new_field_ids(
            parent,
            successor.schema.fields_pre_order().filter(|field| {
                matches!(operation, Operation::Overwrite { .. })
                    || parent.schema.field_by_id(field.id).is_none()
            }),
        )?;
    }

    for field_id in successor
        .fragments
        .iter()
        .flat_map(|fragment| fragment.referenced_lance_files())
        .flat_map(|file| file.fields.iter())
        .copied()
        .filter(|field_id| *field_id >= 0)
    {
        if matches!(operation, Operation::Overwrite { .. })
            && !successor_schema_ids.contains(&field_id)
        {
            return Err(Error::invalid_input(format!(
                "Overwrite references field ID {field_id}, which is not in its replacement schema"
            )));
        }
        if field_id > parent_max_field_id && !successor_schema_ids.contains(&field_id) {
            return Err(Error::invalid_input(format!(
                "Data file or overlay references new field ID {field_id}, but the canonical successor schema does not contain that identity"
            )));
        }
    }
    Ok(())
}

fn validate_new_field_ids<'a>(
    manifest: &Manifest,
    new_fields: impl Iterator<Item = &'a Field>,
) -> Result<()> {
    let max_allocated_field_id = manifest.max_field_id();
    for field in new_fields {
        if field.id <= max_allocated_field_id {
            return Err(Error::invalid_input(format!(
                "New field '{}' has ID {}, but non-reusable field IDs must be greater than the high-water mark {}",
                field.name, field.id, max_allocated_field_id
            )));
        }
    }
    Ok(())
}

fn validate_non_reusable_field_id_operation(
    manifest: &Manifest,
    operation: &Operation,
) -> Result<()> {
    if !manifest.uses_non_reusable_field_ids() {
        return Ok(());
    }
    validate_non_reusable_field_id_manifest(manifest)?;

    let (Operation::Overwrite { schema, .. }
    | Operation::Merge { schema, .. }
    | Operation::Project { schema, .. }) = operation
    else {
        return Ok(());
    };
    schema.validate()?;

    if matches!(operation, Operation::Overwrite { .. }) {
        return validate_new_field_ids(manifest, schema.fields_pre_order());
    }

    for field in schema.fields_pre_order() {
        let Some(prior_field) = manifest.schema.field_by_id(field.id) else {
            continue;
        };
        if field.parent_id != prior_field.parent_id {
            return Err(Error::invalid_input(format!(
                "Field ID {} moves from parent {} to parent {}; non-reusable field identity cannot move between parents",
                field.id, prior_field.parent_id, field.parent_id
            )));
        }
        if field.logical_type != prior_field.logical_type {
            return Err(Error::invalid_input(format!(
                "Field ID {} changes logical type from {} to {}; type replacement must allocate a new field ID",
                field.id, prior_field.logical_type, field.logical_type
            )));
        }
    }

    validate_new_field_ids(
        manifest,
        schema
            .fields_pre_order()
            .filter(|field| manifest.schema.field_by_id(field.id).is_none()),
    )
}

/// Reject detached schema changes once non-reusable field identity is active.
pub fn validate_detached_non_reusable_field_ids(
    manifest: &Manifest,
    operation: &Operation,
) -> Result<()> {
    if !manifest.uses_non_reusable_field_ids() {
        return Ok(());
    }
    match operation {
        Operation::Merge { schema, .. } | Operation::MergeDelta { schema, .. }
            if schema == &manifest.schema =>
        {
            Ok(())
        }
        Operation::Merge { .. }
        | Operation::MergeDelta { .. }
        | Operation::Project { .. }
        | Operation::Overwrite { .. }
        | Operation::Restore { .. } => Err(Error::invalid_input(
            "Detached commits cannot change schema after non-reusable field IDs are activated",
        )),
        // Only AddField allocates an id. A detached manifest advances its own
        // watermark, which cannot keep ids unique against the main line.
        // TODO: reserve field ids on main, as ReserveFragmentIds does for
        // fragments, so a detached AddField can be supported.
        Operation::CompositeOperation(composite)
            if composite
                .iter_actions()
                .any(|action| matches!(action, Action::AddField(_))) =>
        {
            Err(Error::invalid_input(
                "Detached commits cannot AddField after non-reusable field IDs are activated; \
                 reserving field ids on the main line is the planned path",
            ))
        }
        _ => Ok(()),
    }
}

// An overwrite's fragments are newly written, so they are given fresh ids at
// commit time. A deletion file cannot come along for that ride: its path embeds
// the fragment id, so renumbering the fragment would orphan the deletion vector
// and silently resurrect deleted rows.
fn overwrite_fragments_valid(fragments: &[Fragment]) -> Result<()> {
    for fragment in fragments {
        if let Some(deletion_file) = &fragment.deletion_file {
            return Err(Error::invalid_input(format!(
                "Overwrite fragments must be newly written, but fragment {} carries \
                 deletion file {}. Use Delete to commit deletions against existing \
                 fragments, or Merge to change their schema.",
                fragment.id,
                relative_deletion_file_path(fragment.id, deletion_file)
            )));
        }
    }
    Ok(())
}

pub fn schema_fragments_valid(
    manifest: Option<&Manifest>,
    schema: &Schema,
    fragments: &[Fragment],
) -> Result<()> {
    if let Some(manifest) = manifest {
        return match manifest.data_storage_format.lance_file_format() {
            ConcreteFileVersion::V1 => schema_fragments_legacy_valid(schema, fragments),
            ConcreteFileVersion::V2_0
            | ConcreteFileVersion::V2_1
            | ConcreteFileVersion::V2_2
            | ConcreteFileVersion::V2_3 => schema_fragments_modern_valid(schema, fragments),
        };
    }
    schema_fragments_modern_valid(schema, fragments)
}

pub fn schema_fragments_modern_valid(schema: &Schema, fragments: &[Fragment]) -> Result<()> {
    // A field is "required" when it is non-nullable AND either every ancestor
    // is non-nullable or its parent container is physically present in the
    // fragment (`subtree_has_present`). Nullable fields, and anything under an
    // absent nullable container, may be omitted and are filled with nulls on
    // read (#3016 / #3041 / #7462).
    //
    // Coverage is taken from each data file's *physical* schema
    // (`DataFile::schema`), not from the raw `fields` list, because a field id in
    // `fields` does not by itself mean the field's data is present:
    //   - a packed struct maps one physical column that carries its whole subtree,
    //     so `DataFile::schema` reports every descendant as present;
    //   - an ordinary struct reports only the child columns actually stored, never
    //     a bare structural header (a V2.0 header, or a V2.1 id with
    //     column_index = -1), and obsolete/retained ids are dropped.
    // A required leaf must therefore have its own id physically present, and a
    // required container must have some id from its subtree present.
    fn subtree_has_present(field: &Field, present: &HashSet<i32>) -> bool {
        (field.id >= 0 && present.contains(&field.id))
            || field
                .children
                .iter()
                .any(|c| subtree_has_present(c, present))
    }
    fn missing(field: &Field, fragment: &Fragment) -> Error {
        Error::invalid_input(format!(
            "Fragment {} does not contain non-nullable field \"{}\" (id {})",
            fragment.id, field.name, field.id
        ))
    }
    fn check(
        fields: &[Field],
        required_path: bool,
        present: &HashSet<i32>,
        fragment: &Fragment,
    ) -> Result<()> {
        for field in fields {
            let required = required_path && !field.nullable;
            if field.children.is_empty() {
                if required && field.id >= 0 && !present.contains(&field.id) {
                    return Err(missing(field, fragment));
                }
            } else {
                // The container (struct/list/map) is present iff some id in its
                // subtree is physically stored; a bare V2.1+ placeholder header
                // does not qualify because `DataFile::schema` already excludes it
                // from `present`.
                let has_present = subtree_has_present(field, present);
                if required && !has_present {
                    return Err(missing(field, fragment));
                }
                // Once a container is physically present in this fragment, any
                // non-nullable direct child cannot be omitted: the fragment
                // supplies rows for this container, so an omitted non-nullable
                // child would read back as unmasked null. An absent nullable
                // container stays all-null on read and masks its whole subtree.
                check(&field.children, required || has_present, present, fragment)?;
            }
        }
        Ok(())
    }

    for fragment in fragments {
        let mut present: HashSet<i32> = HashSet::new();
        for data_file in &fragment.files {
            // validate that each data file at least contains one field.
            if data_file.fields.is_empty() {
                return Err(Error::invalid_input(format!(
                    "Datafile {} does not contain any fields",
                    data_file.path
                )));
            }
            present.extend(data_file.schema(schema).fields_pre_order().map(|f| f.id));
        }
        check(&schema.fields, true, &present, fragment)?;
    }
    Ok(())
}

/// Check that each fragment contains all fields in the schema.
/// It is not required that the schema contains all fields in the fragment.
/// There may be masked fields.
pub fn schema_fragments_legacy_valid(schema: &Schema, fragments: &[Fragment]) -> Result<()> {
    // TODO: add additional validation. Consider consolidating with various
    // validate() methods in the codebase.
    for fragment in fragments {
        for field in schema.fields_pre_order() {
            if !fragment
                .files
                .iter()
                .flat_map(|f| f.fields.iter())
                .any(|f_id| f_id == &field.id)
            {
                return Err(Error::invalid_input(format!(
                    "Fragment {} does not contain field {:?}",
                    fragment.id, field
                )));
            }
        }
    }
    Ok(())
}

/// Returns true if Operation::Merge rewrote this fragment's column data files (Fragment::files
/// changed versus the previous manifest). Used to bump last_updated_at_version_meta only when
/// new column values were materialized to disk.
///
/// Deletion file changes alone are not treated as rewrites: tombstones remove rows but
/// survivors did not receive new column bytes; stamping last_updated for those rows would be
/// incorrect for CDF.
#[inline]
pub(super) fn merge_fragment_physically_rewritten(prev: &Fragment, merged: &Fragment) -> bool {
    debug_assert_eq!(prev.id, merged.id);
    if prev.files.len() != merged.files.len() {
        return true;
    }
    // Compare identity fields only. file_size_bytes is an AtomicU64 cache that
    // concurrent scans can populate in place on the manifest's DataFile, so it
    // must not be part of the rewrite check.
    prev.files.iter().zip(merged.files.iter()).any(|(p, m)| {
        p.path != m.path
            || p.fields != m.fields
            || p.column_indices != m.column_indices
            || p.file_major_version != m.file_major_version
            || p.file_minor_version != m.file_minor_version
            || p.base_id != m.base_id
    })
}

/// Validate that Merge operations preserve all original fragments.
/// Merge operations should only add columns or rows, not reduce fragments.
/// This ensures fragments correspond at one-to-one with the original fragment list.
fn merge_fragments_valid(manifest: &Manifest, new_fragments: &[Fragment]) -> Result<()> {
    let original_fragments = manifest.fragments.as_ref();

    // Additional validation: ensure we're not accidentally reducing the fragment count
    if new_fragments.len() < original_fragments.len() {
        return Err(Error::invalid_input(format!(
            "Merge operation reduced fragment count from {} to {}. \
             Merge operations should only add columns, not reduce fragments.",
            original_fragments.len(),
            new_fragments.len()
        )));
    }

    // Id 0 means unassigned (assigned at commit, like Append); a non-zero id
    // unknown to the manifest was pre-reserved. The first occurrence of each
    // previous id is the existing fragment (mirrors build_manifest), so staged
    // id-0 fragments must follow the existing ones.
    let mut new_fragment_map: HashMap<u64, &Fragment> = HashMap::new();
    for fragment in new_fragments {
        if fragment.id != 0 && new_fragment_map.contains_key(&fragment.id) {
            return Err(Error::invalid_input(format!(
                "Merge operation contains duplicate fragment id {}. \
                 New fragments must use id 0 (assigned at commit time) or a unique reserved id.",
                fragment.id
            )));
        }
        new_fragment_map.entry(fragment.id).or_insert(fragment);
    }

    // build_manifest treats the FIRST occurrence of each previous id as the
    // merged existing fragment, so a staged id-0 fragment listed before the
    // fragment it collides with would silently take that fragment's place.
    // The row-count and row-id-metadata checks below only catch that swap
    // when the two fragments differ; enforce the order structurally instead:
    // every fragment classified as existing must precede every new one.
    let previous_ids: HashSet<u64> = original_fragments.iter().map(|f| f.id).collect();
    let mut seen_previous: HashSet<u64> = HashSet::new();
    let mut first_new_id: Option<u64> = None;
    for fragment in new_fragments {
        let is_existing = previous_ids.contains(&fragment.id) && seen_previous.insert(fragment.id);
        if !is_existing {
            first_new_id.get_or_insert(fragment.id);
        } else if let Some(new_id) = first_new_id {
            return Err(Error::invalid_input(format!(
                "Merge operation lists existing fragment {} after a new fragment \
                 (id {}). New fragments must be listed after every existing fragment.",
                fragment.id, new_id
            )));
        }
    }

    // Check that all original fragments are preserved in the new fragments list
    // Validate that each original fragment's metadata is preserved
    let mut missing_fragments: Vec<u64> = Vec::new();
    for original_fragment in original_fragments {
        if let Some(new_fragment) = new_fragment_map.get(&original_fragment.id) {
            // Validate physical_rows (row count) hasn't changed
            if original_fragment.physical_rows != new_fragment.physical_rows {
                return Err(Error::invalid_input(format!(
                    "Merge operation changed row count for fragment {}. \
                     Original: {:?}, New: {:?}. \
                     Merge operations should preserve fragment row counts and only add new columns.",
                    original_fragment.id,
                    original_fragment.physical_rows,
                    new_fragment.physical_rows
                )));
            }
            // A previous-id fragment without row id metadata on a stable
            // dataset is most likely a staged fragment listed too early.
            if manifest.uses_stable_row_ids() && new_fragment.row_id_meta.is_none() {
                return Err(Error::invalid_input(format!(
                    "Merge operation dropped row id metadata for existing fragment {}. \
                     New fragments (id 0) must be listed after the existing fragments; \
                     they are assigned row ids at commit time.",
                    original_fragment.id
                )));
            }
        } else {
            missing_fragments.push(original_fragment.id);
        }
    }

    if !missing_fragments.is_empty() {
        return Err(Error::invalid_input(format!(
            "Merge operation is missing original fragments: {:?}. \
             Merge operations should preserve all original fragments and only add new columns. \
             Expected fragments: {:?}, but got: {:?}",
            missing_fragments,
            original_fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
            new_fragment_map.keys().copied().collect::<Vec<_>>()
        )));
    }

    Ok(())
}

/// Validate that a Merge schema preserves the dataset's field id bindings.
///
/// Readers resolve columns by field id (name -> schema id -> DataFile::fields
/// position), so renumbered ids silently rebind live columns to other columns'
/// bytes. Shared ids may be renamed to unused names within the same parent,
/// but must not take another sibling's name or move between parents. Parent ids
/// must agree with the actual schema tree. Their logical type, nullability,
/// storage encoding, and dictionary may change only when every
/// existing base or overlay file carrying the id is replaced and every
/// proposed fragment materializes the id in a base data file. New ids must
/// exceed the manifest's max so a dropped field's id is never reused. An
/// existing path may move to a fresh id only when every proposed fragment
/// materializes that id in a base data file (the `alter_columns` cast path).
/// Omitting a field (dropping it) and updating field metadata remain legal.
fn merge_schema_valid(
    manifest: &Manifest,
    new_schema: &Schema,
    fragments: &[Fragment],
) -> Result<()> {
    let prior_schema = &manifest.schema;
    // First occurrence wins: a later staged fragment with placeholder id 0 is
    // not fragment 0's merged version.
    let mut new_fragment_map: HashMap<u64, &Fragment> = HashMap::new();
    for fragment in fragments {
        new_fragment_map.entry(fragment.id).or_insert(fragment);
    }

    // Remap and semantic errors first: a renumbered schema usually violates
    // both the shared-id and new-id clauses.
    for field in new_schema.fields_pre_order() {
        let Some(prior_field) = prior_schema.field_by_id(field.id) else {
            continue;
        };
        // A cloned field can keep a stale parent_id after moving in the schema tree.
        let prior_parent = prior_schema
            .field_ancestry_by_id(field.id)
            .ok_or_else(|| {
                Error::internal(format!(
                    "Missing prior schema ancestry for field id {}",
                    field.id
                ))
            })?
            .into_iter()
            .rev()
            .nth(1);
        let new_parent = new_schema
            .field_ancestry_by_id(field.id)
            .ok_or_else(|| {
                Error::internal(format!(
                    "Missing proposed schema ancestry for field id {}",
                    field.id
                ))
            })?
            .into_iter()
            .rev()
            .nth(1);
        let prior_parent_id = prior_parent.map_or(-1, |parent| parent.id);
        let new_parent_id = new_parent.map_or(-1, |parent| parent.id);
        if prior_field.parent_id != prior_parent_id || field.parent_id != new_parent_id {
            return Err(Error::invalid_input(format!(
                "Merge operation has inconsistent parent ids for field id {} (\"{}\"): \
                 prior field declares {} but its schema ancestry has {}; proposed field \
                 declares {} but its schema ancestry has {}.",
                field.id,
                new_schema.field_path(field.id)?,
                prior_field.parent_id,
                prior_parent_id,
                field.parent_id,
                new_parent_id
            )));
        }
        // Match siblings by parent id so an ancestor rename does not hide renumbering.
        let prior_siblings = prior_parent.map_or(prior_schema.fields.as_slice(), |parent| {
            parent.children.as_slice()
        });
        if new_parent_id != prior_parent_id
            || prior_siblings
                .iter()
                .any(|sibling| sibling.name == field.name && sibling.id != field.id)
        {
            return Err(Error::invalid_input(format!(
                "Merge operation remaps field id {} from \"{}\" to \"{}\". \
                 Merge must preserve the dataset's field ids: derive the new schema \
                 from the dataset's current schema instead of renumbering fields.",
                field.id,
                prior_schema.field_path(field.id)?,
                new_schema.field_path(field.id)?
            )));
        }
        if let Some(changes) = shared_field_binding_changes(prior_field, field)
            && !is_field_binding_fully_rewritten(manifest, &new_fragment_map, prior_field, field)
        {
            return Err(Error::invalid_input(format!(
                "Merge operation changes field id {} (\"{}\") without rewriting it in \
                 every existing fragment: {}. Merge must preserve each existing field's \
                 logical type, nullability, storage encoding, and dictionary unless all \
                 existing base and overlay files carrying that field are replaced.",
                field.id,
                new_schema.field_path(field.id)?,
                changes
            )));
        }
    }

    let max_field_id = manifest.max_field_id();
    for field in new_schema.fields_pre_order() {
        if prior_schema.field_by_id(field.id).is_none() && field.id <= max_field_id {
            let next_id_msg = match max_field_id.checked_add(1) {
                Some(next_id) => format!("New fields must use ids of at least {}.", next_id),
                None => {
                    "No further field id can be allocated because ids are exhausted.".to_string()
                }
            };
            return Err(Error::invalid_input(format!(
                "Merge operation assigns id {} to new field \"{}\", but ids up to {} are \
                 already used by current or dropped fields. {}",
                field.id,
                new_schema.field_path(field.id)?,
                max_field_id,
                next_id_msg
            )));
        }
    }

    let mut prior_paths = HashMap::with_capacity(prior_schema.fields_pre_order().count());
    for field in prior_schema.fields_pre_order() {
        prior_paths.insert(prior_schema.field_path(field.id)?, field);
    }
    for field in new_schema.fields_pre_order() {
        if prior_schema.field_by_id(field.id).is_some() {
            continue;
        }
        let new_path = new_schema.field_path(field.id)?;
        let Some(prior_field) = prior_paths.get(&new_path) else {
            continue;
        };
        // A child of a packed struct is rewritten with the struct, which then has a new id too.
        let packed = new_schema
            .field_ancestry_by_id(field.id)
            .into_iter()
            .flatten()
            .find(|ancestor| {
                ancestor.is_packed_struct() && prior_schema.field_by_id(ancestor.id).is_none()
            });
        let materialized = fragments.iter().all(|fragment| {
            fragment.files.iter().any(|file| {
                file_materializes_field(file.fields.as_ref(), field)
                    || packed.is_some_and(|packed| file_stores_packed_struct(file, packed))
            })
        });
        if !materialized {
            return Err(Error::invalid_input(format!(
                "Merge operation remaps existing field \"{}\" from id {} to id {} without \
                 rewriting its data. Every proposed fragment must materialize the new field \
                 id in a base data file.",
                new_path, prior_field.id, field.id
            )));
        }
    }

    Ok(())
}

fn file_materializes_field(file_field_ids: &[i32], field: &Field) -> bool {
    file_field_ids.contains(&field.id)
        || field
            .children
            .iter()
            .any(|child| file_materializes_field(file_field_ids, child))
}

/// Whether `file` stores `packed` as one column, listed under the struct's own id.
///
/// A file that also lists a child stores the children in separate columns, and
/// some of them can be missing.
fn file_stores_packed_struct(file: &crate::format::DataFile, packed: &Field) -> bool {
    file.fields
        .iter()
        .zip(file.column_indices.iter())
        .any(|(&id, &index)| id == packed.id && index >= 0)
        && !packed
            .children
            .iter()
            .any(|child| file_materializes_field(&file.fields, child))
}

fn is_field_binding_fully_rewritten(
    manifest: &Manifest,
    new_fragment_map: &HashMap<u64, &Fragment>,
    prior_field: &Field,
    proposed_field: &Field,
) -> bool {
    // Match the sibling file_materializes_field: STABLE files record only leaf
    // ids (no struct parent ids), so a plain contains() on a struct's own id
    // would report a fully-rewritten merge as unmaterialized and reject it.
    //
    // The two sides use different fields on purpose. A new file has to carry
    // data for the binding being proposed, and the files that have to be gone
    // are the ones carrying the prior binding.
    let materializes_proposed =
        |file: &crate::format::DataFile| file_materializes_field(&file.fields, proposed_field);
    let materializes_prior =
        |file: &crate::format::DataFile| file_materializes_field(&file.fields, prior_field);

    manifest.fragments.iter().all(|prior_fragment| {
        let Some(new_fragment) = new_fragment_map.get(&prior_fragment.id) else {
            return false;
        };

        let is_materialized = new_fragment.files.iter().any(&materializes_proposed);
        if !is_materialized {
            return false;
        }

        prior_fragment
            .referenced_lance_files()
            .filter(|file| materializes_prior(file))
            .all(|prior_file| {
                !new_fragment.referenced_lance_files().any(|new_file| {
                    materializes_proposed(new_file)
                        && new_file.base_id == prior_file.base_id
                        && new_file.path == prior_file.path
                })
            })
    })
}

fn shared_field_binding_changes(prior: &Field, new: &Field) -> Option<String> {
    let mut changes = Vec::with_capacity(4);
    if prior.logical_type != new.logical_type {
        changes.push(format!(
            "logical type {} -> {}",
            prior.logical_type, new.logical_type
        ));
    }
    if prior.nullable != new.nullable {
        changes.push(format!("nullable {} -> {}", prior.nullable, new.nullable));
    }
    if prior.encoding != new.encoding {
        changes.push(format!(
            "storage encoding {:?} -> {:?}",
            prior.encoding, new.encoding
        ));
    }
    // A schema held since a write still has the dictionary values it was inferred
    // with. The manifest persists only the position, so compare positions when one
    // side comes from there and has no values.
    let is_dictionary_changed = match (&prior.dictionary, &new.dictionary) {
        (Some(prior), Some(new)) if prior.values.is_some() != new.values.is_some() => {
            prior.offset != new.offset || prior.length != new.length
        }
        (prior, new) => prior != new,
    };
    if is_dictionary_changed {
        changes.push("dictionary".to_string());
    }
    if changes.is_empty() {
        None
    } else {
        Some(changes.join(", "))
    }
}

/// Metadata keys that decide how a field's stored data decodes: whether a
/// nested field is packed into a single column, and whether it holds blobs.
///
/// Readers and writers parse the packed keys in different ways, so the raw
/// values are compared rather than one parse of them. That also refuses a few
/// harmless edits, such as `true` to `TRUE` or switching to the other spelling
/// of the packed key.
const DECODING_KEYS: [&str; 3] = ["packed", "lance-encoding:packed", BLOB_META_KEY];

/// The metadata key through which `after` could decode its stored data
/// differently from `before`, if any: a key of [`DECODING_KEYS`] whose value
/// is changed, added or removed, or the extension name of a field that is
/// Blob v2 on either side.
fn changed_decoding_key(before: &Field, after: &Field) -> Option<&'static str> {
    let changed = |key: &str| before.metadata.get(key) != after.metadata.get(key);
    if (before.is_blob_v2() || after.is_blob_v2()) && changed(ARROW_EXT_NAME_KEY) {
        return Some(ARROW_EXT_NAME_KEY);
    }
    DECODING_KEYS.into_iter().find(|key| changed(key))
}

/// Reject a field metadata update that changes how a field of `before`
/// decodes, `after` being the schema the update produces. Fields only `after`
/// has are new, and take their layout from their first write.
///
/// A data file keeps the layout it was written with, so such a change makes
/// existing data read back wrong, a struct as all nulls, or not at all. It is
/// refused for every existing field, stored or not: a writer that read the old
/// schema can still be committing a file in the old layout, and nothing here
/// sees it until after the update lands.
///
/// That holds for a same-id re-encode too. Rewriting a field's base files with
/// [`TombstoneFieldData`](super::action::TombstoneFieldData) and
/// [`AddDataFile`](super::action::AddDataFile) leaves its overlays in the old
/// layout, and a writer staged against the old schema can still commit after
/// it. A re-encode stays supported as long as it keeps these keys; an
/// operation that changes them is refused whatever else it does.
pub(super) fn check_field_decoding_unchanged(before: &Schema, after: &Schema) -> Result<()> {
    let before_by_id = before
        .fields_pre_order()
        .map(|field| (field.id, field))
        .collect::<HashMap<_, _>>();
    for field in after.fields_pre_order() {
        let Some(previous) = before_by_id.get(&field.id) else {
            continue;
        };
        if let Some(key) = changed_decoding_key(previous, field) {
            return Err(Error::invalid_input(format!(
                "Cannot update the metadata of field '{}': changing its '{key}' metadata would \
                 change how the field's data decodes, so existing data would read back \
                 wrong or fail to read. Keep that metadata as it is (a replace must restate \
                 it). To use another encoding, add a new column with it, or overwrite a \
                 table that holds no data yet with the schema you want",
                after.field_path(field.id)?
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::overlay::{DataOverlayFile, OverlayCoverage};
    use crate::format::{DataFile, DataStorageFormat};
    use crate::transaction::action::{
        AddField, AlterField, CompositeOperation, DropField, FieldRef, Ref, SetDeletionFile,
        UserStep,
    };
    use arrow_array::StringArray;
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_core::datatypes::{Field as LanceCoreField, LogicalType, Schema as LanceSchema};
    use roaring::RoaringBitmap;
    use rstest::rstest;
    use std::collections::HashMap;
    use std::sync::Arc;

    #[test]
    fn test_project_drops_child_of_struct_stored_as_separate_columns() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new(
                "s",
                DataType::Struct(
                    vec![
                        ArrowField::new("a", DataType::Int32, false),
                        ArrowField::new("b", DataType::Int32, false),
                    ]
                    .into(),
                ),
                false,
            )
            .with_metadata(HashMap::from([("packed".into(), "true".into())])),
        ]);
        let schema = LanceSchema::try_from(&arrow_schema).unwrap();
        assert!(schema.fields[0].is_packed_struct());
        let field_ids = schema.fields[0]
            .children
            .iter()
            .map(|child| child.id)
            .collect();
        let manifest = Manifest::new(
            schema,
            Arc::new(vec![Fragment {
                files: vec![DataFile::new(
                    "separate-children.lance",
                    field_ids,
                    vec![0, 1],
                    ConcreteFileVersion::V2_1,
                    None,
                    None,
                )],
                ..Fragment::new(0)
            }]),
            DataStorageFormat::new(ConcreteFileVersion::V2_1),
            Default::default(),
        );

        let projected = crate::format::plan_drop_columns(&manifest, &["s.a"]).unwrap();
        validate_operation(
            Some(&manifest),
            &Operation::Project {
                schema: projected,
                preserves_nullability: true,
            },
        )
        .unwrap();
    }

    #[test]
    fn test_merge_fragments_valid() {
        // Create a simple schema for testing
        let schema = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("name", DataType::Utf8, false),
        ]);

        // Create original fragments
        let original_fragments = vec![Fragment::new(1), Fragment::new(2), Fragment::new(3)];

        // Create a manifest with original fragments
        let manifest = Manifest::new(
            LanceSchema::try_from(&schema).unwrap(),
            Arc::new(original_fragments),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );

        // Test 1: Empty fragments should fail
        let empty_fragments = vec![];
        let result = merge_fragments_valid(&manifest, &empty_fragments);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("reduced fragment count")
        );

        // Test 2: Missing original fragments should fail
        let missing_fragments = vec![
            Fragment::new(1),
            Fragment::new(2),
            // Fragment 3 is missing
            Fragment::new(4), // New fragment
        ];
        let result = merge_fragments_valid(&manifest, &missing_fragments);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("missing original fragments")
        );

        // Test 3: Reduced fragment count should fail
        let reduced_fragments = vec![
            Fragment::new(1),
            Fragment::new(2),
            // Fragment 3 is missing, no new fragments added
        ];
        let result = merge_fragments_valid(&manifest, &reduced_fragments);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("reduced fragment count")
        );

        // Test 4: Valid merge with all original fragments plus new ones should succeed
        let valid_fragments = vec![
            Fragment::new(1),
            Fragment::new(2),
            Fragment::new(3),
            Fragment::new(4), // New fragment
            Fragment::new(5), // Another new fragment
        ];
        let result = merge_fragments_valid(&manifest, &valid_fragments);
        assert!(result.is_ok());

        // Test 5: Same fragments (no new ones) should succeed
        let same_fragments = vec![Fragment::new(1), Fragment::new(2), Fragment::new(3)];
        let result = merge_fragments_valid(&manifest, &same_fragments);
        assert!(result.is_ok());
    }

    fn one_field_schema() -> LanceSchema {
        LanceSchema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::Int32,
            true,
        )]))
        .unwrap()
    }

    fn fragment_with_file_fields(id: u64, path: &str, fields: Vec<i32>) -> Fragment {
        let mut fragment = Fragment::new(id);
        fragment
            .files
            .push(DataFile::new_legacy_from_fields(path, fields, None));
        fragment
    }

    fn manifest_with_file_fields(schema: LanceSchema, fields: Vec<i32>) -> Manifest {
        Manifest::new(
            schema,
            Arc::new(vec![fragment_with_file_fields(0, "f.lance", fields)]),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        )
    }

    #[test]
    fn test_modern_valid_rejects_missing_non_nullable_field() {
        // Schema: id (NOT NULL, id=0), c (NOT NULL, id=1).
        let schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("c", DataType::Boolean, false),
        ]))
        .unwrap();

        // A V2 file that physically stores only "id" (column 0) omits the
        // non-nullable "c" -> commit must be rejected.
        let missing = DataFile::new(
            "f.lance",
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
            None,
        );
        let mut frag = Fragment::new(0);
        frag.files.push(missing);
        let err = schema_fragments_modern_valid(&schema, std::slice::from_ref(&frag)).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("non-nullable field") && msg.contains("\"c\""),
            "unexpected error: {msg}"
        );

        // Storing both columns is accepted.
        let full = DataFile::new(
            "f.lance",
            vec![0, 1],
            vec![0, 1],
            ConcreteFileVersion::V2_0,
            None,
            None,
        );
        let mut ok = Fragment::new(0);
        ok.files.push(full);
        schema_fragments_modern_valid(&schema, &[ok]).unwrap();
    }

    #[test]
    fn test_modern_valid_allows_missing_nullable_field() {
        // Schema: id (NOT NULL, id=0), opt (nullable, id=1).
        let schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("opt", DataType::Int32, true),
        ]))
        .unwrap();

        // Omitting a nullable column is the subschema-insert contract (#3041).
        let file = DataFile::new(
            "f.lance",
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
            None,
        );
        let mut frag = Fragment::new(0);
        frag.files.push(file);
        schema_fragments_modern_valid(&schema, &[frag]).unwrap();
    }

    #[test]
    fn test_modern_valid_packed_struct() {
        // A packed struct maps to a single physical column that carries its whole
        // subtree, so storing only the parent column must NOT reject the
        // non-nullable child.
        let schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new(
                "p",
                DataType::Struct(vec![ArrowField::new("x", DataType::Int32, false)].into()),
                false,
            )
            .with_metadata(HashMap::from([("packed".to_string(), "true".to_string())])),
        ]))
        .unwrap();
        assert!(schema.fields[0].is_packed_struct());
        let p_id = schema.fields[0].id;

        let file = DataFile::new(
            "packed.lance",
            vec![p_id],
            vec![0],
            ConcreteFileVersion::V2_1,
            None,
            None,
        );
        let mut fragment = Fragment::new(0);
        fragment.files.push(file);
        schema_fragments_modern_valid(&schema, &[fragment]).unwrap();
    }

    #[rstest::rstest]
    #[case::all_fields(vec![vec![0, 2, 3]], true, None)]
    #[case::missing_required_column(vec![vec![2, 3]], true, Some("id"))]
    #[case::missing_required_child(vec![vec![0, 3]], false, Some("required"))]
    #[case::missing_required_child_under_nullable_parent(vec![vec![0, 3]], true, Some("required"))]
    #[case::missing_nullable_child(vec![vec![0, 2]], true, None)]
    #[case::missing_nullable_parent(vec![vec![0]], true, None)]
    #[case::missing_required_parent(vec![vec![0]], false, Some("value"))]
    #[case::split_files(vec![vec![0, 2], vec![3]], true, None)]
    #[case::empty_fragment(vec![], true, Some("id"))]
    fn test_modern_output_field_coverage(
        #[case] file_fields: Vec<Vec<i32>>,
        #[case] parent_nullable: bool,
        #[case] missing_field: Option<&str>,
        #[values(false, true)] rewrite: bool,
        #[values(
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
    ) {
        // A non-nullable struct child is required whenever its parent container
        // is present, so coverage comes from the files' physical schema.
        let schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new(
                "value",
                DataType::Struct(
                    vec![
                        ArrowField::new("required", DataType::Int32, false),
                        ArrowField::new("optional", DataType::Int32, true),
                    ]
                    .into(),
                ),
                parent_nullable,
            ),
        ]))
        .unwrap();
        let make_file = |file_schema: &LanceSchema| {
            let (fields, column_indices) =
                lance_file::versions::data_file_columns(version, file_schema);
            DataFile::new("data.lance", fields, column_indices, version, None, None)
        };
        let complete = |id| Fragment {
            files: vec![make_file(&schema)],
            ..Fragment::new(id)
        };
        let inputs = [complete(0), complete(1)];
        let mut partial = Fragment::new(3);
        partial.files = file_fields
            .iter()
            .map(|fields| make_file(&schema.project_by_ids(fields, false)))
            .collect();
        let outputs = vec![complete(2), partial];
        let operation = if rewrite {
            Operation::Rewrite {
                groups: inputs
                    .iter()
                    .zip(outputs)
                    .map(|(old, new)| crate::transaction::RewriteGroup {
                        old_fragments: vec![old.clone()],
                        new_fragments: vec![new],
                    })
                    .collect(),
                rewritten_indices: vec![],
                frag_reuse_index: None,
            }
        } else {
            Operation::Append { fragments: outputs }
        };
        let manifest = Manifest::new(
            schema,
            Arc::new(inputs.into()),
            DataStorageFormat::new(version),
            HashMap::new(),
        );
        let result = validate_operation(Some(&manifest), &operation);
        if let Some(missing_field) = missing_field {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            let message = error.to_string();
            assert!(message.contains("Fragment 3"), "{message}");
            assert!(message.contains(missing_field), "{message}");
        } else {
            result.unwrap();
        }
    }

    #[rstest::rstest]
    fn test_modern_valid_present_nullable_containers(
        #[values(
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3
        )]
        version: ConcreteFileVersion,
    ) {
        let make_file = |file_schema: &LanceSchema| {
            let (fields, column_indices) =
                lance_file::versions::data_file_columns(version, file_schema);
            DataFile::new("data.lance", fields, column_indices, version, None, None)
        };
        let validate_subset = |schema: &LanceSchema, ids: &[i32]| {
            let mut fragment = Fragment::new(1);
            fragment
                .files
                .push(make_file(&schema.project_by_ids(ids, false)));
            schema_fragments_modern_valid(schema, &[fragment])
        };

        // List<Struct { a: nullable, b: NOT NULL }> for all list/item nullability pairs.
        for list_nullable in [true, false] {
            for item_nullable in [true, false] {
                let schema = LanceSchema::try_from(&ArrowSchema::new(vec![
                    ArrowField::new("id", DataType::Int32, false),
                    ArrowField::new(
                        "items",
                        DataType::List(Arc::new(ArrowField::new(
                            "item",
                            DataType::Struct(
                                vec![
                                    ArrowField::new("a", DataType::Int32, true),
                                    ArrowField::new("b", DataType::Int32, false),
                                ]
                                .into(),
                            ),
                            item_nullable,
                        ))),
                        list_nullable,
                    ),
                ]))
                .unwrap();
                let id = schema.fields[0].id;
                let a = schema.fields[1].children[0].children[0].id;
                let b = schema.fields[1].children[0].children[1].id;

                let err = validate_subset(&schema, &[id, a]).unwrap_err();
                assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
                assert!(err.to_string().contains("\"b\""), "{err}");
                validate_subset(&schema, &[id, a, b]).unwrap();
                if list_nullable {
                    validate_subset(&schema, &[id]).unwrap();
                } else {
                    let err = validate_subset(&schema, &[id]).unwrap_err();
                    assert!(err.to_string().contains("\"items\""), "{err}");
                }
            }
        }

        // LargeList<Struct { a: nullable, b: NOT NULL }>.
        let large_list_schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new(
                "items",
                DataType::LargeList(Arc::new(ArrowField::new(
                    "item",
                    DataType::Struct(
                        vec![
                            ArrowField::new("a", DataType::Int32, true),
                            ArrowField::new("b", DataType::Int32, false),
                        ]
                        .into(),
                    ),
                    true,
                ))),
                true,
            ),
        ]))
        .unwrap();
        let id = large_list_schema.fields[0].id;
        let a = large_list_schema.fields[1].children[0].children[0].id;
        let b = large_list_schema.fields[1].children[0].children[1].id;
        validate_subset(&large_list_schema, &[id]).unwrap();
        let err = validate_subset(&large_list_schema, &[id, a]).unwrap_err();
        assert!(err.to_string().contains("\"b\""), "{err}");
        validate_subset(&large_list_schema, &[id, a, b]).unwrap();

        // Map<Utf8, Int32>: absent nullable map is allowed; value without key is rejected.
        let entries = ArrowField::new(
            "entries",
            DataType::Struct(
                vec![
                    ArrowField::new("key", DataType::Utf8, false),
                    ArrowField::new("value", DataType::Int32, true),
                ]
                .into(),
            ),
            false,
        );
        let map_schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("m", DataType::Map(Arc::new(entries), false), true),
        ]))
        .unwrap();
        let id = map_schema.fields[0].id;
        let key = map_schema.fields[1].children[0].children[0].id;
        let val = map_schema.fields[1].children[0].children[1].id;
        validate_subset(&map_schema, &[id]).unwrap();
        let err = validate_subset(&map_schema, &[id, val]).unwrap_err();
        assert!(err.to_string().contains("\"key\""), "{err}");
        validate_subset(&map_schema, &[id, key, val]).unwrap();

        // Map<Utf8, Struct(nullable) { x: nullable, y: NOT NULL }>.
        let entries_struct = ArrowField::new(
            "entries",
            DataType::Struct(
                vec![
                    ArrowField::new("key", DataType::Utf8, false),
                    ArrowField::new(
                        "value",
                        DataType::Struct(
                            vec![
                                ArrowField::new("x", DataType::Int32, true),
                                ArrowField::new("y", DataType::Int32, false),
                            ]
                            .into(),
                        ),
                        true,
                    ),
                ]
                .into(),
            ),
            false,
        );
        let map_struct_schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("m", DataType::Map(Arc::new(entries_struct), false), true),
        ]))
        .unwrap();
        let id = map_struct_schema.fields[0].id;
        let key = map_struct_schema.fields[1].children[0].children[0].id;
        let x = map_struct_schema.fields[1].children[0].children[1].children[0].id;
        let y = map_struct_schema.fields[1].children[0].children[1].children[1].id;
        validate_subset(&map_struct_schema, &[id, key]).unwrap();
        let err = validate_subset(&map_struct_schema, &[id, key, x]).unwrap_err();
        assert!(err.to_string().contains("\"y\""), "{err}");
        validate_subset(&map_struct_schema, &[id, key, x, y]).unwrap();

        // Nested Struct(nullable) { a: nullable, t: Struct(nullable) { c: NOT NULL, d: nullable } }.
        let nested_schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new(
                "s",
                DataType::Struct(
                    vec![
                        ArrowField::new("a", DataType::Int32, true),
                        ArrowField::new(
                            "t",
                            DataType::Struct(
                                vec![
                                    ArrowField::new("c", DataType::Int32, false),
                                    ArrowField::new("d", DataType::Int32, true),
                                ]
                                .into(),
                            ),
                            true,
                        ),
                    ]
                    .into(),
                ),
                true,
            ),
        ]))
        .unwrap();
        let id = nested_schema.fields[0].id;
        let a = nested_schema.fields[1].children[0].id;
        let c = nested_schema.fields[1].children[1].children[0].id;
        let d = nested_schema.fields[1].children[1].children[1].id;
        validate_subset(&nested_schema, &[id, a]).unwrap();
        let err = validate_subset(&nested_schema, &[id, a, d]).unwrap_err();
        assert!(err.to_string().contains("\"c\""), "{err}");
        validate_subset(&nested_schema, &[id, a, c, d]).unwrap();

        // Nullable Blob v2 under existing nullable Struct { a: nullable, blob: BlobV2(nullable) }.
        let blob_field = ArrowField::new(
            "blob",
            lance_core::datatypes::BLOB_V2_DESC_TYPE.clone(),
            true,
        )
        .with_metadata(HashMap::from([
            (lance_arrow::BLOB_META_KEY.to_string(), "true".to_string()),
            (
                ARROW_EXT_NAME_KEY.to_string(),
                lance_arrow::BLOB_V2_EXT_NAME.to_string(),
            ),
        ]));
        let blob_schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new(
                "s",
                DataType::Struct(
                    vec![ArrowField::new("a", DataType::Int32, true), blob_field].into(),
                ),
                true,
            ),
        ]))
        .unwrap();
        let id = blob_schema.fields[0].id;
        let a = blob_schema.fields[1].children[0].id;
        validate_subset(&blob_schema, &[id, a]).unwrap();
    }

    #[rstest::rstest]
    #[case::v2_0(ConcreteFileVersion::V2_0, vec![0, 1, 2])]
    #[case::v2_1(ConcreteFileVersion::V2_1, vec![0, -1, 1])]
    fn test_modern_rejects_structural_header_without_child(
        #[case] version: ConcreteFileVersion,
        #[case] columns: Vec<i32>,
    ) {
        // id(0), p(1){ x(2) NOT NULL, y(3) NULL } NOT NULL
        let schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new(
                "p",
                DataType::Struct(
                    vec![
                        ArrowField::new("x", DataType::Int32, false),
                        ArrowField::new("y", DataType::Int32, true),
                    ]
                    .into(),
                ),
                false,
            ),
        ]))
        .unwrap();
        // The file stores id, the struct header, and p.y -- but NOT required p.x.
        // A bare structural header (V2.0) or retained id (V2.1 column_index=-1)
        // must not count as coverage of its children.
        let file = DataFile::new("partial.lance", vec![0, 1, 3], columns, version, None, None);
        assert!(!schema.fields[1].is_packed_struct());
        assert!(file.schema(&schema).field_by_id(2).is_none());
        let mut fragment = Fragment::new(0);
        fragment.physical_rows = Some(1);
        fragment.files.push(file);
        let manifest = Manifest::new(
            schema,
            Arc::new(vec![]),
            DataStorageFormat::new(version),
            HashMap::new(),
        );
        let operation = Operation::Append {
            fragments: vec![fragment],
        };
        let err = validate_operation(Some(&manifest), &operation).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("\"x\""), "{err}");
    }

    #[test]
    fn test_modern_rejects_placeholder_container() {
        // id(0), p(1){ optional(2) NULL } NOT NULL
        let schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new(
                "p",
                DataType::Struct(vec![ArrowField::new("optional", DataType::Int32, true)].into()),
                false,
            ),
        ]))
        .unwrap();
        // p(1) is retained only as a placeholder (column_index=-1) and 99 is an
        // obsolete id; DataFile::schema omits p, so the NOT NULL container has no
        // physical data and must be rejected.
        let file = DataFile::new(
            "retained.lance",
            vec![0, 1, 99],
            vec![0, -1, 1],
            ConcreteFileVersion::V2_1,
            None,
            None,
        );
        assert!(file.schema(&schema).field_by_id(1).is_none());
        let mut fragment = Fragment::new(0);
        fragment.physical_rows = Some(1);
        fragment.files.push(file);
        let err = schema_fragments_modern_valid(&schema, &[fragment]).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("\"p\""), "{err}");
    }

    fn activated_manifest() -> Manifest {
        let schema = one_field_schema();
        let mut manifest = manifest_with_file_fields(schema, vec![0]);
        manifest.activate_non_reusable_field_ids();
        manifest
    }

    #[test]
    fn non_reusable_field_ids_allow_reserved_ids_above_high_water_mark() {
        let mut manifest = activated_manifest();
        manifest.max_allocated_field_id = Some(5);
        let mut schema = manifest.schema.clone();
        let mut new_field =
            LanceCoreField::try_from(&ArrowField::new("b", DataType::Int32, true)).unwrap();
        new_field.id = 6;
        schema.fields.push(new_field);
        let valid = Operation::Project {
            schema: schema.clone(),
            preserves_nullability: true,
        };
        validate_operation(Some(&manifest), &valid).unwrap();

        schema.fields.last_mut().unwrap().id = 7;
        let reserved = Operation::Project {
            schema: schema.clone(),
            preserves_nullability: true,
        };
        validate_operation(Some(&manifest), &reserved).unwrap();

        schema.fields.last_mut().unwrap().id = 5;
        let reused = Operation::Project {
            schema,
            preserves_nullability: true,
        };
        let err = validate_operation(Some(&manifest), &reused).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(
            err.to_string()
                .contains("greater than the high-water mark 5"),
            "{err}"
        );
    }

    #[test]
    fn non_reusable_field_ids_require_fresh_identity_for_type_replacement() {
        let manifest = activated_manifest();
        let mut schema = manifest.schema.clone();
        schema.fields[0].logical_type = LogicalType::try_from(&DataType::Float32).unwrap();
        let operation = Operation::Project {
            schema,
            preserves_nullability: true,
        };

        let err = validate_operation(Some(&manifest), &operation).unwrap_err();

        assert!(err.to_string().contains("type replacement"), "{err}");
    }

    #[test]
    fn non_reusable_field_ids_reject_overwrite_with_existing_ids() {
        let manifest = activated_manifest();
        let schema = manifest.schema.clone();
        let operation = Operation::Overwrite {
            fragments: vec![fragment_with_file_fields(0, "new.lance", vec![0])],
            schema,
            config_upsert_values: None,
            initial_bases: None,
        };

        for err in [
            validate_operation(Some(&manifest), &operation).unwrap_err(),
            validate_non_reusable_field_id_transition(&manifest, &manifest, &operation)
                .unwrap_err(),
        ] {
            assert!(matches!(err, Error::InvalidInput { .. }));
            assert!(
                err.to_string()
                    .contains("greater than the high-water mark 0")
            );
        }
    }

    #[test]
    fn resolve_new_table_overwrite_keeps_supplied_field_ids() {
        let mut schema = one_field_schema();
        schema.fields[0].id = 5;
        let mut operation = Operation::Overwrite {
            fragments: vec![fragment_with_file_fields(0, "new.lance", vec![5])],
            schema,
            config_upsert_values: None,
            initial_bases: None,
        };

        resolve_arrow_field_ids(None, &mut operation).unwrap();

        let Operation::Overwrite {
            schema, fragments, ..
        } = operation
        else {
            unreachable!();
        };
        assert_eq!(schema.fields[0].id, 5);
        assert_eq!(fragments[0].files[0].fields.as_ref(), &[5]);
    }

    #[test]
    fn canonicalize_overwrite_remaps_hostile_arrow_field_ids() {
        let manifest = activated_manifest();
        let mut schema = one_field_schema();
        schema.fields[0].id = i32::MAX;
        let mut operation = Operation::Overwrite {
            fragments: vec![fragment_with_file_fields(0, "new.lance", vec![i32::MAX])],
            schema,
            config_upsert_values: None,
            initial_bases: None,
        };

        canonicalize_non_reusable_field_ids(Some(&manifest), &mut operation, None).unwrap();

        let Operation::Overwrite {
            schema, fragments, ..
        } = operation
        else {
            unreachable!();
        };
        assert_eq!(schema.fields[0].id, 1);
        assert_eq!(fragments[0].files[0].fields.as_ref(), &[1]);
    }

    #[rstest::rstest]
    #[case::last_id(i32::MAX - 1)]
    #[case::exhausted(i32::MAX)]
    fn overwrite_cannot_keep_existing_ids_to_avoid_exhaustion(#[case] max_id: i32) {
        let mut manifest = activated_manifest();
        manifest.max_allocated_field_id = Some(max_id);
        let mut operation = Operation::Overwrite {
            schema: manifest.schema.clone(),
            fragments: vec![],
            config_upsert_values: None,
            initial_bases: None,
        };
        let result = canonicalize_non_reusable_field_ids(Some(&manifest), &mut operation, None);
        if max_id == i32::MAX {
            let err = result.unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }));
            assert!(err.to_string().contains("IDs are exhausted"));
        } else {
            result.unwrap();
            let Operation::Overwrite { schema, .. } = operation else {
                unreachable!();
            };
            assert_eq!(schema.fields[0].id, i32::MAX);
        }
    }

    fn int_schema(names: &[&str]) -> LanceSchema {
        let fields = names
            .iter()
            .map(|name| ArrowField::new(*name, DataType::Int32, true))
            .collect::<Vec<_>>();
        LanceSchema::try_from(&ArrowSchema::new(fields)).unwrap()
    }

    /// A table whose live columns are `columns`, given as `(name, field id)`.
    fn table_with_columns(columns: &[(&str, i32)], non_reusable: bool) -> Manifest {
        let mut schema = int_schema(&columns.iter().map(|(name, _)| *name).collect::<Vec<_>>());
        for (field, (_, id)) in schema.fields.iter_mut().zip(columns) {
            field.id = *id;
        }
        let ids = columns.iter().map(|(_, id)| *id).collect();
        let mut manifest = manifest_with_file_fields(schema, ids);
        if non_reusable {
            manifest.activate_non_reusable_field_ids();
        }
        manifest
    }

    fn resolve_overwrite(
        manifest: &Manifest,
        mut schema: LanceSchema,
        file_fields: Vec<i32>,
    ) -> Result<(LanceSchema, Vec<i32>)> {
        for field in &mut schema.fields {
            clear_field_ids(field);
        }
        let mut fragment = fragment_with_file_fields(0, "new.lance", file_fields);
        (
            fragment.files[0].file_major_version,
            fragment.files[0].file_minor_version,
        ) = ConcreteFileVersion::V2_0.to_data_file_numbers();
        let mut operation = Operation::Overwrite {
            fragments: vec![fragment],
            schema,
            config_upsert_values: None,
            initial_bases: None,
        };
        resolve_arrow_field_ids(Some(manifest), &mut operation)?;
        let Operation::Overwrite {
            schema, fragments, ..
        } = operation
        else {
            unreachable!();
        };
        Ok((schema, fragments[0].files[0].fields.to_vec()))
    }

    /// Fragments staged in append mode carry the table's IDs. Each stored
    /// column must resolve to the column of the same name in the new schema.
    #[rstest::rstest]
    #[case::same_layout(&[("a", 0), ("b", 1)], &["a", "b"])]
    #[case::reordered(&[("a", 0), ("b", 1)], &["b", "a"])]
    #[case::earlier_column_dropped(&[("b", 1), ("c", 2)], &["b", "c"])]
    #[case::first_column_cast(&[("a", 3), ("b", 1)], &["a", "b"])]
    #[case::subset(&[("a", 0), ("b", 1)], &["b"])]
    fn overwrite_matches_append_staged_fragments_by_name(
        #[case] table: &[(&str, i32)],
        #[case] columns: &[&str],
        #[values(false, true)] non_reusable: bool,
    ) {
        let manifest = table_with_columns(table, non_reusable);
        let staged = columns
            .iter()
            .map(|column| manifest.schema.field(column).unwrap().id)
            .collect();

        let (schema, file_fields) =
            resolve_overwrite(&manifest, int_schema(columns), staged).unwrap();

        let stored = file_fields
            .iter()
            .map(|id| schema.field_by_id(*id).unwrap().name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(stored, columns);
    }

    #[rstest::rstest]
    fn overwrite_keeps_fragments_numbered_by_the_new_schema(
        #[values(false, true)] non_reusable: bool,
    ) {
        let manifest = table_with_columns(&[("b", 0), ("a", 1)], non_reusable);

        // Written in overwrite mode: `a` is 0 and `b` is 1 in the files.
        let (schema, file_fields) =
            resolve_overwrite(&manifest, int_schema(&["a", "b"]), vec![0, 1]).unwrap();

        let stored = file_fields
            .iter()
            .map(|id| schema.field_by_id(*id).unwrap().name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(stored, ["a", "b"]);
    }

    #[test]
    fn overwrite_matches_reordered_struct_children_by_name() {
        let schema = |children: [&str; 2]| {
            let children = children.map(|name| ArrowField::new(name, DataType::Int32, true));
            LanceSchema::try_from(&ArrowSchema::new(vec![ArrowField::new(
                "s",
                DataType::Struct(children.to_vec().into()),
                true,
            )]))
            .unwrap()
        };
        let manifest = manifest_with_file_fields(schema(["x", "y"]), vec![0, 1, 2]);

        let (_, file_fields) =
            resolve_overwrite(&manifest, schema(["y", "x"]), vec![0, 2, 1]).unwrap();

        assert_eq!(file_fields, [0, 1, 2]);
    }

    #[test]
    fn overwrite_rejects_partial_fragment_with_two_readings() {
        let manifest = table_with_columns(&[("a", 0), ("b", 1)], false);

        // ID 1 is `b` in the table but `a` in the new schema.
        let err = resolve_overwrite(&manifest, int_schema(&["b", "a"]), vec![1]).unwrap_err();

        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains("ambiguous field IDs"), "{err}");
    }

    /// `merge_columns` on a table whose column 0 was dropped: the first file still
    /// lists the dropped column, and the second has a new ID.
    #[test]
    fn overwrite_rejects_fragment_mixing_table_and_unknown_ids() {
        let manifest = table_with_columns(&[("b", 1)], false);

        let err = resolve_overwrite(&manifest, int_schema(&["b", "c"]), vec![0, 1, 2]).unwrap_err();

        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string().contains("not in the overwrite schema"),
            "{err}"
        );
    }

    #[test]
    fn canonicalize_overwrite_remaps_standalone_fragment_field_ids() {
        let manifest = activated_manifest();
        let mut schema = one_field_schema();
        schema.fields[0].id = -1;
        let mut operation = Operation::Overwrite {
            fragments: vec![fragment_with_file_fields(0, "new.lance", vec![0])],
            schema,
            config_upsert_values: None,
            initial_bases: None,
        };

        resolve_arrow_field_ids(Some(&manifest), &mut operation).unwrap();

        let Operation::Overwrite {
            schema, fragments, ..
        } = operation
        else {
            unreachable!();
        };
        assert_eq!(schema.fields[0].id, 1);
        assert_eq!(fragments[0].files[0].fields.as_ref(), &[1]);
    }

    #[rstest::rstest]
    fn canonicalize_overwrite_retry_assigns_all_ids_above_latest_mark(
        #[values(false, true)] replace: bool,
    ) {
        let read = activated_manifest();
        let mut staged = read.schema.clone();
        let mut new_field = Field::new_arrow("new_column", DataType::Int32, true).unwrap();
        new_field.id = 1;
        staged.fields.push(new_field.clone());
        let mut latest_schema = read.schema.clone();
        if replace {
            latest_schema.fields.clear();
        }
        new_field.name = "concurrent_column".to_string();
        latest_schema.fields.push(new_field);
        let latest_ids = latest_schema.field_ids().into_iter().collect();
        let mut latest = manifest_with_file_fields(latest_schema, latest_ids);
        latest.activate_non_reusable_field_ids();
        let mut operation = Operation::Overwrite {
            schema: staged,
            fragments: vec![fragment_with_file_fields(0, "new.lance", vec![0, 1])],
            config_upsert_values: None,
            initial_bases: None,
        };

        canonicalize_non_reusable_field_ids(Some(&latest), &mut operation, Some(&read.schema))
            .unwrap();
        validate_operation(Some(&latest), &operation).unwrap();

        let Operation::Overwrite {
            schema, fragments, ..
        } = operation
        else {
            unreachable!();
        };
        assert_eq!(
            schema
                .fields
                .iter()
                .map(|field| field.id)
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
        assert_eq!(fragments[0].files[0].fields.as_ref(), &[2, 3]);
        assert_eq!(schema.fields[1].name, "new_column");
    }

    #[test]
    fn canonicalize_raw_arrow_overwrite_assigns_new_ids_in_schema_order() {
        let schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
        ]))
        .unwrap();
        let mut manifest = manifest_with_file_fields(schema, vec![0, 1]);
        manifest.activate_non_reusable_field_ids();
        let mut raw_schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("b", DataType::Int32, true),
            ArrowField::new("a", DataType::Int32, true),
        ]))
        .unwrap();
        raw_schema
            .metadata
            .insert("source".to_string(), "user metadata".to_string());
        let mut operation = Operation::Overwrite {
            fragments: vec![],
            schema: raw_schema,
            config_upsert_values: None,
            initial_bases: None,
        };

        resolve_arrow_field_ids(Some(&manifest), &mut operation).unwrap();

        let Operation::Overwrite { schema, .. } = operation else {
            unreachable!();
        };
        assert_eq!(schema.field("b").unwrap().id, 2);
        assert_eq!(schema.field("a").unwrap().id, 3);
        assert_eq!(schema.metadata.get("source").unwrap(), "user metadata");
    }

    #[rstest::rstest]
    #[case::canonical_ids([1, 2])]
    #[case::duplicate_arrow_metadata([42, 42])]
    fn canonicalize_overwrite_preserves_already_canonical_fragment_field_ids(
        #[case] input_ids: [i32; 2],
    ) {
        let manifest = activated_manifest();
        let mut schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("b", DataType::Int32, true),
            ArrowField::new("c", DataType::Int32, true),
        ]))
        .unwrap();
        schema.fields[0].id = input_ids[0];
        schema.fields[1].id = input_ids[1];
        let mut operation = Operation::Overwrite {
            fragments: vec![fragment_with_file_fields(0, "new.lance", vec![1, 2])],
            schema,
            config_upsert_values: None,
            initial_bases: None,
        };

        resolve_arrow_field_ids(Some(&manifest), &mut operation).unwrap();

        let Operation::Overwrite {
            schema, fragments, ..
        } = operation
        else {
            unreachable!();
        };
        assert_eq!(
            schema
                .fields_pre_order()
                .map(|field| field.id)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(fragments[0].files[0].fields.as_ref(), &[1, 2]);
    }

    #[test]
    fn canonicalize_overwrite_uses_one_raw_namespace_for_split_files() {
        let manifest = activated_manifest();
        let mut schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("b", DataType::Int32, true),
            ArrowField::new("c", DataType::Int32, true),
        ]))
        .unwrap();
        for field in &mut schema.fields {
            field.id = -1;
        }
        let mut fragment = fragment_with_file_fields(0, "b.lance", vec![0]);
        fragment
            .files
            .push(DataFile::new_legacy_from_fields("c.lance", vec![1], None));
        let mut operation = Operation::Overwrite {
            fragments: vec![fragment],
            schema,
            config_upsert_values: None,
            initial_bases: None,
        };

        resolve_arrow_field_ids(Some(&manifest), &mut operation).unwrap();

        let Operation::Overwrite {
            schema, fragments, ..
        } = operation
        else {
            unreachable!();
        };
        assert_eq!(
            schema
                .fields_pre_order()
                .map(|field| field.id)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(fragments[0].files[0].fields.as_ref(), &[1]);
        assert_eq!(fragments[0].files[1].fields.as_ref(), &[2]);
    }

    /// The files already use the replacement IDs (`b`=1, `c`=2) but the schema
    /// supplies them swapped, so remapping would swap the columns.
    #[test]
    fn canonicalize_overwrite_rejects_supplied_ids_that_permute_written_ones() {
        let manifest = activated_manifest();
        let mut schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("b", DataType::Int32, true),
            ArrowField::new("c", DataType::Int32, true),
        ]))
        .unwrap();
        schema.fields[0].id = 2;
        schema.fields[1].id = 1;
        let mut operation = Operation::Overwrite {
            fragments: vec![fragment_with_file_fields(0, "new.lance", vec![1, 2])],
            schema,
            config_upsert_values: None,
            initial_bases: None,
        };

        let err =
            canonicalize_non_reusable_field_ids(Some(&manifest), &mut operation, None).unwrap_err();

        assert!(err.to_string().contains("ambiguous"), "{err}");
    }

    #[test]
    fn canonicalize_overwrite_rejects_ambiguous_raw_field_ids() {
        let manifest = activated_manifest();
        let mut schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("b", DataType::Int32, true),
            ArrowField::new("c", DataType::Int32, true),
        ]))
        .unwrap();
        schema.fields[0].id = 2;
        schema.fields[1].id = 1;
        let mut operation = Operation::Overwrite {
            fragments: vec![fragment_with_file_fields(0, "new.lance", vec![2, 1])],
            schema,
            config_upsert_values: None,
            initial_bases: None,
        };

        let err = resolve_arrow_field_ids(Some(&manifest), &mut operation).unwrap_err();

        assert!(err.to_string().contains("ambiguous field IDs"));
    }

    #[test]
    fn canonicalize_raw_arrow_project_rejects_unmatched_field() {
        let manifest = activated_manifest();
        let mut schema = one_field_schema();
        schema.fields[0].name = "renamed".to_string();
        schema.fields[0].id = -1;
        let mut operation = Operation::Project {
            schema,
            preserves_nullability: true,
        };

        let err = resolve_arrow_field_ids(Some(&manifest), &mut operation).unwrap_err();

        assert!(err.to_string().contains("writes no data"), "{err}");
    }

    #[test]
    fn canonicalize_raw_arrow_project_preserves_explicit_existing_identity() {
        let manifest = activated_manifest();
        let mut schema = one_field_schema();
        schema.fields[0].name = "renamed".to_string();
        let mut operation = Operation::Project {
            schema,
            preserves_nullability: true,
        };

        resolve_arrow_field_ids(Some(&manifest), &mut operation).unwrap();

        let Operation::Project { schema, .. } = operation else {
            unreachable!();
        };
        assert_eq!(schema.fields[0].name, "renamed");
        assert_eq!(schema.fields[0].id, 0);
    }

    #[test]
    fn canonicalize_raw_arrow_schema_for_legacy_dataset() {
        let manifest = manifest_with_file_fields(one_field_schema(), vec![0]);
        let mut schema = one_field_schema();
        schema.fields[0].id = -1;
        let mut operation = Operation::Project {
            schema,
            preserves_nullability: true,
        };

        resolve_arrow_field_ids(Some(&manifest), &mut operation).unwrap();

        let Operation::Project { schema, .. } = operation else {
            unreachable!();
        };
        assert_eq!(schema.fields[0].id, 0);
        assert!(schema.metadata.is_empty());
    }

    #[test]
    fn canonicalize_merge_preserves_identity_for_physical_rewrite() {
        let mut manifest = activated_manifest();
        Arc::make_mut(&mut manifest.fragments).push(fragment_with_file_fields(
            1,
            "retained.lance",
            vec![0],
        ));
        let rewritten_fragment = fragment_with_file_fields(0, "replacement.lance", vec![0]);
        let mut operation = Operation::Merge {
            fragments: vec![rewritten_fragment, manifest.fragments[1].clone()],
            schema: manifest.schema.clone(),
            preserves_nullability: true,
        };

        canonicalize_non_reusable_field_ids(Some(&manifest), &mut operation, None).unwrap();

        let Operation::Merge {
            schema, fragments, ..
        } = operation
        else {
            unreachable!();
        };
        assert_eq!(schema.fields[0].id, 0);
        assert_eq!(fragments[0].files[0].fields.as_ref(), &[0]);
        assert_eq!(fragments[1].files[0].fields.as_ref(), &[0]);
        validate_operation(
            Some(&manifest),
            &Operation::Merge {
                fragments,
                schema,
                preserves_nullability: true,
            },
        )
        .unwrap();
    }

    #[test]
    fn canonicalize_merge_allocates_fresh_identity_for_overlaid_column() {
        let manifest = activated_manifest();
        let mut merged_fragment = manifest.fragments[0].clone();
        merged_fragment.files.push(DataFile::new_legacy_from_fields(
            "replacement.lance",
            vec![0],
            None,
        ));
        let mut operation = Operation::Merge {
            fragments: vec![merged_fragment],
            schema: manifest.schema.clone(),
            preserves_nullability: true,
        };

        canonicalize_non_reusable_field_ids(Some(&manifest), &mut operation, None).unwrap();

        let Operation::Merge {
            schema, fragments, ..
        } = operation
        else {
            unreachable!();
        };
        assert_eq!(schema.fields[0].id, 1);
        assert_eq!(fragments[0].files[0].fields.as_ref(), &[0]);
        assert_eq!(fragments[0].files[1].fields.as_ref(), &[1]);
    }

    #[test]
    fn canonicalize_merge_rejects_ambiguous_raw_field_ids() {
        let manifest = activated_manifest();
        let mut schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
            ArrowField::new("c", DataType::Int32, true),
        ]))
        .unwrap();
        schema.fields[0].id = 0;
        schema.fields[1].id = 2;
        schema.fields[2].id = 1;
        let mut merged_fragment = manifest.fragments[0].clone();
        merged_fragment.files.push(DataFile::new_legacy_from_fields(
            "new.lance",
            vec![1, 2],
            None,
        ));
        let mut operation = Operation::Merge {
            fragments: vec![merged_fragment],
            schema,
            preserves_nullability: true,
        };

        let err = resolve_arrow_field_ids(Some(&manifest), &mut operation).unwrap_err();

        assert!(err.to_string().contains("ambiguous field IDs"));
    }

    #[test]
    fn non_reusable_field_id_manifest_rejects_high_water_mark_below_overlay_reference() {
        let mut manifest = activated_manifest();
        Arc::make_mut(&mut manifest.fragments)[0]
            .overlays
            .push(DataOverlayFile {
                data_file: DataFile::new_legacy_from_fields("overlay.lance", vec![7], None),
                coverage: OverlayCoverage::Shared(Arc::new(RoaringBitmap::from_iter([0_u32]))),
                committed_version: 1,
            });

        let err = validate_non_reusable_field_id_manifest(&manifest).unwrap_err();

        assert!(
            err.to_string().contains("below referenced field ID 7"),
            "{err}"
        );
    }

    #[test]
    fn non_reusable_field_id_transition_rejects_file_only_allocator_advance() {
        let manifest = activated_manifest();
        let mut successor = Manifest::new_from_previous(
            &manifest,
            manifest.schema.clone(),
            Arc::new(vec![fragment_with_file_fields(0, "new.lance", vec![0, 1])]),
        );
        successor.max_allocated_field_id = manifest.max_allocated_field_id;
        let operation = Operation::UpdateConfig {
            config_updates: None,
            table_metadata_updates: None,
            schema_metadata_updates: None,
            field_metadata_updates: HashMap::new(),
        };

        let err = validate_non_reusable_field_id_transition(&manifest, &successor, &operation)
            .unwrap_err();

        assert!(
            err.to_string().contains("canonical successor schema"),
            "{err}"
        );
    }

    #[test]
    fn non_reusable_field_id_transition_rejects_decreasing_high_water_mark() {
        let manifest = activated_manifest();
        let mut successor = Manifest::new_from_previous(
            &manifest,
            manifest.schema.clone(),
            manifest.fragments.clone(),
        );
        successor.max_allocated_field_id = Some(manifest.max_field_id() - 1);
        let operation = Operation::UpdateConfig {
            config_updates: None,
            table_metadata_updates: None,
            schema_metadata_updates: None,
            field_metadata_updates: HashMap::new(),
        };

        let err = validate_non_reusable_field_id_transition(&manifest, &successor, &operation)
            .unwrap_err();

        assert!(
            err.to_string().contains("high-water mark decreases"),
            "{err}"
        );
    }

    #[test]
    fn detached_non_reusable_field_ids_allow_data_only_merge_and_reject_schema_change() {
        let manifest = activated_manifest();
        let data_only = Operation::Merge {
            fragments: manifest.fragments.as_ref().clone(),
            schema: manifest.schema.clone(),
            preserves_nullability: true,
        };
        validate_detached_non_reusable_field_ids(&manifest, &data_only).unwrap();

        let mut changed_schema = manifest.schema.clone();
        changed_schema.fields[0].name = "renamed".to_string();
        let schema_change = Operation::Project {
            schema: changed_schema,
            preserves_nullability: true,
        };
        let err = validate_detached_non_reusable_field_ids(&manifest, &schema_change).unwrap_err();
        assert!(
            err.to_string()
                .contains("Detached commits cannot change schema"),
            "{err}"
        );
    }

    #[rstest::rstest]
    #[case::add_field(
        Action::AddField(AddField::new(
            0,
            LanceCoreField::try_from(ArrowField::new("detached", DataType::Int32, true)).unwrap(),
        )),
        false
    )]
    #[case::rename(
        Action::AlterField(AlterField::new(FieldRef::Committed(0)).with_name("renamed")),
        true
    )]
    #[case::drop_field(Action::DropField(DropField::new(FieldRef::Committed(0))), true)]
    #[case::data_only(
        Action::SetDeletionFile(
            SetDeletionFile::try_new_unchecked(
                Ref::Committed(0),
                crate::format::DeletionFile {
                    read_version: 1,
                    id: 1,
                    file_type: crate::format::DeletionFileType::Array,
                    num_deleted_rows: Some(1),
                    base_id: None,
                    path: None,
                    inline: None,
                },
                None,
                true,
            )
            .unwrap()
        ),
        true
    )]
    #[test]
    fn detached_composite_may_not_allocate_field_ids_once_non_reusable(
        #[case] action: Action,
        #[case] allowed: bool,
    ) {
        let manifest = activated_manifest();
        let operation =
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "step",
                vec![action],
            )]));

        let result = validate_detached_non_reusable_field_ids(&manifest, &operation);

        if allowed {
            result.unwrap();
        } else {
            let err = result.unwrap_err();
            assert!(err.to_string().contains("AddField"), "{err}");
            assert!(err.to_string().contains("Detached"), "{err}");
            assert!(err.to_string().contains("reserving field ids"), "{err}");
        }
    }

    #[rstest::rstest]
    #[case::logical_type(DataType::Float32, true)]
    #[case::nullability(DataType::Int32, false)]
    #[test]
    fn test_merge_shared_id_change_requires_full_rewrite(
        #[case] data_type: DataType,
        #[case] nullable: bool,
    ) {
        let schema = one_field_schema();
        let prior_fragments = vec![
            fragment_with_file_fields(0, "old-0.lance", vec![0]),
            fragment_with_file_fields(1, "old-1.lance", vec![0]),
        ];
        let manifest = Manifest::new(
            schema.clone(),
            Arc::new(prior_fragments.clone()),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        let mut new_schema = schema;
        new_schema.fields[0].logical_type = LogicalType::try_from(&data_type).unwrap();
        new_schema.fields[0].nullable = nullable;

        let rewritten_fragments = vec![
            fragment_with_file_fields(0, "new-0.lance", vec![0]),
            fragment_with_file_fields(1, "new-1.lance", vec![0]),
        ];
        merge_schema_valid(&manifest, &new_schema, &rewritten_fragments).unwrap();

        let partially_rewritten = vec![rewritten_fragments[0].clone(), prior_fragments[1].clone()];
        let err = merge_schema_valid(&manifest, &new_schema, &partially_rewritten).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got {:?}", err);
        assert!(
            err.to_string()
                .contains("without rewriting it in every existing fragment"),
            "unexpected error: {}",
            err
        );
    }

    #[rstest::rstest]
    #[case::top_level("address")]
    #[case::nested("address.inner")]
    fn test_merge_struct_binding_change_requires_full_rewrite(#[case] path: &str) {
        let schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new(
                "address",
                DataType::Struct(
                    vec![ArrowField::new(
                        "inner",
                        DataType::Struct(
                            vec![
                                ArrowField::new("city", DataType::Utf8, false),
                                ArrowField::new("country", DataType::Utf8, false),
                            ]
                            .into(),
                        ),
                        false,
                    )]
                    .into(),
                ),
                false,
            ),
        ]))
        .unwrap();
        let fragment = |id, prefix| {
            let mut fragment = Fragment::new(id);
            // STABLE files contain leaf ids, omitting both struct ids (1 and 2).
            fragment.files = vec![
                DataFile::new(
                    format!("{prefix}-{id}.lance"),
                    vec![0, 3],
                    vec![0, 1],
                    ConcreteFileVersion::V2_2,
                    None,
                    None,
                ),
                DataFile::new(
                    format!("{prefix}-country-{id}.lance"),
                    vec![4],
                    vec![0],
                    ConcreteFileVersion::V2_2,
                    None,
                    None,
                ),
            ];
            fragment
        };
        let mut prior_fragments = vec![fragment(0, "old"), fragment(1, "old")];
        prior_fragments[1].overlays.push(DataOverlayFile {
            data_file: DataFile::new(
                "old-overlay.lance",
                vec![4],
                vec![0],
                ConcreteFileVersion::V2_2,
                None,
                None,
            ),
            coverage: OverlayCoverage::Shared(Arc::new(RoaringBitmap::from_iter([0_u32]))),
            committed_version: 1,
        });
        let manifest = Manifest::new(
            schema.clone(),
            Arc::new(prior_fragments.clone()),
            DataStorageFormat::new(ConcreteFileVersion::V2_2),
            HashMap::new(),
        );
        let mut new_schema = schema;
        let field_id = new_schema.field(path).unwrap().id;
        new_schema.mut_field_by_id(field_id).unwrap().nullable = true;
        let rewritten_fragments = vec![fragment(0, "new"), fragment(1, "new")];
        let operation = |fragments| Operation::Merge {
            fragments,
            schema: new_schema.clone(),
            preserves_nullability: false,
        };
        validate_operation(Some(&manifest), &operation(rewritten_fragments.clone())).unwrap();

        let mut retained_base = rewritten_fragments.clone();
        retained_base[1].files[1] = prior_fragments[1].files[1].clone();
        let mut retained_overlay = rewritten_fragments.clone();
        retained_overlay[1].overlays = prior_fragments[1].overlays.clone();
        let mut missing_struct = rewritten_fragments.clone();
        missing_struct[1].files.clear();
        missing_struct[1].files.push(DataFile::new(
            "id-only.lance",
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_2,
            None,
            None,
        ));
        let partial_rewrite = vec![rewritten_fragments[0].clone(), prior_fragments[1].clone()];
        for fragments in [
            partial_rewrite,
            retained_base,
            retained_overlay,
            missing_struct,
        ] {
            let err = validate_operation(Some(&manifest), &operation(fragments)).unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(
                err.to_string().contains(&format!(
                    "changes field id {field_id} (\"{path}\") without rewriting it in \
                     every existing fragment: nullable false -> true"
                )),
                "{err}"
            );
        }
    }

    #[test]
    fn test_merge_preserved_dictionary_not_flagged() {
        // The manifest schema stores a dictionary as offset/length with no
        // attached values, so an unchanged dictionary must not count as a field
        // change (which would demand a full rewrite). The moved-offset half
        // passes under the old comparison too, where every dictionary looked
        // changed; it is here to pin that offset stays part of the identity.
        let dictionary = lance_core::datatypes::Dictionary {
            offset: 100,
            length: 5,
            values: None,
        };
        let schema = LanceSchema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "d",
            DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
            true,
        )]))
        .unwrap();
        let mut prior_schema = schema.clone();
        prior_schema.fields[0].dictionary = Some(dictionary.clone());
        let manifest = Manifest::new(
            prior_schema,
            Arc::new(vec![fragment_with_file_fields(0, "old.lance", vec![0])]),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );

        let mut unchanged = schema.clone();
        unchanged.fields[0].dictionary = Some(dictionary);
        let retained = vec![fragment_with_file_fields(0, "old.lance", vec![0])];
        assert_eq!(
            shared_field_binding_changes(&manifest.schema.fields[0], &unchanged.fields[0]),
            None
        );
        merge_schema_valid(&manifest, &unchanged, &retained).unwrap();

        let mut moved = schema;
        moved.fields[0].dictionary = Some(lance_core::datatypes::Dictionary {
            offset: 200,
            length: 5,
            values: None,
        });
        assert_eq!(
            shared_field_binding_changes(&manifest.schema.fields[0], &moved.fields[0]),
            Some("dictionary".to_string())
        );
        let err = merge_schema_valid(&manifest, &moved, &retained).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got {err:?}");
        assert!(
            err.to_string()
                .contains(r#"changes field id 0 ("d") without rewriting it in every existing fragment: dictionary."#),
            "unexpected error: {err}"
        );
    }

    /// A schema held since a write carries dictionary values that the persisted
    /// manifest does not, so only the positions can tell the two apart.
    #[rstest]
    #[case::same_position((0, 0), (0, 0), None)]
    #[case::moved((100, 2), (0, 0), Some("dictionary"))]
    #[case::resized((100, 2), (100, 3), Some("dictionary"))]
    fn test_merge_dictionary_with_values_on_one_side(
        #[case] persisted: (usize, usize),
        #[case] held: (usize, usize),
        #[case] expected: Option<&str>,
    ) {
        let field = |(offset, length), values| {
            let mut field = LanceCoreField::try_from(&ArrowField::new(
                "d",
                DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
                true,
            ))
            .unwrap();
            field.dictionary = Some(lance_core::datatypes::Dictionary {
                offset,
                length,
                values,
            });
            field
        };
        let persisted = field(persisted, None);
        let held = field(held, Some(Arc::new(StringArray::from(vec!["a", "b"]))));

        for (prior, new) in [(&persisted, &held), (&held, &persisted)] {
            assert_eq!(
                shared_field_binding_changes(prior, new).as_deref(),
                expected
            );
        }
    }

    #[test]
    fn test_merge_shared_id_change_rejects_retained_overlay() {
        let schema = one_field_schema();
        let mut prior_fragment = fragment_with_file_fields(0, "old.lance", vec![0]);
        prior_fragment.overlays.push(DataOverlayFile {
            data_file: DataFile::new_legacy_from_fields("old-overlay.lance", vec![0], None),
            coverage: OverlayCoverage::Shared(Arc::new(RoaringBitmap::from_iter([0_u32]))),
            committed_version: 1,
        });
        let manifest = Manifest::new(
            schema.clone(),
            Arc::new(vec![prior_fragment.clone()]),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        let mut new_schema = schema;
        new_schema.fields[0].nullable = false;

        let mut rewritten = fragment_with_file_fields(0, "new.lance", vec![0]);
        rewritten.overlays = prior_fragment.overlays.clone();
        let err = merge_schema_valid(&manifest, &new_schema, &[rewritten]).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got {:?}", err);
        assert!(
            err.to_string()
                .contains("without rewriting it in every existing fragment"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn test_merge_allows_rewritten_fresh_field_id() {
        let schema = one_field_schema();
        let manifest = manifest_with_file_fields(schema.clone(), vec![0]);
        let mut rewritten_schema = schema;
        rewritten_schema.fields[0].id = 1;
        let mut rewritten = manifest.fragments[0].clone();
        rewritten.files[0] = DataFile::new_legacy_from_fields("rewritten.lance", vec![1], None);
        merge_schema_valid(&manifest, &rewritten_schema, &[rewritten]).unwrap();
    }

    #[test]
    fn test_merge_packed_struct_child_needs_a_rewritten_struct() {
        let children = vec![
            ArrowField::new("x", DataType::Int32, true),
            ArrowField::new("y", DataType::Int32, true),
        ];
        let schema = LanceSchema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("s", DataType::Struct(children.into()), true).with_metadata(
                HashMap::from([("lance-encoding:packed".to_string(), "true".to_string())]),
            ),
        ]))
        .unwrap();
        let manifest = manifest_with_file_fields(schema.clone(), vec![0]);
        let check = |schema: &LanceSchema, fields: Vec<i32>, columns: Vec<i32>| {
            let mut fragment = manifest.fragments[0].clone();
            fragment.files = vec![DataFile::new(
                "new.lance",
                fields,
                columns,
                ConcreteFileVersion::V2_1,
                None,
                None,
            )];
            merge_schema_valid(&manifest, schema, &[fragment])
        };

        let mut rewritten = schema.clone();
        let packed = &mut rewritten.fields[0];
        packed.id = 3;
        for (child, id) in packed.children.iter_mut().zip([4, 5]) {
            child.id = id;
            child.parent_id = 3;
        }
        check(&rewritten, vec![3], vec![0]).unwrap();

        let mut only_child_is_new = schema;
        only_child_is_new.fields[0].children[0].id = 4;
        for (schema, fields, columns) in [
            // Only x is stored, alone or beside its struct.
            (&rewritten, vec![4], vec![0]),
            (&rewritten, vec![3, 4], vec![0, 1]),
            // The struct is listed without a column.
            (&rewritten, vec![3], vec![-1]),
            // The struct keeps its id, so nothing shows that x was rewritten.
            (&only_child_is_new, vec![0], vec![0]),
        ] {
            let err = check(schema, fields, columns).unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains("without rewriting"), "{err}");
        }
    }

    #[rstest::rstest]
    #[case::parent("s")]
    #[case::child("s.x")]
    #[test]
    fn test_merge_allows_id_preserving_rename(#[case] path: &str) {
        let schema = LanceSchema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "s",
            DataType::Struct(
                vec![
                    ArrowField::new("x", DataType::Int32, true),
                    ArrowField::new("y", DataType::Int32, true),
                ]
                .into(),
            ),
            true,
        )]))
        .unwrap();
        let manifest = manifest_with_file_fields(schema.clone(), vec![1, 2]);
        let mut renamed = schema;
        let field_id = renamed.field(path).unwrap().id;
        renamed.mut_field_by_id(field_id).unwrap().name = "renamed".into();
        merge_schema_valid(&manifest, &renamed, &manifest.fragments).unwrap();

        // Renaming an ancestor must not hide an accidental remapping of its children.
        renamed.fields[0].children.swap(0, 1);
        renamed.fields[0].children[0].id = 1;
        renamed.fields[0].children[1].id = 2;
        let err = merge_schema_valid(&manifest, &renamed, &manifest.fragments).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("remaps field id 1"), "{err}");
    }

    #[rstest::rstest]
    #[case::dropped_parent_stale(false, false)]
    #[case::retained_parent_stale(true, false)]
    #[case::dropped_parent_updated(false, true)]
    #[case::retained_parent_updated(true, true)]
    #[test]
    fn test_merge_rejects_moving_field_to_unused_path(
        #[case] retain_parent: bool,
        #[case] update_parent_id: bool,
    ) {
        let schema = LanceSchema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "s",
            DataType::Struct(
                vec![
                    ArrowField::new("x", DataType::Int32, true),
                    ArrowField::new("y", DataType::Int32, true),
                ]
                .into(),
            ),
            true,
        )]))
        .unwrap();
        let manifest = manifest_with_file_fields(schema.clone(), vec![1, 2]);
        let mut moved = schema;
        let mut child = moved.fields[0].children.remove(0);
        if !retain_parent {
            moved.fields.clear();
        }
        child.name = "renamed".into();
        if update_parent_id {
            child.parent_id = -1;
        }
        moved.fields.push(child);
        moved.validate().unwrap();

        let operation = Operation::Merge {
            schema: moved,
            fragments: manifest.fragments.as_ref().clone(),
            preserves_nullability: true,
        };
        let err = validate_operation(Some(&manifest), &operation).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        let expected = if update_parent_id {
            "remaps field id 1 from \"s.x\" to \"renamed\""
        } else {
            "inconsistent parent ids for field id 1"
        };
        assert!(err.to_string().contains(expected), "{err}");
    }

    #[test]
    fn test_merge_rejects_max_field_id_overflow() {
        let schema = one_field_schema();
        let manifest = manifest_with_file_fields(schema.clone(), vec![0, i32::MAX]);
        assert_eq!(manifest.max_field_id(), i32::MAX);

        let mut new_schema = schema;
        let mut extra =
            LanceCoreField::try_from(&ArrowField::new("b", DataType::Int32, true)).unwrap();
        extra.id = 1;
        new_schema.fields.push(extra);

        let err = merge_schema_valid(&manifest, &new_schema, &manifest.fragments).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got {:?}", err);
        let message = err.to_string();
        assert!(
            message.contains("assigns id 1 to new field \"b\"") && message.contains("exhausted"),
            "unexpected error: {}",
            message
        );
    }

    /// A Merge that changes a struct's own binding (nullability) with every
    /// fragment fully rewritten must validate on STABLE data, whose files record
    /// only leaf ids (no struct ids at all).
    /// is_field_binding_fully_rewritten used a plain contains(&struct_id) and
    /// rejected such merges; the nested case additionally needs the field looked
    /// up in the whole schema rather than only among the top-level fields.
    #[rstest::rstest]
    #[case::top_level_struct(false)]
    #[case::nested_struct(true)]
    fn test_merge_struct_binding_fully_rewritten_stable_files(#[case] nested: bool) {
        use arrow_schema::Fields;

        // Field ids, top-level case: id=0, address=1, address.city=2.
        // Nested case: id=0, address=1, address.inner=2, address.inner.city=3.
        // STABLE files record only the leaves.
        let leaf_fields = if nested { vec![0, 3] } else { vec![0, 2] };

        let mk_schema = |flip: bool| {
            let city = ArrowField::new("city", DataType::Utf8, false);
            // The struct whose own binding changes is the innermost one.
            let address_children = if nested {
                vec![ArrowField::new(
                    "inner",
                    DataType::Struct(Fields::from(vec![city])),
                    flip,
                )]
            } else {
                vec![city]
            };
            let arrow_schema = ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new(
                    "address",
                    DataType::Struct(Fields::from(address_children)),
                    !nested && flip,
                ),
            ]);
            LanceSchema::try_from(&arrow_schema).unwrap()
        };
        let prior_schema = mk_schema(false);
        let schema = mk_schema(true);

        let mk_fragment = |path: &str| Fragment {
            id: 0,
            files: vec![DataFile::new(
                path,
                leaf_fields.clone(),
                (0..leaf_fields.len() as i32).collect(),
                ConcreteFileVersion::V2_2,
                None,
                None,
            )],
            physical_rows: Some(10),
            overlays: vec![],
            deletion_file: None,
            row_id_meta: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };
        let manifest = Manifest::new(
            prior_schema,
            Arc::new(vec![mk_fragment("old.lance")]),
            DataStorageFormat::new(ConcreteFileVersion::V2_2),
            HashMap::new(),
        );

        let operation = Operation::Merge {
            fragments: vec![mk_fragment("new.lance")],
            schema,
            preserves_nullability: false,
        };
        validate_operation(Some(&manifest), &operation).unwrap();
    }

    /// The rewrite proof has to match new files against the PROPOSED binding.
    /// A new file that carries only the prior child materializes the prior
    /// field while holding no data for the proposed one, and accepting that
    /// would let a binding change through on data that does not have it.
    #[test]
    fn test_merge_struct_binding_checks_the_proposed_field() {
        use arrow_schema::Fields;

        let mk_schema = |child: &str, struct_nullable: bool| {
            let arrow_schema = ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new(
                    "address",
                    DataType::Struct(Fields::from(vec![ArrowField::new(
                        child,
                        DataType::Utf8,
                        false,
                    )])),
                    struct_nullable,
                ),
            ]);
            LanceSchema::try_from(&arrow_schema).unwrap()
        };
        // prior: id=0, address=1 (not null), address.city=2
        // proposed: the struct keeps id 1 and flips to nullable, but its child
        // is a different field (id 5, above max_field_id)
        let prior_schema = mk_schema("city", false);
        let mut proposed_schema = mk_schema("zip", true);
        proposed_schema.fields[1].children[0].id = 5;

        let mk_fragment = |path: &str, fields: Vec<i32>| Fragment {
            id: 0,
            files: vec![DataFile::new(
                path,
                fields.clone(),
                (0..fields.len() as i32).collect(),
                ConcreteFileVersion::V2_2,
                None,
                None,
            )],
            physical_rows: Some(10),
            overlays: vec![],
            deletion_file: None,
            row_id_meta: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };
        let manifest = Manifest::new(
            prior_schema,
            Arc::new(vec![mk_fragment("old.lance", vec![0, 2])]),
            DataStorageFormat::new(ConcreteFileVersion::V2_2),
            HashMap::new(),
        );

        // The replacement file carries the prior leaf only, so it holds nothing
        // for the proposed binding.
        let operation = Operation::Merge {
            fragments: vec![mk_fragment("new.lance", vec![0, 2])],
            schema: proposed_schema,
            preserves_nullability: false,
        };
        let err = validate_operation(Some(&manifest), &operation)
            .expect_err("a replacement without data for the proposed binding must be rejected");
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains("without rewriting it in every existing fragment"),
            "unexpected error: {err}"
        );
    }

    /// Regression test for https://github.com/lance-format/lance/issues/6417
    ///
    /// When overwriting a LEGACY dataset with STABLE-format fragments, the
    /// validation should not use the old manifest's format. STABLE fragments
    /// omit struct parent fields, which the strict legacy check rejects.
    #[test]
    fn test_overwrite_legacy_to_stable_with_struct_fields() {
        use arrow_schema::Fields;

        // Schema: id (field 0), name (field 1), address (field 2, struct parent),
        //   city (field 3), country (field 4)
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("name", DataType::Utf8, false),
            ArrowField::new(
                "address",
                DataType::Struct(Fields::from(vec![
                    ArrowField::new("city", DataType::Utf8, false),
                    ArrowField::new("country", DataType::Utf8, false),
                ])),
                false,
            ),
        ]);
        let schema = LanceSchema::try_from(&arrow_schema).unwrap();

        // Old manifest is LEGACY format
        let legacy_manifest = Manifest::new(
            schema.clone(),
            Arc::new(vec![Fragment::new(0)]),
            DataStorageFormat::new(ConcreteFileVersion::V1),
            HashMap::new(),
        );

        // New fragments in STABLE format omit struct parent field (id=2),
        // only including leaf fields: id=0, name=1, city=3, country=4
        let stable_fragment = Fragment {
            id: 0,
            files: vec![DataFile::new(
                "data.lance",
                vec![0, 1, 3, 4], // no field 2 (struct parent)
                vec![0, 1, 2, 3],
                ConcreteFileVersion::V1,
                None,
                None,
            )],
            physical_rows: Some(10),
            overlays: vec![],
            deletion_file: None,
            row_id_meta: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let operation = Operation::Overwrite {
            fragments: vec![stable_fragment],
            schema,
            config_upsert_values: None,
            initial_bases: None,
        };

        // This should succeed — the old manifest's LEGACY format should not
        // cause strict validation of the new STABLE fragments.
        validate_operation(Some(&legacy_manifest), &operation).unwrap();
    }

    /// `arrow` as a Lance field carrying `metadata`, set after the conversion so
    /// no key is interpreted on the way in.
    fn field_with(arrow: ArrowField, metadata: &[(&str, &str)]) -> LanceCoreField {
        let mut field = LanceCoreField::try_from(&arrow).unwrap();
        field.metadata = metadata
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect();
        field
    }

    fn a_struct() -> ArrowField {
        ArrowField::new(
            "s",
            DataType::Struct(vec![ArrowField::new("a", DataType::Int32, true)].into()),
            true,
        )
    }

    fn a_list() -> ArrowField {
        ArrowField::new_list("l", ArrowField::new_list_field(DataType::Int32, true), true)
    }

    fn binary() -> ArrowField {
        ArrowField::new("b", DataType::LargeBinary, true)
    }

    #[rstest::rstest]
    #[case::same_value(a_struct(), &[("packed", "true")], &[("packed", "true")], None)]
    #[case::unrelated_key(a_struct(), &[("packed", "true")], &[("packed", "true"), ("k", "v")], None)]
    #[case::mark_struct_packed(a_struct(), &[], &[("packed", "true")], Some("packed"))]
    #[case::drop_packed(a_struct(), &[("packed", "true")], &[], Some("packed"))]
    #[case::false_added(a_struct(), &[], &[("packed", "false")], Some("packed"))]
    #[case::case_change(a_struct(), &[("packed", "true")], &[("packed", "TRUE")], Some("packed"))]
    #[case::mark_list_packed(a_list(), &[], &[("packed", "true")], Some("packed"))]
    #[case::leaf(binary(), &[], &[("packed", "true")], Some("packed"))]
    #[case::alias(
        a_struct(),
        &[("packed", "true")],
        &[("lance-encoding:packed", "true")],
        Some("packed")
    )]
    #[case::encoding_key_false_added(
        a_struct(),
        &[],
        &[("lance-encoding:packed", "false")],
        Some("lance-encoding:packed")
    )]
    #[case::mark_blob(binary(), &[], &[(BLOB_META_KEY, "true")], Some(BLOB_META_KEY))]
    #[case::drop_blob(binary(), &[(BLOB_META_KEY, "true")], &[], Some(BLOB_META_KEY))]
    #[case::blob_value(
        binary(),
        &[(BLOB_META_KEY, "true")],
        &[(BLOB_META_KEY, "false")],
        Some(BLOB_META_KEY)
    )]
    #[case::mark_blob_v2(
        a_struct(),
        &[],
        &[(ARROW_EXT_NAME_KEY, lance_arrow::BLOB_V2_EXT_NAME)],
        Some(ARROW_EXT_NAME_KEY)
    )]
    #[case::drop_blob_v2(
        a_struct(),
        &[(ARROW_EXT_NAME_KEY, lance_arrow::BLOB_V2_EXT_NAME)],
        &[],
        Some(ARROW_EXT_NAME_KEY)
    )]
    // Other extension types do not change how stored data decodes.
    #[case::other_extension(binary(), &[(ARROW_EXT_NAME_KEY, "arrow.json")], &[], None)]
    fn test_changed_decoding_key(
        #[case] arrow: ArrowField,
        #[case] before: &[(&str, &str)],
        #[case] after: &[(&str, &str)],
        #[case] expected: Option<&str>,
    ) {
        let before = field_with(arrow.clone(), before);
        let after = field_with(arrow, after);
        assert_eq!(changed_decoding_key(&before, &after), expected);
    }

    #[test]
    fn canonicalize_merge_delta_remaps_provisional_field_ids_above_latest_mark() {
        let read = activated_manifest();
        let mut staged_schema = read.schema.clone();
        let mut new_field =
            LanceCoreField::try_from(&ArrowField::new("new_column", DataType::Int32, true))
                .unwrap();
        new_field.id = 1;
        staged_schema.fields.push(new_field);

        let mut latest_schema = read.schema.clone();
        let mut concurrent =
            LanceCoreField::try_from(&ArrowField::new("concurrent_column", DataType::Int32, true))
                .unwrap();
        concurrent.id = 1;
        latest_schema.fields.push(concurrent);
        let latest_ids = latest_schema.field_ids().into_iter().collect();
        let mut latest = manifest_with_file_fields(latest_schema, latest_ids);
        latest.activate_non_reusable_field_ids();

        let mut operation = Operation::MergeDelta {
            fragments: vec![],
            schema: staged_schema,
            preserves_nullability: true,
        };
        canonicalize_non_reusable_field_ids(Some(&latest), &mut operation, Some(&read.schema))
            .unwrap();
        validate_operation(Some(&latest), &operation).unwrap();

        let Operation::MergeDelta { schema, .. } = operation else {
            unreachable!();
        };
        assert_eq!(schema.field("new_column").unwrap().id, 2);
    }

    #[test]
    fn detached_merge_delta_requires_unchanged_schema_under_non_reusable_ids() {
        let manifest = activated_manifest();
        let unchanged = Operation::MergeDelta {
            fragments: manifest.fragments.as_ref().clone(),
            schema: manifest.schema.clone(),
            preserves_nullability: true,
        };
        validate_detached_non_reusable_field_ids(&manifest, &unchanged).unwrap();

        let mut changed_schema = manifest.schema.clone();
        changed_schema.fields[0].name = "renamed".to_string();
        let changed = Operation::MergeDelta {
            fragments: manifest.fragments.as_ref().clone(),
            schema: changed_schema,
            preserves_nullability: true,
        };
        let err = validate_detached_non_reusable_field_ids(&manifest, &changed).unwrap_err();
        assert!(
            err.to_string()
                .contains("Detached commits cannot change schema"),
            "{err}"
        );
    }
}
