// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use lance_core::{Error, Result, datatypes::Field};
use lance_file::reader::{FileReader, structural_fields_by_column};
use lance_file::version::ConcreteFileVersion;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_table::format::{DataFile, Fragment, Manifest};
use lance_table::transaction::{DataReplacementGroup, Operation};
use serde::{Deserialize, Serialize};

use crate::Table;

#[derive(Serialize, Deserialize)]
struct ReplacementChildIds<'a> {
    path: Cow<'a, str>,
    ids: Vec<i32>,
}

fn replacement_key(field_id: i32) -> String {
    format!("lance.packed_replacement.{field_id}")
}

pub fn mapped_child_ids(
    fragment: Option<&Fragment>,
    file: &DataFile,
    field_id: i32,
) -> Result<Option<Vec<i32>>> {
    let Some(mapping) =
        fragment.and_then(|fragment| fragment.metadata.get(&replacement_key(field_id)))
    else {
        return Ok(None);
    };
    let mapping: ReplacementChildIds<'_> = serde_json::from_str(mapping).map_err(|error| {
        Error::corrupt_file_named(
            &file.path,
            format!("invalid packed replacement mapping for field ID {field_id}: {error}"),
        )
    })?;
    Ok((mapping.path.as_ref() == file.path).then_some(mapping.ids))
}

fn same_named_layout(requested: &[Field], stored: &[Field]) -> bool {
    requested.len() == stored.len()
        && requested.iter().zip(stored).all(|(child, source)| {
            child.name == source.name
                && child.logical_type.has_same_value_type(&source.logical_type)
                && same_named_layout(&child.children, &source.children)
        })
}

fn child_ids_match(requested: &[Field], stored: &[Field]) -> bool {
    requested.iter().zip(stored).all(|(child, source)| {
        child.id == source.id && child_ids_match(&child.children, &source.children)
    })
}

fn collect_ids(fields: &[Field], ids: &mut Vec<i32>) {
    for field in fields {
        ids.push(field.id);
        collect_ids(&field.children, ids);
    }
}

/// A replacement is matched to the read snapshot by name and physical order.
/// Persist its child identity in the fragment's metadata at publication. A
/// packed root has only one owning file per fragment, even when two bases
/// contain files with the same relative path.
pub async fn record_replacements(
    read_snapshot: &Table,
    operation: &Operation,
    manifest: &mut Manifest,
) -> Result<()> {
    let Operation::DataReplacement { replacements, .. } = operation else {
        return Ok(());
    };
    for DataReplacementGroup(fragment_id, file) in replacements {
        if !matches!(
            file.file_version()?,
            ConcreteFileVersion::V2_1 | ConcreteFileVersion::V2_2
        ) {
            continue;
        }
        let packed: Vec<_> = file
            .fields
            .iter()
            .zip(file.column_indices.iter())
            .filter_map(|(&id, &index)| {
                let field = read_snapshot.schema().field_by_id(id)?;
                (index >= 0 && field.is_packed_struct() && !field.is_blob())
                    .then_some((index as usize, field))
            })
            .collect();
        if packed.is_empty() {
            continue;
        }
        let Some(fragment) = Arc::make_mut(&mut manifest.fragments)
            .iter_mut()
            .find(|fragment| fragment.id == *fragment_id)
        else {
            continue;
        };
        if !fragment
            .files
            .iter()
            .any(|active| active.path == file.path && active.base_id == file.base_id)
        {
            continue;
        }
        let (store, path) = read_snapshot
            .view()
            .resolve_data_file_location(file)
            .await?;
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let scheduler = scheduler.open_file(&path, &file.file_size_bytes).await?;
        let metadata_index = FileReader::read_metadata_index(&scheduler).await?;
        let Some(stored_schema) = metadata_index.stored_schema() else {
            return Err(Error::corrupt_file(
                path,
                "replacement file has no stored schema",
            ));
        };
        let stored_fields = structural_fields_by_column(stored_schema);
        for (index, field) in packed {
            let key = replacement_key(field.id);
            fragment.metadata.remove(&key);
            let Some(source) = stored_fields.get(index).filter(|source| {
                stored_fields.len() == metadata_index.num_columns() as usize
                    && source.is_packed_struct()
                    && !source.is_blob()
                    && same_named_layout(&field.children, &source.children)
            }) else {
                // Historical opaque layouts can lack a conforming descriptor
                // mapping. Their existing reader checks remain authoritative.
                continue;
            };
            if source.id != field.id || !child_ids_match(&field.children, &source.children) {
                let mut ids = Vec::new();
                collect_ids(&field.children, &mut ids);
                let mapping = ReplacementChildIds {
                    path: Cow::Borrowed(&file.path),
                    ids,
                };
                let serialized = serde_json::to_string(&mapping).map_err(|error| {
                    Error::internal(format!("serializing packed replacement mapping: {error}"))
                })?;
                fragment.metadata.insert(key, serialized);
            }
        }
    }
    Ok(())
}

/// Resolve the stored children to dataset IDs and report whether the output
/// schema can describe the stored values in their original order.
pub fn resolve_children<'a>(
    requested: &Field,
    stored: &'a Field,
    mapped_ids: Option<&[i32]>,
) -> std::result::Result<(Cow<'a, [Field]>, bool), String> {
    fn match_by_id(requested: &[Field], stored: &[Field]) -> std::result::Result<bool, String> {
        let mut same_order = requested.len() == stored.len();
        let stored_by_id: HashMap<_, _> = stored
            .iter()
            .enumerate()
            .map(|(index, field)| (field.id, (index, field)))
            .collect();
        for (index, child) in requested.iter().enumerate() {
            let &(stored_index, source) = stored_by_id.get(&child.id).ok_or_else(|| {
                format!(
                    "child field ID {} is missing from the stored parent",
                    child.id
                )
            })?;
            if !source.logical_type.has_same_value_type(&child.logical_type) {
                return Err(format!(
                    "child field ID {} has stored type {} but requested type {}",
                    child.id,
                    source.data_type(),
                    child.data_type()
                ));
            }
            same_order &= index == stored_index;
            same_order &= match_by_id(&child.children, &source.children)?;
        }
        Ok(same_order)
    }

    fn validate_ids(
        children: &[Field],
        ids: &mut HashSet<i32>,
        label: &str,
    ) -> std::result::Result<(), String> {
        for child in children {
            if child.id >= 0 && !ids.insert(child.id) {
                return Err(format!("duplicate {label} child field ID {}", child.id));
            }
            validate_ids(&child.children, ids, label)?;
        }
        Ok(())
    }

    fn rebind_ids<'a>(
        stored: &mut [Field],
        parent_id: i32,
        ids: &mut impl Iterator<Item = &'a i32>,
    ) -> std::result::Result<(), String> {
        for source in stored {
            source.parent_id = parent_id;
            source.id = *ids.next().ok_or("too few mapped child IDs")?;
            rebind_ids(&mut source.children, source.id, ids)?;
        }
        Ok(())
    }

    if !stored.is_packed_struct() || stored.is_blob() {
        return Err("stored parent is not an ordinary packed struct".into());
    }
    validate_ids(&stored.children, &mut HashSet::from([stored.id]), "stored")?;
    validate_ids(
        &requested.children,
        &mut HashSet::from([requested.id]),
        "requested",
    )?;

    let inferred_ids;
    let ids = if let Some(ids) = mapped_ids {
        ids
    } else {
        let by_id = if stored.id == requested.id {
            match_by_id(&requested.children, &stored.children)
        } else {
            Err("replacement footer does not match the requested packed children".into())
        };
        if matches!(by_id, Ok(true)) || !same_named_layout(&requested.children, &stored.children) {
            return by_id.map(|same_order| (Cow::Borrowed(stored.children.as_slice()), same_order));
        }

        // Older replacements carry no child mapping. A complete ordered name
        // match can recover the validation create_data_file did at import.
        inferred_ids = {
            let mut ids = Vec::new();
            collect_ids(&requested.children, &mut ids);
            ids
        };
        &inferred_ids
    };

    let mut children = stored.children.clone();
    let mut ids = ids.iter();
    rebind_ids(&mut children, requested.id, &mut ids)?;
    if ids.next().is_some() {
        return Err("too many mapped child IDs".into());
    }
    validate_ids(&children, &mut HashSet::from([requested.id]), "mapped")?;
    let same_order = match_by_id(&requested.children, &children)?;
    Ok((Cow::Owned(children), same_order))
}
