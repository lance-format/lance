// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use futures::TryStreamExt;

use lance_core::{
    Error, Result,
    datatypes::{Field, Schema},
};
use lance_file::reader::{FileReader, structural_fields_by_column};
use lance_file::version::ConcreteFileVersion;
use lance_file::writer::copy_with_normalized_schema;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::utils::CachedFileSize;
use lance_table::format::{DataFile, Fragment, is_detached_version};
use lance_table::transaction::{DataReplacementGroup, Operation};

use crate::Table;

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

/// Normalize the field IDs of new replacements before their transaction is
/// written. The supplied object can still be referenced by another snapshot,
/// so write a separate file when any packed field needs a different identity.
pub async fn normalize_replacements(snapshot: &Table, operation: &mut Operation) -> Result<()> {
    let Operation::DataReplacement { replacements, .. } = operation else {
        return Ok(());
    };
    for DataReplacementGroup(_, file) in replacements {
        if !matches!(
            file.file_version()?,
            ConcreteFileVersion::V2_1 | ConcreteFileVersion::V2_2
        ) {
            continue;
        }
        let targets = file
            .fields
            .iter()
            .zip(file.column_indices.iter())
            .filter_map(|(&id, &index)| {
                let field = snapshot.schema().field_by_id(id)?;
                (index >= 0 && field.is_packed_struct() && !field.is_blob())
                    .then_some((index as usize, field))
            })
            .collect::<Vec<_>>();
        if targets.is_empty() {
            continue;
        }
        let (store, path) = snapshot.view().resolve_data_file_location(file).await?;
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let source = scheduler.open_file(&path, &file.file_size_bytes).await?;
        let metadata = FileReader::read_metadata_index(&source).await?;
        let stored_schema = metadata.stored_schema().ok_or_else(|| {
            Error::corrupt_file(path.clone(), "replacement is missing its stored schema")
        })?;
        let stored_fields = structural_fields_by_column(stored_schema);
        if stored_fields.len() != metadata.num_columns() as usize {
            // Older packing flags can disagree with the stored column count.
            // Their footer IDs and the existing manifest mapping stay authoritative.
            continue;
        }
        let mut id_map = HashMap::new();
        let mut changed = false;
        for (index, target) in targets {
            let source = stored_fields.get(index).filter(|source| {
                source.is_packed_struct() && !source.is_blob()
                    && same_named_layout(&target.children, &source.children)
            }).ok_or_else(|| Error::invalid_input(format!(
                "replacement '{}' physical column {index} has a different packed layout for field '{}'",
                file.path, target.name
            )))?;
            changed |=
                source.id != target.id || !child_ids_match(&target.children, &source.children);
            collect_id_map(source, target, &mut id_map);
        }
        if !changed {
            continue;
        }

        let mut used = stored_schema
            .field_ids()
            .into_iter()
            .collect::<HashSet<_>>();
        let reserved = id_map.values().copied().collect::<HashSet<_>>();
        used.extend(&reserved);
        let mut schema = (*stored_schema).clone();
        reassign_ids(&mut schema.fields, -1, &id_map, &reserved, &mut used)?;

        let mut normalized = file.clone();
        let stem = crate::fragment::generate_random_filename();
        normalized.path = format!("{stem}.lance");
        let (_, destination) = snapshot
            .view()
            .resolve_data_file_location(&normalized)
            .await?;
        if stored_schema
            .fields_pre_order()
            .any(|field| field.is_blob())
        {
            // Packed and dedicated Blob V2 objects are named after the data
            // file stem. Inline and external blob descriptors are unchanged.
            let parent = path.parent().unwrap_or_default();
            let source_stem = path
                .filename()
                .and_then(|name| name.strip_suffix(".lance"))
                .ok_or_else(|| Error::invalid_input(format!("invalid data file path '{path}'")))?;
            let sidecar_dir = parent.join(source_stem);
            let destination_dir = destination.parent().unwrap_or_default().join(stem.as_str());
            let mut sidecars = store.list(Some(sidecar_dir));
            while let Some(sidecar) = sidecars.try_next().await? {
                if let Some(name) = sidecar
                    .location
                    .filename()
                    .filter(|name| name.ends_with(".blob"))
                {
                    store
                        .copy(&sidecar.location, &destination_dir.clone().join(name))
                        .await?;
                }
            }
        }
        let result =
            copy_with_normalized_schema(&source, store.create(&destination).await?, &schema)
                .await?;
        normalized.file_size_bytes = CachedFileSize::new(result.summary().size_bytes);
        normalized.file_metadata_size_bytes = Some(result.metadata_size_bytes());
        *file = normalized;
    }
    Ok(())
}

fn collect_id_map(source: &Field, target: &Field, ids: &mut HashMap<i32, i32>) {
    ids.insert(source.id, target.id);
    for (source, target) in source.children.iter().zip(&target.children) {
        collect_id_map(source, target, ids);
    }
}

fn reassign_ids(
    fields: &mut [Field],
    parent_id: i32,
    id_map: &HashMap<i32, i32>,
    reserved: &HashSet<i32>,
    used: &mut HashSet<i32>,
) -> Result<()> {
    let mut next_unused = 0;
    for field in fields {
        field.parent_id = parent_id;
        if let Some(&target) = id_map.get(&field.id) {
            field.id = target;
        } else if reserved.contains(&field.id) {
            while !used.insert(next_unused) {
                next_unused = next_unused.checked_add(1).ok_or_else(|| {
                    Error::invalid_input("no free field IDs remain in the replacement footer")
                })?;
            }
            field.id = next_unused;
        }
        reassign_ids(&mut field.children, field.id, id_map, reserved, used)?;
    }
    Ok(())
}

/// Recover the schema used by an existing replacement transaction. File
/// membership bounds the lookup so a reused path does not match an earlier
/// installation. Native files use the IDs in their own descriptor.
pub async fn replacement_schema(
    snapshot: &Table,
    fragment: &Fragment,
    file: &DataFile,
) -> Result<Option<Schema>> {
    let matches_file =
        |candidate: &DataFile| candidate.path == file.path && candidate.base_id == file.base_id;
    let mut snapshot = snapshot.clone();
    let mut visited = HashSet::new();
    loop {
        let version = snapshot.version_id();
        if version <= 1 {
            return Ok(None);
        }
        if !visited.insert(version) {
            return Err(Error::corrupt_file(
                snapshot.manifest_location().path.clone(),
                "cycle in the version history while resolving a packed replacement",
            ));
        }
        let next = match snapshot.read_transaction().await? {
            Some(transaction) => match transaction.operation {
                Operation::DataReplacement { replacements, .. }
                    if replacements
                        .iter()
                        .any(|DataReplacementGroup(id, candidate)| {
                            *id == fragment.id && matches_file(candidate)
                        }) =>
                {
                    // DataReplacement keeps the schema of its parent. For a
                    // rebased transaction, use the schema that was validated.
                    if transaction.read_version == version - 1 {
                        return Ok(Some(snapshot.schema().clone()));
                    }
                    return Ok(Some(
                        snapshot
                            .checkout_version(transaction.read_version)
                            .await?
                            .schema()
                            .clone(),
                    ));
                }
                Operation::Restore { version: restored } => restored,
                Operation::Overwrite { .. } => return Ok(None),
                _ if is_detached_version(version) => transaction.read_version,
                _ => version - 1,
            },
            None => return Ok(None),
        };
        let previous = match snapshot.checkout_version(next).await {
            Ok(previous) => previous,
            Err(
                Error::DatasetNotFound { .. }
                | Error::NotFound { .. }
                | Error::VersionNotFound { .. },
            ) => return Ok(None),
            Err(error) => return Err(error),
        };
        if !previous
            .manifest()
            .find_present_fragment(fragment.id)
            .is_some_and(|fragment| fragment.files.iter().any(matches_file))
        {
            return Ok(None);
        }
        snapshot = previous;
    }
}

/// Resolve the stored children to dataset IDs and report whether the output
/// schema can describe the stored values in their original order.
pub fn resolve_children<'a>(
    requested: &Field,
    stored: &'a Field,
    replacement_field: Option<&Field>,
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

    fn rebind_ids(stored: &mut [Field], original: &[Field], parent_id: i32) {
        for (source, original) in stored.iter_mut().zip(original) {
            source.parent_id = parent_id;
            source.id = original.id;
            rebind_ids(&mut source.children, &original.children, source.id);
        }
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

    let Some(original) = replacement_field else {
        if stored.id != requested.id {
            return Err("stored parent ID does not match the dataset field and no replacement transaction identifies it".into());
        }
        let same_order = match_by_id(&requested.children, &stored.children)?;
        return Ok((Cow::Borrowed(&stored.children), same_order));
    };

    // DataReplacement validates the source by name and order at the read
    // version. Those names are independent of any later Project.
    if !same_named_layout(&original.children, &stored.children) {
        return Err(
            "stored packed layout does not match the replacement transaction's schema".into(),
        );
    }
    if stored.id == original.id && child_ids_match(&original.children, &stored.children) {
        let same_order = match_by_id(&requested.children, &stored.children)?;
        return Ok((Cow::Borrowed(&stored.children), same_order));
    }
    let mut children = stored.children.clone();
    rebind_ids(&mut children, &original.children, requested.id);
    validate_ids(&children, &mut HashSet::from([requested.id]), "replacement")?;
    let same_order = match_by_id(&requested.children, &children)?;
    Ok((Cow::Owned(children), same_order))
}
