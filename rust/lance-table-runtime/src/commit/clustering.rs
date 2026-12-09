// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use arrow_array::{
    Array,
    cast::AsArray,
    types::{Int32Type, Int64Type},
};
use futures::StreamExt;
use itertools::Itertools;
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use lance_table::format::clustering::{
    IdentityClusteringProvider, IdentityKeyType, IdentityKeyValue,
};
use lance_table::format::{DataFile, Fragment, IndexMetadata, Manifest};
use lance_table::system_index::mem_wal::MEM_WAL_INDEX_NAME;
use lance_table::transaction::{DataReplacementGroup, Operation};

use crate::{BaseSchedulers, FileFragment, FragReadConfig, Table};

/// Validate an operation against the landing snapshot's enforced clustering provider.
pub(super) async fn validate_operation(table: &Table, operation: &Operation) -> Result<()> {
    let Some(provider) = IdentityClusteringProvider::from_manifest_for_write(&table.manifest)?
    else {
        return Ok(());
    };
    match operation {
        Operation::Append { fragments } => {
            let validator = FragmentValidator::new(table, provider);
            for fragment in fragments {
                validator.validate_fragment(fragment, None).await?;
            }
        }
        Operation::Rewrite { groups, .. } => {
            let validator = FragmentValidator::new(table, provider);
            for group in groups {
                let mut expected_value: Option<IdentityKeyValue> = None;
                for source in &group.old_fragments {
                    let source = table
                        .get_fragment(usize::try_from(source.id).map_err(|_| {
                            Error::invalid_input(format!(
                                "Invalid rewrite source fragment ID {}",
                                source.id
                            ))
                        })?)
                        .ok_or_else(|| {
                            Error::invalid_input(format!(
                                "Identity clustering rewrite source fragment {} is not present in this snapshot",
                                source.id
                            ))
                        })?;
                    let value = validator.provider.fragment_value(source.metadata())?;
                    if expected_value
                        .as_ref()
                        .is_some_and(|expected| expected != &value)
                    {
                        return Err(Error::invalid_input(
                            "Identity clustering rewrite cannot combine fragments with different key values",
                        ));
                    }
                    if expected_value.is_none() {
                        expected_value = Some(value);
                    }
                }
                let expected = expected_value.as_ref().ok_or_else(|| {
                    Error::invalid_input("Identity clustering rewrite requires source fragments")
                })?;
                for output in &group.new_fragments {
                    validator.validate_fragment(output, Some(expected)).await?;
                }
            }
        }
        Operation::DataReplacement { replacements, .. } => {
            let validator = FragmentValidator::new(table, provider);
            let key_field_id = validator.provider.field_id();
            let mut files_by_fragment = BTreeMap::<u64, Vec<DataFile>>::new();
            for DataReplacementGroup(fragment_id, file) in replacements {
                validate_file(table, file)?;
                files_by_fragment
                    .entry(*fragment_id)
                    .or_default()
                    .push(file.clone());
            }
            for (fragment_id, files) in files_by_fragment {
                let source = table
                    .get_fragment(usize::try_from(fragment_id).map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid data replacement fragment ID {fragment_id}"
                        ))
                    })?)
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "DataReplacement target fragment {fragment_id} is not present in this snapshot"
                        ))
                    })?;
                let source = source.metadata();
                let expected = validator.provider.fragment_value(source)?;
                if files.iter().any(|file| file.fields.contains(&key_field_id)) {
                    // A whole-file swap can retain the previous physical column mapping.
                    // Use the same ordered replacements as the manifest builder to see
                    // the key mapping that a reader will actually use.
                    let updated = source.replace_files(table.schema(), &files)?;
                    let key_file = updated
                        .files
                        .iter()
                        .filter(|file| file.fields.contains(&key_field_id))
                        .exactly_one()
                        .map_err(|_| {
                            Error::invalid_input(format!(
                                "Fragment {fragment_id} must store identity clustering field ID {key_field_id} in exactly one file"
                            ))
                        })?;
                    validator
                        .validate_key_file(&updated, key_file, &expected)
                        .await?;
                }
            }
        }
        Operation::Merge {
            fragments, schema, ..
        } => {
            let key_field_id = provider.field_id();
            let Some(merged_key) = schema.fields.iter().find(|field| field.id == key_field_id)
            else {
                return Err(Error::invalid_input(format!(
                    "Merge cannot remove active identity clustering key field ID {key_field_id}"
                )));
            };
            if merged_key.is_blob()
                || IdentityKeyType::from_data_type(&merged_key.data_type())? != provider.key_type()
            {
                return Err(Error::invalid_input(format!(
                    "Merge cannot change the type of active identity clustering key field '{}'",
                    merged_key.name
                )));
            }
            let mut seen = HashSet::with_capacity(fragments.len());
            for merged in fragments {
                if !seen.insert(merged.id) {
                    return Err(Error::invalid_input(format!(
                        "Merge cannot include fragment {} more than once with enforced identity clustering",
                        merged.id
                    )));
                }
                let existing = table
                    .get_fragment(usize::try_from(merged.id).map_err(|_| {
                        Error::invalid_input(format!("Invalid merge fragment ID {}", merged.id))
                    })?)
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "Merge target fragment {} is not present in this snapshot",
                            merged.id
                        ))
                    })?;
                let expected = provider.fragment_value(existing.metadata())?;
                let actual = provider.fragment_value(merged)?;
                if actual != expected {
                    return Err(Error::invalid_input(format!(
                        "Merge cannot change fragment {} identity clustering key from '{}' to '{}'",
                        merged.id,
                        expected.to_canonical_string(),
                        actual.to_canonical_string()
                    )));
                }
                let existing = existing.metadata();
                if merged.physical_rows != existing.physical_rows
                    || merged.overlays != existing.overlays
                    || merged.deletion_file != existing.deletion_file
                    || merged.row_id_meta != existing.row_id_meta
                    || merged.metadata != existing.metadata
                    || !merged.files.starts_with(&existing.files)
                {
                    return Err(Error::invalid_input(format!(
                        "Merge must preserve existing rows and metadata of clustered fragment {}",
                        merged.id
                    )));
                }
                for file in &merged.files[existing.files.len()..] {
                    validate_file(table, file)?;
                    if file
                        .fields
                        .iter()
                        .any(|id| table.schema().field_by_id(*id).is_some())
                    {
                        return Err(Error::invalid_input(format!(
                            "Merge can only add columns to clustered fragment {}",
                            merged.id
                        )));
                    }
                }
            }
        }
        Operation::Delete { .. }
        | Operation::CreateIndex { .. }
        | Operation::ReserveFragments { .. }
        | Operation::UpdateConfig { .. }
        | Operation::UpdateBases { .. } => {}
        _ => {
            return Err(Error::not_supported(format!(
                "Operation {} is unsupported on tables with an enforced identity clustering provider",
                operation.name()
            )));
        }
    }
    Ok(())
}

/// Validate manifest state transitions for enforced identity clustering.
pub(super) fn validate_transition(
    parent: &Manifest,
    candidate: &Manifest,
    operation: &Operation,
    indices: &[IndexMetadata],
    detached: bool,
) -> Result<()> {
    let previous = IdentityClusteringProvider::from_manifest_for_write(parent)?;
    let next = IdentityClusteringProvider::from_manifest_for_write(candidate)?;

    if previous.is_some() && next.is_none() {
        return Err(Error::invalid_input(
            "An active enforced identity clustering provider cannot be removed",
        ));
    }
    let Some(provider) = next else {
        return Ok(());
    };

    if let Some(prev) = &previous {
        IdentityClusteringProvider::validate_evolution(prev, &provider)?;
    } else {
        if detached {
            return Err(Error::invalid_input(
                "An enforced identity clustering provider cannot be activated by a detached commit",
            ));
        }
        if !(matches!(operation, Operation::UpdateConfig { .. })
            && parent.fragments.is_empty()
            && candidate.fragments.is_empty()
            && provider.clustering_id() > parent.max_clustering_id)
        {
            return Err(Error::invalid_input(
                "An enforced identity clustering provider can only be activated on an empty table with UpdateConfig",
            ));
        }
    }

    if indices.iter().any(|index| index.name == MEM_WAL_INDEX_NAME) {
        return Err(Error::not_supported(
            "Enforced identity clustering is unsupported on tables with MemWAL enabled",
        ));
    }
    if let Some(prev) = &previous {
        let id = prev.clustering_id();
        let old_definition = parent.clustering.iter().find(|def| def.id == id);
        let new_definition = candidate.clustering.iter().find(|def| def.id == id);
        if old_definition != new_definition {
            return Err(Error::invalid_input(
                "The active identity clustering definition must be preserved",
            ));
        }
        for &base_id in prev.routes().values() {
            if parent.base_paths.get(&base_id) != candidate.base_paths.get(&base_id) {
                return Err(Error::invalid_input(format!(
                    "Registered base ID {base_id} referenced by identity clustering routes must be preserved"
                )));
            }
        }
    }
    Ok(())
}

fn validate_file(table: &Table, file: &DataFile) -> Result<()> {
    if file.path.is_empty()
        || matches!(file.path.as_str(), "." | "..")
        || file.path.contains(['/', '\\', '%', '\0'])
    {
        return Err(Error::invalid_input(format!(
            "Invalid clustered data filename '{}'",
            file.path
        )));
    }
    if file.file_version()? == ConcreteFileVersion::V1 {
        return Err(Error::invalid_input(format!(
            "Clustered data file '{}' must be V2",
            file.path
        )));
    }
    if let Some(base_id) = file.base_id
        && (base_id == 0 || !table.manifest.base_paths.contains_key(&base_id))
    {
        return Err(Error::invalid_input(format!(
            "Clustered data file '{}' references unregistered base ID {base_id}",
            file.path
        )));
    }
    Ok(())
}

struct FragmentValidator {
    table: Arc<Table>,
    provider: IdentityClusteringProvider,
    projection: Arc<Schema>,
    read_config: FragReadConfig,
}

impl FragmentValidator {
    fn new(table: &Table, provider: IdentityClusteringProvider) -> Self {
        let projection = Arc::new(table.schema().project_by_ids(&[provider.field_id()], false));
        let read_config = FragReadConfig {
            base_schedulers: Some(BaseSchedulers::max_bandwidth()),
            ..Default::default()
        };
        Self {
            table: Arc::new(table.clone()),
            provider,
            projection,
            read_config,
        }
    }

    async fn validate_fragment(
        &self,
        fragment: &Fragment,
        expected: Option<&IdentityKeyValue>,
    ) -> Result<()> {
        let declared = self.provider.fragment_value(fragment)?;
        if expected.is_some_and(|expected| expected != &declared) {
            return Err(Error::invalid_input(format!(
                "Identity clustering rewrite cannot move fragment {} to key '{}'",
                fragment.id,
                declared.to_canonical_string()
            )));
        }
        if fragment.deletion_file.is_some() || !fragment.overlays.is_empty() {
            return Err(Error::invalid_input(format!(
                "New clustered fragment {} cannot carry a deletion file or overlays",
                fragment.id
            )));
        }

        // Row writes in identity v1 inherit the current route. Column-only
        // DataReplacement has its own explicitly selected destinations.
        let target_base = self.provider.route_for(&declared)?;
        let field_id = self.provider.field_id();
        let invalid_key_mapping = || {
            Error::invalid_input(format!(
                "Fragment {} must store identity clustering field ID {field_id} exactly once",
                fragment.id
            ))
        };
        let mut key_file = None;
        for file in &fragment.files {
            validate_file(&self.table, file)?;
            if file.base_id != target_base {
                return Err(Error::invalid_input(format!(
                    "Clustered file '{}' for key '{}' uses base {:?}, expected current route {:?}",
                    file.path,
                    declared.to_canonical_string(),
                    file.base_id,
                    target_base
                )));
            }
            if file.base_id.is_some()
                && file.fields.iter().any(|id| {
                    self.table
                        .schema()
                        .field_by_id(*id)
                        .is_some_and(|field| field.is_blob_v2())
                })
            {
                return Err(Error::not_supported(
                    "Identity clustering row writes cannot route Blob v2 columns to non-primary bases",
                ));
            }
            for &id in file.fields.iter() {
                if id == field_id && key_file.replace(file).is_some() {
                    return Err(invalid_key_mapping());
                }
            }
        }
        let key_file = key_file.ok_or_else(invalid_key_mapping)?;
        self.validate_key_file(fragment, key_file, &declared).await
    }

    async fn validate_key_file(
        &self,
        fragment: &Fragment,
        key_file: &DataFile,
        expected: &IdentityKeyValue,
    ) -> Result<()> {
        let field_id = self.provider.field_id();
        if key_file.fields.iter().filter(|id| **id == field_id).count() != 1 {
            return Err(Error::invalid_input(format!(
                "File {} must map the identity clustering field ID {field_id} exactly once",
                key_file.path
            )));
        }
        let mut synthetic = fragment.clone();
        if !synthetic.files.iter().any(|f| f == key_file) {
            synthetic.files = vec![key_file.clone()];
        }
        let file_fragment = FileFragment::new(self.table.clone(), synthetic);
        let reader = file_fragment
            .open_reader(key_file, Some(&self.projection), &self.read_config, None)
            .await?
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "File {} does not expose identity clustering field ID {field_id}",
                    key_file.path
                ))
            })?;
        let physical_rows = reader.len() as usize;
        if physical_rows == 0 || fragment.physical_rows != Some(physical_rows) {
            return Err(Error::invalid_input(format!(
                "Fragment {} key row count {physical_rows} does not match declared physical rows {:?}",
                fragment.id, fragment.physical_rows
            )));
        }
        let mut batches = reader.read_all_tasks(8192, self.projection.clone()).await?;
        let mut remaining = physical_rows;
        while let Some(batch) = batches.next().await {
            let batch = batch.task.await?;
            let col = batch.columns().first().ok_or_else(|| {
                Error::invalid_input(format!(
                    "File {} returned no clustering key column",
                    key_file.path
                ))
            })?;
            let all_match = match expected {
                IdentityKeyValue::Utf8(target) => {
                    let values = col.as_string_opt::<i32>().ok_or_else(|| {
                        Error::invalid_input("Identity clustering key column must be Utf8")
                    })?;
                    values.iter().all(|v| v == Some(target.as_str()))
                }
                IdentityKeyValue::Int32(target) => {
                    let values = col.as_primitive_opt::<Int32Type>().ok_or_else(|| {
                        Error::invalid_input("Identity clustering key column must be Int32")
                    })?;
                    values.iter().all(|v| v == Some(*target))
                }
                IdentityKeyValue::Int64(target) => {
                    let values = col.as_primitive_opt::<Int64Type>().ok_or_else(|| {
                        Error::invalid_input("Identity clustering key column must be Int64")
                    })?;
                    values.iter().all(|v| v == Some(*target))
                }
            };
            if !all_match {
                return Err(Error::invalid_input(format!(
                    "Fragment {} contains key values outside its declared identity value '{}'",
                    fragment.id,
                    expected.to_canonical_string()
                )));
            }
            remaining = remaining.checked_sub(col.len()).ok_or_else(|| {
                Error::invalid_input(format!(
                    "File {} returned more rows than its declared row count",
                    key_file.path
                ))
            })?;
        }
        if remaining != 0 {
            return Err(Error::invalid_input(format!(
                "File {} did not return {remaining} of its declared rows",
                key_file.path
            )));
        }
        Ok(())
    }
}
