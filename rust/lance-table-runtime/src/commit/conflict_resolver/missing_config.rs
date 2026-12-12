// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The check for an `UpdateConfig` whose read version is separated from the
//! latest version by cleaned-up versions.

use lance_core::datatypes::{NullabilityComparison, Schema, SchemaCompareOptions};
use lance_table::transaction::UpdateMap;

use super::*;

impl TransactionRebase<'_> {
    /// Refuse a config or metadata update when a field or a key it updates
    /// changed in cleaned-up history.
    ///
    /// The missing transactions never reach `check_update_config_txn`, so the
    /// manifests of the read version and of the latest one are compared
    /// instead; see `update_config_targets_changed`.
    pub(crate) fn check_missing_config_changes(
        &self,
        missing: &[u64],
        read: &Manifest,
        latest: &Manifest,
    ) -> Result<()> {
        if missing.is_empty()
            || !update_config_targets_changed(&self.transaction.operation, read, latest)
        {
            return Ok(());
        }
        let latest_version = latest.version;
        Err(Error::retryable_commit_conflict_source(
            latest_version,
            format!(
                "versions {missing:?} between transaction read version {} and latest \
                 version {latest_version} were cleaned up, so {} cannot safely check \
                 conflicts with changes to the fields and keys it updates; retry the \
                 operation on the latest version",
                self.transaction.read_version, self.transaction.operation
            )
            .into(),
        ))
    }
}

/// Whether a field or a key that `operation` updates differs between `read`
/// and `latest`, the manifests at the transaction's read version and at the
/// latest version.
///
/// Field metadata updates are keyed by field id. An id that was dropped has
/// nothing left to update, and one that an overwrite gave to another column
/// would put the metadata on that column, where a primary key marker can
/// never be removed again. A key whose value changed was written by a
/// transaction this one never read, which `check_update_config_txn` refuses
/// when it can see that transaction. A replacement drops every key it does
/// not restate, so the whole map must be unchanged.
///
/// Changes to other fields and to other keys are not conflicts, and neither
/// is a change to the metadata or the nullability of a field nested in an
/// updated one. A field whose update sets nothing is not checked.
pub(super) fn update_config_targets_changed(
    operation: &Operation,
    read: &Manifest,
    latest: &Manifest,
) -> bool {
    let Operation::UpdateConfig {
        config_updates,
        table_metadata_updates,
        schema_metadata_updates,
        field_metadata_updates,
    } = operation
    else {
        return false;
    };
    let map_changed = |update: &Option<UpdateMap>,
                       read: &HashMap<String, String>,
                       latest: &HashMap<String, String>| {
        update
            .as_ref()
            .is_some_and(|update| updated_keys_changed(update, read, latest))
    };
    map_changed(config_updates, &read.config, &latest.config)
        || map_changed(
            table_metadata_updates,
            &read.table_metadata,
            &latest.table_metadata,
        )
        || map_changed(
            schema_metadata_updates,
            &read.schema.metadata,
            &latest.schema.metadata,
        )
        || field_metadata_updates
            .iter()
            // An update that sets nothing changes nothing, whatever happened
            // to its field.
            .filter(|(_, update)| update.replace || !update.update_entries.is_empty())
            .any(|(field_id, update)| {
                match (
                    read.schema.field_by_id(*field_id),
                    latest.schema.field_by_id(*field_id),
                ) {
                    (Some(read_field), Some(latest_field)) => {
                        field_changed(&read.schema, &latest.schema, *field_id)
                            || updated_keys_changed(
                                update,
                                &read_field.metadata,
                                &latest_field.metadata,
                            )
                    }
                    _ => true,
                }
            })
}

/// Whether the field with id `field_id` is another field in `latest` than in
/// `read`.
///
/// It is the same field when it, every field that contains it and every field
/// nested in it have the same id, name and logical type in both. Nested
/// fields are compared in place and never looked up by id: an overwrite hands
/// the ids out again, so an id can come back on another column of the same
/// type, under another parent of the same name, or on the same path under
/// another container kind. Metadata and nullability are not compared, so a
/// metadata update on a nested field does not conflict with this one.
fn field_changed(read: &Schema, latest: &Schema, field_id: FieldId) -> bool {
    let (Some(read_path), Some(latest_path)) = (
        read.field_ancestry_by_id(field_id),
        latest.field_ancestry_by_id(field_id),
    ) else {
        return true;
    };
    let same_path = read_path
        .iter()
        .map(|field| (field.id, &field.name, &field.logical_type))
        .eq(latest_path
            .iter()
            .map(|field| (field.id, &field.name, &field.logical_type)));
    let same_nested_fields = SchemaCompareOptions {
        compare_field_ids: true,
        compare_nullability: NullabilityComparison::Ignore,
        ..Default::default()
    };
    !same_path
        || !read_path
            .last()
            .zip(latest_path.last())
            .is_some_and(|(read_field, latest_field)| {
                read_field.compare_with_options(latest_field, &same_nested_fields)
            })
}

/// Whether a key that `update` sets or deletes has another value in `latest`
/// than in `read`, or any key at all when `update` replaces the map.
fn updated_keys_changed(
    update: &UpdateMap,
    read: &HashMap<String, String>,
    latest: &HashMap<String, String>,
) -> bool {
    if update.replace {
        return read != latest;
    }
    update
        .update_entries
        .iter()
        .any(|entry| read.get(&entry.key) != latest.get(&entry.key))
}
