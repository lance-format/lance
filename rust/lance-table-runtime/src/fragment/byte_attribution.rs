// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Which field owns each physical column of a data file.
//!
//! Data file metadata stores the field id of every physical column, but a
//! structural parent may have no column of its own (`column_indices` is `-1`),
//! and a column with no boundary continues the field before it. Planning and
//! reading must attribute bytes the same way, so both use these helpers.

use std::collections::{BTreeMap, HashSet};

use lance_core::datatypes::Schema;
use lance_file::version::ConcreteFileVersion;
use lance_file::versions as file_versions;

/// Column boundaries for byte attribution.
///
/// `slots` is `data_file.fields` zipped with `column_indices`. Every
/// non-negative column index is a boundary, including each repeated tombstone
/// (`-2`). Keying the read map by field id would keep only the last tombstone
/// and treat the earlier column as a continuation of the previous field.
///
/// `field_id_to_column_idx` may also name a v2.0 structural header whose slot
/// was tombstoned. That header is still the field's bytes, so it replaces the
/// tombstone on its column. A replaced value column is not put back, and its
/// tombstone stays a boundary.
pub fn column_byte_owners(
    slots: &[(i32, i32)],
    field_id_to_column_idx: &BTreeMap<u32, u32>,
) -> BTreeMap<u32, u32> {
    let mut owners = BTreeMap::new();
    let mut slotted_field_ids = HashSet::new();
    for &(field_id, column_index) in slots {
        if column_index < 0 {
            continue;
        }
        owners.insert(column_index as u32, field_id as u32);
        slotted_field_ids.insert(field_id as u32);
    }
    for (&field_id, &column_idx) in field_id_to_column_idx {
        if !slotted_field_ids.contains(&field_id) {
            owners.insert(column_idx, field_id);
        }
    }
    owners
}

/// Bytes of a column with no boundary extend the field that owns the previous
/// column. Columns before the first boundary stay on field 0, matching the
/// historical default.
pub fn attribute_column_bytes(
    owners: &BTreeMap<u32, u32>,
    column_sizes: &[u64],
) -> Vec<(u32, u64)> {
    let mut stats = Vec::with_capacity(column_sizes.len());
    let mut current_field_id = 0;
    for (column_idx, size_bytes) in column_sizes.iter().copied().enumerate() {
        if let Some(field_id) = owners.get(&(column_idx as u32)) {
            current_field_id = *field_id;
        }
        stats.push((current_field_id, size_bytes));
    }
    stats
}

/// Adds the physical column of a v2.0 structural header whose manifest slot was
/// tombstoned.
///
/// A child rewrite can tombstone its ancestor ids in the manifest, but a v2.0
/// file still needs those physical headers to read its other children, and the
/// header's bytes still belong to the live field. `projection` is this file's
/// live schema ([`lance_table::format::DataFile::schema`]) and `file_schema` the
/// schema stored in the footer; the header's column index comes from the file's
/// own column layout.
///
/// Only structural headers missing from `field_id_to_column_idx` are added, so a
/// header whose entire subtree moved elsewhere is not recovered.
pub fn recover_v2_0_structural_headers(
    version: ConcreteFileVersion,
    file_schema: &Schema,
    projection: &Schema,
    field_id_to_column_idx: &mut BTreeMap<u32, u32>,
) {
    if version != ConcreteFileVersion::V2_0 {
        return;
    }
    let missing_headers = projection
        .fields_pre_order()
        .filter(|field| {
            let logical_type = &field.logical_type;
            (logical_type.is_struct() || logical_type.is_list() || logical_type.is_large_list())
                && !field.is_packed_struct()
                && !field.is_blob()
                && !field_id_to_column_idx.contains_key(&(field.id as u32))
        })
        .map(|field| field.id)
        .collect::<HashSet<_>>();
    if missing_headers.is_empty() {
        return;
    }
    let (field_ids, column_indices) = file_versions::data_file_columns(version, file_schema);
    field_id_to_column_idx.extend(
        field_ids
            .into_iter()
            .zip(column_indices)
            .filter(|(field_id, _)| missing_headers.contains(field_id))
            .map(|(field_id, column_index)| (field_id as u32, column_index as u32)),
    );
}

#[cfg(test)]
mod tests {
    use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};

    use super::*;

    fn struct_schema() -> Schema {
        let arrow = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new(
                "s",
                DataType::Struct(Fields::from(vec![
                    ArrowField::new("x", DataType::Int32, true),
                    ArrowField::new("y", DataType::Int32, true),
                ])),
                true,
            ),
        ]);
        Schema::try_from(&arrow).unwrap()
    }

    #[test]
    fn recovers_a_tombstoned_v2_0_structural_header() {
        let schema = struct_schema();
        let struct_field = schema.field("s").unwrap();
        let struct_id = struct_field.id as u32;
        // A v2.0 file lays the struct header out between `id` and its children.
        let slots = [
            (schema.field("id").unwrap().id, 0),
            (struct_field.id, -2),
            (struct_field.children[0].id, 2),
            (struct_field.children[1].id, 3),
        ];
        let mut owners = BTreeMap::from_iter(slots.iter().copied().filter_map(
            |(field_id, column_index)| {
                (column_index >= 0).then_some((field_id as u32, column_index as u32))
            },
        ));
        assert!(!owners.contains_key(&struct_id));

        recover_v2_0_structural_headers(ConcreteFileVersion::V2_0, &schema, &schema, &mut owners);

        assert_eq!(owners.get(&struct_id), Some(&1));
    }

    #[test]
    fn leaves_later_versions_and_moved_subtrees_unchanged() {
        let schema = struct_schema();
        let struct_id = schema.field("s").unwrap().id as u32;
        let mut owners = BTreeMap::new();

        recover_v2_0_structural_headers(ConcreteFileVersion::V2_1, &schema, &schema, &mut owners);
        assert!(owners.is_empty(), "only v2.0 keeps the header as a column");

        let empty: Schema = Schema::try_from(&ArrowSchema::empty()).unwrap();
        recover_v2_0_structural_headers(ConcreteFileVersion::V2_0, &schema, &empty, &mut owners);
        assert!(
            owners.is_empty(),
            "a subtree that moved out of this file is not recovered"
        );
        assert!(!owners.contains_key(&struct_id));
    }
}
