// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;

use arrow_schema::DataType;
use lance_arrow::{
    ARROW_EXT_NAME_KEY, BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY,
    BLOB_INLINE_SIZE_THRESHOLD_META_KEY, BLOB_META_KEY, BLOB_PACK_FILE_SIZE_THRESHOLD_META_KEY,
    BLOB_V2_EXT_NAME,
};
use lance_core::{
    Error, Result,
    datatypes::{
        Field, NullabilityComparison, OnMissing, OnTypeMismatch, Schema, SchemaCompareOptions,
        first_decimal32_or_decimal64_field,
    },
    is_system_column,
};
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_io::stream::SendableRecordBatchStream;
use lance_table::feature_flags::enable_managed_blobs_for_new_table;
use lance_table::transaction::{Operation, resolve_arrow_field_ids};

use super::file::writes_blob_v2;
use super::representation::TableRepresentation;
use super::{ExternalBlobMode, WriteMode, WriteParams};
use crate::Table;
use crate::blob::thresholds::{
    blob_dedicated_threshold_from_metadata, blob_inline_threshold_from_metadata,
    blob_pack_file_threshold_from_metadata,
};

fn validate_blob_threshold_metadata_for_append(
    input_schema: &Schema,
    dataset_schema: &Schema,
) -> Result<()> {
    for input_field in &input_schema.fields {
        let Some(dataset_field) = dataset_schema.field(&input_field.name) else {
            continue;
        };
        validate_blob_threshold_metadata_for_field_recursive(input_field, dataset_field)?;
    }

    Ok(())
}

fn validate_blob_threshold_metadata_for_field_recursive(
    input_field: &lance_core::datatypes::Field,
    dataset_field: &lance_core::datatypes::Field,
) -> Result<()> {
    let input_is_blob_v2 = input_field
        .metadata
        .get(ARROW_EXT_NAME_KEY)
        .is_some_and(|extension_name| extension_name == BLOB_V2_EXT_NAME);
    let dataset_is_blob_v2 = dataset_field
        .metadata
        .get(ARROW_EXT_NAME_KEY)
        .is_some_and(|extension_name| extension_name == BLOB_V2_EXT_NAME);
    if input_is_blob_v2 || dataset_is_blob_v2 {
        for (key, read_threshold) in [
            (
                BLOB_INLINE_SIZE_THRESHOLD_META_KEY,
                blob_inline_threshold_from_metadata
                    as fn(&HashMap<String, String>, &str) -> Result<usize>,
            ),
            (
                BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY,
                blob_dedicated_threshold_from_metadata,
            ),
            (
                BLOB_PACK_FILE_SIZE_THRESHOLD_META_KEY,
                blob_pack_file_threshold_from_metadata,
            ),
        ] {
            if !input_field.metadata.contains_key(key) {
                continue;
            }
            let input_value = read_threshold(&input_field.metadata, &input_field.name)?;
            let dataset_value = read_threshold(&dataset_field.metadata, &dataset_field.name)?;
            if input_value != dataset_value {
                return Err(Error::invalid_input(format!(
                    "Cannot append data with blob threshold metadata {key}={input_value} for \
                     field '{}'; the dataset schema has effective value {dataset_value}. Blob \
                     thresholds for existing columns are stored in the dataset schema.",
                    input_field.name,
                )));
            }
        }
    }

    for input_child in &input_field.children {
        let Some(dataset_child) = dataset_field.child(&input_child.name) else {
            continue;
        };
        validate_blob_threshold_metadata_for_field_recursive(input_child, dataset_child)?;
    }

    Ok(())
}

pub fn promote_legacy_blob_schema(schema: &Schema) -> Result<Schema> {
    let mut schema = schema.clone();
    for field in &mut schema.fields {
        field.promote_blob_v2()?;
    }
    schema.try_set_field_id(schema.max_field_id())?;
    Ok(schema)
}

/// Promote copies of the input and target schemas for comparison. For Blob v2
/// writes, align equivalent input list tags to the target so projections from
/// the target retain its existing list tags and field IDs.
pub fn blob_write_comparison_schemas(
    input: &Schema,
    existing_schema: &Schema,
    write_version: ConcreteFileVersion,
) -> Result<(Schema, Schema)> {
    fn has_blob_v2_item(field: &Field) -> bool {
        matches!(
            field.children.as_slice(),
            [item] if item.logical_type.is_struct() && item.is_blob_v2()
        )
    }

    fn align_input_list_types(input: &mut Field, target: &Field) {
        let same_list_kind = (input.logical_type.is_list() && target.logical_type.is_list())
            || (input.logical_type.is_large_list() && target.logical_type.is_large_list());
        // Promotion can leave the list tagged with its original item type.
        // Align the comparison input so the write projection keeps the target's tag.
        if input.logical_type != target.logical_type
            && same_list_kind
            && has_blob_v2_item(input)
            && has_blob_v2_item(target)
        {
            input.logical_type = target.logical_type.clone();
        }
        for input_child in &mut input.children {
            if let Some(target_child) = target.child(&input_child.name) {
                align_input_list_types(input_child, target_child);
            }
        }
    }

    let mut input = promote_legacy_blob_schema(input)?;
    let target = promote_legacy_blob_schema(existing_schema)?;
    if writes_blob_v2(write_version) {
        for input_field in &mut input.fields {
            if let Some(target_field) = target.fields.iter().find(|f| f.name == input_field.name) {
                align_input_list_types(input_field, target_field);
            }
        }
    }
    Ok((input, target))
}

use crate::commit::assign_new_table_field_ids;

pub(super) fn prepare_write_schema(
    dataset: Option<&Table>,
    normalized_converted_schema: Schema,
    params: &WriteParams,
    version: ConcreteFileVersion,
    inherited_field_ids: bool,
) -> Result<Schema> {
    let schema = if dataset.is_none() {
        let mut schema = normalized_converted_schema;
        assign_new_table_field_ids(&mut schema, inherited_field_ids)?;
        if params.features.manages_new_blobs()? {
            enable_managed_blobs_for_new_table(&mut schema, version)?;
        }
        schema
    } else if let Some(dataset) = dataset
        && matches!(params.mode, WriteMode::Append | WriteMode::Create)
    {
        let mut schema_compare_options = schema_compare_options(version);
        schema_compare_options.compare_nullability = NullabilityComparison::Ignore;
        schema_compare_options.allow_missing_if_nullable = true;
        schema_compare_options.ignore_field_order = true;
        validate_blob_threshold_metadata_for_append(
            &normalized_converted_schema,
            dataset.schema(),
        )?;
        if normalized_converted_schema
            .check_compatible(dataset.schema(), &schema_compare_options)
            .is_ok()
        {
            return dataset.schema().project_by_schema(
                &normalized_converted_schema,
                OnMissing::Error,
                OnTypeMismatch::Error,
            );
        }
        let (comparison_schema, promoted_target) =
            blob_write_comparison_schemas(&normalized_converted_schema, dataset.schema(), version)?;
        comparison_schema.check_compatible(&promoted_target, &schema_compare_options)?;
        let mut projected = promoted_target.project_by_schema(
            &comparison_schema,
            OnMissing::Error,
            OnTypeMismatch::Error,
        )?;
        // Inputs for 2.2+ were already promoted before schema preparation.
        // Remaining byte inputs retain the legacy physical layout and the table's field IDs.
        fn restore_legacy_blob_inputs(
            field: &mut lance_core::datatypes::Field,
            input: &lance_core::datatypes::Field,
        ) {
            if input.is_blob() && !input.is_blob_v2() {
                field.logical_type = input.logical_type.clone();
                field.children = input.children.clone();
                field.metadata = input.metadata.clone();
                field.encoding = input.encoding.clone();
            } else if !field.is_blob() {
                for child in &mut field.children {
                    if let Some(input) =
                        input.children.iter().find(|input| input.name == child.name)
                    {
                        restore_legacy_blob_inputs(child, input);
                    }
                }
            }
        }
        for field in &mut projected.fields {
            if let Some(input) = normalized_converted_schema
                .fields
                .iter()
                .find(|input| input.name == field.name)
            {
                restore_legacy_blob_inputs(field, input);
            }
        }
        projected
    } else if let Some(dataset) = dataset
        && matches!(params.mode, WriteMode::Overwrite)
        && dataset.manifest.uses_non_reusable_field_ids()
    {
        // Uncommitted fragment APIs return files without the schema used to
        // write them, so their mappings must already use commit-time IDs.
        // Resolve positional Arrow IDs before the schema enters the writer.
        let mut operation = Operation::Overwrite {
            fragments: Vec::new(),
            schema: normalized_converted_schema,
            config_upsert_values: None,
            initial_bases: None,
        };
        resolve_arrow_field_ids(Some(&dataset.manifest), &mut operation)?;
        match operation {
            Operation::Overwrite { schema, .. } => schema,
            _ => {
                return Err(Error::internal(
                    "Non-reusable field-ID canonicalization changed an Overwrite operation",
                ));
            }
        }
    } else {
        normalized_converted_schema
    };
    Ok(schema)
}

/// Resolve the exact data file version for a write against `existing`, honoring
/// an explicit `params.data_storage_version` override when provided.
pub fn resolve_effective_write_version(
    existing: Option<&Table>,
    params: &WriteParams,
) -> ConcreteFileVersion {
    match existing {
        // Overwriting replaces every file, so an edition applies as on creation.
        Some(_)
            if matches!(params.mode, WriteMode::Overwrite)
                && params.features.edition().is_some() =>
        {
            params.storage_version_or_default()
        }
        Some(table) => params
            .data_storage_version
            .map(LanceFileVersion::resolve)
            .unwrap_or_else(|| table.manifest.data_storage_format.lance_file_format()),
        None => params.storage_version_or_default(),
    }
}

/// Reject conflicting external-blob write parameters before any file I/O.
pub fn validate_external_blob_write_params(params: &WriteParams) -> Result<()> {
    if params.external_blob_mode == ExternalBlobMode::Ingest
        && params.allow_external_blob_outside_bases
    {
        return Err(Error::invalid_input(
            "allow_external_blob_outside_bases only applies when external_blob_mode=\"reference\"",
        ));
    }
    Ok(())
}

/// Reject appending V1 files to a V2 dataset or V2 files to a V1 dataset.
pub fn validate_v1_v2_append_compatibility(
    dataset_version: ConcreteFileVersion,
    write_version: ConcreteFileVersion,
) -> Result<()> {
    if (dataset_version == ConcreteFileVersion::V1) != (write_version == ConcreteFileVersion::V1) {
        return Err(Error::invalid_input(format!(
            "Cannot append data files in version {write_version} to a dataset with default version {dataset_version}: V1 and V2 storage versions cannot be mixed"
        )));
    }
    Ok(())
}

/// Convert string and binary columns in `stream` to the representations
/// expected by `target_schema` for `version`. Returns the converted schema when
/// a representation cast was inserted.
pub fn convert_stream_to_table_representation(
    stream: SendableRecordBatchStream,
    target_schema: &Schema,
    version: ConcreteFileVersion,
) -> Result<(SendableRecordBatchStream, Option<Schema>)> {
    let Some(representation) =
        TableRepresentation::try_new(stream.schema().as_ref(), target_schema, version)
    else {
        return Ok((stream, None));
    };
    let converted_schema = Schema::try_from(representation.schema().as_ref())?;
    Ok((
        representation.convert_stream(stream),
        Some(converted_schema),
    ))
}

/// Promote legacy blob v1 fields to Blob v2 when writing file format >= 2.2.
pub fn promote_legacy_blob_schema_for_version(
    version: ConcreteFileVersion,
    schema: Schema,
) -> Result<Schema> {
    if writes_blob_v2(version) {
        promote_legacy_blob_schema(&schema)
    } else {
        Ok(schema)
    }
}

// Blob promotion replaces a field's type with a struct. Require a Blob on
// both sides before accepting that change, even when another field legitimately
// needs Blob list normalization.
fn can_promote_matched_blobs(actual: &Field, expected: &Field) -> bool {
    let actual_is_blob = actual.is_blob();
    let expected_is_blob = expected.is_blob();
    if actual_is_blob && expected_is_blob {
        return true;
    }
    if (actual_is_blob && !actual.is_blob_v2()) || (expected_is_blob && !expected.is_blob_v2()) {
        return false;
    }
    actual
        .children
        .iter()
        .zip(&expected.children)
        .all(|(actual, expected)| can_promote_matched_blobs(actual, expected))
}

/// Check schema compatibility for a write, falling back to Blob v2 comparison
/// normalization when legacy blob inputs are promoted for `write_version`.
pub fn check_write_schema_compatible(
    actual: &Schema,
    expected: &Schema,
    write_version: ConcreteFileVersion,
    options: &SchemaCompareOptions,
    require_matched_blobs: bool,
) -> Result<()> {
    if let Err(err) = actual.check_compatible(expected, options) {
        if require_matched_blobs
            && (!writes_blob_v2(write_version)
                || !actual
                    .fields
                    .iter()
                    .zip(&expected.fields)
                    .all(|(actual, expected)| can_promote_matched_blobs(actual, expected)))
        {
            return Err(err);
        }
        let (comparison_actual, comparison_expected) =
            blob_write_comparison_schemas(actual, expected, write_version)?;
        comparison_actual.check_compatible(&comparison_expected, options)?;
    }
    Ok(())
}

/// Validate that `schema` does not carry column types or blob layouts
/// unsupported by `version`.
pub fn validate_format_and_blob_schema(
    schema: &Schema,
    version: ConcreteFileVersion,
) -> Result<()> {
    validate_decimal32_and_decimal64(schema, version)?;
    match version {
        ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0 | ConcreteFileVersion::V2_1 => {
            validate_legacy_blob_write_schema(schema, version)
        }
        ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3 => {
            validate_blob_v2_write_schema(schema)
        }
    }
}

pub(super) fn validate_legacy_blob_write_schema(
    schema: &Schema,
    version: ConcreteFileVersion,
) -> Result<()> {
    if schema.fields_pre_order().any(|field| field.is_blob_v2()) {
        return Err(Error::invalid_input(format!(
            "Blob v2 requires file version >= 2.2 (got {version:?})"
        )));
    }
    Ok(())
}

pub(super) fn validate_blob_v2_write_schema(schema: &Schema) -> Result<()> {
    if let Some(blob_field_path) = legacy_blob_field_path(schema) {
        return Err(Error::invalid_input(format!(
            "Legacy blob columns (field metadata key {BLOB_META_KEY:?}) are not supported for file version >= 2.2. Found legacy blob field: {blob_field_path}. Use the blob v2 extension type (ARROW:extension:name = \"lance.blob.v2\") and the new blob APIs (e.g. lance::blob::blob_field / lance::blob::BlobArrayBuilder)."
        )));
    }
    Ok(())
}

fn legacy_blob_field_path(schema: &Schema) -> Option<String> {
    schema
        .fields_pre_order()
        .find(|field| field.metadata.contains_key(BLOB_META_KEY))
        .map(|field| {
            schema
                .field_path(field.id)
                .unwrap_or_else(|_| field.name.clone())
        })
}

/// Reject `Decimal32` and `Decimal64` fields below data storage version 2.3, whose
/// readers cannot parse the `decimal:32` and `decimal:64` logical types.
pub fn validate_decimal32_and_decimal64(
    schema: &Schema,
    version: ConcreteFileVersion,
) -> Result<()> {
    match version {
        ConcreteFileVersion::V2_3 => Ok(()),
        ConcreteFileVersion::V1
        | ConcreteFileVersion::V2_0
        | ConcreteFileVersion::V2_1
        | ConcreteFileVersion::V2_2 => {
            let Some(field) = first_decimal32_or_decimal64_field(schema) else {
                return Ok(());
            };
            let path = schema
                .field_path_minimal(field.id)
                .unwrap_or_else(|_| field.name.clone());
            Err(Error::invalid_input(format!(
                "Column '{path}' has data type {}; Decimal32 and Decimal64 columns require \
                 data storage version 2.3 or later, got {version}",
                field.data_type()
            )))
        }
    }
}

pub fn schema_compare_options(version: ConcreteFileVersion) -> SchemaCompareOptions {
    match version {
        ConcreteFileVersion::V1 => SchemaCompareOptions {
            compare_dictionary: true,
            // Legacy files ignore the packed key and store each field of a
            // struct in its own column.
            allow_missing_packed_struct_fields: true,
            ..Default::default()
        },
        ConcreteFileVersion::V2_0
        | ConcreteFileVersion::V2_1
        | ConcreteFileVersion::V2_2
        | ConcreteFileVersion::V2_3 => SchemaCompareOptions::default(),
    }
}

/// Take the hidden row lineage columns out of a write schema.
///
/// A hidden column is a top-level field that already carries the reserved id
/// of its name, as the writers that spill lineage into a data file assign it.
/// A user column that only shares the name has a non-negative id and stays a
/// user column, to be checked against the dataset schema like any other.
pub(super) fn split_row_lineage_fields(schema: Schema) -> Result<(Schema, Vec<Field>)> {
    let (lineage, user): (Vec<_>, Vec<_>) = schema
        .fields
        .into_iter()
        .partition(|field| lance_core::row_lineage_field_id(&field.name) == Some(field.id));
    // The readers decode these columns as non-nullable `UInt64`, whatever the
    // written type, so any other type would only fail once read back.
    if let Some(field) = lineage
        .iter()
        .find(|field| field.nullable || field.data_type() != DataType::UInt64)
    {
        return Err(Error::internal(format!(
            "hidden row lineage column {} (field id {}) must be a non-nullable UInt64, got \
             {} (nullable: {})",
            field.name,
            field.id,
            field.data_type(),
            field.nullable
        )));
    }
    Ok((
        Schema {
            fields: user,
            metadata: schema.metadata,
        },
        lineage,
    ))
}

/// Zero row limits cannot be honored: a zero `max_rows_per_file` panics when
/// a V2 stream is split into files, and on V1 a zero `max_rows_per_group`
/// chunks the input into no batches, so nothing is written.
pub fn validate_row_limits(version: ConcreteFileVersion, params: &WriteParams) -> Result<()> {
    if params.max_rows_per_file == 0 {
        return Err(Error::invalid_input(
            "max_rows_per_file must be greater than zero",
        ));
    }
    if params.max_rows_per_file > u32::MAX as usize {
        return Err(Error::invalid_input(format!(
            "max_rows_per_file cannot exceed the fragment row capacity of {} rows, got {}",
            u32::MAX,
            params.max_rows_per_file
        )));
    }
    if matches!(version, ConcreteFileVersion::V1) && params.max_rows_per_group == 0 {
        return Err(Error::invalid_input(
            "max_rows_per_group must be greater than zero",
        ));
    }
    Ok(())
}

/// Validate structural write-input schema invariants shared by `InsertBuilder`
/// and `FragmentCreateBuilder` so all write entry points enforce one rule.
pub fn validate_write_input_schema(schema: &Schema, reject_system_columns: bool) -> Result<()> {
    if schema.fields.is_empty() {
        return Err(Error::invalid_input("Cannot write with an empty schema."));
    }
    if reject_system_columns {
        for field in &schema.fields {
            if is_system_column(&field.name) {
                return Err(Error::invalid_input_source(
                    format!(
                        "The column {} is a reserved name and cannot be used in a Lance dataset",
                        field.name
                    )
                    .into(),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::Field as ArrowField;
    use lance_core::{ROW_CREATED_AT_VERSION, ROW_ID, ROW_ID_FIELD_ID};

    fn lance_field(name: &str, data_type: DataType, nullable: bool, id: i32) -> Field {
        let mut field = Field::try_from(&ArrowField::new(name, data_type, nullable)).unwrap();
        field.id = id;
        field
    }
    use rstest::rstest;

    #[rstest]
    #[case::uint64(DataType::UInt64, false, true)]
    #[case::not_uint64(DataType::Int64, false, false)]
    #[case::nullable(DataType::UInt64, true, false)]
    fn split_row_lineage_fields_keys_on_reserved_ids(
        #[case] data_type: DataType,
        #[case] nullable: bool,
        #[case] valid: bool,
    ) {
        let key = lance_field("i", DataType::Int32, false, 0);
        // A user column that only shares a lineage column's name keeps its own
        // id, so it stays with the fields checked against the dataset schema.
        let named_like_lineage = lance_field(ROW_CREATED_AT_VERSION, DataType::UInt64, true, 1);
        let hidden = lance_field(ROW_ID, data_type, nullable, ROW_ID_FIELD_ID);
        let schema = Schema {
            fields: vec![key.clone(), named_like_lineage.clone(), hidden.clone()],
            metadata: HashMap::new(),
        };

        let result = split_row_lineage_fields(schema);
        if !valid {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::Internal { .. }), "{error}");
            assert!(error.to_string().contains("non-nullable UInt64"), "{error}");
            return;
        }
        let (user, lineage) = result.unwrap();
        assert_eq!(user.fields, vec![key, named_like_lineage]);
        // Split out with its reserved id intact.
        assert_eq!(lineage, vec![hidden]);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn rejects_file_limit_above_fragment_row_capacity() {
        let params = WriteParams {
            max_rows_per_file: u32::MAX as usize + 1,
            ..Default::default()
        };

        let error = validate_row_limits(ConcreteFileVersion::V2_0, &params).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("cannot exceed the fragment row capacity"),
            "{error}"
        );
    }

    #[rstest]
    #[case::legacy(ConcreteFileVersion::V1, true)]
    #[case::v2_0(ConcreteFileVersion::V2_0, false)]
    #[case::v2_1(ConcreteFileVersion::V2_1, false)]
    #[case::v2_2(ConcreteFileVersion::V2_2, false)]
    #[case::v2_3(ConcreteFileVersion::V2_3, false)]
    fn only_legacy_files_take_a_partial_packed_struct(
        #[case] version: ConcreteFileVersion,
        #[case] accepted: bool,
    ) {
        let schema = |names: &[&str]| {
            let children = names
                .iter()
                .map(|name| ArrowField::new(*name, DataType::Int64, true))
                .collect();
            let packed = ArrowField::new("w", DataType::Struct(children), true).with_metadata(
                HashMap::from([("lance-encoding:packed".to_string(), "true".to_string())]),
            );
            Schema::try_from(&arrow_schema::Schema::new(vec![packed])).unwrap()
        };
        let table = schema(&["x", "y"]);
        let partial = schema(&["x"]);

        // As an append compares its input, then as a merge insert does.
        let mut options = schema_compare_options(version);
        options.allow_missing_if_nullable = true;
        assert_eq!(partial.check_compatible(&table, &options).is_ok(), accepted);
        let mut options = schema_compare_options(version);
        options.allow_subschema = true;
        assert_eq!(partial.check_compatible(&table, &options).is_ok(), accepted);
    }

    #[test]
    fn shared_write_input_schema_validation_enforces_empty_and_system_column_policy() {
        let empty = Schema {
            fields: vec![],
            metadata: HashMap::new(),
        };
        assert!(validate_write_input_schema(&empty, false).is_err());

        let with_system = Schema {
            fields: vec![lance_field(ROW_ID, DataType::UInt64, false, 0)],
            metadata: HashMap::new(),
        };
        assert!(validate_write_input_schema(&with_system, true).is_err());
        assert!(validate_write_input_schema(&with_system, false).is_ok());
    }
}
