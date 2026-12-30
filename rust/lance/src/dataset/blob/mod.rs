// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

pub mod clone;
#[cfg(test)]
mod compaction;
mod evacuation;
mod managed;
mod materialize;
mod rewrite;
#[cfg(test)]
mod rewrite_tests;
#[cfg(test)]
pub mod test_util;
#[cfg(test)]
mod write;

#[cfg(test)]
mod file_tests;
#[cfg(test)]
mod locate_tests;
#[cfg(test)]
mod read_tests;

use arrow_schema::Field as ArrowField;
use lance_core::datatypes::BLOB_V2_LOGICAL_TYPE;
use lance_table_runtime::blob::locate;

pub use lance_table_runtime::blob::{
    BlobFile, BlobPayloadInventory, BlobPreprocessor, BlobRangeRequest, BlobReadRange, ReadBlob,
    ReadBlobRange, ReadBlobRangesBuilder, ReadBlobRangesStream, ReadBlobsBuilder, ReadBlobsStream,
    prepared_blob_batch_to_descriptors, prepared_blob_ids, prepared_sidecar_bytes,
};
pub(super) use lance_table_runtime::blob::{
    ExternalBaseResolver, SidecarRewrite, live_list_items, validate_external_blob_references,
    validate_updated_external_blob_references,
};
pub(super) use locate::data_file_key_from_path;
pub(super) use managed::{managed_paths, may_be_same_store};
pub use managed::{prepare_blob_descriptors_for_target, preserve_managed_descriptors};
pub use materialize::{
    BlobMaterializationAdmission, BlobMaterializationContext, MaterializedBlobBatch,
    blob_v2_descriptor_schema, materialize_blob_v2_binary_batch_with_admission,
    materialize_blob_v2_binary_batches_with_admission, public_blob_v2_binary_output_schema,
    schema_has_blob_v2_binary_view, split_batch_by_bytes,
};
pub use rewrite::{BlobV2BatchRewritePlan, field_contains_blob_v2, transform_blob_v2_batch};

pub(super) fn logical_blob_field(blob: &ArrowField) -> ArrowField {
    ArrowField::new(
        blob.name(),
        BLOB_V2_LOGICAL_TYPE.clone(),
        blob.is_nullable(),
    )
    .with_metadata(blob.metadata().clone())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow_schema::{DataType, Field as ArrowField, Fields};
    use lance_arrow::{ARROW_EXT_NAME_KEY, BLOB_V2_EXT_NAME};
    use rstest::rstest;

    use super::logical_blob_field;

    #[rstest]
    #[case::nullable(true)]
    #[case::non_nullable(false)]
    fn test_logical_blob_field(#[case] nullable: bool) {
        let metadata = HashMap::from([
            (ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string()),
            ("custom".to_string(), "value".to_string()),
        ]);
        let minimal = ArrowField::new(
            "blob",
            DataType::Struct(Fields::from(vec![
                ArrowField::new("data", DataType::LargeBinary, true),
                ArrowField::new("uri", DataType::Utf8, true),
            ])),
            nullable,
        )
        .with_metadata(metadata.clone());

        let logical = logical_blob_field(&minimal);

        let expected_children = Fields::from(vec![
            ArrowField::new("data", DataType::LargeBinary, true),
            ArrowField::new("uri", DataType::Utf8, true),
            ArrowField::new("position", DataType::UInt64, true),
            ArrowField::new("size", DataType::UInt64, true),
        ]);
        assert_eq!(logical.name(), "blob");
        assert_eq!(logical.is_nullable(), nullable);
        assert_eq!(logical.metadata(), &metadata);
        assert_eq!(logical.data_type(), &DataType::Struct(expected_children));
    }
}
