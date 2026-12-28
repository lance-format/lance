// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The stored fields that SQL expressions in `add_columns` read.

use lance_core::{
    Result,
    datatypes::{Schema, format_field_path_minimal, parse_field_path},
};

/// End a path into a Blob v2 field at the blob. A descriptor child such as
/// `blob.kind` has no stored field ID, so the updater can't read it alone.
pub(super) fn stored_field_path(schema: &Schema, path: String) -> Result<String> {
    let names = parse_field_path(&path)?;
    let names = names.iter().map(String::as_str).collect::<Vec<_>>();
    let mut fields = &schema.fields;
    for (depth, name) in names.iter().enumerate() {
        let Some(field) = fields.iter().find(|field| field.name == *name) else {
            break;
        };
        if field.is_blob_v2() {
            return Ok(format_field_path_minimal(&names[..=depth]));
        }
        fields = &field.children;
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use arrow_array::{Array, Int64Array, RecordBatchIterator, cast::AsArray, types::Int64Type};
    use arrow_schema::{DataType, Field as ArrowField, Fields as ArrowFields};
    use lance_core::Result;
    use lance_datagen::{ArrayGeneratorExt, RowCount, array, gen_batch};
    use lance_file::version::LanceFileVersion;

    use crate::dataset::{Dataset, NewColumnTransform, WriteParams};

    /// A struct field is read without its siblings, such as the bytes of an image.
    #[tokio::test]
    async fn test_add_columns_sql_does_not_read_struct_siblings() -> Result<()> {
        let image = ArrowFields::from(vec![
            ArrowField::new("size", DataType::Int64, true),
            ArrowField::new("bytes", DataType::FixedSizeBinary(4096), true),
        ]);
        let batch = gen_batch()
            .col(
                "image",
                array::rand_struct(image).with_nulls(&[false, true, false, false]),
            )
            .into_batch_rows(RowCount::from(256))?;
        let image = batch["image"].as_struct();
        let sizes = image["size"].as_primitive::<Int64Type>();
        let expected = (0..256)
            .map(|row| image.is_valid(row).then(|| sizes.value(row)))
            .collect::<Int64Array>();
        assert_eq!(expected.null_count(), 64);

        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_1),
                max_rows_per_file: 64,
                ..Default::default()
            }),
        )
        .await?;
        let payload_bytes = 192 * 4096;
        dataset.table_state.storage.io_stats_incremental();
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("size".into(), "image.size".into())]),
                None,
                None,
            )
            .await?;
        let read_bytes = dataset
            .table_state
            .storage
            .io_stats_incremental()
            .read_bytes;
        assert!(read_bytes < payload_bytes / 10, "read {read_bytes} bytes");

        // Another expression can still need the whole struct.
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![
                    ("size_again".into(), "image.size".into()),
                    ("copy".into(), "image".into()),
                ]),
                None,
                None,
            )
            .await?;
        let result = dataset.scan().try_into_batch().await?;
        assert_eq!(result["size"].as_ref(), &expected);
        assert_eq!(result["size_again"].as_ref(), &expected);
        assert_eq!(&result["copy"], &result["image"]);
        Ok(())
    }
}
