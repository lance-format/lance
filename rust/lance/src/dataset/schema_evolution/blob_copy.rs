// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{DataType, Field as ArrowField, Fields as ArrowFields, Schema as ArrowSchema};
use lance_arrow::{BLOB_META_KEY, RecordBatchExt};
use lance_core::datatypes::BlobV2Layout;
use lance_encoding::constants::PACKED_STRUCT_META_KEY;

use crate::Result;

/// Drop the storage metadata from every Blob v2 descriptor in `field`, or return
/// `None` if there is none. The metadata marks the struct as a blob column, but
/// a copy of a descriptor is stored as an ordinary struct.
fn plain_descriptor_field(field: &ArrowField) -> Option<ArrowField> {
    let plain = |item: &Arc<ArrowField>| plain_descriptor_field(item).map(Arc::new);
    let data_type = match field.data_type() {
        DataType::Struct(children)
            if field.metadata().contains_key(BLOB_META_KEY)
                && BlobV2Layout::classify(children) == Some(BlobV2Layout::Descriptor) =>
        {
            let mut metadata = field.metadata().clone();
            metadata.remove(BLOB_META_KEY);
            metadata.remove(PACKED_STRUCT_META_KEY);
            return Some(field.clone().with_metadata(metadata));
        }
        DataType::Struct(children) => DataType::Struct(plain_descriptor_fields(children)?),
        DataType::List(item) => DataType::List(plain(item)?),
        DataType::LargeList(item) => DataType::LargeList(plain(item)?),
        DataType::FixedSizeList(item, size) => DataType::FixedSizeList(plain(item)?, *size),
        DataType::Map(entries, sorted) => DataType::Map(plain(entries)?, *sorted),
        _ => return None,
    };
    Some(field.clone().with_data_type(data_type))
}

fn plain_descriptor_fields(fields: &ArrowFields) -> Option<ArrowFields> {
    let plain = fields
        .iter()
        .map(|field| plain_descriptor_field(field))
        .collect::<Vec<_>>();
    plain.iter().any(Option::is_some).then(|| {
        fields
            .iter()
            .zip(plain)
            .map(|(field, plain)| plain.map_or_else(|| field.clone(), Arc::new))
            .collect()
    })
}

pub(super) fn plain_descriptor_schema(schema: Arc<ArrowSchema>) -> Arc<ArrowSchema> {
    match plain_descriptor_fields(schema.fields()) {
        Some(fields) => Arc::new(ArrowSchema::new_with_metadata(
            fields,
            schema.metadata().clone(),
        )),
        None => schema,
    }
}

pub(super) fn plain_descriptor_batch(batch: RecordBatch) -> Result<RecordBatch> {
    match plain_descriptor_fields(batch.schema_ref().fields()) {
        Some(fields) => Ok(batch.project_by_schema(&ArrowSchema::new(fields))?),
        None => Ok(batch),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow_array::cast::AsArray;
    use arrow_array::{Array, Int32Array, ListArray, RecordBatchIterator, StructArray};
    use arrow_buffer::{NullBuffer, OffsetBuffer};
    use lance_core::datatypes::BLOB_V2_DESC_TYPE;
    use lance_file::version::LanceFileVersion;
    use rstest::rstest;

    use super::*;
    use crate::Dataset;
    use crate::dataset::{BatchUDF, NewColumnTransform, WriteParams};

    /// Rows with a blob in a struct and in a list of structs.
    fn nested_blob_batch() -> Result<RecordBatch> {
        let mut blobs = crate::BlobArrayBuilder::new(3);
        blobs.push_bytes(b"abc")?;
        blobs.push_null()?;
        blobs.push_empty()?;
        let count = ArrowField::new("n", DataType::Int32, false)
            .with_metadata(HashMap::from([("custom".into(), "keep".into())]));
        let meta = StructArray::try_new(
            vec![count, crate::blob_field("video", true)].into(),
            vec![
                Arc::new(Int32Array::from(vec![10, 20, 30])),
                blobs.finish()?,
            ],
            None,
        )?;

        let mut blobs = crate::BlobArrayBuilder::new(2);
        blobs.push_bytes(b"xy")?;
        blobs.push_null()?;
        let items = StructArray::try_new(
            vec![crate::blob_field("clip", true)].into(),
            vec![blobs.finish()?],
            None,
        )?;
        let items = ListArray::try_new(
            Arc::new(ArrowField::new("item", items.data_type().clone(), true)),
            OffsetBuffer::from_lengths([2, 0, 0]),
            Arc::new(items),
            Some(NullBuffer::from(vec![true, false, true])),
        )?;

        let schema = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("meta", meta.data_type().clone(), true),
            ArrowField::new("items", items.data_type().clone(), true),
        ]);
        Ok(RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2])),
                Arc::new(meta),
                Arc::new(items),
            ],
        )?)
    }

    /// Without live rows only the schema is committed, so a wrong one is not
    /// caught by a writer.
    #[rstest]
    #[tokio::test]
    async fn test_add_columns_copies_nested_blob_v2_descriptors(
        #[values(false, true)] udf: bool,
        #[values(false, true)] all_deleted: bool,
    ) -> Result<()> {
        let batch = nested_blob_batch()?;
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.get_fragments().len(), 2);
        if all_deleted {
            dataset.delete("true").await?;
        }

        // Python also takes the output schema of a UDF from a scan.
        let copy_schema = |schema: &ArrowSchema| -> Result<Arc<ArrowSchema>> {
            Ok(Arc::new(ArrowSchema::new(vec![
                schema.field_with_name("meta")?.clone().with_name("meta2"),
                schema.field_with_name("items")?.clone().with_name("items2"),
            ])))
        };
        let transform = if udf {
            let scanned = dataset.scan().try_into_batch().await?;
            NewColumnTransform::BatchUDF(BatchUDF {
                output_schema: copy_schema(scanned.schema_ref())?,
                mapper: Box::new(move |batch| {
                    Ok(RecordBatch::try_new(
                        copy_schema(batch.schema_ref())?,
                        vec![batch["meta"].clone(), batch["items"].clone()],
                    )?)
                }),
                result_checkpoint: None,
            })
        } else {
            NewColumnTransform::SqlExpressions(vec![
                (
                    "meta2".into(),
                    "CASE WHEN id < 9 THEN meta ELSE NULL END".into(),
                ),
                ("items2".into(), "items".into()),
            ])
        };
        dataset
            .add_columns(transform, Some(vec!["meta".into(), "items".into()]), None)
            .await?;
        dataset.validate().await?;

        for path in ["meta2.video", "items2.item.clip"] {
            let field = dataset.schema().field(path).unwrap();
            assert_eq!(field.data_type(), *BLOB_V2_DESC_TYPE, "{path}");
            assert!(field.metadata.is_empty(), "{path}: {:?}", field.metadata);
        }
        let count = dataset.schema().field("meta2.n").unwrap();
        assert_eq!(count.metadata["custom"], "keep");

        let rows = dataset.scan().try_into_batch().await?;
        assert_eq!(rows.num_rows(), if all_deleted { 0 } else { 3 });
        let (meta, copy) = (rows["meta"].as_struct(), rows["meta2"].as_struct());
        assert_eq!(&copy["n"], &meta["n"]);
        assert_eq!(&copy["video"], &meta["video"]);
        let (items, copy) = (rows["items"].as_list::<i32>(), rows["items2"].as_list());
        assert_eq!(copy.offsets(), items.offsets());
        assert_eq!(copy.nulls(), items.nulls());
        assert_eq!(
            &copy.values().as_struct()["clip"],
            &items.values().as_struct()["clip"]
        );
        Ok(())
    }
}
