// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int32Array, ListArray, RecordBatch,
    RecordBatchIterator,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_arrow::FixedSizeListArrayExt;
use lance_file::version::LanceFileVersion;
use lance_index::IndexType;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_linalg::distance::MetricType;
use rstest::rstest;

use crate::dataset::{ColumnAlteration, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::vector::VectorIndexParams;
use crate::session::index_caches::IndexMetadataKey;
use crate::{Dataset, Error, Result};

#[derive(Clone, Copy)]
enum IndexedChildCastCase {
    LabelList,
    Multivector,
}

#[rstest]
#[case::label_list(IndexedChildCastCase::LabelList)]
#[case::multivector(IndexedChildCastCase::Multivector)]
#[tokio::test]
async fn test_alter_columns_child_cast_fails_with_attached_index(
    #[case] case: IndexedChildCastCase,
) -> Result<()> {
    let (list_array, target_type) = match case {
        IndexedChildCastCase::LabelList => {
            let values = Int32Array::from(vec![1, 2, 2, 3, 1, 3, 4, 2, 1, 4, 3, 1, 2]);
            let item = Arc::new(ArrowField::new("item", DataType::Int32, true));
            let offsets = OffsetBuffer::from_lengths([2, 2, 1, 2, 1, 2, 1, 2]);
            (
                Arc::new(ListArray::new(item, offsets, Arc::new(values), None)) as ArrayRef,
                DataType::Int64,
            )
        }
        IndexedChildCastCase::Multivector => {
            const DIM: i32 = 8;
            const NUM_ROWS: usize = 8;
            const VECS_PER_ROW: usize = 2;
            let vals = Float32Array::from_iter_values(
                (0..NUM_ROWS * VECS_PER_ROW * DIM as usize).map(|i| ((i % 7) as f32 + 1.0) * 0.25),
            );
            let fsl = FixedSizeListArray::try_new_from_values(vals, DIM)?;
            let item = Arc::new(ArrowField::new("item", fsl.data_type().clone(), true));
            let offsets = OffsetBuffer::from_lengths(std::iter::repeat_n(VECS_PER_ROW, NUM_ROWS));
            (
                Arc::new(ListArray::new(item, offsets, Arc::new(fsl), None)) as ArrayRef,
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float16, true)),
                    DIM,
                ),
            )
        }
    };

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("indexed", list_array.data_type().clone(), false),
        ArrowField::new("unindexed", list_array.data_type().clone(), false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..8)),
            list_array.clone(),
            list_array,
        ],
    )?;
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        }),
    )
    .await?;
    assert_eq!(dataset.fragments().len(), 2);

    match case {
        IndexedChildCastCase::LabelList => {
            let params = ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList);
            dataset
                .create_index(
                    &["indexed"],
                    IndexType::LabelList,
                    Some("indexed_idx".to_string()),
                    &params,
                    false,
                )
                .await?;
        }
        IndexedChildCastCase::Multivector => {
            let params = VectorIndexParams::ivf_flat(1, MetricType::Cosine);
            dataset
                .create_index(
                    &["indexed"],
                    IndexType::Vector,
                    Some("indexed_idx".to_string()),
                    &params,
                    false,
                )
                .await?;
        }
    }

    let version_before = dataset.version().version;
    let schema_before = dataset.schema().clone();
    let indices_before = dataset.load_indices().await?;
    assert_eq!(indices_before.len(), 1);
    assert_eq!(indices_before[0].name, "indexed_idx");

    let indexed_cast =
        ColumnAlteration::new("indexed.item".to_string()).cast_to(target_type.clone());
    let err = dataset
        .alter_columns(std::slice::from_ref(&indexed_cast))
        .await
        .expect_err("casting a child of an indexed list column should fail");
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    let msg = err.to_string();
    assert!(
        msg.contains("indexed.item") && msg.contains("indexed_idx"),
        "error should mention cast field and index name, got: {msg}"
    );
    assert!(
        msg.contains("drop_index"),
        "error should suggest remediation, got: {msg}"
    );
    assert_eq!(dataset.version().version, version_before);
    assert_eq!(dataset.schema(), &schema_before);
    assert_eq!(
        dataset.load_indices().await?.as_ref(),
        indices_before.as_ref()
    );

    // Casting the same child shape on an unindexed column still succeeds
    // and leaves the unrelated index attached.
    dataset
        .alter_columns(&[
            ColumnAlteration::new("unindexed.item".to_string()).cast_to(target_type.clone())
        ])
        .await?;
    assert_eq!(
        dataset
            .schema()
            .field("unindexed.item")
            .unwrap()
            .data_type(),
        target_type
    );
    assert_eq!(dataset.load_indices().await?.len(), 1);

    // Dropping the index unblocks casting the previously indexed child.
    dataset.drop_index("indexed_idx").await?;
    dataset.alter_columns(&[indexed_cast]).await?;
    assert_eq!(
        dataset.schema().field("indexed.item").unwrap().data_type(),
        target_type
    );
    dataset.validate().await?;
    Ok(())
}

/// Puts an index entry straight into the session's index cache, so that a
/// test can give it either layout of `fields` for a covering index.
async fn insert_cached_index(
    dataset: &Dataset,
    name: &str,
    fields: &[&str],
    covering_fields: &[&str],
) {
    let field_id = |path: &str| dataset.schema().field_id(path).unwrap();
    let index = lance_table::format::IndexMetadata {
        uuid: uuid::Uuid::new_v4(),
        name: name.to_string(),
        fields: fields.iter().map(|path| field_id(path)).collect(),
        covering_fields: covering_fields.iter().map(|path| field_id(path)).collect(),
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(dataset.fragment_bitmap().as_ref().clone()),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
        column_group_id: None,
        content_digest: None,
    };
    let metadata_key = IndexMetadataKey {
        version: dataset.manifest.version,
        store_identity: &dataset.table_state.storage.store_prefix,
        e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
    };
    dataset
        .index_cache
        .insert_with_key(&metadata_key, Arc::new(vec![index]))
        .await;
}

#[rstest]
#[case::suffix(&["list_col", "carried"])]
#[case::keys_only(&["list_col"])]
#[tokio::test]
async fn test_alter_columns_cast_fails_for_covered_list_child_index(
    #[case] fields: &[&str],
) -> Result<()> {
    let make_list = || -> ArrayRef {
        let values = Int32Array::from(vec![1, 2, 3, 4]);
        let item = Arc::new(ArrowField::new("item", DataType::Int32, true));
        let offsets = OffsetBuffer::from_lengths([1, 1, 1, 1]);
        Arc::new(ListArray::new(item, offsets, Arc::new(values), None))
    };
    let list_type = make_list().data_type().clone();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("list_col", list_type.clone(), false),
        ArrowField::new("carried", list_type.clone(), false),
        ArrowField::new("other", list_type, false),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![make_list(), make_list(), make_list()])?;
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        }),
    )
    .await?;

    insert_cached_index(&dataset, "covered", fields, &["carried"]).await;

    let err = dataset
        .alter_columns(
            &[ColumnAlteration::new("carried.item".to_string()).cast_to(DataType::Int64)],
        )
        .await
        .expect_err("casting a child of a covered list column should fail");
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    let msg = err.to_string();
    assert!(
        msg.contains("[carried.item]") && msg.contains("[covered]"),
        "error should name cast path and index, got: {msg}"
    );

    // An unrelated list column child is still allowed.
    dataset
        .alter_columns(&[ColumnAlteration::new("other.item".to_string()).cast_to(DataType::Int64)])
        .await?;
    assert_eq!(
        dataset.schema().field("other.item").unwrap().data_type(),
        DataType::Int64
    );
    Ok(())
}
