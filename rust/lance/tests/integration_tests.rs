// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

// NOTE: we only create one integration test binary, to keep compilation overhead down.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Int32Array, LargeListArray, ListArray, MapArray,
    RecordBatch, RecordBatchIterator, StructArray, cast::AsArray, record_batch, types::Int32Type,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field as ArrowField, Fields as ArrowFields, Schema as ArrowSchema};
use arrow_select::concat::concat_batches;
use lance::{
    Dataset, Error, Result,
    dataset::{
        BatchUDF, InsertBuilder, NewColumnTransform, WriteMode, WriteParams,
        scanner::ColumnOrdering,
        write::merge_insert::{MergeInsertBuilder, WhenMatched, WhenNotMatched},
    },
    index::DatasetIndexExt,
};
use lance_file::version::LanceFileVersion;
use lance_index::{IndexType, scalar::ScalarIndexParams};

mod batch_vector_concurrent_opens;
mod cleanup_fri_distributed_concurrency;
mod clone_commit;
mod count_pushdown;
mod deep_clone_managed_blobs;
mod fts_append;
mod fts_combined_fields_concurrency;
mod fts_compound_stats_batching;
mod fts_plan_reconstruction;
mod fts_search_after_hidden_ssot_exports;
mod fts_total_hits_concurrency;
mod ivf_shuffle;
mod json_write;
mod label_list_optimize;
mod mem_wal;
mod mem_wal_pk_block_filter;
mod multivector_eligibility_hidden_ssot_exports;
mod optimize_concurrency;
mod pagination_hidden_ssot_exports;
mod prefilter_union;
#[cfg(feature = "slow_tests")]
mod query;
mod row_offset;
mod scalar_merge;
mod scan_ordering;
mod stable_row_ids;
mod topk_late_materialization;
mod transaction_file;
#[cfg(feature = "slow_tests")]
mod utils;
mod zonemap_statistics_concurrency;

#[tokio::test]
async fn add_columns_udf_rejects_swapped_struct_children() -> Result<()> {
    let input = record_batch!(("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]))?;
    let reader = RecordBatchIterator::new([Ok(input.clone())], input.schema());
    let mut dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await?;
    assert_eq!(dataset.get_fragments().len(), 2);
    let version = dataset.version().version;

    let children = ArrowFields::from(vec![
        ArrowField::new("x", DataType::Int32, false),
        ArrowField::new("y", DataType::Int32, false),
    ]);
    let output_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "point",
        DataType::Struct(children),
        false,
    )]));
    let transform = NewColumnTransform::BatchUDF(BatchUDF {
        mapper: Box::new(|batch| {
            let id = batch["id"].as_primitive::<Int32Type>();
            let x = Arc::new(id.clone()) as ArrayRef;
            let y: ArrayRef = Arc::new(Int32Array::from_iter_values(
                id.values().iter().map(|v| v + 10),
            ));
            let fields = [
                ArrowField::new("x", DataType::Int32, false),
                ArrowField::new("y", DataType::Int32, false),
            ];
            let (children, values) = if id.value(0) == 2 {
                (vec![fields[1].clone(), fields[0].clone()], vec![y, x])
            } else {
                (Vec::from(fields), vec![x, y])
            };
            let point = StructArray::new(children.into(), values, None);
            Ok(RecordBatch::try_from_iter([(
                "point",
                Arc::new(point) as ArrayRef,
            )])?)
        }),
        output_schema,
        result_checkpoint: None,
    });
    let Err(error) = dataset.add_columns(transform, None, Some(2)).await else {
        let stored = dataset
            .scan()
            .project(&["id", "point"])?
            .try_into_batch()
            .await?;
        panic!("accepted swapped Struct children: {stored:?}");
    };
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("does not match write schema"),
        "{error}"
    );
    assert_eq!(dataset.version().version, version);
    Ok(())
}

fn batch_with_container_field_names(item_name: &str, start_id: i32) -> RecordBatch {
    let values: ArrayRef = Arc::new(Int32Array::from(vec![Some(10), None, Some(30)]));
    let item = Arc::new(ArrowField::new(item_name, DataType::Int32, true));
    let offsets = OffsetBuffer::new(vec![0, 1, 1, 1, 3].into());
    let nulls = Some(arrow_buffer::NullBuffer::from(vec![
        true, true, false, true,
    ]));
    let list: ArrayRef = Arc::new(ListArray::new(
        item.clone(),
        offsets.clone(),
        values.clone(),
        nulls.clone(),
    ));
    let large: ArrayRef = Arc::new(LargeListArray::new(
        item,
        OffsetBuffer::new(vec![0i64, 1, 1, 1, 3].into()),
        values.clone(),
        nulls.clone(),
    ));
    let nested: ArrayRef = Arc::new(StructArray::new(
        vec![ArrowField::new("tags", list.data_type().clone(), true)].into(),
        vec![list.clone()],
        nulls.clone(),
    ));
    let lists: ArrayRef = Arc::new(ListArray::new(
        Arc::new(ArrowField::new(item_name, list.data_type().clone(), true)),
        OffsetBuffer::new(vec![0, 1, 2, 3, 4].into()),
        list.clone(),
        None,
    ));
    let structs = StructArray::new(
        vec![ArrowField::new("value", DataType::Int32, true)].into(),
        vec![Arc::new(Int32Array::from(vec![
            Some(10),
            None,
            Some(30),
            Some(40),
        ]))],
        None,
    );
    let fixed: ArrayRef = Arc::new(FixedSizeListArray::new(
        Arc::new(ArrowField::new(
            item_name,
            structs.data_type().clone(),
            true,
        )),
        1,
        Arc::new(structs),
        nulls.clone(),
    ));
    let entries = StructArray::new(
        vec![
            ArrowField::new("key", DataType::Int32, false),
            ArrowField::new("value", DataType::Int32, true),
        ]
        .into(),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3])), values],
        None,
    );
    let map: ArrayRef = Arc::new(MapArray::new(
        Arc::new(ArrowField::new(
            item_name,
            entries.data_type().clone(),
            false,
        )),
        offsets,
        entries,
        nulls,
        false,
    ));
    RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(start_id..start_id + 4)) as ArrayRef,
        ),
        ("list", list),
        ("large", large),
        ("nested", nested),
        ("lists", lists),
        ("fixed", fixed),
        ("map", map),
    ])
    .unwrap()
}

#[rstest::rstest]
#[case::append(false, false)]
#[case::merge(true, false)]
#[case::indexed_merge(true, true)]
#[tokio::test]
async fn test_write_with_different_container_field_names(
    #[case] is_merge: bool,
    #[case] is_indexed: bool,
    #[values(("item", "element"), ("element", "item"), ("item", "l"))] names: (&str, &str),
) {
    let (target_name, source_name) = names;
    let target = batch_with_container_field_names(target_name, 0);
    let mut dataset = InsertBuilder::new("memory://")
        .with_params(&WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        })
        .execute(vec![target.clone()])
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let stored_schema = dataset.schema().clone();
    if is_indexed {
        dataset
            .create_index(
                &["id"],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }
    let source = batch_with_container_field_names(source_name, 2);
    let reader = RecordBatchIterator::new(
        [Ok(source.slice(0, 2)), Ok(source.slice(2, 2))],
        source.schema(),
    );
    let dataset = if is_merge {
        let (merged, stats) =
            MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()])
                .unwrap()
                .when_matched(WhenMatched::UpdateAll)
                .when_not_matched(WhenNotMatched::InsertAll)
                .try_build()
                .unwrap()
                .execute_reader(reader)
                .await
                .unwrap();
        assert_eq!((stats.num_updated_rows, stats.num_inserted_rows), (2, 2));
        merged
    } else {
        Arc::new(
            InsertBuilder::new(Arc::new(dataset))
                .with_params(&WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                })
                .execute_stream(reader)
                .await
                .unwrap(),
        )
    };
    assert_eq!(dataset.schema().fields, stored_schema.fields);
    let expected = concat_batches(
        &target.schema(),
        &[
            target.slice(0, if is_merge { 2 } else { 4 }),
            batch_with_container_field_names(target_name, 2),
        ],
    )
    .unwrap();
    let result = if is_merge {
        dataset
            .scan()
            .order_by(Some(vec![ColumnOrdering::asc_nulls_first(
                "id".to_string(),
            )]))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap()
    } else {
        dataset
            .take(&(0..8).collect::<Vec<_>>(), stored_schema)
            .await
            .unwrap()
    };
    assert_eq!(result, expected);
}
