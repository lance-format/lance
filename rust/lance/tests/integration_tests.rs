// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

// NOTE: we only create one integration test binary, to keep compilation overhead down.

use std::sync::Arc;

use arrow_array::{
    ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StructArray, cast::AsArray,
    record_batch, types::Int32Type,
};
use arrow_schema::{DataType, Field as ArrowField, Fields as ArrowFields, Schema as ArrowSchema};
use lance::{
    Dataset, Error, Result,
    dataset::{BatchUDF, NewColumnTransform, WriteParams},
};
use lance_file::version::LanceFileVersion;

mod clone_commit;
mod count_pushdown;
mod fts_append;
mod fts_plan_reconstruction;
mod json_write;
mod label_list_optimize;
mod mem_wal;
mod optimize_concurrency;
mod prefilter_union;
#[cfg(feature = "slow_tests")]
mod query;
mod scalar_merge;
mod scan_ordering;
mod topk_late_materialization;
mod transaction_file;
#[cfg(feature = "slow_tests")]
mod utils;

// Downstream async callers share the thread stack with the scanner's poll frames.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filtered_scan_on_a_bounded_stack() {
    let batch = record_batch!(("value", Int32, [1, 2, 3])).unwrap();
    let expected = batch.slice(1, 2);
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let runtime = tokio::runtime::Handle::current();
    let result = std::thread::Builder::new()
        .stack_size(416 * 1024)
        .spawn(move || {
            let mut scan = dataset.scan();
            scan.filter("value > 1").unwrap();
            runtime.block_on(scan.try_into_batch()).unwrap()
        })
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(result, expected);
}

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
