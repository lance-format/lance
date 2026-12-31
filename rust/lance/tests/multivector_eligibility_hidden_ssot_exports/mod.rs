// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! External-crate integration tests verifying the minimal `#[doc(hidden)] pub`
//! multivector eligibility SSOT exports on `lance::dataset::mem_wal::scanner`.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{
    Array, FixedSizeListArray, Float32Array, Int32Array, ListArray, RecordBatch, StructArray,
    UInt8Array, UInt64Array, cast::AsArray, types::Int32Type,
};
use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field, Fields, Schema as ArrowSchema};
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::error::DataFusionError;
use datafusion::physical_plan::{ExecutionPlan, collect};
use datafusion::prelude::SessionContext;
use lance::dataset::mem_wal::scanner::{
    MemWalEligibleVectorsExec, MultivectorColumnKind, MultivectorQueryValidation,
    allocate_scoring_column_name, classify_multivector_column, extract_multivector_list_column,
    filter_multivector_batch, filter_multivector_list, gather_fsl_tokens,
    validate_multivector_query,
};
use lance_core::ROW_ID;
use lance_linalg::distance::DistanceType;

#[test]
fn test_classify_and_validate_hidden_ssot_exports() {
    let elem = Arc::new(Field::new("item", DataType::Float32, true));
    let fsl_field = Arc::new(Field::new(
        "item",
        DataType::FixedSizeList(elem.clone(), 2),
        true,
    ));
    let schema = ArrowSchema::new(vec![
        Field::new("mv", DataType::List(fsl_field.clone()), true),
        Field::new("large_mv", DataType::LargeList(fsl_field.clone()), true),
        Field::new(
            "nested",
            DataType::Struct(Fields::from(vec![Field::new(
                "mv",
                DataType::List(fsl_field.clone()),
                true,
            )])),
            true,
        ),
        Field::new("single", DataType::FixedSizeList(elem, 2), true),
    ]);

    let mv_kind = classify_multivector_column(&schema, "mv");
    assert!(mv_kind.is_multivector());
    assert_eq!(
        mv_kind,
        MultivectorColumnKind::SupportedList {
            item_field: fsl_field,
            elem_type: DataType::Float32,
            dim: 2,
        }
    );

    let nested_kind = classify_multivector_column(&schema, "nested.mv");
    assert!(nested_kind.is_multivector());
    assert!(matches!(
        nested_kind,
        MultivectorColumnKind::SupportedList { dim: 2, .. }
    ));

    let large_kind = classify_multivector_column(&schema, "large_mv");
    assert!(large_kind.is_multivector());
    assert_eq!(large_kind, MultivectorColumnKind::UnsupportedLargeList);

    let single_kind = classify_multivector_column(&schema, "single");
    assert!(!single_kind.is_multivector());
    assert_eq!(single_kind, MultivectorColumnKind::NotMultivector);

    assert_eq!(
        classify_multivector_column(&schema, "missing"),
        MultivectorColumnKind::NotMultivector
    );

    // Query validation
    let valid = Float32Array::from(vec![1e-30f32, 0.0, 1.0, 2.0]);
    assert_eq!(
        validate_multivector_query(&valid, 2, DistanceType::Cosine).unwrap(),
        MultivectorQueryValidation::Valid
    );
    let zero_cos = Float32Array::from(vec![1.0f32, 2.0, 0.0, 0.0]);
    assert_eq!(
        validate_multivector_query(&zero_cos, 2, DistanceType::Cosine).unwrap(),
        MultivectorQueryValidation::ZeroNormCosine
    );
    let zero_then_nan = Float32Array::from(vec![0.0f32, 0.0, f32::NAN, 1.0]);
    assert!(validate_multivector_query(&zero_then_nan, 2, DistanceType::Cosine).is_err());

    let u8_q = UInt8Array::from(vec![1u8, 2]);
    assert_eq!(
        validate_multivector_query(&u8_q, 2, DistanceType::Hamming).unwrap(),
        MultivectorQueryValidation::Valid
    );
    assert!(validate_multivector_query(&u8_q, 2, DistanceType::Cosine).is_err());

    // Collision-free scoring column allocation
    let col0 = allocate_scoring_column_name(&[&schema]);
    let colliding = ArrowSchema::new(vec![Field::new(&col0, DataType::Int32, true)]);
    let col1 = allocate_scoring_column_name(&[&schema, &colliding]);
    assert_ne!(col0, col1);
}

#[tokio::test]
async fn test_extract_gather_filter_and_exec_hidden_ssot_exports() {
    let elem = Arc::new(Field::new("item", DataType::Float32, true));
    let item_field = Arc::new(Field::new(
        "item",
        DataType::FixedSizeList(elem.clone(), 2),
        true,
    ));

    // Docs (3 rows):
    // 0: nested struct NULL (backing list has valid token [1, 2]) -> dropped!
    // 1: nested struct valid, tokens [[null(7.0), 2.0], [3.0, 4.0]] -> token 0 dropped, token 1 kept!
    // 2: nested struct valid, tokens [[0.0, 0.0]] -> dropped under Cosine!
    let vals = Float32Array::new(
        ScalarBuffer::from(vec![1.0f32, 2.0, 7.0, 2.0, 3.0, 4.0, 0.0, 0.0]),
        Some(NullBuffer::from(vec![
            true, true, false, true, true, true, true, true,
        ])),
    );
    let fsl = FixedSizeListArray::new(elem.clone(), 2, Arc::new(vals), None);

    // Exercise gather_fsl_tokens directly from external crate.
    let gathered = gather_fsl_tokens(&fsl, &[2, 0]).unwrap();
    let gathered_fsl = gathered.as_fixed_size_list();
    assert_eq!(gathered_fsl.len(), 2);
    assert_eq!(gathered_fsl.values().null_count(), 0);

    let list = ListArray::new(
        item_field.clone(),
        OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 1, 3, 4])),
        Arc::new(fsl),
        None,
    );
    let struct_fields = Fields::from(vec![Field::new("mv", list.data_type().clone(), true)]);
    let nested = StructArray::new(
        struct_fields.clone(),
        vec![Arc::new(list)],
        Some(NullBuffer::from(vec![false, true, true])),
    );

    let mut metadata = HashMap::new();
    metadata.insert("tenant".to_string(), "t1".to_string());
    let schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![
            Field::new("id", DataType::Int32, false),
            Field::new(ROW_ID, DataType::UInt64, true),
            Field::new("nested", DataType::Struct(struct_fields), true),
        ],
        metadata,
    ));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            // WAL-sourced rows legitimately have NULL `_rowid`.
            Arc::new(UInt64Array::from(vec![None, None, None])),
            Arc::new(nested),
        ],
    )
    .unwrap();

    // Extract + filter_multivector_list
    let (extracted, parent_nulls) = extract_multivector_list_column(&batch, "nested.mv").unwrap();
    assert!(parent_nulls.is_some());
    let (filtered_list, keep_mask) =
        filter_multivector_list(&extracted, parent_nulls.as_ref(), DistanceType::Cosine).unwrap();
    let mask = keep_mask.expect("rows 0 and 2 dropped");
    assert_eq!(
        (0..3).map(|i| mask.value(i)).collect::<Vec<_>>(),
        vec![false, true, false]
    );
    assert_eq!(filtered_list.len(), 1);
    assert_eq!(filtered_list.values().len(), 1);
    assert_eq!(
        filtered_list
            .values()
            .as_fixed_size_list()
            .values()
            .null_count(),
        0
    );

    // filter_multivector_batch with temporary scoring_column preserves stored tokens & metadata
    let scoring_col = allocate_scoring_column_name(&[schema.as_ref()]);
    let filtered_batch = filter_multivector_batch(
        &batch,
        "nested.mv",
        DistanceType::Cosine,
        Some(&scoring_col),
    )
    .unwrap();
    assert_eq!(filtered_batch.num_rows(), 1);
    assert_eq!(
        filtered_batch
            .column(0)
            .as_primitive::<Int32Type>()
            .values(),
        &[2]
    );
    assert_eq!(
        filtered_batch.schema().metadata().get("tenant"),
        Some(&"t1".to_string())
    );
    // Original nested.mv still retains both stored tokens for row 2!
    let (stored_after, _) = extract_multivector_list_column(&filtered_batch, "nested.mv").unwrap();
    assert_eq!(stored_after.value(0).len(), 2);
    // Temporary scoring column has only the 1 eligible token [3.0, 4.0].
    let scored_col = filtered_batch
        .column_by_name(&scoring_col)
        .unwrap()
        .as_list::<i32>();
    assert_eq!(scored_col.value(0).len(), 1);

    // MemWalEligibleVectorsExec::try_new_multivector
    let mem: Arc<dyn ExecutionPlan> =
        MemorySourceConfig::try_new_exec(&[vec![batch.clone()]], schema.clone(), None).unwrap();
    // Nested column without scoring_column fails closed at plan time.
    assert!(
        MemWalEligibleVectorsExec::try_new_multivector(
            mem.clone(),
            "nested.mv".to_string(),
            DistanceType::Cosine,
            None,
        )
        .is_err()
    );
    // Duplicate scoring_column fails closed at plan time.
    assert!(
        MemWalEligibleVectorsExec::try_new_multivector(
            mem.clone(),
            "nested.mv".to_string(),
            DistanceType::Cosine,
            Some("id".to_string()),
        )
        .is_err()
    );
    // Unsupported LargeList fails closed with NotImplemented.
    let large_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "lmv",
        DataType::LargeList(item_field),
        true,
    )]));
    let large_mem: Arc<dyn ExecutionPlan> =
        MemorySourceConfig::try_new_exec(&[vec![]], large_schema, None).unwrap();
    let large_err = MemWalEligibleVectorsExec::try_new_multivector(
        large_mem,
        "lmv".to_string(),
        DistanceType::Cosine,
        Some(scoring_col.clone()),
    )
    .unwrap_err();
    assert!(matches!(large_err, DataFusionError::NotImplemented(_)));

    // Execute end-to-end (including empty 0-row batch).
    let exec = Arc::new(
        MemWalEligibleVectorsExec::try_new_multivector(
            mem,
            "nested.mv".to_string(),
            DistanceType::Cosine,
            Some(scoring_col.clone()),
        )
        .unwrap(),
    );
    assert!(exec.is_strict_multivector());
    assert_eq!(exec.column(), "nested.mv");
    assert_eq!(exec.distance_type(), DistanceType::Cosine);
    assert_eq!(exec.scoring_column(), Some(scoring_col.as_str()));

    let ctx = SessionContext::new();
    let results = collect(exec, ctx.task_ctx()).await.unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(
        results[0].column(0).as_primitive::<Int32Type>().values(),
        &[2]
    );
}

#[test]
fn test_gather_and_sliced_fast_path_zero_null_invariant() {
    use arrow_array::{Float16Array, Float64Array, Int8Array, types::Float32Type};
    use half::f16;

    // 1. Sliced gather_fsl_tokens drops nulls when all gathered rows are valid,
    //    and rejects out-of-bounds indices without panicking.
    let vals = Float32Array::new(
        ScalarBuffer::from(vec![99.0f32, 99.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        Some(NullBuffer::from(vec![
            false, true, true, true, true, true, true, true,
        ])),
    );
    let full = FixedSizeListArray::new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        2,
        Arc::new(vals),
        Some(NullBuffer::from(vec![false, true, true, true])),
    );
    let sliced = full.slice(1, 3);
    let gathered = gather_fsl_tokens(&sliced, &[2, 0]).unwrap();
    let out = gathered.as_fixed_size_list();
    assert_eq!(out.len(), 2);
    assert!(out.nulls().is_none());
    assert!(out.values().nulls().is_none());
    assert_eq!(
        out.values().as_primitive::<Float32Type>().values(),
        &[5.0f32, 6.0, 1.0, 2.0]
    );
    assert!(gather_fsl_tokens(&sliced, &[3]).is_err());

    // 2. Sliced ListArray whose active slice is valid while an inactive prefix token
    //    carries a child null MUST NOT reuse the dirty backing buffer on fast path.
    let elem_field = Arc::new(Field::new("item", DataType::Float32, true));
    let item_field = Arc::new(Field::new(
        "item",
        DataType::FixedSizeList(elem_field.clone(), 2),
        true,
    ));
    let list_vals = Float32Array::new(
        ScalarBuffer::from(vec![7.0f32, 8.0, 1.0, 2.0, 3.0, 4.0]),
        Some(NullBuffer::from(vec![false, true, true, true, true, true])),
    );
    let list_fsl = FixedSizeListArray::new(elem_field, 2, Arc::new(list_vals), None);
    let list = ListArray::new(
        item_field,
        OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 1, 3])),
        Arc::new(list_fsl),
        None,
    );
    let sliced_list = list.slice(1, 1);
    let (filtered, row_mask) =
        filter_multivector_list(&sliced_list, None, DistanceType::Cosine).unwrap();
    assert!(row_mask.is_none());
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered.values().null_count(), 0);
    assert_eq!(
        filtered.values().as_fixed_size_list().values().null_count(),
        0
    );
    assert!(
        filtered
            .values()
            .as_fixed_size_list()
            .values()
            .nulls()
            .is_none()
    );

    // Empty slice of a null-bearing ListArray also drops the dirty backing child buffer.
    let empty_sliced_list = list.slice(1, 0);
    let (filtered_empty_list, empty_mask) =
        filter_multivector_list(&empty_sliced_list, None, DistanceType::Cosine).unwrap();
    assert!(empty_mask.is_none());
    assert_eq!(filtered_empty_list.len(), 0);
    assert_eq!(filtered_empty_list.values().null_count(), 0);
    assert_eq!(
        filtered_empty_list
            .values()
            .as_fixed_size_list()
            .values()
            .null_count(),
        0
    );
    assert!(
        filtered_empty_list
            .values()
            .as_fixed_size_list()
            .values()
            .nulls()
            .is_none()
    );

    // Verify both non-empty and empty sliced RecordBatches across in-place (`None`) and
    // temporary scoring column (`Some(...)`) modes satisfy the same zero-null invariant.
    let batch_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("mv", list.data_type().clone(), true),
    ]));
    let full_batch = RecordBatch::try_new(
        batch_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![1, 2])), Arc::new(list)],
    )
    .unwrap();
    let temp_col = allocate_scoring_column_name(&[batch_schema.as_ref()]);

    for (sliced_batch, expected_rows) in [
        (full_batch.slice(1, 1), 1usize),
        (full_batch.slice(1, 0), 0usize),
    ] {
        let inplace_batch =
            filter_multivector_batch(&sliced_batch, "mv", DistanceType::Cosine, None).unwrap();
        assert_eq!(inplace_batch.num_rows(), expected_rows);
        let inplace_list = inplace_batch.column_by_name("mv").unwrap().as_list::<i32>();
        assert_eq!(inplace_list.values().null_count(), 0);
        assert_eq!(
            inplace_list
                .values()
                .as_fixed_size_list()
                .values()
                .null_count(),
            0
        );
        assert!(
            inplace_list
                .values()
                .as_fixed_size_list()
                .values()
                .nulls()
                .is_none()
        );

        let temp_batch =
            filter_multivector_batch(&sliced_batch, "mv", DistanceType::Cosine, Some(&temp_col))
                .unwrap();
        assert_eq!(temp_batch.num_rows(), expected_rows);
        let temp_list = temp_batch
            .column_by_name(&temp_col)
            .unwrap()
            .as_list::<i32>();
        assert_eq!(temp_list.values().null_count(), 0);
        assert_eq!(
            temp_list
                .values()
                .as_fixed_size_list()
                .values()
                .null_count(),
            0
        );
        assert!(
            temp_list
                .values()
                .as_fixed_size_list()
                .values()
                .nulls()
                .is_none()
        );
    }

    // 3. Additional query validation contracts (Float16, Float64, Int8, nulls, empty, dim=0).
    let f16_q = Float16Array::from(vec![f16::from_f32(1.0), f16::ZERO]);
    assert_eq!(
        validate_multivector_query(&f16_q, 2, DistanceType::Cosine).unwrap(),
        MultivectorQueryValidation::Valid
    );
    assert!(validate_multivector_query(&f16_q, 2, DistanceType::Hamming).is_err());

    let f64_inf = Float64Array::from(vec![0.0f64, 0.0, f64::INFINITY, 1.0]);
    assert!(validate_multivector_query(&f64_inf, 2, DistanceType::Cosine).is_err());

    let i8_q = Int8Array::from(vec![1i8, 2]);
    assert!(validate_multivector_query(&i8_q, 2, DistanceType::L2).is_err());
    assert!(validate_multivector_query(&i8_q, 2, DistanceType::Cosine).is_err());

    let with_null = Float32Array::from(vec![Some(1.0f32), None]);
    assert!(validate_multivector_query(&with_null, 2, DistanceType::L2).is_err());
    assert!(
        validate_multivector_query(&Float32Array::from(Vec::<f32>::new()), 2, DistanceType::L2)
            .is_err()
    );
    assert!(
        validate_multivector_query(
            &Float32Array::from(vec![1.0f32, 2.0, 3.0]),
            2,
            DistanceType::L2
        )
        .is_err()
    );
    assert!(
        validate_multivector_query(&Float32Array::from(vec![1.0f32, 2.0]), 0, DistanceType::L2)
            .is_err()
    );
}
