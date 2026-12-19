// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Optimize test fixtures shared by unit tests and the `index_suite`
//! integration target.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{FixedSizeListArray, Int32Array, RecordBatch, RecordBatchIterator, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use lance_arrow::FixedSizeListArrayExt;
use lance_core::ROW_ADDR;
use lance_index::IndexType;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_testing::datagen::generate_random_array;

use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;

use crate::Dataset;
use crate::dataset::WriteParams;
use crate::dataset::transaction::{Operation, UpdateMode, UpdatedFragmentOffsets};
use crate::index::{CreateIndexBuilder, DatasetIndexExt};

pub const DIM: usize = 64;
pub const SCALAR_INDEX: &str = "id_idx";

/// `rows` rows of `id` (from `first_id`), a random `vector`, and `value`,
/// which is the id, or null where `value_is_null` says so.
pub fn batch(first_id: i32, rows: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                DIM as i32,
            ),
            true,
        ),
        Field::new("value", DataType::Int32, true),
    ]));
    let ids = first_id..first_id + rows as i32;
    let values = Int32Array::from_iter(ids.clone().map(|id| (!value_is_null(id)).then_some(id)));
    let vectors =
        FixedSizeListArray::try_new_from_values(generate_random_array(rows * DIM), DIM as i32)
            .unwrap();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from_iter_values(ids)),
            Arc::new(vectors),
            Arc::new(values),
        ],
    )
    .unwrap()
}

pub fn value_is_null(id: i32) -> bool {
    id % 7 == 3
}

pub fn params(rows_per_fragment: usize) -> WriteParams {
    WriteParams {
        max_rows_per_file: rows_per_fragment,
        ..Default::default()
    }
}

pub async fn segments(dataset: &Dataset, name: &str) -> Vec<IndexMetadata> {
    dataset.load_indices_by_name(name).await.unwrap()
}

pub fn coverage(segments: &[IndexMetadata]) -> RoaringBitmap {
    segments
        .iter()
        .filter_map(|segment| segment.fragment_bitmap.clone())
        .fold(RoaringBitmap::new(), |acc, bitmap| acc | bitmap)
}

pub async fn rewrite_values(
    dataset: Dataset,
    uri: &str,
    fragment_id: u64,
    offsets: &[u64],
    values: &[Option<i32>],
) -> Dataset {
    let operation = rewrite_values_operation(&dataset, fragment_id, offsets, values).await;
    Dataset::commit(
        uri,
        operation,
        Some(dataset.version().version),
        None,
        None,
        Default::default(),
        true,
    )
    .await
    .unwrap()
}

pub async fn rewrite_values_operation(
    dataset: &Dataset,
    fragment_id: u64,
    offsets: &[u64],
    values: &[Option<i32>],
) -> Operation {
    let mut fragment = dataset.get_fragment(fragment_id as usize).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new(ROW_ADDR, DataType::UInt64, false),
        Field::new("value", DataType::Int32, true),
    ]));
    let rewrite = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt64Array::from_iter_values(offsets.iter().map(
                |offset| {
                    u64::from(lance_core::utils::address::RowAddress::new_from_parts(
                        fragment_id as u32,
                        *offset as u32,
                    ))
                },
            ))),
            Arc::new(Int32Array::from(values.to_vec())),
        ],
    )
    .unwrap();
    let updated = fragment
        .update_columns_with_offsets(
            RecordBatchIterator::new(vec![Ok(rewrite)], schema),
            ROW_ADDR,
            ROW_ADDR,
        )
        .await
        .unwrap();
    let updated_fragment_id = updated.fragment.id;
    Operation::Update {
        removed_fragment_ids: vec![],
        updated_fragments: vec![updated.fragment],
        new_fragments: vec![],
        fields_modified: updated.fields_modified,
        mem_wal_dir_id: None,
        compacted_sstables: Vec::new(),
        fields_for_preserving_frag_bitmap: vec![],
        update_mode: Some(UpdateMode::RewriteColumns),
        inserted_rows_filter: None,
        updated_fragment_offsets: Some(UpdatedFragmentOffsets(HashMap::from([(
            updated_fragment_id,
            updated.matched_offsets,
        )]))),
    }
}

pub fn srid_test_index_params(index_type: IndexType) -> ScalarIndexParams {
    match index_type {
        IndexType::ZoneMap => ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&serde_json::json!({"rows_per_zone": 50, "store_null_bitmap": true})),
        IndexType::BTree => ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
        _ => unreachable!("unexpected test index type {index_type:?}"),
    }
}

pub async fn write_srid_dataset(uri: &str, num_rows: usize) -> Dataset {
    let rows = batch(0, num_rows);
    let reader = RecordBatchIterator::new(vec![Ok(rows.clone())], rows.schema());
    Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..params(50)
        }),
    )
    .await
    .unwrap()
}

pub async fn staged_value_index(
    dataset: &mut Dataset,
    index_type: IndexType,
    fragments: Vec<u32>,
) -> IndexMetadata {
    CreateIndexBuilder::new(
        dataset,
        &["value"],
        index_type,
        &srid_test_index_params(index_type),
    )
    .name(SCALAR_INDEX.into())
    .fragments(fragments)
    .execute_uncommitted()
    .await
    .unwrap()
}

pub async fn remove_staged_coverage_receipt(dataset: &Dataset, segment: &IndexMetadata) {
    let proof = dataset
        .indice_files_dir(segment)
        .unwrap()
        .join(segment.uuid.to_string())
        .join(super::super::provenance::STAGED_COVERAGE_FILE);
    dataset
        .object_store_for_index(segment)
        .await
        .unwrap()
        .delete(&proof)
        .await
        .unwrap();
}

pub async fn assert_srid_index_ids(
    dataset: &Dataset,
    index_type: IndexType,
    filter: &str,
    expected: &[i32],
) {
    let index_in_plan = format!("@{SCALAR_INDEX}({index_type:?})");
    for use_index in [false, true] {
        let mut scan = dataset.scan();
        scan.filter(filter)
            .unwrap()
            .project(&["id"])
            .unwrap()
            .use_scalar_index(use_index);
        if use_index {
            let plan = scan.explain_plan(false).await.unwrap();
            assert!(plan.contains(&index_in_plan), "{plan}");
        }
        let batch = scan.try_into_batch().await.unwrap();
        let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, expected);
    }
}
