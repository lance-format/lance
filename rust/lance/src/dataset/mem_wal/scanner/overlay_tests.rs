// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! `LsmScanner` reads of a base table that carries data overlays.
//!
//! The base dataset scanner answers these queries correctly; the LSM read
//! path must return the same rows.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int64Type};
use arrow_array::{
    ArrayRef, Float32Array, Int64Array, RecordBatch, RecordBatchIterator, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_linalg::distance::DistanceType;

use super::LsmScanner;
use crate::Dataset;
use crate::dataset::transaction::Operation;
use crate::dataset::{WriteDestination, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::vector::VectorIndexParams;

const DIM: i32 = 8;
const ROWS: i64 = 2_000;
const ROWS_PER_FRAGMENT: usize = 500;

fn vector_of(i: i64) -> Vec<f32> {
    (0..DIM)
        .map(|d| ((i * 7 + d as i64) % 13) as f32 + 0.5)
        .collect()
}

fn vectors(rows: &[Vec<f32>]) -> ArrayRef {
    let mut builder = FixedSizeListBuilder::new(Float32Builder::new(), DIM)
        .with_field(Arc::new(Field::new("item", DataType::Float32, true)));
    for row in rows {
        builder.values().append_slice(row);
        builder.append(true);
    }
    Arc::new(builder.finish())
}

fn vector_field() -> Field {
    Field::new(
        "vec",
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), DIM),
        true,
    )
}

fn sorted_pks(batches: &[RecordBatch]) -> Vec<i64> {
    let mut pks: Vec<i64> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column_by_name("pk")
                .unwrap()
                .as_primitive::<Int64Type>()
                .values()
                .to_vec()
        })
        .collect();
    pks.sort_unstable();
    pks
}

/// 2,000 rows (`age = pk`) in four fragments, with B-tree indexes on `pk`
/// and `age` and an IVF index on `vec`. One overlay on fragment 1 then sets
/// pk 600's `age` to 5 and pk 700's `vec` to `far`, after every index was
/// built.
async fn overlaid_base(uri: &str, far: &[f32]) -> Arc<Dataset> {
    let mut pk_metadata = HashMap::new();
    pk_metadata.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("pk", DataType::Int64, false).with_metadata(pk_metadata),
        Field::new("age", DataType::Int64, true),
        vector_field(),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(0..ROWS)),
            Arc::new(Int64Array::from_iter_values(0..ROWS)),
            vectors(&(0..ROWS).map(vector_of).collect::<Vec<_>>()),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS_PER_FRAGMENT,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for (column, name) in [("pk", "pk_idx"), ("age", "age_idx")] {
        dataset
            .create_index(
                &[column],
                IndexType::BTree,
                Some(name.into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
    }
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("vec_idx".into()),
            &VectorIndexParams::ivf_flat(4, DistanceType::L2),
            true,
        )
        .await
        .unwrap();

    let dataset = Arc::new(dataset);
    let read_version = dataset.version().version;
    let fragment = dataset.get_fragment(1).unwrap();
    let mut writer = fragment
        .write_overlay(&dataset.schema().project(&["age", "vec"]).unwrap())
        .await
        .unwrap();
    let first_row = 1u64 << 32;
    let overlay = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("_rowaddr", DataType::UInt64, false),
            Field::new("age", DataType::Int64, true),
            vector_field(),
        ])),
        vec![
            Arc::new(UInt64Array::from(vec![first_row + 100, first_row + 200])),
            Arc::new(Int64Array::from(vec![5, 700])),
            vectors(&[vector_of(600), far.to_vec()]),
        ],
    )
    .unwrap();
    writer.write_batch(&overlay).await.unwrap();
    let group = writer.finish().await.unwrap().unwrap();
    Arc::new(
        Dataset::commit(
            WriteDestination::Dataset(dataset.clone()),
            Operation::DataOverlay {
                groups: vec![group],
            },
            Some(read_version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await
        .unwrap(),
    )
}

/// A filter scan whose only source is the base must keep the rows an overlay
/// moved into the filter. The base plans its indexed rows and its
/// overlay-corrected rows as separate partitions.
#[tokio::test]
async fn base_only_filter_scan_keeps_overlay_corrected_rows() {
    let dir = tempfile::tempdir().unwrap();
    let dataset = overlaid_base(dir.path().to_str().unwrap(), &[100.0; DIM as usize]).await;

    let mut scanner = dataset.scan();
    scanner.project(&["pk"]).unwrap();
    scanner.filter("age < 10").unwrap();
    let expected: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        sorted_pks(&expected),
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 600]
    );

    let actual: Vec<RecordBatch> = LsmScanner::new(dataset, vec![], vec!["pk".to_string()])
        .project(&["pk"])
        .unwrap()
        .filter("age < 10")
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(sorted_pks(&actual), sorted_pks(&expected));
}

/// Each result's pk and distance, ordered by pk.
fn pk_distances(batches: &[RecordBatch]) -> Vec<(i64, f32)> {
    let mut rows: Vec<(i64, f32)> = batches
        .iter()
        .flat_map(|batch| {
            let pks = batch
                .column_by_name("pk")
                .unwrap()
                .as_primitive::<Int64Type>()
                .clone();
            let distances = batch
                .column_by_name("_distance")
                .unwrap()
                .as_primitive::<Float32Type>()
                .clone();
            pks.values()
                .iter()
                .copied()
                .zip(distances.values().iter().copied())
                .collect::<Vec<_>>()
        })
        .collect();
    rows.sort_unstable_by_key(|(pk, _)| *pk);
    rows
}

async fn scan_nearest(dataset: &Arc<Dataset>, query: &Float32Array, k: usize) -> Vec<RecordBatch> {
    let mut scanner = dataset.scan();
    scanner.project(&["pk"]).unwrap();
    scanner.nearest("vec", query, k).unwrap();
    scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap()
}

async fn lsm_nearest(dataset: &Arc<Dataset>, query: &Float32Array, k: usize) -> Vec<RecordBatch> {
    LsmScanner::new(dataset.clone(), vec![], vec!["pk".to_string()])
        .project(&["pk"])
        .unwrap()
        .nearest("vec", query, k)
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap()
}

/// A vector search must find a row by the vector an overlay gave it after the
/// index was built. The base arm's index-only search skips such rows, so it
/// must keep the scanner's overlay correction.
#[tokio::test]
async fn base_vector_search_finds_overlay_replaced_vector() {
    let dir = tempfile::tempdir().unwrap();
    let far = [100.0f32; DIM as usize];
    let dataset = overlaid_base(dir.path().to_str().unwrap(), &far).await;
    let query = Float32Array::from(far.to_vec());

    let expected = scan_nearest(&dataset, &query, 1).await;
    assert_eq!(sorted_pks(&expected), vec![700]);
    let actual = lsm_nearest(&dataset, &query, 1).await;
    assert_eq!(sorted_pks(&actual), vec![700]);
}

/// The base arm drops index-only search only when an overlay made the vector
/// index stale.
#[tokio::test]
async fn overlay_staleness_is_detected_only_after_the_overlay() {
    let dir = tempfile::tempdir().unwrap();
    let dataset = overlaid_base(dir.path().to_str().unwrap(), &[100.0; DIM as usize]).await;
    let before_overlay = dataset
        .checkout_version(dataset.version().version - 1)
        .await
        .unwrap();

    assert!(
        !super::vector_search::index_has_overlay_stale_rows(&before_overlay, "vec_idx")
            .await
            .unwrap()
    );
    assert!(
        super::vector_search::index_has_overlay_stale_rows(&dataset, "vec_idx")
            .await
            .unwrap()
    );
}

/// With an overlay after the index and a fragment appended past it, the base
/// arm searches the index, the unindexed fragment and the overlaid rows
/// together, and returns what a plain scan returns.
#[tokio::test]
async fn base_vector_search_with_overlay_and_unindexed_tail_matches_scan() {
    let dir = tempfile::tempdir().unwrap();
    let far = [100.0f32; DIM as usize];
    let mut dataset = Dataset::clone(&*overlaid_base(dir.path().to_str().unwrap(), &far).await);
    let tail = RecordBatch::try_new(
        Arc::new(Schema::from(dataset.schema())),
        vec![
            Arc::new(Int64Array::from(vec![ROWS, ROWS + 1])),
            Arc::new(Int64Array::from(vec![ROWS, ROWS + 1])),
            vectors(&[vec![99.0; DIM as usize], vec![98.0; DIM as usize]]),
        ],
    )
    .unwrap();
    let schema = tail.schema();
    dataset
        .append(RecordBatchIterator::new(vec![Ok(tail)], schema), None)
        .await
        .unwrap();
    assert_eq!(
        dataset.unindexed_fragments("vec_idx").await.unwrap().len(),
        1
    );
    assert!(
        super::vector_search::index_has_overlay_stale_rows(&dataset, "vec_idx")
            .await
            .unwrap()
    );
    let dataset = Arc::new(dataset);
    let query = Float32Array::from(far.to_vec());

    let expected = pk_distances(&scan_nearest(&dataset, &query, 3).await);
    let expected_pks: Vec<i64> = expected.iter().map(|(pk, _)| *pk).collect();
    assert_eq!(expected_pks, vec![700, ROWS, ROWS + 1]);
    let actual = pk_distances(&lsm_nearest(&dataset, &query, 3).await);
    assert_eq!(actual.len(), expected.len(), "{actual:?} vs {expected:?}");
    for ((pk, distance), (expected_pk, expected_distance)) in actual.iter().zip(&expected) {
        assert_eq!(pk, expected_pk, "{actual:?} vs {expected:?}");
        assert!(
            (distance - expected_distance).abs() < 1e-3,
            "{actual:?} vs {expected:?}"
        );
    }
}
