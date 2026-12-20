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
use arrow_array::types::Int64Type;
use arrow_array::{ArrayRef, Int64Array, RecordBatch, RecordBatchIterator, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_linalg::distance::DistanceType;

use lance::Dataset;
use lance::dataset::mem_wal::scanner::LsmScanner;
use lance::dataset::transaction::Operation;
use lance::dataset::{WriteDestination, WriteParams};
use lance::index::DatasetIndexExt;
use lance::index::vector::VectorIndexParams;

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
