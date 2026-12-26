// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::types::{Int32Type, UInt64Type};
use arrow_array::{Array, RecordBatchIterator, UInt64Array, cast::AsArray, record_batch};
use lance::{Dataset, Error, dataset::WriteParams, index::DatasetIndexExt};
use lance_file::version::LanceFileVersion;
use lance_index::{IndexType, scalar::ScalarIndexParams};

#[tokio::test]
async fn indexed_filter_includes_deleted_rows_when_requested() {
    assert_deleted_row_is_visible(&indexed_dataset(LanceFileVersion::Stable).await, false).await;
}

#[tokio::test]
async fn deleted_rows_keep_projected_payload() {
    assert_deleted_row_is_visible(&indexed_dataset(LanceFileVersion::Stable).await, true).await;
}

#[tokio::test]
async fn legacy_indexed_filter_rejects_include_deleted_rows() {
    let dataset = indexed_dataset(LanceFileVersion::Legacy).await;
    let error = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .with_row_id()
        .include_deleted_rows()
        .filter("id = 2")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(
        error
            .to_string()
            .contains("Cannot include deleted rows in a scalar indexed scan")
    );
}

#[tokio::test]
async fn deleted_rows_have_null_row_offsets() {
    let dataset = indexed_dataset(LanceFileVersion::Stable).await;
    let mut scan = dataset.scan();
    scan.project(&["id", "_rowoffset"])
        .unwrap()
        .with_row_id()
        .include_deleted_rows();
    let rows = scan.try_into_batch().await.unwrap();
    assert_eq!(
        rows["_rowoffset"].as_primitive::<UInt64Type>(),
        &UInt64Array::from(vec![Some(0), Some(1), None, Some(2), Some(3), Some(4)])
    );

    for (filter, expected) in [
        ("_rowoffset < 3", vec![0, 1, 3]),
        ("_rowoffset = 2 OR id = -1", vec![3]),
        ("_rowoffset IS NULL", vec![2]),
    ] {
        let rows = scan.filter(filter).unwrap().try_into_batch().await.unwrap();
        assert_eq!(
            rows["id"].as_primitive::<Int32Type>().values(),
            &expected,
            "{filter}"
        );
    }
}

async fn indexed_dataset(version: LanceFileVersion) -> Dataset {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5]),
        (
            "payload",
            Utf8,
            ["zero", "one", "two", "three", "four", "five"]
        )
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.delete("id = 2").await.unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    dataset
}

async fn assert_deleted_row_is_visible(dataset: &Dataset, with_payload: bool) {
    let live_only = dataset
        .scan()
        .filter("id = 2")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(live_only.num_rows(), 0);

    for use_scalar_index in [false, true] {
        let mut scan = dataset.scan();
        let columns: &[&str] = if with_payload {
            &["id", "payload"]
        } else {
            &["id"]
        };
        scan.project(columns).unwrap();
        scan.with_row_id()
            .include_deleted_rows()
            .use_scalar_index(use_scalar_index);
        let matched = scan
            .filter("id = 2")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            matched["id"].as_primitive::<Int32Type>().values(),
            &[2],
            "use_scalar_index={use_scalar_index}"
        );
        assert!(matched["_rowid"].is_null(0));
        if with_payload {
            assert_eq!(matched["payload"].as_string::<i32>().value(0), "two");
        }
    }
}
