// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::types::Int32Type;
use arrow_array::{Array, RecordBatchIterator, cast::AsArray, record_batch};
use lance::{Dataset, dataset::WriteParams, index::DatasetIndexExt};
use lance_index::{IndexType, scalar::ScalarIndexParams};

#[tokio::test]
async fn indexed_filter_includes_deleted_rows_when_requested() {
    let batch = record_batch!(("id", Int32, [0, 1, 2, 3, 4, 5])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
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
    }
}
