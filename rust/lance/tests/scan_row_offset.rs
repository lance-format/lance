// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::{RecordBatchIterator, cast::AsArray, record_batch, types::Int32Type};
use lance::{Dataset, dataset::WriteParams};

#[tokio::test]
async fn scan_combining_row_offset_and_stable_row_id_filters() {
    let batch = record_batch!(("id", Int32, [0, 1, 2, 3, 4, 5])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.delete("id = 0").await.unwrap();

    for (filter, expected) in [
        ("_rowoffset IN (1, 2, 3)", vec![2, 3, 4]),
        ("_rowid IN (1, 3, 5)", vec![1, 3, 5]),
        (
            "_rowoffset > 0 AND _rowoffset < 4 AND _rowid IN (1, 3, 5)",
            vec![3],
        ),
        ("_rowoffset IN (1, 2, 3) AND _rowid IN (1, 3, 5)", vec![3]),
        ("_rowid IN (1, 3, 5) AND _rowoffset IN (1, 2, 3)", vec![3]),
        ("_rowoffset IN (1, 2, 3) AND id > 2", vec![3, 4]),
    ] {
        let rows = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap_or_else(|error| panic!("{filter}: {error}"));
        let mut actual = rows["id"].as_primitive::<Int32Type>().values().to_vec();
        actual.sort_unstable();
        assert_eq!(actual, expected, "{filter}");
    }
}
