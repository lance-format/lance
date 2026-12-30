// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::{Array, RecordBatchIterator, cast::AsArray, record_batch, types::Int32Type};
use lance::{Dataset, dataset::WriteParams, index::DatasetIndexExt};
use lance_index::{IndexType, scalar::ScalarIndexParams};
use rstest::rstest;

async fn dataset(max_rows_per_file: usize, stable_row_ids: bool) -> Dataset {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5]),
        ("payload", Utf8, ["a", "b", "c", "d", "e", "f"])
    )
    .unwrap();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

#[tokio::test]
async fn scan_combining_row_offset_and_stable_row_id_filters() {
    let mut dataset = dataset(2, true).await;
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

#[rstest]
#[tokio::test]
async fn deferred_offset_filter_includes_deleted_rows(
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] indexed: bool,
) {
    let mut dataset = dataset(3, stable_row_ids).await;
    dataset.delete("id = 4").await.unwrap();
    if indexed {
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
    }

    let mut scan = dataset.scan();
    scan.with_row_id()
        .include_deleted_rows()
        .filter("id = 4 OR _rowoffset < 1")
        .unwrap();
    let full = scan.try_into_batch().await.unwrap();
    assert_eq!(full["id"].as_primitive::<Int32Type>().values(), &[0, 4]);
    assert_eq!(
        full["payload"]
            .as_string::<i32>()
            .iter()
            .collect::<Vec<_>>(),
        [Some("a"), Some("e")]
    );
    assert!(full["_rowid"].is_valid(0));
    assert!(full["_rowid"].is_null(1));

    scan.project(&["payload"]).unwrap();
    let projected = scan.try_into_batch().await.unwrap();
    assert_eq!(projected, full.project(&[1, 2]).unwrap());
    assert_eq!(
        scan.count_rows().await.unwrap(),
        projected.num_rows() as u64
    );
    for fragment in dataset.fragments().iter() {
        scan.with_fragments(vec![fragment.clone()]);
        assert_eq!(scan.count_rows().await.unwrap(), 1);
    }
}
