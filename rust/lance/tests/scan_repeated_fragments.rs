// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::{RecordBatchIterator, cast::AsArray, record_batch, types::Int32Type};
use lance::{Dataset, dataset::WriteParams};

#[rstest::rstest]
#[tokio::test]
async fn unfiltered_limit_and_offset_respect_repeated_fragments(
    #[values(false, true)] enable_stable_row_ids: bool,
) {
    let batch = record_batch!(("id", Int32, [0, 1, 2, 3, 4, 5])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 3,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fragment = dataset.get_fragments()[0].metadata().clone();
    let mut scan = dataset.scan();
    scan.with_fragments(vec![fragment.clone(), fragment]);
    let all = scan.try_into_batch().await.unwrap();
    assert_eq!(
        all["id"].as_primitive::<Int32Type>().values(),
        &[0, 1, 2, 0, 1, 2]
    );

    for (limit, offset, expected_len) in [(Some(2), 2, 2), (Some(4), 0, 4), (None, 2, 4)] {
        let page = scan
            .limit(limit, Some(offset))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(page, all.slice(offset as usize, expected_len));
    }
}
