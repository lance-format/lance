// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;

use arrow_array::{
    cast::AsArray,
    types::{Int32Type, UInt64Type},
};
use lance::{Dataset, Result, dataset::WriteParams};
use lance_core::{ROW_OFFSET, utils::tempfile::TempStrDir};
use lance_datagen::{BatchCount, RowCount, array, gen_batch};
use rstest::rstest;

#[rstest]
#[case::one_fragment(&[12], &[36, 37, 38])]
#[case::later_fragment(&[12, 15], &[36, 37, 38, 45, 46, 47])]
#[case::limit_one(&[], &[0])]
#[tokio::test]
async fn row_offset_reads_only_scanned_deletions(
    #[case] fragments: &[usize],
    #[case] expected: &[u64],
) -> Result<()> {
    let dir = TempStrDir::default();
    let reader = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(4), BatchCount::from(16));
    let mut dataset = Dataset::write(
        reader,
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await?;
    dataset.delete("i % 4 = 0").await?;
    assert_eq!(dataset.fragments().len(), 16);
    assert!(
        dataset
            .fragments()
            .iter()
            .all(|f| f.deletion_file.is_some())
    );

    // Reopen so the delete operation cannot warm the scan's cache.
    let dataset = Dataset::open(&dir).await?;
    let store = dataset.object_store(None).await?;
    store.io_stats_incremental();
    let mut scan = dataset.scan();
    scan.project(&[ROW_OFFSET])?;
    if fragments.is_empty() {
        scan.limit(Some(1), None)?;
    } else {
        scan.with_fragments(
            fragments
                .iter()
                .map(|&i| dataset.fragments()[i].clone())
                .collect(),
        )
        .batch_size(2);
    }
    let deletion_reads = || {
        store
            .io_stats_snapshot()
            .requests
            .into_iter()
            .map(|request| request.path)
            .filter(|path| path.as_ref().contains("_deletions/"))
            .collect::<HashSet<_>>()
    };
    scan.explain_plan(false).await?;
    let planned = deletion_reads().len();
    let batch = scan.try_into_batch().await?;
    assert_eq!(
        batch[ROW_OFFSET].as_primitive::<UInt64Type>().values(),
        expected
    );
    let reads = deletion_reads();
    assert_eq!(
        (planned, reads.len()),
        (0, fragments.len().max(1)),
        "{reads:?}"
    );
    Ok(())
}
