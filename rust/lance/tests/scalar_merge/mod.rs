// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator, StringArray};
use lance::{Dataset, Result, index::DatasetIndexExt};
use lance_core::utils::tempfile::TempStrDir;
use lance_index::{
    IndexType,
    optimize::OptimizeOptions,
    scalar::{FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams},
};

#[tokio::test]
async fn wide_merge_with_limited_descriptors() -> Result<()> {
    // The limit is process-wide. Re-exec only this test so other tests keep theirs.
    #[cfg(unix)]
    if std::env::var_os("LANCE_TEST_SCALAR_MERGE_CHILD").is_none() {
        let output = std::process::Command::new("sh")
            .args(["-c", r#"ulimit -S -n 64 && exec "$0" --exact scalar_merge::wide_merge_with_limited_descriptors --nocapture"#])
            .arg(std::env::current_exe()?)
            .env("LANCE_TEST_SCALAR_MERGE_CHILD", "1")
            .output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        return Ok(());
    }

    const SEGMENTS: usize = 80;
    let dir = TempStrDir::default();
    // Beyond one local I/O block so Lance uses file readers on both paths.
    let values = StringArray::from_iter_values((0..1024).map(|i| format!("value{i:08}")));
    let batch = RecordBatch::try_from_iter([("name", Arc::new(values) as ArrayRef)])?;
    let rows = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let mut ds = Dataset::write(rows(), dir.as_str(), None).await?;
    ds.create_index(
        &["name"],
        IndexType::BTree,
        Some("names".into()),
        &ScalarIndexParams::default(),
        false,
    )
    .await?;
    ds.create_index(
        &["name"],
        IndexType::Inverted,
        Some("words".into()),
        &InvertedIndexParams::default().num_workers(1),
        false,
    )
    .await?;
    for _ in 1..SEGMENTS {
        ds.append(rows(), None).await?;
        ds.optimize_indices(&OptimizeOptions::append()).await?;
    }
    // Exercise the new-data input as well as all committed segments.
    ds.append(rows(), None).await?;
    drop(ds);
    let mut ds = Dataset::open(dir.as_str()).await?;
    for name in ["names", "words"] {
        assert_eq!(ds.load_indices_by_name(name).await?.len(), SEGMENTS);
    }
    ds.optimize_indices(&OptimizeOptions::merge(usize::MAX))
        .await?;
    for name in ["names", "words"] {
        assert_eq!(ds.load_indices_by_name(name).await?.len(), 1);
    }
    assert_eq!(
        ds.count_rows(Some("name = 'value00000000'".into())).await?,
        SEGMENTS + 1
    );
    let mut scan = ds.scan();
    scan.fragment_readahead(1)
        .full_text_search(FullTextSearchQuery::new("value00001023".into()))?;
    assert_eq!(scan.try_into_batch().await?.num_rows(), SEGMENTS + 1);
    Ok(())
}
