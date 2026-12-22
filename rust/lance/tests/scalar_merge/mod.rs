// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator, StringArray};
use arrow_schema::{DataType, Field, Schema};
use lance::{
    Dataset, Error, Result,
    dataset::{
        WriteParams,
        optimize::{CompactionOptions, compact_files},
    },
    index::DatasetIndexExt,
};
use lance_core::utils::tempfile::TempStrDir;
use lance_index::{
    IndexParams, IndexType,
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
    let mut ds = Dataset::write(
        RecordBatchIterator::new(
            std::iter::repeat_n(batch.clone(), SEGMENTS).map(Ok),
            batch.schema(),
        ),
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: batch.num_rows(),
            ..Default::default()
        }),
    )
    .await?;
    let fragment_ids = ds
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<Vec<_>>();
    assert_eq!(fragment_ids.len(), SEGMENTS);
    let btree = ScalarIndexParams::default();
    let inverted = InvertedIndexParams::default().num_workers(1);
    let indices: [(&str, IndexType, &dyn IndexParams); 2] = [
        ("names", IndexType::BTree, &btree),
        ("words", IndexType::Inverted, &inverted),
    ];
    for (name, index_type, params) in indices {
        let mut segments = Vec::with_capacity(SEGMENTS);
        for &fragment_id in &fragment_ids {
            segments.push(
                ds.create_index_builder(&["name"], index_type, params)
                    .fragments(vec![fragment_id])
                    .execute_uncommitted()
                    .await?,
            );
        }
        ds.commit_existing_index_segments(name, "name", segments)
            .await?;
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

#[tokio::test]
async fn commit_json_segments_checks_ngram_compaction_per_segment() -> Result<()> {
    let field = Field::new("doc", DataType::Utf8, false).with_metadata(
        [(
            lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
            lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
        )]
        .into(),
    );
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![field])),
        vec![Arc::new(StringArray::from(vec![r#"{"text":"needle"}"#; 4]))],
    )?;
    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            max_rows_per_group: 1,
            ..Default::default()
        }),
    )
    .await?;
    let [first, second, third, fourth]: [u32; 4] = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let ngram = ScalarIndexParams::new("json".into())
        .with_params(&serde_json::json!({"path": "text", "target_index_type": "ngram"}));
    let btree = ScalarIndexParams::new("json".into())
        .with_params(&serde_json::json!({"path": "text", "target_index_type": "btree"}));
    let stale_ngram = dataset
        .create_index_builder(&["doc"], IndexType::Scalar, &ngram)
        .fragments(vec![second])
        .execute_uncommitted()
        .await?;
    let stale_btree = dataset
        .create_index_builder(&["doc"], IndexType::Scalar, &btree)
        .fragments(vec![first, third])
        .execute_uncommitted()
        .await?;

    let mut stale_coordinator = dataset.clone();
    let metrics = compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 4,
            excluded_fragment_ids: vec![third, fourth],
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await?;
    assert_eq!(metrics.fragments_removed, 2);
    let error = dataset
        .commit_existing_index_segments(
            "mixed",
            "doc",
            vec![stale_btree.clone(), stale_ngram.clone()],
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("must be rebuilt"));

    // The coordinator may still be pinned to the snapshot before compaction.
    let error = stale_coordinator
        .commit_existing_index_segments("mixed", "doc", vec![stale_btree.clone(), stale_ngram])
        .await
        .unwrap_err();
    assert!(matches!(
        error.find_root(),
        Error::RetryableCommitConflict { .. }
    ));

    let fresh_ngram = dataset
        .create_index_builder(&["doc"], IndexType::Scalar, &ngram)
        .fragments(vec![fourth])
        .execute_uncommitted()
        .await?;
    let btree_uuid = stale_btree.uuid;
    let ngram_uuid = fresh_ngram.uuid;
    dataset
        .commit_existing_index_segments("mixed", "doc", vec![fresh_ngram, stale_btree])
        .await?;
    let segments = dataset.load_indices_by_name("mixed").await?;
    let btree = segments
        .iter()
        .find(|segment| segment.uuid == btree_uuid)
        .unwrap();
    assert_eq!(btree.fragment_bitmap, Some([third].into_iter().collect()));
    let ngram = segments
        .iter()
        .find(|segment| segment.uuid == ngram_uuid)
        .unwrap();
    assert_eq!(ngram.fragment_bitmap, Some([fourth].into_iter().collect()));
    Ok(())
}
