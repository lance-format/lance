// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{
    ArrayRef, RecordBatch, RecordBatchIterator, StringArray,
    cast::AsArray,
    record_batch,
    types::{Int32Type, UInt64Type},
};
use arrow_schema::{DataType, Field, Schema};
use lance::{
    Dataset, Error, Result,
    dataset::{
        WriteParams,
        optimize::{CompactionOptions, compact_files, plan_compaction},
    },
    index::{DatasetIndexExt, optimize::BTreeMergeOptions},
};
use lance_core::utils::tempfile::TempStrDir;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_index::{
    IndexParams, IndexType,
    optimize::OptimizeOptions,
    scalar::{BuiltinIndexType, FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams},
};
use lance_select::{MaskDomain, RowAddrMask};
use lance_table::format::list_index_files_with_sizes;
use rstest::rstest;

#[rstest]
#[tokio::test]
async fn assigned_bitmap_append_merge(#[values(false, true)] stable: bool) -> Result<()> {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("value", Int32, [None, Some(1), Some(2), Some(1)])
    )?;
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: stable,
            ..Default::default()
        }),
    )
    .await?;
    let params = ScalarIndexParams::new("bitmap".into());
    let mut staged = Vec::new();
    let fragments = ds.fragment_bitmap().as_ref().clone();
    for fragment in fragments.iter() {
        staged.push(
            ds.create_index_builder(&["value"], IndexType::Bitmap, &params)
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await?,
        );
    }
    ds.commit_existing_index_segments("value_idx", "value", staged)
        .await?;
    assert_eq!(ds.load_indices_by_name("value_idx").await?.len(), 2);
    let tail = record_batch!(("id", Int32, [4, 5]), ("value", Int32, [Some(1), None]))?;
    ds.append(
        RecordBatchIterator::new([Ok(tail.clone())], tail.schema()),
        None,
    )
    .await?;
    assert_eq!(ds.fragments().len(), 3);
    let ds = Arc::new(ds);
    let assigned = ds
        .load_indices_by_name("value_idx")
        .await?
        .iter()
        .map(|s| s.uuid)
        .collect::<Vec<_>>();
    let (unknown, coverage) = lance::dataset::retrieval::evaluate_assigned_scalar_filter(
        &ds,
        "value_idx",
        &datafusion_expr::col("value").is_null(),
        ds.fragment_bitmap().as_ref(),
        &assigned,
        &[],
    )
    .await?;
    assert!(!unknown.is_exact() && coverage.is_empty());
    assert_eq!(unknown.lower, RowAddrMask::allow_nothing());
    let mut ds = Arc::unwrap_or_clone(ds);
    for merge in [false, true] {
        let options = if merge {
            OptimizeOptions::merge(usize::MAX)
        } else {
            OptimizeOptions::append()
        };
        ds.optimize_indices(&options).await?;
        let ds_arc = Arc::new(ds.clone());
        let segments = ds.load_indices_by_name("value_idx").await?;
        assert_eq!(segments.len(), if merge { 1 } else { 3 });
        let assigned = segments.iter().map(|s| s.uuid).collect::<Vec<_>>();
        let (bounds, coverage) = lance::dataset::retrieval::evaluate_assigned_scalar_filter(
            &ds_arc,
            "value_idx",
            &datafusion_expr::col("value").is_null(),
            ds.fragment_bitmap().as_ref(),
            &assigned,
            &[],
        )
        .await?;
        assert!(bounds.is_exact());
        assert_eq!(bounds.domain, MaskDomain::RowAddress);
        assert_eq!(&coverage, ds.fragment_bitmap().as_ref());
        let mut scan = ds.scan();
        scan.filter("value IS NULL")?
            .project(&["id"])?
            .with_row_address()
            .use_scalar_index(false);
        let oracle = scan.try_into_batch().await?;
        assert_eq!(oracle["id"].as_primitive::<Int32Type>().values(), &[0, 5]);
        let mut expected = oracle[ROW_ADDR]
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec();
        expected.sort_unstable();
        let mut all = ds.scan();
        all.project(&["id"])?
            .with_row_address()
            .use_scalar_index(false);
        let all = all.try_into_batch().await?;
        for mask in [&bounds.lower, &bounds.upper] {
            let mut selected = all[ROW_ADDR]
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .copied()
                .filter(|a| mask.selected(*a))
                .collect::<Vec<_>>();
            selected.sort_unstable();
            assert_eq!(selected, expected);
        }
    }
    Ok(())
}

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

// The last column already has the desired boundaries. Cutting a segment of
// either b or c to fit a smaller budget would leave the file plan empty.
#[tokio::test]
async fn coordinated_btree_merge_unlocks_compaction() -> Result<()> {
    let batch = record_batch!(
        (
            "a",
            Int32,
            [None, None, Some(1), Some(2), None, Some(3), Some(4), None]
        ),
        ("b", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
        ("c", Int32, [7, 6, 5, 4, 3, 2, 1, 0])
    )?;
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await?;
    for (name, groups) in [
        ("a", vec![vec![0], vec![1], vec![2], vec![3]]),
        ("b", vec![vec![0], vec![1, 2], vec![3]]),
        ("c", vec![vec![0, 1, 2], vec![3]]),
    ] {
        create_segments(&mut ds, name, IndexType::BTree, groups).await?;
    }

    let version = ds.version_id();
    let untouched = ds.load_indices_by_name("c_idx").await?;
    let compaction = CompactionOptions {
        target_rows_per_fragment: 10,
        ..Default::default()
    };
    assert_eq!(
        plan_compaction(&ds, &compaction)
            .await?
            .compaction_tasks()
            .count(),
        0
    );
    let mut options = BTreeMergeOptions {
        max_rows: 6,
        max_bytes: u64::MAX,
        max_segments: 3,
    };
    let plan = options.plan(&ds).await?;
    assert_eq!(plan.read_version, version);
    assert!(plan.tasks.is_empty());
    assert_eq!(plan.merges.len(), 2);
    assert_eq!(plan.merges[0].old_segments.len(), 3);
    assert_eq!(plan.merges[1].old_segments.len(), 2);
    options.max_bytes = plan
        .merges
        .iter()
        .map(|m| {
            m.old_segments
                .iter()
                .map(|s| s.total_size_bytes().unwrap())
                .sum::<u64>()
        })
        .max()
        .unwrap();
    for smaller in [
        BTreeMergeOptions {
            max_rows: 5,
            ..options
        },
        BTreeMergeOptions {
            max_bytes: options.max_bytes - 1,
            ..options
        },
        BTreeMergeOptions {
            max_segments: 2,
            ..options
        },
    ] {
        assert!(smaller.plan(&ds).await?.merges.is_empty());
    }
    assert_eq!(ds.version_id(), version);
    assert!(options.execute(&mut ds).await?);
    assert_eq!(ds.version_id(), version + 1);
    assert_eq!(ds.load_indices_by_name("c_idx").await?, untouched);

    // A local pass can keep build evidence in memory instead of writing
    // a staged coverage receipt alongside each merged segment.
    let storage = ds.storage(None).await?;
    for name in ["a_idx", "b_idx"] {
        let segments = ds.load_indices_by_name(name).await?;
        let merged = segments
            .iter()
            .find(|s| s.fragment_bitmap.as_ref().unwrap().contains(0))
            .unwrap();
        let dir = ds.indices_dir().join(merged.uuid.to_string());
        let files = list_index_files_with_sizes(&storage, &dir).await?;
        let bytes = files.iter().map(|f| f.size_bytes).sum::<u64>();
        assert_eq!(merged.total_size_bytes(), Some(bytes), "{files:?}");
    }

    let plan = plan_compaction(&ds, &compaction).await?;
    let mut tasks = plan.compaction_tasks();
    let first = tasks.next().unwrap();
    assert!(first.task.fragments.iter().map(|f| f.id).eq([0, 1, 2]));
    assert!(tasks.next().is_none());
    compact_files(&mut ds, compaction, None).await?;
    let tail = record_batch!(
        ("a", Int32, [None::<i32>]),
        ("b", Int32, [8]),
        ("c", Int32, [0])
    )?;
    ds.append(
        RecordBatchIterator::new([Ok(tail.clone())], tail.schema()),
        None,
    )
    .await?;
    let err = options.plan(&ds).await.unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    assert!(err.to_string().contains("full fragment coverage"), "{err}");
    for (filter, expected) in [
        ("a IS NULL", vec![0, 1, 4, 7, 8]),
        ("b >= 4", vec![4, 5, 6, 7, 8]),
    ] {
        for indexed in [true, false] {
            let mut scan = ds.scan();
            scan.project::<String>(&[])?
                .with_row_id()
                .filter(filter)?
                .use_scalar_index(indexed);
            let explain = scan.explain_plan(false).await?;
            assert_eq!(explain.contains("ScalarIndexQuery"), indexed, "{explain}");
            let mut ids = scan.try_into_batch().await?[ROW_ID]
                .as_primitive::<UInt64Type>()
                .values()
                .to_vec();
            ids.sort_unstable();
            assert_eq!(ids, expected);
        }
    }
    Ok(())
}

async fn create_segments(
    ds: &mut Dataset,
    name: &str,
    kind: IndexType,
    groups: Vec<Vec<u32>>,
) -> Result<()> {
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::try_from(kind)?);
    let index = format!("{name}_idx");
    let mut segments = Vec::with_capacity(groups.len());
    for fragments in groups {
        segments.push(
            ds.create_index_builder(&[name], kind, &params)
                .name(index.clone())
                .fragments(fragments)
                .execute_uncommitted()
                .await?,
        );
    }
    ds.commit_existing_index_segments(&index, name, segments)
        .await?;
    Ok(())
}

async fn four_fragments() -> Result<Dataset> {
    let batch = record_batch!(("a", Int32, [0, 1, 2, 3]), ("b", Int32, [0, 1, 2, 3]))?;
    Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
}

#[tokio::test]
async fn btree_merge_stops_at_bitmap_boundary() -> Result<()> {
    let mut ds = four_fragments().await?;
    create_segments(
        &mut ds,
        "a",
        IndexType::BTree,
        vec![vec![0], vec![1], vec![2], vec![3]],
    )
    .await?;
    create_segments(
        &mut ds,
        "b",
        IndexType::Bitmap,
        vec![vec![0, 1], vec![2, 3]],
    )
    .await?;
    let bitmap = ds.load_indices_by_name("b_idx").await?;
    let options = BTreeMergeOptions {
        max_rows: 4,
        max_bytes: u64::MAX,
        max_segments: 4,
    };
    let plan = options.plan(&ds).await?;
    assert_eq!(plan.merges.len(), 1);
    let inputs = &plan.merges[0].old_segments;
    assert_eq!(inputs.len(), 2);
    assert!(
        inputs
            .iter()
            .flat_map(|s| s.fragment_bitmap.as_ref().unwrap().iter())
            .eq([0, 1])
    );

    // A second writer cannot replace the same sources from an old snapshot.
    let mut stale = ds.clone();
    assert!(options.execute(&mut ds).await?);
    assert_eq!(ds.load_indices_by_name("b_idx").await?, bitmap);
    let err = options.execute(&mut stale).await.unwrap_err();
    assert!(
        matches!(err, Error::RetryableCommitConflict { .. }),
        "{err}"
    );
    assert!(err.to_string().contains("CreateIndex"), "{err}");
    assert_eq!(ds.latest_version_id().await?, plan.read_version + 1);
    Ok(())
}

#[tokio::test]
async fn interleaved_btree_segments_need_the_whole_range() -> Result<()> {
    let mut ds = four_fragments().await?;
    create_segments(&mut ds, "a", IndexType::BTree, vec![vec![0, 1], vec![2, 3]]).await?;
    create_segments(&mut ds, "b", IndexType::BTree, vec![vec![0, 2], vec![1, 3]]).await?;

    let options = BTreeMergeOptions {
        max_rows: 3,
        max_bytes: u64::MAX,
        max_segments: 2,
    };
    let version = ds.version_id();
    assert!(!options.execute(&mut ds).await?);
    assert_eq!(ds.version_id(), version);
    let options = BTreeMergeOptions {
        max_rows: 4,
        ..options
    };
    let plan = options.plan(&ds).await?;
    assert_eq!(plan.merges.len(), 2);

    // Break the second input group after planning. The first output must
    // never be visible on its own.
    let segment = &plan.merges[1].old_segments[0];
    let storage = ds.storage(None).await?;
    for file in segment.files.as_ref().unwrap() {
        storage
            .delete(
                &ds.indices_dir()
                    .join(segment.uuid.to_string())
                    .join(file.path.as_str()),
            )
            .await?;
    }
    let err = options.execute(&mut ds).await.unwrap_err();
    assert!(
        matches!(err, Error::NotFound { .. } | Error::IO { .. }),
        "{err}"
    );
    assert!(err.to_string().contains(&segment.uuid.to_string()), "{err}");
    assert_eq!(ds.latest_version_id().await?, version);
    Ok(())
}

#[rstest]
#[case::rows(0, 100, 2)]
#[case::bytes(10, 0, 2)]
#[case::segments(10, 100, 1)]
#[tokio::test]
async fn invalid_btree_merge_budget(
    #[case] max_rows: u64,
    #[case] max_bytes: u64,
    #[case] max_segments: usize,
) -> Result<()> {
    let ds = four_fragments().await?;
    let options = BTreeMergeOptions {
        max_rows,
        max_bytes,
        max_segments,
    };
    let err = options.plan(&ds).await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(
        err.to_string().contains("at least two input segments"),
        "{err}"
    );
    Ok(())
}

#[tokio::test]
async fn btree_merge_can_use_a_gap_in_an_untouched_segment() -> Result<()> {
    let mut ds = four_fragments().await?;
    create_segments(&mut ds, "a", IndexType::BTree, vec![vec![0, 3], vec![1, 2]]).await?;
    create_segments(
        &mut ds,
        "b",
        IndexType::BTree,
        vec![vec![0, 3], vec![2], vec![1]],
    )
    .await?;
    let plan = BTreeMergeOptions {
        max_rows: 2,
        max_bytes: u64::MAX,
        max_segments: 2,
    }
    .plan(&ds)
    .await?;
    assert_eq!(plan.merges.len(), 1);
    let inputs = &plan.merges[0].old_segments;
    assert!(inputs.iter().all(|s| s.name == "b_idx"));
    assert!(
        inputs
            .iter()
            .flat_map(|s| s.fragment_bitmap.as_ref().unwrap().iter())
            .eq([1, 2])
    );
    Ok(())
}
