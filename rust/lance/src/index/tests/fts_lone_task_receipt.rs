// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::transaction::DataOverlayGroup;
use crate::dataset::write::CommitBuilder;
use crate::index::create::CreateIndexBuilder;
use crate::index::optimize::{OptimizeIndexTask, commit_optimize_indices, plan_optimize_indices};
use crate::index::provenance::STAGED_COVERAGE_FILE;
use arrow_array::UInt64Array;
use lance_core::{ROW_ADDR, utils::address::RowAddress};
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::inverted::METADATA_FILE;

async fn write_text_dataset(uri: &str, batches: Vec<RecordBatch>) -> Dataset {
    let schema = batches[0].schema();
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn append_text_batch(dataset: &mut Dataset, batch: RecordBatch) {
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);
    dataset
        .append(
            reader,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
}

async fn fts_search_ids(dataset: &Dataset, term: &str) -> Vec<i32> {
    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new(term.to_owned()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

async fn receipt_exists(dataset: &Dataset, segment: &IndexMetadata) -> bool {
    let receipt = dataset
        .indice_files_dir(segment)
        .unwrap()
        .join(segment.uuid.to_string())
        .join(STAGED_COVERAGE_FILE);
    dataset
        .storage_for_index(segment)
        .await
        .unwrap()
        .exists(&receipt)
        .await
        .unwrap()
}

async fn overlay_text_row(
    dataset: &Dataset,
    fragment_id: u64,
    row_offset: u32,
    text: &str,
) -> Dataset {
    let text_field = dataset.schema().field("text").unwrap().id;
    let fragment = dataset.get_fragment(fragment_id as usize).unwrap();
    let mut writer = fragment
        .write_overlay(&dataset.schema().project_by_ids(&[text_field], true))
        .await
        .unwrap();
    let overlay = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new(ROW_ADDR, DataType::UInt64, true),
            Field::new("text", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(UInt64Array::from(vec![u64::from(
                RowAddress::new_from_parts(fragment_id as u32, row_offset),
            )])),
            Arc::new(StringArray::from(vec![text])),
        ],
    )
    .unwrap();
    writer.write_batch(&overlay).await.unwrap();
    let group: DataOverlayGroup = writer.finish().await.unwrap().unwrap();
    CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new_from_version(
            dataset.version_id(),
            Operation::DataOverlay {
                groups: vec![group],
            },
        ))
        .await
        .unwrap()
}

#[tokio::test]
async fn test_lone_task_fts_append_emits_receipt_and_shares_prewarmed_cache() {
    let dir = TempStrDir::default();
    let batch0 = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        (
            "text",
            Utf8,
            ["alpha one", "beta two", "gamma three", "alpha four"]
        )
    )
    .unwrap();
    let mut dataset = write_text_dataset(dir.as_str(), vec![batch0]).await;
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".into()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let batch1 = arrow_array::record_batch!(
        ("id", Int32, [4, 5]),
        ("text", Utf8, ["omega unique", "delta five"])
    )
    .unwrap();
    append_text_batch(&mut dataset, batch1).await;

    let options = OptimizeOptions::append();
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), 1);
    assert_eq!(plan.merges.len(), 1);

    let task_result = plan.tasks[0].execute(&dataset).await.unwrap().unwrap();
    let merged = plan.merges[0]
        .execute(&dataset, std::slice::from_ref(&task_result))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        merged.segment.uuid, task_result.segment.uuid,
        "lone task should pass through OptimizeIndexMerge unchanged"
    );
    assert!(
        receipt_exists(&dataset, &merged.segment).await,
        "distributed lone-task FTS append must emit _staged_coverage_v1.json"
    );
    assert!(
        merged
            .segment
            .files
            .as_ref()
            .unwrap()
            .iter()
            .all(|file| file.path != STAGED_COVERAGE_FILE),
        "receipt must not appear in segment.files"
    );

    // Prewarm the uncommitted segment before commit on the same Session via
    // open_scalar_index (the entry point staged prewarm uses).
    let new_uuid = merged.segment.uuid;
    let new_prefix = format!("_indices/{new_uuid}/");
    dataset.table_state.storage.io_stats_incremental();
    let staged_index = crate::index::scalar::open_scalar_index(
        &dataset,
        "text",
        &merged.segment,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    staged_index.prewarm().await.unwrap();
    let prewarm_reads = dataset.table_state.storage.io_stats_incremental();
    assert!(
        prewarm_reads
            .requests
            .iter()
            .any(|req| req.path.as_ref().contains(&new_prefix)),
        "prewarm should read the new lone-task FTS segment {new_uuid}"
    );

    commit_optimize_indices(&mut dataset, vec![merged], &options)
        .await
        .unwrap();

    // First post-commit FTS search must reuse the prewarmed shared cache
    // without issuing any reads against the new segment's index directory.
    dataset.table_state.storage.io_stats_incremental();
    assert_eq!(fts_search_ids(&dataset, "omega").await, vec![4]);
    let reads = dataset.table_state.storage.io_stats_incremental();
    assert!(
        reads
            .requests
            .iter()
            .all(|req| !req.path.as_ref().contains(&new_prefix)),
        "expected zero post-commit FTS reads for prewarmed lone-task segment {new_uuid}, got: {:?}",
        reads.requests
    );

    // Single-process optimize_indices runs inside with_local_optimize_coverage
    // and must not write _staged_coverage_v1.json on disk.
    let batch2 = arrow_array::record_batch!(
        ("id", Int32, [6, 7]),
        ("text", Utf8, ["sigma local", "tau local"])
    )
    .unwrap();
    append_text_batch(&mut dataset, batch2).await;
    let before_uuids: HashSet<Uuid> = load_all_indices_by_name(&dataset, "text_idx")
        .await
        .unwrap()
        .into_iter()
        .map(|segment| segment.uuid)
        .collect();
    dataset.optimize_indices(&options).await.unwrap();
    let local_segments: Vec<_> = load_all_indices_by_name(&dataset, "text_idx")
        .await
        .unwrap()
        .into_iter()
        .filter(|segment| !before_uuids.contains(&segment.uuid))
        .collect();
    assert_eq!(local_segments.len(), 1);
    assert!(
        !receipt_exists(&dataset, &local_segments[0]).await,
        "local optimize_indices must keep zero disk receipt overhead"
    );
}

#[tokio::test]
async fn test_lone_task_covered_fts_stale_rebuild_emits_receipt() {
    let dir = TempStrDir::default();
    let batch0 = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        (
            "text",
            Utf8,
            ["alpha one", "beta two", "gamma three", "alpha four"]
        ),
        ("label", Utf8, ["l0", "l1", "l2", "l3"])
    )
    .unwrap();
    let schema = batch0.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch0)], schema);
    let mut dataset = Dataset::write(
        reader,
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = InvertedIndexParams::default().with_covering_columns(vec!["label".into()]);
    CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
        .name("text_cov_idx".into())
        .await
        .unwrap();

    // Deleting a row on a stable-row-id table changes the covered-FTS population
    // digest, triggering the fts_covering::rebuild_segment early return inside
    // OptimizeIndexTask::execute.
    dataset.delete("id = 1").await.unwrap();
    let old_before = load_all_indices_by_name(&dataset, "text_cov_idx")
        .await
        .unwrap();
    assert_eq!(old_before.len(), 1);
    assert!(
        crate::index::fts_covering::needs_rescan(&dataset, &old_before[0])
            .await
            .unwrap(),
        "deletion must mark covered-FTS segment stale so OptimizeIndexTask enters fts_covering::rebuild_segment"
    );

    let batch1 = arrow_array::record_batch!(
        ("id", Int32, [4, 5]),
        ("text", Utf8, ["omega covered", "delta covered"]),
        ("label", Utf8, ["l4", "l5"])
    )
    .unwrap();
    append_text_batch(&mut dataset, batch1).await;

    let options = OptimizeOptions::default();
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), 1);
    assert_eq!(plan.merges.len(), 1);

    let task_result = plan.tasks[0].execute(&dataset).await.unwrap().unwrap();
    assert!(
        task_result.replaces.contains(&old_before[0].uuid),
        "fts_covering::rebuild_segment must replace the stale covered-FTS segment"
    );
    let merged = plan.merges[0]
        .execute(&dataset, std::slice::from_ref(&task_result))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(merged.segment.uuid, task_result.segment.uuid);
    assert!(
        receipt_exists(&dataset, &merged.segment).await,
        "covered-FTS lone-task stale rebuild must emit _staged_coverage_v1.json"
    );

    let new_uuid = merged.segment.uuid;
    let new_prefix = format!("_indices/{new_uuid}/");
    dataset.table_state.storage.io_stats_incremental();
    let staged_index = crate::index::scalar::open_scalar_index(
        &dataset,
        "text",
        &merged.segment,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    staged_index.prewarm().await.unwrap();
    let prewarm_reads = dataset.table_state.storage.io_stats_incremental();
    assert!(
        prewarm_reads
            .requests
            .iter()
            .any(|req| req.path.as_ref().contains(&new_prefix)),
        "prewarm should read the rebuilt covered-FTS segment {new_uuid}"
    );

    commit_optimize_indices(&mut dataset, vec![merged], &options)
        .await
        .unwrap();
    dataset.table_state.storage.io_stats_incremental();
    assert_eq!(fts_search_ids(&dataset, "omega").await, vec![4]);
    assert_eq!(fts_search_ids(&dataset, "beta").await, Vec::<i32>::new());
    let post_reads = dataset.table_state.storage.io_stats_incremental();
    assert!(
        post_reads
            .requests
            .iter()
            .all(|req| !req.path.as_ref().contains(&new_prefix)),
        "expected zero post-commit reads for prewarmed covered-FTS segment {new_uuid}, got: {:?}",
        post_reads.requests
    );
}

#[derive(Clone, Copy)]
enum FtsTamperCase {
    ModifyFile,
    DeleteFile,
    ModifyWithEmptyFilesList,
    ModifyWithPerturbedFields,
    ModifyWithEmptyCoverage,
}

#[rstest]
#[case::modify_file(FtsTamperCase::ModifyFile)]
#[case::delete_file(FtsTamperCase::DeleteFile)]
#[case::empty_files_list(FtsTamperCase::ModifyWithEmptyFilesList)]
#[case::perturbed_fields(FtsTamperCase::ModifyWithPerturbedFields)]
#[case::empty_coverage(FtsTamperCase::ModifyWithEmptyCoverage)]
#[tokio::test]
async fn test_lone_task_fts_rejects_file_tamper_and_bypasses(#[case] case: FtsTamperCase) {
    let dir = TempStrDir::default();
    let batch0 = arrow_array::record_batch!(
        ("id", Int32, [0, 1]),
        ("text", Utf8, ["alpha one", "beta two"])
    )
    .unwrap();
    let mut dataset = write_text_dataset(dir.as_str(), vec![batch0]).await;
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".into()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let batch1 = arrow_array::record_batch!(
        ("id", Int32, [2, 3]),
        ("text", Utf8, ["omega three", "delta four"])
    )
    .unwrap();
    append_text_batch(&mut dataset, batch1).await;

    let options = OptimizeOptions::append();
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let mut result = plan.tasks[0].execute(&dataset).await.unwrap().unwrap();
    assert!(receipt_exists(&dataset, &result.segment).await);

    let store = dataset.storage_for_index(&result.segment).await.unwrap();
    let target = dataset
        .indice_files_dir(&result.segment)
        .unwrap()
        .join(result.segment.uuid.to_string())
        .join(METADATA_FILE);
    match case {
        FtsTamperCase::DeleteFile => {
            store.delete(&target).await.unwrap();
        }
        FtsTamperCase::ModifyFile => {
            store.put(&target, b"tampered").await.unwrap();
        }
        FtsTamperCase::ModifyWithEmptyFilesList => {
            store.put(&target, b"tampered").await.unwrap();
            result.segment.files = Some(Vec::new());
        }
        FtsTamperCase::ModifyWithPerturbedFields => {
            store.put(&target, b"tampered").await.unwrap();
            let id_field = dataset.schema().field("id").unwrap().id;
            result.segment.fields = vec![id_field];
        }
        FtsTamperCase::ModifyWithEmptyCoverage => {
            store.put(&target, b"tampered").await.unwrap();
            result.segment.fragment_bitmap = Some(RoaringBitmap::new());
        }
    }

    let err = commit_optimize_indices(&mut dataset, vec![result], &options)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. })
            && err.to_string().contains("changed since the recorded build"),
        "expected InvalidInput file-change error, got: {err}"
    );
}

#[tokio::test]
async fn test_lone_task_fts_rejects_fragment_bitmap_mismatch_and_overlay_mismatch() {
    let dir = TempStrDir::default();
    let batch0 = arrow_array::record_batch!(
        ("id", Int32, [0, 1]),
        ("text", Utf8, ["alpha one", "beta two"])
    )
    .unwrap();
    let mut dataset = write_text_dataset(dir.as_str(), vec![batch0]).await;
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".into()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let batch1 = arrow_array::record_batch!(
        ("id", Int32, [2, 3]),
        ("text", Utf8, ["omega three", "delta four"])
    )
    .unwrap();
    append_text_batch(&mut dataset, batch1).await;

    let options = OptimizeOptions::append();
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let built = plan.tasks[0].execute(&dataset).await.unwrap().unwrap();
    assert_eq!(
        built.segment.fragment_bitmap,
        Some(RoaringBitmap::from_iter([1]))
    );

    // 1a. Widening fragment_bitmap to claim unindexed fragment 0 at the build
    //     snapshot must be rejected.
    let mut widened = built.segment.clone();
    widened.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1]));
    let raw_err = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![widened.clone()],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(raw_err, Error::InvalidInput { .. })
            && raw_err.to_string().contains("unverified coverage"),
        "expected unverified coverage rejection on widened bitmap at build version, got: {raw_err}"
    );

    // 1b. After a later append advances the manifest (V -> V+1) without
    //     touching fragment 0, the history walk must NOT resurrect unrecorded
    //     fragment 0 on the receipted FTS segment.
    let batch2 = arrow_array::record_batch!(
        ("id", Int32, [4, 5]),
        ("text", Utf8, ["sigma five", "tau six"])
    )
    .unwrap();
    append_text_batch(&mut dataset, batch2).await;
    assert!(dataset.version_id() > widened.dataset_version);
    let post_append_err = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![widened],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(post_append_err, Error::InvalidInput { .. })
            && post_append_err.to_string().contains("unverified coverage"),
        "history walk must not restore unrecorded fragment 0 after append, got: {post_append_err}"
    );

    // 1c. Attaching bogus local_fragment_aliases to a receipted FTS segment
    //     must also fail closed rather than matching the receipt.
    let mut aliased = built.segment.clone();
    aliased.local_fragment_aliases.insert(1, 0);
    let alias_err = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![aliased],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(alias_err, Error::InvalidInput { .. })
            && alias_err.to_string().contains("unverified coverage"),
        "receipted FTS segment with mutated local_fragment_aliases must be rejected, got: {alias_err}"
    );

    // 2. Adding a DataOverlay on fragment 1 after build:
    //    (a) Publishing at V+1 or restamping dataset_version = V+1 must reject overlaid fragment 1.
    //    (b) Rebased commit_optimize_indices keeps dataset_version = V and masks the overlay cleanly.
    let mut overlaid = overlay_text_row(&dataset, 1, 0, "replaced three").await;
    let overlay_version = overlaid.version_id();
    assert!(overlay_version > built.segment.dataset_version);

    let mut restamped = built.segment.clone();
    restamped.dataset_version = overlay_version;
    let restamp_err = CommitBuilder::new(Arc::new(overlaid.clone()))
        .execute(Transaction::new(
            overlay_version,
            Operation::CreateIndex {
                new_indices: vec![restamped],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(restamp_err, Error::InvalidInput { .. })
            && restamp_err.to_string().contains("unverified coverage"),
        "restamped FTS segment over a newer overlay must be rejected, got: {restamp_err}"
    );

    let unrewritten_err = CommitBuilder::new(Arc::new(overlaid.clone()))
        .execute(Transaction::new(
            overlay_version,
            Operation::CreateIndex {
                new_indices: vec![built.segment.clone()],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(unrewritten_err, Error::InvalidInput { .. })
            && unrewritten_err.to_string().contains("unverified coverage"),
        "non-rebased commit of pre-overlay FTS segment at V+1 must reject overlaid fragment, got: {unrewritten_err}"
    );

    // Rebased commit_optimize_indices from read_version = V keeps the pre-overlay
    // watermark so query-time overlay masking returns the overlaid value.
    commit_optimize_indices(&mut overlaid, vec![built.clone()], &options)
        .await
        .unwrap();
    let published = load_all_indices_by_name(&overlaid, "text_idx")
        .await
        .unwrap()
        .into_iter()
        .find(|segment| segment.uuid == built.segment.uuid)
        .unwrap();
    assert_eq!(published.dataset_version, built.read_version);
    assert_eq!(fts_search_ids(&overlaid, "replaced").await, vec![2]);
    assert_eq!(fts_search_ids(&overlaid, "omega").await, Vec::<i32>::new());
}

#[tokio::test]
async fn test_lone_task_fts_skips_receipt_on_unproven_sources_or_mismatched_reference() {
    let dir = TempStrDir::default();
    let batch0 = arrow_array::record_batch!(
        ("id", Int32, [0, 1]),
        ("text", Utf8, ["alpha one", "beta two"]),
        ("other", Utf8, ["other one", "other two"])
    )
    .unwrap();
    let mut dataset = write_text_dataset(dir.as_str(), vec![batch0]).await;
    let params = InvertedIndexParams::default();

    // Build an uncommitted FTS segment over fragment 0 and strip its receipt.
    let unproven_source =
        CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
            .name("text_idx".into())
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
    let receipt = dataset
        .indice_files_dir(&unproven_source)
        .unwrap()
        .join(unproven_source.uuid.to_string())
        .join(STAGED_COVERAGE_FILE);
    dataset
        .storage_for_index(&unproven_source)
        .await
        .unwrap()
        .delete(&receipt)
        .await
        .unwrap();

    let batch1 = arrow_array::record_batch!(
        ("id", Int32, [2, 3]),
        ("text", Utf8, ["omega three", "delta four"]),
        ("other", Utf8, ["other three", "other four"])
    )
    .unwrap();
    append_text_batch(&mut dataset, batch1).await;

    // 1. Merging an unregistered receiptless source must NOT emit a receipt.
    let mut same_version_unproven = unproven_source.clone();
    same_version_unproven.dataset_version = dataset.version_id();
    let unproven_task = OptimizeIndexTask {
        plan_id: Uuid::new_v4(),
        read_version: dataset.version_id(),
        group: 0,
        fragments: vec![1],
        reference: same_version_unproven.clone(),
        old_segments: vec![same_version_unproven],
        num_indices_to_merge: Some(1),
        segment_size_ratio: None,
        enable_partition_rebalancing: false,
        retrain: false,
        rebuild: false,
    };
    let unproven_result = unproven_task.execute(&dataset).await.unwrap().unwrap();
    assert!(
        !receipt_exists(&dataset, &unproven_result.segment).await,
        "merging an unregistered receiptless FTS source must fail closed without emitting a receipt"
    );

    // 2. Mismatched reference.fields vs old_segments.fields must NOT emit a receipt.
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("committed_idx".into()),
            &params,
            false,
        )
        .await
        .unwrap();
    let batch2 = arrow_array::record_batch!(
        ("id", Int32, [4, 5]),
        ("text", Utf8, ["zeta five", "eta six"]),
        ("other", Utf8, ["other five", "other six"])
    )
    .unwrap();
    append_text_batch(&mut dataset, batch2).await;

    let committed = load_all_indices_by_name(&dataset, "committed_idx")
        .await
        .unwrap();
    let mut mismatched_ref = committed[0].clone();
    mismatched_ref.fields = vec![dataset.schema().field("other").unwrap().id];
    let mismatched_task = OptimizeIndexTask {
        plan_id: Uuid::new_v4(),
        read_version: dataset.version_id(),
        group: 0,
        fragments: vec![2],
        reference: mismatched_ref,
        old_segments: committed,
        num_indices_to_merge: Some(0),
        segment_size_ratio: None,
        enable_partition_rebalancing: false,
        retrain: false,
        rebuild: false,
    };
    let mismatched_result = mismatched_task.execute(&dataset).await.unwrap().unwrap();
    assert!(
        !receipt_exists(&dataset, &mismatched_result.segment).await,
        "mismatched reference.fields vs old_segments.fields must fail closed without emitting a receipt"
    );
}

#[tokio::test]
async fn test_lone_task_fts_rejects_future_version_and_metadata_mismatch() {
    let dir = TempStrDir::default();
    let batch0 = arrow_array::record_batch!(
        ("id", Int32, [0, 1]),
        ("text", Utf8, ["alpha one", "beta two"])
    )
    .unwrap();
    let mut dataset = write_text_dataset(dir.as_str(), vec![batch0]).await;
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".into()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let batch1 = arrow_array::record_batch!(
        ("id", Int32, [2, 3]),
        ("text", Utf8, ["omega three", "delta four"])
    )
    .unwrap();
    append_text_batch(&mut dataset, batch1).await;

    let options = OptimizeOptions::append();
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let built = plan.tasks[0].execute(&dataset).await.unwrap().unwrap();
    assert!(receipt_exists(&dataset, &built.segment).await);

    // 1. Metadata-only mismatches with intact files and intact receipt must be
    //    rejected by `validate_same_snapshot_fts_record` (`!matches_segment`).
    let mut mismatched_version = built.segment.clone();
    mismatched_version.index_version = 0;
    let version_err = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![mismatched_version],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(version_err, Error::InvalidInput { .. })
            && version_err.to_string().contains("unverified coverage"),
        "metadata-only index_version mismatch with intact files must be rejected, got: {version_err}"
    );

    let id_field = dataset.schema().field("id").unwrap().id;
    let mut mismatched_covering = built.segment.clone();
    mismatched_covering.fields.push(id_field);
    mismatched_covering.covering_fields.push(id_field);
    let covering_err = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![mismatched_covering],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(covering_err, Error::InvalidInput { .. })
            && covering_err.to_string().contains("unverified coverage"),
        "metadata-only covering_fields mismatch with intact files must be rejected, got: {covering_err}"
    );

    // 2. A future-version segment (`dataset_version > manifest.version`) must
    //    not publish unverified coverage even with an intact receipt.
    let mut future_segment = built.segment.clone();
    future_segment.dataset_version = dataset.version_id() + 1;
    let future_err = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![future_segment.clone()],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(future_err, Error::InvalidInput { .. })
            && future_err.to_string().contains("unverified coverage"),
        "future-version FTS segment must be rejected as unverified coverage, got: {future_err}"
    );

    // 3. Tampering an FTS file on a future-version segment must still surface
    //    the file-change error via `verify_fts_receipt_files`.
    let store = dataset.storage_for_index(&future_segment).await.unwrap();
    let target = dataset
        .indice_files_dir(&future_segment)
        .unwrap()
        .join(future_segment.uuid.to_string())
        .join(METADATA_FILE);
    store.put(&target, b"tampered").await.unwrap();
    let future_tamper_err = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![future_segment],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(future_tamper_err, Error::InvalidInput { .. })
            && future_tamper_err
                .to_string()
                .contains("changed since the recorded build"),
        "tampered future-version FTS segment must surface file-change error, got: {future_tamper_err}"
    );
}

#[tokio::test]
async fn test_lone_task_fts_rejects_detached_origin_receipt_restamped_onto_attached_snapshot() {
    let dir = TempStrDir::default();
    let batch0 = arrow_array::record_batch!(
        ("id", Int32, [0, 1]),
        ("text", Utf8, ["alpha one", "beta two"])
    )
    .unwrap();
    let mut dataset = write_text_dataset(dir.as_str(), vec![batch0]).await;
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".into()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    // Append fragment 1 onto a detached snapshot and build a lone-task FTS
    // segment there so its receipt records a detached `snapshot_version`.
    let detached_batch = arrow_array::record_batch!(
        ("id", Int32, [2, 3]),
        ("text", Utf8, ["detached three", "detached four"])
    )
    .unwrap();
    let detached_append = crate::dataset::write::InsertBuilder::new(Arc::new(dataset.clone()))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute_uncommitted(vec![detached_batch])
        .await
        .unwrap();
    let detached_ds = CommitBuilder::new(Arc::new(dataset.clone()))
        .with_detached(true)
        .execute(detached_append)
        .await
        .unwrap();
    assert!(lance_table::format::is_detached_version(
        detached_ds.version_id()
    ));

    let options = OptimizeOptions::append();
    let detached_plan = plan_optimize_indices(&detached_ds, &options).await.unwrap();
    let detached_built = detached_plan.tasks[0]
        .execute(&detached_ds)
        .await
        .unwrap()
        .unwrap();
    assert!(receipt_exists(&detached_ds, &detached_built.segment).await);
    assert!(lance_table::format::is_detached_version(
        detached_built.segment.dataset_version
    ));

    // Append a distinct fragment 1 onto the attached lineage so the attached
    // snapshot also owns fragment ID 1.
    let attached_batch = arrow_array::record_batch!(
        ("id", Int32, [20, 30]),
        ("text", Utf8, ["attached three", "attached four"])
    )
    .unwrap();
    append_text_batch(&mut dataset, attached_batch).await;
    assert!(!lance_table::format::is_detached_version(
        dataset.version_id()
    ));
    assert!(dataset.fragment_bitmap().contains(1));

    // 1. Restamping the detached-origin segment onto the attached version must
    //    reject its coverage because the receipt belongs to another detached
    //    snapshot.
    let mut restamped = detached_built.segment.clone();
    restamped.dataset_version = dataset.version_id();
    let detached_err = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![restamped.clone()],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(detached_err, Error::InvalidInput { .. })
            && detached_err.to_string().contains("unverified coverage"),
        "detached-origin FTS receipt restamped onto attached snapshot must be rejected, got: {detached_err}"
    );

    // 2. Tampering an FTS file on the detached-origin segment must still
    //    surface the file-change error via `verify_fts_receipt_files`.
    let store = dataset.storage_for_index(&restamped).await.unwrap();
    let target = dataset
        .indice_files_dir(&restamped)
        .unwrap()
        .join(restamped.uuid.to_string())
        .join(METADATA_FILE);
    store.put(&target, b"tampered").await.unwrap();
    let detached_tamper_err = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![restamped],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(detached_tamper_err, Error::InvalidInput { .. })
            && detached_tamper_err
                .to_string()
                .contains("changed since the recorded build"),
        "tampered detached-origin FTS segment must surface file-change error, got: {detached_tamper_err}"
    );
}

#[tokio::test]
async fn test_unversioned_store_fts_keeps_recorded_coverage_after_append_without_widening() {
    use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy, TestBackendWrapper};

    let batch0 = arrow_array::record_batch!(
        ("id", Int32, [0, 1]),
        ("text", Utf8, ["alpha one", "beta two"])
    )
    .unwrap();
    let batch1 = arrow_array::record_batch!(
        ("id", Int32, [2, 3]),
        ("text", Utf8, ["gamma three", "delta four"])
    )
    .unwrap();
    let mut dataset = write_text_dataset("memory://", vec![batch0]).await;
    append_text_batch(&mut dataset, batch1).await;
    assert_eq!(dataset.get_fragments().len(), 2);

    // Strip both ETag and version from METADATA_FILE to model an unversioned store.
    let mut policy = ProxyBackendPolicy::new();
    policy.set_obj_meta_policy(
        "unversioned FTS metadata",
        Arc::new(|_, mut meta| {
            if meta.location.filename() == Some(METADATA_FILE) {
                meta.e_tag = None;
                meta.version = None;
            }
            Ok(meta)
        }),
    );
    let policy = Arc::new(std::sync::Mutex::new(policy));
    Arc::make_mut(&mut dataset.table_state.storage).apply_wrapper(&TestBackendWrapper::new(
        |inner| Arc::new(ProxyBackend::new(inner, policy.clone())),
    ));

    let params = InvertedIndexParams::default();
    let staged = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
        .name("text_idx".into())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    assert!(receipt_exists(&dataset, &staged).await);

    // Advance the dataset with an unrelated append so commit must walk V -> V+1.
    let batch2 = arrow_array::record_batch!(
        ("id", Int32, [4, 5]),
        ("text", Utf8, ["epsilon five", "zeta six"])
    )
    .unwrap();
    append_text_batch(&mut dataset, batch2).await;

    // 1. Widening fragment_bitmap to claim unrecorded fragment 1 must still be
    //    rejected even though the contiguous history walk runs for fragment 0.
    let mut widened = staged.clone();
    widened.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1]));
    let widened_err = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![widened],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(widened_err, Error::InvalidInput { .. })
            && widened_err.to_string().contains("unverified coverage"),
        "history walk on unversioned store must not resurrect unrecorded fragment 1, got: {widened_err}"
    );

    // 2. Committing the untouched staged segment preserves fragment 0 via the
    //    contiguous history walk instead of withdrawing valid coverage.
    dataset
        .commit_existing_index_segments("text_idx", "text", vec![staged.clone()])
        .await
        .unwrap();
    let published = load_all_indices_by_name(&dataset, "text_idx")
        .await
        .unwrap();
    assert_eq!(published.len(), 1);
    assert_eq!(published[0].uuid, staged.uuid);
    assert_eq!(
        published[0].fragment_bitmap,
        Some(RoaringBitmap::from_iter([0]))
    );
    assert_eq!(fts_search_ids(&dataset, "alpha").await, vec![0]);
}
