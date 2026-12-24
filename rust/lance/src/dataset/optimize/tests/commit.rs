// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compaction tests for the commit contract area.

use super::*;
use crate::dataset::FeatureChange;
use crate::utils::test::{commit_padding_reuse_history, inline_padding_capacity};
use lance_table::format::BasePath;

/// Distributed compaction on a tagged table: the tasks are planned at V,
/// another writer's disjoint deferred compaction lands at V+1, and the
/// driver commits the planned tasks from a fresh handle at the latest
/// version. The reuse entry is built from the snapshot at V (the
/// transaction's read version), so the two histories merge instead of
/// the other writer's transition being taken for this compaction's own.
#[tokio::test]
async fn distributed_deferred_compaction_merges_with_a_disjoint_concurrent_rewrite() {
    use crate::index::DatasetIndexExt;
    use arrow_array::cast::AsArray;
    let test_dir = TempStrDir::default();
    let uri = test_dir.as_str();
    let fresh = |uri: &str| {
        crate::dataset::builder::DatasetBuilder::from_uri(uri)
            .with_session(Arc::new(crate::session::Session::default()))
            .load()
    };
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_dataset(uri, FragmentCount::from(4), FragmentRowCount::from(8))
        .await
        .unwrap();
    dataset
        .create_index(
            &["i"],
            IndexType::Scalar,
            Some("i_idx".into()),
            &lance_index::scalar::ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    // Tag the table: the sticky flag decides the entry's form.
    let indices: Vec<IndexMetadata> = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    {
        let manifest = Arc::make_mut(&mut dataset.manifest);
        *manifest.reader_feature_word_mut() |=
            lance_table::feature_flags::Feature::FragmentReuseIndex.test_mask();
        *manifest.writer_feature_word_mut() |=
            lance_table::feature_flags::Feature::FragmentReuseIndex.test_mask();
    }
    crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, indices).await;

    // Planned and executed at V over fragments 0 and 1.
    let ours = CompactionOptions {
        target_rows_per_fragment: 16,
        defer_index_remap: true,
        excluded_fragment_ids: vec![2, 3],
        ..Default::default()
    };
    let planned = fresh(uri).await.unwrap();
    let read_version = planned.manifest.version;
    let completed = execute_compaction_plan(&planned, &ours).await;
    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0].read_version, read_version);

    // Another writer compacts fragments 2 and 3 at V+1.
    let mut other = fresh(uri).await.unwrap();
    let theirs = CompactionOptions {
        target_rows_per_fragment: 16,
        defer_index_remap: true,
        excluded_fragment_ids: vec![0, 1],
        ..Default::default()
    };
    compact_files(&mut other, theirs, None).await.unwrap();
    // The other writer reserved ids and then committed its rewrite.
    assert!(other.manifest.version > read_version);

    // The driver commits from a handle at the latest version.
    let mut driver = fresh(uri).await.unwrap();
    commit_compaction(
        &mut driver,
        completed,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &ours,
    )
    .await
    .unwrap();

    let committed = fresh(uri).await.unwrap();
    assert_eq!(committed.fragments().len(), 2);
    let stored = crate::index::loading::load_all_indices(&committed)
        .await
        .unwrap();
    let entry = stored
        .iter()
        .find(|idx| idx.name == lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
        .expect("both compactions recorded their transitions");
    let ledger = crate::index::frag_reuse::decode_frag_reuse_ledger(&committed, entry)
        .await
        .unwrap();
    assert_eq!(ledger.transitions().len(), 2);
    let batch = committed.scan().try_into_batch().await.unwrap();
    let mut values: Vec<i32> = batch["i"]
        .as_primitive::<Int32Type>()
        .iter()
        .map(|v| v.unwrap())
        .collect();
    values.sort_unstable();
    assert_eq!(values, (0..32).collect::<Vec<_>>());
    for predicate in ["i = 3", "i = 20", "i > 10"] {
        let indexed = committed
            .scan()
            .filter(predicate)
            .unwrap()
            .use_scalar_index(true)
            .try_into_batch()
            .await
            .unwrap();
        let scanned = committed
            .scan()
            .filter(predicate)
            .unwrap()
            .use_scalar_index(false)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(indexed, scanned, "{predicate}");
    }
}
/// When the compaction commit's status is unknown (the commit errored and
/// verification was unavailable), the rewritten files must NOT be deleted:
/// if the commit landed they are referenced by the new version, and
/// deleting them would corrupt the table.
#[tokio::test]
async fn test_compaction_retry_after_ambiguous_success_preserves_live_files() {
    use crate::utils::test::{AmbiguousCommitHandler, AmbiguousFailure};

    let test_dir = TempStrDir::default();
    let test_uri = test_dir.as_str();
    let data = sample_data();
    let num_rows = data.num_rows();
    let handler = Arc::new(AmbiguousCommitHandler::default());

    let reader = RecordBatchIterator::new(vec![Ok(data.clone())], data.schema());
    let write_params = WriteParams {
        max_rows_per_file: 3_000,
        enable_stable_row_ids: true,
        commit_handler: Some(handler.clone()),
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, test_uri, Some(write_params))
        .await
        .unwrap();
    let files_before = list_data_files(test_uri);
    let options = CompactionOptions::default();
    let completed = execute_compaction_plan(&dataset, &options).await;
    let serialized = serde_json::to_vec(&completed).unwrap();
    let retry_results: Vec<RewriteResult> = serde_json::from_slice(&serialized).unwrap();
    let rewritten_files = list_data_files(test_uri)
        .difference(&files_before)
        .cloned()
        .collect::<Vec<_>>();
    assert!(!rewritten_files.is_empty());

    handler.fail_next_rewrite(AmbiguousFailure::LandAndError);
    handler
        .fail_resolve
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let err = commit_compaction(
        &mut dataset,
        completed,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .expect_err("unknown commit status must surface as an error");
    assert!(
        err.is_commit_status_unknown(),
        "expected CommitStatusUnknown, got: {:?}",
        err
    );

    handler
        .fail_resolve
        .store(false, std::sync::atomic::Ordering::SeqCst);

    // Retrying the same serialized RewriteResult now conflicts with the
    // Rewrite that already landed. The retry must not delete those files.
    let retry_error = commit_compaction(
        &mut dataset,
        retry_results,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .expect_err("the replayed rewrite must conflict with its landed predecessor");
    assert!(
        matches!(retry_error, Error::RetryableCommitConflict { .. }),
        "expected RetryableCommitConflict, got: {retry_error:?}"
    );
    let files_after_retry = list_data_files(test_uri);
    assert!(
        rewritten_files
            .iter()
            .all(|file| files_after_retry.contains(file)),
        "a replayed RewriteResult must not delete files referenced by the landed rewrite"
    );

    let ds = Dataset::open(test_uri).await.unwrap();
    assert_eq!(ds.count_rows(None).await.unwrap(), num_rows);
    let scanned = ds.scan().try_into_batch().await.unwrap();
    assert_eq!(scanned.num_rows(), num_rows);
}
/// A deferred (v0 ReplaceEntry) compaction whose commit lands but reports
/// a conflict must be recognized as our own commit. The frag reuse
/// payload is intentionally not serialized, so commit-outcome
/// verification has to compare durable forms; comparing the in-memory
/// transaction would misclassify the landed commit as foreign, retry
/// against ourselves, and delete the landed commit's transaction file.
#[tokio::test]
async fn test_deferred_compaction_recognizes_ambiguous_commit_as_own() {
    use crate::utils::test::{AmbiguousCommitHandler, AmbiguousFailure};

    let handler = Arc::new(AmbiguousCommitHandler::default());
    let mut data_gen =
        BatchGenerator::new().col(Box::new(IncrementingInt32::new().named("i".to_owned())));
    let mut dataset = Dataset::write(
        data_gen.batch(600),
        "memory://test/deferred_ambiguous",
        Some(WriteParams {
            max_rows_per_file: 100, // 6 small files -> compaction has work
            commit_handler: Some(handler.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // Indexed data, so the deferred compaction carries a frag reuse
    // (ReplaceEntry) payload on its Rewrite transaction.
    create_scalar_index(&mut dataset, "i", false).await;
    let fragments_before = dataset.get_fragments().len();

    let options = CompactionOptions {
        target_rows_per_fragment: 100_000,
        defer_index_remap: true,
        ..Default::default()
    };
    let completed = execute_compaction_plan(&dataset, &options).await;

    // The commit lands, but the store reports a conflict.
    handler.fail_next_rewrite(AmbiguousFailure::LandAndConflict);
    commit_compaction(
        &mut dataset,
        completed,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .expect("verification must recognize the landed compaction as our own commit");

    assert!(
        dataset.get_fragments().len() < fragments_before,
        "the landed compaction must be visible"
    );
    let fri = dataset
        .load_index_by_name(FRAG_REUSE_INDEX_NAME)
        .await
        .unwrap()
        .expect("the deferred compaction installs the frag reuse entry");
    assert_eq!(fri.index_version, 0);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 600);

    // The landed manifest references its transaction file; it must not
    // have been deleted by the (spurious) conflict cleanup.
    let transaction_file = dataset
        .manifest
        .transaction_file
        .as_deref()
        .expect("the landed manifest records its transaction file");
    let path = dataset
        .table_state
        .base
        .clone()
        .join(crate::dataset::TRANSACTIONS_DIR)
        .join(transaction_file);
    assert!(
        dataset
            .table_state
            .object_store
            .exists(&path)
            .await
            .unwrap()
    );
}
#[rstest]
#[case::address_style(false, true)]
#[case::stable_row_ids(true, false)]
#[tokio::test]
async fn test_compaction_retains_files_when_fragment_reservation_fails(
    #[case] enable_stable_row_ids: bool,
    #[case] defer_index_remap: bool,
) {
    let test_dir = TempStrDir::default();
    let test_uri = test_dir.as_str();
    let handler = Arc::new(AmbiguousCommitHandler::default());
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_dataset_with_params(
            test_uri,
            FragmentCount::from(2),
            FragmentRowCount::from(4),
            Some(WriteParams {
                max_rows_per_file: 4,
                data_storage_version: Some(LanceFileVersion::V2_1),
                enable_stable_row_ids,
                commit_handler: Some(handler.clone()),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    let expected = dataset.scan().try_into_batch().await.unwrap();
    let files_before = list_data_files(test_uri);
    let options = CompactionOptions {
        defer_index_remap,
        ..Default::default()
    };
    let completed = execute_compaction_plan(&dataset, &options).await;
    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0].row_addrs.is_some(), defer_index_remap);
    let files_after_rewrite = list_data_files(test_uri);
    assert!(files_after_rewrite.len() > files_before.len());

    handler.fail_next_reserve(AmbiguousFailure::FailOutright);
    let err = commit_compaction(
        &mut dataset,
        completed,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .expect_err("fragment reservation that did not land must fail");
    assert!(matches!(&err, Error::IO { .. }), "{err:?}");
    assert!(
        err.to_string()
            .contains("simulated outright commit failure")
    );
    assert_eq!(list_data_files(test_uri), files_after_rewrite);

    let ds = Dataset::open(test_uri).await.unwrap();
    assert_eq!(ds.scan().try_into_batch().await.unwrap(), expected);
    // No writes remain in progress, so unverified output can be reclaimed.
    ds.cleanup_old_versions(chrono::Duration::zero(), Some(true), None)
        .await
        .unwrap();
    assert_eq!(list_data_files(test_uri), files_before);
    let ds = Dataset::open(test_uri).await.unwrap();
    assert_eq!(ds.scan().try_into_batch().await.unwrap(), expected);
}
#[rstest]
#[case::address_style(false, true)]
#[case::stable_row_ids(true, false)]
#[tokio::test]
async fn test_replayed_compaction_reservation_failure_keeps_published_files(
    #[case] enable_stable_row_ids: bool,
    #[case] defer_index_remap: bool,
) {
    let test_dir = TempStrDir::default();
    let test_uri = test_dir.as_str();
    let handler = Arc::new(AmbiguousCommitHandler::default());
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_dataset_with_params(
            test_uri,
            FragmentCount::from(2),
            FragmentRowCount::from(4),
            Some(WriteParams {
                max_rows_per_file: 4,
                data_storage_version: Some(LanceFileVersion::V2_1),
                enable_stable_row_ids,
                commit_handler: Some(handler.clone()),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    let expected = dataset.scan().try_into_batch().await.unwrap();
    let options = CompactionOptions {
        defer_index_remap,
        ..Default::default()
    };
    let completed = execute_compaction_plan(&dataset, &options).await;
    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0].row_addrs.is_some(), defer_index_remap);
    let serialized = serde_json::to_vec(&completed).unwrap();
    commit_compaction(
        &mut dataset,
        completed,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .unwrap();
    let published_version = dataset.version().version;
    let published_files = list_data_files(test_uri);
    let ds = Dataset::open(test_uri).await.unwrap();
    assert_eq!(ds.get_fragments().len(), 1);
    assert_eq!(ds.scan().try_into_batch().await.unwrap(), expected);

    handler.fail_next_reserve(AmbiguousFailure::FailOutright);
    let err = commit_compaction(
        &mut dataset,
        serde_json::from_slice(&serialized).unwrap(),
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .expect_err("the injected reservation failure must fail the replay");
    assert!(matches!(&err, Error::IO { .. }), "{err:?}");
    assert!(
        err.to_string()
            .contains("simulated outright commit failure")
    );
    assert_eq!(list_data_files(test_uri), published_files);
    let ds = Dataset::open(test_uri).await.unwrap();
    assert_eq!(ds.version().version, published_version);
    assert_eq!(ds.scan().try_into_batch().await.unwrap(), expected);

    // GC must still treat the replayed output as referenced by the published version.
    ds.cleanup_old_versions(chrono::Duration::zero(), Some(true), None)
        .await
        .unwrap();
    let ds = Dataset::open(test_uri).await.unwrap();
    assert_eq!(ds.version().version, published_version);
    assert_eq!(ds.scan().try_into_batch().await.unwrap(), expected);
}
#[rstest::rstest]
#[tokio::test]
async fn test_compact_distributed(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] use_stable_row_id: bool,
) {
    // Can run the tasks independently
    // Can provide subset of tasks to commit_compaction
    // Once committed, can't commit remaining tasks
    let test_dir = TempStrDir::default();
    let test_uri = &test_dir;

    let data = sample_data();

    // Write dataset as 9 1k row fragments
    let reader = RecordBatchIterator::new(vec![Ok(data.slice(0, 9000))], data.schema());
    let write_params = WriteParams {
        max_rows_per_file: 1000,
        data_storage_version: Some(data_storage_version),
        enable_stable_row_ids: use_stable_row_id,
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, test_uri, Some(write_params))
        .await
        .unwrap();

    // Plan compaction with 3 tasks
    let options = CompactionOptions {
        target_rows_per_fragment: 3_000,
        ..Default::default()
    };
    let plan = plan_compaction(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks().len(), 3);

    let dataset_ref = &dataset;
    let mut results = futures::stream::iter(plan.compaction_tasks())
        .then(|task| async move { task.execute(dataset_ref).await.unwrap() })
        .collect::<Vec<_>>()
        .await;

    assert_eq!(results.len(), 3);

    assert_eq!(
        results[0]
            .original_fragments
            .iter()
            .map(|f| f.id)
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(results[0].metrics.files_removed, 3);
    assert_eq!(results[0].metrics.files_added, 1);

    // Just commit the last task
    commit_compaction(
        &mut dataset,
        vec![results.pop().unwrap()],
        Arc::new(IgnoreRemap::default()),
        &options,
    )
    .await
    .unwrap();

    // 1 commit for reserve fragments and 1 for final commit, both
    // from the call to commit_compaction
    assert_eq!(dataset.manifest.version, 3);

    // Can commit the remaining tasks
    commit_compaction(
        &mut dataset,
        results,
        Arc::new(IgnoreRemap::default()),
        &options,
    )
    .await
    .unwrap();
    // 1 commit for reserve fragments and 1 for final commit, both
    // from the call to commit_compaction
    assert_eq!(dataset.manifest.version, 5);

    assert_eq!(dataset.manifest.uses_stable_row_ids(), use_stable_row_id,);
}
#[rstest]
#[case::some_tasks_recorded(
    RecordingMismatch::SomeTasksRecorded,
    "run every task with the same defer_index_remap"
)]
#[case::no_task_recorded(
    RecordingMismatch::NoTaskRecorded,
    "run the compaction with defer_index_remap"
)]
#[case::incompatible_index_created(RecordingMismatch::IncompatibleIndexCreated, "`i_idx`")]
#[case::tagged_history_required(
    RecordingMismatch::TaggedHistoryRequired,
    "requires a tagged fragment reuse history"
)]
#[tokio::test]
async fn test_commit_refuses_recording_mismatch_before_reserving_fragments(
    #[case] mismatch: RecordingMismatch,
    #[case] expected: &str,
) {
    let mut dataset = stable_row_id_dataset("memory://", 4).await;
    let deferred = CompactionOptions {
        target_rows_per_fragment: 20,
        defer_index_remap: true,
        ..Default::default()
    };
    let eager = CompactionOptions {
        defer_index_remap: false,
        ..deferred.clone()
    };
    let plan = plan_compaction(&dataset, &deferred).await.unwrap();
    assert!(plan.tasks().len() > 1);
    let mut results = Vec::new();
    for (position, task) in plan.tasks().iter().enumerate() {
        let options = match mismatch {
            RecordingMismatch::SomeTasksRecorded if position > 0 => &eager,
            RecordingMismatch::NoTaskRecorded => &eager,
            _ => &deferred,
        };
        results.push(
            rewrite_files(Cow::Borrowed(&dataset), task.clone(), options)
                .await
                .unwrap(),
        );
    }
    if matches!(mismatch, RecordingMismatch::IncompatibleIndexCreated) {
        // Every scalar index type, Inverted included, now always creates an
        // address-domain segment on a stable-row-id dataset (safe alongside
        // the recorded moves by construction), so illustrating this mismatch
        // needs a row-id-domain segment simulated by relabeling a freshly
        // built one's `index_version` down -- the same trick
        // `results_are_row_addrs` itself relies on to tell the two apart.
        let segment = CreateIndexBuilder::new(
            &mut dataset,
            &["cat"],
            IndexType::Inverted,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::Inverted),
        )
        .name("i_idx".to_string())
        .execute_uncommitted()
        .await
        .unwrap();
        let legacy_segment = crate::utils::test::as_legacy_row_id_segment(segment);
        dataset
            .commit_existing_index_segments("i_idx", "cat", vec![legacy_segment])
            .await
            .unwrap();
    }
    let is_tagged = matches!(mismatch, RecordingMismatch::TaggedHistoryRequired);
    if is_tagged {
        let indices = load_all_indices(&dataset).await.unwrap().as_ref().clone();
        let manifest = Arc::make_mut(&mut dataset.manifest);
        *manifest.reader_feature_word_mut() |=
            lance_table::feature_flags::Feature::FragmentReuseIndex.test_mask();
        *manifest.writer_feature_word_mut() |=
            lance_table::feature_flags::Feature::FragmentReuseIndex.test_mask();
        crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, indices).await;
        let error = plan_compaction(&dataset, &deferred).await.unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(error.to_string().contains(expected), "{error}");
    }
    let version = dataset.version().version;

    let error = commit_compaction(
        &mut dataset,
        results,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &deferred,
    )
    .await
    .unwrap_err();
    if is_tagged {
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    } else {
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    }
    assert!(error.to_string().contains(expected), "{error}");
    dataset.checkout_latest().await.unwrap();
    assert_eq!(dataset.version().version, version);
}
#[rstest]
#[case::remap(CatchUp::Remap, false)]
#[case::merge_segments(CatchUp::MergeSegments, false)]
// Zone maps cannot be remapped.
#[case::merge_zone_map_segments_with_stable_row_ids(CatchUp::MergeSegments, true)]
#[tokio::test]
async fn test_index_built_before_the_rewrite_publishes_is_retained_and_caught_up(
    #[case] catch_up: CatchUp,
    #[case] enable_stable_row_ids: bool,
    #[values(false, true)] is_built_after_an_append: bool,
) {
    let mut data_gen =
        BatchGenerator::new().col(Box::new(IncrementingInt32::new().named("i".to_owned())));
    let mut dataset = Dataset::write(
        data_gen.batch(500),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 100,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.delete("i >= 10 AND i < 60").await.unwrap();
    let (index_type, params) = if enable_stable_row_ids {
        (
            IndexType::ZoneMap,
            ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        )
    } else {
        (IndexType::Scalar, ScalarIndexParams::default())
    };
    // An existing index makes the compaction record an FRI.
    dataset
        .create_index(&["i"], index_type, Some("scalar".into()), &params, false)
        .await
        .unwrap();
    let mut stale = dataset.clone();
    if is_built_after_an_append {
        dataset.append(data_gen.batch(100), None).await.unwrap();
    }
    dataset
        .create_index(&["i"], index_type, Some("second".into()), &params, false)
        .await
        .unwrap();
    compact_files(
        &mut stale,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    dataset.checkout_latest().await.unwrap();
    dataset.drop_index("scalar").await.unwrap();

    let frag_reuse = dataset.frag_reuse_index().await.unwrap().unwrap();
    let watermark = frag_reuse.details.versions[0].dataset_version;
    let second = stored_index(&dataset, "second").await;
    assert!(second.dataset_version < watermark);
    let coverage = second.fragment_bitmap.as_ref().unwrap();
    let listed = dataset.load_index_by_name("second").await.unwrap().unwrap();
    let live = listed.fragment_bitmap.as_ref().unwrap();
    for new_frag in frag_reuse.details.versions[0].new_frag_ids() {
        assert!(!coverage.contains(new_frag as u32));
        assert!(live.contains(new_frag as u32));
    }
    for old_frag in frag_reuse.details.versions[0].old_frag_ids() {
        assert!(coverage.contains(old_frag as u32));
        assert!(!live.contains(old_frag as u32));
    }

    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert_eq!(frag_reuse_watermarks(&dataset).await, vec![watermark]);
    assert_eq!(rows_found_through_index(&dataset).await, 11);

    catch_up_index(&mut dataset, "second", catch_up).await;
    let caught_up = dataset.load_index_by_name("second").await.unwrap().unwrap();
    assert_ne!(caught_up.uuid, second.uuid);
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert!(frag_reuse_watermarks(&dataset).await.is_empty());
    assert_eq!(rows_found_through_index(&dataset).await, 11);
}
#[rstest]
#[case::at_watermark_remap(Boundary::AtWatermark, CatchUp::Remap)]
#[case::at_watermark_merge(Boundary::AtWatermark, CatchUp::MergeSegments)]
#[case::after_watermark(Boundary::AfterWatermark, CatchUp::Remap)]
#[tokio::test]
async fn test_index_at_the_watermark_boundary(
    #[case] boundary: Boundary,
    #[case] catch_up: CatchUp,
) {
    let dir = TempStrDir::default();
    let handler = Arc::new(RaceBeforeRewrite::default());
    let mut dataset = racing_dataset(dir.as_str(), handler.clone()).await;
    if matches!(boundary, Boundary::AtWatermark) {
        handler.arm(&dataset, vec![Race::BuildIndex]);
    }
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let watermark = frag_reuse_watermarks(&dataset).await[0];
    assert_eq!(watermark, dataset.manifest.version - 1);

    match boundary {
        Boundary::AtWatermark => {
            let (mut handle, index) = handler.built.lock().unwrap().take().unwrap();
            let read_version = index.dataset_version;
            handle
                .apply_commit(
                    Transaction::new(
                        read_version,
                        Operation::CreateIndex {
                            new_indices: vec![index],
                            removed_indices: vec![],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
        }
        Boundary::AfterWatermark => {
            dataset
                .create_index(
                    &["i"],
                    IndexType::BTree,
                    Some("second".into()),
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
        }
    }
    dataset.checkout_latest().await.unwrap();
    dataset.drop_index("scalar").await.unwrap();
    let second = stored_index(&dataset, "second").await;
    let is_at_watermark = matches!(boundary, Boundary::AtWatermark);
    assert_eq!(
        second.dataset_version,
        watermark + u64::from(!is_at_watermark)
    );

    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert_eq!(
        frag_reuse_watermarks(&dataset).await.len(),
        usize::from(is_at_watermark)
    );
    assert_eq!(rows_found_through_index(&dataset).await, 11);
    if is_at_watermark {
        catch_up_index(&mut dataset, "second", catch_up).await;
        let caught_up = dataset.load_index_by_name("second").await.unwrap().unwrap();
        assert_ne!(caught_up.uuid, second.uuid);
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        assert!(frag_reuse_watermarks(&dataset).await.is_empty());
        assert_eq!(rows_found_through_index(&dataset).await, 11);
    }
}
#[rstest]
#[case::direct(Publication::Direct)]
#[case::after_repeated_retries(Publication::AfterRetries)]
#[case::over_a_concurrent_cleanup(Publication::OverAConcurrentCleanup)]
#[tokio::test]
async fn test_reuse_version_is_stamped_just_before_its_rewrite_publishes(
    #[case] publication: Publication,
) {
    let dir = TempStrDir::default();
    let handler = Arc::new(RaceBeforeRewrite::default());
    let mut dataset = racing_dataset(dir.as_str(), handler.clone()).await;
    let options = CompactionOptions {
        target_rows_per_fragment: 100,
        defer_index_remap: true,
        ..Default::default()
    };
    compact_files(&mut dataset, options.clone(), None)
        .await
        .unwrap();
    let earlier = frag_reuse_watermarks(&dataset).await;
    assert_eq!(earlier, vec![dataset.manifest.version - 1]);

    dataset.delete("i >= 210 AND i < 260").await.unwrap();
    let rows = dataset.count_rows(None).await.unwrap();
    match publication {
        Publication::Direct => {
            compact_files(&mut dataset, options, None).await.unwrap();
        }
        Publication::AfterRetries => {
            handler.arm(&dataset, vec![Race::Append, Race::Append]);
            compact_files(&mut dataset, options, None).await.unwrap();
            assert!(handler.races.lock().unwrap().is_empty());
        }
        Publication::OverAConcurrentCleanup => {
            let completed = execute_compaction_plan(&dataset, &options).await;
            let mut cleaner = dataset.clone();
            remapping::remap_column_index(&mut cleaner, &["i"], Some("scalar".into()))
                .await
                .unwrap();
            cleanup_frag_reuse_index(&mut cleaner).await.unwrap();
            assert!(frag_reuse_watermarks(&cleaner).await.is_empty());
            commit_compaction(
                &mut dataset,
                completed,
                Arc::new(DatasetIndexRemapperOptions::default()),
                &options,
            )
            .await
            .unwrap();
        }
    }

    let retained = match publication {
        Publication::OverAConcurrentCleanup => vec![],
        _ => earlier,
    };
    assert_eq!(
        frag_reuse_watermarks(&dataset).await,
        [retained, vec![dataset.manifest.version - 1]].concat()
    );
    let appended = match publication {
        Publication::AfterRetries => 4,
        _ => 0,
    };
    assert_eq!(dataset.count_rows(None).await.unwrap(), rows + appended);
} // check_rewrite_txn takes the (None, Some(_)) branch when a Rewrite with
// defer_index_remap=true is committed against a previously committed
// CreateIndex, declaring COMPATIBLE without verifying that the Rewrite's
// FRI groups don't straddle the CreateIndex's fragment bitmap. When a
// group mixes indexed and unindexed fragments, commit succeeds and later
// queries fail at load_indices with "split of indexed and non-indexed
// data".
#[rstest]
#[case::stale(false)]
#[case::fresh(true)]
#[tokio::test]
async fn test_rewrite_fri_vs_create_index_conflict(#[case] is_fresh_handle: bool) {
    use crate::index::DatasetIndexExt;
    use crate::index::vector::VectorIndexParams;
    use futures::TryStreamExt;
    use lance_datagen::{BatchCount, Dimension, RowCount, array, gen_batch};
    use lance_index::IndexType;
    use lance_linalg::distance::MetricType;

    async fn append_fragment(uri: &str, rows: u64) -> Dataset {
        let reader = gen_batch()
            .col("vec", array::rand_vec::<Float32Type>(Dimension::from(16)))
            .into_reader_rows(RowCount::from(rows), BatchCount::from(1));
        let params = WriteParams {
            max_rows_per_file: rows as usize,
            mode: WriteMode::Append,
            ..Default::default()
        };
        Dataset::write(reader, uri, Some(params)).await.unwrap()
    }

    let tmpdir = TempStrDir::default();
    let uri = format!("file://{}", tmpdir.as_str());

    // frag0 (256 rows) with a base IVF index.
    let reader = gen_batch()
        .col("vec", array::rand_vec::<Float32Type>(Dimension::from(16)))
        .into_reader_rows(RowCount::from(256), BatchCount::from(1));
    let mut dataset = Dataset::write(
        reader,
        &uri,
        Some(WriteParams {
            max_rows_per_file: 256,
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let index_params = VectorIndexParams::ivf_pq(2, 8, 2, MetricType::L2, 50);
    dataset
        .create_index(&["vec"], IndexType::Vector, None, &index_params, true)
        .await
        .unwrap();

    // Append frag1 (unindexed), snapshot a stale handle pointing here,
    // then append frag2 (also unindexed).
    dataset = append_fragment(&uri, 64).await;
    let mut stale = dataset.clone();
    dataset = append_fragment(&uri, 64).await;

    // Plan + execute compaction of frag1+frag2 with deferred remap.
    let options = CompactionOptions {
        defer_index_remap: true,
        ..Default::default()
    };
    let plan = plan_compaction(&dataset, &options).await.unwrap();
    assert!(!plan.tasks.is_empty());
    let snapshot = dataset.clone();
    let completed: Vec<RewriteResult> = futures::stream::iter(plan.tasks.into_iter())
        .map(|task| rewrite_files(Cow::Borrowed(&snapshot), task, &options))
        .buffer_unordered(1)
        .try_collect()
        .await
        .unwrap();

    // optimize_indices on the stale handle indexes frag1 only (frag2
    // didn't exist at that version), commits as CreateIndex. `dataset`
    // stays at its pre-optimize version so the Rewrite commit has to
    // conflict-check against this CreateIndex.
    stale
        .optimize_indices(&lance_index::optimize::OptimizeOptions::append())
        .await
        .unwrap();

    let before_commit = Dataset::open(&uri).await.unwrap();
    let expected_fragments = before_commit.manifest.fragments.clone();
    let expected_indices = load_all_indices(&before_commit).await.unwrap();
    if is_fresh_handle {
        dataset = before_commit;
    }

    // Commit the pre-executed Rewrite. The FRI group [frag1, frag2]
    // straddles the new CreateIndex bitmap (frag1 indexed, frag2 not), so
    // check_rewrite_txn must reject this as a retryable conflict rather
    // than letting it commit into a broken state that fails queries.
    let err = commit_compaction(
        &mut dataset,
        completed,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .expect_err("commit should fail with retryable conflict");
    assert!(
        matches!(err, Error::RetryableCommitConflict { .. }),
        "unexpected error: {err}"
    );
    let latest = Dataset::open(&uri).await.unwrap();
    assert_eq!(latest.manifest.fragments, expected_fragments);
    assert_eq!(load_all_indices(&latest).await.unwrap(), expected_indices);
}

#[tokio::test]
async fn test_create_index_vs_committed_rewrite_fri_conflict() {
    use crate::index::DatasetIndexExt;
    use crate::index::vector::VectorIndexParams;
    use futures::TryStreamExt;
    use lance_datagen::{BatchCount, Dimension, RowCount, array, gen_batch};
    use lance_index::IndexType;
    use lance_linalg::distance::MetricType;

    async fn append_fragment(uri: &str, rows: u64) -> Dataset {
        let reader = gen_batch()
            .col("vec", array::rand_vec::<Float32Type>(Dimension::from(16)))
            .into_reader_rows(RowCount::from(rows), BatchCount::from(1));
        let params = WriteParams {
            max_rows_per_file: rows as usize,
            mode: WriteMode::Append,
            ..Default::default()
        };
        Dataset::write(reader, uri, Some(params)).await.unwrap()
    }

    let tmpdir = TempStrDir::default();
    let uri = format!("file://{}", tmpdir.as_str());

    // frag0 (256 rows) with a base IVF index.
    let reader = gen_batch()
        .col("vec", array::rand_vec::<Float32Type>(Dimension::from(16)))
        .into_reader_rows(RowCount::from(256), BatchCount::from(1));
    let mut dataset = Dataset::write(
        reader,
        &uri,
        Some(WriteParams {
            max_rows_per_file: 256,
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let index_params = VectorIndexParams::ivf_pq(2, 8, 2, MetricType::L2, 50);
    dataset
        .create_index(&["vec"], IndexType::Vector, None, &index_params, true)
        .await
        .unwrap();

    // Append frag1 (unindexed), snapshot a stale handle pointing here,
    // then append frag2 (also unindexed).
    dataset = append_fragment(&uri, 64).await;
    let mut stale = dataset.clone();
    dataset = append_fragment(&uri, 64).await;

    // Plan, execute, and commit deferred compaction of [frag1, frag2] -> [frag3] FIRST.
    let options = CompactionOptions {
        defer_index_remap: true,
        ..Default::default()
    };
    let plan = plan_compaction(&dataset, &options).await.unwrap();
    assert!(!plan.tasks.is_empty());
    let snapshot = dataset.clone();
    let completed: Vec<RewriteResult> = futures::stream::iter(plan.tasks.into_iter())
        .map(|task| rewrite_files(Cow::Borrowed(&snapshot), task, &options))
        .buffer_unordered(1)
        .try_collect()
        .await
        .unwrap();
    commit_compaction(
        &mut dataset,
        completed,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .unwrap();

    let before_optimize = Dataset::open(&uri).await.unwrap();
    let expected_fragments = before_optimize.manifest.fragments.clone();
    let expected_indices = load_all_indices(&before_optimize).await.unwrap();
    assert!(!frag_reuse_watermarks(&before_optimize).await.is_empty());

    // Reverse order of test_rewrite_fri_vs_create_index_conflict: the stale
    // optimize_indices builds a segment covering frag1 only, straddling the
    // committed deferred rewrite group [frag1, frag2]. It must fail with a
    // retryable conflict instead of committing a segment that breaks
    // remap_column_index and pins the fragment reuse index permanently.
    let err = stale
        .optimize_indices(&lance_index::optimize::OptimizeOptions::append())
        .await
        .expect_err("optimize_indices should fail with retryable conflict");
    assert!(
        matches!(err, Error::RetryableCommitConflict { .. }),
        "unexpected error: {err}"
    );

    let mut latest = Dataset::open(&uri).await.unwrap();
    assert_eq!(latest.manifest.fragments, expected_fragments);
    assert_eq!(load_all_indices(&latest).await.unwrap(), expected_indices);

    // Subsequent index remapping and FRI cleanup must succeed cleanly.
    crate::dataset::optimize::remapping::remap_column_index(&mut latest, &["vec"], None)
        .await
        .unwrap();
    cleanup_frag_reuse_index(&mut latest).await.unwrap();
    assert!(frag_reuse_watermarks(&latest).await.is_empty());
}

/// Reproduce the distributed-compaction concurrent-delete data-resurrection bug.
///
/// In the distributed (Spark) path the caller opens **two separate** `Dataset` handles:
///
/// 1. dataset_plan  — used for `plan_compaction` (version = V)
/// 2. dataset_commit — opened **fresh** for `commit_compaction` (version = V+N)
///
/// Because `commit_compaction` builds the `Rewrite` transaction with
/// `dataset.manifest.version` (= V+N), `load_and_sort_new_transactions` only
/// scans versions after V+N and finds nothing.  Any concurrent DELETE that
/// happened between V and V+N is silently ignored, causing the deleted rows to
/// reappear in the compacted fragment.
///
/// After the fix, `commit_compaction` uses `min(tasks.read_version)` (= V) as
/// the transaction `read_version`, so the conflict checker correctly loads and
/// rejects the DELETE, returning a retryable conflict error instead of silently
/// resurrecting data.
#[tokio::test]
async fn test_distributed_compact_concurrent_delete_no_resurrection() {
    let test_dir = TempStrDir::default();
    let test_uri = &test_dir;

    // Write 4 fragments × 1 000 rows each (a=0..4000).
    let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
    let data = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(0..4_000))],
    )
    .unwrap();
    let mut dataset_plan = Dataset::write(
        RecordBatchIterator::new(vec![Ok(data)], schema.clone()),
        test_uri,
        Some(WriteParams {
            max_rows_per_file: 1_000,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    assert_eq!(dataset_plan.manifest.version, 1);
    assert_eq!(dataset_plan.get_fragments().len(), 4);

    // ── Step 1: plan compaction at version V=1 ───────────────────────────────
    let options = CompactionOptions {
        target_rows_per_fragment: 10_000,
        ..Default::default()
    };
    let plan = plan_compaction(&dataset_plan, &options).await.unwrap();
    assert_eq!(plan.tasks().len(), 1, "expected one compaction task");

    // ── Step 2: execute tasks (simulating distributed executors at V=1) ──────
    // Clone dataset_plan so the closure can own its copy while the original
    // remains available for the concurrent DELETE in Step 3.
    let dataset_for_tasks = dataset_plan.clone();
    let results: Vec<RewriteResult> = futures::stream::iter(plan.compaction_tasks())
        .then(|task| {
            let ds = dataset_for_tasks.clone();
            async move {
                // Executors open the dataset at the planned read_version
                task.execute(&ds).await.unwrap()
            }
        })
        .collect()
        .await;
    assert_eq!(results.len(), 1);
    assert_eq!(
        results[0].read_version, 1,
        "tasks must carry read_version=1"
    );

    // ── Step 3: concurrent DELETE commits at V=2 ─────────────────────────────
    // Delete rows where a < 1000 (the first 1 000 rows in fragment 0).
    dataset_plan.delete("a < 1000").await.unwrap();
    assert_eq!(dataset_plan.manifest.version, 2);

    // ── Step 4: the Spark driver opens a *fresh* dataset (latest = V=2) ──────
    // This is exactly what OptimizeExec.scala does for commitCompaction.
    let mut dataset_commit = Dataset::open(test_uri).await.unwrap();
    assert_eq!(
        dataset_commit.manifest.version, 2,
        "fresh dataset must be at the post-delete version"
    );

    // ── Step 5: commit_compaction with the stale results ─────────────────────
    let commit_result = commit_compaction_with_outcome(
        &mut dataset_commit,
        results,
        Arc::new(IgnoreRemap::default()),
        &options,
    )
    .await;

    // ── Step 6: assert correct behaviour ─────────────────────────────────────
    // BEFORE fix: commit_result is Ok(…) and the deleted rows are resurrected.
    // AFTER  fix: commit_result is Err(retryable conflict), protecting data integrity.
    assert!(
        commit_result.is_err(),
        "commit_compaction must fail with a conflict error when a concurrent \
             DELETE touched the same fragments; got Ok instead — deleted rows were \
             silently resurrected"
    );
    let failure = commit_result.unwrap_err();
    assert_eq!(failure.rewrite, CompactionPhaseOutcome::NotPublished);
    assert_eq!(failure.repack, CompactionPhaseOutcome::NotPublished);
    let err_msg = failure.source.to_string();
    assert!(
        err_msg.contains("retryable")
            || err_msg.contains("conflict")
            || err_msg.contains("preempted"),
        "expected a retryable conflict error, got: {err_msg}"
    );

    // The on-disk table must still reflect the DELETE (a < 1000 remains absent).
    let latest = Dataset::open(test_uri).await.unwrap();
    let row_count = latest
        .count_rows(Some("a < 1000".to_string()))
        .await
        .unwrap();
    assert_eq!(
        row_count, 0,
        "rows deleted before compaction must not be resurrected; found {row_count}"
    );
    let results = execute_compaction_plan(&latest, &options).await;
    let mut latest = latest;
    let metrics = commit_compaction_with_outcome(
        &mut latest,
        results,
        Arc::new(IgnoreRemap::default()),
        &options,
    )
    .await
    .unwrap();
    assert_eq!(metrics.fragments_added, 1);
    let reopened = Dataset::open(test_uri).await.unwrap();
    assert_eq!(reopened.count_rows(None).await.unwrap(), 3_000);
    assert_eq!(
        reopened.count_rows(Some("a < 1000".into())).await.unwrap(),
        0
    );
}
/// Once `commit_compaction` reaches the Rewrite commit, its input may be a
/// replay of a result whose earlier commit landed ambiguously, so a failure
/// must leave data files for GC instead of deleting files that an existing
/// version may reference. `compact_files` produced its own files, so a commit
/// verified not to have landed reclaims them.
#[rstest]
#[case::in_process(true)]
#[case::replayed(false)]
#[tokio::test]
async fn test_compaction_data_files_after_commit_failure(#[case] in_process: bool) {
    use crate::dataset::builder::DatasetBuilder;
    use crate::utils::test::FailingProxyStore;
    use lance_io::object_store::ObjectStoreParams;

    let test_dir = TempStrDir::default();
    let test_uri = test_dir.as_str();
    // Prefix `/` so Windows drive letters (e.g. `C:`) don't get parsed as
    // the URL authority.
    let path_prefix = if test_uri.starts_with('/') { "" } else { "/" };
    let routed_uri = format!("file-object-store://{path_prefix}{test_uri}");

    let data = sample_data();
    let reader = RecordBatchIterator::new(vec![Ok(data.slice(0, 200))], data.schema());
    Dataset::write(
        reader,
        &routed_uri,
        Some(WriteParams {
            max_rows_per_file: 100,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let baseline_files = count_data_files_in(test_uri);

    let failing = Arc::new(FailingProxyStore::new());
    // `commit_compaction` first calls `reserve_fragment_ids` (which writes a
    // ReserveFragments transaction) and then calls `apply_commit` for the
    // rewrite itself. Skip the first transaction write so the reserve
    // succeeds, and fail the second so `apply_commit` errors out — that's
    // the branch we want to exercise cleanup for.
    failing.fail_after_n("put", "_transactions", 1, "injected commit failure");
    failing.fail_after_n(
        "put_multipart",
        "_transactions",
        1,
        "injected commit failure",
    );

    let mut dataset = DatasetBuilder::from_uri(&routed_uri)
        .with_read_params(crate::dataset::ReadParams {
            store_options: Some(ObjectStoreParams {
                object_store_wrapper: Some(failing.clone()),
                ..Default::default()
            }),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();

    let options = CompactionOptions {
        target_rows_per_fragment: 1000,
        ..Default::default()
    };
    let result = if in_process {
        compact_files(&mut dataset, options, None).await
    } else {
        let results = execute_compaction_plan(&dataset, &options).await;
        commit_compaction(
            &mut dataset,
            results,
            Arc::new(DatasetIndexRemapperOptions::default()),
            &options,
        )
        .await
    };
    assert!(
        result.is_err(),
        "Compaction should fail when transaction commit fails"
    );

    if in_process {
        assert_eq!(
            count_data_files_in(test_uri),
            baseline_files,
            "Files written by the failed in-process compaction should be reclaimed"
        );
    } else {
        assert!(
            count_data_files_in(test_uri) > baseline_files,
            "Replayable data files should be retained for GC after the Rewrite commit fails"
        );
    }
}
/// Relative paths of every object under the data/ and _blobs/ directories.
fn payload_paths(uri: &str) -> std::collections::BTreeSet<String> {
    ["data", "_blobs"]
        .into_iter()
        .flat_map(|dir| {
            std::fs::read_dir(std::path::Path::new(uri).join(dir))
                .into_iter()
                .flatten()
                .filter_map(|entry| entry.ok())
                .map(move |entry| format!("{dir}/{}", entry.file_name().to_string_lossy()))
        })
        .collect()
}

/// Fail the Rewrite commit of a compaction over the blob column of the table at
/// uri, then check what the failure leaves behind.
///
/// A compaction that produced its own results reclaims every object it created
/// and the source payloads still read back. A replayed result keeps its
/// objects, so the saved results still commit and read back the same bytes.
/// created_prefix is where the compaction writes its new payloads: a fixture
/// that creates none fails instead of passing vacuously.
async fn assert_blob_compaction_after_commit_failure(
    uri: &str,
    options: CompactionOptions,
    in_process: bool,
    created_prefix: &str,
) {
    use crate::dataset::builder::DatasetBuilder;
    use crate::utils::test::FailingProxyStore;
    use lance_io::object_store::ObjectStoreParams;

    let source = Arc::new(Dataset::open(uri).await.unwrap());
    let expected = read_blob_bytes_by_index(&source, "blob").await;
    assert!(expected.iter().all(|(_, bytes)| bytes.is_some()));
    let before = payload_paths(uri);

    let path_prefix = if uri.starts_with('/') { "" } else { "/" };
    let failing = Arc::new(FailingProxyStore::new());
    // The first transaction write reserves fragment ids; fail the Rewrite
    // commit that follows it.
    failing.fail_after_n("put", "_transactions", 1, "injected commit failure");
    failing.fail_after_n(
        "put_multipart",
        "_transactions",
        1,
        "injected commit failure",
    );
    let mut dataset = DatasetBuilder::from_uri(format!("file-object-store://{path_prefix}{uri}"))
        .with_read_params(crate::dataset::ReadParams {
            store_options: Some(ObjectStoreParams {
                object_store_wrapper: Some(failing),
                ..Default::default()
            }),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();

    let remapper = Arc::new(DatasetIndexRemapperOptions::default());
    let results = if in_process {
        None
    } else {
        Some(execute_compaction_plan(&dataset, &options).await)
    };
    let result = match &results {
        None => compact_files(&mut dataset, options.clone(), None).await,
        Some(results) => {
            commit_compaction(&mut dataset, results.clone(), remapper.clone(), &options).await
        }
    };
    assert!(
        result.is_err(),
        "Compaction should fail when transaction commit fails"
    );

    let after = payload_paths(uri);
    if in_process {
        assert_eq!(
            after, before,
            "The failed in-process compaction should reclaim every object it created"
        );
    } else {
        assert!(
            after.is_superset(&before)
                && after
                    .difference(&before)
                    .any(|path| path.starts_with(created_prefix)),
            "Replayable payloads should be retained for GC after the Rewrite commit fails"
        );
    }
    assert_eq!(read_blob_bytes_by_index(&source, "blob").await, expected);

    if let Some(results) = results {
        let mut healthy = Dataset::open(uri).await.unwrap();
        commit_compaction(&mut healthy, results, remapper, &options)
            .await
            .unwrap();
        assert_eq!(
            read_blob_bytes_by_index(&Arc::new(healthy), "blob").await,
            expected
        );
    }
}

#[rstest]
#[case::in_process(true)]
#[case::replayed(false)]
#[tokio::test]
async fn test_compaction_blob_v2_sidecars_after_commit_failure(#[case] in_process: bool) {
    use crate::BlobArrayBuilder;

    let test_dir = TempStrDir::default();
    let test_uri = test_dir.as_str();

    let id_array = Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef;
    // Use one packed blob and one dedicated blob to verify both sidecar layouts.
    let packed_data = vec![0u8; 100 * 1024];
    let dedicated_data = vec![1u8; 5 * 1024 * 1024];
    let mut blob_builder = BlobArrayBuilder::new(2);
    blob_builder.push_bytes(&packed_data).unwrap();
    blob_builder.push_bytes(&dedicated_data).unwrap();
    let blob_array: ArrayRef = blob_builder.finish().unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        crate::blob_field("blob", true),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![id_array, blob_array]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());

    Dataset::write(
        reader,
        test_uri,
        Some(WriteParams {
            max_rows_per_file: 1, // Create 2 fragments
            enable_stable_row_ids: true,
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let options = CompactionOptions {
        target_rows_per_fragment: 1000,
        ..Default::default()
    };
    assert_blob_compaction_after_commit_failure(test_uri, options, in_process, "data/").await;
}

#[rstest]
#[case::in_process(true)]
#[case::replayed(false)]
#[tokio::test]
async fn test_compaction_managed_blob_payloads_after_commit_failure(#[case] in_process: bool) {
    let test_dir = TempStrDir::default();
    let test_uri = test_dir.as_str();

    // Blob v1 bytes carry no payload objects, so compacting them into a
    // managed 2.2 table makes the compaction create the managed payloads.
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("blob", DataType::LargeBinary, false).with_metadata(
            std::collections::HashMap::from([(BLOB_META_KEY.to_string(), "true".to_string())]),
        ),
    ]));
    let payloads = [vec![1u8; 100_000], vec![2u8; 100_000]];
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef,
            Arc::new(LargeBinaryArray::from_iter_values(&payloads)) as ArrayRef,
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        test_uri,
        Some(WriteParams {
            max_rows_per_file: 1, // Create 2 fragments
            data_storage_version: Some(LanceFileVersion::V2_1),
            features: FeatureChange::enabling([Feature::MixedDataFileVersions]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .update_schema_metadata([(lance_table::feature_flags::MANAGED_BLOBS_META_KEY, "true")])
        .await
        .unwrap();

    let options = CompactionOptions {
        target_rows_per_fragment: 1000,
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..Default::default()
    };
    assert_blob_compaction_after_commit_failure(test_uri, options, in_process, "_blobs/").await;
}

/// A small dataset with one BTree index and four fragments, so that an eager
/// compaction rewrites the index and therefore mints an `_indices/{uuid}`
/// directory before committing.
async fn reclaim_fixture(uri: &str, handler: Arc<dyn CommitHandler>) -> Dataset {
    let mut data_gen =
        BatchGenerator::new().col(Box::new(IncrementingInt32::new().named("i".to_owned())));
    let mut dataset = Dataset::write(
        data_gen.batch(200),
        uri,
        Some(WriteParams {
            max_rows_per_file: 50,
            commit_handler: Some(handler),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    create_scalar_index(&mut dataset, "i", false).await;
    dataset
}

fn reclaim_options() -> CompactionOptions {
    CompactionOptions {
        target_rows_per_fragment: 1000,
        ..Default::default()
    }
}

async fn commit_with_injected_rewrite_failure(dataset: &mut Dataset) -> Box<CompactionCommitError> {
    let options = reclaim_options();
    let results = execute_compaction_plan(dataset, &options).await;
    commit_compaction_with_outcome(
        dataset,
        results,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .expect_err("the injected failure must surface")
}

/// Asserts the reopened dataset answers `filter` the same way with and
/// without the index, and that the answer is non-empty.
async fn assert_indexed_query_matches(uri: &str, filter: &str) {
    let dataset = Dataset::open(uri).await.unwrap();
    let indexed = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .use_scalar_index(true)
        .try_into_batch()
        .await
        .unwrap();
    let plain = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .use_scalar_index(false)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(indexed, plain, "indexed and plain scans must agree");
    assert!(indexed.num_rows() > 0, "the filter must match some rows");
}

/// The shape reported in #7207: a concurrent DELETE lands before the rewrite
/// publishes, the retry's conflict check rejects the rewrite, and the index
/// directory the remap minted is reclaimed while the original index survives.
#[tokio::test]
async fn test_delete_conflict_reclaims_remapped_index_dir() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let handler = Arc::new(RaceBeforeRewrite::default());
    let mut dataset = reclaim_fixture(uri, handler.clone()).await;
    let before = index_dir_names(&dataset).await;
    assert_eq!(before.len(), 1);
    let files_before = list_data_files(uri);

    handler.arm(&dataset, vec![Race::Delete]);
    let error = compact_files(&mut dataset, reclaim_options(), None)
        .await
        .expect_err("the DELETE must preempt the rewrite commit");
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "expected a retryable conflict, got: {error:?}"
    );
    assert!(
        error
            .to_string()
            .contains("preempted by concurrent transaction Delete"),
        "unexpected error: {error}"
    );

    assert_eq!(
        index_dir_names(&dataset).await,
        before,
        "the remapped directory of the rejected rewrite must be reclaimed, \
         and the original index directory must survive"
    );
    assert_eq!(
        list_data_files(uri),
        files_before,
        "the data files of the rejected rewrite must be reclaimed"
    );
    assert_indexed_query_matches(uri, "i >= 20 AND i < 40").await;
}

async fn plan_compaction_into_external_base(
    uri: &str,
    target_uri: &str,
    handler: Arc<dyn CommitHandler>,
) -> (Dataset, CompactionPlanWithOutputBases) {
    let dataset = reclaim_fixture(uri, handler).await;
    let dataset = Arc::new(dataset)
        .add_bases(
            vec![BasePath::new(1, target_uri.to_owned(), None, true)],
            None,
        )
        .await
        .unwrap();
    let group = CompactionGroup {
        fragments: dataset.fragments().as_ref().clone(),
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    let plan = DefaultCompactionPlanner::new(reclaim_options())
        .unwrap()
        .plan_groups_with_output_bases(&dataset, vec![(group, Some(1))])
        .await
        .unwrap()
        .plan;
    assert_eq!(plan.num_tasks(), 1);
    (dataset, plan)
}

#[tokio::test]
async fn grouped_compaction_reclaims_output_base_after_commit_conflict() {
    let dir = TempStrDir::default();
    let target = TempStrDir::default();
    let uri = dir.as_str();
    let handler = Arc::new(RaceBeforeRewrite::default());
    let (mut dataset, plan) =
        plan_compaction_into_external_base(uri, target.as_str(), handler.clone()).await;
    let files_before = list_data_files(target.as_str());

    handler.arm(&dataset, vec![Race::Delete]);
    let error = execute_compaction_plan_with_output_bases(&mut dataset, plan, None)
        .await
        .expect_err("the DELETE must preempt the targeted rewrite commit");
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "expected a retryable conflict, got: {error:?}"
    );
    assert!(
        error
            .to_string()
            .contains("preempted by concurrent transaction Delete"),
        "unexpected error: {error}"
    );
    assert_eq!(
        list_data_files(target.as_str()),
        files_before,
        "the rejected rewrite must reclaim its files in the registered output base"
    );
    assert_indexed_query_matches(uri, "i >= 20 AND i < 40").await;
}

#[tokio::test]
async fn grouped_compaction_preserves_output_base_after_unknown_commit_status() {
    let dir = TempStrDir::default();
    let target = TempStrDir::default();
    let uri = dir.as_str();
    let handler = Arc::new(AmbiguousCommitHandler::default());
    let (mut dataset, plan) =
        plan_compaction_into_external_base(uri, target.as_str(), handler.clone()).await;

    handler.fail_next_rewrite(AmbiguousFailure::LandAndErrorWithoutVerification);
    let error = execute_compaction_plan_with_output_bases(&mut dataset, plan, None)
        .await
        .expect_err("the unknown publication outcome must surface as an error");
    assert!(
        error.is_commit_status_unknown(),
        "unexpected error: {error}"
    );

    let reopened = Dataset::open(uri).await.unwrap();
    let fragments = reopened.fragments();
    assert_eq!(fragments.len(), 1);
    let file = &fragments[0].files[0];
    assert_eq!(file.base_id, Some(1));
    assert!(list_data_files(target.as_str()).contains(&file.path));
    assert_indexed_query_matches(uri, "i >= 20 AND i < 40").await;
}

#[tokio::test]
async fn grouped_compaction_reclaims_completed_outputs_after_task_failure() {
    let dir = TempStrDir::default();
    let uri = format!("{dir}/primary.lance");
    let first_output = format!("{dir}/first-output");
    let blocked_output = format!("{dir}/blocked-output");
    let data = arrow_array::record_batch!(("value", Int64, [0, 1, 2, 3, 4, 5, 6, 7])).unwrap();
    let schema = data.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(data)], schema),
        uri.as_str(),
        Some(WriteParams {
            initial_bases: Some(vec![
                BasePath::new(1, first_output.clone(), None, false),
                BasePath::new(2, blocked_output.clone(), None, false),
            ]),
            max_rows_per_file: 2,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let version_before = dataset.version_id();
    let fragments_before = dataset.fragments().clone();
    let (fragment_pairs, remainder) = fragments_before.as_chunks::<2>();
    assert!(remainder.is_empty());
    let groups = fragment_pairs
        .iter()
        .zip([1, 2])
        .map(|(fragments, base_id)| {
            (
                CompactionGroup {
                    fragments: fragments.to_vec(),
                    output_clustering_id: None,
                    output_metadata: HashMap::new(),
                },
                Some(base_id),
            )
        })
        .collect();
    let plan = DefaultCompactionPlanner::new(CompactionOptions {
        target_rows_per_fragment: 8,
        num_threads: Some(1),
        ..Default::default()
    })
    .unwrap()
    .plan_groups_with_output_bases(&dataset, groups)
    .await
    .unwrap()
    .plan;
    assert_eq!(
        plan.compaction_tasks()
            .map(|task| task.output_base_id())
            .collect::<Vec<_>>(),
        [Some(1), Some(2)]
    );
    std::fs::write(&blocked_output, b"occupy the second output path").unwrap();

    let error = execute_compaction_plan_with_output_bases(&mut dataset, plan, None)
        .await
        .expect_err("the second task cannot write beneath a file");
    assert!(
        matches!(error, Error::IO { .. }),
        "unexpected error: {error}"
    );
    assert!(
        std::fs::read_dir(&first_output)
            .expect("the first task must have created its output directory")
            .next()
            .is_none(),
        "the completed task's output must be reclaimed"
    );
    let reopened = Dataset::open(uri.as_str()).await.unwrap();
    assert_eq!(reopened.version_id(), version_before);
    assert_eq!(reopened.fragments(), &fragments_before);
}

/// A remapper whose answers are fixed by the caller, standing in for a
/// caller-managed remapper that decides its own index ids.
#[derive(Debug)]
struct FixedAnswerRemapper {
    answers: Vec<RemappedIndex>,
}

#[async_trait]
impl IndexRemapper for FixedAnswerRemapper {
    async fn remap_indices(&self, _: RowAddrRemap, _: &[u64]) -> Result<Vec<RemappedIndex>> {
        Ok(self.answers.clone())
    }
}

#[derive(Debug)]
struct FixedAnswerRemapperOptions {
    answers: Vec<RemappedIndex>,
}

#[async_trait]
impl IndexRemapperOptions for FixedAnswerRemapperOptions {
    async fn create_remapper(&self, _: &Dataset) -> Result<Option<Box<dyn IndexRemapper>>> {
        Ok(Some(Box::new(FixedAnswerRemapper {
            answers: self.answers.clone(),
        })))
    }
}

/// A caller-supplied remapper owns the ids it reports, so its directory
/// survives a commit verified not to have landed. A replay may reuse the very
/// same id, and the directory may hold files written outside the compaction.
#[tokio::test]
async fn test_custom_remapper_index_dir_survives_preemption() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let handler = Arc::new(RaceBeforeRewrite::default());
    let mut dataset = reclaim_fixture(uri, handler.clone()).await;
    let original = stored_index(&dataset, "scalar").await;

    let owned_uuid = Uuid::new_v4();
    let owned_dir = std::path::Path::new(uri)
        .join("_indices")
        .join(owned_uuid.to_string());
    std::fs::create_dir_all(&owned_dir).unwrap();
    std::fs::write(owned_dir.join("payload"), b"owned by the caller's remapper").unwrap();

    let remapper = Arc::new(FixedAnswerRemapperOptions {
        answers: vec![RemappedIndex {
            old_id: original.uuid,
            new_id: owned_uuid,
            index_details: original.index_details.as_ref().unwrap().as_ref().clone(),
            index_version: original.index_version as u32,
            files: original.files.clone(),
            minor_version: original.minor_version,
        }],
    });
    let before = index_dir_names(&dataset).await;
    assert!(before.contains(&owned_uuid.to_string()));

    handler.arm(&dataset, vec![Race::Delete]);
    let error = compact_files(&mut dataset, reclaim_options(), Some(remapper))
        .await
        .expect_err("the DELETE must preempt the rewrite commit");
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "expected a retryable conflict, got: {error:?}"
    );
    assert!(
        error
            .to_string()
            .contains("preempted by concurrent transaction Delete"),
        "unexpected error: {error}"
    );

    assert_eq!(
        index_dir_names(&dataset).await,
        before,
        "a directory behind a caller-supplied remapper's id must survive a failed commit"
    );
    assert!(
        owned_dir.join("payload").exists(),
        "the caller-owned file must not be removed"
    );
    assert_indexed_query_matches(uri, "i >= 20 AND i < 40").await;
}

/// The failure injected into the Rewrite commit for
/// `test_rewrite_commit_failure_preserves_or_reclaims_index_dirs`.
#[derive(Debug, Clone, Copy)]
enum RewriteFailure {
    /// The manifest write fails and verification finds no manifest at the
    /// target version.
    VerifiedAbsent,
    /// The manifest lands, but the handler reports an error and asks for it
    /// to be propagated even though verification proves the commit landed.
    LandedThenPropagatedError,
    /// The manifest lands, but verification cannot run.
    LandedWithoutVerification,
    /// The manifest lands and a later version drops the index it published
    /// before the handler reports the error. The latest manifest therefore
    /// does not reference the minted directory: only the unverified-write
    /// flag protects it.
    LandedThenIndexDropped,
    /// As [`Self::LandedThenIndexDropped`], with verification unavailable.
    UnknownThenIndexDropped,
}

/// Inject a concurrent change between publishing a Rewrite and verifying it.
#[derive(Debug)]
struct LandThenFail {
    uri: String,
    action: AfterRewrite,
    verifying: std::sync::atomic::AtomicBool,
}

#[derive(Debug)]
enum AfterRewrite {
    DropIndex { fail_resolve: bool },
    ReplaceBranchOnVerification,
}

#[async_trait]
impl CommitHandler for LandThenFail {
    fn is_version_not_found_definitive(&self) -> bool {
        true
    }

    fn propagate_commit_error_after_success(&self) -> bool {
        true
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &object_store::path::Path,
        object_store: &ObjectStore,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<lance_table::format::Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        let is_rewrite = transaction
            .as_ref()
            .and_then(|transaction| transaction.as_pb().operation.as_ref())
            .is_some_and(|operation| matches!(operation, PbOperation::Rewrite(_)));
        let location = ConditionalPutCommitHandler
            .commit(
                manifest,
                indices,
                base_path,
                object_store,
                manifest_writer,
                naming_scheme,
                transaction,
            )
            .await?;
        if is_rewrite {
            if matches!(self.action, AfterRewrite::DropIndex { .. }) {
                let mut latest = Dataset::open(&self.uri).await.unwrap();
                latest.drop_index("scalar").await.unwrap();
            }
            self.verifying
                .store(true, std::sync::atomic::Ordering::SeqCst);
            return Err(CommitError::OtherError(Error::io(
                "simulated ambiguous commit failure",
            )));
        }
        Ok(location)
    }

    async fn resolve_version_location(
        &self,
        base_path: &object_store::path::Path,
        version: u64,
        object_store: &dyn object_store::ObjectStore,
    ) -> lance_core::Result<ManifestLocation> {
        match &self.action {
            AfterRewrite::DropIndex { fail_resolve: true }
                if self.verifying.load(std::sync::atomic::Ordering::SeqCst) =>
            {
                return Err(Error::io("simulated verification outage"));
            }
            AfterRewrite::ReplaceBranchOnVerification
                if self
                    .verifying
                    .swap(false, std::sync::atomic::Ordering::SeqCst) =>
            {
                let mut root = Dataset::open(&self.uri).await.unwrap();
                root.delete_branch("dev").await.unwrap();
                let mut replacement = root
                    .create_branch("dev", root.version_id(), None)
                    .await
                    .unwrap();
                while replacement.version_id() < version {
                    let row = BatchGenerator::new()
                        .col(Box::new(IncrementingInt32::new().named("i".to_owned())))
                        .batch(1);
                    replacement.append(row, None).await.unwrap();
                }
            }
            _ => {}
        }
        ConditionalPutCommitHandler
            .resolve_version_location(base_path, version, object_store)
            .await
    }
}

/// Whether the remapped index directory survives depends only on
/// whether verification proved the commit did not land.
#[rstest]
#[case::verified_absent(RewriteFailure::VerifiedAbsent)]
#[case::landed_then_propagated_error(RewriteFailure::LandedThenPropagatedError)]
#[case::landed_without_verification(RewriteFailure::LandedWithoutVerification)]
#[case::landed_then_index_dropped(RewriteFailure::LandedThenIndexDropped)]
#[case::unknown_then_index_dropped(RewriteFailure::UnknownThenIndexDropped)]
#[tokio::test]
async fn test_rewrite_commit_failure_preserves_or_reclaims_index_dirs(
    #[case] failure: RewriteFailure,
) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let ambiguous = Arc::new(AmbiguousCommitHandler::default());
    let mut dataset = match failure {
        RewriteFailure::LandedThenIndexDropped | RewriteFailure::UnknownThenIndexDropped => {
            reclaim_fixture(
                uri,
                Arc::new(LandThenFail {
                    uri: uri.to_owned(),
                    action: AfterRewrite::DropIndex {
                        fail_resolve: matches!(failure, RewriteFailure::UnknownThenIndexDropped),
                    },
                    verifying: Default::default(),
                }),
            )
            .await
        }
        _ => reclaim_fixture(uri, ambiguous.clone()).await,
    };
    let before = index_dir_names(&dataset).await;
    assert_eq!(before.len(), 1);

    match failure {
        RewriteFailure::VerifiedAbsent => {
            ambiguous.fail_next_rewrite(AmbiguousFailure::FailOutright);
        }
        RewriteFailure::LandedThenPropagatedError => {
            ambiguous.fail_next_rewrite(AmbiguousFailure::LandAndError);
            ambiguous
                .propagate_error_after_success
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
        RewriteFailure::LandedWithoutVerification => {
            ambiguous.fail_next_rewrite(AmbiguousFailure::LandAndErrorWithoutVerification);
        }
        RewriteFailure::LandedThenIndexDropped | RewriteFailure::UnknownThenIndexDropped => {}
    }

    let failure_result = commit_with_injected_rewrite_failure(&mut dataset).await;
    assert_eq!(failure_result.repack, CompactionPhaseOutcome::NotPublished);
    match failure {
        RewriteFailure::LandedThenPropagatedError | RewriteFailure::LandedThenIndexDropped => {
            let CompactionPhaseOutcome::Published { version, metrics } = failure_result.rewrite
            else {
                panic!("the handler verified the published rewrite")
            };
            let head = Dataset::open(uri).await.unwrap();
            let expected_version = head.manifest.version
                - u64::from(matches!(failure, RewriteFailure::LandedThenIndexDropped));
            assert_eq!(version, expected_version);
            assert_eq!(metrics.fragments_added, 1);
        }
        _ => assert_eq!(failure_result.rewrite, CompactionPhaseOutcome::Unknown),
    }
    let error = failure_result.source;
    let after = index_dir_names(&dataset).await;

    match failure {
        RewriteFailure::VerifiedAbsent => {
            // The original commit error is preserved, not replaced by a
            // cleanup error.
            assert!(
                error
                    .to_string()
                    .contains("simulated outright commit failure"),
                "unexpected error: {error}"
            );
            assert!(
                after.is_superset(&before) && after.len() == before.len() + 1,
                "an absent manifest must leave the minted directory in place"
            );
            assert_indexed_query_matches(uri, "i >= 20 AND i < 40").await;
        }
        RewriteFailure::LandedThenPropagatedError => {
            assert!(
                error
                    .to_string()
                    .contains("simulated ambiguous commit failure"),
                "unexpected error: {error}"
            );
            assert!(
                after.is_superset(&before) && after.len() == before.len() + 1,
                "a commit that landed must keep the directory its manifest references"
            );
            assert_indexed_query_matches(uri, "i >= 20 AND i < 40").await;
        }
        RewriteFailure::LandedWithoutVerification => {
            assert!(
                error.is_commit_status_unknown(),
                "unverifiable outcome must be CommitStatusUnknown, got: {error:?}"
            );
            assert!(
                after.is_superset(&before) && after.len() == before.len() + 1,
                "an unknown commit outcome must keep every index directory"
            );
            assert_indexed_query_matches(uri, "i >= 20 AND i < 40").await;
        }
        RewriteFailure::LandedThenIndexDropped | RewriteFailure::UnknownThenIndexDropped => {
            if matches!(failure, RewriteFailure::UnknownThenIndexDropped) {
                assert!(
                    error.is_commit_status_unknown(),
                    "unverifiable outcome must be CommitStatusUnknown, got: {error:?}"
                );
            } else {
                assert!(
                    error
                        .to_string()
                        .contains("simulated ambiguous commit failure"),
                    "unexpected error: {error}"
                );
            }
            assert!(
                after.is_superset(&before) && after.len() == before.len() + 1,
                "a minted directory referenced by any version must survive, even when the                  latest manifest dropped the index"
            );
            // The dropped index is gone from the latest version, but the
            // version the commit published still references the directory and
            // must remain queryable.
            let latest = Dataset::open(uri).await.unwrap();
            let committed_version = latest.version().version - 1;
            let committed = latest.checkout_version(committed_version).await.unwrap();
            let indexed = committed
                .scan()
                .filter("i >= 20 AND i < 40")
                .unwrap()
                .use_scalar_index(true)
                .try_into_batch()
                .await
                .unwrap();
            let plain = committed
                .scan()
                .filter("i >= 20 AND i < 40")
                .unwrap()
                .use_scalar_index(false)
                .try_into_batch()
                .await
                .unwrap();
            assert_eq!(indexed, plain);
            assert!(indexed.num_rows() > 0);
        }
    }
}

#[tokio::test]
async fn test_rewrite_verification_on_recreated_branch_keeps_publication_unknown() {
    let dir = TempStrDir::default();
    let mut root = reclaim_fixture(dir.as_str(), Arc::new(ConditionalPutCommitHandler)).await;
    let mut original = root
        .create_branch("dev", root.version_id(), None)
        .await
        .unwrap();
    original.table_state.commit_handler = Arc::new(LandThenFail {
        uri: dir.as_str().to_owned(),
        action: AfterRewrite::ReplaceBranchOnVerification,
        verifying: Default::default(),
    });

    let failure = commit_with_injected_rewrite_failure(&mut original).await;
    assert!(
        matches!(failure.source, Error::RefNotFound { .. }),
        "{failure}"
    );
    assert_eq!(failure.rewrite, CompactionPhaseOutcome::Unknown);
    assert_eq!(failure.repack, CompactionPhaseOutcome::NotPublished);
    let replacement = root.checkout_branch("dev").await.unwrap();
    assert!(replacement.version_id() > root.version_id());
    assert_eq!(
        replacement.count_rows(None).await.unwrap() as u64,
        200 + replacement.version_id() - root.version_id()
    );
}

#[tokio::test]
async fn test_rewrite_manifest_landing_after_verification_keeps_index_dir() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let handler = Arc::new(AmbiguousCommitHandler::default());
    let mut dataset = reclaim_fixture(uri, handler.clone()).await;
    let before = index_dir_names(&dataset).await;
    let resolve_calls_before = handler.resolve_calls();
    let options = reclaim_options().transaction_properties(HashMap::from([(
        "padding".to_owned(),
        "x".repeat(crate::io::commit::MAX_INLINE_TRANSACTION_BYTES),
    )]));
    let results = execute_compaction_plan(&dataset, &options).await;
    handler.fail_next_external(AmbiguousFailure::LandAfterError);
    let failure = commit_compaction_with_outcome(
        &mut dataset,
        results,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .unwrap_err();
    assert_eq!(failure.rewrite, CompactionPhaseOutcome::Unknown);
    let error = failure.source;
    assert!(
        error
            .to_string()
            .contains("simulated manifest write timeout")
    );
    assert!(!error.is_commit_status_unknown());
    assert!(handler.resolve_calls() > resolve_calls_before);
    let before_landing = Dataset::open(uri).await.unwrap();
    let location = handler.land_delayed_write().await;
    assert_eq!(location.version, before_landing.version().version + 1);

    let latest = Dataset::open(uri).await.unwrap();
    assert_eq!(latest.version().version, location.version);
    assert!(latest.manifest.transaction_section.is_none());
    let transaction = latest.read_transaction().await.unwrap().unwrap();
    assert!(matches!(transaction.operation, Operation::Rewrite { .. }));
    assert_eq!(
        transaction.transaction_properties,
        options.transaction_properties
    );
    let filter = "i >= 20 AND i < 40";
    let plan = latest
        .scan()
        .filter(filter)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    assert_indexed_query_matches(uri, filter).await;
    let after = index_dir_names(&latest).await;
    assert!(after.is_superset(&before));
    assert_eq!(after.len(), before.len() + 1);
}

/// Between retries the directories must survive, because the retry reuses
/// the same UUIDs. The second attempt succeeds after a non-conflicting append
/// preempted the first.
#[tokio::test]
async fn test_retry_after_concurrent_append_keeps_index_dirs() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let handler = Arc::new(RaceBeforeRewrite::default());
    let mut dataset = reclaim_fixture(uri, handler.clone()).await;
    let before = index_dir_names(&dataset).await;
    assert_eq!(before.len(), 1);
    let version_before = dataset.manifest.version;

    handler.arm(&dataset, vec![Race::Append]);
    compact_files(&mut dataset, reclaim_options(), None)
        .await
        .expect("the second attempt must commit");

    assert!(dataset.manifest.version >= version_before + 2);
    let after = index_dir_names(&dataset).await;
    assert!(
        after.is_superset(&before) && after.len() == before.len() + 1,
        "the committed recipe's index directory must exist"
    );
    assert_indexed_query_matches(uri, "i >= 20 AND i < 40").await;
}

/// Gives the table a tagged history whose details exceed the inline limit, so
/// the installed entry already lives in its own `_indices/{uuid}` directory
/// and every entry assembled on a rebase spills to a fresh one.
async fn install_external_tagged_history(dataset: &mut Dataset) {
    use crate::utils::test::{inline_padding_capacity, padding_reuse_versions};
    use lance_index::frag_reuse::{FragReuseIndexDetails, FragReuseVersion};
    use lance_table::format::pb::fragment_reuse_index_details::InlineContent;
    use lance_table::system_index::frag_reuse::history::HistoryFormat;
    use lance_table_runtime::frag_reuse::{
        FRAG_REUSE_INLINE_DETAILS_LIMIT, build_frag_reuse_entry,
    };
    use prost::Message;

    // One version holding every group: a tagged history rejects repeated
    // history stamps. The count clears the limit on the wrapped content, not
    // on the per-version form `inline_padding_capacity` measures.
    let groups = padding_reuse_versions(inline_padding_capacity() as u64 + 1_000)
        .into_iter()
        .flat_map(|version| version.groups)
        .collect();
    let details = FragReuseIndexDetails {
        versions: vec![FragReuseVersion {
            dataset_version: 1,
            groups,
        }],
    };
    let content = InlineContent::from(&details).encode_to_vec();
    assert!(content.len() > FRAG_REUSE_INLINE_DETAILS_LIMIT);
    let tagged = build_frag_reuse_entry(
        &dataset.table_view().to_table(),
        HistoryFormat::Tagged,
        &content,
        details.new_frag_bitmap(),
    )
    .await
    .unwrap();
    assert!(stores_reuse_details_externally(&tagged));

    let mut indices = load_all_indices(dataset).await.unwrap().as_ref().clone();
    indices.push(tagged);
    let manifest = Arc::make_mut(&mut dataset.manifest);
    *manifest.reader_feature_word_mut() |=
        lance_table::feature_flags::Feature::FragmentReuseIndex.test_mask();
    *manifest.writer_feature_word_mut() |=
        lance_table::feature_flags::Feature::FragmentReuseIndex.test_mask();
    crate::index::frag_reuse_reader::tests::persist_fixture(dataset, indices).await;
}

/// A tagged deferred compaction whose first attempt loses to a non-conflicting
/// append: the rebase assembles an entry whose details spill to a new
/// directory. A concurrent Delete takes the retry's target version. Only the
/// rebased directory should be reclaimed.
#[tokio::test]
async fn test_tagged_rebase_details_dir_reclaimed_after_verified_loss() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let handler = Arc::new(RaceBeforeRewrite::default());
    let mut dataset = reclaim_fixture(uri, handler.clone()).await;
    install_external_tagged_history(&mut dataset).await;
    let before = index_dir_names(&dataset).await;
    let before_details = reuse_details_dirs(uri);
    assert_eq!(before_details.len(), 1);

    handler.arm(&dataset, vec![Race::Append, Race::DeleteThenError]);
    let error = compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 1000,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .expect_err("the retry's injected commit failure must surface");
    assert!(
        error
            .to_string()
            .contains("injected rewrite commit failure"),
        "unexpected error: {error}"
    );
    assert!(
        handler.races.lock().unwrap().is_empty(),
        "the append must preempt the first attempt and the second must fail"
    );

    assert_eq!(
        index_dir_names(&dataset).await,
        before,
        "the directory the rebase spilled must be reclaimed, and the installed \
         history's directory must survive"
    );
    assert_eq!(
        reuse_details_dirs(uri),
        before_details,
        "only the installed history may keep its details file"
    );
}

#[tokio::test]
async fn test_v0_rebase_reclaims_restamped_details_dir() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let handler = Arc::new(RaceBeforeRewrite::default());
    let mut dataset = reclaim_fixture(uri, handler.clone()).await;
    let history = commit_padding_reuse_history(&mut dataset, inline_padding_capacity() + 1).await;
    assert_eq!(history.index_version, 0);
    assert!(stores_reuse_details_externally(&history));
    let before = reuse_details_dirs(uri);
    assert_eq!(before, HashSet::from([history.uuid.to_string()]));

    handler.arm(&dataset, vec![Race::Append, Race::Delete]);
    let error = compact_files(
        &mut dataset,
        CompactionOptions {
            defer_index_remap: true,
            ..reclaim_options()
        },
        None,
    )
    .await
    .expect_err("the Delete must preempt the rebased rewrite");
    assert!(
        error
            .to_string()
            .contains("preempted by concurrent transaction Delete"),
        "unexpected error: {error}"
    );
    assert!(handler.races.lock().unwrap().is_empty());
    assert_eq!(reuse_details_dirs(uri), before, "restamped details leaked");
}

#[tokio::test]
async fn test_foreign_rewrite_retry_preserves_dirs_after_absent_conflict() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let handler = Arc::new(RaceBeforeRewrite::default());
    let mut dataset = reclaim_fixture(uri, handler.clone()).await;
    let before = index_dir_names(&dataset).await;
    let files_before = list_data_files(uri);

    handler.arm(&dataset, vec![Race::ConflictWithoutWrite, Race::Delete]);
    let error = compact_files(&mut dataset, reclaim_options(), None)
        .await
        .expect_err("the Delete must preempt the retry");
    assert!(
        error
            .to_string()
            .contains("preempted by concurrent transaction Delete"),
        "{error}"
    );
    assert!(handler.races.lock().unwrap().is_empty());
    let after = index_dir_names(&dataset).await;
    assert!(
        after.is_superset(&before) && after.len() == before.len() + 1,
        "the unresolved first attempt must keep its index directory"
    );
    assert!(
        list_data_files(uri).len() > files_before.len(),
        "the unresolved first attempt must keep its data files"
    );
}
