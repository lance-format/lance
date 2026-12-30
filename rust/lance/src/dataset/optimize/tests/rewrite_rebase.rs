// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compaction commits racing row deletions and updates.

use super::*;
use crate::index::frag_reuse_reader::tests::persist_fixture;
use lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
use lance_table::system_index::frag_reuse::history::HistoryFormat;

async fn assert_visible_rows(dataset: &Dataset, expected: impl IntoIterator<Item = i32>) {
    let mut expected: Vec<_> = expected.into_iter().collect();
    expected.sort_unstable();
    assert_eq!(dataset.count_rows(None).await.unwrap(), expected.len());
    assert_eq!(values_matching(dataset, "i", "true", false).await, expected);
    dataset.validate().await.unwrap();
}

#[rstest]
#[case::delete(false)]
#[case::rewrite_rows(true)]
#[tokio::test]
async fn distributed_rewrite_preserves_concurrent_row_changes(
    #[case] is_update: bool,
    #[values(false, true)] enable_stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let mut writer = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_dataset_with_params(
            dir.as_str(),
            FragmentCount::from(4),
            FragmentRowCount::from(10),
            Some(WriteParams {
                max_rows_per_file: 10,
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    let options = CompactionOptions::default();
    let result = plan_one_task(&writer, &options).await;
    assert_eq!(result.original_fragments.len(), 4);
    assert_eq!(result.new_fragments.len(), 1);
    assert!(result.row_addrs.is_none());
    let output = result.new_fragments[0].files[0].path.clone();

    let predicate = "i IN (3, 12, 29, 30)";
    if is_update {
        let updated = UpdateBuilder::new(Arc::new(writer))
            .update_where(predicate)
            .unwrap()
            .set("i", "i + 1000")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(updated.rows_updated, 4);
    } else {
        writer.delete(predicate).await.unwrap();
    }

    // The coordinator opens the post-change snapshot, but publishes the
    // worker's original output without rereading or rewriting its data.
    let mut committer = Dataset::open(&dir).await.unwrap();
    assert!(committer.manifest.version > result.read_version);
    commit_one(&mut committer, result, &options).await.unwrap();
    let latest = Dataset::open(&dir).await.unwrap();
    assert_eq!(latest.fragments().len(), if is_update { 2 } else { 1 });
    let rewritten = latest
        .manifest
        .fragments
        .iter()
        .find(|fragment| fragment.files[0].path == output)
        .unwrap();
    assert_eq!(rewritten.physical_rows, Some(40));
    assert_eq!(rewritten.num_rows(), Some(36));

    // The original values coincide with the stable IDs. Updates move the
    // same IDs into the writer's new fragment with different values.
    let mut expected = (0..40).map(Some).collect::<Vec<_>>();
    for id in [3, 12, 29, 30] {
        expected[id] = is_update.then_some(id as i32 + 1000);
    }
    assert_visible_rows(&latest, expected.iter().flatten().copied()).await;
    if enable_stable_row_ids {
        let index = get_row_id_index(&latest).await.unwrap().unwrap();
        let rows = rows_by_addr(&latest).await;
        for (id, value) in expected.into_iter().enumerate() {
            let id = id as u64;
            let address = index.get(id).unwrap();
            if let Some(value) = value {
                assert_eq!(rows.get(&u64::from(address.unwrap())), Some(&(id, value)));
            } else {
                assert_eq!(address, None, "deleted row {id} still resolves");
            }
        }
    }
}

#[rstest]
#[case::another_delete(Race::Delete("i < 70"), (70..500).collect())]
#[case::append(Race::Append, (60..500).chain([9000, 9001]).collect())]
#[tokio::test]
async fn rewrite_retries_preserve_every_delete(#[case] second: Race, #[case] expected: Vec<i32>) {
    let handler = Arc::new(RaceBeforeRewrite::default());
    // Rows 10..60 were already deleted when the worker wrote its files.
    let mut dataset = racing_dataset("memory://", handler.clone()).await;
    handler.arm(&dataset, vec![Race::Delete("i < 10"), second]);
    let metrics = compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert!(handler.races.lock().unwrap().is_empty());
    assert_eq!(metrics.fragments_removed, 5);
    assert_eq!(metrics.fragments_added, 1);
    assert_visible_rows(&dataset, expected).await;
}

#[rstest]
#[case::plain(false)]
#[case::stable_v0(true)]
#[tokio::test]
async fn partial_source_delete_empties_one_rewrite_destination(#[case] stable_v0: bool) {
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_dataset_with_params(
            "memory://",
            FragmentCount::from(1),
            FragmentRowCount::from(30),
            Some(WriteParams {
                max_rows_per_file: 30,
                enable_stable_row_ids: stable_v0,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    dataset.delete("i < 6").await.unwrap();
    let options = CompactionOptions {
        target_rows_per_fragment: 8,
        defer_index_remap: stable_v0,
        ..Default::default()
    };
    let result = plan_one_task(&dataset, &options).await;
    assert_eq!(
        result
            .new_fragments
            .iter()
            .map(|fragment| fragment.physical_rows)
            .collect::<Vec<_>>(),
        vec![Some(8); 3]
    );

    // The middle output holds exactly 14..22, but the source still has rows.
    dataset.delete("i >= 14 AND i < 22").await.unwrap();
    assert_eq!(dataset.fragments().len(), 1);
    commit_one(&mut dataset, result, &options).await.unwrap();
    assert_eq!(dataset.fragments().len(), 2);
    if stable_v0 {
        let entry = stored_index(&dataset, FRAG_REUSE_INDEX_NAME).await;
        let details = load_frag_reuse_index_details(&dataset, &entry)
            .await
            .unwrap();
        assert_eq!(details.versions.len(), 1);
    }
    assert_visible_rows(&dataset, (6..14).chain(22..30)).await;
}

#[rstest]
#[case::eager(None)]
#[case::v0(Some(HistoryFormat::Legacy))]
#[case::stable_v0(Some(HistoryFormat::LegacyStableRowIds))]
#[case::tagged(Some(HistoryFormat::Tagged))]
#[tokio::test]
async fn indexed_partial_source_delete_empties_one_rewrite_destination(
    #[case] history: Option<HistoryFormat>,
) {
    let stable_row_ids = history == Some(HistoryFormat::LegacyStableRowIds);
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_dataset_with_params(
            "memory://",
            FragmentCount::from(1),
            FragmentRowCount::from(30),
            Some(WriteParams {
                max_rows_per_file: 30,
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    dataset
        .create_index_builder(
            &["i"],
            IndexType::Scalar,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
        )
        .name("i_idx".into())
        .await
        .unwrap();
    if history == Some(HistoryFormat::Tagged) {
        let indices = load_all_indices(&dataset).await.unwrap().as_ref().clone();
        let manifest = Arc::make_mut(&mut dataset.manifest);
        manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        persist_fixture(&mut dataset, indices).await;
    }
    dataset.delete("i < 6").await.unwrap();
    let options = CompactionOptions {
        target_rows_per_fragment: 8,
        defer_index_remap: history.is_some(),
        ..Default::default()
    };
    let result = plan_one_task(&dataset, &options).await;
    assert_eq!(result.new_fragments.len(), 3);

    // Empties the entire middle destination (rows 14..22) while keeping the source alive.
    dataset.delete("i >= 14 AND i < 22").await.unwrap();
    commit_one(&mut dataset, result, &options).await.unwrap();
    assert_eq!(dataset.fragments().len(), 2);
    assert_visible_rows(&dataset, (6..14).chain(22..30)).await;
    for filter in ["i < 15", "i >= 14 AND i < 22", "i >= 20"] {
        assert_eq!(
            values_matching(&dataset, "i", filter, true).await,
            values_matching(&dataset, "i", filter, false).await,
            "{filter}"
        );
        assert_index_is_used(&dataset, filter, "i_idx").await;
    }
}

#[tokio::test]
async fn mixed_address_capture_supports_non_ascending_sources() {
    let mut dataset = indexed_dataset("memory://", BuiltinIndexType::BTree, false).await;
    let options = CompactionOptions {
        target_rows_per_fragment: 20,
        defer_index_remap: false,
        ..Default::default()
    };
    let fragments = dataset.fragments();
    // Fragments 3 and 1 have no scan-time deletions, so binary copy rewrites
    // them in non-ascending source order [3, 1].
    let reordered_task = CompactionTask {
        read_version: dataset.manifest.version,
        task: TaskData::rewrite_fragments(vec![fragments[3].clone(), fragments[1].clone()]),
        options: CompactionOptions {
            compaction_mode: Some(CompactionMode::ForceBinaryCopy),
            ..options.clone()
        },
    };
    let ordered_task = CompactionTask {
        read_version: dataset.manifest.version,
        task: TaskData::rewrite_fragments(vec![fragments[0].clone(), fragments[2].clone()]),
        options: options.clone(),
    };
    let mut reordered = reordered_task.execute(&dataset).await.unwrap();
    let ordered = ordered_task.execute(&dataset).await.unwrap();
    // Drop captured addresses on the non-ascending task to exercise metadata recovery.
    reordered.row_addrs = None;
    assert!(ordered.row_addrs.is_some());

    dataset.delete("i IN (5, 12, 35)").await.unwrap();
    commit_compaction(
        &mut dataset,
        vec![reordered, ordered],
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .unwrap();

    assert_visible_rows(
        &dataset,
        (0..60).filter(|i| ![3, 5, 12, 24, 35, 45].contains(i)),
    )
    .await;
    assert_index_answers_like_a_scan(&dataset).await;
}

#[tokio::test]
async fn mixed_address_capture_reserves_and_remaps_every_output() {
    let mut dataset = indexed_dataset("memory://", BuiltinIndexType::BTree, false).await;
    let options = eager_compaction_excluding(&[]);
    let mut results = execute_compaction_plan(&dataset, &options).await;
    assert!(results.len() > 1);
    assert!(results.iter().all(|result| result.row_addrs.is_some()));
    // Simulate a distributed worker returning only its scan-time fragment metadata.
    results[0].row_addrs = None;
    dataset.delete("i IN (5, 41)").await.unwrap();
    commit_compaction(
        &mut dataset,
        results,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .unwrap();

    assert_visible_rows(
        &dataset,
        (0..60).filter(|i| ![3, 5, 24, 41, 45].contains(i)),
    )
    .await;
    let live_fragments: RoaringBitmap = dataset.fragments().iter().map(|f| f.id as u32).collect();
    assert!(live_fragments.len() > 1);
    assert_eq!(
        stored_index(&dataset, "i_idx").await.fragment_bitmap,
        Some(live_fragments)
    );
    assert_index_answers_like_a_scan(&dataset).await;
}

#[tokio::test]
async fn rewrite_many_small_fragments_across_concurrent_deletes() {
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(32), FragmentRowCount::from(8))
        .await
        .unwrap();
    dataset.delete("i % 8 = 2").await.unwrap();
    let options = CompactionOptions {
        target_rows_per_fragment: 56,
        ..Default::default()
    };
    let results = execute_compaction_plan(&dataset, &options).await;
    assert!(results.len() > 1);
    dataset.delete("i % 8 = 3").await.unwrap();
    dataset.delete("i % 8 = 6").await.unwrap();
    let metrics = commit_compaction(
        &mut dataset,
        results,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .unwrap();
    assert_eq!(metrics.fragments_removed, 32);
    assert_visible_rows(&dataset, (0..256).filter(|i| !matches!(i % 8, 2 | 3 | 6))).await;
}
