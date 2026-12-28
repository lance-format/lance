// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Column repacking through `compact_files`.

use super::*;
use crate::dataset::transaction::UpdateMode;
use crate::dataset::{
    MergeInsertBuilder, MergeInsertWriteMode, NewColumnTransform, WhenMatched, WhenNotMatched,
};
use crate::utils::test::rerun_in_child_process;
use arrow_array::StringArray;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_table::format::overlay::TOMBSTONE_FIELD_ID;

fn abc_batch(start: i32, rows: i32) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, true),
        Field::new("c", DataType::Utf8, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from_iter_values(start..start + rows)),
            Arc::new(Int32Array::from_iter_values(
                (start..start + rows).map(|v| v * 10),
            )),
            Arc::new(StringArray::from_iter_values(
                (start..start + rows).map(|v| format!("row-{v}")),
            )),
        ],
    )
    .unwrap()
}

/// Two fragments of four rows, each `a, b, c` in one file.
async fn write(uri: &str, version: LanceFileVersion) -> Dataset {
    let data = abc_batch(0, 8);
    let reader = RecordBatchIterator::new([Ok(data.clone())], data.schema());
    Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: 4,
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

/// `write`, then two backfills: every fragment holds its columns in three
/// files, `[a, b, c]`, `[d]` and `[e]`.
async fn write_backfilled() -> Dataset {
    let mut dataset = write("memory://", LanceFileVersion::V2_0).await;
    backfill(&mut dataset).await;
    dataset
}

/// Add `d` and `e`, each in a new file of every fragment.
async fn backfill(dataset: &mut Dataset) {
    for (name, expr) in [("d", "a + 1"), ("e", "a + 2")] {
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![(name.into(), expr.into())]),
                None,
                None,
            )
            .await
            .unwrap();
    }
}

fn repack_options(max_files: Option<usize>) -> CompactionOptions {
    CompactionOptions {
        max_data_files_per_fragment: max_files,
        scope: CompactionScope::RepackColumns,
        ..Default::default()
    }
}

async fn reclaim_tasks(dataset: &Dataset, ratio: f64) -> usize {
    let planner = DefaultCompactionPlanner::new_with_reclaim_dead_columns(CompactionOptions {
        min_dead_bytes_ratio: Some(ratio),
        ..repack_options(None)
    })
    .unwrap();
    planner.plan(dataset).await.unwrap().num_tasks()
}

fn layout(dataset: &Dataset) -> Vec<Vec<Vec<i32>>> {
    dataset
        .get_fragments()
        .iter()
        .map(|fragment| {
            fragment
                .metadata()
                .files
                .iter()
                .map(|file| file.fields.to_vec())
                .collect()
        })
        .collect()
}

fn live_file_counts(dataset: &Dataset) -> Vec<usize> {
    dataset
        .column_layout_stats()
        .iter()
        .map(|stats| stats.live_file_count)
        .collect()
}

#[tokio::test]
async fn repack_collapses_backfilled_files() {
    let mut dataset = write_backfilled().await;
    let before = dataset.scan().try_into_batch().await.unwrap();
    let version = dataset.manifest.version;
    assert_eq!(live_file_counts(&dataset), vec![3, 3]);

    let metrics = compact_files(&mut dataset, repack_options(Some(1)), None)
        .await
        .unwrap();

    assert_eq!(dataset.manifest.version, version + 1, "one commit");
    assert_eq!(layout(&dataset), vec![vec![vec![0, 1, 2, 3, 4]]; 2]);
    assert_eq!(metrics.files_added, 2);
    assert_eq!(metrics.files_removed, 6);
    assert_eq!(metrics.fragments_added, 0);
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), before);
    dataset.validate().await.unwrap();

    // Nothing is left to do, so nothing is committed.
    compact_files(&mut dataset, repack_options(Some(1)), None)
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, version + 1);
}

/// Above the limit, the columns of the biggest file stay where they are and
/// only the others are rewritten.
#[tokio::test]
async fn repack_keeps_the_biggest_file() {
    let mut dataset = write_backfilled().await;
    let before = dataset.scan().try_into_batch().await.unwrap();

    compact_files(&mut dataset, repack_options(Some(2)), None)
        .await
        .unwrap();

    for files in layout(&dataset) {
        assert_eq!(files.len(), 2, "{files:?}");
        assert_eq!(files[0], vec![0, 1, 2], "the base file is untouched");
        assert_eq!(files[1], vec![3, 4]);
    }
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), before);
    dataset.validate().await.unwrap();
}

/// Deleted rows stay deleted, and the new files hold the values every
/// physical row, deleted or not, had before.
#[tokio::test]
async fn repack_keeps_deletions() {
    let mut dataset = write_backfilled().await;
    dataset.delete("a = 1 OR a = 6").await.unwrap();
    let before = dataset.scan().try_into_batch().await.unwrap();
    let stored = async |dataset: &Dataset| {
        let mut scanner = dataset.scan();
        scanner.with_row_id().include_deleted_rows();
        scanner.try_into_batch().await
    };
    let stored_before = stored(&dataset).await.unwrap();
    assert_eq!(stored_before.num_rows(), 8);

    let options = CompactionOptions {
        // Neither small nor deleted enough to be rewritten.
        target_rows_per_fragment: 4,
        materialize_deletions_threshold: 0.5,
        max_data_files_per_fragment: Some(1),
        ..Default::default()
    };
    compact_files(&mut dataset, options, None).await.unwrap();

    assert_eq!(live_file_counts(&dataset), vec![1, 1]);
    assert!(
        dataset
            .get_fragments()
            .iter()
            .all(|fragment| fragment.metadata().deletion_file.is_some())
    );
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), before);
    assert_eq!(stored(&dataset).await.unwrap(), stored_before);
    dataset.validate().await.unwrap();
}

#[tokio::test]
async fn repack_keeps_scalar_index() {
    let mut dataset = write_backfilled().await;
    dataset
        .create_index(
            &["d"],
            IndexType::BTree,
            Some("d_idx".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let before = dataset.load_indices().await.unwrap()[0].clone();

    compact_files(&mut dataset, repack_options(Some(1)), None)
        .await
        .unwrap();

    let after = dataset.load_indices().await.unwrap()[0].clone();
    assert_eq!(after.uuid, before.uuid, "the index is not rebuilt");
    assert_eq!(after.fragment_bitmap, before.fragment_bitmap);
    let mut scanner = dataset.scan();
    scanner.filter("d = 6").unwrap();
    let plan = scanner.explain_plan(true).await.unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    let filtered = dataset
        .scan()
        .filter("d = 6")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(filtered.num_rows(), 1);
    dataset.validate().await.unwrap();
}

/// What happens to `d` on fragment 0 before the repack, behind a CreateIndex
/// built at the version `write_backfilled` leaves.
#[derive(Debug)]
enum BeforeTheRepack {
    Nothing,
    /// An in-place update that stays visible to the CreateIndex rebase.
    VisibleUpdate,
    /// An in-place update whose version is then cleaned up.
    CleanedUpUpdate,
    /// A `Merge` that points `d` at a new file holding a new value.
    InPlaceMerge,
}

/// An index built before a repack and committed after it keeps its coverage
/// of the repacked fragments, since the repack only moved the values the
/// index read. An in-place update of those values before the repack withdraws
/// the coverage of its fragment. One whose version was cleaned up, or any
/// `Merge` in between, withdraws the coverage of every repacked fragment.
#[rstest]
#[case::nothing(BeforeTheRepack::Nothing, vec![0, 1], "d = 6")]
#[case::visible_update(BeforeTheRepack::VisibleUpdate, vec![1], "d = 100")]
#[case::cleaned_up_update(BeforeTheRepack::CleanedUpUpdate, vec![], "d = 100")]
#[case::in_place_merge(BeforeTheRepack::InPlaceMerge, vec![], "d = 100")]
#[tokio::test]
async fn index_built_across_a_repack(
    #[case] before: BeforeTheRepack,
    #[case] coverage: Vec<u32>,
    #[case] filter: &str,
) {
    use crate::dataset::cleanup::CleanupPolicyBuilder;
    use crate::dataset::write::CommitBuilder;

    let stale = write_backfilled().await;
    let index = CreateIndexBuilder::new(
        &mut stale.clone(),
        &["d"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .execute_uncommitted()
    .await
    .unwrap();
    let create_index = Transaction::new(
        stale.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![index],
            removed_indices: vec![],
        },
        None,
    );

    let mut latest = stale.clone();
    match before {
        BeforeTheRepack::Nothing => {}
        BeforeTheRepack::VisibleUpdate | BeforeTheRepack::CleanedUpUpdate => {
            write_new_value_of_d(&mut latest, NewValueOfD::InPlaceUpdate).await;
        }
        BeforeTheRepack::InPlaceMerge => {
            // Fragment 0 holds a = 0..4, so d = a + 1 = [1, 2, 3, 4].
            let schema = latest.schema().project(&["d"]).unwrap();
            let batch = RecordBatch::try_new(
                Arc::new(Schema::from(&schema)),
                vec![Arc::new(Int32Array::from(vec![1, 2, 100, 4]))],
            )
            .unwrap();
            let crate::dataset::transaction::DataReplacementGroup(_, new_file) = latest
                .get_fragment(0)
                .unwrap()
                .write_columns(futures::stream::iter([Ok(batch)]), &schema)
                .await
                .unwrap();
            let mut fragments = latest.fragments().as_ref().clone();
            let file = fragments[0]
                .files
                .iter_mut()
                .find(|file| file.fields == new_file.fields)
                .unwrap();
            *file = new_file;
            latest = CommitBuilder::new(Arc::new(latest.clone()))
                .execute(Transaction::new(
                    latest.manifest.version,
                    Operation::Merge {
                        fragments,
                        schema: latest.schema().clone(),
                        preserves_nullability: true,
                    },
                    None,
                ))
                .await
                .unwrap();
        }
    }
    let changed = latest.manifest.version;
    compact_files(&mut latest, repack_options(Some(1)), None)
        .await
        .unwrap();
    if matches!(before, BeforeTheRepack::CleanedUpUpdate) {
        latest
            .cleanup(
                CleanupPolicyBuilder::default()
                    .versions(vec![stale.manifest.version, changed])
                    .unwrap()
                    .build(),
            )
            .execute()
            .await
            .unwrap();
    }

    let dataset = CommitBuilder::new(Arc::new(stale))
        .execute(create_index)
        .await
        .unwrap();
    let index = dataset.load_indices().await.unwrap()[0].clone();
    assert_eq!(
        index.fragment_bitmap.unwrap(),
        RoaringBitmap::from_iter(coverage)
    );
    assert_eq!(dataset.count_rows(Some(filter.into())).await.unwrap(), 1);
}

/// `drop_columns` leaves a dropped column's id in its file. A repack that
/// moves the other columns out drops that file, as `drop_columns` would.
#[tokio::test]
async fn repack_drops_file_left_with_only_dropped_columns() {
    let mut dataset = write_backfilled().await;
    dataset.drop_columns(&["c"]).await.unwrap();
    let before = dataset.scan().try_into_batch().await.unwrap();

    compact_files(&mut dataset, repack_options(Some(1)), None)
        .await
        .unwrap();

    assert_eq!(layout(&dataset), vec![vec![vec![0, 1, 3, 4]]; 2]);
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), before);
    dataset.validate().await.unwrap();
}

#[tokio::test]
async fn reclaim_removes_mixed_files_without_changing_rows_or_indices() {
    let first = abc_batch(0, 4);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(first.clone())], first.schema()),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.drop_columns(&["c"]).await.unwrap();
    let second = abc_batch(4, 4).project(&[0, 1]).unwrap();
    dataset
        .append(
            RecordBatchIterator::new([Ok(second.clone())], second.schema()),
            None,
        )
        .await
        .unwrap();
    backfill(&mut dataset).await;
    let update = record_batch!(("a", Int32, [6]), ("b", Int32, [100])).unwrap();
    rewrite_columns(&mut dataset, update).await;
    assert!(matches!(
        dataset.read_transaction().await.unwrap().unwrap().operation,
        Operation::Update {
            update_mode: Some(UpdateMode::RewriteColumns),
            ..
        }
    ));
    dataset = commit_overlay(
        dataset,
        0,
        &[1],
        OverlayCoverage::dense(bitmap([0, 2])),
        vec![i32_array([Some(101), Some(102)])],
    )
    .await;
    dataset.delete("a = 1").await.unwrap();
    dataset
        .create_index(
            &["a"],
            IndexType::BTree,
            Some("a_idx".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let before_index = dataset.load_indices().await.unwrap()[0].clone();
    let before = dataset.manifest.fragments.clone();
    assert_eq!(&*before[0].files[0].fields, &[0, 1, 2]);
    assert_eq!(&*before[1].files[0].fields, &[0, TOMBSTONE_FIELD_ID]);
    assert!(!before[0].overlays.is_empty());
    assert!(before[0].deletion_file.is_some());
    assert!(before[1].last_updated_at_version_meta.is_some());
    let scan = async |dataset: &Dataset| {
        dataset
            .scan()
            .with_row_id()
            .with_row_address()
            .try_into_batch()
            .await
            .unwrap()
    };
    let before_rows = scan(&dataset).await;
    let normal_plan = plan_compaction(
        &dataset,
        &CompactionOptions {
            target_rows_per_fragment: 4,
            materialize_deletions: false,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(normal_plan.num_tasks(), 0);

    let planner =
        DefaultCompactionPlanner::new_with_reclaim_dead_columns(repack_options(None)).unwrap();
    let plan = planner.plan(&dataset).await.unwrap();
    assert_eq!(plan.num_tasks(), 2);
    for (task, (fragment, columns)) in plan.tasks().iter().zip([(0, vec![0, 1]), (1, vec![0])]) {
        assert_eq!(task.fragments[0].id, fragment);
        assert_eq!(
            task.kind,
            CompactionTaskKind::RepackColumns {
                files: vec![columns]
            }
        );
    }
    let metrics = compact_files_with_planner(&mut dataset, None, &planner)
        .await
        .unwrap();
    assert_eq!((metrics.files_added, metrics.files_removed), (2, 2));
    assert_eq!((metrics.fragments_added, metrics.fragments_removed), (0, 0));
    for (old, new) in before.iter().zip(dataset.manifest.fragments.iter()) {
        assert!(!new.files.iter().any(|file| file.path == old.files[0].path));
        assert_eq!(&new.files[..old.files.len() - 1], &old.files[1..]);
        assert_eq!(new.files.len(), old.files.len());
        assert_eq!(
            *new,
            Fragment {
                files: new.files.clone(),
                ..old.clone()
            }
        );
    }
    assert_eq!(scan(&dataset).await, before_rows);
    let after_index = &dataset.load_indices().await.unwrap()[0];
    assert_eq!(after_index.uuid, before_index.uuid);
    assert_eq!(after_index.fragment_bitmap, before_index.fragment_bitmap);
    dataset.validate().await.unwrap();

    let version = dataset.version().version;
    assert_eq!(planner.plan(&dataset).await.unwrap().num_tasks(), 0);
    let idle = compact_files_with_planner(&mut dataset, None, &planner)
        .await
        .unwrap();
    assert_eq!((idle.files_added, idle.files_removed), (0, 0));
    assert_eq!(dataset.version().version, version);
}

/// A merge_insert column rewrite tombstones the old cells. `min_dead_bytes_ratio`
/// decides whether that file is reclaimed, and the reclaim drops the tombstoned
/// file rather than leaving it in the fragment.
#[tokio::test]
async fn reclaim_requires_the_configured_dead_byte_ratio() {
    let first = abc_batch(0, 4);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(first.clone())], first.schema()),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Match on `b` and rewrite `a`, leaving `b` and `c` live in the old file.
    let update = record_batch!(
        ("b", Int32, [0, 10, 20, 30]),
        ("a", Int32, [10, 11, 12, 13])
    )
    .unwrap();
    MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["b".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute_batches(vec![update])
        .await
        .unwrap();
    dataset.checkout_latest().await.unwrap();

    let stats = dataset.column_layout_stats();
    let ratio = stats[0].dead_slot_ratio;
    assert!(
        (ratio - 0.25).abs() < 1e-9,
        "tombstoned a in the old a, b, c file plus the new a file is one of four slots, got \
         {ratio}"
    );

    assert_eq!(
        reclaim_tasks(&dataset, 0.5).await,
        0,
        "a fragment below the ratio is left alone"
    );
    assert_eq!(
        reclaim_tasks(&dataset, 0.2).await,
        1,
        "a fragment above the ratio is reclaimed"
    );

    let before = dataset.scan().try_into_batch().await.unwrap();
    let planner = DefaultCompactionPlanner::new_with_reclaim_dead_columns(CompactionOptions {
        min_dead_bytes_ratio: Some(0.2),
        ..repack_options(None)
    })
    .unwrap();
    compact_files_with_planner(&mut dataset, None, &planner)
        .await
        .unwrap();

    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), before);
    for file in &dataset.get_fragments()[0].metadata().files {
        assert!(
            file.fields.iter().all(|id| *id >= 0),
            "reclaim left a fully tombstoned file: {:?}",
            file.fields
        );
    }
    assert_eq!(
        reclaim_tasks(&dataset, 0.2).await,
        0,
        "the reclaimed file is gone, so a second plan has nothing to do"
    );
}

fn byte_width_batch(wide: bool, updated: bool) -> RecordBatch {
    let ids = Int32Array::from_iter_values(0..4);
    // The update source omits `keep`, so `RewriteColumns` leaves it live in the
    // old file instead of rewriting every column.
    let mut fields = vec![Field::new("id", DataType::Int32, false)];
    if !updated {
        fields.push(Field::new("keep", DataType::Int32, false));
    }
    if wide {
        fields.push(Field::new("v", DataType::Utf8, false));
        let schema = Arc::new(Schema::new(fields));
        let suffix = if updated { "!" } else { "" };
        let values = StringArray::from_iter_values((0..4).map(|i| format!("{i:0>4096}{suffix}")));
        if updated {
            RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(values)]).unwrap()
        } else {
            let keep = Int32Array::from_iter_values(100..104);
            RecordBatch::try_new(
                schema,
                vec![Arc::new(ids), Arc::new(keep), Arc::new(values)],
            )
            .unwrap()
        }
    } else {
        fields.push(Field::new("v", DataType::Int32, false));
        let schema = Arc::new(Schema::new(fields));
        let values = if updated {
            Int32Array::from_iter_values(10..14)
        } else {
            Int32Array::from_iter_values(0..4)
        };
        if updated {
            RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(values)]).unwrap()
        } else {
            let keep = Int32Array::from_iter_values(100..104);
            RecordBatch::try_new(
                schema,
                vec![Arc::new(ids), Arc::new(keep), Arc::new(values)],
            )
            .unwrap()
        }
    }
}

/// Rewrites `v` in place, tombstoning it in the old file, which still holds `id`.
async fn byte_width_dataset(wide: bool) -> Dataset {
    let first = byte_width_batch(wide, false);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(first.clone())], first.schema()),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let update = byte_width_batch(wide, true);
    MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute_batches(vec![update])
        .await
        .unwrap();
    dataset.checkout_latest().await.unwrap();
    dataset
}

/// The threshold compares each file's dead share in bytes, so a dead wide
/// column and a dead narrow one with the same slot ratio get different outcomes.
#[tokio::test]
async fn reclaim_threshold_measures_dead_bytes_not_slots() {
    let narrow = byte_width_dataset(false).await;
    let wide = byte_width_dataset(true).await;
    for dataset in [&narrow, &wide] {
        assert_eq!(
            dataset.column_layout_stats()[0].dead_slot_ratio,
            0.25,
            "one of four slots is tombstoned"
        );
    }

    assert_eq!(
        reclaim_tasks(&narrow, 0.6).await,
        0,
        "a dead int32 column is not worth a rewrite"
    );
    assert_eq!(
        reclaim_tasks(&wide, 0.6).await,
        1,
        "a dead 4 KiB-wide column is worth a rewrite"
    );
}

/// Blob V1 payloads are written to the data section but not to
/// `page.buffer_sizes`. Once their column is dropped they are dead bytes, so a
/// file that is almost all dead payload must clear a high threshold.
#[tokio::test]
async fn reclaim_counts_dropped_blob_payloads() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("blob", DataType::LargeBinary, false).with_metadata(HashMap::from([(
            BLOB_META_KEY.to_string(),
            "true".to_string(),
        )])),
    ]));
    let payloads: Vec<Vec<u8>> = (0..4).map(|i| vec![i as u8; 64 * 1024]).collect();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..4)),
            Arc::new(LargeBinaryArray::from_iter(
                payloads.iter().map(|payload| Some(payload.as_slice())),
            )),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.drop_columns(&["blob"]).await.unwrap();

    assert_eq!(
        reclaim_tasks(&dataset, 0.9).await,
        1,
        "payloads stored in the data file are dead once their column is dropped"
    );

    let planner = DefaultCompactionPlanner::new_with_reclaim_dead_columns(CompactionOptions {
        min_dead_bytes_ratio: Some(0.9),
        ..repack_options(None)
    })
    .unwrap();
    compact_files_with_planner(&mut dataset, None, &planner)
        .await
        .unwrap();
    assert_eq!(dataset.scan().try_into_batch().await.unwrap().num_rows(), 4);
}

#[test]
fn min_dead_bytes_ratio_is_validated_only_when_reclaiming() {
    let error = DefaultCompactionPlanner::new_with_reclaim_dead_columns(CompactionOptions {
        min_dead_bytes_ratio: Some(1.5),
        ..repack_options(None)
    })
    .unwrap_err();
    assert!(
        error.to_string().contains("min_dead_bytes_ratio"),
        "{error}"
    );

    // A table that carries the key must still run ordinary compaction, where
    // reclamation and the threshold are ignored.
    assert!(
        DefaultCompactionPlanner::new(CompactionOptions {
            min_dead_bytes_ratio: Some(1.5),
            ..Default::default()
        })
        .is_ok()
    );
}

#[test]
fn min_dead_bytes_ratio_reads_the_dataset_config() {
    let options = CompactionOptions::from_dataset_config(&std::collections::HashMap::from([(
        "lance.compaction.min_dead_bytes_ratio".to_string(),
        "0.5".to_string(),
    )]))
    .unwrap();
    assert_eq!(options.min_dead_bytes_ratio, Some(0.5));
}

/// A run that rewrites some fragments and repacks others commits the
/// rewrite first and the repacks second, and never touches one fragment both
/// ways.
#[rstest]
#[tokio::test]
async fn compaction_rewrites_and_repacks_in_one_run(#[values(false, true)] reclaim: bool) {
    let mut dataset = write_backfilled().await;
    if reclaim {
        dataset.drop_columns(&["c"]).await.unwrap();
    }
    // Fragment 0 qualifies for a rewrite, fragment 1 only for a repack.
    dataset.delete("a = 0 OR a = 1").await.unwrap();
    let before = dataset.scan().try_into_batch().await.unwrap();
    let version = dataset.manifest.version;

    let options = CompactionOptions {
        target_rows_per_fragment: 3,
        max_data_files_per_fragment: Some(1),
        ..Default::default()
    };
    let planner = if reclaim {
        DefaultCompactionPlanner::new_with_reclaim_dead_columns(options)
    } else {
        DefaultCompactionPlanner::new(options)
    }
    .unwrap();
    let plan = planner.plan(&dataset).await.unwrap();
    assert_eq!(plan.tasks.len(), 2, "{plan:?}");
    assert_eq!(plan.tasks[0].kind, CompactionTaskKind::RewriteFragments);
    assert_eq!(plan.tasks[0].fragments[0].id, 0);
    let columns = if reclaim {
        vec![0, 1]
    } else {
        vec![0, 1, 2, 3, 4]
    };
    assert_eq!(
        plan.tasks[1].kind,
        CompactionTaskKind::RepackColumns {
            files: vec![columns]
        }
    );
    assert_eq!(plan.tasks[1].fragments[0].id, 1);

    let metrics = compact_files_with_planner(&mut dataset, None, &planner)
        .await
        .unwrap();
    let last = dataset.manifest.version;
    assert!(last >= version + 2);
    for (version, operation) in [(last - 1, "Rewrite"), (last, "DataReplacement")] {
        let transaction = dataset
            .checkout_version(version)
            .await
            .unwrap()
            .read_transaction()
            .await
            .unwrap()
            .unwrap();
        assert_eq!(transaction.operation.to_string(), operation);
    }
    assert_eq!(metrics.fragments_removed, 1);
    assert_eq!(metrics.fragments_added, 1);
    assert_eq!(
        live_file_counts(&dataset),
        vec![if reclaim { 3 } else { 1 }, 1]
    );
    // The rewritten fragment gets a new id, so it now scans last; the repack
    // changes no value.
    let rewritten = dataset.checkout_version(last - 1).await.unwrap();
    let after_rewrite = rewritten.scan().try_into_batch().await.unwrap();
    assert_eq!(after_rewrite.num_rows(), before.num_rows());
    assert_eq!(
        dataset.scan().try_into_batch().await.unwrap(),
        after_rewrite
    );
    dataset.validate().await.unwrap();
}

/// The repack commits after the rewrite has moved `dataset` on, against the
/// version both were planned at. A concurrent writer can expire that version's
/// manifest before then, so the repack must not read it back from storage.
#[tokio::test]
async fn repack_commits_after_its_read_version_is_expired() {
    use crate::dataset::expire::{ExpireVersionsPolicyBuilder, expire_versions};

    let mut dataset = write_backfilled().await;
    dataset.delete("a = 0 OR a = 1").await.unwrap();
    let read_version = dataset.manifest.version;
    let options = CompactionOptions {
        target_rows_per_fragment: 3,
        max_data_files_per_fragment: Some(1),
        ..Default::default()
    };
    let results = stale_repack_results(&dataset, &options).await;
    assert_eq!(results.len(), 2);

    let mut writer = dataset.clone();
    let appended = dataset.scan().try_into_batch().await.unwrap();
    writer
        .append(
            RecordBatchIterator::new([Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    expire_versions(
        &writer,
        ExpireVersionsPolicyBuilder::default()
            .before_version(writer.manifest.version)
            .build(),
    )
    .await
    .unwrap();
    assert!(dataset.checkout_version(read_version).await.is_err());

    commit_results(&mut dataset, results).await.unwrap();
    let operation = dataset.read_transaction().await.unwrap().unwrap().operation;
    assert_eq!(operation.to_string(), "DataReplacement");
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2 * 6);
    dataset.validate().await.unwrap();
}

#[tokio::test]
async fn compaction_scope_selects_task_kinds() {
    let mut dataset = write_backfilled().await;
    dataset.delete("a = 0 OR a = 1").await.unwrap();
    let options = |scope| CompactionOptions {
        target_rows_per_fragment: 2,
        max_data_files_per_fragment: Some(1),
        scope,
        ..Default::default()
    };

    let rewrites = plan_compaction(&dataset, &options(CompactionScope::RewriteFragments))
        .await
        .unwrap();
    assert_eq!(rewrites.tasks.len(), 1);
    assert_eq!(rewrites.tasks[0].kind, CompactionTaskKind::RewriteFragments);

    let repacks = plan_compaction(&dataset, &options(CompactionScope::RepackColumns))
        .await
        .unwrap();
    assert_eq!(repacks.tasks.len(), 2, "both fragments are repacked");
    assert!(
        repacks
            .tasks
            .iter()
            .all(|task| matches!(task.kind, CompactionTaskKind::RepackColumns { .. }))
    );
}

/// Without `max_data_files_per_fragment`, nothing is repacked.
#[tokio::test]
async fn compaction_plans_no_repack_by_default() {
    let dataset = write_backfilled().await;
    // Every default but a target that leaves the 4-row fragments alone, so
    // that no rewrite claims them first.
    let plan = plan_compaction(
        &dataset,
        &CompactionOptions {
            target_rows_per_fragment: 4,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(plan.tasks.is_empty(), "{plan:?}");
}

/// A repack-only run that could plan nothing is refused instead.
#[rstest]
#[case::without_a_limit(repack_options(None), "max_data_files_per_fragment is not set")]
#[case::under_force_binary_copy(
    CompactionOptions {
        compaction_mode: Some(CompactionMode::ForceBinaryCopy),
        ..repack_options(Some(1))
    },
    "ForceBinaryCopy"
)]
#[tokio::test]
async fn repack_only_run_that_plans_nothing_is_refused(
    #[case] options: CompactionOptions,
    #[case] message: &str,
) {
    let dataset = write_backfilled().await;
    let err = plan_compaction(&dataset, &options).await.unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains(message),
        "{err}"
    );
}

/// The limit is an upper bound: a fragment already at it is left alone.
#[tokio::test]
async fn repack_is_not_planned_at_the_limit() {
    let dataset = write_backfilled().await;
    assert_eq!(live_file_counts(&dataset), vec![3, 3]);
    let plan = plan_compaction(&dataset, &repack_options(Some(3)))
        .await
        .unwrap();
    assert!(plan.tasks.is_empty(), "{plan:?}");
}

/// Repack tasks run on another machine: they are serialized, executed on
/// their own, and their results committed together.
#[tokio::test]
async fn repack_tasks_run_distributed() {
    let mut dataset = write_backfilled().await;
    let before = dataset.scan().try_into_batch().await.unwrap();
    let plan = plan_compaction(&dataset, &repack_options(Some(1)))
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 2);

    let mut results = Vec::new();
    for task in plan.compaction_tasks() {
        let task: CompactionTask =
            serde_json::from_str(&serde_json::to_string(&task).unwrap()).unwrap();
        let result = task.execute(&dataset).await.unwrap();
        let result: RewriteResult =
            serde_json::from_str(&serde_json::to_string(&result).unwrap()).unwrap();
        results.push(result);
    }
    commit_compaction(
        &mut dataset,
        results,
        Arc::new(DatasetIndexRemapperOptions::default()),
        plan.options(),
    )
    .await
    .unwrap();

    assert_eq!(live_file_counts(&dataset), vec![1, 1]);
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), before);
    dataset.validate().await.unwrap();
}

/// A task serialized before `kind` existed rewrites its fragments.
#[test]
fn task_data_without_kind_rewrites_fragments() {
    let task: TaskData = serde_json::from_str(r#"{"fragments": []}"#).unwrap();
    assert_eq!(task.kind, CompactionTaskKind::RewriteFragments);
}

/// A result serialized before `repacked_files` existed is a fragment rewrite.
#[test]
fn rewrite_result_without_repacked_files_is_a_rewrite() {
    let json = r#"{
        "metrics": {"fragments_removed": 0, "fragments_added": 0, "files_removed": 0, "files_added": 0},
        "new_fragments": [],
        "read_version": 1,
        "original_fragments": [],
        "row_addrs": null
    }"#;
    let result: RewriteResult = serde_json::from_str(json).unwrap();
    assert!(result.repacked_files.is_none());
}

/// Output properties describe new fragments, and a repack writes none.
#[rstest]
#[case::clustering_id(Some(1), HashMap::new())]
#[case::metadata(None, HashMap::from([("k".to_string(), "v".to_string())]))]
#[tokio::test]
async fn repack_task_refuses_output_properties(
    #[case] clustering_id: Option<u32>,
    #[case] metadata: HashMap<String, String>,
) {
    let dataset = write_backfilled().await;
    let fragment = dataset.manifest.fragments[0].clone();
    let task = CompactionTask {
        task: TaskData {
            output_clustering_id: clustering_id,
            output_metadata: metadata,
            ..TaskData::repack_columns(fragment, vec![vec![3, 4]])
        },
        read_version: dataset.manifest.version,
        options: repack_options(Some(1)),
    };
    let err = task.execute(&dataset).await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
}

/// A hand-built task moving a column the fragment has no data for next to
/// one it has makes no change the commit would accept, so it fails after
/// writing and deletes what it wrote.
#[tokio::test]
async fn repack_task_deletes_its_files_when_the_layout_is_refused() {
    let test_dir = TempStrDir::default();
    let mut dataset = write(&test_dir, LanceFileVersion::V2_0).await;
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("d".into(), "a + 1".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    // n = 4 has no data file.
    dataset
        .add_columns(
            NewColumnTransform::AllNulls(Arc::new(Schema::new(vec![Field::new(
                "n",
                DataType::Int32,
                true,
            )]))),
            None,
            None,
        )
        .await
        .unwrap();
    let data_files = || {
        std::fs::read_dir(format!("{test_dir}/data"))
            .unwrap()
            .count()
    };
    let before = data_files();

    let task = CompactionTask {
        task: TaskData::repack_columns(dataset.manifest.fragments[0].clone(), vec![vec![3, 4]]),
        read_version: dataset.manifest.version,
        options: repack_options(Some(1)),
    };
    let err = task.execute(&dataset).await.unwrap_err();
    assert!(err.to_string().contains("no changes were made"), "{err}");
    assert_eq!(data_files(), before);
}

/// A repack the caller ran in-process and lost to a concurrent writer wrote
/// files nothing can reference, so they are deleted instead of left for GC.
#[tokio::test]
async fn in_process_repack_reclaims_its_files_when_preempted() {
    let test_dir = TempStrDir::default();
    let mut dataset = write(&test_dir, LanceFileVersion::V2_0).await;
    backfill(&mut dataset).await;
    let plan = plan_compaction(&dataset, &repack_options(Some(1)))
        .await
        .unwrap();
    write_new_value_of_d(&mut dataset, NewValueOfD::InPlaceUpdate).await;
    let data_files = || {
        std::fs::read_dir(format!("{test_dir}/data"))
            .unwrap()
            .count()
    };
    let before = data_files();

    let err = compact_files_with_planner(&mut dataset, None, &SavedCompactionPlan(plan))
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::RetryableCommitConflict { .. }),
        "{err}"
    );
    assert_eq!(data_files(), before);
}

/// The two commits of one run are judged separately: when the repack is lost
/// after the rewrite landed, the repack's files go and the rewrite's stay.
#[tokio::test]
async fn in_process_run_keeps_the_landed_rewrite_when_its_repack_is_lost() {
    use crate::dataset::builder::DatasetBuilder;
    use crate::utils::test::FailingProxyStore;
    use lance_io::storage::StorageParams;

    let test_dir = TempStrDir::default();
    let test_uri = test_dir.as_str();
    let path_prefix = if test_uri.starts_with('/') { "" } else { "/" };
    let routed_uri = format!("file-object-store://{path_prefix}{test_uri}");
    let mut dataset = write(&routed_uri, LanceFileVersion::V2_0).await;
    backfill(&mut dataset).await;
    // Fragment 0 qualifies for a rewrite, fragment 1 only for a repack.
    dataset.delete("a = 0 OR a = 1").await.unwrap();
    let version = dataset.manifest.version;
    let replaced_files: HashSet<String> = dataset.manifest.fragments[0]
        .files
        .iter()
        .map(|file| file.path.clone())
        .collect();

    let failing = Arc::new(FailingProxyStore::new());
    // The fragment reservation and the rewrite commit first; the repack's
    // transaction write fails.
    failing.fail_after_n("put", "_transactions", 2, "injected commit failure");
    failing.fail_after_n(
        "put_multipart",
        "_transactions",
        2,
        "injected commit failure",
    );
    let mut dataset = DatasetBuilder::from_uri(&routed_uri)
        .with_read_params(crate::dataset::ReadParams {
            store_params: Some(StorageParams {
                backend_wrappers: vec![failing],
                ..Default::default()
            }),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let options = CompactionOptions {
        target_rows_per_fragment: 3,
        max_data_files_per_fragment: Some(1),
        ..Default::default()
    };
    compact_files(&mut dataset, options, None)
        .await
        .expect_err("the repack commit must fail");

    let latest = Dataset::open(test_uri).await.unwrap();
    assert_eq!(
        latest.manifest.version,
        version + 2,
        "only the reservation and the rewrite land"
    );
    let referenced: HashSet<String> = latest
        .manifest
        .fragments
        .iter()
        .flat_map(|fragment| fragment.files.iter().map(|file| file.path.clone()))
        .collect();
    let stored: HashSet<String> = std::fs::read_dir(format!("{test_dir}/data"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    assert!(
        referenced.is_subset(&stored),
        "the landed rewrite keeps its files"
    );
    // Only the files the rewrite replaced stay unreferenced; the repack's
    // files were deleted.
    let unreferenced: HashSet<String> = stored.difference(&referenced).cloned().collect();
    assert_eq!(unreferenced, replaced_files);
    latest.validate().await.unwrap();
}

/// Run a repack of every fragment to the point of commit.
async fn stale_repack_results(
    dataset: &Dataset,
    options: &CompactionOptions,
) -> Vec<RewriteResult> {
    let plan = plan_compaction(dataset, options).await.unwrap();
    let mut results = Vec::new();
    for task in plan.compaction_tasks() {
        results.push(task.execute(dataset).await.unwrap());
    }
    results
}

async fn commit_results(
    dataset: &mut Dataset,
    results: Vec<RewriteResult>,
) -> Result<CompactionMetrics> {
    commit_compaction(
        dataset,
        results,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &CompactionOptions::default(),
    )
    .await
}

/// A delete that removes rows of a repacked fragment leaves the new files
/// aligned (a deletion only marks rows), so the repack still commits; one
/// that removes the whole fragment makes it retry.
#[rstest]
#[case::one_row("a = 1", true)]
#[case::whole_fragment("a < 4", false)]
#[tokio::test]
async fn repack_against_concurrent_delete(#[case] predicate: &str, #[case] commits: bool) {
    let mut dataset = write_backfilled().await;
    let stale = stale_repack_results(&dataset, &repack_options(Some(1))).await;

    dataset.delete(predicate).await.unwrap();
    let expected = dataset.scan().try_into_batch().await.unwrap();
    let version = dataset.manifest.version;

    let result = commit_results(&mut dataset, stale).await;
    if commits {
        result.unwrap();
        assert_eq!(live_file_counts(&dataset), vec![1, 1]);
    } else {
        let err = result.unwrap_err();
        assert!(
            matches!(err, Error::RetryableCommitConflict { .. }),
            "{err}"
        );
        dataset.checkout_latest().await.unwrap();
        assert_eq!(dataset.manifest.version, version);
    }
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), expected);
    dataset.validate().await.unwrap();
}

/// A concurrent `drop_columns` of a column the repack moves makes it retry.
/// One that drops a column the repack leaves alone does not: the new file is
/// applied to the fragment as the drop left it.
#[rstest]
#[case::moved_column("d", false)]
#[case::other_column("b", true)]
#[tokio::test]
async fn repack_against_concurrent_drop(#[case] dropped: &str, #[case] commits: bool) {
    let mut dataset = write_backfilled().await;
    // Moves d and e into one file and leaves the base file alone.
    let stale = stale_repack_results(&dataset, &repack_options(Some(2))).await;

    dataset.drop_columns(&[dropped]).await.unwrap();
    let expected = dataset.scan().try_into_batch().await.unwrap();
    let version = dataset.manifest.version;

    let result = commit_results(&mut dataset, stale).await;
    if commits {
        result.unwrap();
        assert_eq!(live_file_counts(&dataset), vec![2, 2]);
    } else {
        let err = result.unwrap_err();
        assert!(
            matches!(err, Error::RetryableCommitConflict { .. }),
            "{err}"
        );
        dataset.checkout_latest().await.unwrap();
        assert_eq!(dataset.manifest.version, version);
    }
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), expected);
    dataset.validate().await.unwrap();
}

/// How a concurrent commit writes `d = 100` into the row `a = 2` without
/// moving the row out of its fragment.
#[derive(Debug, Clone, Copy)]
enum NewValueOfD {
    /// An `Update` that rewrites `d` in place (`UpdateMode::RewriteColumns`).
    InPlaceUpdate,
    /// A `DataReplacement` of `d` with `data_change: true`.
    Replacement,
}

async fn write_new_value_of_d(dataset: &mut Dataset, how: NewValueOfD) {
    match how {
        NewValueOfD::InPlaceUpdate => {
            let schema = Arc::new(Schema::from(
                &dataset.schema().project(&["a", "d"]).unwrap(),
            ));
            let source = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int32Array::from(vec![2])),
                    Arc::new(Int32Array::from(vec![100])),
                ],
            )
            .unwrap();
            rewrite_columns(dataset, source).await;
        }
        NewValueOfD::Replacement => {
            // Fragment 0 holds a = 0..4, so d = a + 1 = [1, 2, 3, 4].
            let schema = dataset.schema().project(&["d"]).unwrap();
            let batch = RecordBatch::try_new(
                Arc::new(Schema::from(&schema)),
                vec![Arc::new(Int32Array::from(vec![1, 2, 100, 4]))],
            )
            .unwrap();
            let group = dataset
                .get_fragment(0)
                .unwrap()
                .write_columns(futures::stream::iter([Ok(batch)]), &schema)
                .await
                .unwrap();
            let read_version = dataset.manifest.version;
            Dataset::commit(
                WriteDestination::Dataset(Arc::new(dataset.clone())),
                Operation::DataReplacement {
                    replacements: vec![group],
                    data_change: true,
                },
                Some(read_version),
                None,
                None,
                Arc::new(Default::default()),
                false,
            )
            .await
            .unwrap();
            dataset.checkout_latest().await.unwrap();
        }
    }

    // Each case has to keep testing the commit shape it names.
    let d_id = dataset.schema().field("d").unwrap().id as u32;
    let operation = dataset.read_transaction().await.unwrap().unwrap().operation;
    let shape_matches = match how {
        NewValueOfD::InPlaceUpdate => matches!(
            &operation,
            Operation::Update {
                update_mode: Some(UpdateMode::RewriteColumns),
                fields_modified,
                ..
            } if fields_modified.contains(&d_id)
        ),
        NewValueOfD::Replacement => matches!(
            operation,
            Operation::DataReplacement {
                data_change: true,
                ..
            }
        ),
    };
    assert!(shape_matches, "{how:?}: {operation:?}");
}

async fn rewrite_columns(dataset: &mut Dataset, source: RecordBatch) {
    MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["a".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute_batches(vec![source])
        .await
        .unwrap();
    dataset.checkout_latest().await.unwrap();
}

/// A concurrent commit that writes a new value into a moved column of the
/// fragment makes the repack retry rather than publish the old value over the
/// new one.
#[rstest]
#[case::in_place_update(NewValueOfD::InPlaceUpdate)]
#[case::data_changing_replacement(NewValueOfD::Replacement)]
#[tokio::test]
async fn repack_against_concurrent_new_value_of_moved_column(
    #[case] how: NewValueOfD,
    #[values(false, true)] is_saved_plan: bool,
) {
    let mut dataset = write_backfilled().await;
    // Moves every column of each fragment, d included, into one file.
    let options = repack_options(Some(1));
    let plan = plan_compaction(&dataset, &options).await.unwrap();
    assert_eq!(plan.num_tasks(), 2);
    assert!(
        plan.tasks()
            .iter()
            .all(|task| matches!(task.kind, CompactionTaskKind::RepackColumns { .. }))
    );
    let stale = if is_saved_plan {
        Vec::new()
    } else {
        stale_repack_results(&dataset, &options).await
    };

    write_new_value_of_d(&mut dataset, how).await;
    let expected = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(dataset.count_rows(Some("d = 100".into())).await.unwrap(), 1);

    let result = if is_saved_plan {
        compact_files_with_planner(&mut dataset, None, &SavedCompactionPlan(plan)).await
    } else {
        commit_results(&mut dataset, stale).await
    };
    let err = result.unwrap_err();
    assert!(
        matches!(err, Error::RetryableCommitConflict { .. }),
        "{err}"
    );
    assert!(
        err.to_string()
            .contains("preempted by concurrent transaction"),
        "{err}"
    );
    dataset.checkout_latest().await.unwrap();
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), expected);
    dataset.validate().await.unwrap();
}

#[tokio::test]
async fn reclaim_replans_after_a_concurrent_column_rewrite() {
    let mut dataset = write_backfilled().await;
    dataset.drop_columns(&["c"]).await.unwrap();
    let planner =
        DefaultCompactionPlanner::new_with_reclaim_dead_columns(repack_options(None)).unwrap();
    let stale = planner.plan(&dataset).await.unwrap();
    assert_eq!(stale.num_tasks(), 2);

    let update = record_batch!(("a", Int32, [2]), ("b", Int32, [100])).unwrap();
    rewrite_columns(&mut dataset, update).await;
    let expected = dataset.scan().try_into_batch().await.unwrap();
    let new_b = dataset.manifest.fragments[0].files.last().unwrap().clone();
    let version = dataset.version().version;
    let error = compact_files_with_planner(&mut dataset, None, &SavedCompactionPlan(stale))
        .await
        .unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("preempted by concurrent transaction")
    );
    assert_eq!(dataset.version().version, version);

    let metrics = compact_files_with_planner(&mut dataset, None, &planner)
        .await
        .unwrap();
    assert_eq!((metrics.files_added, metrics.files_removed), (2, 2));
    assert!(dataset.manifest.fragments[0].files.contains(&new_b));
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), expected);
    assert_eq!(dataset.count_rows(Some("b = 100".into())).await.unwrap(), 1);
    dataset.validate().await.unwrap();
}

/// An in-place update of a column the repack leaves alone adds a file to the
/// fragment. The repack still commits, applied to the fragment as the update
/// left it, so the updated value stays.
#[tokio::test]
async fn repack_against_concurrent_update_of_another_column() {
    use crate::dataset::{MergeInsertBuilder, MergeInsertWriteMode, WhenMatched, WhenNotMatched};

    let mut dataset = write_backfilled().await;
    // Moves d and e into one file and leaves [a, b, c] alone.
    let stale = stale_repack_results(&dataset, &repack_options(Some(2))).await;

    let schema = Arc::new(Schema::from(
        &dataset.schema().project(&["a", "b"]).unwrap(),
    ));
    let source = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![2])),
            Arc::new(Int32Array::from(vec![999])),
        ],
    )
    .unwrap();
    MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["a".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute_batches(vec![source])
        .await
        .unwrap();
    dataset.checkout_latest().await.unwrap();
    // The update tombstoned b in fragment 0's base file and wrote it anew.
    assert_eq!(
        layout(&dataset)[0],
        vec![vec![0, -2, 2], vec![3], vec![4], vec![1]]
    );
    let expected = dataset.scan().try_into_batch().await.unwrap();

    commit_results(&mut dataset, stale).await.unwrap();

    assert_eq!(
        layout(&dataset),
        vec![
            vec![vec![0, -2, 2], vec![1], vec![3, 4]],
            vec![vec![0, 1, 2], vec![3, 4]],
        ]
    );
    assert_eq!(dataset.count_rows(Some("b = 999".into())).await.unwrap(), 1);
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), expected);
    dataset.validate().await.unwrap();
}

#[tokio::test]
async fn repack_skips_legacy_files() {
    let dir = TempStrDir::default();
    let mut dataset = write(&dir, LanceFileVersion::Legacy).await;
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("d".into(), "a + 1".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    assert_eq!(live_file_counts(&dataset), vec![2, 2]);
    let plan = plan_compaction(&dataset, &repack_options(Some(1)))
        .await
        .unwrap();
    assert!(plan.tasks.is_empty(), "{plan:?}");
}

/// One legacy (V1) file is enough to leave the whole fragment alone, since
/// its fields cannot be tombstoned one by one.
#[test]
fn repack_skips_a_fragment_holding_a_legacy_file() {
    let schema = lance_schema(Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Int32, true),
        Field::new("c", DataType::Int32, true),
    ]));
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        lance_table::format::DataFile::new_legacy_from_fields("legacy.lance", vec![0], None),
        v2_0_file("b.lance", vec![1]),
        v2_0_file("c.lance", vec![2]),
    ];
    let plan = |fragment: &Fragment| {
        runtime::repack::plan_fragment_repack(&schema, fragment, fragment.files.len(), 1)
    };
    assert_eq!(plan(&fragment), None);
    // The same layout with a V2 file in its place is repacked.
    fragment.files[0] = v2_0_file("a.lance", vec![0]);
    assert_eq!(plan(&fragment), Some(vec![vec![0, 1, 2]]));
}

#[test]
fn max_data_files_per_fragment_must_be_positive() {
    let mut options = CompactionOptions {
        max_data_files_per_fragment: Some(0),
        ..Default::default()
    };
    assert!(options.validate().is_err());
}

#[test]
fn repack_options_parse_from_config() {
    let config = HashMap::from([(
        "lance.compaction.max_data_files_per_fragment".to_string(),
        "4".to_string(),
    )]);
    let options = CompactionOptions::from_dataset_config(&config).unwrap();
    assert_eq!(options.max_data_files_per_fragment, Some(4));

    let config = HashMap::from([(
        "lance.compaction.max_data_files_per_fragment".to_string(),
        "lots".to_string(),
    )]);
    let err = CompactionOptions::from_dataset_config(&config).unwrap_err();
    assert!(
        err.to_string()
            .contains("lance.compaction.max_data_files_per_fragment")
            && err.to_string().contains("lots"),
        "{err}"
    );
}

#[test]
fn compaction_scope_rejects_an_unknown_name() {
    let err = CompactionScope::try_from("nonsense").unwrap_err();
    assert!(
        err.to_string().contains("Invalid compaction scope"),
        "{err}"
    );
    assert_eq!(
        CompactionScope::try_from("Repack_Columns").unwrap(),
        CompactionScope::RepackColumns
    );
}

/// The file holding a fragment's spilled row lineage keeps its columns: the
/// new files carry no lineage, so emptying that file would strand it.
#[test]
fn repack_keeps_the_spilled_lineage_file() {
    use lance_table::format::{ROW_ID_FIELD_ID, RowIdMeta};
    let schema = lance_core::datatypes::Schema::try_from(&Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Int32, true),
        Field::new("c", DataType::Int32, true),
    ]))
    .unwrap();
    let mut fragment = Fragment::new(0);
    fragment.add_file(
        "lineage.lance",
        vec![0, ROW_ID_FIELD_ID],
        vec![0, 1],
        lance_file::version::ConcreteFileVersion::V2_0,
        None,
    );
    for (path, field) in [("b.lance", 1), ("c.lance", 2)] {
        fragment.add_file(
            path,
            vec![field],
            vec![0],
            lance_file::version::ConcreteFileVersion::V2_0,
            None,
        );
    }
    fragment.row_id_meta = Some(RowIdMeta::Column);

    // Above the limit, the lineage file's column stays and the others move.
    assert_eq!(
        runtime::repack::plan_fragment_repack(&schema, &fragment, 3, 2),
        Some(vec![vec![1, 2]])
    );
    // With a limit of 1 as well: a file a move cannot empty stays anyway, so
    // the lineage file keeps its column.
    assert_eq!(
        runtime::repack::plan_fragment_repack(&schema, &fragment, 3, 1),
        Some(vec![vec![1, 2]])
    );
}

fn lance_schema(arrow: Schema) -> lance_core::datatypes::Schema {
    lance_core::datatypes::Schema::try_from(&arrow).unwrap()
}

fn v2_0_file(path: &str, fields: Vec<i32>) -> lance_table::format::DataFile {
    let indices = (0..fields.len() as i32).collect();
    lance_table::format::DataFile::new(
        path,
        fields,
        indices,
        lance_file::version::ConcreteFileVersion::V2_0,
        None,
        None,
    )
}

#[derive(Clone, Copy)]
enum MixedFileLayout {
    Legacy,
    Blob,
    SplitStruct,
    SharedStructHeader,
    SpilledLineage,
    ExternalBase(u32),
    SharedPath,
    TwoCandidates,
}

#[rstest]
#[case::legacy(MixedFileLayout::Legacy, None, None)]
#[case::blob(MixedFileLayout::Blob, None, None)]
#[case::count_fallback(MixedFileLayout::Blob, Some(1), Some(vec![0, 1]))]
#[case::split_struct(MixedFileLayout::SplitStruct, None, None)]
#[case::shared_header(MixedFileLayout::SharedStructHeader, None, None)]
#[case::spilled_lineage(MixedFileLayout::SpilledLineage, None, None)]
#[case::external_base(MixedFileLayout::ExternalBase(1), None, None)]
#[case::explicit_base_zero(MixedFileLayout::ExternalBase(0), None, None)]
#[case::shared_path(MixedFileLayout::SharedPath, None, None)]
#[case::manifest_order(MixedFileLayout::TwoCandidates, None, Some(vec![1]))]
#[tokio::test]
async fn reclaim_selects_only_safe_primary_file_replacements(
    #[case] layout: MixedFileLayout,
    #[case] max_files: Option<usize>,
    #[case] columns: Option<Vec<i32>>,
) {
    let mut dataset = write("memory://", LanceFileVersion::V2_0).await;
    let int = |name: &str| Field::new(name, DataType::Int32, true);
    let blob = Field::new("blob", DataType::LargeBinary, true)
        .with_metadata(HashMap::from([(BLOB_META_KEY.to_string(), "true".into())]));
    let manifest = Arc::make_mut(&mut dataset.manifest);
    manifest.schema = lance_schema(Schema::new(vec![
        int("a"),
        int("b"),
        Field::new("s", DataType::Struct(vec![int("x"), int("y")].into()), true),
        blob,
    ]));
    let mut fragment = Fragment::new(0);
    let mixed = |fields| v2_0_file("mixed.lance", fields);
    fragment.files = match layout {
        MixedFileLayout::Legacy => vec![DataFile::new_legacy_from_fields(
            "legacy.lance",
            vec![0, 99],
            None,
        )],
        MixedFileLayout::Blob => vec![
            mixed(vec![5, 99]),
            v2_0_file("a.lance", vec![0]),
            v2_0_file("b.lance", vec![1]),
        ],
        MixedFileLayout::SplitStruct => vec![
            mixed(vec![0, 2, 3, 99]),
            v2_0_file("other.lance", vec![2, 4]),
        ],
        MixedFileLayout::SharedStructHeader => vec![
            mixed(vec![0, 2, 3, 4, 99]),
            v2_0_file("other.lance", vec![1, 2]),
        ],
        MixedFileLayout::SpilledLineage => {
            fragment.row_id_meta = Some(RowIdMeta::Column);
            vec![mixed(vec![0, 99, ROW_ID_FIELD_ID])]
        }
        MixedFileLayout::ExternalBase(base_id) => {
            let mut file = mixed(vec![0, 99]);
            file.base_id = Some(base_id);
            vec![file]
        }
        MixedFileLayout::SharedPath => vec![mixed(vec![0, 99])],
        MixedFileLayout::TwoCandidates => {
            vec![mixed(vec![1, 99]), v2_0_file("second.lance", vec![0, 100])]
        }
    };
    manifest.fragments = Arc::new(if matches!(layout, MixedFileLayout::SharedPath) {
        vec![fragment.clone(), Fragment { id: 1, ..fragment }]
    } else {
        vec![fragment]
    });

    let planner =
        DefaultCompactionPlanner::new_with_reclaim_dead_columns(repack_options(max_files)).unwrap();
    let plan = planner.plan(&dataset).await.unwrap();
    let expected: Vec<_> = columns
        .into_iter()
        .map(|columns| CompactionTaskKind::RepackColumns {
            files: vec![columns],
        })
        .collect();
    assert_eq!(
        plan.tasks()
            .iter()
            .map(|task| task.kind.clone())
            .collect::<Vec<_>>(),
        expected
    );
}

/// A blob column never moves, so with a limit of 1 the other columns are
/// merged next to it instead of nothing being planned.
#[test]
fn repack_merges_around_a_blob_column() {
    let mut blob = Field::new("img", DataType::LargeBinary, true);
    blob.set_metadata(std::collections::HashMap::from([(
        lance_arrow::BLOB_META_KEY.to_string(),
        "true".to_string(),
    )]));
    let schema = lance_schema(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        blob,
        Field::new("d", DataType::Int32, true),
        Field::new("e", DataType::Int32, true),
    ]));
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        v2_0_file("base.lance", vec![0, 1]),
        v2_0_file("d.lance", vec![2]),
        v2_0_file("e.lance", vec![3]),
    ];
    assert_eq!(
        runtime::repack::plan_fragment_repack(&schema, &fragment, 3, 1),
        Some(vec![vec![2, 3]])
    );
}

/// A file a move cannot empty (here one holding a blob column) stays in any
/// case, so the files that can go all merge, even above a limit of 1: keeping
/// one of them as well would leave the fragment over the limit.
#[test]
fn repack_merges_every_movable_file_next_to_one_that_stays() {
    let mut blob = Field::new("img", DataType::LargeBinary, true);
    blob.set_metadata(std::collections::HashMap::from([(
        lance_arrow::BLOB_META_KEY.to_string(),
        "true".to_string(),
    )]));
    let schema = lance_schema(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        blob,
        Field::new("d", DataType::Int32, true),
        Field::new("e", DataType::Int32, true),
        Field::new("f", DataType::Int32, true),
    ]));
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        v2_0_file("base.lance", vec![0, 1]),
        v2_0_file("d.lance", vec![2]),
        v2_0_file("e.lance", vec![3]),
        v2_0_file("f.lance", vec![4]),
    ];
    assert_eq!(
        runtime::repack::plan_fragment_repack(&schema, &fragment, 4, 2),
        Some(vec![vec![2, 3, 4]])
    );
}

#[tokio::test]
async fn repack_is_not_planned_under_force_binary_copy() {
    let dataset = write_backfilled().await;
    // A target that leaves the 4-row fragments alone, so that the plan would
    // hold only repacks.
    let options = CompactionOptions {
        compaction_mode: Some(CompactionMode::ForceBinaryCopy),
        target_rows_per_fragment: 4,
        max_data_files_per_fragment: Some(1),
        ..Default::default()
    };
    let plan = plan_compaction(&dataset, &options).await.unwrap();
    assert!(plan.tasks.is_empty(), "{plan:?}");
}

/// `max_source_bytes` counts only the files a repack reads.
#[tokio::test]
async fn repack_counts_only_the_files_it_reads_against_the_byte_budget() {
    let dataset = write_backfilled().await;
    let fragment = &dataset.manifest.fragments[0];
    let size = |index: usize| fragment.files[index].file_size_bytes.get().unwrap().get();
    // Each repack leaves the base file alone and merges d and e, so a budget
    // for two of those fits both, though not one whole fragment.
    let options = CompactionOptions {
        max_source_bytes: Some(2 * (size(1) + size(2))),
        ..repack_options(Some(2))
    };
    assert!(size(0) + size(1) + size(2) > 2 * (size(1) + size(2)));
    let plan = plan_compaction(&dataset, &options).await.unwrap();
    assert_eq!(plan.tasks.len(), 2, "{plan:?}");
}

#[rstest]
#[case::one_byte_short(1, 0)]
#[case::exact_fit(0, 1)]
#[tokio::test]
async fn reclaim_charges_the_target_file_to_the_hard_byte_budget(
    #[case] short_by: u64,
    #[case] selected_tasks: usize,
) {
    let mut dataset = write_backfilled().await;
    dataset.drop_columns(&["c"]).await.unwrap();
    let first = &dataset.manifest.fragments[0];
    let bytes = first.files[0].file_size_bytes.get().unwrap().get();
    let planner = DefaultCompactionPlanner::new_with_reclaim_dead_columns(CompactionOptions {
        max_source_bytes: Some(bytes - short_by),
        source_budget_mode: SourceBudgetMode::Hard,
        excluded_fragment_ids: vec![1],
        ..repack_options(None)
    })
    .unwrap();
    let planned = planner.plan_with_budget(&dataset).await.unwrap();
    assert_eq!(planned.plan.num_tasks(), selected_tasks);
    assert_eq!(
        planned.source_budget.selected_source_bytes,
        Some(bytes * selected_tasks as u64)
    );
    if selected_tasks == 0 {
        assert_eq!(planned.source_budget.next_task_source_bytes, Some(bytes));
        assert_eq!(
            planned.source_budget.limiting_budgets,
            vec![SourceBudgetLimit::Bytes]
        );
    } else {
        assert_eq!(planned.plan.tasks()[0].fragments[0].id, first.id);
    }
}

/// A repack writes with `data_cache_bytes`, as a rewrite does: a cache too
/// small for one batch flushes more pages than the default.
#[rstest]
#[case::v2_0(LanceFileVersion::V2_0)]
#[case::v2_3(LanceFileVersion::V2_3)]
#[tokio::test]
async fn repack_applies_data_cache_bytes(#[case] version: LanceFileVersion) {
    async fn pages_of_the_repacked_file(
        version: LanceFileVersion,
        data_cache_bytes: Option<u64>,
    ) -> usize {
        let mut dataset = write("memory://", version).await;
        backfill(&mut dataset).await;
        let options = CompactionOptions {
            batch_size: Some(1),
            data_cache_bytes,
            ..repack_options(Some(2))
        };
        compact_files(&mut dataset, options, None).await.unwrap();
        // d and e, merged into one file.
        let file = dataset.fragments()[0].files.last().unwrap().clone();
        assert_eq!(file.fields.as_ref(), &[3, 4]);

        let path = dataset
            .data_file_dir(&file)
            .unwrap()
            .join(file.path.as_str());
        let scheduler = ScanScheduler::new(
            dataset.table_state.storage.clone(),
            SchedulerConfig::default_for_testing(),
        );
        let file_scheduler = scheduler
            .open_file(&path, &file.file_size_bytes)
            .await
            .unwrap();
        let metadata = LFReader::read_all_metadata(&file_scheduler).await.unwrap();
        metadata.column_infos[0].page_infos.len()
    }

    let default_pages = pages_of_the_repacked_file(version, None).await;
    let bounded_pages = pages_of_the_repacked_file(version, Some(1)).await;
    assert!(
        bounded_pages > default_pages,
        "default={default_pages}, bounded={bounded_pages}"
    );
}

/// The budget and bytes read of every I/O scheduler state event fired while
/// it is the default subscriber.
#[derive(Clone, Default)]
struct SchedulerStates(Arc<std::sync::Mutex<Vec<SchedulerState>>>);

#[derive(Debug, Default)]
struct SchedulerState {
    io_buffer_size_bytes: u64,
    bytes_read: u64,
}

impl tracing::field::Visit for SchedulerState {
    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        match field.name() {
            "io_buffer_size_bytes" => self.io_buffer_size_bytes = value,
            "scheduler_bytes_read" => self.bytes_read = value,
            _ => {}
        }
    }
    fn record_debug(&mut self, _: &tracing::field::Field, _: &dyn std::fmt::Debug) {}
}

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for SchedulerStates {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        if event.metadata().target() != "lance_io::scheduler::state" {
            return;
        }
        let mut state = SchedulerState::default();
        event.record(&mut state);
        self.0.lock().unwrap().push(state);
    }
}

/// A repack reads with `io_buffer_size`, or `LANCE_DEFAULT_IO_BUFFER_SIZE`
/// when that is unset, as a rewrite does, both the files of the dataset and,
/// in a shallow clone, the source files it references.
#[rstest]
#[case::own_files(false, false)]
#[case::shallow_clone(true, false)]
#[case::env_var(false, true)]
#[case::env_var_shallow_clone(true, true)]
// The events are recorded on this thread only, so the scheduler's I/O loop
// has to run on it too.
#[tokio::test(flavor = "current_thread")]
async fn repack_reads_with_io_buffer_size(#[case] shallow_clone: bool, #[case] from_env: bool) {
    use tracing_subscriber::layer::SubscriberExt;

    let io_buffer_size = 3 * 1024 * 1024 + 1;
    if from_env
        && rerun_in_child_process(&[(
            "LANCE_DEFAULT_IO_BUFFER_SIZE",
            Some(&io_buffer_size.to_string()),
        )])
    {
        return;
    }

    let source_dir = TempStrDir::default();
    let clone_dir = TempStrDir::default();
    let dataset = if shallow_clone {
        let mut source = write(&source_dir, LanceFileVersion::V2_0).await;
        backfill(&mut source).await;
        source
            .tags()
            .create("to_clone", source.version().version)
            .await
            .unwrap();
        let clone = source
            .shallow_clone(&clone_dir, "to_clone", None)
            .await
            .unwrap();
        let files = &clone.manifest.fragments[0].files;
        assert!(files.iter().all(|file| file.base_id.is_some()), "{files:?}");
        clone
    } else {
        write_backfilled().await
    };

    let options = CompactionOptions {
        io_buffer_size: (!from_env).then_some(io_buffer_size),
        ..repack_options(Some(1))
    };
    let plan = plan_compaction(&dataset, &options).await.unwrap();
    let task = plan.compaction_tasks().next().unwrap();

    // tracing caches each callsite's interest from the firing thread's default
    // dispatcher while exactly one dispatcher is registered; a second live
    // dispatcher makes it consult every registered dispatcher, including this
    // thread-local one.
    let states = SchedulerStates::default();
    let _second_dispatcher = tracing::Dispatch::new(tracing_subscriber::registry());
    {
        let subscriber = tracing_subscriber::registry().with(states.clone());
        let _guard = tracing::subscriber::set_default(subscriber);
        let result = task.execute(&dataset).await.unwrap();
        assert!(result.repacked_files.is_some(), "{result:?}");
    }

    // A scheduler reports its budget when it closes even if it read nothing,
    // so look for one that read.
    let states = states.0.lock().unwrap();
    assert!(
        states.iter().any(|state| state.bytes_read > 0),
        "{states:?}"
    );
    assert!(
        states
            .iter()
            .all(|state| state.io_buffer_size_bytes == io_buffer_size),
        "{states:?}"
    );
}

/// A fragment both rewritten and repacked is refused before either commit.
#[tokio::test]
async fn commit_rejects_a_fragment_in_both_kinds_of_task() {
    let mut dataset = write_backfilled().await;
    let version = dataset.manifest.version;
    let repacks = stale_repack_results(&dataset, &repack_options(Some(1))).await;
    let rewrite = CompactionTask {
        task: TaskData::rewrite_fragments(vec![dataset.manifest.fragments[0].clone()]),
        read_version: version,
        options: CompactionOptions::default(),
    }
    .execute(&dataset)
    .await
    .unwrap();

    let mut results = repacks;
    results.push(rewrite);
    let err = commit_results(&mut dataset, results).await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    dataset.checkout_latest().await.unwrap();
    assert_eq!(dataset.manifest.version, version);
}

/// The lineage file and a blob file both stay as they are; the columns that
/// can move are still merged.
#[test]
fn repack_merges_around_a_blob_outside_the_kept_file() {
    use lance_table::format::{ROW_ID_FIELD_ID, RowIdMeta};
    let mut blob = Field::new("img", DataType::LargeBinary, true);
    blob.set_metadata(std::collections::HashMap::from([(
        lance_arrow::BLOB_META_KEY.to_string(),
        "true".to_string(),
    )]));
    let schema = lance_schema(Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        blob,
        Field::new("d", DataType::Int32, true),
        Field::new("e", DataType::Int32, true),
    ]));
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        v2_0_file("lineage.lance", vec![0, ROW_ID_FIELD_ID]),
        v2_0_file("img.lance", vec![1]),
        v2_0_file("d.lance", vec![2]),
        v2_0_file("e.lance", vec![3]),
    ];
    fragment.row_id_meta = Some(RowIdMeta::Column);
    for max_files in [1, 2] {
        assert_eq!(
            runtime::repack::plan_fragment_repack(&schema, &fragment, 4, max_files),
            Some(vec![vec![2, 3]]),
            "max_files={max_files}"
        );
    }
}

/// A file holding a column that cannot move is never partly emptied: moving
/// its other columns out would add a file instead of removing one.
#[test]
fn repack_never_adds_a_file() {
    use lance_table::format::{ROW_ID_FIELD_ID, RowIdMeta};
    let blob = |name: &str| {
        let mut field = Field::new(name, DataType::LargeBinary, true);
        field.set_metadata(std::collections::HashMap::from([(
            lance_arrow::BLOB_META_KEY.to_string(),
            "true".to_string(),
        )]));
        field
    };
    let plan = |schema: &lance_core::datatypes::Schema, fragment: &Fragment, max| {
        runtime::repack::plan_fragment_repack(schema, fragment, fragment.files.len(), max)
    };

    // Lineage in one file, a blob next to a movable column in the other.
    let schema = lance_schema(Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        blob("img"),
        Field::new("d", DataType::Int32, true),
    ]));
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        v2_0_file("lineage.lance", vec![0, ROW_ID_FIELD_ID]),
        v2_0_file("mixed.lance", vec![1, 2]),
    ];
    fragment.row_id_meta = Some(RowIdMeta::Column);
    assert_eq!(plan(&schema, &fragment, 1), None);

    // Two files, each a blob next to a movable column.
    let schema = lance_schema(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        blob("img1"),
        blob("img2"),
        Field::new("cap", DataType::Utf8, true),
    ]));
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        v2_0_file("base.lance", vec![0, 1]),
        v2_0_file("extra.lance", vec![2, 3]),
    ];
    assert_eq!(plan(&schema, &fragment, 1), None);

    // A blob next to a movable column, and two movable files: only those two
    // merge.
    let schema = lance_schema(Schema::new(vec![
        blob("img"),
        Field::new("d", DataType::Int32, true),
        Field::new("e", DataType::Int32, true),
        Field::new("f", DataType::Int32, true),
    ]));
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        v2_0_file("mixed.lance", vec![0, 1]),
        v2_0_file("e.lance", vec![2]),
        v2_0_file("f.lance", vec![3]),
    ];
    assert_eq!(plan(&schema, &fragment, 2), Some(vec![vec![2, 3]]));
}

/// A file holding a struct's header next to another column is emptied only
/// when the struct moves too, so a merge is planned around the file whose
/// staying leaves the others emptied.
#[test]
fn repack_moves_a_struct_with_its_header() {
    use arrow_schema::Fields;
    let plan = |schema: &lance_core::datatypes::Schema, fragment: &Fragment| {
        runtime::repack::plan_fragment_repack(schema, fragment, fragment.files.len(), 2)
    };
    let child = |name: &str| Field::new(name, DataType::Int32, true);

    // a=0, s=1 {x=2 (dropped), y=3}, b=4, c=5.
    let arrow = Schema::new(vec![
        child("a"),
        Field::new(
            "s",
            DataType::Struct(Fields::from(vec![child("x"), child("y")])),
            true,
        ),
        child("b"),
        child("c"),
    ]);
    let schema = lance_schema(arrow).project_by_ids(&[0, 1, 3, 4, 5], false);
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        v2_0_file("a.lance", vec![0, 1, 2]),
        v2_0_file("s.lance", vec![1, 3, 5]),
        v2_0_file("b.lance", vec![4]),
    ];
    // Keeping s.lance would leave a.lance alive on the header; keeping
    // a.lance lets s.lance and b.lance both go.
    assert_eq!(plan(&schema, &fragment), Some(vec![vec![1, 4, 5]]));

    // a=0, s=1 {x=2, y=3, z=4} (x, z dropped), b=5, c=6: both a.lance and
    // b.lance hold the header.
    let arrow = Schema::new(vec![
        child("a"),
        Field::new(
            "s",
            DataType::Struct(Fields::from(vec![child("x"), child("y"), child("z")])),
            true,
        ),
        child("b"),
        child("c"),
    ]);
    let schema = lance_schema(arrow).project_by_ids(&[0, 1, 3, 5, 6], false);
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        v2_0_file("a.lance", vec![0, 1, 2]),
        v2_0_file("b.lance", vec![5, 1, 4]),
        v2_0_file("s.lance", vec![1, 3, 6]),
    ];
    assert_eq!(plan(&schema, &fragment), Some(vec![vec![1, 5, 6]]));
}

/// A fragment whose first file still holds a dropped struct child reaches one
/// file, and the next run plans nothing.
#[tokio::test]
async fn repack_with_a_dropped_struct_child_converges() {
    use arrow_array::{ArrayRef, StructArray};
    use arrow_schema::Fields;
    let fields = Fields::from(vec![
        Field::new("x", DataType::Int32, true),
        Field::new("y", DataType::Int32, true),
    ]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("s", DataType::Struct(fields.clone()), true),
    ]));
    let values =
        |offset: i32| Arc::new(Int32Array::from_iter_values(offset..offset + 4)) as ArrayRef;
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            values(0),
            Arc::new(StructArray::new(fields, vec![values(10), values(20)], None)),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_0),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("b".into(), "a + 1".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    dataset.drop_columns(&["s.x"]).await.unwrap();
    let before = dataset.scan().try_into_batch().await.unwrap();

    compact_files(&mut dataset, repack_options(Some(1)), None)
        .await
        .unwrap();
    assert_eq!(live_file_counts(&dataset), vec![1]);
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), before);
    dataset.validate().await.unwrap();

    let version = dataset.manifest.version;
    compact_files(&mut dataset, repack_options(Some(1)), None)
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, version);
}

/// From V2.1 on, a data file lists a struct's leaves but not the struct
/// itself. A repack still moves the struct with its leaves: both old files
/// go, and the next run plans nothing.
#[rstest]
#[case::v2_1(LanceFileVersion::V2_1)]
#[case::v2_2(LanceFileVersion::V2_2)]
#[tokio::test]
async fn repack_moves_a_struct_whose_parent_has_no_file_field(#[case] version: LanceFileVersion) {
    use arrow_array::{ArrayRef, StructArray};
    use arrow_schema::Fields;
    let fields = Fields::from(vec![
        Field::new("x", DataType::Int32, false),
        Field::new("y", DataType::Int32, false),
    ]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("z", DataType::Int32, false),
        Field::new("s", DataType::Struct(fields.clone()), false),
    ]));
    let values =
        |offset: i32| Arc::new(Int32Array::from_iter_values(offset..offset + 4)) as ArrayRef;
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            values(0),
            Arc::new(StructArray::new(fields, vec![values(10), values(20)], None)),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("w".into(), "z * 5".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    // z = 0, s = 1, s.x = 2, s.y = 3, w = 4; no file lists s itself.
    assert_eq!(layout(&dataset), vec![vec![vec![0, 2, 3], vec![4]]]);
    let before = dataset.scan().try_into_batch().await.unwrap();

    let options = repack_options(Some(1));
    compact_files(&mut dataset, options.clone(), None)
        .await
        .unwrap();

    assert_eq!(layout(&dataset), vec![vec![vec![0, 2, 3, 4]]]);
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), before);
    dataset.validate().await.unwrap();
    let plan = plan_compaction(&dataset, &options).await.unwrap();
    assert_eq!(plan.num_tasks(), 0);
}

/// Struct-header layouts for the merges the other planner tests don't reach:
/// a struct split with the lineage file, and the file kept when every file
/// could go.
#[test]
fn repack_merges_only_files_it_empties() {
    use arrow_schema::Fields;
    use lance_table::format::{ROW_ID_FIELD_ID, RowIdMeta};
    let child = |name: &str| Field::new(name, DataType::Int32, true);
    let plan = |schema: &lance_core::datatypes::Schema, fragment: &Fragment, max| {
        runtime::repack::plan_fragment_repack(schema, fragment, fragment.files.len(), max)
    };

    // s=0 {y=1, z=2}, b=3, c=4. s is split between the lineage file and
    // c1.lance; moving s would empty the lineage file's columns, so only b
    // and c merge.
    let arrow = Schema::new(vec![
        Field::new(
            "s",
            DataType::Struct(Fields::from(vec![child("y"), child("z")])),
            true,
        ),
        child("b"),
        child("c"),
    ]);
    let schema = lance_schema(arrow);
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        v2_0_file("lineage.lance", vec![0, 1, ROW_ID_FIELD_ID]),
        v2_0_file("c1.lance", vec![0, 2]),
        v2_0_file("b.lance", vec![3]),
        v2_0_file("c.lance", vec![4]),
    ];
    fragment.row_id_meta = Some(RowIdMeta::Column);
    assert_eq!(plan(&schema, &fragment, 2), Some(vec![vec![3, 4]]));

    // a=0, s=1 {x=2, y=3}, b=4, c=5. k.lance is the largest and shares s with
    // m1.lance; keeping k leaves s and m1 alone and merges b and c.
    let arrow = Schema::new(vec![
        child("a"),
        Field::new(
            "s",
            DataType::Struct(Fields::from(vec![child("x"), child("y")])),
            true,
        ),
        child("b"),
        child("c"),
    ]);
    let schema = lance_schema(arrow);
    let sized = |path: &str, fields: Vec<i32>, size: u64| {
        let mut file = v2_0_file(path, fields);
        file.file_size_bytes = lance_io::utils::CachedFileSize::new(size);
        file
    };
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        sized("k.lance", vec![1, 2], 100),
        sized("m1.lance", vec![0, 1, 3], 10),
        sized("m2.lance", vec![4], 10),
        sized("m3.lance", vec![5], 10),
    ];
    assert_eq!(plan(&schema, &fragment, 2), Some(vec![vec![4, 5]]));
}

/// When every file holds the struct, the largest file is kept with its other
/// column and the struct's other files merge; and when only some files share
/// a column with the largest, the merge falls back to every other file.
#[test]
fn repack_keeps_the_largest_file_that_shares_a_struct() {
    use arrow_schema::Fields;
    let child = |name: &str| Field::new(name, DataType::Int32, true);
    let sized = |path: &str, fields: Vec<i32>, size: u64| {
        let mut file = v2_0_file(path, fields);
        file.file_size_bytes = lance_io::utils::CachedFileSize::new(size);
        file
    };
    let plan = |schema: &lance_core::datatypes::Schema, fragment: &Fragment| {
        runtime::repack::plan_fragment_repack(schema, fragment, fragment.files.len(), 2)
    };
    // a=0, s=1 {x=2, y=3, z=4}, b=5.
    let schema = lance_schema(Schema::new(vec![
        child("a"),
        Field::new(
            "s",
            DataType::Struct(Fields::from(vec![child("x"), child("y"), child("z")])),
            true,
        ),
        child("b"),
    ]));

    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        sized("k.lance", vec![0, 1, 2], 100),
        sized("m1.lance", vec![1, 3], 10),
        sized("m2.lance", vec![1, 4], 10),
    ];
    assert_eq!(plan(&schema, &fragment), Some(vec![vec![1]]));

    fragment.files = vec![
        sized("k.lance", vec![0, 1, 2], 100),
        sized("m1.lance", vec![1, 3, 4], 10),
        sized("m2.lance", vec![5], 10),
    ];
    assert_eq!(plan(&schema, &fragment), Some(vec![vec![1, 5]]));
}

/// When the search finds no file to keep while two others merge, the files
/// all merge, as under a limit of 1: a looser limit must not leave the
/// fragment over it while a limit of 1 fixes it.
#[test]
fn repack_merges_all_files_when_none_can_stay() {
    use arrow_schema::Fields;
    let child = |name: &str| Field::new(name, DataType::Int32, true);
    let plan = |schema: &lance_core::datatypes::Schema, fragment: &Fragment, limit| {
        runtime::repack::plan_fragment_repack(schema, fragment, fragment.files.len(), limit)
    };

    // s=0 {x=1, y=2, z=3}, one child per file.
    let schema = lance_schema(Schema::new(vec![Field::new(
        "s",
        DataType::Struct(Fields::from(vec![child("x"), child("y"), child("z")])),
        true,
    )]));
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        v2_0_file("x.lance", vec![0, 1]),
        v2_0_file("y.lance", vec![0, 2]),
        v2_0_file("z.lance", vec![0, 3]),
    ];
    assert_eq!(plan(&schema, &fragment, 2), Some(vec![vec![0]]));
    assert_eq!(plan(&schema, &fragment, 2), plan(&schema, &fragment, 1));

    // s=0 {x=1, y=2}, t=3 {p=4, q=5}: the first file shares s with the
    // second and t with the third.
    let schema = lance_schema(Schema::new(vec![
        Field::new(
            "s",
            DataType::Struct(Fields::from(vec![child("x"), child("y")])),
            true,
        ),
        Field::new(
            "t",
            DataType::Struct(Fields::from(vec![child("p"), child("q")])),
            true,
        ),
    ]));
    fragment.files = vec![
        v2_0_file("xp.lance", vec![0, 1, 3, 4]),
        v2_0_file("y.lance", vec![0, 2]),
        v2_0_file("q.lance", vec![3, 5]),
    ];
    assert_eq!(plan(&schema, &fragment, 2), Some(vec![vec![0, 3]]));
    assert_eq!(plan(&schema, &fragment, 2), plan(&schema, &fragment, 1));

    // a=0, s=1 {x=2 (dropped), y=3}: two files hold a column and a third
    // holds only s's header, so it counts toward the limit. Keeping either
    // column file merges one file, so both merge and the header file goes
    // with s.
    let schema = lance_schema(Schema::new(vec![
        child("a"),
        Field::new(
            "s",
            DataType::Struct(Fields::from(vec![child("x"), child("y")])),
            true,
        ),
    ]))
    .project_by_ids(&[0, 1, 3], false);
    fragment.files = vec![
        v2_0_file("h.lance", vec![1, 2]),
        v2_0_file("a.lance", vec![0]),
        v2_0_file("sy.lance", vec![1, 3]),
    ];
    assert_eq!(plan(&schema, &fragment, 2), Some(vec![vec![0, 1]]));
    assert_eq!(plan(&schema, &fragment, 2), plan(&schema, &fragment, 1));
}

/// A V2.0 file holding only a struct header holds no column, so it does not
/// stop the largest file from being kept; it goes when the struct moves.
#[test]
fn repack_keeps_the_largest_file_next_to_a_header_only_file() {
    use arrow_schema::Fields;
    let child = |name: &str| Field::new(name, DataType::Int32, true);
    let sized = |path: &str, fields: Vec<i32>, size: u64| {
        let mut file = v2_0_file(path, fields);
        file.file_size_bytes = lance_io::utils::CachedFileSize::new(size);
        file
    };
    // a=0, s=1 {x=2 (dropped), y=3}, b=4.
    let schema = lance_schema(Schema::new(vec![
        child("a"),
        Field::new(
            "s",
            DataType::Struct(Fields::from(vec![child("x"), child("y")])),
            true,
        ),
        child("b"),
    ]))
    .project_by_ids(&[0, 1, 3, 4], false);
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        sized("h.lance", vec![1, 2], 10),
        sized("base.lance", vec![0], 100),
        sized("sy.lance", vec![1, 3], 10),
        sized("bf.lance", vec![4], 10),
    ];
    assert_eq!(
        runtime::repack::plan_fragment_repack(&schema, &fragment, 4, 2),
        Some(vec![vec![1, 4]])
    );
}

/// A merge that leaves the largest file in place wins over one that merges
/// it away, even when a smaller file is the one kept.
#[test]
fn repack_prefers_leaving_the_largest_file_in_place() {
    use arrow_schema::Fields;
    let child = |name: &str| Field::new(name, DataType::Int32, true);
    let sized = |path: &str, fields: Vec<i32>, size: u64| {
        let mut file = v2_0_file(path, fields);
        file.file_size_bytes = lance_io::utils::CachedFileSize::new(size);
        file
    };
    // s=0 {x=1, y=2, z=3}, t=4 {p=5, q=6}, c=7.
    let schema = lance_schema(Schema::new(vec![
        Field::new(
            "s",
            DataType::Struct(Fields::from(vec![child("x"), child("y"), child("z")])),
            true,
        ),
        Field::new(
            "t",
            DataType::Struct(Fields::from(vec![child("p"), child("q")])),
            true,
        ),
        child("c"),
    ]));
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        sized("k.lance", vec![0, 1, 4, 5], 100),
        sized("m1.lance", vec![0, 2, 7], 10),
        sized("m2.lance", vec![0, 3], 10),
        sized("m3.lance", vec![4, 6], 10),
    ];
    // Keeping m3 merges m1 and m2 (s and c) and leaves k holding t.
    assert_eq!(
        runtime::repack::plan_fragment_repack(&schema, &fragment, 4, 3),
        Some(vec![vec![0, 7]])
    );
}

/// A fragment whose files all hold only a struct header has no column to
/// move, and nothing is planned.
#[test]
fn repack_plans_nothing_for_header_only_files() {
    use arrow_schema::Fields;
    let child = |name: &str| Field::new(name, DataType::Int32, true);
    // s=0 {a=1, b=2, c=3, d=4}; only d is left.
    let schema = lance_schema(Schema::new(vec![Field::new(
        "s",
        DataType::Struct(Fields::from(vec![
            child("a"),
            child("b"),
            child("c"),
            child("d"),
        ])),
        true,
    )]))
    .project_by_ids(&[0, 4], false);
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        v2_0_file("a.lance", vec![0, 1]),
        v2_0_file("b.lance", vec![0, 2]),
        v2_0_file("c.lance", vec![0, 3]),
    ];
    assert_eq!(
        runtime::repack::plan_fragment_repack(&schema, &fragment, 3, 2),
        None
    );
}

/// Of the proposals that leave the largest file in place, the one leaving the
/// fewest live files wins: moving `s` out of k.lance as well as `b` and `c`
/// leaves two files where merging only `b` and `c` leaves three.
#[test]
fn repack_prefers_the_proposal_leaving_the_fewest_files() {
    use arrow_schema::Fields;
    let child = |name: &str| Field::new(name, DataType::Int32, true);
    let sized = |path: &str, fields: Vec<i32>, size: u64| {
        let mut file = v2_0_file(path, fields);
        file.file_size_bytes = lance_io::utils::CachedFileSize::new(size);
        file
    };
    // a=0, s=1 {x=2, y=3}, b=4, c=5.
    let schema = lance_schema(Schema::new(vec![
        child("a"),
        Field::new(
            "s",
            DataType::Struct(Fields::from(vec![child("x"), child("y")])),
            true,
        ),
        child("b"),
        child("c"),
    ]));
    let mut fragment = Fragment::new(0);
    fragment.files = vec![
        sized("k.lance", vec![0, 1, 2], 100),
        sized("m1.lance", vec![1, 3], 10),
        sized("m2.lance", vec![4], 10),
        sized("m3.lance", vec![5], 10),
    ];
    assert_eq!(
        runtime::repack::plan_fragment_repack(&schema, &fragment, 4, 2),
        Some(vec![vec![1, 4, 5]])
    );
}
