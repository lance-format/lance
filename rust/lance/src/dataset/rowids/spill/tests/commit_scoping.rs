// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::transaction::{
    DataOverlayGroup, Transaction, UpdateMode, UpdatedFragmentOffsets,
};
use crate::dataset::{CommitBuilder, DatasetBuilder, InsertBuilder, UncommittedMergeInsert};
use crate::session::Session;
use arrow_array::record_batch;
use lance_core::ROW_ADDR;
use lance_core::utils::address::RowAddress;
use lance_table::rowids::write_row_ids;
use roaring::RoaringBitmap;

const REWRITTEN: i32 = 46;
const OVERLAID: i32 = 47;

async fn spilled_parent(uri: &str) -> Dataset {
    let mut dataset = appended_dataset_with(uri, 6, 8, UserColumns::WithTwoCopies, None).await;
    spill_everything(&mut dataset).await;
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 16,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(dataset.manifest.fragments.len() > 1);
    assert!(dataset.manifest.fragments.iter().all(|fragment| {
        fragment.deletion_file.is_none()
            && matches!(fragment.row_id_meta, Some(RowIdMeta::Column))
            && matches!(
                fragment.created_at_version_meta,
                Some(RowDatasetVersionMeta::Column)
            )
            && matches!(
                fragment.last_updated_at_version_meta,
                Some(RowDatasetVersionMeta::Column)
            )
    }));
    // A small output fragment supplies inline IDs, even though its parent's
    // lineage sequences live in files.
    dataset
        .update_config([(INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "1000000")])
        .await
        .unwrap();
    dataset
}

async fn fresh_parent(uri: &str) -> Dataset {
    DatasetBuilder::from_uri(uri)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap()
}

async fn row_address(dataset: &Dataset, key: i32) -> RowAddress {
    let batch = dataset
        .scan()
        .with_row_address()
        .filter(&format!("i = {key}"))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 1);
    RowAddress::from(
        batch[ROW_ADDR]
            .as_primitive::<arrow_array::types::UInt64Type>()
            .value(0),
    )
}

async fn fragment_keys(dataset: &Dataset, id: u64, offsets: &[u32]) -> Vec<i32> {
    let batch = dataset
        .get_fragment(id as usize)
        .unwrap()
        .take(offsets, dataset.schema())
        .await
        .unwrap();
    batch["i"].as_primitive::<Int32Type>().values().to_vec()
}

async fn stage_update(
    dataset: &Dataset,
    key: i32,
    mode: MergeInsertWriteMode,
) -> UncommittedMergeInsert {
    let source = if matches!(mode, MergeInsertWriteMode::RewriteRows) {
        record_batch!(
            ("i", Int32, [key]),
            ("j", Int32, [101]),
            ("k", Int32, [key])
        )
    } else {
        record_batch!(("i", Int32, [key]), ("j", Int32, [101]))
    }
    .unwrap();
    MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["i".to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(mode)
        .try_build()
        .unwrap()
        .execute_uncommitted_batches(vec![source])
        .await
        .unwrap()
}

async fn stage_overlay(dataset: &Dataset, key: i32) -> DataOverlayGroup {
    let addr = row_address(dataset, key).await;
    let schema = dataset
        .schema()
        .project_by_ids(&[dataset.schema().field("k").unwrap().id], true);
    let mut writer = dataset
        .get_fragment(addr.fragment_id() as usize)
        .unwrap()
        .write_overlay(&schema)
        .await
        .unwrap();
    let batch = record_batch!((ROW_ADDR, UInt64, [u64::from(addr)]), ("k", Int32, [102])).unwrap();
    writer.write_batch(&batch).await.unwrap();
    writer.finish().await.unwrap().unwrap()
}

async fn commit_update(dataset: Dataset, staged: UncommittedMergeInsert) -> crate::Result<Dataset> {
    let mut builder = CommitBuilder::new(Arc::new(dataset))
        .with_inserted_row_count(staged.stats.num_inserted_rows);
    if let Some(affected_rows) = staged.affected_rows {
        builder = builder.with_affected_rows(affected_rows);
    }
    builder.execute(staged.transaction).await
}

async fn assert_column_value(dataset: &Dataset, key: i32, column: &str, expected: i32) {
    let batch = dataset
        .scan()
        .project(&[column])
        .unwrap()
        .filter(&format!("i = {key}"))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(batch[column].as_primitive::<Int32Type>().value(0), expected);
}

#[rstest]
#[case::legacy_rows(Some(MergeInsertWriteMode::RewriteRows))]
#[case::column_offsets(Some(MergeInsertWriteMode::RewriteColumns))]
#[case::overlay_groups(None)]
#[tokio::test]
async fn commit_lineage_reads_only_touched_fragment(#[case] mode: Option<MergeInsertWriteMode>) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dataset = spilled_parent(uri).await;
    let before = by_key(&collect_rows(&dataset).await);
    let target = dataset
        .manifest
        .fragments
        .iter()
        .map(|f| f.id)
        .max()
        .unwrap();
    let keys = fragment_keys(&dataset, target, &[0, 1]).await;
    let (rewritten, overlaid) = (keys[0], keys[1]);

    let (transaction, selected_keys) = if let Some(mode) = mode {
        let staged = stage_update(&dataset, rewritten, mode).await;
        let Operation::Update {
            new_fragments,
            updated_fragments,
            updated_fragment_offsets,
            ..
        } = &staged.transaction.operation
        else {
            panic!("expected Update");
        };
        assert_eq!(
            updated_fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
            [target]
        );
        if matches!(mode, MergeInsertWriteMode::RewriteRows) {
            assert!(matches!(
                new_fragments[0].row_id_meta,
                Some(RowIdMeta::Inline(_))
            ));
            assert!(updated_fragment_offsets.is_none());
        } else {
            assert!(new_fragments.is_empty());
            assert_eq!(
                updated_fragment_offsets.as_ref().unwrap().0[&target].len(),
                1
            );
        }
        (staged.transaction, vec![rewritten])
    } else {
        let groups = vec![
            stage_overlay(&dataset, rewritten).await,
            stage_overlay(&dataset, overlaid).await,
        ];
        assert!(groups.iter().all(|group| group.fragment_id == target));
        (
            Transaction::new(
                dataset.version().version,
                Operation::DataOverlay { groups },
                None,
            ),
            keys,
        )
    };
    let required_field = if matches!(mode, Some(MergeInsertWriteMode::RewriteRows)) {
        ROW_ID_FIELD_ID
    } else {
        ROW_LAST_UPDATED_AT_VERSION_FIELD_ID
    };
    let parent = fresh_parent(uri).await;
    let store = parent.object_store(None).await.unwrap();
    store.io_stats_incremental();
    let result = CommitBuilder::new(Arc::new(parent))
        .execute(transaction)
        .await
        .unwrap();
    let stats = store.io_stats_incremental();
    for fragment in dataset.manifest.fragments.iter() {
        let carrier = fragment.row_lineage_file(required_field).unwrap().unwrap();
        let read_carrier = stats.requests.iter().any(|request| {
            request.path.filename() == Some(carrier.path.as_str()) && request.range.is_some()
        });
        assert_eq!(
            read_carrier,
            fragment.id == target,
            "fragment {}, I/O {:?}",
            fragment.id,
            stats.requests
        );
    }
    let mut expected = before;
    for key in selected_keys {
        expected.get_mut(&key).unwrap().2 = result.version().version;
    }
    assert_eq!(by_key(&collect_rows(&result).await), expected);
}

#[tokio::test]
async fn legacy_commit_stops_after_proving_early_source_with_tombstones() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut dataset = spilled_parent(uri).await;
    let fragment_ids = dataset.manifest.fragments.iter().map(|f| f.id);
    let source_id = fragment_ids.clone().min().unwrap();
    let later_id = fragment_ids.max().unwrap();
    assert!(source_id < later_id);
    let key = fragment_keys(&dataset, source_id, &[0]).await[0];
    let deleted_key = fragment_keys(&dataset, later_id, &[0]).await[0];
    dataset.delete(&format!("i = {deleted_key}")).await.unwrap();
    assert!(
        dataset
            .manifest
            .fragment_by_id(later_id)
            .unwrap()
            .deletion_file
            .is_some()
    );
    let mut expected = by_key(&collect_rows(&dataset).await);
    assert!(!expected.contains_key(&deleted_key));

    let staged = stage_update(&dataset, key, MergeInsertWriteMode::RewriteRows).await;
    let Operation::Update {
        new_fragments,
        updated_fragments,
        removed_fragment_ids,
        ..
    } = &staged.transaction.operation
    else {
        panic!("expected Update");
    };
    assert!(removed_fragment_ids.is_empty());
    assert!(matches!(updated_fragments.as_slice(), [fragment] if fragment.id == source_id));
    assert!(matches!(
        new_fragments.as_slice(),
        [fragment] if matches!(fragment.row_id_meta, Some(RowIdMeta::Inline(_)))
    ));

    let parent = fresh_parent(uri).await;
    let store = parent.object_store(None).await.unwrap();
    store.io_stats_incremental();
    let result = commit_update(parent, staged).await.unwrap();
    let stats = store.io_stats_incremental();
    for fragment in dataset.manifest.fragments.iter() {
        if fragment.id == source_id {
            let row_ids = fragment.row_lineage_file(ROW_ID_FIELD_ID).unwrap().unwrap();
            assert!(stats.requests.iter().any(|request| {
                request.path.filename() == Some(row_ids.path.as_str()) && request.range.is_some()
            }));
        } else {
            for field in fragment.spilled_row_lineage_field_ids() {
                let carrier = fragment.row_lineage_file(field).unwrap().unwrap();
                assert!(
                    stats
                        .requests
                        .iter()
                        .all(|request| request.path.filename() != Some(carrier.path.as_str())),
                    "untouched fragment {} carrier {} had I/O {:?}",
                    fragment.id,
                    carrier.path,
                    stats.requests
                );
            }
        }
    }
    expected.get_mut(&key).unwrap().2 = dataset.version().version + 1;
    assert_eq!(by_key(&collect_rows(&result).await), expected);
}

#[tokio::test]
async fn legacy_commit_finds_tombstoned_source_outside_update_fragments() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut dataset = spilled_parent(uri).await;
    let key = 1;
    let source_id = u64::from(row_address(&dataset, key).await.fragment_id());
    let (row_id, created, _) = by_key(&collect_rows(&dataset).await)[&key];
    dataset.delete("i = 1").await.unwrap();
    let read_version = dataset.version().version;
    let batch = keyed_batch(UserColumns::WithTwoCopies, key..key + 1);
    let params = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };
    let append = InsertBuilder::new(Arc::new(dataset.clone()))
        .with_params(&params)
        .execute_uncommitted_stream(RecordBatchIterator::new(
            [Ok(batch.clone())],
            batch.schema(),
        ))
        .await
        .unwrap();
    let Operation::Append { mut fragments } = append.operation else {
        panic!("expected staged append");
    };
    fragments[0].row_id_meta = Some(RowIdMeta::Inline(
        write_row_ids(&RowIdSequence::from(row_id..row_id + 1)).into(),
    ));
    let transaction = Transaction::new(
        read_version,
        Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![],
            new_fragments: fragments,
            fields_modified: vec![],
            compacted_sstables: vec![],
            mem_wal_dir_id: None,
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: None,
            inserted_rows_filter: None,
            updated_fragment_offsets: None,
        },
        None,
    );
    let carrier = dataset
        .manifest
        .fragment_by_id(source_id)
        .unwrap()
        .row_lineage_file(ROW_CREATED_AT_VERSION_FIELD_ID)
        .unwrap()
        .unwrap();
    let parent = fresh_parent(uri).await;
    let store = parent.object_store(None).await.unwrap();
    store.io_stats_incremental();
    let result = CommitBuilder::new(Arc::new(parent))
        .execute(transaction)
        .await
        .unwrap();
    let stats = store.io_stats_incremental();
    assert!(stats.requests.iter().any(|request| {
        request.path.filename() == Some(carrier.path.as_str()) && request.range.is_some()
    }));
    assert_eq!(
        by_key(&collect_rows(&result).await)[&key],
        (row_id, created, read_version + 1)
    );
    result.validate().await.unwrap();

    // The next rewrite names the live copy's fragment. The existing
    // tombstone must still be considered as the earlier physical source.
    let staged = stage_update(&result, key, MergeInsertWriteMode::RewriteRows).await;
    let parent = fresh_parent(uri).await;
    let store = parent.object_store(None).await.unwrap();
    store.io_stats_incremental();
    let result = commit_update(parent, staged).await.unwrap();
    let stats = store.io_stats_incremental();
    assert!(stats.requests.iter().any(|request| {
        request.path.filename() == Some(carrier.path.as_str()) && request.range.is_some()
    }));
    assert_eq!(
        by_key(&collect_rows(&result).await)[&key],
        (row_id, created, read_version + 2)
    );
}

#[derive(Clone, Copy)]
enum Offsets {
    Present,
    Absent,
    MissingEntry,
    EmptyBitmap,
}

#[rstest]
#[case::present(Offsets::Present, true)]
#[case::absent(Offsets::Absent, true)]
#[case::missing_entry(Offsets::MissingEntry, true)]
#[case::empty_bitmap(Offsets::EmptyBitmap, true)]
#[case::legacy_without_overlap(Offsets::Absent, false)]
#[tokio::test]
async fn column_rewrite_rebase_preserves_overlay_lineage(
    #[case] offsets: Offsets,
    #[case] concurrent_overlay: bool,
) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dataset = spilled_parent(uri).await;
    let mut expected = by_key(&collect_rows(&dataset).await);
    let mut staged = stage_update(&dataset, REWRITTEN, MergeInsertWriteMode::RewriteColumns).await;
    let Operation::Update {
        updated_fragments,
        updated_fragment_offsets,
        ..
    } = &mut staged.transaction.operation
    else {
        panic!("expected Update");
    };
    let target = updated_fragments[0].id;
    match offsets {
        Offsets::Present => {}
        Offsets::Absent => *updated_fragment_offsets = None,
        Offsets::MissingEntry => {
            *updated_fragment_offsets = Some(UpdatedFragmentOffsets::default())
        }
        Offsets::EmptyBitmap => {
            updated_fragment_offsets
                .as_mut()
                .unwrap()
                .0
                .insert(target, RoaringBitmap::new());
        }
    }

    if !concurrent_overlay {
        let rewritten = commit_update(dataset, staged).await.unwrap();
        expected.get_mut(&REWRITTEN).unwrap().2 = rewritten.version().version;
        assert_eq!(by_key(&collect_rows(&rewritten).await), expected);
        assert_column_value(&rewritten, REWRITTEN, "j", 101).await;
        return;
    }

    let group = stage_overlay(&dataset, OVERLAID).await;
    assert_eq!(group.fragment_id, target);
    let overlay = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version().version,
            Operation::DataOverlay {
                groups: vec![group],
            },
            None,
        ))
        .await
        .unwrap();
    expected.get_mut(&OVERLAID).unwrap().2 = overlay.version().version;
    match commit_update(dataset, staged).await {
        Ok(rewritten) => {
            assert!(matches!(offsets, Offsets::Present));
            expected.get_mut(&REWRITTEN).unwrap().2 = rewritten.version().version;
            assert_eq!(by_key(&collect_rows(&rewritten).await), expected);
            assert_column_value(&rewritten, OVERLAID, "k", 102).await;
            assert_column_value(&rewritten, REWRITTEN, "j", 101).await;
        }
        Err(error) => {
            assert!(!matches!(offsets, Offsets::Present));
            assert!(
                matches!(error, Error::RetryableCommitConflict { .. }),
                "{error:?}"
            );
            let latest = fresh_parent(uri).await;
            assert_eq!(latest.version().version, overlay.version().version);
            assert_eq!(by_key(&collect_rows(&latest).await), expected);
            assert_column_value(&latest, OVERLAID, "k", 102).await;
        }
    }
}

#[rstest]
#[case::rewrite_rows(Some(UpdateMode::RewriteRows), false, false)]
#[case::raw_deletion_only(None, false, false)]
#[case::raw_replacement(None, true, false)]
#[case::raw_column_only(None, true, true)]
#[tokio::test]
async fn row_rewrite_rebase_preserves_overlay_lineage(
    #[case] mode: Option<UpdateMode>,
    #[case] replaces_retained_file: bool,
    #[case] no_new_fragments: bool,
) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dataset = spilled_parent(uri).await;
    let mut expected = by_key(&collect_rows(&dataset).await);
    let mut staged = stage_update(&dataset, REWRITTEN, MergeInsertWriteMode::RewriteRows).await;
    let Operation::Update {
        updated_fragments,
        new_fragments,
        update_mode,
        ..
    } = &mut staged.transaction.operation
    else {
        panic!("expected Update");
    };
    let target = updated_fragments[0].id;
    *update_mode = mode;
    if replaces_retained_file {
        let patch = stage_update(&dataset, REWRITTEN, MergeInsertWriteMode::RewriteColumns).await;
        let Operation::Update {
            updated_fragments: mut patches,
            ..
        } = patch.transaction.operation
        else {
            panic!("expected staged replacement");
        };
        assert_eq!(patches[0].id, target);
        if no_new_fragments {
            new_fragments.clear();
            updated_fragments[0] = patches.remove(0);
            staged.affected_rows = None;
        } else {
            updated_fragments[0].files = patches[0].files.clone();
            updated_fragments[0].last_updated_at_version_meta =
                patches[0].last_updated_at_version_meta.clone();
        }
    }
    let mut latest = dataset.clone();
    if !replaces_retained_file {
        assert_eq!(
            u64::from(row_address(&latest, 45).await.fragment_id()),
            target
        );
        latest.delete("i = 45").await.unwrap();
        expected.remove(&45);
    }
    let group = stage_overlay(&latest, OVERLAID).await;
    assert_eq!(group.fragment_id, target);
    let overlay = CommitBuilder::new(Arc::new(latest.clone()))
        .execute(Transaction::new(
            latest.version().version,
            Operation::DataOverlay {
                groups: vec![group],
            },
            None,
        ))
        .await
        .unwrap();

    expected.get_mut(&OVERLAID).unwrap().2 = overlay.version().version;
    if replaces_retained_file {
        let error = commit_update(dataset, staged).await.unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error:?}"
        );
        let latest = fresh_parent(uri).await;
        assert_eq!(latest.version().version, overlay.version().version);
        assert_eq!(by_key(&collect_rows(&latest).await), expected);
        assert_column_value(&latest, OVERLAID, "k", 102).await;
    } else {
        let rewritten = commit_update(dataset, staged).await.unwrap();
        expected.get_mut(&REWRITTEN).unwrap().2 = rewritten.version().version;
        assert_eq!(by_key(&collect_rows(&rewritten).await), expected);
        assert_column_value(&rewritten, OVERLAID, "k", 102).await;
        assert_column_value(&rewritten, REWRITTEN, "j", 101).await;
        rewritten.validate().await.unwrap();
    }
}
