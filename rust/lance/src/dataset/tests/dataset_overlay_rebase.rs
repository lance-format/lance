// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A data overlay committed at a pinned read version lands over later
//! compactions, row moves, and deletes without recomputing its values, and an
//! overlay that declares its input fields conflicts only on the rows whose
//! inputs changed.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{
    ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StructArray, UInt64Array,
};
use arrow_schema::{DataType, Field as ArrowField};
use futures::stream;
use lance_core::ROW_ADDR;
use lance_core::datatypes::Schema as LanceSchema;
use lance_core::utils::address::RowAddress;
use lance_file::version::LanceFileVersion;
use lance_table::transaction::{DataOverlayGroup, DataOverlayRebase};
use lance_table_runtime::write::AppliedDeletions;
use roaring::RoaringTreemap;
use rstest::rstest;

use crate::Dataset;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::transaction::{Operation, UpdateMode};
use crate::dataset::{
    MergeInsertBuilder, MergeInsertWriteMode, UpdateBuilder, WhenMatched, WhenNotMatched,
    WriteDestination, WriteParams,
};

/// Three four-row fragments: `id` = 0..12, `val` = id * 10, `tag` = id * 100,
/// and `src` = id, the column an enrichment job reads.
async fn dataset(stable_row_ids: bool) -> Dataset {
    let batch = arrow_array::record_batch!(
        ("id", Int32, (0..12).collect::<Vec<_>>()),
        ("val", Int32, (0..12).map(|v| v * 10).collect::<Vec<_>>()),
        ("tag", Int32, (0..12).map(|v| v * 100).collect::<Vec<_>>()),
        ("src", Int32, (0..12).collect::<Vec<_>>())
    )
    .unwrap();
    let schema = batch.schema();
    let params = WriteParams {
        max_rows_per_file: 4,
        max_rows_per_group: 4,
        enable_stable_row_ids: stable_row_ids,
        ..Default::default()
    };
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(params),
    )
    .await
    .unwrap()
}

fn addr(fragment_id: u32, offset: u32) -> u64 {
    u64::from(RowAddress::new_from_parts(fragment_id, offset))
}

/// The address of `id` in the freshly written dataset.
fn addr_of(id: i32) -> u64 {
    addr((id / 4) as u32, (id % 4) as u32)
}

fn treemap(addrs: &[u64]) -> RoaringTreemap {
    addrs.iter().copied().collect()
}

/// The enrichment job: computes `column` = 1000 + id for `ids` against the
/// pinned `dataset` and stages it as overlays, counting each run in `calls`.
async fn run_job(
    dataset: &Dataset,
    column: &str,
    ids: &[i32],
    calls: &AtomicUsize,
) -> Vec<DataOverlayGroup> {
    calls.fetch_add(1, Ordering::SeqCst);
    let mut by_fragment: HashMap<u32, Vec<i32>> = HashMap::new();
    for &id in ids {
        by_fragment.entry((id / 4) as u32).or_default().push(id);
    }
    let schema = dataset
        .schema()
        .project_by_ids(&[dataset.schema().field(column).unwrap().id], true);
    let mut fragment_ids = by_fragment.keys().copied().collect::<Vec<_>>();
    fragment_ids.sort_unstable();
    let mut groups = Vec::new();
    for fragment_id in fragment_ids {
        let ids = &by_fragment[&fragment_id];
        let mut writer = dataset
            .get_fragment(fragment_id as usize)
            .unwrap()
            .write_overlay(&schema)
            .await
            .unwrap();
        writer
            .write_batch(&overlay_batch(column, ids, |id| 1000 + id))
            .await
            .unwrap();
        groups.push(writer.finish().await.unwrap().unwrap());
    }
    groups
}

fn overlay_batch(column: &str, ids: &[i32], value: impl Fn(i32) -> i32) -> RecordBatch {
    let addrs: ArrayRef = Arc::new(UInt64Array::from(
        ids.iter().map(|&id| addr_of(id)).collect::<Vec<_>>(),
    ));
    let values: ArrayRef = Arc::new(Int32Array::from(
        ids.iter().map(|&id| value(id)).collect::<Vec<_>>(),
    ));
    RecordBatch::try_from_iter_with_nullable([(ROW_ADDR, addrs, true), (column, values, true)])
        .unwrap()
}

async fn commit_overlay(
    pinned: &Dataset,
    groups: Vec<DataOverlayGroup>,
    input_fields: Vec<i32>,
) -> crate::Result<Dataset> {
    Dataset::commit(
        WriteDestination::Dataset(Arc::new(pinned.clone())),
        Operation::DataOverlay {
            groups,
            input_fields,
            rebase: None,
        },
        Some(pinned.version().version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
}

/// The committed overlay transaction's groups and rebase.
async fn committed(dataset: &Dataset) -> (Vec<DataOverlayGroup>, Option<DataOverlayRebase>) {
    let transaction = dataset.read_transaction().await.unwrap().unwrap();
    let Operation::DataOverlay { groups, rebase, .. } = transaction.operation else {
        panic!("expected a DataOverlay, got {}", transaction.operation);
    };
    (groups, rebase.map(|rebase| *rebase))
}

/// `id -> (val, tag)` for every live row.
async fn rows(dataset: &Dataset) -> HashMap<i32, (i32, i32)> {
    let batch = dataset
        .scan()
        .project(&["id", "val", "tag"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let column = |name: &str| batch[name].as_primitive::<Int32Type>().clone();
    let (ids, vals, tags) = (column("id"), column("val"), column("tag"));
    (0..batch.num_rows())
        .map(|i| (ids.value(i), (vals.value(i), tags.value(i))))
        .collect()
}

fn field_id(dataset: &Dataset, name: &str) -> i32 {
    dataset.schema().field(name).unwrap().id
}

async fn compact_all(dataset: &mut Dataset, defer_index_remap: bool) {
    compact_files(
        dataset,
        CompactionOptions {
            target_rows_per_fragment: 1_000,
            defer_index_remap,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
}

#[rstest]
#[case::ordered_rule(false, false)]
#[case::reuse_index(false, true)]
#[case::stable_row_ids(true, false)]
#[tokio::test]
async fn test_overlay_follows_rows_through_compaction(
    #[case] stable_row_ids: bool,
    #[case] defer_index_remap: bool,
) {
    let pinned = dataset(stable_row_ids).await;
    let calls = AtomicUsize::new(0);
    let groups = run_job(&pinned, "val", &[0, 2, 3, 5, 7, 9], &calls).await;

    // Underneath the job: delete a covered row, compact every fragment into
    // one, then delete another covered row at its new address.
    let mut latest = pinned.clone();
    latest.delete("id = 3").await.unwrap();
    compact_all(&mut latest, defer_index_remap).await;
    assert_eq!(latest.get_fragments().len(), 1);
    latest.delete("id = 9").await.unwrap();

    let dataset = commit_overlay(&pinned, groups, vec![]).await.unwrap();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "the job must not run again"
    );

    let rows = rows(&dataset).await;
    assert_eq!(rows.len(), 10);
    for id in [0, 2, 5, 7] {
        assert_eq!(rows[&id], (1000 + id, id * 100), "row {id}");
    }
    for id in [1, 4, 6, 8, 10, 11] {
        assert_eq!(rows[&id], (id * 10, id * 100), "row {id}");
    }

    let (groups, rebase) = committed(&dataset).await;
    let new_fragment = dataset.get_fragments()[0].id() as u64;
    assert!(groups.iter().all(|group| group.fragment_id == new_fragment));
    let rebase = rebase.expect("a rebased commit records its rebase");
    assert_eq!(rebase.read_version, pinned.version().version);
    assert_eq!(rebase.rows_translated, 4);
    assert_eq!(rebase.deleted_rows, treemap(&[addr_of(3), addr_of(9)]));
    assert!(rebase.replaced_rows.is_empty());
    assert!(rebase.conflicting_rows.is_empty());
    assert!(rebase.bytes_written > 0);
}

#[rstest]
#[case::ordered_rule(false)]
#[case::stable_row_ids(true)]
#[tokio::test]
async fn test_overlay_follows_rows_through_chained_compactions(#[case] stable_row_ids: bool) {
    let pinned = dataset(stable_row_ids).await;
    let calls = AtomicUsize::new(0);
    let groups = run_job(&pinned, "val", &[1, 6, 11], &calls).await;

    // The second compaction consumes the fragment the first one wrote.
    let mut latest = pinned.clone();
    compact_all(&mut latest, false).await;
    let appended = arrow_array::record_batch!(
        ("id", Int32, [12, 13]),
        ("val", Int32, [120, 130]),
        ("tag", Int32, [1200, 1300]),
        ("src", Int32, [12, 13])
    )
    .unwrap();
    let schema = appended.schema();
    latest
        .append(RecordBatchIterator::new(vec![Ok(appended)], schema), None)
        .await
        .unwrap();
    compact_all(&mut latest, false).await;
    assert_eq!(latest.get_fragments().len(), 1);

    let dataset = commit_overlay(&pinned, groups, vec![]).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let rows = rows(&dataset).await;
    assert_eq!(rows.len(), 14);
    for id in 0..14 {
        let val = if [1, 6, 11].contains(&id) {
            1000 + id
        } else {
            id * 10
        };
        assert_eq!(rows[&id].0, val, "row {id}");
    }
    let rebase = committed(&dataset).await.1.unwrap();
    assert_eq!(rebase.rows_translated, 3);
    assert!(rebase.deleted_rows.is_empty());
}

#[tokio::test]
async fn test_stacked_and_sparse_overlays_follow_compaction() {
    let pinned = dataset(false).await;
    let schema = pinned
        .schema()
        .project_by_ids(&[field_id(&pinned, "val"), field_id(&pinned, "tag")], true);
    let fragment = pinned.get_fragment(0).unwrap();

    // Older overlay: val and tag on ids 0..3. Newer overlay: val on id 1 and
    // tag on ids 2 and 3, so it is sparse and overrides part of the older one.
    let mut older = fragment.write_overlay(&schema).await.unwrap();
    older
        .write_batch(&overlay_batch("val", &[0, 1, 2], |id| 1000 + id))
        .await
        .unwrap();
    older
        .write_batch(&overlay_batch("tag", &[0, 1, 2], |id| 2000 + id))
        .await
        .unwrap();
    let mut newer = fragment.write_overlay(&schema).await.unwrap();
    newer
        .write_batch(&overlay_batch("val", &[1], |id| 3000 + id))
        .await
        .unwrap();
    newer
        .write_batch(&overlay_batch("tag", &[2, 3], |id| 4000 + id))
        .await
        .unwrap();
    let mut group = older.finish().await.unwrap().unwrap();
    group
        .overlays
        .extend(newer.finish().await.unwrap().unwrap().overlays);

    let mut latest = pinned.clone();
    compact_all(&mut latest, false).await;

    let dataset = commit_overlay(&pinned, vec![group], vec![]).await.unwrap();
    let rows = rows(&dataset).await;
    assert_eq!(rows[&0], (1000, 2000));
    assert_eq!(rows[&1], (3001, 2001));
    assert_eq!(rows[&2], (1002, 4002));
    assert_eq!(rows[&3], (30, 4003));
    assert_eq!(rows[&4], (40, 400));

    let (groups, rebase) = committed(&dataset).await;
    assert_eq!(groups.len(), 2, "each overlay file is rebuilt in order");
    assert_eq!(rebase.unwrap().rows_translated, 4);
}

/// How a row the overlay covers is replaced by a newer version of it.
#[derive(Debug, Clone, Copy)]
enum RowMove {
    Update,
    Upsert,
}

async fn move_row(dataset: &Dataset, how: RowMove, id: i32) -> Dataset {
    let dataset = Arc::new(dataset.clone());
    match how {
        RowMove::Update => UpdateBuilder::new(dataset)
            .update_where(&format!("id = {id}"))
            .unwrap()
            .set("tag", "-1")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone(),
        RowMove::Upsert => {
            let source = arrow_array::record_batch!(
                ("id", Int32, [id]),
                ("val", Int32, [-5]),
                ("tag", Int32, [-1]),
                ("src", Int32, [id])
            )
            .unwrap();
            let schema = source.schema();
            let (dataset, _) = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()])
                .unwrap()
                .when_matched(WhenMatched::UpdateAll)
                .when_not_matched(WhenNotMatched::InsertAll)
                .try_build()
                .unwrap()
                .execute_reader(Box::new(RecordBatchIterator::new(vec![Ok(source)], schema)))
                .await
                .unwrap();
            dataset.as_ref().clone()
        }
    }
}

#[rstest]
#[case::update(RowMove::Update)]
#[case::upsert(RowMove::Upsert)]
#[tokio::test]
async fn test_replaced_rows_are_dropped_and_reported(#[case] how: RowMove) {
    let pinned = dataset(false).await;
    let calls = AtomicUsize::new(0);
    let groups = run_job(&pinned, "val", &[1, 2, 5], &calls).await;
    move_row(&pinned, how, 2).await;

    let dataset = commit_overlay(&pinned, groups, vec![]).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let rows = rows(&dataset).await;
    assert_eq!(rows[&1].0, 1001);
    assert_eq!(rows[&5].0, 1005);
    // The new row outranks the overlay value given to the old one.
    let replaced_val = match how {
        RowMove::Update => 20,
        RowMove::Upsert => -5,
    };
    assert_eq!(rows[&2], (replaced_val, -1));

    let rebase = committed(&dataset).await.1.unwrap();
    assert_eq!(rebase.replaced_rows, treemap(&[addr_of(2)]));
    assert!(rebase.deleted_rows.is_empty());
    assert!(rebase.conflicting_rows.is_empty());
    assert_eq!(rebase.rows_translated, 0);
}

/// How a commit moves a covered row on a table with stable row ids.
#[derive(Debug, Clone, Copy)]
enum StableMove {
    /// An update that assigns `tag` only.
    Partial,
    /// An update that assigns `src` only, the job's input.
    PartialInput,
    /// An update that assigns every field.
    EveryField,
    /// A merge insert that updates the whole row.
    Upsert,
    /// A row-moving update whose commit does not say which fields it assigned.
    Unrecorded,
}

async fn update_row(dataset: &Dataset, id: i32, assignments: &[(&str, &str)]) {
    let mut builder = UpdateBuilder::new(Arc::new(dataset.clone()))
        .update_where(&format!("id = {id}"))
        .unwrap();
    for (column, value) in assignments {
        builder = builder.set(*column, value).unwrap();
    }
    builder.build().unwrap().execute().await.unwrap();
}

async fn move_row_with_stable_ids(dataset: &Dataset, how: StableMove, id: i32) {
    match how {
        StableMove::Partial => update_row(dataset, id, &[("tag", "-1")]).await,
        StableMove::PartialInput => update_row(dataset, id, &[("src", "-2")]).await,
        StableMove::EveryField => {
            let id_value = id.to_string();
            let assignments = [
                ("id", id_value.as_str()),
                ("val", "-7"),
                ("tag", "-1"),
                ("src", "-2"),
            ];
            update_row(dataset, id, &assignments).await;
        }
        StableMove::Upsert => {
            move_row(dataset, RowMove::Upsert, id).await;
        }
        StableMove::Unrecorded => {
            let uncommitted = UpdateBuilder::new(Arc::new(dataset.clone()))
                .update_where(&format!("id = {id}"))
                .unwrap()
                .set("tag", "-1")
                .unwrap()
                .build()
                .unwrap()
                .execute_uncommitted()
                .await
                .unwrap();
            let AppliedDeletions {
                updated_fragments,
                removed_fragment_ids,
            } = uncommitted
                .deletions
                .into_applied_deletions(dataset.table_view())
                .unwrap();
            Dataset::commit(
                WriteDestination::Dataset(Arc::new(dataset.clone())),
                Operation::Update {
                    removed_fragment_ids,
                    updated_fragments,
                    new_fragments: uncommitted.new_fragments,
                    fields_modified: vec![],
                    mem_wal_dir_id: None,
                    compacted_sstables: Vec::new(),
                    fields_for_preserving_frag_bitmap: vec![],
                    update_mode: Some(UpdateMode::RewriteRows),
                    inserted_rows_filter: None,
                    updated_fragment_offsets: None,
                },
                Some(dataset.version().version),
                None,
                None,
                Arc::new(Default::default()),
                false,
            )
            .await
            .unwrap();
        }
    }
}

/// What a rebase does with a covered row a commit moved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MovedRow {
    Followed,
    Replaced,
    Conflicting,
}

/// On a table with stable row ids, an update that assigned only some fields
/// moves the row under its row id: the overlay follows it and keeps its own
/// cells. A move that rewrote every field, or did not say which, replaces the
/// row; with declared inputs, a move conflicts when it replaced the row or
/// assigned an input. Without stable row ids every move replaces the row (see
/// `test_replaced_rows_are_dropped_and_reported`).
#[rstest]
#[case::partial(StableMove::Partial, false, false, MovedRow::Followed)]
#[case::partial_then_compaction(StableMove::Partial, false, true, MovedRow::Followed)]
#[case::partial_other_than_inputs(StableMove::Partial, true, false, MovedRow::Followed)]
#[case::partial_undeclared_input(StableMove::PartialInput, false, false, MovedRow::Followed)]
#[case::partial_input(StableMove::PartialInput, true, false, MovedRow::Conflicting)]
#[case::every_field(StableMove::EveryField, false, false, MovedRow::Replaced)]
#[case::every_field_with_inputs(StableMove::EveryField, true, false, MovedRow::Conflicting)]
#[case::upsert(StableMove::Upsert, false, false, MovedRow::Replaced)]
#[case::upsert_with_inputs(StableMove::Upsert, true, false, MovedRow::Conflicting)]
#[case::unrecorded(StableMove::Unrecorded, false, false, MovedRow::Replaced)]
#[tokio::test]
async fn test_row_moves_with_stable_row_ids(
    #[case] how: StableMove,
    #[case] declare_inputs: bool,
    #[case] then_compact: bool,
    #[case] expected: MovedRow,
) {
    let pinned = dataset(true).await;
    let calls = AtomicUsize::new(0);
    let groups = run_job(&pinned, "val", &[1, 2, 5], &calls).await;
    move_row_with_stable_ids(&pinned, how, 2).await;
    if then_compact {
        let mut latest = pinned.clone();
        latest.checkout_latest().await.unwrap();
        compact_all(&mut latest, false).await;
    }
    let inputs = if declare_inputs {
        vec![field_id(&pinned, "src")]
    } else {
        vec![]
    };

    let dataset = commit_overlay(&pinned, groups, inputs).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let rows = rows(&dataset).await;
    assert_eq!(rows[&1].0, 1001);
    assert_eq!(rows[&5].0, 1005);
    let moved_val = match how {
        StableMove::EveryField => -7,
        StableMove::Upsert => -5,
        _ => 20,
    };
    let moved_tag = match how {
        StableMove::PartialInput => 200,
        _ => -1,
    };
    let rebase = committed(&dataset).await.1.unwrap();
    assert!(rebase.deleted_rows.is_empty());
    match expected {
        MovedRow::Followed => {
            // The moved row keeps the overlay's value and the update's others.
            assert_eq!(rows[&2], (1002, moved_tag));
            assert!(rebase.replaced_rows.is_empty());
            assert!(rebase.conflicting_rows.is_empty());
            assert!(
                rebase
                    .moved_rows
                    .values()
                    .any(|&origin| origin == addr_of(2))
            );
        }
        MovedRow::Replaced => {
            assert_eq!(rows[&2], (moved_val, moved_tag));
            assert_eq!(rebase.replaced_rows, treemap(&[addr_of(2)]));
            assert!(rebase.conflicting_rows.is_empty());
        }
        MovedRow::Conflicting => {
            assert_eq!(rows[&2], (moved_val, moved_tag));
            assert_eq!(rebase.conflicting_rows, treemap(&[addr_of(2)]));
            assert!(rebase.replaced_rows.is_empty());
        }
    }
}

#[tokio::test]
async fn test_rows_deleted_by_merge_insert_are_reported() {
    let pinned = dataset(false).await;
    let calls = AtomicUsize::new(0);
    let groups = run_job(&pinned, "val", &[1, 2], &calls).await;
    let source = arrow_array::record_batch!(("id", Int32, [2])).unwrap();
    let schema = source.schema();
    MergeInsertBuilder::try_new(Arc::new(pinned.clone()), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(vec![Ok(source)], schema)))
        .await
        .unwrap();

    let dataset = commit_overlay(&pinned, groups, vec![field_id(&pinned, "src")])
        .await
        .unwrap();
    let rows = rows(&dataset).await;
    assert!(!rows.contains_key(&2));
    assert_eq!(rows[&1].0, 1001);
    let rebase = committed(&dataset).await.1.unwrap();
    assert_eq!(rebase.deleted_rows, treemap(&[addr_of(2)]));
    assert!(rebase.replaced_rows.is_empty());
    assert!(rebase.conflicting_rows.is_empty());
}

fn nested_column(a: Vec<i32>) -> ArrayRef {
    let b = a.iter().map(|v| v * 10).collect::<Vec<_>>();
    let field = |name| Arc::new(ArrowField::new(name, DataType::Int32, true));
    Arc::new(StructArray::new(
        vec![field("a"), field("b")].into(),
        vec![
            Arc::new(Int32Array::from(a)) as ArrayRef,
            Arc::new(Int32Array::from(b)) as ArrayRef,
        ],
        None,
    ))
}

/// An overlay file holding a whole struct column lists the struct's leaves,
/// not the struct itself. Rebased over an ordered compaction, its values still
/// follow the rows they were staged for, next to a plain column in the same
/// file.
#[rstest]
#[case::default_format(None)]
#[case::v2_1(Some(LanceFileVersion::V2_1))]
#[tokio::test]
async fn test_struct_overlay_follows_rows_through_compaction(
    #[case] data_storage_version: Option<LanceFileVersion>,
) {
    let ids = (0..12).collect::<Vec<i32>>();
    let base = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from(ids.clone())) as ArrayRef),
        (
            "val",
            Arc::new(Int32Array::from(
                ids.iter().map(|id| id * 10).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        ("nested", nested_column(ids)),
    ])
    .unwrap();
    let pinned = Dataset::write(
        RecordBatchIterator::new(vec![Ok(base.clone())], base.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            max_rows_per_group: 4,
            data_storage_version,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let projection = pinned.schema().project(&["val", "nested"]).unwrap();
    let stage = |id: i32, column: &str, values: ArrayRef| {
        let addrs: ArrayRef = Arc::new(UInt64Array::from(vec![addr_of(id)]));
        RecordBatch::try_from_iter_with_nullable([(ROW_ADDR, addrs, true), (column, values, true)])
            .unwrap()
    };
    let mut groups = Vec::new();
    for (fragment_id, batches) in [
        (
            0,
            vec![
                stage(1, "val", Arc::new(Int32Array::from(vec![1001]))),
                stage(2, "nested", nested_column(vec![-2])),
            ],
        ),
        (1, vec![stage(5, "nested", nested_column(vec![-5]))]),
    ] {
        let mut writer = pinned
            .get_fragment(fragment_id)
            .unwrap()
            .write_overlay(&projection)
            .await
            .unwrap();
        for batch in &batches {
            writer.write_batch(batch).await.unwrap();
        }
        groups.push(writer.finish().await.unwrap().unwrap());
    }
    // Shift every later row: delete row 0, then compact everything.
    let mut latest = pinned.clone();
    latest.delete("id = 0").await.unwrap();
    compact_all(&mut latest, false).await;

    let dataset = commit_overlay(&pinned, groups, vec![]).await.unwrap();
    let rebase = committed(&dataset).await.1.unwrap();
    assert_eq!(rebase.rows_translated, 3);
    assert!(rebase.conflicting_rows.is_empty());
    let batch = dataset
        .scan()
        .project(&["id", "val", "nested"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids = batch["id"].as_primitive::<Int32Type>();
    let vals = batch["val"].as_primitive::<Int32Type>();
    let nested = batch["nested"].as_struct();
    let (a, b) = (
        nested.column(0).as_primitive::<Int32Type>(),
        nested.column(1).as_primitive::<Int32Type>(),
    );
    for i in 0..batch.num_rows() {
        let id = ids.value(i);
        let expected_val = if id == 1 { 1001 } else { id * 10 };
        let expected_a = match id {
            2 => -2,
            5 => -5,
            _ => id,
        };
        assert_eq!(vals.value(i), expected_val, "val of row {id}");
        assert_eq!(a.value(i), expected_a, "nested.a of row {id}");
        assert_eq!(b.value(i), expected_a * 10, "nested.b of row {id}");
    }
}

/// Dropping a child of a declared struct input changes the input: the rows
/// the overlay covers conflict, judged by the struct's fields at the read
/// version.
#[tokio::test]
async fn test_dropping_a_child_of_a_struct_input_conflicts() {
    let nested = StructArray::from(
        arrow_array::record_batch!(("x", Int32, [1, 2]), ("y", Int32, [10, 20])).unwrap(),
    );
    let batch = RecordBatch::try_from_iter([
        ("s", Arc::new(nested) as ArrayRef),
        ("val", Arc::new(Int32Array::from(vec![0, 0])) as ArrayRef),
    ])
    .unwrap();
    let pinned = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let input = field_id(&pinned, "s");
    let projection = pinned.schema().project(&["val"]).unwrap();
    let mut writer = pinned
        .get_fragment(0)
        .unwrap()
        .write_overlay(&projection)
        .await
        .unwrap();
    writer
        .write_batch(&overlay_batch("val", &[0], |_| 999))
        .await
        .unwrap();
    let group = writer.finish().await.unwrap().unwrap();
    let mut latest = pinned.clone();
    latest.drop_columns(&["s.x"]).await.unwrap();

    let dataset = commit_overlay(&pinned, vec![group], vec![input])
        .await
        .unwrap();
    let rebase = committed(&dataset).await.1.unwrap();
    assert_eq!(rebase.conflicting_rows, treemap(&[addr(0, 0)]));
    let vals = dataset
        .scan()
        .project(&["val"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(vals["val"].as_primitive::<Int32Type>().value(0), 0);
}

/// A change to `src`, the column the job's values were computed from.
#[derive(Debug, Clone, Copy)]
enum InputChange {
    Overlay,
    ColumnRewrite,
    RowMove,
    Upsert,
    DataReplacement,
    DropColumn,
}

/// Change `src` of row 2 (or the whole column), committing on top of `pinned`.
async fn change_input(pinned: &Dataset, change: InputChange) {
    match change {
        InputChange::Overlay => {
            let calls = AtomicUsize::new(0);
            let groups = run_job(pinned, "src", &[2], &calls).await;
            commit_overlay(pinned, groups, vec![]).await.unwrap();
        }
        InputChange::ColumnRewrite => {
            let source =
                arrow_array::record_batch!(("id", Int32, [2]), ("src", Int32, [-2])).unwrap();
            let schema = source.schema();
            MergeInsertBuilder::try_new(Arc::new(pinned.clone()), vec!["id".to_string()])
                .unwrap()
                .when_matched(WhenMatched::UpdateAll)
                .when_not_matched(WhenNotMatched::DoNothing)
                .write_mode(MergeInsertWriteMode::RewriteColumns)
                .try_build()
                .unwrap()
                .execute_reader(Box::new(RecordBatchIterator::new(vec![Ok(source)], schema)))
                .await
                .unwrap();
        }
        InputChange::RowMove => {
            move_row(pinned, RowMove::Update, 2).await;
        }
        InputChange::Upsert => {
            move_row(pinned, RowMove::Upsert, 2).await;
        }
        InputChange::DataReplacement => {
            let schema = LanceSchema {
                fields: vec![pinned.schema().field("src").unwrap().clone()],
                metadata: Default::default(),
            };
            let values: ArrayRef = Arc::new(Int32Array::from(vec![0, 1, -2, 3]));
            let batch = RecordBatch::try_from_iter_with_nullable([("src", values, true)]).unwrap();
            let replacement = pinned
                .get_fragment(0)
                .unwrap()
                .write_columns(stream::iter([Ok(batch)]), &schema)
                .await
                .unwrap();
            Dataset::commit(
                WriteDestination::Dataset(Arc::new(pinned.clone())),
                Operation::DataReplacement {
                    replacements: vec![replacement],
                    data_change: true,
                },
                Some(pinned.version().version),
                None,
                None,
                Arc::new(Default::default()),
                false,
            )
            .await
            .unwrap();
        }
        InputChange::DropColumn => {
            let mut dataset = pinned.clone();
            dataset.drop_columns(&["src"]).await.unwrap();
        }
    }
}

#[rstest]
#[case::overlay(InputChange::Overlay, false, &[2])]
// A column rewrite records the rows it updated only on a table with stable
// row ids; otherwise every covered row of the fragment conflicts.
#[case::column_rewrite(InputChange::ColumnRewrite, false, &[1, 2])]
#[case::column_rewrite_stable_row_ids(InputChange::ColumnRewrite, true, &[2])]
#[case::row_move(InputChange::RowMove, false, &[2])]
#[case::upsert(InputChange::Upsert, false, &[2])]
// A data replacement rewrites the input column of the whole fragment.
#[case::data_replacement(InputChange::DataReplacement, false, &[1, 2])]
#[case::drop_column(InputChange::DropColumn, false, &[1, 2, 5])]
#[tokio::test]
async fn test_changed_inputs_conflict_on_their_rows(
    #[case] change: InputChange,
    #[case] stable_row_ids: bool,
    #[case] conflicting: &[i32],
) {
    let pinned = dataset(stable_row_ids).await;
    let calls = AtomicUsize::new(0);
    let groups = run_job(&pinned, "val", &[1, 2, 5], &calls).await;
    change_input(&pinned, change).await;

    let dataset = commit_overlay(&pinned, groups, vec![field_id(&pinned, "src")])
        .await
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let rebase = committed(&dataset).await.1.unwrap();
    assert_eq!(
        rebase.conflicting_rows,
        treemap(
            &conflicting
                .iter()
                .map(|&id| addr_of(id))
                .collect::<Vec<_>>()
        )
    );
    assert!(rebase.replaced_rows.is_empty());

    // Conflicting rows keep their earlier values; the rest commit.
    let rows = rows(&dataset).await;
    for id in [1, 2, 5] {
        let expected = if conflicting.contains(&id) {
            if id == 2 && matches!(change, InputChange::Upsert) {
                -5
            } else {
                id * 10
            }
        } else {
            1000 + id
        };
        assert_eq!(rows[&id].0, expected, "row {id}");
    }
}

/// How a commit underneath the job leaves its inputs alone.
#[derive(Debug, Clone, Copy)]
enum UnrelatedChange {
    OtherField,
    OtherRow,
}

#[rstest]
#[case::other_field(UnrelatedChange::OtherField)]
#[case::other_row(UnrelatedChange::OtherRow)]
#[tokio::test]
async fn test_unrelated_changes_do_not_conflict(#[case] change: UnrelatedChange) {
    let pinned = dataset(false).await;
    let calls = AtomicUsize::new(0);
    let groups = run_job(&pinned, "val", &[1, 2, 5], &calls).await;
    let other_calls = AtomicUsize::new(0);
    let other = match change {
        // An overlay of `tag` on the same rows.
        UnrelatedChange::OtherField => run_job(&pinned, "tag", &[1, 2, 5], &other_calls).await,
        // An overlay of `src` on a row the job did not cover.
        UnrelatedChange::OtherRow => run_job(&pinned, "src", &[3], &other_calls).await,
    };
    commit_overlay(&pinned, other, vec![]).await.unwrap();

    let dataset = commit_overlay(&pinned, groups, vec![field_id(&pinned, "src")])
        .await
        .unwrap();
    assert!(committed(&dataset).await.1.is_none(), "nothing to rebase");
    let rows = rows(&dataset).await;
    for id in [1, 2, 5] {
        assert_eq!(rows[&id].0, 1000 + id, "row {id}");
    }
}
