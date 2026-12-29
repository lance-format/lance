// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::{MergeInsertWriteMode, WhenMatched, WhenNotMatched};
use crate::utils::test::{AmbiguousCommitHandler, AmbiguousFailure};
use arrow_array::types::UInt64Type;
use arrow_array::{Array, Int32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use futures::TryStreamExt;
use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY;
use lance_core::{ROW_CREATED_AT_VERSION, ROW_ID, ROW_LAST_UPDATED_AT_VERSION};
use lance_index::scalar::ScalarIndexParams;
use lance_index::{IndexCriteria, IndexType};
use lance_table_runtime::rowids::{
    INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, SPILL_ROW_LINEAGE_CONFIG_KEY,
};
use roaring::RoaringBitmap;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::Ordering;

fn kv_schema(pk: bool) -> Arc<ArrowSchema> {
    let mut id_field = ArrowField::new("id", DataType::Int32, false);
    if pk {
        id_field = id_field.with_metadata(HashMap::from([(
            LANCE_UNENFORCED_PRIMARY_KEY.to_string(),
            "true".to_string(),
        )]));
    }
    Arc::new(ArrowSchema::new(vec![
        id_field,
        ArrowField::new("val", DataType::Utf8, true),
        ArrowField::new("extra", DataType::Int32, true),
    ]))
}

fn kv_batch(pk: bool, rows: &[(i32, Option<&str>, Option<i32>)]) -> RecordBatch {
    let ids = Int32Array::from_iter_values(rows.iter().map(|r| r.0));
    let vals = StringArray::from_iter(rows.iter().map(|r| r.1));
    let extras = Int32Array::from_iter(rows.iter().map(|r| r.2));
    RecordBatch::try_new(
        kv_schema(pk),
        vec![Arc::new(ids), Arc::new(vals), Arc::new(extras)],
    )
    .unwrap()
}

fn partial_kv_batch(rows: &[(i32, Option<&str>)]) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("val", DataType::Utf8, true),
    ]));
    let ids = Int32Array::from_iter_values(rows.iter().map(|r| r.0));
    let vals = StringArray::from_iter(rows.iter().map(|r| r.1));
    RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(vals)]).unwrap()
}

fn partial_extra_id_batch(rows: &[(i32, i32)]) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("extra", DataType::Int32, true),
        ArrowField::new("id", DataType::Int32, false),
    ]));
    let extras = Int32Array::from_iter_values(rows.iter().map(|r| r.0));
    let ids = Int32Array::from_iter_values(rows.iter().map(|r| r.1));
    RecordBatch::try_new(schema, vec![Arc::new(extras), Arc::new(ids)]).unwrap()
}

fn partial_id_extra_batch(rows: &[(i32, i32)]) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("extra", DataType::Int32, true),
    ]));
    let ids = Int32Array::from_iter_values(rows.iter().map(|r| r.0));
    let extras = Int32Array::from_iter_values(rows.iter().map(|r| r.1));
    RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(extras)]).unwrap()
}

fn key_only_id_batch(ids: &[i32]) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        false,
    )]));
    RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(ids.to_vec()))]).unwrap()
}

fn struct_schema() -> Arc<ArrowSchema> {
    use arrow_schema::Fields;
    Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("val", DataType::Utf8, true),
        ArrowField::new(
            "s",
            DataType::Struct(Fields::from(vec![
                ArrowField::new("x", DataType::Int32, true),
                ArrowField::new("y", DataType::Int32, true),
            ])),
            true,
        ),
    ]))
}

fn struct_batch(rows: &[(i32, &str, i32, i32)]) -> RecordBatch {
    use arrow_array::StructArray;
    use arrow_schema::Fields;

    let s_arr = StructArray::new(
        Fields::from(vec![
            ArrowField::new("x", DataType::Int32, true),
            ArrowField::new("y", DataType::Int32, true),
        ]),
        vec![
            Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.2))),
            Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.3))),
        ],
        None,
    );
    RecordBatch::try_new(
        struct_schema(),
        vec![
            Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))),
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.1))),
            Arc::new(s_arr),
        ],
    )
    .unwrap()
}

fn partial_struct_patch(id: i32, sx: i32, sy: i32) -> RecordBatch {
    use arrow_array::StructArray;
    use arrow_schema::Fields;

    let fields = Fields::from(vec![
        ArrowField::new("x", DataType::Int32, true),
        ArrowField::new("y", DataType::Int32, true),
    ]);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("s", DataType::Struct(fields.clone()), true),
    ]));
    let s_arr = StructArray::new(
        fields,
        vec![
            Arc::new(Int32Array::from(vec![sx])),
            Arc::new(Int32Array::from(vec![sy])),
        ],
        None,
    );
    RecordBatch::try_new(
        schema,
        vec![Arc::new(Int32Array::from(vec![id])), Arc::new(s_arr)],
    )
    .unwrap()
}

async fn read_kv_map(dataset: &Dataset) -> BTreeMap<i32, (Option<String>, Option<i32>)> {
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut out = BTreeMap::new();
    for batch in batches {
        let ids = batch["id"].as_primitive::<Int32Type>();
        let vals = batch["val"].as_string::<i32>();
        let extras = batch["extra"].as_primitive::<Int32Type>();
        for i in 0..batch.num_rows() {
            let v = (!vals.is_null(i)).then(|| vals.value(i).to_string());
            let e = (!extras.is_null(i)).then(|| extras.value(i));
            out.insert(ids.value(i), (v, e));
        }
    }
    out
}

async fn read_lineage_by_id(dataset: &Dataset) -> BTreeMap<i32, (u64, u64, u64)> {
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .project(&[
            "id",
            ROW_ID,
            ROW_CREATED_AT_VERSION,
            ROW_LAST_UPDATED_AT_VERSION,
        ])
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut out = BTreeMap::new();
    for batch in batches {
        let ids = batch["id"].as_primitive::<Int32Type>();
        let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>();
        let created = batch[ROW_CREATED_AT_VERSION].as_primitive::<UInt64Type>();
        let updated = batch[ROW_LAST_UPDATED_AT_VERSION].as_primitive::<UInt64Type>();
        for i in 0..batch.num_rows() {
            out.insert(
                ids.value(i),
                (row_ids.value(i), created.value(i), updated.value(i)),
            );
        }
    }
    out
}

#[rstest]
#[tokio::test]
async fn test_staged_merge_insert_single_and_chained_mutations(
    #[values(false, true)] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: stable_row_ids,
            max_rows_per_file: 2,
            ..Default::default()
        })
        .execute(vec![kv_batch(
            true,
            &[
                (1, Some("a1"), Some(10)),
                (2, Some("b1"), Some(20)),
                (3, Some("c1"), Some(30)),
            ],
        )])
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    // Step 1: full-schema upsert updating id=2 and inserting id=4.
    let stats1 = tx
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .execute_batches(vec![kv_batch(
            true,
            &[(2, Some("b2"), Some(200)), (4, Some("d1"), Some(40))],
        )])
        .await
        .unwrap();
    assert_eq!(stats1.num_updated_rows, 1);
    assert_eq!(stats1.num_inserted_rows, 1);

    // Step 2: append row id=5, then run a partial-schema column patch updating both committed
    // (id=1) and newly staged (id=4) rows.
    tx.append(vec![kv_batch(true, &[(5, Some("e1"), Some(50))])])
        .await
        .unwrap();
    let stats2 = tx
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_kv_batch(&[(1, Some("a2")), (4, Some("d2"))])])
        .await
        .unwrap();
    assert_eq!(stats2.num_updated_rows, 2);

    // Step 3: delete committed id=3 and staged id=5 while rewriting/inserting id=6.
    let stats3 = tx
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::InsertAll)
        .execute_batches(vec![kv_batch(
            true,
            &[(3, None, None), (5, None, None), (6, Some("f1"), Some(60))],
        )])
        .await
        .unwrap();
    assert_eq!(stats3.num_deleted_rows, 2);
    assert_eq!(stats3.num_inserted_rows, 1);

    let committed = tx.commit().await.unwrap();
    assert_eq!(committed.version_id(), 2);
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (1, (Some("a2".into()), Some(10))),
            (2, (Some("b2".into()), Some(200))),
            (4, (Some("d2".into()), Some(40))),
            (6, (Some("f1".into()), Some(60))),
        ])
    );
}

#[tokio::test]
async fn test_staged_append_then_merge_insert_use_index_then_scan_and_commit() {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(true, &[(1, Some("v1"), Some(1))])])
        .await
        .unwrap();
    dataset = InsertBuilder::new(Arc::new(dataset))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(true, &[(2, Some("v2"), Some(2))])])
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("id_idx".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append(vec![kv_batch(true, &[(10, Some("v10"), Some(10))])])
        .await
        .unwrap();

    // Indexed merge_insert must observe both indexed committed rows (id=1) and
    // unindexed staged rows (id=10), keeping updates and inserts in separate fragments.
    let stats = tx
        .merge_insert(["id"])
        .unwrap()
        .use_index(true)
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .execute_batches(vec![kv_batch(
            true,
            &[
                (1, Some("v1_new"), Some(11)),
                (10, Some("v10_new"), Some(100)),
                (20, Some("v20"), Some(200)),
            ],
        )])
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 2);
    assert_eq!(stats.num_inserted_rows, 1);

    let scanned = tx.scan().unwrap().try_into_batch().await.unwrap();
    assert_eq!(scanned.num_rows(), 4);

    let committed = tx.commit().await.unwrap();
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (1, (Some("v1_new".into()), Some(11))),
            (2, (Some("v2".into()), Some(2))),
            (10, (Some("v10_new".into()), Some(100))),
            (20, (Some("v20".into()), Some(200))),
        ])
    );

    // Also verify effective index coverage excludes removed fragment 0 while keeping fragment 1
    // (id=2), and indexed point scans return the updated and retained rows accurately.
    let live_bitmap: RoaringBitmap = committed
        .get_fragments()
        .iter()
        .map(|f| f.id() as u32)
        .collect();
    assert!(!live_bitmap.contains(0));
    assert!(live_bitmap.contains(1));
    let idx = committed
        .load_scalar_index(IndexCriteria::default().for_column("id"))
        .await
        .unwrap()
        .unwrap();
    let effective = idx.effective_fragment_bitmap(&live_bitmap).unwrap();
    assert!(!effective.contains(0));
    assert!(effective.contains(1));

    let row1 = committed
        .scan()
        .filter("id = 1")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(row1.num_rows(), 1);
    assert_eq!(
        row1.column_by_name("val")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .value(0),
        "v1_new"
    );
    let row2 = committed
        .scan()
        .filter("id = 2")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(row2.num_rows(), 1);
    assert_eq!(
        row2.column_by_name("val")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .value(0),
        "v2"
    );
}

#[tokio::test]
async fn test_staged_merge_insert_preserves_lineage_across_rebase_and_spilled_lineage() {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(
            true,
            &[(1, Some("init1"), Some(1)), (2, Some("init2"), Some(2))],
        )])
        .await
        .unwrap();

    // Enable lineage spilling and rewrite rows in v2 so fragment has spilled RowLineage columns.
    dataset
        .update_config(HashMap::from([
            (SPILL_ROW_LINEAGE_CONFIG_KEY.to_string(), "true".to_string()),
            (
                INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY.to_string(),
                "0".to_string(),
            ),
        ]))
        .await
        .unwrap();
    MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_batches(vec![kv_batch(true, &[(1, Some("spilled1"), Some(10))])])
        .await
        .unwrap();
    dataset.checkout_latest().await.unwrap();
    let before_lineage = read_lineage_by_id(&dataset).await;
    assert_eq!(before_lineage[&1].1, 1); // created_at preserved at v1
    assert_eq!(before_lineage[&2].1, 1);

    // Allow inline lineage for the staged output so reading spilled committed lineage still rebases.
    dataset
        .update_config(HashMap::from([(
            INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY.to_string(),
            "65536".to_string(),
        )]))
        .await
        .unwrap();

    // Stage a merge_insert (partial column patch + full rewrite) WITHOUT scanning, then race a
    // concurrent disjoint merge_insert before committing so staged tx rebases.
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .execute_batches(vec![kv_batch(
            true,
            &[
                (1, Some("staged_upd"), Some(11)),
                (100, Some("staged_ins"), Some(100)),
            ],
        )])
        .await
        .unwrap();

    // Concurrent disjoint upsert on id=200 lands first.
    let concurrent = MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap();
    concurrent
        .execute_batches(vec![kv_batch(true, &[(200, Some("race_ins"), Some(200))])])
        .await
        .unwrap();

    let committed = tx.commit().await.unwrap();
    let after_lineage = read_lineage_by_id(&committed).await;
    // id=1 kept its original row_id and created_at=1, while last_updated_at got commit version.
    assert_eq!(after_lineage[&1].0, before_lineage[&1].0);
    assert_eq!(after_lineage[&1].1, 1);
    assert_eq!(after_lineage[&1].2, committed.version_id());
    // id=100 inserted on rebase got the commit version for both created_at and last_updated_at.
    assert_eq!(after_lineage[&100].1, committed.version_id());
    assert_eq!(after_lineage[&100].2, committed.version_id());
    assert!(after_lineage.contains_key(&200));

    // When the staged step's own output spills row IDs to RowIdMeta::Column, it pins base
    // version for rebase safety while committing cleanly when uncontended.
    let mut spilled_base = committed;
    spilled_base
        .update_config(HashMap::from([(
            INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY.to_string(),
            "0".to_string(),
        )]))
        .await
        .unwrap();
    let mut tx_spilled = spilled_base.begin_experimental_transaction().await.unwrap();
    tx_spilled
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .execute_batches(vec![kv_batch(true, &[(1, Some("spilled_out"), Some(12))])])
        .await
        .unwrap();
    let committed_spilled = tx_spilled.commit().await.unwrap();
    let spilled_lineage = read_lineage_by_id(&committed_spilled).await;
    assert_eq!(spilled_lineage[&1].0, before_lineage[&1].0);
    assert_eq!(spilled_lineage[&1].1, 1);
    assert_eq!(spilled_lineage[&1].2, committed_spilled.version_id());

    // Partial RewriteColumns patch on a fragment with spilled LastUpdatedAt rebases cleanly
    // over a disjoint concurrent insert by reloading spilled LastUpdatedAt via lineage.rs.
    let mut tx_patch = committed_spilled
        .begin_experimental_transaction()
        .await
        .unwrap();
    tx_patch
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_kv_batch(&[(1, Some("spilled_patch"))])])
        .await
        .unwrap();
    MergeInsertBuilder::try_new(Arc::new(committed_spilled.clone()), vec!["id".into()])
        .unwrap()
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_batches(vec![kv_batch(true, &[(300, Some("z"), Some(300))])])
        .await
        .unwrap();
    let committed_patch = tx_patch.commit().await.unwrap();
    let patch_lineage = read_lineage_by_id(&committed_patch).await;
    assert_eq!(patch_lineage[&1].1, 1);
    assert_eq!(patch_lineage[&1].2, committed_patch.version_id());
    assert_eq!(
        read_kv_map(&committed_patch).await[&300].0.as_deref(),
        Some("z")
    );
}

#[rstest]
#[tokio::test]
async fn test_staged_merge_insert_pk_rebase_and_collision(#[values(false, true)] v2_racer: bool) {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(true, &[(1, Some("base"), Some(1))])])
        .await
        .unwrap();

    // Case 1: disjoint PK inserts commute against both V1 and V2 racers.
    let mut tx1 = dataset.begin_experimental_transaction().await.unwrap();
    tx1.merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .execute_batches(vec![kv_batch(true, &[(10, Some("staged"), Some(10))])])
        .await
        .unwrap();

    if v2_racer {
        let mut racer = dataset.begin_experimental_transaction().await.unwrap();
        racer
            .merge_insert(["id"])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .execute_batches(vec![kv_batch(true, &[(20, Some("v2"), Some(20))])])
            .await
            .unwrap();
        racer.commit().await.unwrap();
    } else {
        MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["id".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
            .execute_batches(vec![kv_batch(true, &[(20, Some("v1"), Some(20))])])
            .await
            .unwrap();
    }

    let committed = tx1.commit().await.unwrap();
    assert!(read_kv_map(&committed).await.contains_key(&10));
    assert!(read_kv_map(&committed).await.contains_key(&20));

    // Case 2: colliding PK insert fails cleanly and reclaims uncommitted files.
    let base_data = list_all_files_rel(dir.as_str(), "data");
    let mut tx2 = committed.begin_experimental_transaction().await.unwrap();
    tx2.merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .execute_batches(vec![kv_batch(true, &[(30, Some("collide_tx"), Some(30))])])
        .await
        .unwrap();
    let staged_files: BTreeSet<String> = list_all_files_rel(dir.as_str(), "data")
        .difference(&base_data)
        .cloned()
        .collect();
    assert!(!staged_files.is_empty());

    if v2_racer {
        let mut racer = committed.begin_experimental_transaction().await.unwrap();
        racer
            .merge_insert(["id"])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .execute_batches(vec![kv_batch(true, &[(30, Some("racer"), Some(30))])])
            .await
            .unwrap();
        racer.commit().await.unwrap();
    } else {
        MergeInsertBuilder::try_new(Arc::new(committed.clone()), vec!["id".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
            .execute_batches(vec![kv_batch(true, &[(30, Some("racer"), Some(30))])])
            .await
            .unwrap();
    }

    let err = tx2
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::CommitConflict { .. } | Error::RetryableCommitConflict { .. }
        ),
        "{err}"
    );
    for rel in staged_files {
        assert!(
            !list_all_files_rel(dir.as_str(), "data").contains(&rel),
            "conflicted file {rel} must be reclaimed on confirmed NotPublished"
        );
    }
}

#[tokio::test]
async fn test_staged_column_patch_disjoint_rebase_and_ambiguous_preservation() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(true, &[(1, Some("a"), Some(10))])])
        .await
        .unwrap();

    // Disjoint column-patch rebase: staged patches column `val`, concurrent writer inserts id=2.
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_kv_batch(&[(1, Some("a2"))])])
        .await
        .unwrap();

    MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["id".into()])
        .unwrap()
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_batches(vec![kv_batch(true, &[(2, Some("b"), Some(20))])])
        .await
        .unwrap();

    let committed = tx.commit().await.unwrap();
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (1, (Some("a2".into()), Some(10))),
            (2, (Some("b".into()), Some(20))),
        ])
    );

    // Ambiguous publication must leave uncommitted artifacts untouched.
    let handler = Arc::new(AmbiguousCommitHandler::default());
    handler.fail_resolve.store(true, Ordering::SeqCst);
    handler.fail_next(AmbiguousFailure::LandAndErrorWithoutVerification);

    let pre_ambig_files = list_all_files_rel(dir.as_str(), "data");
    let mut tx_ambig = committed.begin_experimental_transaction().await.unwrap();
    tx_ambig
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .execute_batches(vec![kv_batch(true, &[(3, Some("c"), Some(30))])])
        .await
        .unwrap();
    let ambig_files: BTreeSet<String> = list_all_files_rel(dir.as_str(), "data")
        .difference(&pre_ambig_files)
        .cloned()
        .collect();
    assert!(!ambig_files.is_empty());

    let err = tx_ambig
        .commit_with()
        .with_commit_handler(handler)
        .execute()
        .await
        .unwrap_err();
    assert!(!matches!(err, Error::CommitConflict { .. }), "{err}");
    let post_ambig_files = list_all_files_rel(dir.as_str(), "data");
    for rel in ambig_files {
        assert!(
            post_ambig_files.contains(&rel),
            "ambiguous publication must preserve artifact {rel}"
        );
    }
}

#[rstest]
#[tokio::test]
async fn test_staged_local_external_deletion_explicit_path(
    #[values(false, true)] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        })
        .execute(vec![kv_batch(true, &[(1, Some("v1"), Some(1))])])
        .await
        .unwrap();
    dataset
        .update_config(HashMap::from([(
            "lance.deletions.inline_max_bytes".to_string(),
            "0".to_string(),
        )]))
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    // Stage an insert into a local fragment, then delete one of its rows via a chained
    // merge_insert: the local fragment uses an external deletion file with an explicit
    // path so rebasing onto a concurrent append still resolves it after fragment ID shift.
    tx.merge_insert(["id"])
        .unwrap()
        .when_not_matched(WhenNotMatched::InsertAll)
        .execute_batches(vec![kv_batch(
            true,
            &[(2, Some("v2"), Some(2)), (3, Some("v3"), Some(3))],
        )])
        .await
        .unwrap();
    tx.merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .execute_batches(vec![kv_batch(true, &[(2, None, None)])])
        .await
        .unwrap();

    assert_eq!(list_all_files_rel(dir.as_str(), "_deletions").len(), 1);
    let committed_dv_count_before = dataset.get_fragments().len();

    let mut concurrent = dataset.clone();
    MergeInsertBuilder::try_new(Arc::new(concurrent.clone()), vec!["id".into()])
        .unwrap()
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_batches(vec![kv_batch(true, &[(99, Some("race"), Some(99))])])
        .await
        .unwrap();
    concurrent.checkout_latest().await.unwrap();
    assert_eq!(
        concurrent.get_fragments().len(),
        committed_dv_count_before + 1
    );

    let committed = tx.commit().await.unwrap();
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (1, (Some("v1".into()), Some(1))),
            (3, (Some("v3".into()), Some(3))),
            (99, (Some("race".into()), Some(99))),
        ])
    );

    let rebased_local_frag = committed
        .get_fragments()
        .into_iter()
        .find(|f| f.metadata().deletion_file.is_some())
        .expect("rebased local fragment must retain external deletion file");
    let df = rebased_local_frag
        .metadata()
        .deletion_file
        .as_ref()
        .unwrap();
    assert!(!df.is_inline());
    assert!(df.path.is_some());
}

#[rstest]
#[tokio::test]
async fn test_staged_composed_append_update_delete_merge_insert(
    #[values(false, true)] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: stable_row_ids,
            max_rows_per_file: 2,
            ..Default::default()
        })
        .execute(vec![kv_batch(
            false,
            &[(1, Some("a"), Some(10)), (2, Some("b"), Some(20))],
        )])
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    // 1. Append
    tx.append(vec![kv_batch(
        false,
        &[(3, Some("c"), Some(30)), (4, Some("d"), Some(40))],
    )])
    .await
    .unwrap();
    // 2. Update both a committed row and an appended row
    assert_eq!(
        tx.update()
            .unwrap()
            .update_where("id IN (1, 3)")
            .unwrap()
            .set("extra", "extra * 10")
            .unwrap()
            .execute()
            .await
            .unwrap(),
        2
    );
    // 3. Delete one committed row and one appended row
    assert_eq!(tx.delete("id IN (2, 4)").await.unwrap(), 2);
    // 4. Merge-insert updating id=3 and inserting id=5
    let stats = tx
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .execute_batches(vec![kv_batch(
            false,
            &[(3, Some("c_merged"), Some(333)), (5, Some("e"), Some(50))],
        )])
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    assert_eq!(stats.num_inserted_rows, 1);

    let committed = tx.commit().await.unwrap();
    committed.validate().await.unwrap();
    assert_eq!(committed.version().version, 2);
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (1, (Some("a".into()), Some(100))),
            (3, (Some("c_merged".into()), Some(333))),
            (5, (Some("e".into()), Some(50))),
        ])
    );
}

#[tokio::test]
async fn test_staged_merge_insert_concurrent_join_key_and_read_column_conflicts() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(
            true,
            &[(1, Some("a"), Some(10)), (2, Some("b"), Some(20))],
        )])
        .await
        .unwrap();

    // Concurrent join-key modification vs column-rewrite merge_insert.
    let mut tx_a = dataset.begin_experimental_transaction().await.unwrap();
    tx_a.merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_kv_batch(&[(1, Some("a_from_a"))])])
        .await
        .unwrap();

    // Concurrent key-only merge_insert (Auto -> RewriteRows) vs join-key modification.
    let mut tx_key_only = dataset.begin_experimental_transaction().await.unwrap();
    tx_key_only
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .execute_batches(vec![key_only_id_batch(&[1])])
        .await
        .unwrap();

    let mut tx_b = dataset.begin_experimental_transaction().await.unwrap();
    tx_b.merge_insert(["extra"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_extra_id_batch(&[(10, 99)])])
        .await
        .unwrap();
    let after_b = tx_b.commit().await.unwrap();

    let err_a = tx_a
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .unwrap_err();
    assert!(is_conflict_error(&err_a), "{err_a}");
    let err_key_only = tx_key_only
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .unwrap_err();
    assert!(is_conflict_error(&err_key_only), "{err_key_only}");

    // Conditional UpdateIf reading `extra` conflicts when `extra` changes.
    let mut tx_cond = after_b.begin_experimental_transaction().await.unwrap();
    tx_cond
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateIf("target.extra > 5".into()))
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_kv_batch(&[(2, Some("cond_updated"))])])
        .await
        .unwrap();

    let mut tx_extra = after_b.begin_experimental_transaction().await.unwrap();
    tx_extra
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_id_extra_batch(&[(2, 0)])])
        .await
        .unwrap();
    tx_extra.commit().await.unwrap();

    let err_cond = tx_cond
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .unwrap_err();
    assert!(is_conflict_error(&err_cond), "{err_cond}");
}

#[tokio::test]
async fn test_staged_errors_before_finalize_and_step_reclaim_preserve_prior_artifacts() {
    let dir = TempStrDir::default();
    let schema = managed_blob_schema("4");
    let mut dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: false,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        })
        .execute(vec![managed_blob_batch(
            schema.clone(),
            &[(1, b"base-blob-one-123456"), (2, b"base-blob-two-123456")],
        )])
        .await
        .unwrap();
    dataset
        .update_config(HashMap::from([(
            "lance.deletions.inline_max_bytes".to_string(),
            "0".to_string(),
        )]))
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append_with_params(
        vec![managed_blob_batch(
            schema.clone(),
            &[(10, b"staged-step1-blob-payload")],
        )],
        &WriteParams {
            mode: WriteMode::Append,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(tx.delete("id = 1").await.unwrap(), 1);

    let step1_data = list_all_files_rel(dir.as_str(), "data");
    let step1_dels = list_all_files_rel(dir.as_str(), "_deletions");
    let step1_blobs = list_all_files_rel(dir.as_str(), "_blobs");
    assert!(!step1_blobs.is_empty());
    assert!(!step1_dels.is_empty());

    // Validation errors leave earlier staged state untouched.
    let err_params = tx
        .append_with_params(
            vec![managed_blob_batch(
                schema.clone(),
                &[(20, b"never-written")],
            )],
            &WriteParams {
                mode: WriteMode::Create,
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err_params, Error::InvalidInput { .. }),
        "{err_params}"
    );
    assert!(tx.delete("nonexistent_col = 1").await.is_err());
    assert!(
        tx.update()
            .unwrap()
            .update_where("id = 2")
            .unwrap()
            .set("nonexistent_col", "1")
            .is_err()
    );

    // Execution-time failure: pass two separate batches with max_rows_per_file = 1 so batch 1
    // (unmatched id=99) flushes a data file + managed blob before batch 2 (matched id=2) hits
    // WhenMatched::Fail, verifying that only the failed step's artifacts are reclaimed.
    let err_mi = tx
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::Fail)
        .when_not_matched(WhenNotMatched::InsertAll)
        .data_storage_version(LanceFileVersion::V2_2)
        .with_params(&WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        })
        .execute_batches(vec![
            managed_blob_batch(schema.clone(), &[(99, b"unmatched-inserted-before-fail")]),
            managed_blob_batch(schema, &[(2, b"matched-triggers-fail")]),
        ])
        .await
        .unwrap_err();
    assert!(
        err_mi.to_string().contains("found matching row"),
        "{err_mi}"
    );

    assert_eq!(list_all_files_rel(dir.as_str(), "data"), step1_data);
    assert_eq!(list_all_files_rel(dir.as_str(), "_deletions"), step1_dels);
    assert_eq!(list_all_files_rel(dir.as_str(), "_blobs"), step1_blobs);

    let committed = tx.commit().await.unwrap();
    committed.validate().await.unwrap();
    assert_eq!(committed.count_rows(None).await.unwrap(), 2);
}

#[tokio::test]
async fn test_staged_idempotent_rebase_retry_reuses_physical_files() {
    use lance_table::format::{IndexMetadata, Manifest};
    use lance_table::io::commit::{
        CommitError, CommitHandler, ManifestLocation, ManifestNamingScheme, ManifestWriter,
        RenameCommitHandler,
    };
    use std::sync::atomic::AtomicBool;

    #[derive(Debug)]
    struct InjectOneConflictHandler {
        inner: RenameCommitHandler,
        racer_dataset: Arc<Dataset>,
        injected: AtomicBool,
    }

    #[lance_derive::async_trait]
    impl CommitHandler for InjectOneConflictHandler {
        async fn commit(
            &self,
            manifest: &mut Manifest,
            indices: Option<Vec<IndexMetadata>>,
            base_path: &lance_io::storage::Path,
            storage: &lance_io::storage::Storage,
            manifest_writer: ManifestWriter,
            naming_scheme: ManifestNamingScheme,
            transaction: Option<lance_table::format::Transaction>,
        ) -> std::result::Result<ManifestLocation, CommitError> {
            if !self.injected.swap(true, Ordering::SeqCst) {
                let mut racer = self
                    .racer_dataset
                    .begin_experimental_transaction()
                    .await
                    .unwrap();
                racer
                    .merge_insert(["id"])
                    .unwrap()
                    .when_not_matched(WhenNotMatched::InsertAll)
                    .execute_batches(vec![kv_batch(true, &[(99, Some("racer"), Some(99))])])
                    .await
                    .unwrap();
                racer.commit().await.unwrap();
            }
            self.inner
                .commit(
                    manifest,
                    indices,
                    base_path,
                    storage,
                    manifest_writer,
                    naming_scheme,
                    transaction,
                )
                .await
        }
    }

    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 1,
            ..Default::default()
        })
        .execute(vec![kv_batch(
            true,
            &[
                (1, Some("a"), Some(10)),
                (2, Some("b"), Some(20)),
                (3, Some("c"), Some(30)),
            ],
        )])
        .await
        .unwrap();
    dataset
        .update_config(HashMap::from([(
            "lance.deletions.inline_max_bytes".to_string(),
            "0".to_string(),
        )]))
        .await
        .unwrap();
    dataset = InsertBuilder::new(Arc::new(dataset))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(
            true,
            &[(4, Some("d"), Some(40)), (5, Some("e"), Some(50))],
        )])
        .await
        .unwrap();

    let base_data = list_all_files_rel(dir.as_str(), "data");
    let base_dels = list_all_files_rel(dir.as_str(), "_deletions");

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append(vec![kv_batch(true, &[(10, Some("staged"), Some(100))])])
        .await
        .unwrap();
    assert_eq!(tx.delete("id = 4").await.unwrap(), 1);
    assert_eq!(
        tx.update()
            .unwrap()
            .update_where("id = 1")
            .unwrap()
            .set("val", "'a_upd'")
            .unwrap()
            .execute()
            .await
            .unwrap(),
        1
    );
    tx.merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .execute_batches(vec![kv_batch(
            true,
            &[(2, Some("b_mi"), Some(200)), (20, Some("new"), Some(2000))],
        )])
        .await
        .unwrap();

    let tx_data_files: BTreeSet<String> = list_all_files_rel(dir.as_str(), "data")
        .difference(&base_data)
        .cloned()
        .collect();
    let tx_del_files: BTreeSet<String> = list_all_files_rel(dir.as_str(), "_deletions")
        .difference(&base_dels)
        .cloned()
        .collect();
    assert!(!tx_data_files.is_empty());
    assert!(!tx_del_files.is_empty());

    let handler = Arc::new(InjectOneConflictHandler {
        inner: RenameCommitHandler,
        racer_dataset: Arc::new(dataset.clone()),
        injected: AtomicBool::new(false),
    });
    let committed = tx
        .commit_with()
        .with_commit_handler(handler.clone())
        .with_max_retries(3)
        .execute()
        .await
        .unwrap();
    assert!(handler.injected.load(Ordering::SeqCst));
    committed.validate().await.unwrap();

    let final_data = list_all_files_rel(dir.as_str(), "data");
    let final_dels = list_all_files_rel(dir.as_str(), "_deletions");
    for f in &tx_data_files {
        assert!(final_data.contains(f));
    }
    for f in &tx_del_files {
        assert!(final_dels.contains(f));
    }
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (1, (Some("a_upd".into()), Some(10))),
            (2, (Some("b_mi".into()), Some(200))),
            (3, (Some("c".into()), Some(30))),
            (5, (Some("e".into()), Some(50))),
            (10, (Some("staged".into()), Some(100))),
            (20, (Some("new".into()), Some(2000))),
            (99, (Some("racer".into()), Some(99))),
        ])
    );
}

#[tokio::test]
async fn test_staged_merge_insert_non_primary_target_base_reclaims_on_conflict() {
    let dir = lance_core::utils::tempfile::TempDir::default();
    let registered_base = dir.std_path().join("registered");
    std::fs::create_dir_all(&registered_base).unwrap();
    let registered_uri = format!("file://{}", registered_base.display());
    let primary_uri = format!("file://{}", dir.std_path().join("primary").display());

    let dataset = InsertBuilder::new(primary_uri.as_str())
        .with_params(&WriteParams {
            initial_bases: Some(vec![lance_table::format::BasePath {
                id: 1,
                name: Some("registered".to_string()),
                is_dataset_root: true,
                path: registered_uri,
            }]),
            ..Default::default()
        })
        .execute(vec![kv_batch(true, &[(1, Some("base"), Some(1))])])
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.merge_insert(["id"])
        .unwrap()
        .when_not_matched(WhenNotMatched::InsertAll)
        .target_bases(vec![1])
        .execute_batches(vec![kv_batch(true, &[(2, Some("ext_mi"), Some(2))])])
        .await
        .unwrap();
    let _ = tx.scan().unwrap();
    assert_eq!(
        list_all_files_rel(registered_base.to_str().unwrap(), "data").len(),
        1
    );

    let mut racer = dataset.begin_experimental_transaction().await.unwrap();
    racer
        .append(vec![kv_batch(true, &[(99, Some("race"), Some(99))])])
        .await
        .unwrap();
    racer.commit().await.unwrap();

    let err = tx
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .unwrap_err();
    assert!(is_conflict_error(&err), "{err}");
    assert!(
        list_all_files_rel(registered_base.to_str().unwrap(), "data").is_empty(),
        "merge_insert must reclaim non-primary target base data files"
    );
}

#[tokio::test]
async fn test_staged_merge_insert_rewrite_rows_vs_unpacked_struct_patch() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![struct_batch(&[
            (1, "init", 10, 20),
            (2, "keep", 30, 40),
        ])])
        .await
        .unwrap();

    let mut tx_rr = dataset.begin_experimental_transaction().await.unwrap();
    tx_rr
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .execute_batches(vec![partial_kv_batch(&[(1, Some("from_rr"))])])
        .await
        .unwrap();
    let mut tx_patch_struct = dataset.begin_experimental_transaction().await.unwrap();
    tx_patch_struct
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_struct_patch(1, 999, 888)])
        .await
        .unwrap();
    tx_patch_struct.commit().await.unwrap();
    assert!(
        tx_rr
            .commit_with()
            .with_max_retries(0)
            .execute()
            .await
            .as_ref()
            .is_err_and(is_conflict_error)
    );
}

#[tokio::test]
async fn test_staged_merge_insert_case_insensitive_target_qualifier_fencing() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![struct_batch(&[
            (1, "init", 999, 20),
            (2, "keep", 30, 40),
        ])])
        .await
        .unwrap();

    let mut tx_upper = dataset.begin_experimental_transaction().await.unwrap();
    tx_upper
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateIf("TARGET.s.x = 999".into()))
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_kv_batch(&[(1, Some("upper_hit"))])])
        .await
        .unwrap();

    let mut tx_del_only = dataset.begin_experimental_transaction().await.unwrap();
    tx_del_only
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::DoNothing)
        .when_not_matched_by_source(crate::dataset::WhenNotMatchedBySource::DeleteIf(
            datafusion::prelude::Expr::Column(datafusion::common::Column::new(Some("TARGET"), "s"))
                .is_not_null(),
        ))
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .execute_batches(vec![partial_kv_batch(&[(1, Some("del_only"))])])
        .await
        .unwrap();

    let mut tx_patch_s = dataset.begin_experimental_transaction().await.unwrap();
    tx_patch_s
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_struct_patch(1, 5, 20)])
        .await
        .unwrap();
    tx_patch_s.commit().await.unwrap();

    assert!(
        tx_upper
            .commit_with()
            .with_max_retries(0)
            .execute()
            .await
            .as_ref()
            .is_err_and(is_conflict_error)
    );
    assert!(
        tx_del_only
            .commit_with()
            .with_max_retries(0)
            .execute()
            .await
            .as_ref()
            .is_err_and(is_conflict_error)
    );
}

#[tokio::test]
async fn test_staged_merge_insert_indexed_update_if_struct_fencing() {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![struct_batch(&[
            (1, "init", 5, 20),
            (2, "keep", 30, 40),
        ])])
        .await
        .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let mut tx_cond = dataset.begin_experimental_transaction().await.unwrap();
    let stats = tx_cond
        .merge_insert(["id"])
        .unwrap()
        .use_index(true)
        .when_matched(WhenMatched::UpdateIf("s.x = 5".into()))
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_kv_batch(&[
            (1, Some("matched_sx5")),
            (2, Some("skipped_sx30")),
        ])])
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);

    let mut racer_conflict = dataset.begin_experimental_transaction().await.unwrap();
    racer_conflict
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_struct_patch(1, 99, 20)])
        .await
        .unwrap();
    let after_conflict = racer_conflict.commit().await.unwrap();
    assert!(
        tx_cond
            .commit_with()
            .with_max_retries(0)
            .execute()
            .await
            .as_ref()
            .is_err_and(is_conflict_error)
    );

    let mut tx_ok = after_conflict
        .begin_experimental_transaction()
        .await
        .unwrap();
    let ok_stats = tx_ok
        .merge_insert(["id"])
        .unwrap()
        .use_index(true)
        .when_matched(WhenMatched::UpdateIf("s.x = 99".into()))
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_kv_batch(&[
            (1, Some("updated_1")),
            (2, Some("untouched_2")),
        ])])
        .await
        .unwrap();
    assert_eq!(ok_stats.num_updated_rows, 1);
    let committed = tx_ok.commit().await.unwrap();
    let batch = committed
        .scan()
        .project(&["id", "val"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids_col = batch["id"].as_primitive::<Int32Type>();
    let vals_col = batch["val"].as_string::<i32>();
    let vals: BTreeMap<i32, &str> = (0..batch.num_rows())
        .map(|i| (ids_col.value(i), vals_col.value(i)))
        .collect();
    assert_eq!(vals, BTreeMap::from([(1, "updated_1"), (2, "keep")]));
}

#[tokio::test]
async fn test_staged_merge_insert_rejects_data_overlay() {
    let dataset = InsertBuilder::new("memory://")
        .execute(vec![kv_batch(false, &[(1, Some("a"), Some(10))])])
        .await
        .unwrap();
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    let err = tx
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::DataOverlay)
        .execute_batches(vec![partial_kv_batch(&[(1, Some("b"))])])
        .await
        .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    assert!(err.to_string().contains("DataOverlay"), "{err}");
}

#[tokio::test]
async fn test_staged_merge_insert_noop_does_not_bump_version() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(true, &[(1, Some("a"), Some(10))])])
        .await
        .unwrap();
    let base_version = dataset.version_id();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    // Unmatched source key with UpdateAll + DoNothing -> 0 writes, 0 deletions.
    let stats = tx
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .execute_batches(vec![kv_batch(true, &[(999, Some("ignored"), Some(99))])])
        .await
        .unwrap();
    assert_eq!(stats.num_inserted_rows, 0);
    assert_eq!(stats.num_updated_rows, 0);
    assert_eq!(stats.num_deleted_rows, 0);

    // Column-rewrite path with no matched rows -> 0 rewrites, 0 inserts.
    let rc_stats = tx
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_kv_batch(&[(999, Some("ignored"))])])
        .await
        .unwrap();
    assert_eq!(rc_stats.num_inserted_rows, 0);
    assert_eq!(rc_stats.num_updated_rows, 0);

    let committed = tx.commit().await.unwrap();
    assert_eq!(
        committed.version_id(),
        base_version,
        "empty no-op merge must not bump dataset version"
    );
}

#[tokio::test]
async fn test_staged_merge_insert_delete_only_commutes_with_append() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 1,
            ..Default::default()
        })
        .execute(vec![kv_batch(
            true,
            &[(1, Some("a"), Some(10)), (2, Some("b"), Some(20))],
        )])
        .await
        .unwrap();

    let mut tx_del = dataset.begin_experimental_transaction().await.unwrap();
    let del_stats = tx_del
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::DoNothing)
        .execute_batches(vec![key_only_id_batch(&[1])])
        .await
        .unwrap();
    assert_eq!(del_stats.num_deleted_rows, 1);

    let mut racer = dataset.begin_experimental_transaction().await.unwrap();
    racer
        .append(vec![kv_batch(true, &[(10, Some("r1"), Some(100))])])
        .await
        .unwrap();
    racer.commit().await.unwrap();

    let committed = tx_del.commit().await.unwrap();
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (2, (Some("b".into()), Some(20))),
            (10, (Some("r1".into()), Some(100)))
        ])
    );
}

#[tokio::test]
async fn test_staged_merge_insert_rewrite_columns_zero_inserts_commutes_with_append() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(true, &[(2, Some("b"), Some(20))])])
        .await
        .unwrap();

    let mut tx_rc = dataset.begin_experimental_transaction().await.unwrap();
    let rc_stats = tx_rc
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![partial_kv_batch(&[(2, Some("b_upd"))])])
        .await
        .unwrap();
    assert_eq!(rc_stats.num_updated_rows, 1);
    assert_eq!(rc_stats.num_inserted_rows, 0);

    let mut racer = dataset.begin_experimental_transaction().await.unwrap();
    racer
        .append(vec![kv_batch(true, &[(20, Some("r2"), Some(200))])])
        .await
        .unwrap();
    racer.commit().await.unwrap();

    let committed = tx_rc.commit().await.unwrap();
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (2, (Some("b_upd".into()), Some(20))),
            (20, (Some("r2".into()), Some(200))),
        ])
    );
}

#[tokio::test]
async fn test_staged_merge_insert_indexed_rewrite_rows_zero_inserts_commutes_with_append() {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(true, &[(2, Some("b"), Some(20))])])
        .await
        .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let before_idx = read_lineage_by_id(&dataset).await;

    let mut tx_idx_rr = dataset.begin_experimental_transaction().await.unwrap();
    let idx_stats = tx_idx_rr
        .merge_insert(["id"])
        .unwrap()
        .use_index(true)
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .execute_batches(vec![kv_batch(true, &[(2, Some("b_idx"), Some(21))])])
        .await
        .unwrap();
    assert_eq!(idx_stats.num_updated_rows, 1);
    assert_eq!(idx_stats.num_inserted_rows, 0);

    let mut racer = dataset.begin_experimental_transaction().await.unwrap();
    racer
        .append(vec![kv_batch(true, &[(30, Some("r3"), Some(300))])])
        .await
        .unwrap();
    racer.commit().await.unwrap();

    let committed = tx_idx_rr.commit().await.unwrap();
    committed.validate().await.unwrap();
    let after_idx_lineage = read_lineage_by_id(&committed).await;
    assert_eq!(after_idx_lineage[&2].0, before_idx[&2].0);
    assert_eq!(after_idx_lineage[&2].1, before_idx[&2].1);
    assert_eq!(after_idx_lineage[&2].2, committed.version_id());
}

#[tokio::test]
async fn test_staged_merge_insert_non_srid_zero_inserts_commutes_with_append() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: false,
            ..Default::default()
        })
        .execute(vec![kv_batch(true, &[(1, Some("a"), Some(10))])])
        .await
        .unwrap();
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    let stats = tx
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .execute_batches(vec![kv_batch(true, &[(1, Some("a2"), Some(11))])])
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    assert_eq!(stats.num_inserted_rows, 0);

    let mut racer = dataset.begin_experimental_transaction().await.unwrap();
    racer
        .append(vec![kv_batch(true, &[(2, Some("b"), Some(20))])])
        .await
        .unwrap();
    racer.commit().await.unwrap();

    let committed = tx.commit().await.unwrap();
    committed.validate().await.unwrap();
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (1, (Some("a2".into()), Some(11))),
            (2, (Some("b".into()), Some(20))),
        ])
    );
}

#[tokio::test]
async fn test_staged_merge_insert_pk_anti_join_conflicts_with_append() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: false,
            ..Default::default()
        })
        .execute(vec![kv_batch(
            true,
            &[(1, Some("a"), Some(10)), (2, Some("b"), Some(20))],
        )])
        .await
        .unwrap();

    let mut tx_anti = dataset.begin_experimental_transaction().await.unwrap();
    let anti_stats = tx_anti
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::DoNothing)
        .when_not_matched(WhenNotMatched::DoNothing)
        .when_not_matched_by_source(crate::dataset::WhenNotMatchedBySource::Delete)
        .execute_batches(vec![key_only_id_batch(&[1])])
        .await
        .unwrap();
    assert_eq!(anti_stats.num_deleted_rows, 1);
    assert_eq!(anti_stats.num_inserted_rows, 0);

    let mut racer = dataset.begin_experimental_transaction().await.unwrap();
    racer
        .append(vec![kv_batch(true, &[(30, Some("r5"), Some(300))])])
        .await
        .unwrap();
    racer.commit().await.unwrap();

    let err = tx_anti
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .unwrap_err();
    assert!(is_conflict_error(&err), "{err}");
    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(
        read_kv_map(&reopened).await,
        BTreeMap::from([
            (1, (Some("a".into()), Some(10))),
            (2, (Some("b".into()), Some(20))),
            (30, (Some("r5".into()), Some(300))),
        ])
    );
}

#[rstest]
#[tokio::test]
async fn test_staged_merge_insert_uncommitted_updates_and_rebase(
    #[values(false, true)] use_index: bool,
    #[values(false, true)] spill: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 1,
            ..Default::default()
        })
        .execute(vec![kv_batch(false, &[(1, Some("base"), Some(10))])])
        .await
        .unwrap();
    if use_index {
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }
    if spill {
        dataset
            .update_config(HashMap::from([
                (SPILL_ROW_LINEAGE_CONFIG_KEY.to_string(), "true".to_string()),
                (
                    INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY.to_string(),
                    "0".to_string(),
                ),
            ]))
            .await
            .unwrap();
    }
    let before = read_lineage_by_id(&dataset).await;

    // Case 1: append -> merge_insert (updates both committed id=1 and uncommitted id=2) -> rebase.
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append(vec![kv_batch(
        false,
        &[
            (2, Some("staged2"), Some(20)),
            (3, Some("staged3"), Some(30)),
        ],
    )])
    .await
    .unwrap();
    let stats1 = tx
        .merge_insert(["id"])
        .unwrap()
        .use_index(use_index)
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .execute_batches(vec![kv_batch(
            false,
            &[
                (1, Some("base_upd"), Some(11)),
                (2, Some("staged2_upd1"), Some(21)),
                (4, Some("inserted4"), Some(40)),
            ],
        )])
        .await
        .unwrap();
    assert_eq!(stats1.num_updated_rows, 2);
    assert_eq!(stats1.num_inserted_rows, 1);

    // Case 2: second merge_insert updating the same uncommitted row (id=2) twice in one tx.
    let stats2 = tx
        .merge_insert(["id"])
        .unwrap()
        .use_index(use_index)
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .execute_batches(vec![kv_batch(
            false,
            &[(2, Some("staged2_upd2"), Some(22))],
        )])
        .await
        .unwrap();
    assert_eq!(stats2.num_updated_rows, 1);
    assert_eq!(stats2.num_inserted_rows, 0);

    // Concurrent append lands before commit; non-spilled path rebases cleanly.
    let mut racer = dataset.begin_experimental_transaction().await.unwrap();
    racer
        .append(vec![kv_batch(false, &[(99, Some("racer"), Some(99))])])
        .await
        .unwrap();
    let after_racer = racer.commit().await.unwrap();

    if spill && !use_index {
        // The unindexed v2 write path spills carried row lineage into RowIdMeta::Column,
        // which pins the base version across concurrent commits.
        let err = tx
            .commit_with()
            .with_max_retries(0)
            .execute()
            .await
            .unwrap_err();
        assert!(is_conflict_error(&err), "{err}");
    } else {
        let committed = tx.commit().await.unwrap();
        committed.validate().await.unwrap();
        let v_commit = committed.version_id();
        assert_eq!(v_commit, after_racer.version_id() + 1);
        assert_eq!(
            read_kv_map(&committed).await,
            BTreeMap::from([
                (1, (Some("base_upd".into()), Some(11))),
                (2, (Some("staged2_upd2".into()), Some(22))),
                (3, (Some("staged3".into()), Some(30))),
                (4, (Some("inserted4".into()), Some(40))),
                (99, (Some("racer".into()), Some(99))),
            ])
        );
        let lineage = read_lineage_by_id(&committed).await;
        assert_eq!(lineage[&1].0, before[&1].0);
        assert_eq!(lineage[&1].1, 1);
        assert_eq!(lineage[&1].2, v_commit);
        for id in [2, 3, 4] {
            assert_eq!(lineage[&id].1, v_commit);
            assert_eq!(lineage[&id].2, v_commit);
        }
        assert!(lineage[&2].0 > lineage[&99].0);
    }
}

#[tokio::test]
async fn test_staged_merge_insert_repeated_partial_rewrite_of_local_committed_rows() {
    let dir_a = TempStrDir::default();
    let ds_a = InsertBuilder::new(dir_a.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(
            true,
            &[(1, Some("a"), Some(10)), (2, Some("b"), Some(20))],
        )])
        .await
        .unwrap();
    let before_a = read_lineage_by_id(&ds_a).await;

    // Case A: merge_insert -> partial merge_insert (carry-over) -> partial merge_insert (on carry-over).
    let mut tx_a = ds_a.begin_experimental_transaction().await.unwrap();
    tx_a.merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .execute_batches(vec![kv_batch(
            true,
            &[(1, Some("a1"), Some(11)), (2, Some("b1"), Some(21))],
        )])
        .await
        .unwrap();
    tx_a.merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .execute_batches(vec![kv_batch(true, &[(1, Some("a2"), Some(12))])])
        .await
        .unwrap();
    tx_a.merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .execute_batches(vec![kv_batch(true, &[(2, Some("b2"), Some(22))])])
        .await
        .unwrap();

    let committed_a = tx_a.commit().await.unwrap();
    committed_a.validate().await.unwrap();
    assert_eq!(
        read_kv_map(&committed_a).await,
        BTreeMap::from([
            (1, (Some("a2".into()), Some(12))),
            (2, (Some("b2".into()), Some(22))),
        ])
    );
    let lineage_a = read_lineage_by_id(&committed_a).await;
    for id in [1, 2] {
        assert_eq!(lineage_a[&id].0, before_a[&id].0);
        assert_eq!(lineage_a[&id].1, before_a[&id].1);
        assert_eq!(lineage_a[&id].2, committed_a.version_id());
    }

    // Case B: update -> partial merge_insert RewriteRows on the local fragment.
    let dir_b = TempStrDir::default();
    let ds_b = InsertBuilder::new(dir_b.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(
            true,
            &[(1, Some("a"), Some(10)), (2, Some("b"), Some(20))],
        )])
        .await
        .unwrap();
    let before_b = read_lineage_by_id(&ds_b).await;

    let mut tx_b = ds_b.begin_experimental_transaction().await.unwrap();
    tx_b.update()
        .unwrap()
        .set("extra", "extra + 1")
        .unwrap()
        .execute()
        .await
        .unwrap();
    tx_b.merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .execute_batches(vec![kv_batch(true, &[(1, Some("a_mi"), Some(100))])])
        .await
        .unwrap();

    let committed_b = tx_b.commit().await.unwrap();
    committed_b.validate().await.unwrap();
    assert_eq!(
        read_kv_map(&committed_b).await,
        BTreeMap::from([
            (1, (Some("a_mi".into()), Some(100))),
            (2, (Some("b".into()), Some(21))),
        ])
    );
    let lineage_b = read_lineage_by_id(&committed_b).await;
    for id in [1, 2] {
        assert_eq!(lineage_b[&id].0, before_b[&id].0);
        assert_eq!(lineage_b[&id].1, before_b[&id].1);
        assert_eq!(lineage_b[&id].2, committed_b.version_id());
    }
}

#[tokio::test]
async fn test_staged_merge_insert_backtick_join_key_fences_concurrent_rewrite() {
    let backtick_col = "id`tick";
    let quoted_col = "`id``tick`";

    let make_table_batch = |pk: bool, rows: &[(i32, &str, i32)]| {
        let mut key_field = ArrowField::new(backtick_col, DataType::Int32, false);
        if pk {
            key_field = key_field.with_metadata(HashMap::from([(
                LANCE_UNENFORCED_PRIMARY_KEY.to_string(),
                "true".to_string(),
            )]));
        }
        let schema = Arc::new(ArrowSchema::new(vec![
            key_field,
            ArrowField::new("val", DataType::Utf8, true),
            ArrowField::new("extra", DataType::Int32, true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))),
                Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.1))),
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.2))),
            ],
        )
        .unwrap()
    };

    let make_source_batch = |rows: &[(i32, &str)]| {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new(backtick_col, DataType::Int32, false),
            ArrowField::new("val", DataType::Utf8, true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))),
                Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.1))),
            ],
        )
        .unwrap()
    };

    // Sub-case A: RewriteColumns fences a join key containing a backtick.
    let dir = TempStrDir::default();
    let dataset = Arc::new(
        InsertBuilder::new(dir.as_str())
            .execute(vec![make_table_batch(false, &[(1, "v0", 10)])])
            .await
            .unwrap(),
    );
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.merge_insert([quoted_col])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .execute_batches(vec![make_source_batch(&[(1, "v1")])])
        .await
        .unwrap();

    // Concurrent column rewrite modifies the backtick join key column.
    let patch_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("val", DataType::Utf8, true),
        ArrowField::new(backtick_col, DataType::Int32, false),
    ]));
    let patch_batch = RecordBatch::try_new(
        patch_schema,
        vec![
            Arc::new(StringArray::from(vec!["v0"])),
            Arc::new(Int32Array::from(vec![2])),
        ],
    )
    .unwrap();
    let mut concurrent = MergeInsertBuilder::try_new(dataset, vec!["val".to_string()]).unwrap();
    concurrent
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns);
    concurrent
        .try_build()
        .unwrap()
        .execute_reader(arrow_array::RecordBatchIterator::new(
            [Ok(patch_batch.clone())],
            patch_batch.schema(),
        ))
        .await
        .unwrap();

    let err = tx
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .unwrap_err();
    assert!(is_conflict_error(&err), "{err}");

    // Sub-case B: Declared primary key containing a backtick still enforces AssertUniqueKeys.
    let dir_pk = TempStrDir::default();
    let pk_dataset = InsertBuilder::new(dir_pk.as_str())
        .execute(vec![make_table_batch(true, &[(1, "v0", 10)])])
        .await
        .unwrap();
    let mut tx_pk = pk_dataset.begin_experimental_transaction().await.unwrap();
    tx_pk
        .merge_insert([quoted_col])
        .unwrap()
        .when_matched(WhenMatched::DoNothing)
        .when_not_matched(WhenNotMatched::InsertAll)
        .execute_batches(vec![make_table_batch(true, &[(2, "tx", 20)])])
        .await
        .unwrap();

    let mut racer = pk_dataset.begin_experimental_transaction().await.unwrap();
    racer
        .append(vec![make_table_batch(true, &[(2, "racer", 30)])])
        .await
        .unwrap();
    racer.commit().await.unwrap();

    let pk_err = tx_pk
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .unwrap_err();
    assert!(is_conflict_error(&pk_err), "{pk_err}");
}

#[tokio::test]
async fn test_staged_merge_insert_update_all_with_by_source_delete_conflicts_with_append() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![kv_batch(
            true,
            &[(1, Some("a"), Some(10)), (2, Some("b"), Some(20))],
        )])
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    let stats = tx
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .when_not_matched_by_source(crate::dataset::WhenNotMatchedBySource::Delete)
        .execute_batches(vec![kv_batch(true, &[(1, Some("a2"), Some(11))])])
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    assert_eq!(stats.num_deleted_rows, 1);

    let mut racer = dataset.begin_experimental_transaction().await.unwrap();
    racer
        .append(vec![kv_batch(true, &[(4, Some("r4"), Some(40))])])
        .await
        .unwrap();
    racer.commit().await.unwrap();

    let err = tx
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .unwrap_err();
    assert!(is_conflict_error(&err), "{err}");
    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(
        read_kv_map(&reopened).await,
        BTreeMap::from([
            (1, (Some("a".into()), Some(10))),
            (2, (Some("b".into()), Some(20))),
            (4, (Some("r4".into()), Some(40))),
        ])
    );
}

#[tokio::test]
async fn test_staged_merge_insert_upsert_with_by_source_delete_conflicts_with_disjoint_pk_insert() {
    let dir = TempStrDir::default();
    let dataset = Arc::new(
        InsertBuilder::new(dir.as_str())
            .execute(vec![kv_batch(
                true,
                &[(1, Some("a"), Some(10)), (2, Some("b"), Some(20))],
            )])
            .await
            .unwrap(),
    );

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    let stats = tx
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .when_not_matched_by_source(crate::dataset::WhenNotMatchedBySource::Delete)
        .execute_batches(vec![kv_batch(
            true,
            &[(1, Some("a2"), Some(11)), (3, Some("c"), Some(30))],
        )])
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    assert_eq!(stats.num_inserted_rows, 1);
    assert_eq!(stats.num_deleted_rows, 1);

    // Disjoint key 4 must still conflict so it cannot survive the by-source delete.
    let racer_batch = kv_batch(true, &[(4, Some("r4"), Some(40))]);
    let racer_schema = racer_batch.schema();
    MergeInsertBuilder::try_new(dataset.clone(), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::DoNothing)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_reader(arrow_array::RecordBatchIterator::new(
            [Ok(racer_batch)],
            racer_schema,
        ))
        .await
        .unwrap();

    let err = tx
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .unwrap_err();
    assert!(is_conflict_error(&err), "{err}");
    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(
        read_kv_map(&reopened).await,
        BTreeMap::from([
            (1, (Some("a".into()), Some(10))),
            (2, (Some("b".into()), Some(20))),
            (4, (Some("r4".into()), Some(40))),
        ])
    );
}

#[tokio::test]
async fn test_staged_merge_insert_delete_if_by_source_conflicts_with_append() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![kv_batch(
            true,
            &[(1, Some("a"), Some(10)), (2, Some("b"), Some(20))],
        )])
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    let stats = tx
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::DoNothing)
        .when_not_matched(WhenNotMatched::DoNothing)
        .when_not_matched_by_source(crate::dataset::WhenNotMatchedBySource::DeleteIf(
            datafusion::prelude::col("id").eq(datafusion::prelude::lit(2)),
        ))
        .execute_batches(vec![key_only_id_batch(&[1])])
        .await
        .unwrap();
    assert_eq!(stats.num_deleted_rows, 1);

    let mut racer = dataset.begin_experimental_transaction().await.unwrap();
    racer
        .append(vec![kv_batch(true, &[(4, Some("r4"), Some(40))])])
        .await
        .unwrap();
    racer.commit().await.unwrap();

    let err = tx
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .unwrap_err();
    assert!(is_conflict_error(&err), "{err}");
}

#[tokio::test]
async fn test_merge_insert_partial_schema_matched_delete_with_inserts_rejected() {
    use arrow_array::StructArray;
    use arrow_schema::Fields;

    let dir = TempStrDir::default();
    let dataset = Arc::new(
        InsertBuilder::new(dir.as_str())
            .execute(vec![struct_batch(&[(1, "a", 10, 20)])])
            .await
            .unwrap(),
    );
    let s_fields = Fields::from(vec![ArrowField::new("x", DataType::Int32, true)]);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("s", DataType::Struct(s_fields.clone()), true),
    ]));
    let s_arr = StructArray::new(
        s_fields,
        vec![Arc::new(Int32Array::from(vec![100, 200]))],
        None,
    );
    let source = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![1, 2])), Arc::new(s_arr)],
    )
    .unwrap();
    let err = MergeInsertBuilder::try_new(dataset, vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_reader(arrow_array::RecordBatchIterator::new([Ok(source)], schema))
        .await
        .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    assert!(
        err.to_string()
            .contains("Combining when_matched(Delete) with inserts"),
        "{err}"
    );
}

#[tokio::test]
async fn test_staged_merge_insert_carry_over_respects_target_bases_max_rows_and_stats() {
    let dir = lance_core::utils::tempfile::TempDir::default();
    let registered_base = dir.std_path().join("registered");
    std::fs::create_dir_all(&registered_base).unwrap();
    let registered_uri = format!("file://{}", registered_base.display());
    let primary_uri = format!("file://{}", dir.std_path().join("primary").display());

    let dataset = InsertBuilder::new(primary_uri.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            initial_bases: Some(vec![lance_table::format::BasePath {
                id: 1,
                name: Some("registered".to_string()),
                is_dataset_root: true,
                path: registered_uri,
            }]),
            ..Default::default()
        })
        .execute(vec![kv_batch(
            true,
            &[
                (1, Some("a1"), Some(10)),
                (2, Some("b1"), Some(20)),
                (3, Some("c1"), Some(30)),
            ],
        )])
        .await
        .unwrap();
    let before = read_lineage_by_id(&dataset).await;

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .execute_batches(vec![kv_batch(
            true,
            &[
                (1, Some("a2"), Some(11)),
                (2, Some("b2"), Some(21)),
                (3, Some("c2"), Some(31)),
            ],
        )])
        .await
        .unwrap();

    let stats2 = tx
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .target_bases(vec![1])
        .with_params(&WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        })
        .execute_batches(vec![kv_batch(true, &[(1, Some("a3"), Some(12))])])
        .await
        .unwrap();

    assert_eq!(stats2.num_updated_rows, 1);
    assert_eq!(stats2.num_files_written, 3);
    assert!(stats2.bytes_written > 0);
    assert_eq!(
        list_all_files_rel(registered_base.to_str().unwrap(), "data").len(),
        3
    );

    let committed = tx.commit().await.unwrap();
    committed.validate().await.unwrap();
    assert_eq!(
        committed
            .get_fragments()
            .iter()
            .map(|f| {
                f.metadata()
                    .files
                    .iter()
                    .map(|df| df.base_id)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>(),
        vec![vec![Some(1)], vec![Some(1)], vec![Some(1)]]
    );
    let after = read_lineage_by_id(&committed).await;
    for id in [1, 2, 3] {
        assert_eq!(after[&id].0, before[&id].0);
        assert_eq!(after[&id].1, before[&id].1);
    }
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (1, (Some("a3".into()), Some(12))),
            (2, (Some("b2".into()), Some(21))),
            (3, (Some("c2".into()), Some(31))),
        ])
    );
}

#[tokio::test]
async fn test_staged_merge_insert_chained_rewrite_of_spilled_local_fragment() {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(
            false,
            &[
                (1, Some("v1"), Some(1)),
                (2, Some("v2"), Some(2)),
                (3, Some("v3"), Some(3)),
                (4, Some("v4"), Some(4)),
            ],
        )])
        .await
        .unwrap();
    // Budget below the encoded RangeWithBitmap size for [2, 4] (11 bytes) so the
    // carry-over fragment spills to RowIdMeta::Column.
    dataset
        .update_config(HashMap::from([
            (SPILL_ROW_LINEAGE_CONFIG_KEY.to_string(), "true".to_string()),
            (
                INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY.to_string(),
                "8".to_string(),
            ),
        ]))
        .await
        .unwrap();
    let before = read_lineage_by_id(&dataset).await;

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .execute_batches(vec![kv_batch(
            false,
            &[
                (1, Some("s1"), Some(11)),
                (2, Some("s2"), Some(12)),
                (3, Some("s3"), Some(13)),
                (4, Some("s4"), Some(14)),
            ],
        )])
        .await
        .unwrap();

    // Rewrite rows 1 and 3 so non-contiguous carry-over rows (2, 4) spill onto the local fragment.
    tx.merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .execute_batches(vec![kv_batch(
            false,
            &[(1, Some("t1"), Some(21)), (3, Some("t3"), Some(23))],
        )])
        .await
        .unwrap();

    assert!(
        tx.staged_dataset()
            .unwrap()
            .fragments()
            .iter()
            .any(|f| matches!(f.row_id_meta, Some(RowIdMeta::Column))),
        "expected carry-over fragment to spill row IDs to RowIdMeta::Column before third merge"
    );

    let stats3 = tx
        .merge_insert(["id"])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .execute_batches(vec![kv_batch(false, &[(2, Some("u2"), Some(32))])])
        .await
        .unwrap();
    assert_eq!(stats3.num_updated_rows, 1);

    let committed = tx.commit().await.unwrap();
    committed.validate().await.unwrap();
    let after = read_lineage_by_id(&committed).await;
    for id in [1, 2, 3, 4] {
        assert_eq!(after[&id].0, before[&id].0);
        assert_eq!(after[&id].1, before[&id].1);
    }
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (1, (Some("t1".into()), Some(21))),
            (2, (Some("u2".into()), Some(32))),
            (3, (Some("t3".into()), Some(23))),
            (4, (Some("s4".into()), Some(14))),
        ])
    );
}
