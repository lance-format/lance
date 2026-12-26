// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arrow_array::types::UInt64Type;
use arrow_array::{Array, Int32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use datafusion::functions::core::expr_ext::FieldAccessor;
use datafusion::prelude::{col, ident};
use futures::TryStreamExt;
use lance_core::{ROW_CREATED_AT_VERSION, ROW_ID, ROW_LAST_UPDATED_AT_VERSION};
use lance_table_runtime::rowids::{
    INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, SPILL_ROW_LINEAGE_CONFIG_KEY,
};
use std::collections::{BTreeMap, HashMap};

fn kv_schema() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("val", DataType::Utf8, true),
        ArrowField::new("extra", DataType::Int32, true),
    ]))
}

fn kv_batch(rows: &[(i32, Option<&str>, Option<i32>)]) -> RecordBatch {
    let ids = Int32Array::from_iter_values(rows.iter().map(|r| r.0));
    let vals = StringArray::from_iter(rows.iter().map(|r| r.1));
    let extras = Int32Array::from_iter(rows.iter().map(|r| r.2));
    RecordBatch::try_new(
        kv_schema(),
        vec![Arc::new(ids), Arc::new(vals), Arc::new(extras)],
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
async fn test_staged_delete_committed_and_local_fragments(
    #[values(false, true)] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: stable_row_ids,
            max_rows_per_file: 2,
            ..Default::default()
        })
        .execute(vec![id_batch(0..4)])
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append_with_params(
        vec![id_batch([10, 11, 12])],
        &WriteParams {
            mode: WriteMode::Append,
            max_rows_per_file: 2,
            ..Default::default()
        },
    )
    .await
    .unwrap();

    // No-op delete matching 0 rows.
    assert_eq!(tx.delete("id < 0").await.unwrap(), 0);

    // Partial delete across both committed fragment 0 and local fragment.
    assert_eq!(tx.delete("id = 0 OR id = 10").await.unwrap(), 2);

    let staged_batch = tx.scan().unwrap().try_into_batch().await.unwrap();
    let mut staged_ids = staged_batch["id"]
        .as_primitive::<Int32Type>()
        .values()
        .to_vec();
    staged_ids.sort_unstable();
    assert_eq!(staged_ids, vec![1, 2, 3, 11, 12]);

    // Full fragment removal across both committed fragment 1 and local fragment holding [12].
    assert_eq!(tx.delete("id IN (2, 3, 12)").await.unwrap(), 3);

    let committed = tx.commit().await.unwrap();
    committed.validate().await.unwrap();
    assert_eq!(ids(&committed).await, vec![1, 11]);
    assert_eq!(committed.count_fragments(), 2);
}

#[rstest]
#[tokio::test]
async fn test_staged_delete_true_removes_all_committed_and_local_fragments(
    #[values(false, true)] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: stable_row_ids,
            max_rows_per_file: 2,
            ..Default::default()
        })
        .execute(vec![id_batch(0..4)])
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append(vec![id_batch([10, 11])]).await.unwrap();

    assert_eq!(tx.delete("true").await.unwrap(), 6);
    let committed = tx.commit().await.unwrap();
    committed.validate().await.unwrap();
    assert_eq!(committed.count_rows(None).await.unwrap(), 0);
    assert_eq!(committed.count_fragments(), 0);
}

#[tokio::test]
async fn test_staged_delete_noop_empty_tx_does_not_commit() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![id_batch(0..3)])
        .await
        .unwrap();
    let base_version = dataset.version().version;

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    assert_eq!(tx.delete("id > 100").await.unwrap(), 0);
    let committed = tx.commit().await.unwrap();
    assert_eq!(committed.version().version, base_version);
    assert_eq!(ids(&committed).await, vec![0, 1, 2]);
}

#[rstest]
#[tokio::test]
async fn test_staged_delete_rebases_over_concurrent_append(
    #[values(false, true)] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: stable_row_ids,
            max_rows_per_file: 2,
            ..Default::default()
        })
        .execute(vec![id_batch(0..4)])
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    assert_eq!(tx.delete("id = 1").await.unwrap(), 1);

    // Concurrent append lands before tx commits.
    let concurrent = InsertBuilder::new(Arc::new(dataset))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![id_batch([100, 101])])
        .await
        .unwrap();
    assert_eq!(concurrent.version().version, 2);

    let committed = tx.commit().await.unwrap();
    committed.validate().await.unwrap();
    assert_eq!(committed.version().version, 3);
    assert_eq!(ids(&committed).await, vec![0, 2, 3, 100, 101]);
}

#[rstest]
#[tokio::test]
async fn test_staged_update_committed_and_local_with_lineage(
    #[values(false, true)] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: stable_row_ids,
            max_rows_per_file: 2,
            ..Default::default()
        })
        .execute(vec![kv_batch(&[
            (1, Some("a"), Some(10)),
            (2, Some("b"), Some(20)),
            (3, Some("c"), Some(30)),
        ])])
        .await
        .unwrap();
    let before_lineage = if stable_row_ids {
        Some(read_lineage_by_id(&dataset).await)
    } else {
        None
    };

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append(vec![kv_batch(&[(4, Some("d"), Some(40))])])
        .await
        .unwrap();

    let updated = tx
        .update()
        .unwrap()
        .update_where("id = 2 OR id = 4")
        .unwrap()
        .set("val", "'updated'")
        .unwrap()
        .set("extra", "extra + 100")
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(updated, 2);

    let committed = tx.commit().await.unwrap();
    committed.validate().await.unwrap();
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (1, (Some("a".into()), Some(10))),
            (2, (Some("updated".into()), Some(120))),
            (3, (Some("c".into()), Some(30))),
            (4, (Some("updated".into()), Some(140))),
        ])
    );

    if let Some(before) = before_lineage {
        let after = read_lineage_by_id(&committed).await;
        // Row 2 kept its original stable row ID and created_at version (1), with bumped last_updated_at (2).
        assert_eq!(after[&2].0, before[&2].0);
        assert_eq!(after[&2].1, 1);
        assert_eq!(after[&2].2, 2);
        // Row 4 was inserted and updated in the same transaction at version 2.
        assert_eq!(after[&4].1, 2);
        assert_eq!(after[&4].2, 2);
    }
}

#[tokio::test]
async fn test_staged_update_spilled_lineage_preserves_created_at_without_re_resolving() {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(&[
            (1, Some("a"), Some(10)),
            (2, Some("b"), Some(20)),
            (3, Some("c"), Some(30)),
        ])])
        .await
        .unwrap();

    // Configure spill budget so the next update spills row lineage to a column.
    dataset
        .update_config(HashMap::from([
            (SPILL_ROW_LINEAGE_CONFIG_KEY.to_string(), "true".to_string()),
            (
                INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY.to_string(),
                "1".to_string(),
            ),
        ]))
        .await
        .unwrap();
    // Rewrite row 1 once so a fragment with spilled lineage exists on disk.
    let updated_v = crate::dataset::UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 1")
        .unwrap()
        .set("val", "'a_spilled'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let dataset = Arc::try_unwrap(updated_v.new_dataset).unwrap();
    let before = read_lineage_by_id(&dataset).await;
    assert_eq!(before[&1].1, 1);

    // Now run a staged update on the spilled fragment. UpdateJob carries created_at directly
    // (carry_created_at = true), so StagedStep does not redundantly re-resolve spilled lineage.
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    let rows = tx
        .update()
        .unwrap()
        .update_where("id = 1")
        .unwrap()
        .set("val", "'a_staged'")
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(rows, 1);

    let committed = tx.commit().await.unwrap();
    committed.validate().await.unwrap();
    let after = read_lineage_by_id(&committed).await;
    assert_eq!(after[&1].0, before[&1].0);
    assert_eq!(after[&1].1, 1);
    assert_eq!(after[&1].2, committed.version().version);
    assert_eq!(
        read_kv_map(&committed).await[&1],
        (Some("a_staged".into()), Some(10))
    );
}

#[rstest]
#[tokio::test]
async fn test_staged_update_noop_and_rebases_over_concurrent_append(
    #[values(false, true)] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        })
        .execute(vec![kv_batch(&[
            (1, Some("a"), Some(10)),
            (2, Some("b"), Some(20)),
        ])])
        .await
        .unwrap();

    // No-op update leaves transaction empty.
    let mut noop_tx = dataset.begin_experimental_transaction().await.unwrap();
    let updated = noop_tx
        .update()
        .unwrap()
        .update_where("id = 999")
        .unwrap()
        .set("val", "'never'")
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(updated, 0);
    let unchanged = noop_tx.commit().await.unwrap();
    assert_eq!(unchanged.version().version, 1);

    // Real update rebases over a concurrent append.
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    let updated = tx
        .update()
        .unwrap()
        .update_where("id = 1")
        .unwrap()
        .set("val", "'a2'")
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(updated, 1);

    let concurrent = InsertBuilder::new(Arc::new(dataset))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![kv_batch(&[(3, Some("c"), Some(30))])])
        .await
        .unwrap();
    assert_eq!(concurrent.version().version, 2);

    let committed = tx.commit().await.unwrap();
    committed.validate().await.unwrap();
    assert_eq!(committed.version().version, 3);
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (1, (Some("a2".into()), Some(10))),
            (2, (Some("b".into()), Some(20))),
            (3, (Some("c".into()), Some(30))),
        ])
    );
    if stable_row_ids {
        let lineage = read_lineage_by_id(&committed).await;
        assert_eq!(lineage[&1].1, 1);
        assert_eq!(lineage[&1].2, 3);
    }
}

#[tokio::test]
async fn test_staged_update_managed_blob_reclaims_payloads_on_conflict() {
    use arrow_array::{LargeBinaryArray, RecordBatchIterator};
    use lance_arrow::BLOB_META_KEY;

    let dir = TempStrDir::default();
    let blob_meta = HashMap::from([(BLOB_META_KEY.to_string(), "true".to_string())]);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("blob", DataType::LargeBinary, true).with_metadata(blob_meta),
    ]));
    let make_batch = |id: i32, payload: &[u8]| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![id])) as ArrayRef,
                Arc::new(LargeBinaryArray::from(vec![Some(payload)])) as ArrayRef,
            ],
        )
        .unwrap()
    };
    let committed_payload = vec![b'a'; 100 * 1024];
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(make_batch(1, &committed_payload))], schema.clone()),
        dir.as_str(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let blobs_dir = std::path::Path::new(dir.as_str()).join("_blobs");
    let committed_blobs: std::collections::BTreeSet<String> = std::fs::read_dir(&blobs_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(committed_blobs.len(), 1);

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    let staged_hex = format!("X'{}'", "bb".repeat(100 * 1024));
    let updated = tx
        .update()
        .unwrap()
        .update_where("id = 1")
        .unwrap()
        .set("blob", &staged_hex)
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(updated, 1);

    let after_stage_blobs: std::collections::BTreeSet<String> = std::fs::read_dir(&blobs_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(after_stage_blobs.len(), 2);

    // Concurrent update on row 1 forces a confirmed NotPublished conflict on tx.commit().
    let racer_hex = format!("X'{}'", "cc".repeat(100 * 1024));
    crate::dataset::UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 1")
        .unwrap()
        .set("blob", &racer_hex)
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();

    let err = tx
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .expect_err("conflicting staged blob update must fail");
    assert!(
        err.to_string().contains("Conflict")
            || matches!(
                err,
                Error::CommitConflict { .. }
                    | Error::RetryableCommitConflict { .. }
                    | Error::IncompatibleTransaction { .. }
            ),
        "unexpected error: {err:?}"
    );

    let remaining_blobs: std::collections::BTreeSet<String> = std::fs::read_dir(&blobs_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        remaining_blobs.is_superset(&committed_blobs),
        "committed blob must survive cleanup"
    );
    assert_eq!(
        remaining_blobs.len(),
        2,
        "conflicted staged update blob must be reclaimed (remaining: {remaining_blobs:?})"
    );
}

fn batch_stream(batch: RecordBatch) -> SendableRecordBatchStream {
    let schema = batch.schema();
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        futures::stream::once(async move { Ok(batch) }),
    ))
}

#[tokio::test]
async fn test_staged_delete_reading_list_conflicts_and_update_rebases_over_append() {
    use crate::dataset::MergeInsertWriteMode;
    use arrow_array::ListArray;
    use arrow_array::builder::{Int32Builder, ListBuilder};

    let dir = TempStrDir::default();
    let patch_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new(
            "tags",
            DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))),
            true,
        ),
    ]));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new(
            "tags",
            DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))),
            true,
        ),
        ArrowField::new("extra", DataType::Int32, false),
    ]));
    let build_tags = |rows: &[&[i32]]| -> ArrayRef {
        let mut builder = ListBuilder::new(Int32Builder::new());
        for items in rows {
            for &v in *items {
                builder.values().append_value(v);
            }
            builder.append(true);
        }
        Arc::new(ListArray::from(builder.finish()))
    };
    let initial = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            build_tags(&[&[1, 2], &[3]]),
            Arc::new(Int32Array::from(vec![10, 20])),
        ],
    )
    .unwrap();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![initial])
        .await
        .unwrap();

    // Case 1: staged delete reading List column conflicts with concurrent RewriteColumns on `tags`.
    let mut tx_del = dataset.begin_experimental_transaction().await.unwrap();
    assert_eq!(tx_del.delete("array_length(tags) > 1").await.unwrap(), 1);

    let patch = RecordBatch::try_new(
        patch_schema,
        vec![Arc::new(Int32Array::from(vec![1])), build_tags(&[&[]])],
    )
    .unwrap();
    let (after_mi, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute(batch_stream(patch))
        .await
        .unwrap();

    let err = tx_del
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .expect_err("delete reading List must conflict with concurrent RewriteColumns");
    assert!(
        matches!(
            err,
            Error::CommitConflict { .. }
                | Error::RetryableCommitConflict { .. }
                | Error::IncompatibleTransaction { .. }
        ),
        "unexpected error: {err:?}"
    );

    // Case 2: row-moving staged update on a table with a List column still rebases over append.
    let mut tx_upd = after_mi.begin_experimental_transaction().await.unwrap();
    assert_eq!(
        tx_upd
            .update()
            .unwrap()
            .update_where("id = 1")
            .unwrap()
            .set("id", "10")
            .unwrap()
            .execute()
            .await
            .unwrap(),
        1
    );
    let append_row = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![3])),
            build_tags(&[&[9]]),
            Arc::new(Int32Array::from(vec![30])),
        ],
    )
    .unwrap();
    InsertBuilder::new(after_mi)
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![append_row])
        .await
        .unwrap();

    let committed = tx_upd.commit().await.unwrap();
    assert_eq!(committed.count_rows(None).await.unwrap(), 3);
}

#[rstest]
#[tokio::test]
async fn test_staged_delete_nested_struct_conflicts_unpacked_and_packed(
    #[values(false, true)] packed: bool,
) {
    use crate::dataset::MergeInsertWriteMode;
    use arrow_array::StructArray;
    use arrow_schema::Fields;

    let dir = TempStrDir::default();
    let struct_fields: Fields = vec![
        ArrowField::new("x", DataType::Int32, false),
        ArrowField::new("y", DataType::Int32, false),
    ]
    .into();
    let mut struct_field = ArrowField::new("s", DataType::Struct(struct_fields.clone()), true);
    if packed {
        struct_field = struct_field.with_metadata(HashMap::from([(
            "lance-encoding:packed".to_string(),
            "true".to_string(),
        )]));
    }
    let patch_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        struct_field.clone(),
    ]));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        struct_field,
        ArrowField::new("extra", DataType::Int32, false),
    ]));
    let build_struct = |xs: &[i32], ys: &[i32]| -> ArrayRef {
        Arc::new(StructArray::new(
            struct_fields.clone(),
            vec![
                Arc::new(Int32Array::from(xs.to_vec())),
                Arc::new(Int32Array::from(ys.to_vec())),
            ],
            None,
        ))
    };
    let initial = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            build_struct(&[1, 2], &[10, 20]),
            Arc::new(Int32Array::from(vec![100, 200])),
        ],
    )
    .unwrap();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![initial])
        .await
        .unwrap();
    assert_eq!(
        dataset.schema().field("s").unwrap().is_packed_struct(),
        packed
    );

    // Concurrent RewriteColumns on struct `s` must cause staged delete("s.x = 1") to conflict.
    let mut tx_del = dataset.begin_experimental_transaction().await.unwrap();
    assert_eq!(tx_del.delete("s.x = 1").await.unwrap(), 1);

    let patch = RecordBatch::try_new(
        patch_schema,
        vec![
            Arc::new(Int32Array::from(vec![1])),
            build_struct(&[99], &[10]),
        ],
    )
    .unwrap();
    let (after_mi, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute(batch_stream(patch))
        .await
        .unwrap();
    let err = tx_del
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .expect_err("delete(\"s.x = 1\") must conflict with RewriteColumns on `s`");
    assert!(
        matches!(
            err,
            Error::CommitConflict { .. }
                | Error::RetryableCommitConflict { .. }
                | Error::IncompatibleTransaction { .. }
        ),
        "unexpected error: {err:?}"
    );

    // Packed structs also rebase over concurrent appends because `s` is assertable.
    if packed {
        let mut tx_rebase = after_mi.begin_experimental_transaction().await.unwrap();
        assert_eq!(tx_rebase.delete("s.x = 2").await.unwrap(), 1);
        let extra = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![3])),
                build_struct(&[3], &[30]),
                Arc::new(Int32Array::from(vec![300])),
            ],
        )
        .unwrap();
        InsertBuilder::new(after_mi)
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![extra])
            .await
            .unwrap();
        let committed = tx_rebase.commit().await.unwrap();
        assert_eq!(committed.count_rows(None).await.unwrap(), 2);
    }
}

#[tokio::test]
async fn test_staged_update_committed_and_local_rebases_over_concurrent_append() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 2,
            ..Default::default()
        })
        .execute(vec![kv_batch(&[
            (1, Some("a"), Some(10)),
            (2, Some("b"), Some(20)),
        ])])
        .await
        .unwrap();
    let before = read_lineage_by_id(&dataset).await;

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append(vec![kv_batch(&[(3, Some("c"), Some(30))])])
        .await
        .unwrap();

    // Update one committed row (id=2) and one uncommitted staged row (id=3).
    let updated = tx
        .update()
        .unwrap()
        .update_where("id = 2 OR id = 3")
        .unwrap()
        .set("val", "'updated'")
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(updated, 2);

    // Concurrent append lands v2 before `tx` commits at v3.
    InsertBuilder::new(Arc::new(dataset))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![kv_batch(&[(99, Some("concurrent"), Some(990))])])
        .await
        .unwrap();

    let committed = tx.commit().await.unwrap();
    committed.validate().await.unwrap();
    assert_eq!(committed.version().version, 3);
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (1, (Some("a".into()), Some(10))),
            (2, (Some("updated".into()), Some(20))),
            (3, (Some("updated".into()), Some(30))),
            (99, (Some("concurrent".into()), Some(990))),
        ])
    );

    let after = read_lineage_by_id(&committed).await;
    // Committed row 2 keeps its row ID and created_at=1, with last_updated_at=3.
    assert_eq!(after[&2].0, before[&2].0);
    assert_eq!(after[&2].1, 1);
    assert_eq!(after[&2].2, 3);
    // Uncommitted row 3 receives a fresh row ID above concurrent row 99 and created_at=3.
    assert!(after[&3].0 > after[&99].0);
    assert_eq!(after[&3].1, 3);
    assert_eq!(after[&3].2, 3);
}

#[tokio::test]
async fn test_staged_update_same_uncommitted_row_twice() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(&[(1, Some("a"), Some(10))])])
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append(vec![kv_batch(&[(2, Some("b"), Some(20))])])
        .await
        .unwrap();
    assert_eq!(
        tx.update()
            .unwrap()
            .update_where("id = 2")
            .unwrap()
            .set("val", "'b1'")
            .unwrap()
            .execute()
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        tx.update()
            .unwrap()
            .update_where("id = 2")
            .unwrap()
            .set("val", "'b2'")
            .unwrap()
            .set("extra", "22")
            .unwrap()
            .execute()
            .await
            .unwrap(),
        1
    );

    let committed = tx.commit().await.unwrap();
    committed.validate().await.unwrap();
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (1, (Some("a".into()), Some(10))),
            (2, (Some("b2".into()), Some(22))),
        ])
    );
}

#[tokio::test]
async fn test_staged_delete_last_updated_at_version_conflicts_with_rewrite_columns() {
    use crate::dataset::MergeInsertWriteMode;

    // Case A: _rowid + _row_last_updated_at_version must conflict when RewriteColumns
    // advances the row's _row_last_updated_at_version concurrently.
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(&[
            (1, Some("a"), Some(10)),
            (2, Some("b"), Some(20)),
        ])])
        .await
        .unwrap();

    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    assert_eq!(
        tx.delete("_rowid = 0 AND _row_last_updated_at_version = 1")
            .await
            .unwrap(),
        1
    );

    let patch_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("extra", DataType::Int32, true),
    ]));
    let patch = RecordBatch::try_new(
        patch_schema,
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(Int32Array::from(vec![99])),
        ],
    )
    .unwrap();
    let (after_mi, _) = MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute(batch_stream(patch))
        .await
        .unwrap();

    let err = tx
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .expect_err(
            "delete fencing _row_last_updated_at_version must conflict with RewriteColumns",
        );
    assert!(
        matches!(
            err,
            Error::CommitConflict { .. }
                | Error::RetryableCommitConflict { .. }
                | Error::IncompatibleTransaction { .. }
        ),
        "unexpected error: {err:?}"
    );
    let latest = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(
        read_kv_map(&latest).await,
        BTreeMap::from([
            (1, (Some("a".into()), Some(99))),
            (2, (Some("b".into()), Some(20))),
        ])
    );

    // Case B: immutable system columns (_rowid, _row_created_at_version) still rebase over append.
    let mut tx_imm = after_mi.begin_experimental_transaction().await.unwrap();
    assert_eq!(
        tx_imm
            .delete("_rowid = 0 AND _row_created_at_version = 1")
            .await
            .unwrap(),
        1
    );
    let after_append = InsertBuilder::new(after_mi)
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![kv_batch(&[(3, Some("c"), Some(30))])])
        .await
        .unwrap();
    let committed = tx_imm.commit().await.unwrap();
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (2, (Some("b".into()), Some(20))),
            (3, (Some("c".into()), Some(30))),
        ])
    );

    // Case C: _rowoffset shifts when an earlier fragment loses rows and must pin base version.
    let offset_dir = TempStrDir::default();
    let offset_ds = InsertBuilder::new(offset_dir.as_str())
        .with_params(&WriteParams {
            max_rows_per_file: 1,
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(&[
            (1, Some("a"), Some(10)),
            (2, Some("b"), Some(20)),
        ])])
        .await
        .unwrap();
    let mut tx_offset = offset_ds.begin_experimental_transaction().await.unwrap();
    assert_eq!(tx_offset.delete("_rowoffset = 1").await.unwrap(), 1);
    let mut concurrent = offset_ds;
    concurrent.delete("id = 1").await.unwrap();
    let err = tx_offset
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .expect_err("delete reading _rowoffset must conflict after concurrent deletion");
    assert!(
        matches!(
            err,
            Error::CommitConflict { .. }
                | Error::RetryableCommitConflict { .. }
                | Error::IncompatibleTransaction { .. }
        ),
        "unexpected error: {err:?}"
    );

    // Case D: staged update filtering on _rowoffset also pins base version.
    let mut tx_upd_offset = after_append.begin_experimental_transaction().await.unwrap();
    assert_eq!(
        tx_upd_offset
            .update()
            .unwrap()
            .update_where("_rowoffset = 0")
            .unwrap()
            .set("extra", "123")
            .unwrap()
            .execute()
            .await
            .unwrap(),
        1
    );
    assert!(tx_upd_offset.state.changes.requires_original_version());
}

#[tokio::test]
async fn test_staged_update_partial_rewrite_of_earlier_local_update_fragment() {
    let dir = TempStrDir::default();
    let dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![kv_batch(&[
            (1, Some("a"), Some(10)),
            (2, Some("b"), Some(20)),
            (3, Some("c"), Some(30)),
        ])])
        .await
        .unwrap();
    let before = read_lineage_by_id(&dataset).await;

    // Case A: update all rows into one local fragment L0, then partially update one row (id = 1).
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    assert_eq!(
        tx.update()
            .unwrap()
            .set("extra", "extra + 1")
            .unwrap()
            .execute()
            .await
            .unwrap(),
        3
    );
    assert_eq!(
        tx.update()
            .unwrap()
            .update_where("id = 1")
            .unwrap()
            .set("val", "'a2'")
            .unwrap()
            .execute()
            .await
            .unwrap(),
        1
    );

    let committed = tx.commit().await.unwrap();
    committed.validate().await.unwrap();
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (1, (Some("a2".into()), Some(11))),
            (2, (Some("b".into()), Some(21))),
            (3, (Some("c".into()), Some(31))),
        ])
    );
    let after = read_lineage_by_id(&committed).await;
    for id in [1, 2, 3] {
        assert_eq!(after[&id].0, before[&id].0);
        assert_eq!(after[&id].1, 1);
        assert_eq!(after[&id].2, 2);
    }

    // Case B: chained update(all) -> delete(id = 3) -> update(id = 1) -> update(id = 2).
    let mut tx2 = committed.begin_experimental_transaction().await.unwrap();
    assert_eq!(
        tx2.update()
            .unwrap()
            .set("extra", "extra + 10")
            .unwrap()
            .execute()
            .await
            .unwrap(),
        3
    );
    assert_eq!(tx2.delete("id = 3").await.unwrap(), 1);
    assert_eq!(
        tx2.update()
            .unwrap()
            .update_where("id = 1")
            .unwrap()
            .set("val", "'a3'")
            .unwrap()
            .execute()
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        tx2.update()
            .unwrap()
            .update_where("id = 2")
            .unwrap()
            .set("val", "'b3'")
            .unwrap()
            .execute()
            .await
            .unwrap(),
        1
    );

    let committed2 = tx2.commit().await.unwrap();
    committed2.validate().await.unwrap();
    assert_eq!(
        read_kv_map(&committed2).await,
        BTreeMap::from([
            (1, (Some("a3".into()), Some(21))),
            (2, (Some("b3".into()), Some(31))),
        ])
    );
    let after2 = read_lineage_by_id(&committed2).await;
    for id in [1, 2] {
        assert_eq!(after2[&id].0, before[&id].0);
        assert_eq!(after2[&id].1, 1);
        assert_eq!(after2[&id].2, 3);
    }
}

async fn restore_fragment(dataset: Dataset, original: lance_table::format::Fragment) -> Dataset {
    let restore = crate::dataset::transaction::Transaction::new(
        dataset.version().version,
        crate::dataset::transaction::Operation::Delete {
            updated_fragments: vec![original],
            deleted_fragment_ids: vec![],
            predicate: String::new(),
        },
        None,
    );
    CommitBuilder::new(Arc::new(dataset))
        .execute(restore)
        .await
        .unwrap()
}

#[tokio::test]
async fn test_mixed_v1_update_conflicts_on_v2_delete_then_v1_undelete() {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![kv_batch(&[
            (0, Some("zero"), Some(0)),
            (1, Some("one"), Some(1)),
            (2, Some("two"), Some(2)),
        ])])
        .await
        .unwrap();
    let read = Arc::new(dataset.clone());
    let original = read.fragments()[0].clone();

    let staged = MergeInsertBuilder::try_new(read.clone(), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .try_build()
        .unwrap()
        .execute_uncommitted_batches(vec![kv_batch(&[(1, Some("updated"), Some(10))])])
        .await
        .unwrap();
    let affected = staged.affected_rows.unwrap();

    let mut v2_del = dataset.begin_experimental_transaction().await.unwrap();
    assert_eq!(v2_del.delete("id = 1").await.unwrap(), 1);
    dataset = v2_del.commit().await.unwrap();
    restore_fragment(dataset, original).await;

    let err = CommitBuilder::new(read)
        .with_affected_rows(affected)
        .with_inserted_row_count(staged.stats.num_inserted_rows)
        .execute(staged.transaction)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::RetryableCommitConflict { .. }),
        "expected RetryableCommitConflict, got {err}"
    );
}

#[rstest]
#[case::v2_delete(true)]
#[case::v1_delete(false)]
#[tokio::test]
async fn test_v2_delete_conflicts_on_delete_then_v1_undelete(#[case] use_v2_delete: bool) {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![kv_batch(&[
            (0, Some("zero"), Some(0)),
            (1, Some("one"), Some(1)),
        ])])
        .await
        .unwrap();
    let original = dataset.fragments()[0].clone();

    let mut pending = dataset.begin_experimental_transaction().await.unwrap();
    assert_eq!(pending.delete("id = 1").await.unwrap(), 1);

    if use_v2_delete {
        let mut v2_del = dataset.begin_experimental_transaction().await.unwrap();
        assert_eq!(v2_del.delete("id = 1").await.unwrap(), 1);
        dataset = v2_del.commit().await.unwrap();
    } else {
        dataset.delete("id = 1").await.unwrap();
    }
    restore_fragment(dataset, original).await;

    let err = pending
        .commit_with()
        .with_max_retries(0)
        .execute()
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::RetryableCommitConflict { .. }),
        "expected RetryableCommitConflict, got {err}"
    );
}

#[tokio::test]
async fn test_disjoint_v1_update_commutes_over_v1_delete_undelete_and_v2_append() {
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .execute(vec![kv_batch(&[
            (0, Some("zero"), Some(0)),
            (1, Some("one"), Some(1)),
            (2, Some("two"), Some(2)),
        ])])
        .await
        .unwrap();
    let read = Arc::new(dataset.clone());
    let original = read.fragments()[0].clone();

    let staged = MergeInsertBuilder::try_new(read.clone(), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .try_build()
        .unwrap()
        .execute_uncommitted_batches(vec![kv_batch(&[(1, Some("updated"), Some(10))])])
        .await
        .unwrap();
    let affected = staged.affected_rows.unwrap();

    dataset.delete("id = 0").await.unwrap();
    dataset = restore_fragment(dataset, original).await;

    // Unrelated CompositeOperation puts a V2 commit in the rebase window.
    let mut tx_append = dataset.begin_experimental_transaction().await.unwrap();
    tx_append
        .append(vec![kv_batch(&[(3, Some("three"), Some(3))])])
        .await
        .unwrap();
    tx_append.commit().await.unwrap();

    let committed = CommitBuilder::new(read)
        .with_affected_rows(affected)
        .with_inserted_row_count(staged.stats.num_inserted_rows)
        .execute(staged.transaction)
        .await
        .unwrap();
    assert_eq!(
        read_kv_map(&committed).await,
        BTreeMap::from([
            (0, (Some("zero".into()), Some(0))),
            (1, (Some("updated".into()), Some(10))),
            (2, (Some("two".into()), Some(2))),
            (3, (Some("three".into()), Some(3))),
        ])
    );
}

/// A row of `id, s: { x, t: { y, z } }` for each id, every value equal to the id.
fn nested_batch(ids: &[i32]) -> RecordBatch {
    use arrow_array::StructArray;

    let int = |name: &str| Arc::new(ArrowField::new(name, DataType::Int32, true));
    let values = || Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef;
    let t = StructArray::from(vec![(int("y"), values()), (int("z"), values())]);
    let t_field = Arc::new(ArrowField::new("t", t.data_type().clone(), true));
    let s = StructArray::from(vec![
        (int("x"), values()),
        (t_field, Arc::new(t) as ArrayRef),
    ]);
    RecordBatch::try_from_iter([("id", values()), ("s", Arc::new(s) as ArrayRef)]).unwrap()
}

enum Change {
    /// UPDATE t SET .1 = .2 WHERE .0
    Update(&'static str, &'static str, &'static str),
    /// Append row 3, then delete it by this predicate.
    DeleteOwnRow(&'static str),
}

#[rstest]
#[case::column(col("id"), &["id"])]
#[case::qualified(col("s.x"), &["s.x"])]
#[case::nested(col("s").field("x"), &["s.x"])]
#[case::dotted_name(ident("a.b"), &["`a.b`"])]
#[case::several(col("s").field("x").gt(col("id")), &["id", "s.x"])]
fn test_field_paths_read(#[case] expr: Expr, #[case] expected: &[&str]) {
    let paths: Vec<_> = field_paths_read(&expr).into_iter().collect();
    assert_eq!(paths, expected);
}

/// A pending change that names a field conflicts with a drop of that field,
/// even if the only rows it touches are its own.
#[rstest]
#[case::set_target_in_a_dropped_struct(Change::Update("id = 1", "s.x", "5"), "s", true)]
#[case::set_reads_a_dropped_field(Change::Update("id = 1", "id", "s.x"), "s.x", true)]
#[case::set_reads_a_deeper_field(Change::Update("id = 1", "id", "s.t.y"), "s.t.y", true)]
#[case::where_reads_a_dropped_field(Change::Update("s.t.y = 1", "id", "5"), "s.t.y", true)]
#[case::own_row(Change::DeleteOwnRow("id = 3"), "id", true)]
#[case::own_row_by_a_nested_field(Change::DeleteOwnRow("s.t.y = 3"), "s.t.y", true)]
#[case::own_row_and_an_unread_field(Change::DeleteOwnRow("s.t.y = 3"), "s.t.z", false)]
#[tokio::test]
async fn test_staged_change_over_a_drop_of_a_field(
    #[case] change: Change,
    #[case] dropped: &str,
    #[case] conflicts: bool,
) {
    let mut dataset = InsertBuilder::new("memory://")
        .execute(vec![nested_batch(&[1, 2])])
        .await
        .unwrap();
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    let changed = match change {
        Change::Update(filter, column, value) => {
            let update = tx.update().unwrap().update_where(filter).unwrap();
            update.set(column, value).unwrap().execute().await.unwrap()
        }
        Change::DeleteOwnRow(filter) => {
            tx.append(vec![nested_batch(&[3])]).await.unwrap();
            tx.delete(filter).await.unwrap()
        }
    };
    assert_eq!(changed, 1);
    dataset.drop_columns(&[dropped]).await.unwrap();

    let result = tx.commit_with().with_max_retries(0).execute().await;
    if conflicts {
        let error = result.unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error:?}"
        );
    } else {
        assert_eq!(result.unwrap().count_rows(None).await.unwrap(), 2);
    }
}

#[tokio::test]
async fn test_staged_drops_cannot_together_drop_every_column() {
    let dataset = InsertBuilder::new("memory://")
        .execute(vec![kv_batch(&[(1, Some("a"), Some(10))])])
        .await
        .unwrap();
    let mut first = dataset.begin_experimental_transaction().await.unwrap();
    let mut second = dataset.begin_experimental_transaction().await.unwrap();
    let stage = |tx: &mut StagedTransaction, columns: &[&str]| {
        tx.state.changes.stage_drop_columns(columns).unwrap();
    };
    stage(&mut first, &["id", "val"]);
    stage(&mut second, &["extra"]);

    let latest = first.commit().await.unwrap();
    let error = second.commit().await.unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error:?}"
    );
    assert_eq!(
        latest.latest_version_id().await.unwrap(),
        latest.version_id()
    );
}
