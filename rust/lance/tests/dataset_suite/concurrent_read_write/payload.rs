// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;
use std::time::Duration;

use arrow_array::{
    RecordBatch, StringArray,
    cast::AsArray,
    record_batch,
    types::{Int32Type, UInt64Type},
};
use arrow_select::concat::concat_batches;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::physical_plan::{
    ChildrenPropertiesMode, ReplaceChildrenOptions, stream::RecordBatchStreamAdapter,
};
use futures::TryStreamExt;
use lance_core::utils::tempfile::TempStrDir;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_datafusion::exec::{OneShotExec, execute_plan};
use lance_index::{IndexType, scalar::ScalarIndexParams};
use tokio::sync::Notify;

use lance::Dataset;
use lance::dataset::{
    UpdateBuilder,
    scanner::{MaterializationStyle, Scanner},
    write::{InsertBuilder, WriteParams},
};
use lance::index::DatasetIndexExt;
use lance::io::exec::{filtered_read::EvaluatedIndex, scalar_index::ScalarIndexExec};
use lance::utils::test::internals::ScannerInternals;
use lance_file::version::LanceFileVersion;

fn query(dataset: &Dataset, indexed: bool) -> Scanner {
    let mut scan = dataset.scan();
    scan.materialization_style(MaterializationStyle::AllLate)
        .use_stats(false)
        .use_scalar_index(indexed)
        .project(&["id", "payload"])
        .unwrap()
        .filter("member = 1")
        .unwrap();
    scan
}

fn pairs(batch: &RecordBatch) -> Vec<(i32, String)> {
    let ids = batch["id"].as_primitive::<Int32Type>();
    let values = batch["payload"]
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let mut pairs: Vec<_> = (0..batch.num_rows())
        .map(|i| (ids.value(i), values.value(i).to_owned()))
        .collect();
    pairs.sort();
    pairs
}

async fn address_of_zero(dataset: &Dataset) -> u64 {
    let row = dataset
        .scan()
        .filter("id = 0")
        .unwrap()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(row.num_rows(), 1);
    row[ROW_ADDR].as_primitive::<UInt64Type>().value(0)
}

#[rstest::rstest]
#[case::ordinary_filter(false, LanceFileVersion::Stable)]
#[case::btree(true, LanceFileVersion::Stable)]
#[case::legacy_btree(true, LanceFileVersion::Legacy)]
#[tokio::test]
async fn payload_fetch_across_row_update(#[case] indexed: bool, #[case] storage: LanceFileVersion) {
    let dir = TempStrDir::default();
    let payloads: Vec<_> = (0..4)
        .map(|id| format!("payload-{id}-").repeat(32))
        .collect();
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("member", Int32, [1, 0, 1, 0]),
        (
            "payload",
            Utf8,
            payloads.iter().map(String::as_str).collect::<Vec<_>>()
        )
    )
    .unwrap();
    let mut writer = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            data_storage_version: Some(storage),
            ..Default::default()
        })
        .execute(vec![batch])
        .await
        .unwrap();
    if indexed {
        writer
            .create_index(
                &["member"],
                IndexType::BTree,
                Some("members".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
    }
    let old = Dataset::open(dir.as_str()).await.unwrap();
    let scan = query(&old, indexed);
    let explanation = scan.explain_plan(false).await.unwrap();
    // Both MaterializeIndex (legacy) and ScalarIndexQuery name the selected BTree.
    assert_eq!(
        explanation.contains("@members(BTree)"),
        indexed,
        "{explanation}"
    );
    let expected_old = vec![(0, payloads[0].clone()), (2, payloads[2].clone())];
    let expected_new = if indexed {
        vec![(1, "moved".to_owned()), (2, payloads[2].clone())]
    } else {
        vec![(0, "moved".to_owned()), (2, payloads[2].clone())]
    };
    let old_address = address_of_zero(&old).await;
    let selected = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let mut boundaries = 0;
    // Keep the scanner's real selector and payload operators. Hold their connecting
    // stream after it has produced the candidate IDs and before it yields to take.
    let plan = scan
        .create_plan()
        .await
        .unwrap()
        .transform_up(|node| {
            let children = node.children();
            if let [child] = children.as_slice() {
                let schema = child.schema();
                let id_column = [ROW_ID, ROW_ADDR]
                    .into_iter()
                    .find(|name| schema.index_of(name).is_ok());
                let from_btree = child.downcast_ref::<ScalarIndexExec>().is_some();
                if (id_column.is_some() || from_btree)
                    && schema.index_of("payload").is_err()
                    && node.schema().index_of("payload").is_ok()
                {
                    boundaries += 1;
                    let input = execute_plan(Arc::clone(child), scan.execution_options()).unwrap();
                    let (selected, release) = (selected.clone(), release.clone());
                    let candidate_schema = schema.clone();
                    let gated = futures::stream::once(async move {
                        let batches: Vec<_> = input.try_collect().await?;
                        let rows = concat_batches(&candidate_schema, &batches)?;
                        let mut ids = if let Some(column) = id_column {
                            rows[column].as_primitive::<UInt64Type>().values().to_vec()
                        } else {
                            let index = EvaluatedIndex::try_from_arrow(&rows).unwrap();
                            assert!(index.index_result().is_exact());
                            assert_eq!(
                                index.applicable_fragments().iter().collect::<Vec<_>>(),
                                [0]
                            );
                            (0..4)
                                .filter(|id| index.index_result().lower.selected(*id))
                                .collect()
                        };
                        ids.sort_unstable();
                        assert_eq!(ids, [0, 2]);
                        selected.notify_one();
                        release.notified().await;
                        Ok(rows)
                    });
                    let source = Arc::new(OneShotExec::new(Box::pin(
                        RecordBatchStreamAdapter::new(schema, gated),
                    )));
                    return Ok(Transformed::yes(node.replace_children(
                        vec![source],
                        ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
                    )?));
                }
            }
            Ok(Transformed::no(node))
        })
        .unwrap()
        .data;
    assert_eq!(boundaries, 1, "{explanation}");
    let mut rows = execute_plan(plan, scan.execution_options()).unwrap();
    let read = async {
        let batches: Vec<_> = (&mut rows).try_collect().await.unwrap();
        concat_batches(&rows.schema(), &batches).unwrap()
    };
    let (actual, ()) = tokio::time::timeout(Duration::from_secs(30), async {
        tokio::join!(read, async {
            selected.notified().await;
            let mut update = UpdateBuilder::new(Arc::new(writer))
                .update_where(if indexed { "id IN (0,1)" } else { "id = 0" })
                .unwrap()
                .set("payload", "'moved'")
                .unwrap();
            if indexed {
                update = update.set("member", "1 - member").unwrap();
            }
            let result = update.build().unwrap().execute().await.unwrap();
            assert_eq!(result.rows_updated, if indexed { 2 } else { 1 });
            let fresh = Dataset::open(dir.as_str()).await.unwrap();
            assert_eq!(fresh.version_id(), old.version_id() + 1);
            assert_ne!(address_of_zero(&fresh).await, old_address);
            let fresh_query = query(&fresh, indexed);
            if indexed {
                assert!(
                    fresh_query
                        .explain_plan(false)
                        .await
                        .unwrap()
                        .contains("@members(BTree)")
                );
            }
            assert_eq!(
                pairs(&fresh_query.try_into_batch().await.unwrap()),
                expected_new
            );
            assert_eq!(
                pairs(&query(&fresh, false).try_into_batch().await.unwrap()),
                expected_new
            );
            release.notify_one();
        })
    })
    .await
    .expect("reader must select the old matches before the update");
    assert_eq!(pairs(&actual), expected_old);
    assert_eq!(
        pairs(&query(&old, false).try_into_batch().await.unwrap()),
        expected_old
    );
}
