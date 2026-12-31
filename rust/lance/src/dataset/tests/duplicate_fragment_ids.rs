// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{Int32Array, RecordBatch};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_core::Error;
use lance_core::utils::tempfile::TempStrDir;
use lance_table::io::commit::write_manifest_file_to_path;
use rstest::rstest;

use crate::Dataset;
use crate::dataset::transaction::{Operation, RewriteGroup, Transaction};
use crate::dataset::write::{CommitBuilder, InsertBuilder, WriteMode, WriteParams};
use crate::dataset::{MergeInsertBuilder, UpdateBuilder, WhenMatched, WhenNotMatched};

fn id_batch(ids: impl IntoIterator<Item = i32>) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        false,
    )]));
    RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from_iter_values(ids))]).unwrap()
}

async fn create_dataset_with_fragment_ids(dir: &str, fragment_ids: &[u64]) -> (Dataset, u64) {
    let mut ds = InsertBuilder::new(dir)
        .execute(vec![id_batch(0..5)])
        .await
        .unwrap();
    for idx in 1..fragment_ids.len() {
        let start = (idx as i32) * 100;
        ds = InsertBuilder::new(Arc::new(ds))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![id_batch(start..(start + 5))])
            .await
            .unwrap();
    }
    let good_version = ds.manifest.version;
    let mut manifest = (*ds.manifest).clone();
    manifest.version += 1;
    for (frag, &id) in Arc::make_mut(&mut manifest.fragments)
        .iter_mut()
        .zip(fragment_ids)
    {
        frag.id = id;
    }
    manifest.max_fragment_id = fragment_ids.iter().copied().max().map(|id| id as u32);
    ds.commit_handler()
        .commit(
            &mut manifest,
            None,
            &ds.table_state.base,
            &ds.table_state.storage,
            write_manifest_file_to_path,
            ds.manifest_location().naming_scheme,
            None,
        )
        .await
        .unwrap();
    (Dataset::open(dir).await.unwrap(), good_version)
}

async fn sorted_ids(dataset: &Dataset) -> Vec<i32> {
    let batch = dataset.scan().try_into_batch().await.unwrap();
    let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort();
    ids
}

#[rstest]
#[case::pair(&[0, 0])]
#[case::leading_dup(&[0, 0, 1])]
#[case::unsorted_dup(&[0, 1, 0])]
#[tokio::test]
async fn test_duplicate_fragment_id_commits_refused_and_repairs_succeed(
    #[case] fragment_ids: &[u64],
) {
    let dir = TempStrDir::default();
    let (ds, good_version) = create_dataset_with_fragment_ids(dir.as_str(), fragment_ids).await;
    let before_version = ds.manifest.version;
    let expected_ids = sorted_ids(&ds).await;

    let mut merge = MergeInsertBuilder::try_new(Arc::new(ds.clone()), vec!["id".into()]).unwrap();
    merge
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll);
    let Operation::Append {
        fragments: rewrite_new,
    } = InsertBuilder::new(Arc::new(ds.clone()))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute_uncommitted(vec![id_batch(0..5)])
        .await
        .unwrap()
        .operation
    else {
        unreachable!();
    };
    let rewrite_tx = Transaction::new(
        before_version,
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: vec![ds.manifest.fragments[0].clone()],
                new_fragments: rewrite_new,
            }],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        },
        None,
    );

    let errors = vec![
        ds.clone().delete("id < 5").await.unwrap_err(),
        ds.clone().delete("true").await.unwrap_err(),
        UpdateBuilder::new(Arc::new(ds.clone()))
            .update_where("id < 5")
            .unwrap()
            .set("id", "id + 1000")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap_err(),
        merge
            .try_build()
            .unwrap()
            .execute_batches(vec![id_batch([0, 999])])
            .await
            .unwrap_err(),
        InsertBuilder::new(Arc::new(ds.clone()))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![id_batch(500..505)])
            .await
            .unwrap_err(),
        CommitBuilder::new(Arc::new(ds.clone()))
            .execute(rewrite_tx)
            .await
            .unwrap_err(),
    ];
    for err in errors {
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string()
                .contains("already contains two fragments with id 0"),
            "{err}"
        );
    }
    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(reopened.manifest.version, before_version);
    assert_eq!(sorted_ids(&reopened).await, expected_ids);

    // Restore repairs the table and re-enables mutations.
    ds.checkout_version(good_version)
        .await
        .unwrap()
        .restore()
        .await
        .unwrap();
    let mut restored = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(sorted_ids(&restored).await, expected_ids);
    assert_eq!(
        restored
            .manifest
            .fragments
            .iter()
            .map(|f| f.id)
            .collect::<HashSet<_>>()
            .len(),
        restored.manifest.fragments.len()
    );
    restored.delete("id < 5").await.unwrap();
    assert_eq!(
        sorted_ids(&Dataset::open(dir.as_str()).await.unwrap()).await,
        expected_ids
            .iter()
            .copied()
            .filter(|&id| id >= 5)
            .collect::<Vec<_>>()
    );

    // Overwrite also repairs a duplicate-ID table.
    let ov_dir = TempStrDir::default();
    let (ov_ds, _) = create_dataset_with_fragment_ids(ov_dir.as_str(), fragment_ids).await;
    InsertBuilder::new(Arc::new(ov_ds))
        .with_params(&WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        })
        .execute(vec![id_batch(900..903)])
        .await
        .unwrap();
    let ov_reopened = Dataset::open(ov_dir.as_str()).await.unwrap();
    assert_eq!(sorted_ids(&ov_reopened).await, vec![900, 901, 902]);
}

#[tokio::test]
async fn test_unsorted_unique_fragment_ids_still_commit() {
    let dir = TempStrDir::default();
    let (ds, _) = create_dataset_with_fragment_ids(dir.as_str(), &[2, 0, 1]).await;
    let mut appended = InsertBuilder::new(Arc::new(ds))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![id_batch(300..305)])
        .await
        .unwrap();
    appended.delete("id < 5").await.unwrap();
    assert_eq!(
        sorted_ids(&Dataset::open(dir.as_str()).await.unwrap()).await,
        (100..105)
            .chain(200..205)
            .chain(300..305)
            .collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn test_rewrite_prereserved_collides_with_untouched_live_fragment_without_data_loss() {
    let dir = TempStrDir::default();
    let (ds, _) = create_dataset_with_fragment_ids(dir.as_str(), &[0, 1, 5]).await;
    let before_version = ds.manifest.version;
    let expected_ids = sorted_ids(&ds).await;

    let Operation::Append {
        fragments: mut new_fragments,
    } = InsertBuilder::new(Arc::new(ds.clone()))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute_uncommitted(vec![id_batch(0..5)])
        .await
        .unwrap()
        .operation
    else {
        unreachable!();
    };
    // Pre-reserve id 5, colliding with the untouched live fragment 5.
    new_fragments[0].id = 5;

    let rewrite_tx = Transaction::new(
        before_version,
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: vec![
                    ds.manifest.fragments[0].clone(),
                    ds.manifest.fragments[1].clone(),
                ],
                new_fragments,
            }],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        },
        None,
    );
    let err = CommitBuilder::new(Arc::new(ds))
        .execute(rewrite_tx)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    assert!(
        err.to_string()
            .contains("would produce two fragments with id 5"),
        "{err}"
    );
    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(reopened.manifest.version, before_version);
    assert_eq!(sorted_ids(&reopened).await, expected_ids);
}
