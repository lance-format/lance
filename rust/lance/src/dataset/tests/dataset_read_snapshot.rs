// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::RecordBatchReader;
use arrow_array::types::Int32Type;
use lance_core::Error;
use lance_core::utils::tempfile::TempStrDir;
use lance_datagen::{BatchCount, RowCount, array, gen_batch};

use crate::Dataset;
use crate::dataset::write::{CommitBuilder, DeleteBuilder};

fn id_rows(start: i32) -> impl RecordBatchReader + Send + 'static {
    gen_batch()
        .col("id", array::step_custom::<Int32Type>(start, 1))
        .into_reader_rows(RowCount::from(2), BatchCount::from(1))
}

/// https://github.com/lance-format/lance/issues/12957
#[tokio::test]
async fn test_read_snapshot_protects_recreated_branch_from_staged_delete() {
    let tempdir = TempStrDir::default();
    let mut main = Dataset::write(id_rows(0), tempdir.as_str(), None)
        .await
        .unwrap();
    let mut old = main.create_branch("x", 1, None).await.unwrap();
    old.append(id_rows(10), None).await.unwrap();
    let snapshot = old.read_snapshot().await.unwrap();
    let staged = DeleteBuilder::new(Arc::new(old), "id >= 10")
        .execute_uncommitted()
        .await
        .unwrap();
    assert_eq!(staged.num_deleted_rows, 2);

    main.delete_branch("x").await.unwrap();
    let mut recreated = main.create_branch("x", 1, None).await.unwrap();
    recreated.append(id_rows(20), None).await.unwrap();
    assert_eq!(recreated.version_id(), snapshot.version());

    let fresh = Dataset::open(recreated.uri()).await.unwrap();
    let error = CommitBuilder::new(Arc::new(fresh))
        .with_read_snapshot(snapshot)
        .execute(staged.transaction)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert!(error.to_string().contains("recreated"), "{error}");

    let latest = main.checkout_branch("x").await.unwrap();
    assert_eq!(latest.version_id(), recreated.version_id());
    assert_eq!(latest.count_rows(None).await.unwrap(), 4);
}
