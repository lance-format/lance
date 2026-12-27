// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Fail-closed guards for copying a B-layout table: branch, shallow clone and
//! deep clone (plain and resumable) refuse before copying anything.

use std::sync::Arc;

use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};

use crate::Dataset;
use crate::dataset::{ColumnGroupMode, WriteParams};

async fn grouped_dataset(uri: &str) -> Dataset {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..4)) as ArrayRef,
            Arc::new(Int32Array::from_iter_values(10..14)) as ArrayRef,
        ],
    )
    .unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        uri,
        Some(WriteParams {
            column_groups: ColumnGroupMode::Fixed(2),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

fn assert_copy_refused(error: lance_core::Error, operation: &str) {
    assert!(
        matches!(error, lance_core::Error::NotSupported { .. }),
        "unexpected error: {error}"
    );
    let message = error.to_string();
    assert!(
        message.contains("column-group"),
        "unexpected error: {message}"
    );
    assert!(message.contains(operation), "unexpected error: {message}");
}

#[tokio::test]
async fn deep_clone_and_shallow_clone_refuse_a_grouped_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source");
    let mut dataset = grouped_dataset(source.to_str().unwrap()).await;
    assert!(dataset.manifest.has_column_groups());

    let target = dir.path().join("deep-clone");
    let error = dataset
        .deep_clone(target.to_str().unwrap(), 1, None)
        .await
        .expect_err("deep clone of a grouped dataset is refused");
    assert_copy_refused(error, "deep clone");
    assert!(!target.exists(), "nothing may be copied before the refusal");

    let target = dir.path().join("deep-clone-resume");
    let error = dataset
        .deep_clone_with_resume(target.to_str().unwrap(), 1, None, true)
        .await
        .expect_err("resumable deep clone of a grouped dataset is refused");
    assert_copy_refused(error, "deep clone");
    assert!(!target.exists(), "nothing may be copied before the refusal");

    let target = dir.path().join("shallow-clone");
    let error = dataset
        .shallow_clone(target.to_str().unwrap(), 1, None)
        .await
        .expect_err("shallow clone of a grouped dataset is refused");
    assert_copy_refused(error, "shallow clone");
    assert!(!target.exists(), "nothing may be copied before the refusal");
}

#[tokio::test]
async fn branch_refuses_a_grouped_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source");
    let mut dataset = grouped_dataset(source.to_str().unwrap()).await;

    let error = dataset
        .create_branch("grouped", 1, None)
        .await
        .expect_err("branch of a grouped dataset is refused");
    assert_copy_refused(error, "branch");

    let error = dataset
        .reserve_branch("grouped-reserved", 1)
        .await
        .expect_err("branch reservation on a grouped dataset is refused");
    assert_copy_refused(error, "branch");
}
