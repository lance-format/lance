// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A group action that spills to the external transaction file still commits,
//! decodes whole, and is read back by the conflict check of a later commit.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};

use crate::Dataset;
use crate::dataset::transaction::{Operation, Transaction};
use crate::dataset::{ColumnGroupMode, CommitBuilder, WriteDestination, WriteParams};
use crate::io::commit::MAX_INLINE_TRANSACTION_BYTES;
use lance_core::datatypes::Field as LanceField;
use lance_table::transaction::action::{
    Action, AddColumnGroup, AddField, CompositeOperation, DropColumnGroup, FieldRef, Ref,
    UpdateColumnGroup, UserStep,
};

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

fn rename_group(read_version: u64, name: &str, version: &str) -> Transaction {
    let update = UpdateColumnGroup::try_new(
        Ref::Committed(0),
        Some(name.into()),
        Some(version.into()),
        Vec::new(),
        Vec::new(),
        None,
        false,
    )
    .unwrap();
    Transaction::new(
        read_version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "rename the column group",
            vec![Action::UpdateColumnGroup(update)],
        )])),
        None,
    )
}

fn large_properties() -> HashMap<String, String> {
    let mut properties = HashMap::new();
    properties.insert(
        "payload".to_string(),
        "x".repeat(2 * MAX_INLINE_TRANSACTION_BYTES),
    );
    properties
}

fn int32_field(name: &str) -> LanceField {
    LanceField::try_from(ArrowField::new(name, DataType::Int32, true)).unwrap()
}

fn add_group_transaction(read_version: u64, field: &str, group: &str) -> Transaction {
    Transaction::new(
        read_version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "add a grouped column",
            vec![
                Action::AddField(AddField::new(0, int32_field(field))),
                Action::AddColumnGroup(
                    AddColumnGroup::try_new(
                        0,
                        group.into(),
                        "v1".into(),
                        vec![FieldRef::Local(0)],
                        None,
                    )
                    .unwrap(),
                ),
            ],
        )])),
        None,
    )
}

fn drop_group_transaction(read_version: u64, group_id: u32) -> Transaction {
    Transaction::new(
        read_version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "drop the column group",
            vec![Action::DropColumnGroup(DropColumnGroup::new(
                Ref::Committed(u64::from(group_id)),
            ))],
        )])),
        None,
    )
}

#[tokio::test]
async fn spilled_group_action_commits_decodes_and_is_rebased_over() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("grouped");
    let uri = uri.to_str().unwrap();
    let read = grouped_dataset(uri).await;
    assert!(read.manifest.has_column_groups());
    assert_eq!(read.manifest.column_groups.len(), 1);

    // Rename the group in a composite action set whose transaction is too big
    // to inline, so the group action only survives in the transaction file.
    let committed = CommitBuilder::new(WriteDestination::Dataset(Arc::new(read.clone())))
        .with_experimental_composite_operations(true)
        .with_transaction_properties(large_properties())
        .execute(rename_group(1, "price", "v1"))
        .await
        .unwrap();
    assert!(
        committed.manifest.transaction_section.is_none(),
        "the transaction must have spilled"
    );
    assert!(
        matches!(committed.manifest.transaction_file.as_deref(), Some(file) if !file.is_empty()),
        "the manifest must point at the spilled transaction"
    );

    // The spilled action decodes with its group field and values intact.
    let decoded = committed.read_transaction().await.unwrap().unwrap();
    let Operation::CompositeOperation(operation) = &decoded.operation else {
        panic!(
            "expected a composite operation, got {:?}",
            decoded.operation
        );
    };
    let action = operation.iter_actions().next().expect("one action");
    let Action::UpdateColumnGroup(update) = action else {
        panic!("expected an UpdateColumnGroup action, got {action:?}");
    };
    assert_eq!(update.name(), Some("price"));
    assert_eq!(update.version(), Some("v1"));
    assert_eq!(update.group(), Ref::Committed(0));

    // Reopening reads the renamed definition from the manifest state.
    let reopened = Dataset::open(uri).await.unwrap();
    let definitions = reopened.manifest.effective_column_groups().unwrap();
    assert_eq!(definitions.len(), 1);
    assert_eq!(
        (
            definitions[0].name.as_str(),
            definitions[0].version.as_str(),
            definitions[0].field_ids.clone(),
        ),
        ("price", "v1", vec![0, 1])
    );
    assert_eq!(reopened.manifest.column_manifests.len(), 1);

    // A second rename written against the pre-spill version conflicts with the
    // spilled commit, whose transaction the conflict check reads from its
    // external file. The conflict is retryable; the operation is planned again
    // against the version the spilled commit produced.
    let error = CommitBuilder::new(WriteDestination::Dataset(Arc::new(read.clone())))
        .with_experimental_composite_operations(true)
        .execute(rename_group(1, "price2", "v2"))
        .await
        .expect_err("the stale rename must conflict with the spilled commit");
    assert!(
        matches!(error, lance_core::Error::RetryableCommitConflict { .. }),
        "unexpected error: {error}"
    );
    assert!(
        error.to_string().contains("column groups changed"),
        "{error}"
    );

    // Retrying against the latest version lands on top of the spilled commit.
    let retried = CommitBuilder::new(WriteDestination::Dataset(Arc::new(committed.clone())))
        .with_experimental_composite_operations(true)
        .execute(rename_group(committed.manifest.version, "price2", "v2"))
        .await
        .unwrap();
    assert_eq!(retried.manifest.version, committed.manifest.version + 1);
    let definitions = retried.manifest.effective_column_groups().unwrap();
    assert_eq!(
        (
            definitions[0].name.as_str(),
            definitions[0].version.as_str()
        ),
        ("price2", "v2")
    );
}

/// A spilled `AddColumnGroup` survives the transaction file, decodes whole,
/// conflicts with a stale retry and rebases onto the newer version. The write
/// gate admits it as a V2 composite action.
#[tokio::test]
async fn spilled_add_column_group_commits_decodes_and_rebases() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("grouped");
    let uri = uri.to_str().unwrap();
    let read = grouped_dataset(uri).await;
    assert_eq!(read.manifest.version, 1);
    assert_eq!(read.manifest.column_groups.len(), 1);

    let committed = CommitBuilder::new(WriteDestination::Dataset(Arc::new(read.clone())))
        .with_experimental_composite_operations(true)
        .with_transaction_properties(large_properties())
        .execute(add_group_transaction(1, "c", "extra"))
        .await
        .unwrap();
    assert!(
        committed.manifest.transaction_section.is_none(),
        "the transaction must have spilled"
    );
    assert!(
        matches!(committed.manifest.transaction_file.as_deref(), Some(file) if !file.is_empty()),
        "the manifest must point at the spilled transaction"
    );

    // The spilled AddColumnGroup decodes with its local field and group token.
    let decoded = committed.read_transaction().await.unwrap().unwrap();
    let Operation::CompositeOperation(operation) = &decoded.operation else {
        panic!(
            "expected a composite operation, got {:?}",
            decoded.operation
        );
    };
    let actions: Vec<&Action> = operation.iter_actions().collect();
    assert_eq!(actions.len(), 2);
    let Action::AddColumnGroup(add) = actions[1] else {
        panic!("expected an AddColumnGroup action, got {:?}", actions[1]);
    };
    assert_eq!(add.name(), "extra");
    assert_eq!(add.version(), "v1");
    assert_eq!(add.field_ids(), &[FieldRef::Local(0)]);
    assert!(add.base().is_none());

    // Reopening sees the group minted above the high-water mark; the old
    // version remains readable without the new field.
    let reopened = Dataset::open(uri).await.unwrap();
    let definitions = reopened.manifest.effective_column_groups().unwrap();
    assert_eq!(definitions.len(), 2);
    let extra = definitions
        .iter()
        .find(|definition| definition.name == "extra")
        .expect("the added group is persisted");
    let field_id = reopened.schema().field("c").unwrap().id;
    assert_eq!(extra.field_ids, vec![field_id]);
    assert_eq!(reopened.manifest.max_column_group_id, Some(1));
    let old = reopened.checkout_version(1).await.unwrap();
    assert!(old.schema().field("c").is_none());
    assert_eq!(old.count_rows(None).await.unwrap(), 4);
    assert_eq!(reopened.count_rows(None).await.unwrap(), 4);

    // A stale add built against the pre-spill version conflicts with the
    // spilled commit, whose group footprint the conflict check reads from its
    // external transaction file.
    let stale = CommitBuilder::new(WriteDestination::Dataset(Arc::new(committed.clone())))
        .with_experimental_composite_operations(true)
        .execute(add_group_transaction(1, "d", "extra2"))
        .await
        .expect_err("the stale add must conflict with the spilled commit");
    assert!(
        matches!(stale, lance_core::Error::RetryableCommitConflict { .. }),
        "unexpected error: {stale}"
    );
    assert!(
        stale.to_string().contains("column groups changed"),
        "{stale}"
    );
    assert_eq!(
        reopened.manifest.max_column_group_id,
        Some(1),
        "the rejected stale add must not allocate a group id"
    );

    // Retrying against the newest version lands and advances the high-water
    // mark again; it spills as well.
    let retried = CommitBuilder::new(WriteDestination::Dataset(Arc::new(committed.clone())))
        .with_experimental_composite_operations(true)
        .with_transaction_properties(large_properties())
        .execute(add_group_transaction(
            committed.manifest.version,
            "d",
            "extra2",
        ))
        .await
        .unwrap();
    assert_eq!(retried.manifest.version, committed.manifest.version + 1);
    assert!(retried.manifest.transaction_section.is_none());
    let definitions = retried.manifest.effective_column_groups().unwrap();
    let extra2 = definitions
        .iter()
        .find(|definition| definition.name == "extra2")
        .expect("the retried group is persisted");
    let d_id = retried.schema().field("d").unwrap().id;
    assert_eq!(extra2.field_ids, vec![d_id]);
    assert_eq!(retried.manifest.max_column_group_id, Some(2));
}

/// A spilled `DropColumnGroup` commits, decodes, conflicts with a stale retry
/// and lets a fresh group action land on the newer version.
#[tokio::test]
async fn spilled_drop_column_group_commits_decodes_and_rebases() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("grouped");
    let uri = uri.to_str().unwrap();
    let read = grouped_dataset(uri).await;
    assert_eq!(read.manifest.version, 1);

    // Add an empty (all-null) group whose drop the next commit can land over.
    let committed = CommitBuilder::new(WriteDestination::Dataset(Arc::new(read.clone())))
        .with_experimental_composite_operations(true)
        .with_transaction_properties(large_properties())
        .execute(add_group_transaction(1, "c", "empty"))
        .await
        .unwrap();
    assert!(committed.manifest.transaction_section.is_none());
    let empty_group = committed
        .manifest
        .effective_column_groups()
        .unwrap()
        .into_iter()
        .find(|definition| definition.name == "empty")
        .expect("the empty group was added");
    let empty_group_id = empty_group.group_id;
    assert_eq!(
        empty_group.field_ids,
        vec![committed.schema().field("c").unwrap().id]
    );

    let dropped = CommitBuilder::new(WriteDestination::Dataset(Arc::new(committed.clone())))
        .with_experimental_composite_operations(true)
        .with_transaction_properties(large_properties())
        .execute(drop_group_transaction(
            committed.manifest.version,
            empty_group_id,
        ))
        .await
        .unwrap();
    assert!(
        dropped.manifest.transaction_section.is_none(),
        "the drop transaction must have spilled"
    );
    assert!(
        matches!(dropped.manifest.transaction_file.as_deref(), Some(file) if !file.is_empty()),
        "the manifest must point at the spilled drop"
    );
    let decoded = dropped.read_transaction().await.unwrap().unwrap();
    let Operation::CompositeOperation(operation) = &decoded.operation else {
        panic!(
            "expected a composite operation, got {:?}",
            decoded.operation
        );
    };
    let action = operation.iter_actions().next().expect("one action");
    let Action::DropColumnGroup(drop) = action else {
        panic!("expected a DropColumnGroup action, got {action:?}");
    };
    assert_eq!(drop.group(), Ref::Committed(u64::from(empty_group_id)));

    // Reopen: the group is gone, the high-water mark is kept and the
    // pre-drop version still reads it.
    let reopened = Dataset::open(uri).await.unwrap();
    let definitions = reopened.manifest.effective_column_groups().unwrap();
    assert_eq!(definitions.len(), 1);
    assert!(
        definitions
            .iter()
            .all(|definition| definition.name != "empty")
    );
    assert_eq!(reopened.manifest.max_column_group_id, Some(empty_group_id));
    let old = reopened
        .checkout_version(committed.manifest.version)
        .await
        .unwrap();
    assert_eq!(old.manifest().column_groups.len(), 2);
    assert!(old.schema().field("c").is_some());
    assert_eq!(old.count_rows(None).await.unwrap(), 4);

    // A stale drop built against the pre-drop version conflicts with the
    // spilled drop.
    let stale = CommitBuilder::new(WriteDestination::Dataset(Arc::new(dropped.clone())))
        .with_experimental_composite_operations(true)
        .execute(drop_group_transaction(
            committed.manifest.version,
            empty_group_id,
        ))
        .await
        .expect_err("the stale drop must conflict with the spilled drop");
    assert!(
        matches!(stale, lance_core::Error::RetryableCommitConflict { .. }),
        "unexpected error: {stale}"
    );
    assert!(
        stale.to_string().contains("column groups changed"),
        "{stale}"
    );

    // A fresh group action against the newest version lands.
    let retried = CommitBuilder::new(WriteDestination::Dataset(Arc::new(dropped.clone())))
        .with_experimental_composite_operations(true)
        .with_transaction_properties(large_properties())
        .execute(rename_group(dropped.manifest.version, "price", "v1"))
        .await
        .unwrap();
    assert_eq!(retried.manifest.version, dropped.manifest.version + 1);
    assert!(retried.manifest.transaction_section.is_none());
    let definitions = retried.manifest.effective_column_groups().unwrap();
    assert_eq!(
        (
            definitions[0].name.as_str(),
            definitions[0].version.as_str()
        ),
        ("price", "v1")
    );
    assert_eq!(retried.manifest.max_column_group_id, Some(empty_group_id));
}
