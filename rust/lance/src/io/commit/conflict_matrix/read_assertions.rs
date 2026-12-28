// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{Int32Array, RecordBatch, cast::AsArray, types::Int32Type};
use arrow_schema::{DataType, Field, Schema};
use lance_table::transaction::action::{
    Action, AssertCellsUnchanged, CompositeOperation, ConfigUpdate, FieldRef, RowSelection,
    SelectedRows, UserStep,
};
use lance_table::transaction::{Operation, Transaction, UpdateMap};

use super::scenarios::{OVERLAY_VALUE, stage_data_overlay};
use crate::Error;
use crate::dataset::{CommitBuilder, InsertBuilder, WriteParams};

#[rstest::rstest]
#[case::first_field_first_fragment("c", 0, true)]
#[case::second_field_first_fragment("d", 0, true)]
#[case::first_field_second_fragment("c", 1, true)]
#[case::second_field_second_fragment("d", 1, true)]
#[case::other_field("b", 1, false)]
#[case::other_fragment("d", 2, false)]
#[tokio::test]
async fn read_assertion_checks_each_field_and_fragment(
    #[case] changed: &str,
    #[case] fragment: usize,
    #[case] conflicts: bool,
) {
    let names = ["b", "c", "d"];
    let zeros = Arc::new(Int32Array::from(vec![0; 6]));
    let data = RecordBatch::try_new(
        Arc::new(Schema::new(
            names
                .map(|name| Field::new(name, DataType::Int32, true))
                .to_vec(),
        )),
        vec![zeros.clone(), zeros.clone(), zeros],
    )
    .unwrap();
    let read = Arc::new(
        InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            })
            .execute(vec![data])
            .await
            .unwrap(),
    );
    assert_eq!(read.fragments().len(), 3);
    let fields = ["c", "d"].map(|name| FieldRef::Committed(read.schema().field(name).unwrap().id));
    let rows = [0, 1].map(|fragment_id| RowSelection {
        fragment_id,
        rows: SelectedRows::Full,
    });
    let txn = Transaction::new_from_version(
        read.version_id(),
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "record read",
            vec![
                Action::AssertCellsUnchanged(
                    AssertCellsUnchanged::try_new(fields.to_vec(), rows.to_vec()).unwrap(),
                ),
                Action::ConfigUpdate(ConfigUpdate::default().with_config(UpdateMap {
                    update_entries: vec![("observed", "yes").into()],
                    replace: false,
                })),
            ],
        )])),
    );
    let winner = stage_data_overlay(&read, fragment, changed)
        .await
        .unwrap()
        .commit(&read)
        .await
        .unwrap();
    let result = CommitBuilder::new(read.clone())
        .with_experimental_composite_operations(true)
        .with_max_retries(0)
        .execute(txn)
        .await;
    let mut latest = read.as_ref().clone();
    latest.checkout_latest().await.unwrap();
    if conflicts {
        let error = result.unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("record read"), "{error}");
        assert_eq!(latest.version_id(), winner.version_id());
        assert_eq!(
            latest.read_transaction().await.unwrap().unwrap().uuid,
            winner.read_transaction().await.unwrap().unwrap().uuid
        );
        assert!(!latest.manifest().config.contains_key("observed"));
    } else {
        assert_eq!(result.unwrap().version_id(), winner.version_id() + 1);
        assert_eq!(latest.version_id(), winner.version_id() + 1);
        assert_eq!(
            latest.manifest().config.get("observed").map(String::as_str),
            Some("yes")
        );
    }
    let batch = latest.scan().try_into_batch().await.unwrap();
    for name in names {
        let mut expected = [0; 6];
        if name == changed {
            expected[2 * fragment + 1] = OVERLAY_VALUE;
        }
        assert_eq!(
            batch[name].as_primitive::<Int32Type>().values().as_ref(),
            expected
        );
    }
}
