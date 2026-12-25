// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

fn set_config(key: &str, value: &str) -> Action {
    Action::ConfigUpdate(ConfigUpdate::default().with_config(UpdateMap {
        update_entries: vec![(key, value).into()],
        replace: false,
    }))
}

async fn commit_steps(dataset: &Dataset, steps: Vec<UserStep>) -> Result<Dataset> {
    let transaction = Transaction::new(
        dataset.version_id(),
        Operation::CompositeOperation(CompositeOperation::new(steps)),
        None,
    );
    CommitBuilder::new(Arc::new(dataset.clone()))
        .with_experimental_composite_operations(true)
        .with_max_retries(0)
        .execute(transaction)
        .await
}

#[rstest::rstest]
#[case::first_reads(true)]
#[case::second_reads(false)]
#[tokio::test]
async fn only_the_later_writers_own_read_assertion_can_block_it(#[case] first_reads: bool) {
    let original = two_column_dataset().await;
    let first = set_column_from(&original, "a", "b", first_reads).await;
    let second = set_column_from(&original, "b", "a", !first_reads).await;
    let steps = |copy| {
        vec![
            UserStep::new("mark copy", vec![set_config("copied", "yes")]),
            UserStep::new("copy a into b", copy),
        ]
    };

    let winner = commit(original.clone(), first).await;
    let stale = commit_steps(&original, steps(second)).await;
    let mut latest = original.clone();
    latest.checkout_latest().await.unwrap();

    let expected_column: Vec<i32> = (10..15).collect();
    let (committed, expected_b) = if first_reads {
        (stale.unwrap(), (0..5).collect::<Vec<_>>())
    } else {
        let error = stale.unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("copy a into b"), "{error}");
        assert_eq!(latest.version_id(), winner.version_id());
        assert!(!latest.manifest().config.contains_key("copied"));
        let won = latest.scan().try_into_batch().await.unwrap();
        for name in ["a", "b"] {
            assert_eq!(
                won[name].as_primitive::<Int32Type>().values().as_ref(),
                expected_column
            );
        }
        let fresh = set_column_from(&latest, "b", "a", true).await;
        (
            commit_steps(&latest, steps(fresh)).await.unwrap(),
            expected_column.clone(),
        )
    };
    latest.checkout_latest().await.unwrap();
    assert_eq!(latest.version_id(), 3);
    assert_eq!(latest.version_id(), committed.version_id());
    assert_eq!(
        latest.manifest().config.get("copied").map(String::as_str),
        Some("yes")
    );
    let batch = latest.scan().try_into_batch().await.unwrap();
    assert_eq!(
        batch["a"].as_primitive::<Int32Type>().values().as_ref(),
        expected_column
    );
    assert_eq!(
        batch["b"].as_primitive::<Int32Type>().values().as_ref(),
        expected_b
    );
    assert!(!winner.manifest().config.contains_key("copied"));
}

#[rstest::rstest]
#[case::rename(|field| Action::AlterField(AlterField::new(field).with_name("renamed")))]
#[case::drop(|field| Action::DropField(DropField::new(field)))]
#[tokio::test]
async fn stale_schema_edit_conflicts_with_reused_field_id(#[case] edit: fn(FieldRef) -> Action) {
    use crate::dataset::NewColumnTransform;

    // A column in its own file can release its ID when dropped.
    let column = |expr: &str| NewColumnTransform::SqlExpressions(vec![("x".into(), expr.into())]);
    let mut dataset = test_dataset(false).await;
    dataset
        .add_columns(column("a + 1"), None, None)
        .await
        .unwrap();
    let read = dataset.clone();
    let field = read.schema().field("x").unwrap();
    let pending = edit(FieldRef::Committed(field.id));

    dataset.drop_columns(&["x"]).await.unwrap();
    dataset
        .add_columns(column("a + 2"), None, None)
        .await
        .unwrap();
    assert_eq!(dataset.schema().field("x").unwrap(), field);

    let error = try_commit(read, vec![pending]).await.unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("definition of field 'x' changed"),
        "{error}"
    );
    assert_eq!(
        dataset.latest_version_id().await.unwrap(),
        dataset.version_id()
    );
}

#[tokio::test]
async fn late_validation_failure_rolls_back_data_schema_and_config() {
    let dir = TempStrDir::default();
    let original = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        })
        .execute(vec![
            arrow_array::record_batch!(("a", Int32, [0, 1, 2, 3])).unwrap(),
        ])
        .await
        .unwrap();
    let original_id = original.read_transaction().await.unwrap().unwrap().uuid;
    let removed = original.fragments()[0].id;
    let steps = |nullable| {
        vec![
            UserStep::new(
                "remove first fragment",
                vec![Action::RemoveFragment(RemoveFragment::new(Ref::Committed(
                    removed,
                )))],
            ),
            UserStep::new("set phase", vec![set_config("phase", "trimmed")]),
            UserStep::new(
                "add score",
                vec![Action::AddField(AddField::new(
                    0,
                    LanceField::try_from(Field::new("score", DataType::Int32, nullable)).unwrap(),
                ))],
            ),
        ]
    };

    // The remaining fragment has no data for a required score field.
    let error = commit_steps(&original, steps(false)).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("non-nullable field"), "{error}");
    let public = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(public.version_id(), 1);
    assert_eq!(
        public.read_transaction().await.unwrap().unwrap().uuid,
        original_id
    );
    assert!(public.schema().field("score").is_none());
    assert!(!public.manifest().config.contains_key("phase"));
    let before = public.scan().try_into_batch().await.unwrap();
    assert_eq!(
        before["a"].as_primitive::<Int32Type>().values().as_ref(),
        &[0, 1, 2, 3]
    );

    commit_steps(&public, steps(true)).await.unwrap();
    let latest = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(latest.version_id(), 2);
    assert_eq!(
        latest.manifest().config.get("phase").map(String::as_str),
        Some("trimmed")
    );
    let after = latest.scan().try_into_batch().await.unwrap();
    assert_eq!(
        after["a"].as_primitive::<Int32Type>().values().as_ref(),
        &[2, 3]
    );
    assert!(latest.schema().field("score").unwrap().nullable);
    assert_eq!(after["score"].null_count(), 2);
    let Operation::CompositeOperation(operation) =
        latest.read_transaction().await.unwrap().unwrap().operation
    else {
        panic!("expected a composite transaction");
    };
    let descriptions: Vec<_> = operation
        .steps
        .iter()
        .map(|step| step.description.as_str())
        .collect();
    assert_eq!(
        descriptions,
        ["remove first fragment", "set phase", "add score"]
    );
}
