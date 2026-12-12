// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

fn claim(dataset: &Dataset, fragment: u64, file: usize, first_row_id: u64) -> Vec<Action> {
    let ids = RowIdSequence::from(first_row_id..first_row_id + 5);
    vec![
        Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
            id: Ref::Committed(fragment),
            physical_rows: 5,
            row_id_meta: Some(RowIdMeta::Inline(write_row_ids(&ids).into())),
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
            data_change: true,
        })),
        Action::AddDataFile(
            AddDataFile::try_new_unchecked(
                Ref::Committed(fragment),
                existing_data_file(dataset, file),
                vec![FieldRef::Committed(FieldId::from(0))],
                None,
                true,
            )
            .unwrap(),
        ),
    ]
}

async fn rows_with_ids(dataset: &Dataset) -> Vec<(u64, i32)> {
    let batch = dataset.scan().with_row_id().try_into_batch().await.unwrap();
    let mut result = batch["_rowid"]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .zip(
            batch["a"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied(),
        )
        .collect::<Vec<_>>();
    result.sort_unstable();
    result
}

#[rstest::rstest]
#[case::one_shared_id(14, true)]
#[case::adjacent_ranges(15, false)]
#[tokio::test]
async fn stale_claim_of_reserved_row_ids(
    #[case] second_start: u64,
    #[case] overlaps: bool,
    #[values(false, true)] reverse: bool,
) {
    let base = test_dataset(true).await;
    let reserved = commit(
        base,
        vec![
            Action::ReserveFragmentIds(ReserveFragmentIds::new(2)),
            Action::ReserveRowIds(ReserveRowIds::new(10)),
        ],
    )
    .await;
    assert_eq!(reserved.manifest.next_row_id, 20);
    assert_eq!(reserved.manifest.max_fragment_id, Some(3));
    let low = claim(&reserved, 2, 0, 10);
    let high = claim(&reserved, 3, 1, second_start);
    let (first, stale) = if reverse { (high, low) } else { (low, high) };
    let written = commit(reserved.clone(), first).await;
    // The conflict, if any, is in the older of two intervening versions.
    let marked = commit(
        written,
        vec![Action::ConfigUpdate(ConfigUpdate::default().with_config(
            UpdateMap {
                update_entries: vec![("marker", "kept").into()],
                replace: false,
            },
        ))],
    )
    .await;
    let result = commit_from_stale(Arc::new(reserved.clone()), stale).await;
    let mut head = reserved.clone();
    head.checkout_latest().await.unwrap();
    if overlaps {
        let error = result.unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        assert_eq!(head.version_id(), marked.version_id());
        assert_eq!(
            head.read_transaction().await.unwrap().unwrap().uuid,
            marked.read_transaction().await.unwrap().unwrap().uuid
        );
    } else {
        assert_eq!(result.unwrap().version_id(), marked.version_id() + 1);
        assert_eq!(head.version_id(), marked.version_id() + 1);
    }
    assert_eq!(head.manifest.next_row_id, 20);
    assert_eq!(
        head.manifest.config.get("marker").map(String::as_str),
        Some("kept")
    );
    let original = (0..10).map(|id| (id, id as i32)).collect::<Vec<_>>();
    assert_eq!(rows_with_ids(&reserved).await, original);
    let mut expected = original;
    if !overlaps || !reverse {
        expected.extend((10..15).zip(0..5));
    }
    if !overlaps || reverse {
        expected.extend((second_start..second_start + 5).zip(5..10));
    }
    expected.sort_unstable();
    assert_eq!(rows_with_ids(&head).await, expected);
}
