// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Row ID lookups across the snapshots that dataset operations produce.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, UInt64Type};
use arrow_array::{RecordBatchIterator, record_batch};
use lance_core::utils::address::RowAddress;
use lance_datagen::array;
use lance_table::format::{DeletionFile, DeletionFileType, RowIdMeta};
use lance_table::rowids::RowIdSequence;
use lance_table::rowids::version::RowDatasetVersionSequence;
use lance_table::transaction::{Operation, Transaction};
use roaring::RoaringBitmap;
use rstest::rstest;

use super::{
    INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, RowLineage, SPILL_ROW_LINEAGE_CONFIG_KEY,
    get_row_id_index_with, place_row_lineage, resolve_row_ids,
};
use crate::dataset::write::CommitBuilder;
use crate::dataset::{Dataset, ProjectionRequest, WriteParams};
use crate::session::Session;
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

pub(super) async fn dataset(spilled: bool) -> Dataset {
    let mut dataset = lance_datagen::gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_ram_dataset_with_params(
            FragmentCount::from(4),
            FragmentRowCount::from(10),
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 10,
                session: Some(Arc::new(Session::new(1 << 20, 0, Default::default()))),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    if spilled {
        dataset
            .update_config([
                (SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
                (INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
            ])
            .await
            .unwrap();
        super::test::compact(&mut dataset, 20).await;
        assert!(
            dataset
                .manifest
                .fragments
                .iter()
                .all(|fragment| { matches!(fragment.row_id_meta, Some(RowIdMeta::Column)) })
        );
    }
    dataset
}

#[tokio::test]
async fn inline_deletion_contents_are_part_of_reuse_identity() {
    let mut dataset = dataset(false).await;
    let mut snapshots = Vec::new();
    for deleted_offset in [0u32, 1] {
        let mut encoded = Vec::new();
        RoaringBitmap::from_iter([deleted_offset])
            .serialize_into(&mut encoded)
            .unwrap();
        let mut fragments = dataset.manifest.fragments.as_ref().clone();
        // Inline contents determine visibility even if the file-like
        // identity fields are unchanged in a manifest supplied by a caller.
        fragments[0].deletion_file = Some(DeletionFile {
            read_version: 1,
            id: 42,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: Some(encoded.into()),
        });
        let transaction = Transaction::new_from_version(
            dataset.version().version,
            Operation::Merge {
                fragments,
                schema: dataset.schema().clone(),
                preserves_nullability: true,
            },
        );
        dataset = CommitBuilder::new(Arc::new(dataset))
            .execute(transaction)
            .await
            .unwrap();
        let addresses = resolve_row_ids(&dataset, &[0, 1, 2], true)
            .await
            .unwrap()
            .unwrap();
        for (row_id, address) in addresses.into_iter().enumerate() {
            assert_eq!(
                address,
                if row_id == deleted_offset as usize {
                    None
                } else {
                    Some(RowAddress::new_from_parts(0, row_id as u32))
                }
            );
        }
        snapshots.push(dataset.clone());
    }
    assert_eq!(
        resolve_row_ids(&snapshots[0], &[0], true)
            .await
            .unwrap()
            .unwrap(),
        [None]
    );
    assert_eq!(
        resolve_row_ids(&snapshots[1], &[0], true)
            .await
            .unwrap()
            .unwrap(),
        [Some(RowAddress::new_from_parts(0, 0))]
    );
}

#[rstest]
#[case::inline(false)]
#[case::spilled(true)]
#[tokio::test]
async fn new_overlap_changes_effective_deletions(#[case] spilled: bool) {
    let mut current = dataset(spilled).await;
    current.delete("i = 7").await.unwrap();
    let old = current.clone();
    let old_index = get_row_id_index_with(&old, false).await.unwrap().unwrap();
    // Without overlap this mode deliberately maps even deleted IDs.
    assert!(old_index.get(7).unwrap().is_some());

    let batch = record_batch!(("i", Int32, [400])).unwrap();
    current
        .append(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    let mut fragments = current.manifest.fragments.as_ref().clone();
    let fragment = fragments.last_mut().unwrap();
    let new_fragment_id = fragment.id as u32;
    let lineage = RowLineage {
        row_ids: RowIdSequence::try_from_iter([7]).unwrap(),
        created_at: RowDatasetVersionSequence::from_uniform_row_count(1, 1),
        last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(1, 1),
    };
    place_row_lineage(&current, &lineage)
        .await
        .unwrap()
        .apply(fragment);
    let transaction = Transaction::new_from_version(
        current.version().version,
        Operation::Merge {
            fragments,
            schema: current.schema().clone(),
            preserves_nullability: true,
        },
    );
    current = CommitBuilder::new(Arc::new(current))
        .execute(transaction)
        .await
        .unwrap();
    let index = get_row_id_index_with(&current, false)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        index.get(7).unwrap(),
        Some(RowAddress::new_from_parts(new_fragment_id, 0))
    );
    let batch = current
        .take_rows(
            &[7, 7],
            ProjectionRequest::from_columns(["i"], current.schema()),
        )
        .await
        .unwrap();
    assert_eq!(
        batch["i"].as_primitive::<Int32Type>().values().as_ref(),
        &[400, 400]
    );
    let revisited = get_row_id_index_with(&old, false).await.unwrap().unwrap();
    assert_eq!(revisited.get(7).unwrap(), old_index.get(7).unwrap());
    assert_ne!(revisited.get(7).unwrap(), index.get(7).unwrap());
}

async fn physical_oracle(dataset: &Dataset, ids: &[u64]) -> Vec<Option<RowAddress>> {
    let mut scan = dataset.scan();
    scan.with_row_id().with_row_address();
    let batch = scan.try_into_batch().await.unwrap();
    let row_ids = batch[lance_core::ROW_ID].as_primitive::<UInt64Type>();
    let addresses = batch[lance_core::ROW_ADDR].as_primitive::<UInt64Type>();
    let expected: HashMap<_, _> = row_ids
        .values()
        .iter()
        .copied()
        .zip(addresses.values().iter().copied().map(RowAddress::from))
        .collect();
    ids.iter().map(|id| expected.get(id).copied()).collect()
}

#[rstest]
#[case::inline(false)]
#[case::spilled(true)]
#[tokio::test]
async fn fragment_cache_reuses_seven_snapshots_and_survives_compaction_restore(
    #[case] spilled: bool,
) {
    let mut current = dataset(spilled).await;
    let original_version = current.version().version;
    let mut snapshots = vec![current.clone()];
    for deleted_id in 0..6 {
        let batch = record_batch!(("i", Int32, [40 + deleted_id])).unwrap();
        current
            .append(
                RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
                None,
            )
            .await
            .unwrap();
        current.delete(&format!("i = {deleted_id}")).await.unwrap();
        snapshots.push(current.clone());
    }
    let ids = [0, 5, 7, 23, 39, 40, 45, 999, 7];
    let mut oracles = Vec::new();
    for snapshot in &snapshots {
        oracles.push(physical_oracle(snapshot, &ids).await);
    }
    current.index_cache.clear().await;
    for (snapshot, expected) in snapshots.iter().zip(&oracles) {
        assert_eq!(
            resolve_row_ids(snapshot, &ids, true)
                .await
                .unwrap()
                .unwrap(),
            *expected
        );
    }
    let before = current.table_state.storage.io_stats_snapshot();
    for _ in 0..3 {
        for (snapshot, expected) in snapshots.iter().zip(&oracles) {
            assert_eq!(
                resolve_row_ids(snapshot, &ids, true)
                    .await
                    .unwrap()
                    .unwrap(),
                *expected
            );
        }
    }
    assert_eq!(
        current.table_state.storage.io_stats_snapshot().read_bytes,
        before.read_bytes,
        "resident snapshots must share unchanged fragment lookups without rereading sources"
    );
    for snapshot in &snapshots {
        assert!(
            snapshot
                .index_cache
                .get_with_key(&crate::session::index_caches::RowIdIndexKey {
                    version: snapshot.manifest.version,
                    with_deletions: true,
                    e_tag: snapshot.table_state.manifest_location.e_tag.as_deref(),
                })
                .await
                .is_none(),
            "demand lookups must not build per-snapshot complete indices"
        );
    }
    super::test::compact(&mut current, 100).await;
    assert_eq!(
        resolve_row_ids(&current, &ids, true)
            .await
            .unwrap()
            .unwrap(),
        physical_oracle(&current, &ids).await
    );
    let batch = current
        .take_rows(
            &[7, 23, 7],
            ProjectionRequest::from_columns(["i"], current.schema()),
        )
        .await
        .unwrap();
    assert_eq!(
        batch["i"].as_primitive::<Int32Type>().values().as_ref(),
        &[7, 23, 7]
    );
    let mut restored = current.checkout_version(original_version).await.unwrap();
    restored.restore().await.unwrap();
    assert_eq!(
        resolve_row_ids(&restored, &ids, true)
            .await
            .unwrap()
            .unwrap(),
        physical_oracle(&restored, &ids).await
    );
    assert_eq!(
        resolve_row_ids(&restored, &[0, 40], true)
            .await
            .unwrap()
            .unwrap(),
        [oracles[0][0], None]
    );
}
