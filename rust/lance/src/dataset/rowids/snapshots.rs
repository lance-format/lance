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
use lance_table::format::RowIdMeta;
use rstest::rstest;

use super::{
    INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, SPILL_ROW_LINEAGE_CONFIG_KEY, resolve_row_ids,
};
use crate::dataset::{Dataset, ProjectionRequest, WriteParams};
use crate::session::Session;
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

async fn dataset(spilled: bool) -> Dataset {
    let mut dataset = lance_datagen::gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_ram_dataset_with_params(
            FragmentCount::from(4),
            FragmentRowCount::from(10),
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 10,
                session: Some(Arc::new(Session::new(1 << 20, 0, Default::default()))),
                features: crate::dataset::FeatureChange::enabling([
                    lance_table::feature_flags::Feature::InlineDeletions,
                ]),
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
            resolve_row_ids(snapshot.table_view(), &ids, true)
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
                resolve_row_ids(snapshot.table_view(), &ids, true)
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
        resolve_row_ids(current.table_view(), &ids, true)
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
        resolve_row_ids(restored.table_view(), &ids, true)
            .await
            .unwrap()
            .unwrap(),
        physical_oracle(&restored, &ids).await
    );
    assert_eq!(
        resolve_row_ids(restored.table_view(), &[0, 40], true)
            .await
            .unwrap()
            .unwrap(),
        [oracles[0][0], None]
    );
}
