// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::index::vector::vector_rebuild_address_domain;

#[rstest]
#[case::definition(OptimizeOptions::default(), false)]
#[case::append(OptimizeOptions::append(), false)]
#[case::upgrade(OptimizeOptions::upgrade(64), false)]
#[case::consolidate(OptimizeOptions::consolidate(64), false)]
#[case::selected(OptimizeOptions::consolidate_selected("vec_idx", vec![Uuid::nil()]), false)]
#[case::retrain(OptimizeOptions::retrain(), true)]
fn test_vector_rebuild_selects_identity_domain(
    #[case] options: OptimizeOptions,
    #[case] follows_config: bool,
    #[values(false, true)] stored_domain: bool,
    #[values(false, true)] configured_domain: bool,
    #[values(None, Some(32))] max_rows_per_task: Option<u64>,
) {
    let options = options.max_rows_per_task(max_rows_per_task);
    assert_eq!(
        vector_rebuild_address_domain(&options, stored_domain, configured_domain),
        if follows_config {
            configured_domain
        } else {
            stored_domain
        }
    );
}

async fn assert_segment_identity_domain(dataset: &Dataset, address_domain: bool) {
    let segments = dataset.load_indices_by_name("vec_idx").await.unwrap();
    assert!(!segments.is_empty());
    for segment in segments {
        assert_eq!(
            segment.index_version,
            if address_domain {
                lance_index::VECTOR_ROW_ADDR_DOMAIN_VERSION as i32
            } else {
                IndexType::IvfFlat.row_id_domain_version()
            }
        );
        assert_eq!(segment.results_are_row_addrs(), address_domain);
        let columns = aux_file_columns(dataset, &segment.uuid.to_string()).await;
        assert_eq!(
            columns.iter().any(|name| name == lance_core::ROW_ADDR),
            address_domain
        );
        assert_eq!(columns.iter().any(|name| name == ROW_ID), !address_domain);
    }
}

async fn assert_exact_index_search(dataset: &Dataset, query: &dyn Array) {
    let mut distances = Vec::new();
    for use_index in [false, true] {
        let mut scanner = dataset.scan();
        scanner
            .nearest("vector", query, 10)
            .unwrap()
            .minimum_nprobes(2)
            .use_index(use_index);
        if use_index {
            scanner.fast_search();
        }
        let results = scanner.try_into_batch().await.unwrap();
        let mut values = results[DIST_COL]
            .as_primitive::<Float32Type>()
            .values()
            .to_vec();
        assert_eq!(values.len(), 10);
        values.sort_by(f32::total_cmp);
        distances.push(values);
    }
    // The flat scan and IVF kernel can accumulate L2 distances in different orders.
    approx::assert_abs_diff_eq!(
        distances[0].as_slice(),
        distances[1].as_slice(),
        epsilon = 1e-6
    );
}

#[rstest]
#[tokio::test]
async fn test_vector_retrain_uses_configured_identity_domain(
    #[values(false, true)] address_domain: bool,
    #[values(None, Some(32))] max_rows_per_task: Option<u64>,
) {
    let (mut dataset, batch) = multi_fragment_stable_row_id_dataset("memory://", 64).await;
    dataset
        .update_config([(
            crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
            if address_domain { "false" } else { "true" },
        )])
        .await
        .unwrap();
    dataset
        .create_index_builder(
            &["vector"],
            IndexType::Vector,
            &VectorIndexParams::ivf_flat(2, DistanceType::L2),
        )
        .name("vec_idx".to_owned())
        .await
        .unwrap();
    assert_segment_identity_domain(&dataset, !address_domain).await;
    dataset
        .update_config([(
            crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
            if address_domain { "true" } else { "false" },
        )])
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::retrain().max_rows_per_task(max_rows_per_task))
        .await
        .unwrap();
    assert_segment_identity_domain(&dataset, address_domain).await;
    let query = batch["vector"].as_fixed_size_list().value(63);
    assert_exact_index_search(&dataset, query.as_ref()).await;
}

/// First training preserves the domain that admitted deferred compaction,
/// even after the opt-in is withdrawn (https://github.com/lance-format/lance/issues/13322).
#[tokio::test]
async fn test_vector_definition_deferred_training_preserves_identity_domain() {
    const ROWS: usize = 64;
    let dir = TempStrDir::default();
    let (mut dataset, batch) = multi_fragment_stable_row_id_dataset(dir.as_str(), ROWS).await;
    dataset
        .create_index_builder(
            &["vector"],
            IndexType::Vector,
            &VectorIndexParams::ivf_flat(2, DistanceType::L2),
        )
        .name("vec_idx".to_owned())
        .train(false)
        .await
        .unwrap();
    dataset.delete("id % 3 = 0").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            defer_index_remap: true,
            target_rows_per_fragment: 32,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(
        dataset
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .is_some()
    );
    dataset
        .update_config([(
            crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
            "false",
        )])
        .await
        .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_segment_identity_domain(&dataset, true).await;
    assert!(
        dataset
            .unindexed_fragments("vec_idx")
            .await
            .unwrap()
            .is_empty()
    );
    compact_files(
        &mut dataset,
        CompactionOptions {
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    assert_segment_identity_domain(&dataset, true).await;
    let query = batch["vector"].as_fixed_size_list().value(ROWS - 1);
    assert_exact_index_search(&dataset, query.as_ref()).await;
}
