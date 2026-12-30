// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::index::create::IndexSegmentBuilder;
use crate::index::vector::vector_rebuild_address_domain;

#[rstest]
#[case::definition(OptimizeOptions::default(), false)]
#[case::append(OptimizeOptions::append(), false)]
#[case::upgrade(OptimizeOptions::upgrade(64), false)]
#[case::retrain(OptimizeOptions::retrain(), true)]
fn test_vector_rebuild_selects_identity_domain(
    #[case] options: OptimizeOptions,
    #[case] follows_config: bool,
    #[values(false, true)] stored_domain: bool,
    #[values(false, true)] configured_domain: bool,
) {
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

/// An address-domain index keeps its domain after the opt-in is withdrawn:
/// both appended deltas and ordinary compaction inherit the stored domain.
#[tokio::test]
async fn test_vector_index_keeps_row_addr_domain_after_opt_in_withdrawn() {
    let dir = TempStrDir::default();
    let (mut dataset, batch) = multi_fragment_stable_row_id_dataset(dir.as_str(), 64).await;
    dataset
        .create_index_builder(
            &["vector"],
            IndexType::Vector,
            &VectorIndexParams::ivf_flat(2, DistanceType::L2),
        )
        .name("vec_idx".to_owned())
        .await
        .unwrap();
    dataset
        .update_config([(
            crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
            None,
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
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(
        dataset.load_indices_by_name("vec_idx").await.unwrap().len(),
        2,
        "the append should add a delta segment"
    );
    assert_segment_identity_domain(&dataset, true).await;

    let metrics = compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert!(metrics.fragments_removed > 0);
    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    assert_segment_identity_domain(&dataset, true).await;
    let query = batch["vector"].as_fixed_size_list().value(63);
    assert_exact_index_search(&dataset, query.as_ref()).await;
}

#[rstest]
#[tokio::test]
async fn test_precomputed_vector_build_uses_selected_identity_domain(
    #[values(false, true)] address_domain: bool,
) {
    let (mut dataset, batch) = multi_fragment_stable_row_id_dataset("memory://", 64).await;
    dataset
        .update_config([(
            crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
            if address_domain { "false" } else { "true" },
        )])
        .await
        .unwrap();
    let centroids = Arc::new(batch["vector"].as_fixed_size_list().slice(0, 2));
    let params = VectorIndexParams::with_ivf_flat_params(
        DistanceType::L2,
        IvfBuildParams::try_with_centroids(2, centroids).unwrap(),
    );
    let fragment_ids: Vec<u32> = dataset.fragments().iter().map(|f| f.id as u32).collect();
    let mut segments = Vec::with_capacity(2);
    for fragments in fragment_ids.chunks(2) {
        let segment = IndexSegmentBuilder::new(&dataset, &["vector"], IndexType::Vector, &params)
            .with_vector_address_domain(address_domain)
            .fragments(fragments.to_vec())
            .execute()
            .await
            .unwrap();
        segments.push(segment.into_metadata("vec_idx"));
    }
    dataset
        .commit_existing_index_segments("vec_idx", "vector", segments)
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
