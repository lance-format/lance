// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

/// Training, extending and rebuilding an index all inherit its stored domain,
/// including a definition that deferred compaction has already admitted.
#[rstest]
#[case::trained_append(true, true, false, OptimizeOptions::append())]
#[case::definition(true, false, false, OptimizeOptions::default())]
#[case::definition_deferred(true, false, true, OptimizeOptions::default())]
#[case::definition_split(true, false, false, OptimizeOptions::default().max_rows_per_task(Some(32)))]
#[case::definition_deferred_split(true, false, true, OptimizeOptions::default().max_rows_per_task(Some(32)))]
#[case::retrain_deferred(true, true, true, OptimizeOptions::retrain())]
#[case::row_id_definition(false, false, false, OptimizeOptions::default())]
#[case::row_id_retrain(false, true, false, OptimizeOptions::retrain())]
#[tokio::test]
async fn test_vector_index_keeps_identity_domain_after_config_change(
    #[case] address_domain: bool,
    #[case] train: bool,
    #[case] defer_index_remap: bool,
    #[case] options: OptimizeOptions,
) {
    const ROWS: usize = 64;
    let dir = TempStrDir::default();
    let (mut dataset, batch) = multi_fragment_stable_row_id_dataset(dir.as_str(), ROWS).await;
    dataset
        .update_config([(
            crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
            if address_domain { "true" } else { "false" },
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
        .train(train)
        .await
        .unwrap();
    let initial = dataset.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(initial[0].results_are_row_addrs(), address_domain);
    if defer_index_remap {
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
    }
    dataset
        .update_config([(
            crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
            if address_domain { "false" } else { "true" },
        )])
        .await
        .unwrap();

    async fn assert_segment_domains(dataset: &Dataset, address_domain: bool, stage: &str) {
        let segments = dataset.load_indices_by_name("vec_idx").await.unwrap();
        assert!(!segments.is_empty());
        for segment in &segments {
            assert_eq!(
                segment.index_version,
                if address_domain {
                    lance_index::VECTOR_ROW_ADDR_DOMAIN_VERSION as i32
                } else {
                    IndexType::IvfFlat.row_id_domain_version()
                },
                "{stage}: segment {}",
                segment.uuid
            );
            assert_eq!(segment.results_are_row_addrs(), address_domain, "{stage}");
            let columns = aux_file_columns(dataset, &segment.uuid.to_string()).await;
            let identity = if address_domain {
                lance_core::ROW_ADDR
            } else {
                ROW_ID
            };
            assert!(
                columns.contains(&identity.to_string()),
                "{stage}: segment {} names its identity {columns:?}",
                segment.uuid
            );
        }
    }

    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    dataset.optimize_indices(&options).await.unwrap();
    if train && options.num_indices_to_merge == Some(0) {
        assert_eq!(
            dataset.load_indices_by_name("vec_idx").await.unwrap().len(),
            2,
            "the append should add a delta segment"
        );
    }
    assert_segment_domains(&dataset, address_domain, "after optimize").await;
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
            defer_index_remap,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_segment_domains(&dataset, address_domain, "after compact").await;

    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    let query = batch["vector"].as_fixed_size_list().value(ROWS - 1);
    let expected = ground_truth(&dataset, "vector", query.as_ref(), 10, DistanceType::L2).await;
    let results = dataset
        .scan()
        .nearest("vector", query.as_ref(), 10)
        .unwrap()
        .minimum_nprobes(2)
        .fast_search()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let recall = results[ROW_ID]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .filter(|id| expected.contains(id))
        .count() as f32
        / 10.0;
    assert_ge!(recall, 0.5);
}
