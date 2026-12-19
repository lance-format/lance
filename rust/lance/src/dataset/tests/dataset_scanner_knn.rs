// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Stays a unit test: it names the crate-private `QuantizedRefinementCache`
//! and `QuantizedRefinementOptions`. The rest of this module moved to
//! `tests/dataset_suite/dataset_scanner_knn.rs`.

use std::sync::Arc;

use arrow_array::Float32Array;
use lance_file::version::LanceFileVersion;
use lance_index::vector::ApproxMode;
use lance_linalg::distance::DistanceType;
use rstest::rstest;

use crate::Dataset;
use crate::dataset::scanner::test_dataset::TestVectorDataset;
use crate::index::DatasetIndexExt;
use crate::session::index_caches::{QuantizedRefinementCache, QuantizedRefinementOptions};

#[rstest]
#[case::branch(|ds: &mut Dataset| Arc::make_mut(&mut ds.manifest).branch = Some("other".to_string()))]
#[case::incarnation(|ds: &mut Dataset| Arc::make_mut(&mut ds.manifest).transaction_file = Some("new-transaction.txn".to_string()))]
#[case::version(|ds: &mut Dataset| Arc::make_mut(&mut ds.manifest).version += 1)]
#[case::manifest_generation(|ds: &mut Dataset| ds.table_state.manifest_location.e_tag = Some("new-etag".to_string()))]
#[case::manifest_path(|ds: &mut Dataset| ds.table_state.manifest_location.path = ds.table_state.manifest_location.path.clone().join("other"))]
#[tokio::test]
async fn test_quantized_refinement_cache_snapshot_identity(#[case] change: fn(&mut Dataset)) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    fixture.make_rq_vector_index(8).await.unwrap();
    let index = fixture
        .dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .find(|idx| idx.name == "idx")
        .unwrap()
        .clone();
    let query = lance_index::vector::Query {
        column: "vec".to_string(),
        key: Arc::new(Float32Array::from(vec![0.0; 32])),
        k: 10,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes: 2,
        maximum_nprobes: Some(2),
        search_effort: 0.5,
        ef: None,
        refine_factor: None,
        metric_type: Some(DistanceType::L2),
        use_index: true,
        query_parallelism: 0,
        dist_q_c: 0.0,
        approx_mode: ApproxMode::Normal,
        rq_graph_scoring: Default::default(),
        segment_ef: Default::default(),
    };
    let options = QuantizedRefinementOptions {
        result_count: 10,
        exact_factor: None,
    };
    let first = QuantizedRefinementCache::for_segment(&fixture.dataset, &index, &query, options)
        .await
        .unwrap()
        .unwrap();
    let mut changed = fixture.dataset.clone();
    change(&mut changed);
    let second = QuantizedRefinementCache::for_segment(&changed, &index, &query, options)
        .await
        .unwrap()
        .unwrap();
    assert_ne!(first.identity, second.identity);
    let exact = QuantizedRefinementCache::for_segment(
        &fixture.dataset,
        &index,
        &query,
        QuantizedRefinementOptions {
            exact_factor: Some(1),
            ..options
        },
    )
    .await
    .unwrap()
    .unwrap();
    assert_ne!(first.identity, exact.identity);
}
