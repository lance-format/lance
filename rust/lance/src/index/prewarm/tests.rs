// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::index::tests::support::*;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use arrow::array::AsArray;
use arrow::datatypes::{Float32Type, Int32Type};
use arrow_array::{
    ArrayRef, Int32Array, ListArray, RecordBatch, RecordBatchIterator, StringArray, StructArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
use futures::future::try_join_all;
use lance_core::utils::tempfile::TempStrDir;
use lance_datagen::{array, gen_batch};
use lance_index::INDEX_FILE_NAME;
use lance_index::IndexType;
use lance_index::metrics::LocalMetricsCollector;
use lance_index::scalar::minhash_lsh::MinHashQuery;
use lance_index::scalar::registry::ScalarIndexCacheKey;
use lance_index::scalar::{
    FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams, inverted::InvertedIndex,
};
use lance_io::storage::BackendWrapper;
use lance_io::storage::{Storage, StorageOptionsAccessor, StorageParams};
use lance_io::utils::tracking_store::IOTracker;
use lance_linalg::distance::DistanceType;
use lance_table::format::pb::fragment_reuse_index_details::InlineContent;
use prost::Message;
use rstest::rstest;

use crate::dataset::WriteParams;
use crate::dataset::builder::DatasetBuilder;
use crate::index::DatasetIndexExt;
use crate::index::create::CreateIndexBuilder;
use crate::index::frag_reuse_reader::tests::{install, prepare_partition};
use crate::index::vector::VectorIndexParams;
use crate::session::Session;
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount, copy_test_data_to_tmp};

#[rstest]
#[case::credential_stores(false)]
#[case::request_wrappers(true)]
#[tokio::test]
async fn test_scalar_cache_uses_current_storage(#[case] request_wrappers: bool) {
    async fn search_ids(dataset: &Dataset, term: &str) -> Vec<i32> {
        let result = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .full_text_search(FullTextSearchQuery::new(term.to_owned()))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let mut ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        ids
    }

    // Rotated credentials require distinct Storage instances to read the same data.
    // `memory://` creates an isolated in-memory backend for each instance, so this test needs
    // a filesystem-backed URI.
    let test_dir = TempStrDir::default();
    let batches = vec![
        arrow_array::record_batch!(
            ("id", Int32, [0, 1, 2, 3]),
            (
                "text",
                Utf8,
                [
                    "alpha common",
                    "beta common",
                    "gamma common",
                    "alpha common"
                ]
            )
        )
        .unwrap(),
        arrow_array::record_batch!(
            ("id", Int32, [4, 5, 6, 7]),
            (
                "text",
                Utf8,
                ["beta common", "gamma common", "alpha common", "beta common"]
            )
        )
        .unwrap(),
    ];
    let schema = batches[0].schema();
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        test_dir.as_str(),
        Some(WriteParams {
            max_rows_per_group: 4,
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("credential_rotation_fts".to_owned()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let index_meta = dataset
        .load_indices_by_name("credential_rotation_fts")
        .await
        .unwrap()
        .pop()
        .unwrap();

    let session = Arc::new(Session::default());
    let dataset = DatasetBuilder::from_uri(test_dir.as_str())
        .with_session(session)
        .load()
        .await
        .unwrap();

    let index_path_fragment = format!("_indices/{}", index_meta.uuid);
    let wrapper_a = Arc::new(RequestIndexStoreWrapper::new(index_path_fragment.clone()));
    let wrapper_b = Arc::new(RequestIndexStoreWrapper::new(index_path_fragment));
    let mut requests = Vec::with_capacity(2);
    for (generation, wrapper) in [("a", &wrapper_a), ("b", &wrapper_b)] {
        let request = if request_wrappers {
            dataset.with_backend_wrappers([wrapper.clone() as Arc<dyn BackendWrapper>])
        } else {
            let store_params = StorageParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(HashMap::from([(
                        "credential_generation".to_owned(),
                        format!("secret-generation-{generation}"),
                    )])),
                )),
                backend_wrappers: vec![wrapper.clone()],
                ..Default::default()
            };
            let (store, _) = Storage::from_uri_and_params(
                dataset.session().store_registry(),
                dataset.uri(),
                &store_params,
            )
            .await
            .unwrap();
            dataset.with_storage(store, Some(store_params))
        };
        requests.push(request);
    }
    let dataset_a = &requests[0];
    let dataset_b = &requests[1];
    assert!(!Arc::ptr_eq(
        &dataset_a.table_state.storage,
        &dataset_b.table_state.storage
    ));
    assert!(
        !dataset_a
            .table_state
            .storage
            .same_backend(&dataset_b.table_state.storage)
    );

    let initial_metrics = LocalMetricsCollector::default();
    let initial = dataset_a
        .open_scalar_index("text", &index_meta.uuid, &initial_metrics)
        .await
        .unwrap();
    assert_eq!(initial_metrics.index_loads.load(Ordering::Relaxed), 1);
    initial.prewarm().await.unwrap();
    assert_eq!(search_ids(dataset_a, "alpha").await, vec![0, 3, 6]);
    assert!(
        !wrapper_a.requests.lock().unwrap().is_empty(),
        "the first request must read the FTS index through store A"
    );
    wrapper_a.requests.lock().unwrap().clear();
    wrapper_b.requests.lock().unwrap().clear();

    let same_binding_metrics = LocalMetricsCollector::default();
    let same_binding = dataset_a
        .open_scalar_index("text", &index_meta.uuid, &same_binding_metrics)
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&initial, &same_binding));
    assert_eq!(same_binding_metrics.index_loads.load(Ordering::Relaxed), 0);
    assert_eq!(search_ids(dataset_a, "alpha").await, vec![0, 3, 6]);
    assert!(
        wrapper_a.requests.lock().unwrap().is_empty(),
        "the same store binding should reuse the prewarmed scalar index"
    );

    wrapper_a.revoked.store(true, Ordering::Relaxed);
    let rotation_metrics = LocalMetricsCollector::default();
    let opened = try_join_all(
        (0..8).map(|_| dataset_b.open_scalar_index("text", &index_meta.uuid, &rotation_metrics)),
    )
    .await
    .unwrap();
    assert_eq!(opened.len(), 8);
    assert!(opened.iter().all(|index| Arc::ptr_eq(index, &opened[0])));
    assert!(!Arc::ptr_eq(&initial, &opened[0]));
    assert_eq!(
        rotation_metrics.index_loads.load(Ordering::Relaxed),
        0,
        "concurrent opens after rotation should reuse metadata without a full index load"
    );
    assert!(
        opened[0]
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .unwrap()
            .prewarm_residency_result(false)
            .await
            .fully_resident,
        "request B must retain the prewarmed query state before another prewarm"
    );
    // A request can rebind the cached shell between prewarming and the
    // final residency check. B still owns the runtime state prepared by A.
    let result = aggregate_fts_prewarm_results(
        dataset_a,
        vec![OpenedSegmentPrewarmResult {
            index_uuid: index_meta.uuid,
            partition_count: initial
                .as_any()
                .downcast_ref::<InvertedIndex>()
                .unwrap()
                .partition_count(),
            index: Some(initial.clone()),
        }],
        None,
    )
    .await
    .unwrap();
    assert!(result.fully_resident);
    assert_eq!(search_ids(dataset_b, "beta").await, vec![1, 4, 7]);
    assert!(wrapper_a.requests.lock().unwrap().is_empty());
    assert!(
        wrapper_b.requests.lock().unwrap().is_empty(),
        "a new request must serve the prewarmed index without opening partition files"
    );

    let scalar_cache = scalar::scalar_index_cache(&dataset, &index_meta, &None);
    let cached = scalar_cache
        .get_unsized_with_key(&ScalarIndexCacheKey)
        .await
        .expect("the live scalar index should be cached with store B's binding");
    assert!(Arc::ptr_eq(&cached.index(), &opened[0]));

    // Evict decoded values while retaining the live shell. A fully warm query
    // cannot prove that cache misses use the current request's credentials.
    scalar_cache.clear().await;
    scalar_cache
        .insert_unsized_with_key(&ScalarIndexCacheKey, cached.clone())
        .await;
    wrapper_b.requests.lock().unwrap().clear();
    assert_eq!(search_ids(dataset_b, "beta").await, vec![1, 4, 7]);
    assert!(
        wrapper_a.requests.lock().unwrap().is_empty(),
        "request B must not issue index I/O through revoked store A"
    );
    assert!(
        wrapper_b
            .requests
            .lock()
            .unwrap()
            .iter()
            .any(|method| matches!(method.as_str(), "get_opts" | "get_ranges")),
        "request B must read uncached index data through store B"
    );

    scalar_cache.clear().await;
    scalar_cache
        .insert_unsized_with_key(&ScalarIndexCacheKey, cached)
        .await;
    wrapper_a.revoked.store(false, Ordering::Relaxed);
    wrapper_b.revoked.store(true, Ordering::Relaxed);
    wrapper_a.requests.lock().unwrap().clear();
    wrapper_b.requests.lock().unwrap().clear();
    assert_eq!(search_ids(dataset_a, "gamma").await, vec![2, 5]);
    assert!(
        wrapper_a
            .requests
            .lock()
            .unwrap()
            .iter()
            .any(|method| matches!(method.as_str(), "get_opts" | "get_ranges")),
        "re-querying dataset A must read uncached index data through store A"
    );
    assert!(
        wrapper_b.requests.lock().unwrap().is_empty(),
        "re-querying dataset A must not issue index I/O through revoked store B"
    );
}

#[tokio::test]
async fn test_request_wrappers_reload_legacy_fts_fixture() {
    let test_dir = copy_test_data_to_tmp("0.27.0/legacy_fts_index").unwrap();
    let dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    let uuid = indices[0].uuid;

    for _ in 0..2 {
        let wrapper = Arc::new(RequestIndexStoreWrapper::new(format!("_indices/{uuid}")));
        let request = dataset.with_backend_wrappers([wrapper.clone() as Arc<dyn BackendWrapper>]);
        let metrics = LocalMetricsCollector::default();
        let index = request
            .open_scalar_index("text", &uuid, &metrics)
            .await
            .unwrap();
        assert!(
            index
                .as_any()
                .downcast_ref::<InvertedIndex>()
                .unwrap()
                .is_legacy()
        );
        assert_eq!(
            metrics.index_loads.load(Ordering::Relaxed),
            1,
            "legacy readers must still be reloaded through each request's store"
        );
        let result = request
            .scan()
            .project(&["text"])
            .unwrap()
            .full_text_search(FullTextSearchQuery::new("happy".to_owned()))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(result.num_rows(), 1);
        assert_eq!(
            result["text"].as_string::<i32>().value(0),
            "frodo was a happy puppy"
        );
        assert!(!wrapper.requests.lock().unwrap().is_empty());
        wrapper.revoked.store(true, Ordering::Relaxed);
    }
}

/// Column values for one scalar index type, on a column named `value`.
fn wrapper_reuse_column(index_type: &str) -> (ArrowField, ArrayRef) {
    const ROWS: i32 = 256;
    match index_type {
        "labellist" => (
            ArrowField::new_list(
                "value",
                ArrowField::new_list_field(DataType::Int32, true),
                true,
            ),
            Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(
                (0..ROWS).map(|row| Some([Some(row % 7), Some(row % 5)])),
            )),
        ),
        "listelement" => {
            let fields = Fields::from(vec![
                ArrowField::new("label", DataType::Utf8, true),
                ArrowField::new("score", DataType::Int32, true),
            ]);
            let labels =
                StringArray::from_iter_values((0..ROWS).map(|row| format!("l{}", row % 5)));
            let elements = StructArray::new(
                fields.clone(),
                vec![
                    Arc::new(labels),
                    Arc::new(Int32Array::from_iter_values(0..ROWS)),
                ],
                None,
            );
            let item = Arc::new(ArrowField::new("item", DataType::Struct(fields), true));
            (
                ArrowField::new("value", DataType::List(item.clone()), true),
                Arc::new(ListArray::new(
                    item,
                    OffsetBuffer::from_lengths((0..ROWS).map(|_| 1)),
                    Arc::new(elements),
                    None,
                )),
            )
        }
        "json" => (
            ArrowField::new("value", DataType::Utf8, true).with_metadata(HashMap::from([(
                lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
                lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
            )])),
            Arc::new(StringArray::from_iter_values(
                (0..ROWS).map(|row| format!(r#"{{"x":{row}}}"#)),
            )),
        ),
        "ngram" | "inverted" | "fm" | "minhashlsh" => (
            ArrowField::new("value", DataType::Utf8, true),
            Arc::new(StringArray::from_iter_values(
                (0..ROWS).map(|row| format!("document {row} reads segment {}", row % 7)),
            )),
        ),
        _ => (
            ArrowField::new("value", DataType::Int32, true),
            Arc::new(Int32Array::from_iter(
                (0..ROWS).map(|row| (row % 16 != 0).then_some(row)),
            )),
        ),
    }
}

/// A caller may wrap the object store anew for every request while sharing the
/// session. The cached index must serve each of them without another load, and
/// what one request has read must not be read again by the next.
///
/// `filter` is a query the index answers; without one, only the open is checked.
#[rstest]
#[case::btree("btree", "{}", Some("value = 7"))]
#[case::bitmap("bitmap", "{}", Some("value = 7"))]
#[case::label_list("labellist", "{}", Some("array_has_any(value, [3])"))]
#[case::ngram("ngram", "{}", Some("contains(value, 'segment 3')"))]
#[case::fts("inverted", "{}", None)]
#[case::zone_map("zonemap", r#"{"rows_per_zone": 16}"#, Some("value = 7"))]
#[case::zone_map_nulls("zonemap", r#"{"rows_per_zone": 16}"#, Some("value IS NULL"))]
#[case::bloom_filter("bloomfilter", "{}", Some("value = 7"))]
#[case::bloom_filter_nulls("bloomfilter", "{}", Some("value IS NULL"))]
#[case::json_btree("json", r#"{"target_index_type": "btree", "path": "x"}"#, None)]
#[case::json_zone_map("json", r#"{"target_index_type": "zonemap", "path": "x"}"#, None)]
#[case::json_bloom_filter("json", r#"{"target_index_type": "bloomfilter", "path": "x"}"#, None)]
#[case::fm("fm", "{}", Some("contains(value, 'segment 3')"))]
#[case::minhash_lsh(
    "minhashlsh",
    r#"{"num_hashes": 16, "num_bands": 4, "shingle_size": 2}"#,
    None
)]
#[case::list_element("listelement", r#"{"keys": ["label", "score"]}"#, None)]
#[tokio::test]
async fn test_request_wrappers_reuse_cached_scalar_index(
    #[case] index_type: &str,
    #[case] params: &str,
    #[case] filter: Option<&str>,
) {
    let test_dir = TempStrDir::default();
    let (field, values) = wrapper_reuse_column(index_type);
    let schema = Arc::new(ArrowSchema::new(vec![field]));
    let batch = RecordBatch::try_new(schema.clone(), vec![values]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        test_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let (kind, params) = if index_type == "inverted" {
        let params = ScalarIndexParams::new(index_type.to_string())
            .with_params(&InvertedIndexParams::default());
        (IndexType::Inverted, params)
    } else {
        let params = ScalarIndexParams::new(index_type.to_string())
            .with_params(&serde_json::from_str::<serde_json::Value>(params).unwrap());
        (IndexType::Scalar, params)
    };
    dataset
        .create_index(&["value"], kind, Some("idx".to_owned()), &params, true)
        .await
        .unwrap();
    let uuid = dataset.load_indices_by_name("idx").await.unwrap()[0].uuid;

    // A fresh session per dataset, so that nothing is cached yet.
    let open_dataset = || async {
        DatasetBuilder::from_uri(test_dir.as_str())
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap()
    };
    let request = |dataset: &Dataset| {
        let io = Arc::new(IOTracker::default());
        let request = dataset.with_backend_wrappers([io.clone() as Arc<dyn BackendWrapper>]);
        (request, io)
    };
    let index_dir = format!("_indices/{uuid}");
    let index_reads = |io: &IOTracker| {
        let requests = io.incremental_stats().requests;
        requests
            .iter()
            .filter(|request| request.path.as_ref().contains(&index_dir))
            .count()
    };

    let dataset = open_dataset().await;
    let mut loads = Vec::new();
    let mut open_reads = Vec::new();
    let mut query_reads = Vec::new();
    for _ in 0..3 {
        let (request, io) = request(&dataset);
        let metrics = LocalMetricsCollector::default();
        request
            .open_scalar_index("value", &uuid, &metrics)
            .await
            .unwrap();
        loads.push(metrics.index_loads.load(Ordering::Relaxed));
        open_reads.push(index_reads(&io));
        if let Some(filter) = filter {
            let mut scan = request.scan();
            scan.filter(filter).unwrap();
            let plan = scan.explain_plan(true).await.unwrap();
            assert!(plan.contains("ScalarIndexQuery"), "{plan}");
            assert!(scan.try_into_batch().await.unwrap().num_rows() > 0);
        }
        query_reads.push(index_reads(&io));
    }

    // Concurrent cold opens, each through its own store.
    let dataset = open_dataset().await;
    let requests = (0..8).map(|_| request(&dataset)).collect::<Vec<_>>();
    let metrics = LocalMetricsCollector::default();
    try_join_all(
        requests
            .iter()
            .map(|(request, _)| request.open_scalar_index("value", &uuid, &metrics)),
    )
    .await
    .unwrap();
    let concurrent_loads = metrics.index_loads.load(Ordering::Relaxed);

    let measured = format!(
        "loads {loads:?}, index reads by open {open_reads:?} and by query {query_reads:?}, \
         loads for 8 concurrent cold opens {concurrent_loads}"
    );
    assert!(open_reads[0] > 0, "{measured}");
    assert_eq!(loads, [1, 0, 0], "{measured}");
    assert_eq!(open_reads[1..], [0, 0], "{measured}");
    assert_eq!(query_reads[1..], [0, 0], "{measured}");
    assert_eq!(concurrent_loads, 1, "{measured}");
}

/// An index loaded by one request and reused by another must read what is no
/// longer cached through the second request's store.
#[rstest]
#[case::zone_map_nulls("zonemap", r#"{"rows_per_zone": 16}"#, Some("value IS NULL"))]
#[case::bloom_filter("bloomfilter", "{}", Some("value = 7"))]
#[case::bloom_filter_nulls("bloomfilter", "{}", Some("value IS NULL"))]
#[case::list_element(
    "listelement",
    r#"{"keys": ["label", "score"]}"#,
    Some("any_element(value, 'label = ''l3'' AND score = 8')")
)]
#[case::minhash_lsh(
    "minhashlsh",
    r#"{"num_hashes": 16, "num_bands": 4, "shingle_size": 2}"#,
    None
)]
#[tokio::test]
async fn test_reused_scalar_index_reads_through_current_store(
    #[case] index_type: &str,
    #[case] params: &str,
    #[case] filter: Option<&str>,
) {
    let test_dir = TempStrDir::default();
    let (field, values) = wrapper_reuse_column(index_type);
    let schema = Arc::new(ArrowSchema::new(vec![field]));
    let batch = RecordBatch::try_new(schema.clone(), vec![values]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        test_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::new(index_type.to_string())
        .with_params(&serde_json::from_str::<serde_json::Value>(params).unwrap());
    let name = Some("idx".to_owned());
    dataset
        .create_index(&["value"], IndexType::Scalar, name, &params, true)
        .await
        .unwrap();
    let uuid = dataset.load_indices_by_name("idx").await.unwrap()[0].uuid;
    let dataset = DatasetBuilder::from_uri(test_dir.as_str())
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();

    let query = |request: Dataset| async move {
        let mut scan = request.scan();
        if let Some(filter) = filter {
            scan.filter(filter).unwrap();
            let plan = scan.explain_plan(true).await.unwrap();
            assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        } else {
            let query = MinHashQuery::new("document 7 reads segment 0", "value");
            scan.minhash_search(query)
                .unwrap()
                .limit(Some(5), None)
                .unwrap();
        }
        scan.try_into_batch().await.unwrap()
    };
    let [(request_a, store_a), (request_b, store_b)] = [(); 2].map(|_| {
        let store = Arc::new(RequestIndexStoreWrapper::new(format!("_indices/{uuid}")));
        let request = dataset.with_backend_wrappers([store.clone() as Arc<dyn BackendWrapper>]);
        (request, store)
    });
    let expected = query(request_a).await;
    assert!(expected.num_rows() > 0);
    assert!(!store_a.requests.lock().unwrap().is_empty());

    // Evict everything but the index itself, then hand it to request B.
    let cache = dataset.index_cache.for_index(&uuid, None);
    let cached = cache
        .get_unsized_with_key(&ScalarIndexCacheKey)
        .await
        .unwrap();
    cache.clear().await;
    dataset.table_state.metadata_cache.clear().await;
    cache
        .insert_unsized_with_key(&ScalarIndexCacheKey, cached)
        .await;
    store_a.requests.lock().unwrap().clear();
    store_a.revoked.store(true, Ordering::Relaxed);
    let metrics = LocalMetricsCollector::default();
    request_b
        .open_scalar_index("value", &uuid, &metrics)
        .await
        .unwrap();
    assert_eq!(metrics.index_loads.load(Ordering::Relaxed), 0);
    store_b.requests.lock().unwrap().clear();

    assert_eq!(query(request_b).await, expected);
    let reads_b = store_b.requests.lock().unwrap().clone();
    assert!(
        reads_b.iter().any(|method| method.starts_with("get")),
        "the query must read the evicted data through store B: {reads_b:?}"
    );
    let reads_a = store_a.requests.lock().unwrap().clone();
    assert!(reads_a.is_empty(), "store A was used again: {reads_a:?}");
}

/// The same reuse after a compaction whose row addresses the index still has to
/// translate, which opens the index through the remapping hooks.
#[rstest]
#[case::zone_map("zonemap", r#"{"rows_per_zone": 16}"#, Some("value = 7"))]
#[case::bloom_filter("bloomfilter", "{}", Some("value = 7"))]
#[case::list_element("listelement", r#"{"keys": ["label", "score"]}"#, None)]
#[tokio::test]
async fn test_request_wrappers_reuse_remapped_scalar_index(
    #[case] index_type: &str,
    #[case] params: &str,
    #[case] filter: Option<&str>,
) {
    let test_dir = TempStrDir::default();
    let (field, values) = wrapper_reuse_column(index_type);
    let ids = Arc::new(Int32Array::from_iter_values(0..values.len() as i32));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        field,
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![ids, values]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        test_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::new(index_type.to_string())
        .with_params(&serde_json::from_str::<serde_json::Value>(params).unwrap());
    let name = Some("idx".to_owned());
    dataset
        .create_index(&["value"], IndexType::Scalar, name, &params, true)
        .await
        .unwrap();
    let uuid = dataset.load_indices_by_name("idx").await.unwrap()[0].uuid;
    let source = dataset.fragments()[0].id;
    let (transition, live) = prepare_partition(&dataset, &[source], 10).await;
    let history = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    };
    install(&mut dataset, history.encode_to_vec(), live, false).await;

    let index_dir = format!("_indices/{uuid}");
    let mut loads = Vec::new();
    let mut index_reads = Vec::new();
    for _ in 0..3 {
        let io = Arc::new(IOTracker::default());
        let request = dataset.with_backend_wrappers([io.clone() as Arc<dyn BackendWrapper>]);
        let metrics = LocalMetricsCollector::default();
        request
            .open_scalar_index("value", &uuid, &metrics)
            .await
            .unwrap();
        loads.push(metrics.index_loads.load(Ordering::Relaxed));
        if let Some(filter) = filter {
            let mut scan = request.scan();
            scan.filter(filter).unwrap();
            let plan = scan.explain_plan(true).await.unwrap();
            assert!(plan.contains("ScalarIndexQuery"), "{plan}");
            let rows = scan.try_into_batch().await.unwrap();
            assert_eq!(rows["id"].as_primitive::<Int32Type>().values(), &[7]);
        }
        let requests = io.incremental_stats().requests;
        index_reads.push(
            requests
                .iter()
                .filter(|request| request.path.as_ref().contains(&index_dir))
                .count(),
        );
    }
    let measured = format!("loads {loads:?}, index reads {index_reads:?}");
    assert!(index_reads[0] > 0, "{measured}");
    assert_eq!(loads, [1, 0, 0], "{measured}");
    assert_eq!(index_reads[1..], [0, 0], "{measured}");
}

#[tokio::test]
async fn prewarm_head_rejects_same_version_of_recreated_table() {
    let dir = TempStrDir::default();
    let path = std::path::Path::new(dir.as_str()).join("table");
    let uri = path.to_str().unwrap();
    let batch = arrow_array::record_batch!(("id", Int32, [1, 2, 3])).unwrap();
    let write = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());

    Dataset::write(write(), uri, None).await.unwrap();
    let original = DatasetBuilder::from_uri(uri).load().await.unwrap();
    assert!(original.prewarm_at_verified_head().await.unwrap());
    std::fs::rename(&path, path.with_file_name("original")).unwrap();
    Dataset::write(write(), uri, None).await.unwrap();
    let replacement = DatasetBuilder::from_uri(uri).load().await.unwrap();

    assert_eq!(original.version_id(), replacement.version_id());
    assert_eq!(
        original.manifest_location().path,
        replacement.manifest_location().path
    );
    assert!(replacement.prewarm_at_verified_head().await.unwrap());
    assert!(!original.prewarm_at_verified_head().await.unwrap());
}

#[tokio::test]
async fn scoped_prewarm_retries_when_a_manifest_segment_format_cannot_be_read() {
    let mut dataset = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("vector", array::rand_vec::<Float32Type>(4.into()))
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(8))
        .await
        .unwrap();
    assert!(dataset.index_cache.supports_scoped_prewarm());
    let fragments = dataset.fragments().as_ref().clone();
    let params = VectorIndexParams::ivf_flat(1, DistanceType::L2);
    let mut segments = Vec::new();
    for fragment in &fragments {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                .name("vector_idx".into())
                .fragments(vec![fragment.id as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    let translating = segments[0].clone();
    let direct_uuid = segments[1].uuid;
    dataset
        .commit_existing_index_segments("vector_idx", "vector", segments)
        .await
        .unwrap();
    let (transition, mut live) = prepare_partition(&dataset, &[fragments[0].id], 10).await;
    live.push(fragments[1].clone());
    let history = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    };
    install(&mut dataset, history.encode_to_vec(), live, false).await;

    let marker = dataset
        .indice_files_dir(&translating)
        .unwrap()
        .join(translating.uuid.to_string())
        .join(INDEX_FILE_NAME);
    let backup = dataset
        .indice_files_dir(&translating)
        .unwrap()
        .join(translating.uuid.to_string())
        .join("marker-backup");
    let store = dataset.storage_for_index(&translating).await.unwrap();
    store.rename(&marker, &backup).await.unwrap();
    let listing = dataset.derived_index_listing(None).await.unwrap();
    assert!(listing.unverifiable.contains("vector_idx"));
    assert!(
        listing
            .indices
            .iter()
            .any(|index| index.uuid == direct_uuid)
    );
    let error = dataset
        .prewarm_index_with_cache_budget("vector_idx")
        .await
        .unwrap_err();
    assert!(matches!(error, Error::IO { .. }), "{error}");
    assert!(error.to_string().contains("retry prewarm"), "{error}");

    store.rename(&backup, &marker).await.unwrap();
    dataset
        .prewarm_index_with_cache_budget("vector_idx")
        .await
        .unwrap();
}

#[tokio::test]
async fn test_positional_fts_prewarm_multi_segment_roundtrip() {
    use lance_index::optimize::OptimizeOptions;
    use lance_index::scalar::FullTextSearchQuery;
    use lance_index::scalar::inverted::query::{FtsQuery, PhraseQuery};
    use lance_index::{FtsPrewarmOptions, PrewarmOptions};

    let test_dir = TempStrDir::default();
    let batch1 = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        (
            "text",
            Utf8,
            [
                "quick brown fox",
                "brown quick fox",
                "lazy dog sleeps",
                "quick brown dog"
            ]
        )
    )
    .unwrap();
    let schema = batch1.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch1)].into_iter(), schema.clone()),
        test_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".to_owned()),
            &InvertedIndexParams::default().with_position(true),
            true,
        )
        .await
        .unwrap();

    let batch2 = arrow_array::record_batch!(
        ("id", Int32, [4, 5, 6, 7]),
        (
            "text",
            Utf8,
            [
                "another quick brown fox",
                "brown fox quick",
                "quick brown cat",
                "nothing matches here"
            ]
        )
    )
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch2)].into_iter(), schema),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let session = Arc::new(Session::default());
    let ds = DatasetBuilder::from_uri(test_dir.as_str())
        .with_session(session)
        .load()
        .await
        .unwrap();
    assert_eq!(ds.load_indices_by_name("text_fts").await.unwrap().len(), 2);

    let prewarm_opts = PrewarmOptions::Fts(FtsPrewarmOptions::new().with_position(true));
    let result = ds
        .prewarm_index_with_options_result("text_fts", &prewarm_opts)
        .await
        .unwrap();
    assert!(result.fully_resident);

    let hits = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Phrase(
            PhraseQuery::new("quick brown".to_owned()).with_column(Some("text".to_owned())),
        )))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = hits["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    assert_eq!(ids, vec![0, 3, 4, 6]);

    let reversed = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Phrase(
            PhraseQuery::new("brown quick".to_owned()).with_column(Some("text".to_owned())),
        )))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut rev_ids = reversed["id"].as_primitive::<Int32Type>().values().to_vec();
    rev_ids.sort_unstable();
    assert_eq!(rev_ids, vec![1]);
}

mod concurrent_scoped_prewarm {
    use super::*;
    use std::fmt;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    use futures::stream::BoxStream;
    use lance_core::cache::QuickCacheBackend;
    use lance_derive::async_trait;
    use lance_io::storage::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions, PutOptions,
        PutPayload, PutResult, Result as OSResult, StorageBackend,
    };

    fn parse_segment_uuid(location: &Path) -> Option<Uuid> {
        let mut parts = location.as_ref().split('/');
        while let Some(part) = parts.next() {
            if part == "_indices" {
                return parts.next()?.parse::<Uuid>().ok();
            }
        }
        None
    }

    struct SegmentReadGuard {
        in_flight: Arc<AtomicUsize>,
        active_segments: Arc<Mutex<HashMap<Uuid, usize>>>,
        uuid: Uuid,
    }

    impl Drop for SegmentReadGuard {
        fn drop(&mut self) {
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            let mut active = self.active_segments.lock().unwrap();
            if let Some(count) = active.get_mut(&self.uuid) {
                *count -= 1;
                if *count == 0 {
                    active.remove(&self.uuid);
                }
            }
        }
    }

    #[derive(Debug)]
    struct DelayedSegmentWrapper {
        delay: Duration,
        in_flight: Arc<AtomicUsize>,
        peak_in_flight: Arc<AtomicUsize>,
        active_segments: Arc<Mutex<HashMap<Uuid, usize>>>,
        peak_distinct_segments: Arc<AtomicUsize>,
    }

    impl DelayedSegmentWrapper {
        fn new(delay: Duration) -> Self {
            Self {
                delay,
                in_flight: Arc::new(AtomicUsize::new(0)),
                peak_in_flight: Arc::new(AtomicUsize::new(0)),
                active_segments: Arc::new(Mutex::new(HashMap::new())),
                peak_distinct_segments: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn peak_in_flight(&self) -> usize {
            self.peak_in_flight.load(Ordering::SeqCst)
        }

        fn peak_distinct_segments(&self) -> usize {
            self.peak_distinct_segments.load(Ordering::SeqCst)
        }
    }

    impl BackendWrapper for DelayedSegmentWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            Arc::new(DelayedSegmentStore {
                inner: original,
                delay: self.delay,
                in_flight: self.in_flight.clone(),
                peak_in_flight: self.peak_in_flight.clone(),
                active_segments: self.active_segments.clone(),
                peak_distinct_segments: self.peak_distinct_segments.clone(),
            })
        }
    }

    #[derive(Debug)]
    struct DelayedSegmentStore {
        inner: Arc<dyn StorageBackend>,
        delay: Duration,
        in_flight: Arc<AtomicUsize>,
        peak_in_flight: Arc<AtomicUsize>,
        active_segments: Arc<Mutex<HashMap<Uuid, usize>>>,
        peak_distinct_segments: Arc<AtomicUsize>,
    }

    impl DelayedSegmentStore {
        async fn enter_segment_read(&self, location: &Path) -> Option<SegmentReadGuard> {
            let uuid = parse_segment_uuid(location)?;
            let in_flight = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak_in_flight.fetch_max(in_flight, Ordering::SeqCst);
            let distinct = {
                let mut active = self.active_segments.lock().unwrap();
                *active.entry(uuid).or_insert(0) += 1;
                active.len()
            };
            self.peak_distinct_segments
                .fetch_max(distinct, Ordering::SeqCst);
            let guard = SegmentReadGuard {
                in_flight: self.in_flight.clone(),
                active_segments: self.active_segments.clone(),
                uuid,
            };
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            Some(guard)
        }
    }

    impl fmt::Display for DelayedSegmentStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "DelayedSegmentStore")
        }
    }

    #[async_trait]
    impl StorageBackend for DelayedSegmentStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> OSResult<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> OSResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
            let _guard = if options.head {
                None
            } else {
                self.enter_segment_read(location).await
            };
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[std::ops::Range<u64>],
        ) -> OSResult<Vec<bytes::Bytes>> {
            let _guard = self.enter_segment_read(location).await;
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, OSResult<Path>>,
        ) -> BoxStream<'static, OSResult<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, OSResult<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> OSResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, options).await
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> OSResult<()> {
            self.inner.copy_opts(from, to, options).await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            options: lance_io::storage::RenameOptions,
        ) -> OSResult<()> {
            self.inner.rename_opts(from, to, options).await
        }
    }

    async fn build_multi_segment_ivf_dataset(uri: &str, num_segments: usize) {
        let reader = gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(4.into()))
            .into_reader_rows(
                lance_datagen::RowCount::from(16),
                lance_datagen::BatchCount::from(num_segments as u32),
            );
        let mut dataset = Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                max_rows_per_file: 16,
                max_rows_per_group: 16,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let fragments = dataset.fragments().as_ref().clone();
        assert_eq!(fragments.len(), num_segments);
        let params = VectorIndexParams::ivf_flat(1, DistanceType::L2);
        let mut segments = Vec::with_capacity(num_segments);
        for fragment in &fragments {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                    .name("vector_idx".into())
                    .fragments(vec![fragment.id as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("vector_idx", "vector", segments)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn scoped_prewarm_opens_segments_concurrently() {
        let dir = TempStrDir::default();
        let num_segments = 6;
        let io_cap = 3;
        build_multi_segment_ivf_dataset(dir.as_str(), num_segments).await;

        let wrapper = Arc::new(DelayedSegmentWrapper::new(Duration::from_millis(20)));
        let backend = Arc::new(QuickCacheBackend::with_capacity(64 * 1024 * 1024));
        let dataset = DatasetBuilder::from_uri(dir.as_str())
            .with_index_cache_backend(backend)
            .with_store_params(StorageParams {
                io_parallelism: Some(io_cap),
                backend_wrappers: vec![wrapper.clone()],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        assert!(dataset.index_cache.supports_scoped_prewarm());
        assert_eq!(dataset.table_state.storage.io_parallelism(), io_cap);

        dataset
            .prewarm_index_with_cache_budget("vector_idx")
            .await
            .unwrap();

        let peak_segments = wrapper.peak_distinct_segments();
        let peak_requests = wrapper.peak_in_flight();
        assert!(
            peak_segments > 1,
            "expected concurrent segment opens (peak distinct segments > 1), got {peak_segments}"
        );
        assert!(
            peak_segments <= io_cap,
            "expected segment concurrency bounded by io_parallelism={io_cap}, got {peak_segments}"
        );
        assert!(
            peak_requests <= io_cap,
            "expected total in-flight requests bounded by io_parallelism={io_cap}, got {peak_requests}"
        );
    }

    #[tokio::test]
    async fn scoped_prewarm_concurrent_tight_budget_fails_cleanly() {
        let dir = TempStrDir::default();
        build_multi_segment_ivf_dataset(dir.as_str(), 4).await;

        let backend = Arc::new(QuickCacheBackend::with_capacity(256));
        let dataset = DatasetBuilder::from_uri(dir.as_str())
            .with_index_cache_backend(backend)
            .with_store_params(StorageParams {
                io_parallelism: Some(4),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        assert!(dataset.index_cache.supports_scoped_prewarm());

        let error = dataset
            .prewarm_index_with_cache_budget("vector_idx")
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("prewarm"), "{error}");
    }

    #[derive(Debug)]
    struct UnverifiedCountingWrapper {
        index_path: String,
        reads: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl lance_io::storage::BackendWrapper for UnverifiedCountingWrapper {
        fn wrap(
            &self,
            _storage_prefix: &str,
            original: Arc<dyn lance_io::storage::StorageBackend>,
        ) -> Arc<dyn lance_io::storage::StorageBackend> {
            let mut policy = lance_io::utils::testing::ProxyBackendPolicy::new();
            let index_path = self.index_path.clone();
            let reads = self.reads.clone();
            policy.set_before_policy(
                "count_unverified_reads",
                Arc::new(move |_, path| {
                    if path.as_ref().contains(&index_path) {
                        reads.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(())
                }),
            );
            Arc::new(lance_io::utils::testing::ProxyBackend::new(
                original,
                Arc::new(Mutex::new(policy)),
            ))
        }
    }

    #[tokio::test]
    async fn test_unverified_fts_dataset_prewarm_strict_and_best_effort_zero_reads() {
        let dir = TempStrDir::default();
        let data = gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("text", array::fill_utf8("alpha beta gamma".to_string()))
            .into_reader_rows(
                lance_datagen::RowCount::from(16),
                lance_datagen::BatchCount::from(1),
            );
        let mut writer = Dataset::write(data, dir.as_str(), None).await.unwrap();
        writer
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_idx".into()),
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        writer
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".into()),
                &ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree),
                true,
            )
            .await
            .unwrap();
        let index_meta = writer
            .load_index_by_name("text_idx")
            .await
            .unwrap()
            .unwrap();

        let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let wrapper = Arc::new(UnverifiedCountingWrapper {
            index_path: format!("_indices/{}", index_meta.uuid),
            reads: reads.clone(),
        });
        let dataset = DatasetBuilder::from_uri(dir.as_str())
            .with_store_params(StorageParams {
                backend_wrappers: vec![wrapper],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        assert!(dataset.table_state.storage.physical_store_id().is_none());

        // 1. Strict default `prewarm_index` fails with NotSupported and 0 index reads.
        reads.store(0, Ordering::Relaxed);
        let err = dataset.prewarm_index("text_idx").await.unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");
        assert_eq!(reads.load(Ordering::Relaxed), 0);

        // 2. Explicit Strict `FtsPrewarmMode::Strict` fails with NotSupported and 0 index reads.
        let strict_opts = PrewarmOptions::Fts(
            FtsPrewarmOptions::default().with_mode(lance_index::FtsPrewarmMode::Strict),
        );
        let err = dataset
            .prewarm_index_with_options("text_idx", &strict_opts)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");
        assert_eq!(reads.load(Ordering::Relaxed), 0);

        // 3. Explicit BestEffort returns partial diagnostics with 0 index reads.
        let best_effort_opts = PrewarmOptions::Fts(
            FtsPrewarmOptions::default().with_mode(lance_index::FtsPrewarmMode::BestEffort),
        );
        let res = dataset
            .prewarm_index_with_options_result("text_idx", &best_effort_opts)
            .await
            .unwrap();
        assert!(!res.fully_resident);
        assert!(
            res.diagnostics
                .as_ref()
                .is_some_and(|d| !d.failing_segments.is_empty())
        );
        assert_eq!(reads.load(Ordering::Relaxed), 0);

        // 4. Non-FTS index with Fts options still returns InvalidInput.
        let err = dataset
            .prewarm_index_with_options("id_idx", &best_effort_opts)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");

        // 5. Direct single-handle `InvertedIndex::prewarm()` still succeeds without
        // publishing to `ScalarIndexCacheKey`.
        let opened = dataset
            .open_scalar_index("text", &index_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        opened.prewarm().await.unwrap();
        let scalar_cache = scalar::scalar_index_cache(&dataset, &index_meta, &None);
        assert!(
            scalar_cache
                .get_unsized_with_key(&ScalarIndexCacheKey)
                .await
                .is_none(),
            "unverified FTS must never publish to ScalarIndexCacheKey"
        );
    }

    #[tokio::test]
    async fn test_unverified_fts_zero_retention_whole_and_subset_opens() {
        let dir = TempStrDir::default();
        let data = gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("text", array::fill_utf8("alpha beta".to_string()))
            .into_reader_rows(
                lance_datagen::RowCount::from(16),
                lance_datagen::BatchCount::from(1),
            );
        let mut writer = Dataset::write(data, dir.as_str(), None).await.unwrap();
        writer
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_idx".into()),
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let index_meta = writer
            .load_index_by_name("text_idx")
            .await
            .unwrap()
            .unwrap();

        let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let wrapper = Arc::new(UnverifiedCountingWrapper {
            index_path: format!("_indices/{}", index_meta.uuid),
            reads: reads.clone(),
        });
        let dataset = DatasetBuilder::from_uri(dir.as_str())
            .with_store_params(StorageParams {
                backend_wrappers: vec![wrapper],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();

        // Whole-segment open bypasses `ScalarIndexCacheKey` & `live_index_for_lance_store`.
        let whole_a = dataset
            .open_scalar_index("text", &index_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let whole_b = dataset
            .open_scalar_index("text", &index_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(
            !Arc::ptr_eq(&whole_a, &whole_b),
            "unverified FTS whole opens must never share a cached live handle"
        );
        let inv_a = whole_a.as_any().downcast_ref::<InvertedIndex>().unwrap();
        let part_ids = inv_a.partition_ids();
        assert!(!part_ids.is_empty());

        // Partition-subset open also bypasses `ScalarIndexCacheKey` & `live_index_for_lance_store`.
        let sub_a = scalar::open_inverted_index_partitions(
            &dataset,
            "text",
            &index_meta.uuid,
            Some(&part_ids[..1]),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        let sub_b = scalar::open_inverted_index_partitions(
            &dataset,
            "text",
            &index_meta.uuid,
            Some(&part_ids[..1]),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        assert!(
            !Arc::ptr_eq(&sub_a, &sub_b),
            "unverified FTS subset opens must never share a cached live handle"
        );

        let scalar_cache = scalar::scalar_index_cache(&dataset, &index_meta, &None);
        assert!(
            scalar_cache
                .get_unsized_with_key(&ScalarIndexCacheKey)
                .await
                .is_none()
        );
    }

    #[derive(Debug)]
    struct FlippingBackend {
        inner: Arc<dyn StorageBackend>,
        from_prefix: String,
        to_prefix: String,
        flipped: Arc<std::sync::atomic::AtomicBool>,
    }

    impl std::fmt::Display for FlippingBackend {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FlippingBackend({})", self.inner)
        }
    }

    impl FlippingBackend {
        fn map_path(&self, location: &Path) -> Path {
            if !self.flipped.load(Ordering::Relaxed) {
                return location.clone();
            }
            let raw = location.as_ref();
            if let Some(rest) = raw.strip_prefix(&self.from_prefix) {
                Path::from(format!("{}{}", self.to_prefix, rest))
            } else {
                location.clone()
            }
        }
    }

    #[async_trait]
    impl StorageBackend for FlippingBackend {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> OSResult<PutResult> {
            let mapped = self.map_path(location);
            self.inner.put_opts(&mapped, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> OSResult<Box<dyn MultipartUpload>> {
            let mapped = self.map_path(location);
            self.inner.put_multipart_opts(&mapped, opts).await
        }

        async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
            let mapped = self.map_path(location);
            self.inner.get_opts(&mapped, options).await
        }

        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[std::ops::Range<u64>],
        ) -> OSResult<Vec<bytes::Bytes>> {
            let mapped = self.map_path(location);
            self.inner.get_ranges(&mapped, ranges).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, OSResult<Path>>,
        ) -> BoxStream<'static, OSResult<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
            let mapped = prefix.map(|p| self.map_path(p));
            self.inner.list(mapped.as_ref())
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, OSResult<ObjectMeta>> {
            let mapped = prefix.map(|p| self.map_path(p));
            let mapped_off = self.map_path(offset);
            self.inner.list_with_offset(mapped.as_ref(), &mapped_off)
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> OSResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, options).await
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
            let mapped = prefix.map(|p| self.map_path(p));
            self.inner.list_with_delimiter(mapped.as_ref()).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> OSResult<()> {
            let mapped_from = self.map_path(from);
            let mapped_to = self.map_path(to);
            self.inner
                .copy_opts(&mapped_from, &mapped_to, options)
                .await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            options: lance_io::storage::RenameOptions,
        ) -> OSResult<()> {
            let mapped_from = self.map_path(from);
            let mapped_to = self.map_path(to);
            self.inner
                .rename_opts(&mapped_from, &mapped_to, options)
                .await
        }
    }

    #[derive(Debug)]
    struct FlippingWrapper {
        from_prefix: String,
        to_prefix: String,
        flipped: Arc<std::sync::atomic::AtomicBool>,
    }

    impl BackendWrapper for FlippingWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            Arc::new(FlippingBackend {
                inner: original,
                from_prefix: self.from_prefix.clone(),
                to_prefix: self.to_prefix.clone(),
                flipped: self.flipped.clone(),
            })
        }
    }

    /// Dynamic/unverified backend flipping from dataset A to dataset B at the
    /// same URI + index UUID under a shared Session must NEVER return stale A
    /// results on either whole-segment or partition-subset opens.
    #[tokio::test]
    async fn test_unverified_fts_dynamic_backend_flip_whole_and_subset() {
        let dir_a = TempStrDir::default();
        let dir_b = TempStrDir::default();
        let dir_b_tmp = TempStrDir::default();

        // Write dataset A with term "onlya".
        let data_a = gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("text", array::fill_utf8("onlya shared".to_string()))
            .into_reader_rows(
                lance_datagen::RowCount::from(8),
                lance_datagen::BatchCount::from(1),
            );
        let mut ds_a = Dataset::write(data_a, dir_a.as_str(), None).await.unwrap();
        ds_a.create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".into()),
            &InvertedIndexParams::default().stem(false),
            true,
        )
        .await
        .unwrap();
        let uuid = ds_a
            .load_index_by_name("text_idx")
            .await
            .unwrap()
            .unwrap()
            .uuid;

        fn copy_dir_all(src: &std::path::Path, dst: &std::path::Path) {
            std::fs::create_dir_all(dst).unwrap();
            for entry in std::fs::read_dir(src).unwrap() {
                let entry = entry.unwrap();
                let ty = entry.file_type().unwrap();
                let dst_path = dst.join(entry.file_name());
                if ty.is_dir() {
                    copy_dir_all(&entry.path(), &dst_path);
                } else {
                    std::fs::copy(entry.path(), dst_path).unwrap();
                }
            }
        }

        // Copy dataset A to dir_b so both share the exact same relative layout
        // and index UUID, then overwrite dir_b's FTS index files in place with
        // a brand-new index containing "onlyb" under the SAME UUID.
        copy_dir_all(
            std::path::Path::new(dir_a.as_str()),
            std::path::Path::new(dir_b.as_str()),
        );
        let data_b = gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("text", array::fill_utf8("onlyb shared".to_string()))
            .into_reader_rows(
                lance_datagen::RowCount::from(8),
                lance_datagen::BatchCount::from(1),
            );
        let mut ds_b_tmp = Dataset::write(data_b, dir_b_tmp.as_str(), None)
            .await
            .unwrap();
        ds_b_tmp
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_idx".into()),
                &InvertedIndexParams::default().stem(false),
                true,
            )
            .await
            .unwrap();
        let uuid_b = ds_b_tmp
            .load_index_by_name("text_idx")
            .await
            .unwrap()
            .unwrap()
            .uuid;
        let dst_idx_dir = std::path::Path::new(dir_b.as_str())
            .join("_indices")
            .join(uuid.to_string());
        std::fs::remove_dir_all(&dst_idx_dir).unwrap();
        copy_dir_all(
            &std::path::Path::new(dir_b_tmp.as_str())
                .join("_indices")
                .join(uuid_b.to_string()),
            &dst_idx_dir,
        );

        let flipped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let wrapper = Arc::new(FlippingWrapper {
            from_prefix: Path::from_filesystem_path(dir_a.as_str())
                .unwrap()
                .as_ref()
                .to_owned(),
            to_prefix: Path::from_filesystem_path(dir_b.as_str())
                .unwrap()
                .as_ref()
                .to_owned(),
            flipped: flipped.clone(),
        });
        let session = Arc::new(Session::default());

        let ds = DatasetBuilder::from_uri(dir_a.as_str())
            .with_session(session.clone())
            .with_store_params(StorageParams {
                backend_wrappers: vec![wrapper],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        assert!(ds.table_state.storage.physical_store_id().is_none());

        // Read A (whole + subset), keep handles alive while flipping to B!
        let whole_a = ds
            .open_scalar_index("text", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let inv_a = whole_a.as_any().downcast_ref::<InvertedIndex>().unwrap();
        let part_ids = inv_a.partition_ids();
        let sub_a = scalar::open_inverted_index_partitions(
            &ds,
            "text",
            &uuid,
            Some(&part_ids[..1]),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        let (rows_a, _) = sub_a
            .bm25_search(
                Arc::new(lance_index::scalar::inverted::query::Tokens::new(
                    vec!["onlya".into()],
                    lance_index::scalar::inverted::document_tokenizer::DocType::Text,
                )),
                Arc::new(lance_index::scalar::inverted::query::FtsSearchParams::default()),
                lance_index::scalar::inverted::query::Operator::Or,
                Arc::new(lance_index::prefilter::NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        assert!(!rows_a.is_empty());

        // Flip backend A -> B while `whole_a` and `sub_a` are STILL ALIVE!
        flipped.store(true, Ordering::SeqCst);

        let whole_b = ds
            .open_scalar_index("text", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let inv_b = whole_b.as_any().downcast_ref::<InvertedIndex>().unwrap();
        let (rows_b_whole, _) = inv_b
            .bm25_search(
                Arc::new(lance_index::scalar::inverted::query::Tokens::new(
                    vec!["onlyb".into()],
                    lance_index::scalar::inverted::document_tokenizer::DocType::Text,
                )),
                Arc::new(lance_index::scalar::inverted::query::FtsSearchParams::default()),
                lance_index::scalar::inverted::query::Operator::Or,
                Arc::new(lance_index::prefilter::NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        assert!(
            !rows_b_whole.is_empty(),
            "whole open after A->B flip must see B"
        );
        let (rows_a_after_flip, _) = inv_b
            .bm25_search(
                Arc::new(lance_index::scalar::inverted::query::Tokens::new(
                    vec!["onlya".into()],
                    lance_index::scalar::inverted::document_tokenizer::DocType::Text,
                )),
                Arc::new(lance_index::scalar::inverted::query::FtsSearchParams::default()),
                lance_index::scalar::inverted::query::Operator::Or,
                Arc::new(lance_index::prefilter::NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        assert!(
            rows_a_after_flip.is_empty(),
            "whole open after A->B flip must NOT see stale A"
        );

        let sub_b = scalar::open_inverted_index_partitions(
            &ds,
            "text",
            &uuid,
            Some(&part_ids[..1]),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        let (rows_b_sub, _) = sub_b
            .bm25_search(
                Arc::new(lance_index::scalar::inverted::query::Tokens::new(
                    vec!["onlyb".into()],
                    lance_index::scalar::inverted::document_tokenizer::DocType::Text,
                )),
                Arc::new(lance_index::scalar::inverted::query::FtsSearchParams::default()),
                lance_index::scalar::inverted::query::Operator::Or,
                Arc::new(lance_index::prefilter::NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        assert!(
            !rows_b_sub.is_empty(),
            "subset open after A->B flip must see B"
        );
        drop((whole_a, sub_a, whole_b, sub_b));

        // Phase 2: Post-drop endpoint reopen (flip B -> A after dropping all
        // previous handles, then reopen whole + subset -> must see A cleanly,
        // then drop all A handles, flip A -> B, and reopen whole + subset ->
        // must see B cleanly with zero stale snapshot/payload reuse!).
        flipped.store(false, Ordering::SeqCst);
        let whole_a_post = ds
            .open_scalar_index("text", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let inv_a_post = whole_a_post
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .unwrap();
        let (rows_a_post, _) = inv_a_post
            .bm25_search(
                Arc::new(lance_index::scalar::inverted::query::Tokens::new(
                    vec!["onlya".into()],
                    lance_index::scalar::inverted::document_tokenizer::DocType::Text,
                )),
                Arc::new(lance_index::scalar::inverted::query::FtsSearchParams::default()),
                lance_index::scalar::inverted::query::Operator::Or,
                Arc::new(lance_index::prefilter::NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        assert!(
            !rows_a_post.is_empty(),
            "post-drop flip back to A must see A"
        );
        drop(whole_a_post);

        flipped.store(true, Ordering::SeqCst);
        let whole_b_post = ds
            .open_scalar_index("text", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let inv_b_post = whole_b_post
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .unwrap();
        let (rows_b_post, _) = inv_b_post
            .bm25_search(
                Arc::new(lance_index::scalar::inverted::query::Tokens::new(
                    vec!["onlyb".into()],
                    lance_index::scalar::inverted::document_tokenizer::DocType::Text,
                )),
                Arc::new(lance_index::scalar::inverted::query::FtsSearchParams::default()),
                lance_index::scalar::inverted::query::Operator::Or,
                Arc::new(lance_index::prefilter::NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        assert!(
            !rows_b_post.is_empty(),
            "post-drop flip A->B whole open must see B"
        );
        let (rows_a_stale, _) = inv_b_post
            .bm25_search(
                Arc::new(lance_index::scalar::inverted::query::Tokens::new(
                    vec!["onlya".into()],
                    lance_index::scalar::inverted::document_tokenizer::DocType::Text,
                )),
                Arc::new(lance_index::scalar::inverted::query::FtsSearchParams::default()),
                lance_index::scalar::inverted::query::Operator::Or,
                Arc::new(lance_index::prefilter::NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        assert!(
            rows_a_stale.is_empty(),
            "post-drop flip A->B must not see stale A"
        );
        let sub_b_post = scalar::open_inverted_index_partitions(
            &ds,
            "text",
            &uuid,
            Some(&part_ids[..1]),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        let (rows_b_sub_post, _) = sub_b_post
            .bm25_search(
                Arc::new(lance_index::scalar::inverted::query::Tokens::new(
                    vec!["onlyb".into()],
                    lance_index::scalar::inverted::document_tokenizer::DocType::Text,
                )),
                Arc::new(lance_index::scalar::inverted::query::FtsSearchParams::default()),
                lance_index::scalar::inverted::query::Operator::Or,
                Arc::new(lance_index::prefilter::NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        assert!(
            !rows_b_sub_post.is_empty(),
            "post-drop flip A->B subset open must see B"
        );
    }

    /// Mock-S3 overlapping-key matrix + zero-capacity `QuickCacheBackend::set_capacity(0 -> N)`:
    /// Two distinct mock S3 endpoints serving identical `s3://shared-bucket/idx`
    /// with overlapping `partition_id = 0` and `token_id = 0`, plus a `PrefixWrapper`
    /// (unverified), sharing ONE `QuickCacheBackend::with_capacity(0)` index cache
    /// and ONE `QuickCacheBackend::with_capacity(0)` metadata cache, resized `0 -> 16 MiB`:
    /// assert distinct `Some(PhysicalStoreId)` on the two mock S3 endpoints, `None`
    /// on `PrefixWrapper`, and zero cross-hits across `IndexFileMetadataKey` + FTS keys.
    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn test_mock_s3_overlapping_keys_and_zero_capacity_resize_isolation() {
        use lance_core::cache::{LanceCache, QuickCacheBackend};
        use lance_index::scalar::inverted::InvertedIndexPlugin;
        use lance_index::scalar::lance_format::LanceIndexStore;
        use lance_index::scalar::registry::ScalarIndexPlugin;
        use lance_io::storage::StorageRegistry;
        use wiremock::matchers::any;
        use wiremock::{Mock, MockServer, Request, ResponseTemplate};

        #[derive(Debug)]
        struct TenantPrefixBackend {
            inner: Arc<dyn StorageBackend>,
        }
        impl std::fmt::Display for TenantPrefixBackend {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "TenantPrefixBackend({})", self.inner)
            }
        }
        #[async_trait]
        impl StorageBackend for TenantPrefixBackend {
            async fn put_opts(
                &self,
                location: &Path,
                payload: PutPayload,
                opts: PutOptions,
            ) -> OSResult<PutResult> {
                let prefixed = Path::from(format!("tenant/{location}"));
                self.inner.put_opts(&prefixed, payload, opts).await
            }
            async fn put_multipart_opts(
                &self,
                location: &Path,
                opts: PutMultipartOptions,
            ) -> OSResult<Box<dyn MultipartUpload>> {
                let prefixed = Path::from(format!("tenant/{location}"));
                self.inner.put_multipart_opts(&prefixed, opts).await
            }
            async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
                let prefixed = Path::from(format!("tenant/{location}"));
                self.inner.get_opts(&prefixed, options).await
            }
            async fn get_ranges(
                &self,
                location: &Path,
                ranges: &[std::ops::Range<u64>],
            ) -> OSResult<Vec<bytes::Bytes>> {
                let prefixed = Path::from(format!("tenant/{location}"));
                self.inner.get_ranges(&prefixed, ranges).await
            }
            fn delete_stream(
                &self,
                locations: BoxStream<'static, OSResult<Path>>,
            ) -> BoxStream<'static, OSResult<Path>> {
                self.inner.delete_stream(locations)
            }
            fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
                let prefixed = prefix.map(|p| Path::from(format!("tenant/{p}")));
                self.inner.list(prefixed.as_ref())
            }
            fn list_with_offset(
                &self,
                prefix: Option<&Path>,
                offset: &Path,
            ) -> BoxStream<'static, OSResult<ObjectMeta>> {
                let prefixed = prefix.map(|p| Path::from(format!("tenant/{p}")));
                let prefixed_off = Path::from(format!("tenant/{offset}"));
                self.inner
                    .list_with_offset(prefixed.as_ref(), &prefixed_off)
            }
            async fn list_paginated(
                &self,
                prefix: Option<&str>,
                options: PaginatedListOptions,
            ) -> OSResult<PaginatedListResult> {
                self.inner.list_paginated(prefix, options).await
            }
            async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
                let prefixed = prefix.map(|p| Path::from(format!("tenant/{p}")));
                self.inner.list_with_delimiter(prefixed.as_ref()).await
            }
            async fn copy_opts(
                &self,
                from: &Path,
                to: &Path,
                options: CopyOptions,
            ) -> OSResult<()> {
                let p_from = Path::from(format!("tenant/{from}"));
                let p_to = Path::from(format!("tenant/{to}"));
                self.inner.copy_opts(&p_from, &p_to, options).await
            }
            async fn rename_opts(
                &self,
                from: &Path,
                to: &Path,
                options: lance_io::storage::RenameOptions,
            ) -> OSResult<()> {
                let p_from = Path::from(format!("tenant/{from}"));
                let p_to = Path::from(format!("tenant/{to}"));
                self.inner.rename_opts(&p_from, &p_to, options).await
            }
        }
        #[derive(Debug)]
        struct TenantPrefixWrapper;
        impl BackendWrapper for TenantPrefixWrapper {
            fn wrap(
                &self,
                _store_prefix: &str,
                original: Arc<dyn StorageBackend>,
            ) -> Arc<dyn StorageBackend> {
                Arc::new(TenantPrefixBackend { inner: original })
            }
        }

        async fn build_fts_index_dir(
            term: &str,
            row_id_start: i32,
        ) -> (TempStrDir, std::path::PathBuf, prost_types::Any, u32) {
            let dir = TempStrDir::default();
            let ids = Int32Array::from_iter_values(row_id_start..row_id_start + 8);
            let texts =
                StringArray::from_iter_values((0..8).map(|i| format!("{term} shared doc{i}")));
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new("text", DataType::Utf8, false),
            ]));
            let batch =
                RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(texts)]).unwrap();
            let mut ds = Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                dir.as_str(),
                None,
            )
            .await
            .unwrap();
            ds.create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_idx".into()),
                &InvertedIndexParams::default().stem(false),
                true,
            )
            .await
            .unwrap();
            let meta = ds.load_index_by_name("text_idx").await.unwrap().unwrap();
            let idx_dir = std::path::Path::new(dir.as_str())
                .join("_indices")
                .join(meta.uuid.to_string());
            let details = meta.index_details.unwrap().as_ref().clone();
            let index_version = meta.index_version as u32;
            (dir, idx_dir, details, index_version)
        }

        async fn start_mock_s3(root: std::path::PathBuf) -> MockServer {
            let server = MockServer::start().await;
            Mock::given(any())
                .respond_with(move |req: &Request| {
                    let path = req.url.path();
                    let rel = path
                        .strip_prefix("/shared-bucket/idx/")
                        .or_else(|| path.strip_prefix("/shared-bucket/tenant/idx/"))
                        .unwrap_or("");
                    let file_path = root.join(rel);
                    let Ok(bytes) = std::fs::read(&file_path) else {
                        return ResponseTemplate::new(404);
                    };
                    if req.method.as_str() == "HEAD" {
                        return ResponseTemplate::new(200)
                            .insert_header("content-length", bytes.len().to_string())
                            .insert_header("etag", "\"mock-etag\"");
                    }
                    if let Some(range_hdr) = req.headers.get("range").and_then(|v| v.to_str().ok())
                        && let Some(spec) = range_hdr.strip_prefix("bytes=")
                        && let Some((s, e)) = spec.split_once('-')
                    {
                        let start: usize = s.parse().unwrap_or(0);
                        let end: usize = e
                            .parse::<usize>()
                            .unwrap_or(bytes.len().saturating_sub(1))
                            .min(bytes.len().saturating_sub(1));
                        let slice = bytes[start..=end].to_vec();
                        return ResponseTemplate::new(206)
                            .insert_header(
                                "content-range",
                                format!("bytes {start}-{end}/{}", bytes.len()),
                            )
                            .insert_header("content-length", slice.len().to_string())
                            .insert_header("etag", "\"mock-etag\"")
                            .set_body_bytes(slice);
                    }
                    ResponseTemplate::new(200)
                        .insert_header("content-length", bytes.len().to_string())
                        .insert_header("etag", "\"mock-etag\"")
                        .set_body_bytes(bytes)
                })
                .mount(&server)
                .await;
            server
        }

        async fn search_idx(index: &InvertedIndex, term: &str) -> Vec<u64> {
            let (mut rows, _) = index
                .bm25_search(
                    Arc::new(lance_index::scalar::inverted::query::Tokens::new(
                        vec![term.to_owned()],
                        lance_index::scalar::inverted::document_tokenizer::DocType::Text,
                    )),
                    Arc::new(lance_index::scalar::inverted::query::FtsSearchParams::default()),
                    lance_index::scalar::inverted::query::Operator::Or,
                    Arc::new(lance_index::prefilter::NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    None,
                )
                .await
                .unwrap();
            rows.sort_unstable();
            rows
        }

        let (_tmp_a, idx_dir_a, details_a, ver_a) = build_fts_index_dir("onlya", 0).await;
        let (_tmp_b, idx_dir_b, details_b, ver_b) = build_fts_index_dir("onlyb", 100).await;

        let server_a = start_mock_s3(idx_dir_a).await;
        let server_b = start_mock_s3(idx_dir_b).await;

        let make_s3_params = |endpoint: String, wrappers: Vec<Arc<dyn BackendWrapper>>| {
            let mut opts = HashMap::new();
            opts.insert("aws_region".into(), "us-east-1".into());
            opts.insert("aws_endpoint".into(), endpoint);
            opts.insert("allow_http".into(), "true".into());
            opts.insert("aws_skip_signature".into(), "true".into());
            StorageParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(opts),
                )),
                backend_wrappers: wrappers,
                ..Default::default()
            }
        };

        let uri = "s3://shared-bucket/idx";
        let (storage_a, path_a) = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
            uri,
            &make_s3_params(server_a.uri(), vec![]),
        )
        .await
        .unwrap();
        let (storage_b, path_b) = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
            uri,
            &make_s3_params(server_b.uri(), vec![]),
        )
        .await
        .unwrap();
        let (storage_prefix, path_prefix) = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
            uri,
            &make_s3_params(server_a.uri(), vec![Arc::new(TenantPrefixWrapper)]),
        )
        .await
        .unwrap();

        assert_eq!(path_a, path_b);
        assert_eq!(path_a, path_prefix);
        assert!(storage_a.physical_store_id().is_some());
        assert!(storage_b.physical_store_id().is_some());
        assert_ne!(storage_a.physical_store_id(), storage_b.physical_store_id());
        assert!(
            storage_prefix.physical_store_id().is_none(),
            "PrefixWrapper must clear physical_store_id to None"
        );

        let idx_backend = Arc::new(QuickCacheBackend::with_capacity(0));
        let idx_cache = LanceCache::with_backend(idx_backend.clone());
        let meta_backend = Arc::new(QuickCacheBackend::with_capacity(0));
        let meta_cache = Arc::new(LanceCache::with_backend(meta_backend.clone()));

        let store_a: Arc<dyn lance_index::scalar::IndexStore> =
            Arc::new(LanceIndexStore::new(storage_a, path_a, meta_cache.clone()));
        let store_b: Arc<dyn lance_index::scalar::IndexStore> =
            Arc::new(LanceIndexStore::new(storage_b, path_b, meta_cache.clone()));
        let store_prefix: Arc<dyn lance_index::scalar::IndexStore> = Arc::new(
            LanceIndexStore::new(storage_prefix, path_prefix, meta_cache),
        );

        // Load & search A while capacity == 0, then resize 0 -> 16 MiB and prewarm A.
        let loaded_a = InvertedIndexPlugin
            .load_index(store_a, &details_a, ver_a, None, &idx_cache)
            .await
            .unwrap();
        let inv_a = loaded_a.as_any().downcast_ref::<InvertedIndex>().unwrap();
        assert_eq!(search_idx(inv_a, "onlya").await.len(), 8);

        idx_backend.set_capacity(16 * 1024 * 1024);
        meta_backend.set_capacity(4 * 1024 * 1024);
        inv_a.prewarm().await.unwrap();
        assert!(inv_a.prewarm_residency_result(false).await.fully_resident);

        // Open B on the IDENTICAL `s3://shared-bucket/idx` path sharing the SAME
        // `idx_cache` and `meta_cache` -> zero cross-hits with A!
        let loaded_b = InvertedIndexPlugin
            .load_index(store_b, &details_b, ver_b, None, &idx_cache)
            .await
            .unwrap();
        let inv_b = loaded_b.as_any().downcast_ref::<InvertedIndex>().unwrap();
        assert_eq!(search_idx(inv_b, "onlyb").await.len(), 8);
        assert!(search_idx(inv_b, "onlya").await.is_empty());

        // Open PrefixWrapper store on the SAME `idx_cache` and `meta_cache` ->
        // unverified path works cleanly with zero cache pollution.
        let loaded_p = InvertedIndexPlugin
            .load_index(store_prefix, &details_a, ver_a, None, &idx_cache)
            .await
            .unwrap();
        let inv_p = loaded_p.as_any().downcast_ref::<InvertedIndex>().unwrap();
        assert_eq!(search_idx(inv_p, "onlya").await.len(), 8);
        assert!(search_idx(inv_p, "onlyb").await.is_empty());
    }
}
