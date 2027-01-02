// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::super::pq_cache::{PqPartitionData, PqPartitionKey};
use super::*;
use lance_index::Index;
use lance_index::vector::quantizer::{Quantizer, QuantizerStorage};
use lance_select::RowSetOps;

async fn make_pq_index(
    bits: usize,
    distance: DistanceType,
    hnsw: bool,
) -> (TempStrDir, Dataset, Uuid) {
    let dir = TempStrDir::default();
    let (batch, schema) = make_seeded_vector_batch(LIGHTWEIGHT_PQ_ROWS);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let mut ivf = IvfBuildParams::new(LIGHTWEIGHT_PQ_PARTITIONS);
    ivf.max_iters = 2;
    ivf.sample_rate = LIGHTWEIGHT_IVF_SAMPLE_RATE;
    let params = if hnsw {
        VectorIndexParams::with_ivf_hnsw_pq_params(
            distance,
            ivf,
            lightweight_hnsw_params(),
            lightweight_pq_params_with_bits(bits),
        )
    } else {
        VectorIndexParams::with_ivf_pq_params(distance, ivf, lightweight_pq_params_with_bits(bits))
    };
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("pq_cache_idx".to_owned()),
            &params,
            true,
        )
        .await
        .unwrap();
    let uuid = dataset.load_indices_by_name("pq_cache_idx").await.unwrap()[0].uuid;
    (dir, dataset, uuid)
}

async fn seed_incompatible_pq_cache_entry<S: IvfSubIndex + 'static>(
    ivf: &super::super::IVFIndex<S, ProductQuantizer>,
    partition_id: usize,
    fresh: &PartitionEntry<S, ProductQuantizer>,
) {
    let codes = FixedSizeListArray::try_new_from_values(
        arrow_array::UInt8Array::from(vec![0; fresh.storage.len()]),
        1,
    )
    .unwrap();
    let batch = RecordBatch::try_from_iter(vec![
        (ROW_ID, fresh.storage.batch()[ROW_ID].clone()),
        (
            lance_index::vector::PQ_CODE_COLUMN,
            Arc::new(codes) as ArrayRef,
        ),
    ])
    .unwrap();
    let wrong = lance_index::vector::pq::storage::ProductQuantizationStorage::new(
        fresh.storage.codebook().clone(),
        batch,
        8,
        1,
        DIM,
        ivf.distance_type,
        true,
        None,
    )
    .unwrap();
    let wrong = PqPartitionData::from_entry(PartitionEntry::<S, ProductQuantizer>::new(
        fresh.index.clone_for_query().unwrap(),
        wrong,
    ))
    .unwrap();
    let key = PqPartitionKey::<S>::new(partition_id);
    ivf.index_cache.insert_with_key(&key, Arc::new(wrong)).await;
}

async fn assert_cache_contract<S: IvfSubIndex + 'static>(dataset: &Dataset, uuid: &Uuid) {
    let index = dataset
        .open_vector_index("vector", uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let ivf = index
        .as_any()
        .downcast_ref::<super::super::IVFIndex<S, ProductQuantizer>>()
        .unwrap();
    let key = PqPartitionKey::<S>::new(0);
    let uncached = ivf
        .load_partition(0, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(ivf.index_cache.get_with_key(&key).await.is_none());
    let first = ivf
        .load_partition(0, true, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(first.storage, uncached.storage);
    assert!(first.storage.metadata().codebook.is_some());
    assert!(!first.cache_whole_partition);
    let cached = ivf.index_cache.get_with_key(&key).await.unwrap();
    let codec = lance_core::cache::CacheCodec::from_impl::<PqPartitionData<S>>();
    let mut encoded = Vec::new();
    codec
        .serialize(
            &(cached.clone() as lance_core::cache::CacheEntry),
            &mut encoded,
        )
        .unwrap();
    let owner: Arc<[u8]> = encoded.into();
    let weak_owner = Arc::downgrade(&owner);
    let bytes = bytes::Bytes::from_owner(owner);
    let decoded = codec
        .deserialize(&bytes)
        .hit()
        .unwrap()
        .downcast::<PqPartitionData<S>>()
        .unwrap();
    drop(bytes);
    assert!(
        weak_owner.upgrade().is_none(),
        "decoded graph and codes must not retain the entire wire entry"
    );
    let decoded = ivf.attach_pq_partition(&decoded).unwrap();
    assert_eq!(decoded.storage, first.storage);
    assert_eq!(
        decoded.index.to_batch().unwrap(),
        first.index.to_batch().unwrap()
    );
    drop(decoded);
    let second = ivf
        .load_partition(0, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(second.storage, first.storage);
    assert!(Arc::ptr_eq(
        &cached,
        &ivf.index_cache.get_with_key(&key).await.unwrap()
    ));
    assert!(
        ivf.index_cache
            .get_with_key(&IVFPartitionKey::<S, ProductQuantizer>::new(0))
            .await
            .is_none()
    );
    let rows = super::super::IVFIndex::<S, ProductQuantizer>::cache_partition_rows(
        &ivf.index_cache,
        0,
        &first,
    )
    .await
    .unwrap();
    assert_eq!(rows.len().unwrap() as usize, first.storage.len());
    assert!(
        ivf.index_cache
            .get_with_key(&IVFPartitionKey::<S, ProductQuantizer>::new(0))
            .await
            .is_none()
    );
    ivf.prewarm().await.unwrap();
    ivf.verify_prewarm_residency().await.unwrap();
    let Quantizer::Product(pq) = ivf.storage.retained_quantizer().unwrap() else {
        unreachable!()
    };
    let old_codebook = Arc::downgrade(pq.codebook.values());
    drop(first);
    drop(second);
    drop(uncached);
    dataset.index_cache.clear().await;
    ivf.index_cache.insert_with_key(&key, cached.clone()).await;
    drop(index);
    assert!(
        old_codebook.upgrade().is_none(),
        "surviving data entries must not keep the evicted state's codebook alive"
    );
    let reopened = dataset
        .open_vector_index("vector", uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let ivf = reopened
        .as_any()
        .downcast_ref::<super::super::IVFIndex<S, ProductQuantizer>>()
        .unwrap();
    assert!(Arc::ptr_eq(
        &cached,
        &ivf.index_cache.get_with_key(&key).await.unwrap()
    ));
    let attached = ivf
        .load_partition(0, true, &NoOpMetricsCollector)
        .await
        .unwrap();
    let fresh = ivf.load_partition_entry(0, None).await.unwrap();
    assert_eq!(attached.storage, fresh.storage);
    assert_eq!(attached.size_bytes(), attached.as_ref().deep_size_of());
    assert!(
        attached
            .storage
            .metadata()
            .extra_metadata()
            .unwrap()
            .is_some()
    );
    seed_incompatible_pq_cache_entry(ivf, 0, &fresh).await;
    let budget = Arc::new(lance_io::read_budget::ReadMemoryBudget::new(1 << 20));
    let metrics = BudgetedMetrics(budget.reader(lance_io::read_budget::QueryId::unique()));
    let repaired = ivf.load_partition(0, true, &metrics).await.unwrap();
    assert_eq!(repaired.storage, fresh.storage);
    assert!(
        budget.stats().peak_reserved_bytes > 0,
        "repairing a RAM hit must reserve its source load"
    );
    assert_eq!(
        budget.reserved_bytes(),
        0,
        "the repaired resident entry is cache-accounted"
    );
    let again = ivf
        .load_partition(0, true, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(again.storage, fresh.storage);
}

#[rstest]
#[case::l2(DistanceType::L2)]
#[case::dot(DistanceType::Dot)]
#[case::cosine(DistanceType::Cosine)]
#[tokio::test]
async fn pq_cache_reopen_and_state_eviction(
    #[case] distance: DistanceType,
    #[values(4, 8)] bits: usize,
    #[values(false, true)] hnsw: bool,
) {
    let (_dir, dataset, uuid) = make_pq_index(bits, distance, hnsw).await;
    if hnsw {
        assert_cache_contract::<HNSW>(&dataset, &uuid).await;
    } else {
        assert_cache_contract::<FlatIndex>(&dataset, &uuid).await;
    }
}

#[rstest]
#[case::pq4_dot(4, DistanceType::Dot)]
#[case::pq8_l2(8, DistanceType::L2)]
#[tokio::test]
async fn pq_cache_serializing_restart(
    #[case] bits: usize,
    #[case] distance: DistanceType,
    #[values(false, true)] hnsw: bool,
) {
    use crate::utils::test::serializing_cache::SerializingCacheBackend;
    let (dir, dataset, uuid) = make_pq_index(bits, distance, hnsw).await;
    drop(dataset);
    let backend = Arc::new(SerializingCacheBackend::new());
    let open = |backend: Arc<SerializingCacheBackend>| {
        let uri = dir.as_str().to_owned();
        async move {
            let session = Arc::new(Session::with_index_cache_backend(
                backend,
                128 << 20,
                Arc::new(lance_io::storage::StorageRegistry::default()),
            ));
            crate::DatasetBuilder::from_uri(&uri)
                .with_session(session)
                .load()
                .await
                .unwrap()
        }
    };
    let dataset = open(backend.clone()).await;
    dataset.prewarm_index("pq_cache_idx").await.unwrap();
    let inserts = backend
        .serialized_insert_count(<PqPartitionData<FlatIndex> as CacheCodecImpl>::TYPE_ID)
        .await;
    assert_eq!(inserts, LIGHTWEIGHT_PQ_PARTITIONS);
    drop(dataset);
    let backend = Arc::new(backend.restart());
    let dataset = open(backend.clone()).await;
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    if hnsw {
        let ivf = index
            .as_any()
            .downcast_ref::<super::super::IVFIndex<HNSW, ProductQuantizer>>()
            .unwrap();
        for part in 0..LIGHTWEIGHT_PQ_PARTITIONS {
            let cached = ivf
                .load_partition(part, true, &NoOpMetricsCollector)
                .await
                .unwrap();
            let fresh = ivf.load_partition_entry(part, None).await.unwrap();
            assert_eq!(cached.storage, fresh.storage);
            let cached_graph = cached.index.to_batch().unwrap();
            let fresh_graph = fresh.index.to_batch().unwrap();
            assert_eq!(cached_graph.columns(), fresh_graph.columns());
            assert_eq!(
                cached_graph.schema().metadata().get("lance:hnsw"),
                fresh_graph.schema().metadata().get("lance:hnsw")
            );
        }
    } else {
        let ivf = index.as_any().downcast_ref::<IvfPq>().unwrap();
        for part in 0..LIGHTWEIGHT_PQ_PARTITIONS {
            let cached = ivf
                .load_partition(part, true, &NoOpMetricsCollector)
                .await
                .unwrap();
            let fresh = ivf.load_partition_entry(part, None).await.unwrap();
            assert_eq!(cached.storage, fresh.storage);
        }
    }
    assert_eq!(
        backend
            .serialized_insert_count(<PqPartitionData<FlatIndex> as CacheCodecImpl>::TYPE_ID)
            .await,
        inserts
    );
}

#[rstest]
#[case::uncached(false, false)]
#[case::resident(true, false)]
#[case::serialized(true, true)]
#[tokio::test]
async fn pq_cache_respects_read_budget(
    #[case] cached: bool,
    #[case] serialized: bool,
    #[values(false, true)] write_cache: bool,
    #[values(false, true)] hnsw: bool,
) {
    use crate::utils::test::serializing_cache::SerializingCacheBackend;
    use lance_core::cache::{CacheBackend, QuickCacheBackend};
    use lance_io::read_budget::{QueryId, ReadMemoryBudget};

    let (dir, dataset, uuid) = make_pq_index(8, DistanceType::L2, hnsw).await;
    drop(dataset);
    let backend: Arc<dyn CacheBackend> = if serialized {
        Arc::new(SerializingCacheBackend::new())
    } else {
        Arc::new(QuickCacheBackend::with_capacity(if cached {
            16 << 20
        } else {
            1
        }))
    };
    let session = Arc::new(Session::with_index_cache_backend(
        backend,
        128 << 20,
        Arc::new(lance_io::storage::StorageRegistry::default()),
    ));
    let dataset = crate::DatasetBuilder::from_uri(dir.as_str())
        .with_session(session)
        .load()
        .await
        .unwrap();
    if cached {
        dataset.prewarm_index("pq_cache_idx").await.unwrap();
    }
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let budget = Arc::new(ReadMemoryBudget::new(1 << 20));
    let metrics = BudgetedMetrics(budget.reader(QueryId::unique()));
    let expected_rows = if hnsw {
        let ivf = index
            .as_any()
            .downcast_ref::<super::super::IVFIndex<HNSW, ProductQuantizer>>()
            .unwrap();
        ivf.storage.partition_size(0)
    } else {
        let ivf = index.as_any().downcast_ref::<IvfPq>().unwrap();
        ivf.storage.partition_size(0)
    };
    let (rows, holder) = crate::index::vector::ivf::search_memory::with_partition_holder(async {
        if hnsw {
            let ivf = index
                .as_any()
                .downcast_ref::<super::super::IVFIndex<HNSW, ProductQuantizer>>()
                .unwrap();
            ivf.load_partition(0, write_cache, &metrics)
                .await
                .unwrap()
                .storage
                .len()
        } else {
            let ivf = index.as_any().downcast_ref::<IvfPq>().unwrap();
            ivf.load_partition(0, write_cache, &metrics)
                .await
                .unwrap()
                .storage
                .len()
        }
    })
    .await;
    assert_eq!(rows, expected_rows);
    if cached && !serialized {
        assert_eq!(
            budget.stats().peak_reserved_bytes,
            0,
            "RAM hits should not reserve read memory"
        );
        assert_eq!(budget.reserved_bytes(), 0);
    } else {
        assert!(
            budget.stats().peak_reserved_bytes > 0,
            "source and serialized loads must reserve before reading"
        );
        assert!(
            budget.reserved_bytes() > 0,
            "nonresident decoded data must stay charged until scoring finishes"
        );
    }
    drop(holder);
    assert_eq!(budget.reserved_bytes(), 0);
}

#[rstest]
#[tokio::test]
async fn gate_pq_resident_partitions_admit_together(#[values(false, true)] hnsw: bool) {
    use std::sync::Arc;

    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    use crate::index::vector::ivf::search_memory::{PartitionSearchMemory, SegmentSearchMemory};

    let (_dir, dataset, uuid) = make_pq_index(8, DistanceType::L2, hnsw).await;
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let cold = index
        .ivf_partition_load_bytes(0)
        .await
        .unwrap()
        .expect("PQ partitions report their load size");
    assert!(cold > 0);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * cold as usize));
    let search = PartitionSearchMemory::for_pool(&pool).unwrap();
    let segment = SegmentSearchMemory::new(search.clone(), &index);
    let first = segment
        .try_reserve(0)
        .await
        .unwrap()
        .expect("cold partition fits");
    assert_eq!(pool.reserved(), cold as usize);

    if hnsw {
        let ivf = index
            .as_any()
            .downcast_ref::<super::super::IVFIndex<HNSW, ProductQuantizer>>()
            .unwrap();
        ivf.load_partition(0, true, &NoOpMetricsCollector)
            .await
            .unwrap();
    } else {
        let ivf = index.as_any().downcast_ref::<IvfPq>().unwrap();
        ivf.load_partition(0, true, &NoOpMetricsCollector)
            .await
            .unwrap();
    }
    drop(first);
    assert_eq!(
        index.ivf_partition_load_bytes(0).await.unwrap(),
        Some(0),
        "a warm PQ partition brings no new memory into the search"
    );
    let first = segment
        .try_reserve(0)
        .await
        .unwrap()
        .expect("warm partition admitted");
    let second = segment
        .try_reserve(0)
        .await
        .unwrap()
        .expect("warm partition must not serialize probes behind the first");
    assert_eq!(pool.reserved(), 0);
    drop((first, second));
}

#[tokio::test]
async fn pq_resident_incompatible_width_rebuild_charges_and_fails_closed() {
    use std::sync::Arc;

    use datafusion::execution::memory_pool::{FairSpillPool, MemoryConsumer, MemoryPool};

    use crate::index::vector::ivf::search_memory::{
        PartitionSearchMemory, SegmentSearchMemory, with_partition_memory,
    };

    let (_dir, dataset, uuid) = make_pq_index(8, DistanceType::L2, false).await;
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let ivf = index.as_any().downcast_ref::<IvfPq>().unwrap();
    let fresh = ivf
        .load_partition(0, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    seed_incompatible_pq_cache_entry(ivf, 0, &fresh).await;

    // Resident incompatible entry looks warm (0-byte admission) with read_budget = None.
    let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(64 * 1024 * 1024));
    let search = PartitionSearchMemory::for_pool(&pool).unwrap();
    let segment = SegmentSearchMemory::new(search.clone(), &index);
    assert_eq!(index.ivf_partition_load_bytes(0).await.unwrap(), Some(0));

    // When saturated up to safe_limit (56 MiB on 64 MiB pool), rebuild must fail closed.
    let other = MemoryConsumer::new("TopK[0]").register(&pool);
    other.try_grow(56 * 1024 * 1024).unwrap();
    let warm_res = segment.reserve(0).await.unwrap();
    let err = with_partition_memory(
        Some(warm_res),
        ivf.load_partition(0, true, &NoOpMetricsCollector),
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("non-IVF operator guard")
            || err.to_string().contains("ResourcesExhausted"),
        "unexpected error: {err}"
    );
    drop(other);

    // With room available, rebuild charges the backing pool and repairs the cache entry.
    let warm_res = segment.reserve(0).await.unwrap();
    assert_eq!(pool.reserved(), 0);
    let repaired = with_partition_memory(
        Some(warm_res.clone()),
        ivf.load_partition(0, true, &NoOpMetricsCollector),
    )
    .await
    .unwrap();
    assert_eq!(repaired.storage, fresh.storage);
    assert!(
        pool.reserved() > 0,
        "incompatible-width RAM hit rebuild must charge the backing pool through scoring"
    );
    drop(warm_res);
    assert_eq!(pool.reserved(), 0);
}
