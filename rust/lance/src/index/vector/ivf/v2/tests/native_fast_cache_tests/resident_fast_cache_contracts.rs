// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::path::PathBuf;
use std::sync::Mutex;

use arrow::datatypes::{Float32Type, UInt64Type};
use arrow_array::{ArrayRef, FixedSizeListArray, RecordBatchIterator};
use bytes::Bytes;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::ROW_ID;
use lance_core::cache::{
    CacheBackend, CacheCodec, CacheEntry, CacheLoader, CacheTier, InternalCacheKey,
};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_index::IndexType;
use lance_index::vector::bq::RQBuildParams;
use lance_index::vector::bq::planes::EntryColumns;
use lance_index::vector::bq::transform::ADD_FACTORS_COLUMN;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::storage::{ResidentAttach, resident_store_is_live};
use lance_linalg::distance::DistanceType;

use super::super::super::aux_file_key;
use super::*;
use crate::index::vector::VectorIndexParams;

const RESIDENT_CACHE_BYTES: usize = 1 << 20;

#[derive(Debug, Eq, PartialEq)]
enum ExAccess {
    Lookup(CacheTier),
    Fetch,
    Decode,
}

tokio::task_local! {
    static EX_ACCESSES: Mutex<Vec<(InternalCacheKey, ExAccess)>>;
}

fn record_access(key: &InternalCacheKey, access: ExAccess) {
    let _ = EX_ACCESSES.try_with(|accesses| accesses.lock().unwrap().push((*key, access)));
}

#[derive(Debug)]
struct SeededEx {
    key: InternalCacheKey,
    memory: Option<CacheEntry>,
}

/// Exercise real plane serialization and restoration for one physical key.
/// All other entries, including its sign dependency, use the ordinary RAM cache.
#[derive(Debug)]
struct SeededExBackend {
    memory: QuickCacheBackend,
    ex: Mutex<Option<SeededEx>>,
    disk_path: Option<PathBuf>,
}

impl SeededExBackend {
    fn new(disk_path: Option<PathBuf>) -> Self {
        Self {
            memory: QuickCacheBackend::with_shard_policy(
                RESIDENT_CACHE_BYTES,
                QuickCacheShardPolicy::Single,
            ),
            ex: Mutex::new(None),
            disk_path,
        }
    }

    fn seeded_tier(&self, key: &InternalCacheKey) -> Option<CacheTier> {
        let ex = self.ex.lock().unwrap();
        let entry = ex.as_ref().filter(|entry| &entry.key == key)?;
        Some(if entry.memory.is_some() {
            CacheTier::Resident
        } else if self.disk_path.is_some() {
            CacheTier::Local
        } else {
            CacheTier::Absent
        })
    }
}

#[async_trait]
impl CacheBackend for SeededExBackend {
    async fn get(&self, key: &InternalCacheKey, codec: Option<CacheCodec>) -> Option<CacheEntry> {
        if !codec.is_some_and(|codec| codec.plane_tag() == Some(1)) {
            return self.memory.get(key, codec).await;
        }
        match self.seeded_tier(key).unwrap_or(CacheTier::Absent) {
            tier @ CacheTier::Resident => {
                record_access(key, ExAccess::Lookup(tier));
                self.ex.lock().unwrap().as_ref()?.memory.clone()
            }
            tier @ CacheTier::Local => {
                record_access(key, ExAccess::Lookup(tier));
                let bytes = tokio::fs::read(self.disk_path.as_ref()?).await.unwrap();
                record_access(key, ExAccess::Fetch);
                let decoded = codec?.deserialize(&Bytes::from(bytes)).hit().unwrap();
                record_access(key, ExAccess::Decode);
                Some(decoded)
            }
            tier @ CacheTier::Absent => {
                record_access(key, ExAccess::Lookup(tier));
                None
            }
        }
    }

    async fn get_resident(&self, key: &InternalCacheKey) -> Option<CacheEntry> {
        if let Some(tier) = self.seeded_tier(key) {
            record_access(
                key,
                ExAccess::Lookup(if tier == CacheTier::Resident {
                    tier
                } else {
                    CacheTier::Absent
                }),
            );
            return self.ex.lock().unwrap().as_ref()?.memory.clone();
        }
        self.memory.get_resident(key).await
    }

    async fn peek_resident(&self, key: &InternalCacheKey) -> bool {
        self.peek_tier(key).await == CacheTier::Resident
    }

    async fn peek_tier(&self, key: &InternalCacheKey) -> CacheTier {
        if let Some(tier) = self.seeded_tier(key) {
            return tier;
        }
        self.memory.peek_tier(key).await
    }

    fn supports_non_promoting_reads(&self) -> bool {
        true
    }

    async fn get_without_promotion(
        &self,
        key: &InternalCacheKey,
        codec: Option<CacheCodec>,
    ) -> Option<CacheEntry> {
        self.get(key, codec).await
    }

    async fn get_rows(
        &self,
        key: &InternalCacheKey,
        _rows: &[u32],
        _codec: Option<CacheCodec>,
    ) -> Option<CacheEntry> {
        if self.seeded_tier(key).is_some() {
            record_access(key, ExAccess::Lookup(CacheTier::Absent));
        }
        None
    }

    async fn insert(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size_bytes: usize,
        codec: Option<CacheCodec>,
    ) {
        let Some(codec) = codec.filter(|codec| codec.plane_tag() == Some(1)) else {
            self.memory.insert(key, entry, size_bytes, codec).await;
            return;
        };
        if let Some(path) = &self.disk_path {
            let mut bytes = Vec::new();
            codec.serialize(&entry, &mut bytes).unwrap();
            tokio::fs::write(path, bytes).await.unwrap();
        }
        let mut ex = self.ex.lock().unwrap();
        assert!(ex.as_ref().is_none_or(|previous| &previous.key == key));
        *ex = Some(SeededEx {
            key: *key,
            memory: Some(entry),
        });
    }

    async fn get_or_insert<'a>(
        &self,
        key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        codec: Option<CacheCodec>,
    ) -> Result<(CacheEntry, bool)> {
        if !codec.is_some_and(|codec| codec.plane_tag() == Some(1)) {
            return self.memory.get_or_insert(key, loader, codec).await;
        }
        if let Some(entry) = self.get(key, codec).await {
            return Ok((entry, true));
        }
        let (entry, size_bytes) = loader.await?;
        self.insert(key, entry.clone(), size_bytes, codec).await;
        Ok((entry, false))
    }

    fn capacity_bytes(&self) -> Option<usize> {
        self.memory.capacity_bytes()
    }

    async fn clear(&self) {
        self.ex.lock().unwrap().take();
        self.memory.clear().await;
    }

    async fn num_entries(&self) -> usize {
        self.memory.num_entries().await + usize::from(self.ex.lock().unwrap().is_some())
    }

    async fn size_bytes(&self) -> usize {
        let plane_bytes = self
            .ex
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|ex| {
                ex.memory
                    .as_ref()?
                    .downcast_ref::<lance_index::vector::bq::planes::PlaneBatch>()
            })
            .map_or(0, DeepSizeOf::deep_size_of);
        self.memory.size_bytes().await + plane_bytes
    }
}

/// `on`: the fixtures' files colocate each partition's pages, where `auto`
/// keeps the small columns in the file.
fn resident_session(backend: Arc<dyn CacheBackend>) -> Session {
    Session::with_index_cache_backend(backend, 4 << 20, Arc::default())
        .with_index_resident_columns(ResidentColumnsSetting::On)
        .with_rabit_scan_factory(Arc::new(DeclineScan::new(RabitCacheLayout::Planes)))
}

#[rstest]
#[case::memory(CacheTier::Resident)]
#[case::persistent(CacheTier::Local)]
#[tokio::test]
async fn resident_fast_skips_plane_one_body_and_forced_whole_hits_seeded_tier(
    #[case] tier: CacheTier,
) {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    drop(dataset);
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, 1);
    query.approx_mode = ApproxMode::Fast;
    let mut outcomes = Vec::new();
    for force_whole in [true, false] {
        let disk = TempStrDir::default();
        let backend = Arc::new(SeededExBackend::new(
            (tier == CacheTier::Local).then(|| PathBuf::from(disk.as_str()).join("plane-1")),
        ));
        let (dataset, index) = open(dir.as_str(), uuid, resident_session(backend.clone())).await;
        let native = rabit_index(&index);
        assert_eq!(native.entry_columns(), EntryColumns::Codes);
        assert_eq!(native.resident_attach(), ResidentAttach::Share);
        let (parts, distances) = index.find_partitions(&query).unwrap();
        let partition = parts.value(0) as usize;
        let probes = Probes {
            partitions: Arc::new(parts),
            distances: Arc::new(distances),
        };
        for plane in [0, 1] {
            native
                .storage
                .load_plane_entry(partition, plane, &native.raw_cache, None)
                .await
                .unwrap();
        }
        let ex_key = native.storage.plane_key(partition, 1);
        assert!(native.raw_cache.peek_resident_with_key(&ex_key).await);
        let physical_key = backend.ex.lock().unwrap().as_ref().unwrap().key;
        if tier == CacheTier::Local {
            let entry = backend
                .ex
                .lock()
                .unwrap()
                .as_mut()
                .unwrap()
                .memory
                .take()
                .unwrap();
            let memory = Arc::downgrade(&entry);
            drop(entry);
            assert!(memory.upgrade().is_none());
            assert!(!native.raw_cache.peek_resident_with_key(&ex_key).await);
        }
        assert_eq!(native.raw_cache.peek_tier_with_key(&ex_key).await, tier);
        let sign_key = native.storage.plane_key(partition, 0);
        assert!(native.raw_cache.peek_resident_with_key(&sign_key).await);
        let trace = Arc::new(SearchTrace {
            force_whole,
            ..Default::default()
        });
        let store = &dataset.table_state.object_store;
        store.io_stats_incremental();
        let (result, accesses) = EX_ACCESSES
            .scope(Mutex::default(), async {
                let result = trace
                    .scope(probes.single_result(&index, &query, Arc::new(NoFilter), None))
                    .await;
                let accesses =
                    EX_ACCESSES.with(|accesses| std::mem::take(&mut *accesses.lock().unwrap()));
                (result, accesses)
            })
            .await;
        assert_eq!(result.num_rows(), query.k);
        assert_eq!(store.io_stats_incremental().read_bytes, 0);
        let mut expected_accesses = Vec::new();
        if force_whole {
            expected_accesses.push(ExAccess::Lookup(tier));
            if tier == CacheTier::Local {
                expected_accesses.extend([ExAccess::Fetch, ExAccess::Decode]);
            }
        }
        assert_eq!(
            accesses,
            expected_accesses
                .into_iter()
                .map(|access| (physical_key, access))
                .collect::<Vec<_>>()
        );
        let probe = trace.prepared.lock().unwrap()[0];
        assert_eq!(probe.pinned_bytes == probe.scheduling_bytes, force_whole);
        outcomes.push((result_bits(&result), probe.scheduling_bytes));
    }
    assert_eq!(outcomes[0], outcomes[1]);
}

/// Put a single row in one partition so its resident factor is a genuine
/// one-row Share view, backed by the same allocation as the other partition.
async fn one_row_partition_fixture(uri: &str) -> (Dataset, RecordBatch) {
    let values = Float32Array::from_iter_values((0..64).flat_map(|row| {
        (0..32).map(move |column| {
            if row == 0 {
                32.0
            } else {
                ((row * 17 + column * 19) % 101) as f32 / 100.0
            }
        })
    }));
    let vectors = FixedSizeListArray::try_new_from_values(values, 32).unwrap();
    let batch =
        RecordBatch::try_from_iter([("vector", Arc::new(vectors.clone()) as ArrayRef)]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(reader, uri, None).await.unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::try_with_centroids(2, Arc::new(vectors.slice(0, 2))).unwrap(),
        RQBuildParams::new(7),
    );
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    (dataset, batch)
}

#[tokio::test]
async fn resident_fast_views_survive_cache_eviction_and_controlled_drop() {
    let dir = TempStrDir::default();
    let (source, batch) = one_row_partition_fixture(dir.as_str()).await;
    let metadata = source.load_indices().await.unwrap();
    let uuid = metadata[0].uuid;
    drop(source);
    let (dataset, index) = open(
        dir.as_str(),
        uuid,
        resident_session(Arc::new(QuickCacheBackend::with_shard_policy(
            RESIDENT_CACHE_BYTES,
            QuickCacheShardPolicy::Single,
        ))),
    )
    .await;
    let native = rabit_index(&index);
    assert_eq!(native.entry_columns(), EntryColumns::Codes);
    assert_eq!(native.resident_attach(), ResidentAttach::Share);
    let file = aux_file_key(
        &dataset.table_state.object_store,
        &dataset.indice_files_dir(&metadata[0]).unwrap(),
        &uuid,
    );
    assert!(resident_store_is_live(&file));
    let live_views = native.storage.resident_columns().store_views().unwrap();
    assert_eq!(live_views.live(), 0);
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 4, 2);
    query.approx_mode = ApproxMode::Fast;
    let (parts, distances) = index.find_partitions(&query).unwrap();
    let [first, second] = [parts.value(0) as usize, parts.value(1) as usize];
    let mut held = Vec::new();
    for (partition, rows) in [(first, 1), (second, 63)] {
        let expected = native
            .storage
            .read_plane_entry_with(partition, 0, EntryColumns::All, None)
            .await
            .unwrap();
        let plane = native
            .storage
            .load_plane(partition, 0, &native.raw_cache, None)
            .await
            .unwrap();
        let column = plane[ADD_FACTORS_COLUMN].as_primitive::<Float32Type>();
        assert_eq!(column.len(), rows);
        assert_eq!(column.values().inner().capacity(), rows * size_of::<f32>());
        let address = column.values().as_ptr() as usize;
        let offset = native.storage.ivf().row_range(partition).start * size_of::<f32>();
        let backing_address = address.checked_sub(offset).unwrap();
        let expected_bits: Vec<_> = expected[ADD_FACTORS_COLUMN]
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .map(|value| value.to_bits())
            .collect();
        let column = plane[ADD_FACTORS_COLUMN].clone();
        assert_eq!(
            column.deep_size_of_children(&mut Context::new()),
            size_of::<Float32Array>() + rows * size_of::<f32>()
        );
        held.push((column, expected_bits, address, backing_address));
    }
    assert_eq!(live_views.live(), 2);
    assert_ne!(held[0].2, held[1].2);
    assert_eq!(held[0].3, held[1].3);

    let probes = Probes {
        partitions: Arc::new(parts),
        distances: Arc::new(distances),
    };
    let gate = Arc::new(Semaphore::new(0));
    let trace = Arc::new(SearchTrace {
        prepare_gate: Some((second, gate.clone())),
        ..Default::default()
    });
    let control = Arc::new(CountBatches::default());
    let metrics = Arc::new(NoOpMetricsCollector);
    let search_tasks = Arc::downgrade(&metrics);
    let mut stream = trace
        .scope(probes.search(
            &index,
            &query,
            Arc::new(NoFilter),
            Some(control.clone()),
            metrics,
        ))
        .await;
    let first_batch = timeout(DEADLINE, stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(
        first_batch[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .as_ref(),
        &[0]
    );
    assert_eq!(control.0.load(Ordering::Relaxed), 1);

    dataset.session.set_index_cache_capacity(0).unwrap();
    let sign_key = native.storage.plane_key(first, 0);
    assert!(!native.raw_cache.peek_resident_with_key(&sign_key).await);
    drop((dataset, index));
    drop(stream);
    gate.close();
    timeout(DEADLINE, async {
        while search_tasks.strong_count() != 0
            || Arc::strong_count(&control) != 1
            || trace.pins.current.load(Ordering::Relaxed) != 0
            || resident_store_is_live(&file)
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("stream drop must release every store owner except the held views");

    assert_eq!(live_views.live(), 2);
    for (column, expected_bits, address, _) in &held {
        let values = column.as_primitive::<Float32Type>().values();
        assert_eq!(values.as_ptr() as usize, *address);
        assert!(
            values
                .iter()
                .map(|value| value.to_bits())
                .eq(expected_bits.iter().copied())
        );
    }
    let last = held.pop().unwrap();
    drop(held);
    assert_eq!(live_views.live(), 1);
    assert_eq!(
        last.0.as_primitive::<Float32Type>().values().as_ptr() as usize,
        last.2
    );
    drop(last);
    assert_eq!(live_views.live(), 0);
}
