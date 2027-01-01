// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Immutable ledgers and store-bound mappings shared across dataset snapshots.

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use lance_core::Result;
use lance_core::cache::{CacheKey, CacheKeySchema, KeyBuilder, LanceCache, WeakLanceCache};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::utils::fragment_reuse::{MappingReader, OrderedCompactionMapping};
use lance_table::format::IndexMetadata;
use lance_table::system_index::frag_reuse::ledger::{FragReuseLedger, Mapping, Transition};
use lance_table::system_index::frag_reuse::row_map::{ROW_MAP_CACHE_CHUNK_BYTES, RowMapBlockCache};
use lance_table::system_index::frag_reuse::stable_partition::{
    MAPPING_FILE, StablePartitionMapping,
};
use uuid::Uuid;

use crate::Dataset;

struct LedgerKey {
    uuid: Uuid,
    version: i32,
    store: String,
    directory: String,
}

impl CacheKey for LedgerKey {
    type ValueType = FragReuseLedger;
    fn key(&self) -> Cow<'_, str> {
        format!(
            "{}:{}:{}:{}",
            self.uuid, self.version, self.store, self.directory
        )
        .into()
    }
    fn type_name() -> &'static str {
        "FragmentReuseLedger"
    }
    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.fri-ledger", 1)
    }
    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_fixed_bytes(self.uuid.as_bytes());
        builder.write_i32(self.version);
        builder.write_str(&self.store);
        builder.write_str(&self.directory);
    }
}

pub(super) async fn open_ledger(
    dataset: &Dataset,
    index: &IndexMetadata,
) -> Result<Arc<FragReuseLedger>> {
    let store = dataset.storage_for_index(index).await?;
    let key = LedgerKey {
        uuid: index.uuid,
        version: index.index_version,
        store: store.store_prefix.clone(),
        directory: dataset.indice_files_dir(index)?.to_string(),
    };
    dataset
        .index_cache
        .get_or_insert_with_key(key, || super::load_ledger(dataset, index))
        .await
}

#[derive(Clone)]
struct MappingKey {
    fingerprint: [u8; 32],
    directory: String,
    // In-memory only. The cached reader retains this Storage, preventing
    // pointer reuse while the entry exists. Store rotation gets a fresh reader.
    binding: u64,
}

impl CacheKey for MappingKey {
    type ValueType = CachedMapping;
    fn key(&self) -> Cow<'_, str> {
        format!(
            "{:x?}:{}:{}",
            self.fingerprint, self.binding, self.directory
        )
        .into()
    }
    fn type_name() -> &'static str {
        "FragmentReuseMappingReader"
    }
    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.fri-mapping-reader", 1)
    }
    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_fixed_bytes(&self.fingerprint);
        builder.write_u64(self.binding);
        builder.write_str(&self.directory);
    }
}

pub struct CachedMapping {
    reader: Reader,
    cache: Option<(WeakLanceCache, MappingKey)>,
    // Strongly retains the operation-local row-map chunk cache when opened
    // without foreground admission so `RowMapBlockCache`'s `WeakLanceCache`
    // stays alive for the lifetime of this mapping handle and drops cleanly
    // with it.
    _local_block_cache: Option<Arc<LanceCache>>,
    accounted_bytes: AtomicUsize,
}

enum Reader {
    InMemory(Arc<dyn MappingReader>),
    StablePartition(Arc<StablePartitionMapping>),
}

impl Reader {
    fn mapping(&self) -> &dyn MappingReader {
        match self {
            Self::InMemory(reader) => reader.as_ref(),
            Self::StablePartition(reader) => reader.as_ref(),
        }
    }
}

impl DeepSizeOf for Reader {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        match self {
            Self::InMemory(reader) => reader.deep_size_of_children(context),
            Self::StablePartition(reader) => reader.deep_size_of_children(context),
        }
    }
}

impl DeepSizeOf for CachedMapping {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.reader.deep_size_of_children(context)
            + self
                .cache
                .as_ref()
                .map_or(0, |(_, key)| key.directory.capacity())
    }
}

impl CachedMapping {
    pub async fn remap_row_ids(self: &Arc<Self>, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
        let result = self.reader.mapping().remap_row_ids(row_ids).await;
        self.refresh_weight().await;
        result
    }

    pub(super) async fn partition_source_positions(
        self: &Arc<Self>,
        destination: u32,
        offsets: &[u32],
    ) -> Result<Vec<u64>> {
        let Reader::StablePartition(reader) = &self.reader else {
            return Err(lance_core::Error::internal(
                "expected stable-partition row map",
            ));
        };
        let result = reader.source_positions(destination, offsets).await;
        self.refresh_weight().await;
        result
    }

    async fn refresh_weight(self: &Arc<Self>) {
        // TODO: Evaluate cache size accuracy versus latency impact.
        if matches!(self.reader, Reader::StablePartition(_)) {
            // Counts are loaded lazily. Refresh the cache's weight even when a
            // subsequent label read fails; invalid input alone does not grow it.
            let bytes = self.reader.mapping().deep_size_of();
            if bytes != self.accounted_bytes.swap(bytes, Ordering::Relaxed)
                && let Some((cache, key)) = &self.cache
            {
                cache.insert_with_key(key, self.clone()).await;
            }
        }
    }

    #[cfg(test)]
    pub fn uncached(reader: Arc<dyn MappingReader>) -> Arc<Self> {
        Arc::new(Self {
            reader: Reader::InMemory(reader),
            cache: None,
            _local_block_cache: None,
            accounted_bytes: AtomicUsize::new(0),
        })
    }
}

pub async fn open_mapping(
    dataset: &Dataset,
    transition: &Transition,
) -> Result<Arc<CachedMapping>> {
    open_mapping_with_admission(dataset, transition, true, None).await
}

pub(super) async fn open_mapping_with_admission(
    dataset: &Dataset,
    transition: &Transition,
    admit_to_cache: bool,
    local_block_cache: Option<Arc<LanceCache>>,
) -> Result<Arc<CachedMapping>> {
    let (key, store) = match transition.mapping() {
        Mapping::OrderedCompaction(_) => (
            MappingKey {
                fingerprint: *transition.fingerprint(),
                directory: String::new(),
                binding: 0,
            },
            None,
        ),
        Mapping::StablePartition(reference) => {
            let base = match reference.base_id {
                None => dataset.table_state.base.clone(),
                Some(id) => dataset
                    .manifest
                    .base_paths
                    .get(&id)
                    .ok_or_else(|| {
                        super::corrupt(format!(
                            "mapping {} references missing base {id}",
                            reference.map_id
                        ))
                    })?
                    .extract_path(dataset.session.store_registry())?,
            };
            let directory = base.join("_fri").join(reference.map_id.as_str());
            let store = dataset.storage(reference.base_id).await?;
            (
                MappingKey {
                    fingerprint: *transition.fingerprint(),
                    directory: directory.to_string(),
                    binding: Arc::as_ptr(&store) as usize as u64,
                },
                Some((store, directory)),
            )
        }
    };

    if !admit_to_cache {
        if let Mapping::OrderedCompaction(_) = transition.mapping()
            && let Some(cached) = dataset.index_cache.get_resident_with_key(&key).await
        {
            return Ok(cached);
        }
        let (reader, retained_block_cache) = match transition.mapping() {
            Mapping::OrderedCompaction(remap) => (
                Reader::InMemory(Arc::new(OrderedCompactionMapping::new(remap.clone()))),
                None,
            ),
            Mapping::StablePartition(reference) => {
                let (store, directory) = store.ok_or_else(|| {
                    lance_core::Error::internal("missing stable-partition store binding")
                })?;
                // Never reuse a foreground `StablePartition` `CachedMapping`
                // (whose `RowMapBlockCache` and `refresh_weight` target the
                // foreground `Session.index_cache` and `metadata_cache`).
                let metadata_cache = LanceCache::no_cache();
                let block_cache =
                    local_block_cache
                        .as_ref()
                        .and_then(|cache| match cache.capacity_bytes() {
                            Some(capacity) if capacity < ROW_MAP_CACHE_CHUNK_BYTES => None,
                            _ => Some(RowMapBlockCache::new(
                                WeakLanceCache::from(cache.as_ref()),
                                *transition.fingerprint(),
                            )),
                        });
                let retained = block_cache.is_some().then_some(local_block_cache).flatten();
                (
                    Reader::StablePartition(Arc::new(StablePartitionMapping::try_from_file(
                        store,
                        directory.join(MAPPING_FILE),
                        reference.map_size_bytes,
                        metadata_cache,
                        transition.sources().to_vec(),
                        transition.destinations().to_vec(),
                        block_cache,
                    )?)),
                    retained,
                )
            }
        };
        let accounted_bytes = AtomicUsize::new(reader.mapping().deep_size_of());
        return Ok(Arc::new(CachedMapping {
            reader,
            cache: None,
            _local_block_cache: retained_block_cache,
            accounted_bytes,
        }));
    }

    let cache = WeakLanceCache::from(&dataset.index_cache);
    dataset
        .index_cache
        .get_or_insert_with_key(key.clone(), || async move {
            let reader = match transition.mapping() {
                Mapping::OrderedCompaction(remap) => {
                    Reader::InMemory(Arc::new(OrderedCompactionMapping::new(remap.clone())))
                }
                Mapping::StablePartition(reference) => {
                    let (store, directory) = store.ok_or_else(|| {
                        lance_core::Error::internal("missing stable-partition store binding")
                    })?;
                    let metadata_cache = dataset
                        .table_state
                        .metadata_cache
                        .file_metadata_cache(&directory);
                    // Row-map label chunks live in the index cache (following the
                    // v0 placement choice: FRI file content is index-cached, not
                    // file-cached). Keyed by the transition fingerprint so the
                    // chunk entries are stable across queries and snapshots.
                    //
                    // A cache known to be smaller than one chunk can never
                    // retain a chunk entry: every request would read a whole
                    // chunk and discard it. Open the reader without a block
                    // cache then, so a request reads exactly the blocks it
                    // touches (a point lookup reads one block). When the
                    // capacity is unknown the chunk cache is used, and a
                    // request still pays at most one read per chunk because
                    // the reader holds the chunk it loaded across the blocks
                    // of one request.
                    let capacity = dataset.index_cache.capacity_bytes();
                    let block_cache = match capacity {
                        Some(capacity) if capacity < ROW_MAP_CACHE_CHUNK_BYTES => None,
                        _ => Some(RowMapBlockCache::new(
                            WeakLanceCache::from(&dataset.index_cache),
                            *transition.fingerprint(),
                        )),
                    };
                    Reader::StablePartition(Arc::new(StablePartitionMapping::try_from_file(
                        store,
                        directory.join(MAPPING_FILE),
                        reference.map_size_bytes,
                        metadata_cache,
                        transition.sources().to_vec(),
                        transition.destinations().to_vec(),
                        block_cache,
                    )?))
                }
            };
            let accounted_bytes = AtomicUsize::new(reader.mapping().deep_size_of());
            Ok(CachedMapping {
                reader,
                cache: Some((cache, key)),
                _local_block_cache: None,
                accounted_bytes,
            })
        })
        .await
}
