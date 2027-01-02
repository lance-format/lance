// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Read budget fixtures for index loader tests.

use std::sync::Arc;

use lance_core::Result;
use lance_core::cache::{
    CacheBackend, CacheCodec, CacheEntry, CacheLoader, CacheOperationContext, CacheTier,
    InternalCacheKey, LanceCache, MokaCacheBackend,
};
use lance_io::read_budget::{BudgetReader, QueryId, ReadMemoryBudget};
use tokio::sync::Semaphore;

use crate::metrics::MetricsCollector;

/// Searches under a read budget.
pub struct Budgeted(pub BudgetReader);

impl MetricsCollector for Budgeted {
    fn record_parts_loaded(&self, _num_parts: usize) {}
    fn record_index_loads(&self, _num_indexes: usize) {}
    fn record_comparisons(&self, _num_comparisons: usize) {}
    fn read_budget(&self) -> Option<BudgetReader> {
        Some(self.0.sibling())
    }
}

/// A fresh budget, so its peak is the charge of the loads made under it.
pub fn budgeted() -> (Arc<ReadMemoryBudget>, Budgeted) {
    let budget = Arc::new(ReadMemoryBudget::new(64 << 20));
    let metrics = Budgeted(budget.reader(QueryId::unique()));
    (budget, metrics)
}

/// Hold cold bitmap point loads before polling their source reader.
#[derive(Debug)]
pub struct PausedBitmapLoads {
    pub started: Semaphore,
    pub resume: Semaphore,
    entries: Option<MokaCacheBackend>,
}

impl PausedBitmapLoads {
    pub fn new() -> Self {
        Self {
            started: Semaphore::new(0),
            resume: Semaphore::new(0),
            entries: None,
        }
    }

    /// A pausing cache that can also seed a mixed set of hits and misses.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Some(MokaCacheBackend::with_capacity(capacity)),
            ..Self::new()
        }
    }
}

#[async_trait::async_trait]
impl CacheBackend for PausedBitmapLoads {
    async fn get(&self, key: &InternalCacheKey, codec: Option<CacheCodec>) -> Option<CacheEntry> {
        self.entries.as_ref()?.get(key, codec).await
    }

    async fn insert(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size: usize,
        codec: Option<CacheCodec>,
    ) {
        if let Some(entries) = &self.entries {
            entries.insert(key, entry, size, codec).await;
        }
    }

    async fn get_or_insert<'a>(
        &self,
        key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        codec: Option<CacheCodec>,
    ) -> Result<(CacheEntry, bool)> {
        match &self.entries {
            Some(entries) => entries.get_or_insert(key, loader, codec).await,
            None => loader.await.map(|(entry, _)| (entry, false)),
        }
    }

    async fn load_with_context<'a>(
        &self,
        _: &InternalCacheKey,
        loader: CacheLoader<'a>,
        context: CacheOperationContext,
    ) -> Result<(CacheEntry, usize)> {
        if context.type_name() == Some("Bitmap") {
            self.started.add_permits(1);
            self.resume.acquire().await.unwrap().forget();
        }
        loader.await
    }

    async fn clear(&self) {
        if let Some(entries) = &self.entries {
            entries.clear().await;
        }
    }

    async fn num_entries(&self) -> usize {
        match &self.entries {
            Some(entries) => entries.num_entries().await,
            None => 0,
        }
    }

    async fn size_bytes(&self) -> usize {
        match &self.entries {
            Some(entries) => entries.size_bytes().await,
            None => 0,
        }
    }
}

/// Asserts, while the loaded value is held, that it keeps its load's whole
/// charge, or none when the cache keeps it in RAM.
pub fn assert_charge_while_held(budget: &ReadMemoryBudget, kept_in_ram: bool) {
    let load = budget.stats().peak_reserved_bytes;
    assert!(load > 0, "the load reserved nothing");
    let held = if kept_in_ram { 0 } else { load };
    assert_eq!(budget.reserved_bytes(), held, "kept in RAM: {kept_in_ram}");
}

/// The two index caches a loaded value can meet: one that keeps it in RAM,
/// and one that keeps it below RAM, as a persistent tier does.
pub fn ram_and_below_ram_caches() -> [(LanceCache, bool); 2] {
    [
        (LanceCache::with_capacity(64 << 20), true),
        (
            LanceCache::with_backend(Arc::new(BelowRamCache(MokaCacheBackend::with_capacity(
                64 << 20,
            )))),
            false,
        ),
    ]
}

#[derive(Debug)]
struct BelowRamCache(MokaCacheBackend);

#[async_trait::async_trait]
impl CacheBackend for BelowRamCache {
    async fn peek_tier(&self, key: &InternalCacheKey) -> CacheTier {
        match self.0.peek_tier(key).await {
            CacheTier::Resident => CacheTier::Local,
            tier => tier,
        }
    }
    async fn get(&self, key: &InternalCacheKey, codec: Option<CacheCodec>) -> Option<CacheEntry> {
        self.0.get(key, codec).await
    }
    async fn insert(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size_bytes: usize,
        codec: Option<CacheCodec>,
    ) {
        self.0.insert(key, entry, size_bytes, codec).await
    }
    async fn get_or_insert<'a>(
        &self,
        key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        codec: Option<CacheCodec>,
    ) -> Result<(CacheEntry, bool)> {
        self.0.get_or_insert(key, loader, codec).await
    }
    async fn clear(&self) {
        self.0.clear().await
    }
    async fn num_entries(&self) -> usize {
        self.0.num_entries().await
    }
    async fn size_bytes(&self) -> usize {
        self.0.size_bytes().await
    }
}

/// Request-intercepting [`lance_io::storage::BackendWrapper`] that preserves
/// physical store identity for credential-rebind and cache-sharing tests.
#[derive(Debug, Default)]
pub struct RequestWrapper {
    pub policy: Arc<std::sync::Mutex<lance_io::utils::testing::ProxyBackendPolicy>>,
}

impl lance_io::storage::BackendWrapper for RequestWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn lance_io::storage::StorageBackend>,
    ) -> Arc<dyn lance_io::storage::StorageBackend> {
        Arc::new(lance_io::utils::testing::ProxyBackend::new(
            original,
            self.policy.clone(),
        ))
    }

    fn preserves_physical_store_identity(&self) -> bool {
        true
    }
}
