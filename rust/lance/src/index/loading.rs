// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Loading, opening, and caching software for Dataset index metadata.

// These helpers stay crate-visible so callers do not depend on private parameter types.
#![allow(clippy::redundant_pub_crate)]

use super::field_dependencies::input_field_ids;

use std::borrow::Cow;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
#[cfg(test)]
use std::ffi::OsString;
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::Instant;

use arrow_schema::{DataType, Field as ArrowField, Fields};
use datafusion::common::Column;
use datafusion::common::tree_node::TreeNode;
use datafusion::logical_expr::Expr;
use lance_core::cache::{CacheKey, CacheKeySchema, InternalCacheKey, KeyBuilder, LanceCache};
use lance_core::datatypes::{Field, Schema as LanceSchema};
use lance_core::utils::tracing::{
    IO_TYPE_OPEN_FRAG_REUSE, IO_TYPE_OPEN_MEM_WAL, IO_TYPE_OPEN_VECTOR, TRACE_IO_EVENTS,
};
use lance_derive::async_trait;
use lance_file::reader::{FOOTER_LEN, FileReader, FileReaderOptions};
use lance_file::versions::OpenedFileReader;
use lance_file::versions::v1::reader::FileReader as V1FileReader;
use lance_index::scalar::expression::{
    IndexInformationProvider, IndexedExpression, MultiQueryParser, ScalarIndexExpr,
    ScalarIndexPlanner, ScalarQueryParser, extract_nested_column_path,
};
use lance_index::scalar::label_list::{
    LABEL_LIST_NULLS_MIN_VERSION, LABEL_LIST_ROW_ADDR_DOMAIN_VERSION,
};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::registry::{QueryDomain, ScalarIndexPlugin};
use lance_index::scalar::{AnyQuery, ScalarIndex};
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::flat::index::{FlatBinQuantizer, FlatIndex, FlatQuantizer};
use lance_index::vector::hnsw::HNSW;
use lance_index::vector::pq::ProductQuantizer;
use lance_index::vector::quantizer::Quantization;
use lance_index::vector::sq::ScalarQuantizer;
use lance_index::vector::storage::{ResidentColumns, ResidentColumnsSetting};
use lance_index::vector::v3::subindex::IvfSubIndex;
use lance_index::{
    INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME, INDEX_METADATA_SCHEMA_KEY, Index,
    frag_reuse::{CompactFragReuseIndex, CompactFragReuseIndexHandle, FRAG_REUSE_INDEX_NAME},
    is_system_index,
    mem_wal::{MEM_WAL_INDEX_NAME, MemWalIndex},
    metrics::{MetricsCollector, NoOpMetricsCollector},
    pb::{self, index::Implementation},
    vector::VectorIndex,
};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::traits::Reader;
use lance_io::utils::{
    CachedFileSize, read_last_block, read_message, read_message_from_buf, read_metadata_offset,
    read_version,
};
use lance_table::format::{
    Fragment, IndexDetailsType, IndexMetadata, Manifest, SelfDescribingFileReader,
};
use roaring::RoaringBitmap;
use tracing::{info, instrument};
use uuid::Uuid;

use crate::dataset::index::LanceIndexStoreExt;
use crate::index::api::DatasetIndexExt;
use crate::index::frag_reuse::{self, load_frag_reuse_index_details, open_frag_reuse_index};
use crate::index::frag_reuse_with_stable_row_ids::warn_about_indices_hidden_by_frag_reuse;
use crate::index::mem_wal::open_mem_wal_index;
use crate::index::scalar::{self, IndexDetails, fetch_index_details, list_element};
use crate::index::scalar_logical::segment_intersects_scope;
use crate::index::segment::{
    index_has_supported_field_dependencies, index_is_usable, index_type_is_known,
    segment_has_vector_details, unsupported_index_version,
};
use crate::index::vector;
use crate::index::vector::open_timings::OpenReadTimings;
use crate::index::vector::{
    LogicalVectorIndex,
    ivf::v2::{IVFIndex, IvfOpenContext, IvfStateEntryBox, aux_file_key},
    utils::get_vector_type,
};
use crate::session::index_caches::{FragReuseIndexKey, write_index_identity};
use crate::{Dataset, Error, Result};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct OpenedVectorIndexKey {
    uuid: Uuid,
    base_id: Option<u32>,
}

struct PendingLiveVectorIndex {
    live_key: OpenedVectorIndexKey,
    index: Arc<dyn VectorIndex>,
    state_entry: Arc<IvfStateEntryBox>,
    state_cache: lance_core::cache::LanceCache,
    state_uuid: Uuid,
    state_store: String,
    state_path: String,
    resident_probe: ResidentColumns,
    file_cache: lance_core::cache::LanceCache,
    aux_key: lance_index::vector::storage::IndexFileKey,
}

/// Shared `ScanScheduler`s (one per resolved `Storage`) for opening
/// multiple vector index segments within a single query's I/O budget.
#[derive(Default)]
pub(crate) struct VectorOpenSchedulers {
    schedulers: tokio::sync::Mutex<Vec<(Arc<lance_io::storage::Storage>, Arc<ScanScheduler>)>>,
    pending_live: tokio::sync::Mutex<Vec<PendingLiveVectorIndex>>,
}

impl VectorOpenSchedulers {
    pub(crate) async fn scheduler_for(
        &self,
        storage: &Arc<lance_io::storage::Storage>,
    ) -> Arc<ScanScheduler> {
        let mut guard = self.schedulers.lock().await;
        if let Some((_, scheduler)) = guard.iter().find(|(store, _)| Arc::ptr_eq(store, storage)) {
            return scheduler.clone();
        }
        let scheduler = ScanScheduler::new(
            storage.clone(),
            SchedulerConfig::max_bandwidth(storage.as_ref()),
        );
        guard.push((storage.clone(), scheduler.clone()));
        scheduler
    }

    async fn defer_live_vector_index(&self, pending: PendingLiveVectorIndex) {
        self.pending_live.lock().await.push(pending);
    }

    /// Record the cumulative open-phase I/O of every shared scheduler once.
    pub(crate) async fn flush_open_io_stats(&self, metrics: &dyn MetricsCollector) {
        let Some(io_stats) = metrics.io_stats() else {
            return;
        };
        let guard = self.schedulers.lock().await;
        for (_, scheduler) in guard.iter() {
            io_stats.add_scan_stats(&scheduler.stats());
        }
    }

    /// Publish live vector index handles deferred until after
    /// `flush_open_io_stats` so concurrent queries cannot read through a
    /// shared open `ScanScheduler` while open-phase I/O is accumulating.
    pub(crate) async fn publish_live_indices(&self, dataset: &Dataset) {
        let pending = std::mem::take(&mut *self.pending_live.lock().await);
        for item in pending {
            let state_key =
                IvfIndexStateCacheKey::new(&item.state_uuid, &item.state_store, &item.state_path);
            let state_admitted = item
                .state_cache
                .get_with_key(&state_key)
                .await
                .is_some_and(|cached| Arc::ptr_eq(&cached, &item.state_entry));
            dataset
                .record_live_vector_index(
                    item.live_key,
                    &item.index,
                    &item.state_entry,
                    state_admitted,
                    &item.resident_probe,
                    &item.file_cache,
                    &item.aux_key,
                )
                .await;
        }
    }
}

/// Serializes cold opens until a portable state is published or the file is
/// identified as legacy. Entries exist only while callers hold a ticket.
#[derive(Default)]
pub(crate) struct VectorIndexOpens(Mutex<HashMap<InternalCacheKey, VectorIndexOpen>>);

#[derive(Default)]
struct VectorIndexOpen {
    state: Arc<tokio::sync::Mutex<VectorIndexOpenState>>,
    callers: usize,
}

#[derive(Default)]
enum VectorIndexOpenState {
    #[default]
    Pending,
    Portable(Arc<IvfStateEntryBox>),
    Legacy,
}

struct VectorIndexOpenTicket<'a> {
    opens: &'a VectorIndexOpens,
    key: InternalCacheKey,
    state: Arc<tokio::sync::Mutex<VectorIndexOpenState>>,
}

impl VectorIndexOpens {
    fn ticket(&self, key: InternalCacheKey) -> VectorIndexOpenTicket<'_> {
        let mut opens = self.0.lock().unwrap_or_else(|err| err.into_inner());
        let entry = opens.entry(key).or_default();
        entry.callers += 1;
        VectorIndexOpenTicket {
            opens: self,
            key,
            state: entry.state.clone(),
        }
    }
}

impl Drop for VectorIndexOpenTicket<'_> {
    fn drop(&mut self) {
        let mut opens = self.opens.0.lock().unwrap_or_else(|err| err.into_inner());
        if let Entry::Occupied(mut entry) = opens.entry(self.key) {
            entry.get_mut().callers -= 1;
            if entry.get().callers == 0 {
                entry.remove();
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OpenedVectorIndexEnvKey {
    #[cfg(test)]
    origin_latency: Option<OsString>,
    #[cfg(test)]
    resident_columns: Option<OsString>,
    #[cfg(test)]
    resident_lifetime: Option<OsString>,
    #[cfg(test)]
    entry_columns: Option<OsString>,
}

impl OpenedVectorIndexEnvKey {
    #[inline]
    fn current() -> Self {
        Self {
            #[cfg(test)]
            origin_latency: std::env::var_os("LANCE_RQ_ORIGIN_LATENCY"),
            #[cfg(test)]
            resident_columns: std::env::var_os("LANCE_RQ_RESIDENT_COLUMNS"),
            #[cfg(test)]
            resident_lifetime: std::env::var_os("LANCE_RQ_RESIDENT_LIFETIME"),
            #[cfg(test)]
            entry_columns: std::env::var_os("LANCE_RQ_ENTRY_COLUMNS"),
        }
    }
}

pub(crate) struct OpenedVectorIndexEntry {
    index: Weak<dyn VectorIndex>,
    state_weak: Weak<IvfStateEntryBox>,
    resident_weak: Option<Weak<lance_index::vector::storage::ResidentColumnsEntry>>,
    manifest_ptr: usize,
    manifest_version: u64,
    storage_ptr: usize,
    session_ptr: usize,
    index_cache_ptr: usize,
    env: OpenedVectorIndexEnvKey,
}

impl OpenedVectorIndexEntry {
    fn is_live(&self) -> bool {
        self.state_weak.strong_count() > 0
            && self
                .resident_weak
                .as_ref()
                .is_none_or(|w| w.strong_count() > 0)
            && self.index.strong_count() > 0
    }
}

#[derive(Default)]
pub(crate) struct OpenedVectorIndexCacheInner {
    by_key: HashMap<OpenedVectorIndexKey, OpenedVectorIndexEntry>,
}

pub(crate) type OpenedVectorIndexCache = Arc<RwLock<OpenedVectorIndexCacheInner>>;

// Cache keys for different index types
#[derive(Debug, Clone)]
pub(crate) struct LegacyVectorIndexCacheKey<'a> {
    uuid: &'a Uuid,
    fri_uuid: Option<&'a Uuid>,
}

impl<'a> LegacyVectorIndexCacheKey<'a> {
    pub(crate) fn new(uuid: &'a Uuid, fri_uuid: Option<&'a Uuid>) -> Self {
        Self { uuid, fri_uuid }
    }
}

impl CacheKey for LegacyVectorIndexCacheKey<'_> {
    type ValueType = CachedLegacyVectorIndex;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        if let Some(fri_uuid) = self.fri_uuid {
            format!("{}-{}", self.uuid, fri_uuid).into()
        } else {
            self.uuid.to_string().into()
        }
    }

    fn type_name() -> &'static str {
        "LegacyVectorIndex"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.legacy-vector-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        write_index_identity(builder, self.uuid, self.fri_uuid);
    }
}

/// Portable state is tied to the physical files, not their current row remapping.
/// Dataset scoping is supplied by `DSIndexCache`; store and path distinguish
/// external index locations and fresh bindings to a different physical store.
#[derive(Debug, Clone)]
pub(crate) struct IvfIndexStateCacheKey<'a> {
    uuid: &'a Uuid,
    store: &'a str,
    path: &'a str,
}

impl<'a> IvfIndexStateCacheKey<'a> {
    pub(crate) fn new(uuid: &'a Uuid, store: &'a str, path: &'a str) -> Self {
        Self { uuid, store, path }
    }
}

impl CacheKey for IvfIndexStateCacheKey<'_> {
    type ValueType = IvfStateEntryBox;

    fn type_name() -> &'static str {
        "IvfIndexState"
    }

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!(
            "{}:{}:{}:{}",
            self.uuid,
            self.store.len(),
            self.store,
            self.path
        )
        .into()
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.ivf-state-key", 2)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_fixed_bytes(self.uuid.as_bytes());
        builder.write_str(self.store);
        builder.write_str(self.path);
    }

    fn codec() -> Option<lance_core::cache::CacheCodec> {
        Some(lance_core::cache::CacheCodec::from_impl::<IvfStateEntryBox>())
    }
}

/// Wrapper that stores a live VectorIndex in the cache.
/// Used for v0.1/v0.2 indices that don't support serializable caching.
#[derive(Debug, lance_core::deepsize::DeepSizeOf)]
pub(crate) struct CachedLegacyVectorIndex(pub(crate) Arc<dyn VectorIndex>);

#[derive(Debug, Clone)]
pub(crate) struct FragReuseIndexCacheKey<'a> {
    pub uuid: &'a Uuid,
    pub fri_uuid: Option<&'a Uuid>,
}

impl<'a> FragReuseIndexCacheKey<'a> {
    pub fn new(uuid: &'a Uuid, fri_uuid: Option<&'a Uuid>) -> Self {
        Self { uuid, fri_uuid }
    }
}

impl CacheKey for FragReuseIndexCacheKey<'_> {
    type ValueType = CompactFragReuseIndex;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        if let Some(fri_uuid) = self.fri_uuid {
            format!("{}-{}", self.uuid, fri_uuid).into()
        } else {
            self.uuid.to_string().into()
        }
    }

    fn type_name() -> &'static str {
        "FragReuseIndex"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.fragment-reuse-cache-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        write_index_identity(builder, self.uuid, self.fri_uuid);
    }
}

#[derive(Debug, Clone)]
pub(crate) struct MemWalCacheKey<'a> {
    pub uuid: &'a Uuid,
    pub fri_uuid: Option<&'a Uuid>,
}

impl<'a> MemWalCacheKey<'a> {
    pub fn new(uuid: &'a Uuid, fri_uuid: Option<&'a Uuid>) -> Self {
        Self { uuid, fri_uuid }
    }
}

impl CacheKey for MemWalCacheKey<'_> {
    type ValueType = MemWalIndex;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        if let Some(fri_uuid) = self.fri_uuid {
            format!("{}-{}", self.uuid, fri_uuid).into()
        } else {
            self.uuid.to_string().into()
        }
    }

    fn type_name() -> &'static str {
        "MemWalIndex"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.mem-wal-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        write_index_identity(builder, self.uuid, self.fri_uuid);
    }
}

/// Snapshot of every scalar index on a dataset, captured at planning time
/// and consumed by the scalar/aggregate pushdown machinery.
///
/// Built once per planner invocation by walking the manifest's `IndexMetadata`
/// entries; thereafter all lookups are synchronous, so optimizer rules and the
/// filter parser can interrogate it without needing an async context.
#[derive(Debug, Default)]
pub struct ScalarIndexInfo {
    /// Per-column dispatch table for [`apply_scalar_indices`]: keyed by the
    /// full dotted field path (e.g. `"x"`, `"metadata.status.code"`), the same
    /// string callers use when referring to columns in filter expressions.
    ///
    /// The value pairs the column's data type with a [`MultiQueryParser`]
    /// that fans out to every per-index parser registered for that column.
    /// When a column carries more than one index (e.g. BTree + bitmap), the
    /// `MultiQueryParser` tries each in order and the first match wins, unless
    /// a later index answers exactly and covers at least the same fragments
    /// (see [`MultiQueryParser::set_fragment_bitmap`]); the
    /// resulting [`crate::scalar::expression::ScalarIndexSearch`] records
    /// which specific index was chosen. So *which* index served the query is
    /// an output of parsing, not an input — that's why this map is keyed only
    /// by column.
    ///
    /// `fragment_bitmaps`, by contrast, *is* keyed by `(column, index_name)`,
    /// because by the time the optimizer needs the bitmap the index name is
    /// already pinned in the parsed leaf.
    indexed_columns: HashMap<String, (DataType, Box<MultiQueryParser>)>,
    /// `(column, index_name) → fragment_bitmap` taken straight off each
    /// [`IndexMetadata`] at construction time. Used by the optimizer rule for
    /// aggregate pushdown to reason about index coverage synchronously.
    /// Indices that omit `fragment_bitmap` (legacy or unsupported) simply
    /// don't appear here and so report coverage as unknown. Each column's
    /// `MultiQueryParser` shares these bitmaps.
    fragment_bitmaps: HashMap<(String, String), Arc<RoaringBitmap>>,
    /// One planner per index keyed on more than one column.
    planners: Vec<Box<dyn ScalarIndexPlanner>>,
}

impl IndexInformationProvider for ScalarIndexInfo {
    fn get_index(&self, col: &str) -> Option<(&DataType, &MultiQueryParser)> {
        self.indexed_columns
            .get(col)
            .map(|(ty, parser)| (ty, parser.as_ref()))
    }

    fn fragment_bitmap(&self, column: &str, index_name: &str) -> Option<RoaringBitmap> {
        self.fragment_bitmaps
            .get(&(column.to_string(), index_name.to_string()))
            .map(|fragment_bitmap| fragment_bitmap.as_ref().clone())
    }

    fn planners(&self) -> &[Box<dyn ScalarIndexPlanner>] {
        &self.planners
    }
}

/// Read the protobuf metadata of a legacy v0.1 index file, and the file
/// offset at which it starts, which is where the stored index data ends.
pub(crate) async fn open_index_proto(reader: &dyn Reader) -> Result<(pb::Index, usize)> {
    let file_size = usize::try_from(reader.size_u64().await?)
        .map_err(|_| Error::index("index metadata size exceeds usize::MAX"))?;
    let tail_bytes = read_last_block(reader).await?;
    let metadata_pos = read_metadata_offset(&tail_bytes)?;
    let proto: pb::Index = if metadata_pos < file_size - tail_bytes.len() {
        // We have not read the metadata bytes yet.
        read_message(reader, metadata_pos).await?
    } else {
        let offset = tail_bytes.len() - (file_size - metadata_pos);
        read_message_from_buf(&tail_bytes.slice(offset..))?
    };
    Ok((proto, metadata_pos))
}

/// Name the indices this build has no reader for, once per manifest read.
///
/// Deliberately not inside the filter in [`DatasetIndexExt::load_indices`]: that
/// runs on every call, and `load_indices` sits on the query-planning path and on
/// merge_insert's per-batch path. Warning there would cost an operator one line
/// per hidden index per query for as long as the dataset carries one.
pub(crate) fn warn_about_unsupported_indices(manifest: &Manifest, indices: &[IndexMetadata]) {
    for idx in indices {
        if !index_type_is_known(idx) {
            let type_url = idx
                .index_details
                .as_ref()
                .map(|details| details.type_url.as_str())
                .unwrap_or("<legacy>");
            log::warn!(
                "Index {} has unrecognized type {}, ignoring it",
                idx.name,
                type_url,
            );
        } else if let Some(max_supported_version) = unsupported_index_version(idx) {
            log::warn!(
                "Index {} has version {}, which is not supported (<={}), ignoring it",
                idx.name,
                idx.index_version,
                max_supported_version,
            );
        } else if !index_has_supported_field_dependencies(idx) {
            log::warn!(
                "Index {} has unsupported field dependencies {:?}, ignoring it",
                idx.name,
                idx.dependency_fields(),
            );
        }
    }
    warn_about_indices_hidden_by_frag_reuse(manifest, indices);
}

/// Every index the manifest names, including any this build has no reader for.
///
/// Separate from [`DatasetIndexExt::load_indices`] because the two answer
/// different questions. A reader asks which indices it may *use*, and an index
/// it cannot decode is rightly absent. Everything that decides what the *next*
/// manifest looks like asks a different question, and there the same omission is
/// not a filter but an erasure. `build_manifest` seeds the new index list from
/// what it is handed, so an index left out disappears from the dataset for every
/// build, including the one that could have read it. Index bookkeeping - name
/// reservation, replace and removal selection, explicit drop - answers that
/// second question too: a name it cannot see is a name it will hand out twice.
pub(crate) async fn load_all_indices(dataset: &Dataset) -> Result<Arc<Vec<IndexMetadata>>> {
    if let Some(staged) = &dataset.staged_indices {
        return Ok(staged.metadata.clone());
    }
    let hook = crate::io::commit::LanceCommitHook::new(dataset.session.clone());
    lance_table_runtime::commit::load_all_indices(&dataset.table_view().to_table(), Some(&hook))
        .await
}

/// The segments named `name`, including any this build has no reader for.
///
/// The bookkeeping counterpart to [`DatasetIndexExt::load_indices_by_name`]. See
/// [`load_all_indices`] for which of the two a call site wants.
pub(crate) async fn load_all_indices_by_name(
    dataset: &Dataset,
    name: &str,
) -> Result<Vec<IndexMetadata>> {
    Ok(load_all_indices(dataset)
        .await?
        .iter()
        .filter(|idx| idx.name == name)
        .cloned()
        .collect())
}

/// Find the FRI entry from the raw manifest listing (bookkeeping path).
///
/// This is a metadata-only lookup: it must not drive the query reader's coverage
/// rewrite, parse the mapping, or fail on a corrupt ledger. Callers that then use
/// the mapping (for example the v0 reader inside `open_frag_reuse_index`) still
/// validate it and surface corruption; only the by-name lookup skips that work.
pub(crate) async fn find_frag_reuse_index_meta(dataset: &Dataset) -> Result<Option<IndexMetadata>> {
    Ok(load_all_indices(dataset)
        .await?
        .iter()
        .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
        .cloned())
}

/// Open the legacy remapper from already resolved metadata without restarting index discovery.
pub(super) async fn open_v0_fri(
    dataset: &Dataset,
    fri: &IndexMetadata,
    metrics: &dyn MetricsCollector,
) -> Result<Arc<CompactFragReuseIndex>> {
    let identity = frag_reuse::v0_cache_identity(dataset, fri);
    dataset
        .index_cache
        .get_or_insert_with_key(FragReuseIndexKey { uuid: &identity }, || async {
            let details = load_frag_reuse_index_details(dataset, fri).await?;
            let index = open_frag_reuse_index(fri.uuid, details.as_ref()).await?;
            info!(target: TRACE_IO_EVENTS, index_uuid=%fri.uuid, r#type=IO_TYPE_OPEN_FRAG_REUSE);
            metrics.record_index_load();
            Ok(index)
        })
        .await
}

/// A trait for internal dataset utilities
///
/// Internal use only. No API stability guarantees.
#[async_trait]
pub trait DatasetIndexInternalExt: DatasetIndexExt {
    /// Opens an index (scalar or vector) as a generic index
    async fn open_generic_index(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn Index>>;
    /// Opens the requested scalar index
    async fn open_scalar_index(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn ScalarIndex>>;
    /// Opens the requested vector index
    async fn open_vector_index(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn VectorIndex>>;
    /// Opens a built vector segment without requiring it to be committed to the manifest.
    async fn open_vector_index_from_metadata(
        &self,
        column: &str,
        index_meta: &IndexMetadata,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn VectorIndex>>;
    /// [`Self::open_generic_index`] for maintenance (merge, rebuild, remap):
    /// a registered segment the tagged reader excludes from the listing opens
    /// as contributing nothing instead of failing. Never for queries.
    async fn open_generic_index_for_maintenance(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn Index>>;
    /// [`Self::open_scalar_index`] for maintenance; see
    /// [`Self::open_generic_index_for_maintenance`].
    async fn open_scalar_index_for_maintenance(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn ScalarIndex>>;
    /// [`Self::open_vector_index`] for maintenance; see
    /// [`Self::open_generic_index_for_maintenance`].
    async fn open_vector_index_for_maintenance(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn VectorIndex>>;
    /// [`Self::open_logical_vector_index`] for maintenance: every segment of
    /// the name from the manifest, one the tagged reader excludes from the
    /// listing included (it opens as contributing nothing, to be rebuilt).
    async fn open_logical_vector_index_for_maintenance(
        &self,
        column: &str,
        name: &str,
    ) -> Result<LogicalVectorIndex>;
    /// Opens all segments for one logical vector index and returns a materialized snapshot.
    async fn open_logical_vector_index(
        &self,
        column: &str,
        name: &str,
    ) -> Result<LogicalVectorIndex>;

    /// Opens the fragment reuse index
    async fn open_frag_reuse_index(
        &self,
        metrics: &dyn MetricsCollector,
    ) -> Result<Option<Arc<CompactFragReuseIndex>>>;

    /// Opens the MemWAL index
    async fn open_mem_wal_index(
        &self,
        metrics: &dyn MetricsCollector,
    ) -> Result<Option<Arc<MemWalIndex>>>;

    /// Gets the fragment reuse index UUID from the current manifest, if it exists
    async fn frag_reuse_index_uuid(&self) -> Option<Uuid>;

    /// Loads information about all the available scalar indices on the dataset
    async fn scalar_index_info(&self) -> Result<ScalarIndexInfo>;

    /// Loads scalar-index planning information from an explicitly selected metadata set.
    async fn scalar_index_info_for_segments(
        &self,
        segments: &[IndexMetadata],
    ) -> Result<ScalarIndexInfo>;

    /// Return the fragments that are not covered by any of the deltas of the index.
    async fn unindexed_fragments(&self, idx_name: &str) -> Result<Vec<Fragment>>;

    /// Return the fragments that are covered by each of the deltas of the index.
    async fn indexed_fragments(&self, idx_name: &str) -> Result<Vec<Vec<Fragment>>>;

    /// Initialize a specific index on this dataset based on an index from a source dataset.
    async fn initialize_index(&mut self, source_dataset: &Dataset, index_name: &str) -> Result<()>;

    /// Initialize all indices on this dataset based on indices from a source dataset.
    /// This will call `initialize_index` for each non-system index in the source dataset.
    async fn initialize_indices(&mut self, source_dataset: &Dataset) -> Result<()>;
}

/// The FRI identity that belongs in the vector cache keys before any remapping
/// is resolved: only a v0 history, whose remapper is applied while the index
/// is decoded, identifies cached content (see [`frag_reuse::fri_cache_id`]).
async fn v0_frag_reuse_cache_id(dataset: &Dataset) -> Option<Uuid> {
    load_all_indices(dataset)
        .await
        .ok()?
        .iter()
        .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME && idx.index_version == 0)
        .map(|idx| frag_reuse::v0_cache_identity(dataset, idx))
}

/// The FRI part of a cache key for content read alongside the dataset's
/// history: [`frag_reuse::v0_cache_identity`] for `index_version = 0`, or the
/// entry UUID for tagged history, which every change to that history replaces.
pub(crate) async fn frag_reuse_cache_scope(dataset: &Dataset) -> Option<Uuid> {
    load_all_indices(dataset)
        .await
        .ok()?
        .iter()
        .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
        .map(|idx| match idx.index_version {
            0 => frag_reuse::v0_cache_identity(dataset, idx),
            _ => idx.uuid,
        })
}

/// A resolved single-key index: the column it answers for, and its parser
/// together with that column's Arrow type.
type IndexedFieldParser = (String, (DataType, Box<dyn ScalarQueryParser>));

/// Wraps an [`AnyQuery`] to declare `reports_null_rows() == false` while
/// delegating `as_any()` to the inner query. This preserves exact positive
/// membership pushdown (`needs_recheck == false`) while preventing the planner
/// from pushing `NOT` or predicate equality down to `LabelList` segments whose
/// `list_nulls` coverage is unverified.
#[derive(Debug)]
struct WithoutNullTrackingQuery(Arc<dyn AnyQuery>);

impl AnyQuery for WithoutNullTrackingQuery {
    fn as_any(&self) -> &dyn std::any::Any {
        self.0.as_any()
    }

    fn format(&self, col: &str) -> String {
        self.0.format(col)
    }

    fn to_expr(&self, col: String) -> Expr {
        self.0.to_expr(col)
    }

    fn dyn_eq(&self, other: &dyn AnyQuery) -> bool {
        self.0.dyn_eq(other)
    }

    fn reports_null_rows(&self) -> bool {
        false
    }
}

fn strip_null_reporting(expr: ScalarIndexExpr) -> ScalarIndexExpr {
    match expr {
        ScalarIndexExpr::Not(inner) => ScalarIndexExpr::Not(Box::new(strip_null_reporting(*inner))),
        ScalarIndexExpr::And(lhs, rhs) => ScalarIndexExpr::And(
            Box::new(strip_null_reporting(*lhs)),
            Box::new(strip_null_reporting(*rhs)),
        ),
        ScalarIndexExpr::Or(lhs, rhs) => ScalarIndexExpr::Or(
            Box::new(strip_null_reporting(*lhs)),
            Box::new(strip_null_reporting(*rhs)),
        ),
        ScalarIndexExpr::Query(mut search) => {
            search.query = Arc::new(WithoutNullTrackingQuery(search.query));
            ScalarIndexExpr::Query(search)
        }
    }
}

/// Wraps a [`ScalarQueryParser`] when a logical `LabelList` index lacks verified
/// exact list-null coverage (legacy `v0` or unmarked `v1` segments): suppresses
/// `IS NULL` / `IS NOT NULL` pushdown and marks membership queries as
/// `!reports_null_rows()` so positive membership pushdown stays exact while
/// `NOT` / predicate-equality fall back to row evaluation.
#[derive(Debug)]
struct DisableNullExactnessQueryParser(Box<dyn ScalarQueryParser>);

impl ScalarQueryParser for DisableNullExactnessQueryParser {
    fn visit_projected_equality(
        &self,
        column: &str,
        projection: &datafusion::logical_expr::expr::ScalarFunction,
        literals: &[Expr],
    ) -> Option<IndexedExpression> {
        self.0
            .visit_projected_equality(column, projection, literals)
            .map(|mut indexed| {
                indexed.scalar_query = indexed.scalar_query.map(strip_null_reporting);
                indexed
            })
    }

    fn visit_between(
        &self,
        column: &str,
        low: &std::ops::Bound<datafusion::scalar::ScalarValue>,
        high: &std::ops::Bound<datafusion::scalar::ScalarValue>,
    ) -> Option<IndexedExpression> {
        self.0.visit_between(column, low, high).map(|mut indexed| {
            indexed.scalar_query = indexed.scalar_query.map(strip_null_reporting);
            indexed
        })
    }

    fn visit_in_list(
        &self,
        column: &str,
        in_list: &[datafusion::scalar::ScalarValue],
    ) -> Option<IndexedExpression> {
        self.0.visit_in_list(column, in_list).map(|mut indexed| {
            indexed.scalar_query = indexed.scalar_query.map(strip_null_reporting);
            indexed
        })
    }

    fn visit_is_bool(&self, column: &str, value: bool) -> Option<IndexedExpression> {
        self.0.visit_is_bool(column, value).map(|mut indexed| {
            indexed.scalar_query = indexed.scalar_query.map(strip_null_reporting);
            indexed
        })
    }

    fn visit_is_null(&self, _column: &str) -> Option<IndexedExpression> {
        None
    }

    fn visit_comparison(
        &self,
        column: &str,
        value: &datafusion::scalar::ScalarValue,
        op: &datafusion::logical_expr::Operator,
    ) -> Option<IndexedExpression> {
        self.0
            .visit_comparison(column, value, op)
            .map(|mut indexed| {
                indexed.scalar_query = indexed.scalar_query.map(strip_null_reporting);
                indexed
            })
    }

    fn visit_scalar_function(
        &self,
        column: &str,
        data_type: &DataType,
        func: &datafusion::logical_expr::ScalarUDF,
        args: &[Expr],
    ) -> Option<IndexedExpression> {
        self.0
            .visit_scalar_function(column, data_type, func, args)
            .map(|mut indexed| {
                indexed.scalar_query = indexed.scalar_query.map(strip_null_reporting);
                indexed
            })
    }

    fn visit_like(
        &self,
        column: &str,
        like: &datafusion::logical_expr::Like,
        pattern: &datafusion::scalar::ScalarValue,
    ) -> Option<IndexedExpression> {
        self.0.visit_like(column, like, pattern).map(|mut indexed| {
            indexed.scalar_query = indexed.scalar_query.map(strip_null_reporting);
            indexed
        })
    }

    fn is_valid_reference(&self, func: &Expr, data_type: &DataType) -> Option<DataType> {
        self.0.is_valid_reference(func, data_type)
    }
}

/// One single-key index segment awaiting a routing decision shared with the
/// other segments registered under the same name.
struct PendingQueryParser<'a> {
    field_path: String,
    column_type: DataType,
    index: &'a IndexMetadata,
    index_details: IndexDetails,
    parser: Option<Box<dyn ScalarQueryParser>>,
    /// The domain the details declare, which is free to read. `None` leaves it
    /// to [`ScalarIndexPlugin::recover_query_domain`] or to the scan.
    domain: Option<QueryDomain>,
}

/// Whether `filter` contains an expression node whose scalar index plan depends
/// on exact `list_nulls` coverage (`IS [NOT] NULL`, `NOT`, truth-value tests,
/// `IS [NOT] DISTINCT FROM`, or predicate equality/inequality).
fn expr_may_require_exact_list_nulls(filter: &Expr) -> Result<bool> {
    use datafusion::logical_expr::{BinaryExpr, Operator};
    Ok(filter.exists(|expr| {
        Ok(matches!(
            expr,
            Expr::IsNull(_)
                | Expr::IsNotNull(_)
                | Expr::Not(_)
                | Expr::IsTrue(_)
                | Expr::IsFalse(_)
                | Expr::IsNotTrue(_)
                | Expr::IsNotFalse(_)
                | Expr::IsUnknown(_)
                | Expr::IsNotUnknown(_)
                | Expr::BinaryExpr(BinaryExpr {
                    op: Operator::IsDistinctFrom
                        | Operator::IsNotDistinctFrom
                        | Operator::Eq
                        | Operator::NotEq,
                    ..
                })
        ))
    })?)
}

/// Union one segment's coverage into its `(column, index_name)` entry. If any
/// contributing segment has no bitmap, the entry becomes `None` so callers know
/// coverage is partial/unknown.
fn union_fragment_bitmap(
    fragment_bitmaps: &mut HashMap<(String, String), Option<RoaringBitmap>>,
    field_path: &str,
    index: &IndexMetadata,
) {
    fragment_bitmaps
        .entry((field_path.to_string(), index.name.clone()))
        .and_modify(|entry| {
            if let (Some(acc), Some(seg)) = (entry.as_mut(), index.fragment_bitmap.as_ref()) {
                *acc |= seg;
            } else {
                *entry = None;
            }
        })
        .or_insert_with(|| index.fragment_bitmap.clone());
}

/// Resolve the single-key query parsers of one planning call, per index name.
///
/// Planning decides what to route per column, but a [`ScalarIndexSearch`]
/// records only an index name, and execution opens every segment registered
/// under that name -- across columns -- and asks each one. So a name may only
/// be planned when all of its segments establish the same [`QueryDomain`]: the
/// same value type alone is not enough, because a JSON index's keys of one
/// type can have been extracted from different paths or keyed by targets whose
/// queries mean different things. Routing on type alone would hand a query
/// planned from one segment to a segment that holds other values, which loses
/// or invents rows.
///
/// A name whose details state no domain asks its plugin to recover one from
/// persisted index metadata. That is the only path that reads anything; a name
/// whose segments all answered from their details never touches the store.
///
/// Returns `None` if a metadata-only caller would need to verify coverage
/// from files to route a search.
///
/// [`ScalarIndexSearch`]: lance_index::scalar::expression::ScalarIndexSearch
async fn resolve_query_parsers(
    dataset: &Dataset,
    plugin_for: &impl Fn(&IndexDetails) -> Result<&dyn ScalarIndexPlugin>,
    mut pending: Vec<PendingQueryParser<'_>>,
    filter: Option<&Expr>,
    planning: ScalarIndexPlanning<'_>,
    fragment_bitmaps: &mut HashMap<(String, String), Option<RoaringBitmap>>,
) -> Result<Option<Vec<IndexedFieldParser>>> {
    let fragment_scope = match planning {
        ScalarIndexPlanning::Query(scope) => scope,
        ScalarIndexPlanning::MetadataOnly => None,
    };
    // Group by name in first-seen order. The final loop below walks `pending` in
    // metadata order, so grouping decides recovery order, not parser order.
    let mut group_ids: HashMap<&str, usize> = HashMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (position, pending) in pending.iter().enumerate() {
        let group_id = *group_ids
            .entry(pending.index.name.as_str())
            .or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
        groups[group_id].push(position);
    }

    let mut routed = vec![false; pending.len()];
    for members in &groups {
        if matches!(planning, ScalarIndexPlanning::Query(_)) {
            recover_missing_parsers(dataset, plugin_for, &mut pending, members).await;
        }

        // A name that states no domain anywhere keeps the per-segment decisions
        // this function has always made; every plugin that never declares a
        // domain takes this path. Once one segment states a domain, the others
        // must prove they share it before any of them may answer.
        let domain = members
            .iter()
            .find_map(|&position| pending[position].domain.as_ref());
        let unanimous = match domain {
            None => true,
            Some(domain) => members.iter().all(|&position| {
                let segment = &pending[position];
                segment.parser.is_some() && segment.domain.as_ref() == Some(domain)
            }),
        };
        if !unanimous {
            let declared: Vec<Option<&DataType>> = members
                .iter()
                .map(|&position| pending[position].domain.as_ref().map(|d| &d.data_type))
                .collect();
            log::debug!(
                "Not routing queries to index '{}': its segments do not establish one query \
                 domain (value types {:?}). Queries on its columns will fall back to a full \
                 scan.",
                pending[members[0]].index.name,
                declared,
            );
            continue;
        }
        let label_list_positions: Vec<usize> = members
            .iter()
            .copied()
            .filter(|&position| {
                IndexDetailsType::from_url(&pending[position].index_details.0.type_url)
                    == Some(IndexDetailsType::LabelList)
            })
            .collect();
        if !label_list_positions.is_empty() {
            let all_non_nullable = label_list_positions.iter().all(|&position| {
                scalar::index_column_is_non_nullable(dataset, pending[position].index)
            });
            let has_legacy_v0 = label_list_positions.iter().any(|&position| {
                pending[position].index.index_version < LABEL_LIST_NULLS_MIN_VERSION
            });
            let v1_positions: Vec<usize> = label_list_positions
                .iter()
                .copied()
                .filter(|&position| {
                    let version = pending[position].index.index_version;
                    version >= LABEL_LIST_NULLS_MIN_VERSION
                        && version < LABEL_LIST_ROW_ADDR_DOMAIN_VERSION as i32
                })
                .collect();
            let disable_exact_nulls = if all_non_nullable {
                false
            } else if has_legacy_v0 {
                true
            } else if v1_positions.is_empty() {
                false
            } else if matches!(planning, ScalarIndexPlanning::MetadataOnly) {
                true
            } else {
                let needs_exact_nulls_verification = match filter {
                    None => true,
                    Some(expr) => {
                        let columns = expr.column_refs();
                        let references_group = label_list_positions.iter().any(|&position| {
                            dataset.index_key_referenced(pending[position].index, &columns)
                        });
                        references_group && expr_may_require_exact_list_nulls(expr)?
                    }
                };
                if !needs_exact_nulls_verification {
                    true
                } else {
                    let mut all_v1_exact = true;
                    for &position in &v1_positions {
                        let segment = pending[position].index;
                        let store =
                            LanceIndexStore::from_dataset_for_existing(dataset, segment).await?;
                        all_v1_exact &= scalar::validate_and_check_v1_label_list_exact_nulls(
                            dataset, segment, &store,
                        )
                        .await?;
                    }
                    !all_v1_exact
                }
            };
            if disable_exact_nulls {
                for &position in &label_list_positions {
                    if let Some(parser) = pending[position].parser.take() {
                        pending[position].parser =
                            Some(Box::new(DisableNullExactnessQueryParser(parser)));
                    }
                }
            }
        }
        for &position in members {
            routed[position] = true;
        }
    }

    let live = dataset.load_fragment_bitmap().await?;
    let mut indexed_fields = Vec::with_capacity(pending.len());
    for (position, pending) in pending.into_iter().enumerate() {
        // Domain agreement is a property of the whole logical index. Only
        // segments execution will open can require a predicate recheck.
        if !routed[position]
            || fragment_scope.is_some_and(|scope| !segment_intersects_scope(pending.index, scope))
        {
            continue;
        }
        // A name that states no domain may still have a segment whose plugin
        // declined to parse; that segment contributes no coverage, as before.
        let Some(parser) = pending.parser else {
            continue;
        };
        if dataset.manifest().uses_stable_row_ids()
            && pending.index.legacy_json_coverage_requires_verification()
        {
            if let Some(filter) = filter
                && !filter.exists(|expr| {
                    Ok(parser
                        .is_valid_reference(expr, &pending.column_type)
                        .is_some())
                })?
            {
                continue;
            }
            if matches!(planning, ScalarIndexPlanning::MetadataOnly) {
                return Ok(None);
            }
            let coverage = dataset
                .verified_legacy_json_query_fragments(pending.index)
                .await
                .unwrap_or_default();
            if coverage.is_empty() {
                continue;
            }
            let mut segment = pending.index.clone();
            segment.fragment_bitmap = Some(coverage);
            if super::provenance::legacy_row_id_coverage_requires_verification(&segment) {
                dataset
                    .apply_legacy_row_id_withdrawals(std::slice::from_mut(&mut segment))
                    .await?;
                if segment
                    .effective_fragment_bitmap(&live)
                    .is_none_or(|b| b.is_empty())
                {
                    continue;
                }
            }
            union_fragment_bitmap(fragment_bitmaps, &pending.field_path, &segment);
        } else if dataset.manifest().uses_stable_row_ids()
            && super::provenance::plain_fts_coverage_requires_verification(pending.index)
        {
            // A scalar filter can use the inverted index for contains_tokens.
            // Discovery alone (including equality on the same column) must
            // not depend on its historical publication.
            if let Some(filter) = filter
                && !filter.exists(|expr| {
                    let Expr::ScalarFunction(call) = expr else {
                        return Ok(false);
                    };
                    let Some(path) = call.args.first().and_then(extract_nested_column_path) else {
                        return Ok(false);
                    };
                    Ok(path == pending.field_path
                        && parser
                            .visit_scalar_function(
                                &pending.field_path,
                                &pending.column_type,
                                &call.func,
                                &call.args,
                            )
                            .is_some())
                })?
            {
                continue;
            }
            if matches!(planning, ScalarIndexPlanning::MetadataOnly) {
                return Ok(None);
            }
            let mut segment = pending.index.clone();
            dataset
                .verify_fts_coverage(std::slice::from_mut(&mut segment))
                .await?;
            if segment
                .effective_fragment_bitmap(&live)
                .is_none_or(|b| b.is_empty())
            {
                continue;
            }
            union_fragment_bitmap(fragment_bitmaps, &pending.field_path, &segment);
        } else if dataset.manifest().uses_stable_row_ids()
            && super::provenance::legacy_row_id_coverage_requires_verification(pending.index)
        {
            if let Some(filter) = filter
                && !dataset.index_key_referenced(pending.index, &filter.column_refs())
            {
                continue;
            }
            if matches!(planning, ScalarIndexPlanning::MetadataOnly) {
                if super::provenance::legacy_row_id_has_suspect_fragments(dataset, pending.index)
                    .await?
                {
                    return Ok(None);
                }
                union_fragment_bitmap(fragment_bitmaps, &pending.field_path, pending.index);
            } else {
                let mut segment = pending.index.clone();
                dataset
                    .apply_legacy_row_id_withdrawals(std::slice::from_mut(&mut segment))
                    .await?;
                let Some(coverage) = segment
                    .effective_fragment_bitmap(&live)
                    .filter(|b| !b.is_empty())
                else {
                    continue;
                };
                segment.fragment_bitmap = Some(coverage);
                union_fragment_bitmap(fragment_bitmaps, &pending.field_path, &segment);
            }
        } else {
            union_fragment_bitmap(fragment_bitmaps, &pending.field_path, pending.index);
        }
        indexed_fields.push((pending.field_path, (pending.column_type, parser)));
    }
    Ok(Some(indexed_fields))
}

/// Ask the plugin of every segment that answered no parser to recover one from
/// persisted index metadata.
async fn recover_missing_parsers(
    dataset: &Dataset,
    plugin_for: &impl Fn(&IndexDetails) -> Result<&dyn ScalarIndexPlugin>,
    pending: &mut [PendingQueryParser<'_>],
    members: &[usize],
) {
    for &position in members {
        if pending[position].parser.is_some() {
            continue;
        }
        let segment = &pending[position];
        let recovered = match plugin_for(&segment.index_details) {
            Ok(plugin) => {
                recover_scalar_query_domain(dataset, segment.index, &segment.index_details, plugin)
                    .await
            }
            Err(error) => Err(error),
        };
        match recovered {
            Ok(Some((parser, domain))) => {
                let segment = &mut pending[position];
                segment.parser = Some(parser);
                segment.domain = Some(domain);
            }
            // The details and the persisted files both leave the domain
            // unstated, which is the pre-recovery outcome: scan.
            Ok(None) => {
                let segment = &pending[position];
                log::debug!(
                    "No persisted value domain for index '{}' on column '{}'; queries on \
                     this column will fall back to a full scan.",
                    segment.index.name,
                    segment.field_path,
                );
            }
            Err(error) => {
                let segment = &pending[position];
                log::warn!(
                    "Could not read the persisted value domain of index '{}' on column \
                     '{}': {}. Queries on this column will fall back to a full scan.",
                    segment.index.name,
                    segment.field_path,
                    error,
                );
            }
        }
    }
}

pub(super) async fn recover_scalar_query_domain(
    dataset: &Dataset,
    index: &IndexMetadata,
    details: &IndexDetails,
    plugin: &dyn ScalarIndexPlugin,
) -> Result<Option<(Box<dyn ScalarQueryParser>, QueryDomain)>> {
    if plugin.query_domain_recovery_support(&details.0) == Some(false) {
        return Ok(None);
    }
    let store = Arc::new(LanceIndexStore::from_dataset_for_existing(dataset, index).await?);
    plugin
        .recover_query_domain(
            index.name.clone(),
            &details.0,
            u32::try_from(index.index_version).unwrap_or(0),
            store,
        )
        .await
}

#[derive(Clone, Copy)]
pub(crate) enum ScalarIndexPlanning<'a> {
    Query(Option<&'a RoaringBitmap>),
    /// Split sizing cannot recover parsers or verify coverage from index files.
    MetadataOnly,
}

impl Dataset {
    pub(super) fn index_key_referenced(
        &self,
        index: &IndexMetadata,
        columns: &HashSet<&Column>,
    ) -> bool {
        index.keyed_fields().iter().any(|field| {
            let root = self.schema().field_ancestry_by_id(*field);
            let path = self.schema().field_path(*field).ok();
            columns.iter().any(|column| {
                root.as_ref()
                    .is_some_and(|ancestry| column.name == ancestry[0].name)
                    || path.as_ref() == Some(&column.name)
            })
        })
    }

    pub(crate) async fn scalar_index_info_for_filter(
        &self,
        expr: &Expr,
        selected_segments: Option<&[IndexMetadata]>,
        fragment_scope: Option<&RoaringBitmap>,
        ignored_names: &HashSet<String>,
        use_scalar_index: bool,
    ) -> Result<ScalarIndexInfo> {
        if !use_scalar_index {
            return self
                .scalar_index_info_for_segments_ignoring(&[], ignored_names)
                .await;
        }
        let listed;
        let indices = match selected_segments {
            Some(segments) => segments,
            None => {
                listed = self.load_indices().await?;
                listed.as_ref()
            }
        };
        self.scalar_index_info_from_listing(
            expr,
            indices,
            ignored_names,
            ScalarIndexPlanning::Query(fragment_scope),
        )
        .await
    }

    pub(crate) async fn scalar_index_info_from_listing(
        &self,
        expr: &Expr,
        indices: &[IndexMetadata],
        ignored_names: &HashSet<String>,
        planning: ScalarIndexPlanning<'_>,
    ) -> Result<ScalarIndexInfo> {
        // An unrelated legacy index must not force recovery or prevent a split hint.
        let scoped_names: HashSet<_> = indices
            .iter()
            .filter(|index| {
                matches!(planning, ScalarIndexPlanning::MetadataOnly)
                    || index.index_details.as_ref().is_some_and(|details| {
                        IndexDetailsType::from_url(&details.type_url)
                            == Some(IndexDetailsType::Json)
                    })
                    || (self.manifest.uses_stable_row_ids()
                        && super::provenance::legacy_row_id_coverage_requires_verification(index))
            })
            .map(|index| &index.name)
            .collect();
        if scoped_names.is_empty() {
            return self
                .build_scalar_index_info(
                    indices,
                    ignored_names,
                    IndexDetails::get_plugin,
                    Some(expr),
                    planning,
                )
                .await;
        }

        // A name can span segments on different fields. Keep all of its
        // segments if a referenced field could route through any one of them.
        let columns = expr.column_refs();
        let referenced_names = indices
            .iter()
            .filter(|index| {
                scoped_names.contains(&index.name) && self.index_key_referenced(index, &columns)
            })
            .map(|index| &index.name)
            .collect();
        let mut ignored = ignored_names.clone();
        ignored.extend(
            scoped_names
                .difference(&referenced_names)
                .map(|name| (*name).clone()),
        );
        self.build_scalar_index_info(
            indices,
            &ignored,
            IndexDetails::get_plugin,
            Some(expr),
            planning,
        )
        .await
    }

    #[instrument(level = "trace", skip_all)]
    pub(crate) async fn scalar_index_info_ignoring(
        &self,
        ignored_index_names: &HashSet<String>,
    ) -> Result<ScalarIndexInfo> {
        let indices = self.load_indices().await?;
        if !ignored_index_names.is_empty() && log::log_enabled!(log::Level::Debug) {
            let available_names: HashSet<&str> =
                indices.iter().map(|index| index.name.as_str()).collect();
            let mut unmatched_names: Vec<&str> = ignored_index_names
                .iter()
                .map(String::as_str)
                .filter(|name| !available_names.contains(name))
                .collect();
            if !unmatched_names.is_empty() {
                unmatched_names.sort_unstable();
                log::debug!("Ignored index names not found: {unmatched_names:?}");
            }
        }
        self.scalar_index_info_for_segments_ignoring(indices.as_ref(), ignored_index_names)
            .await
    }

    #[instrument(level = "trace", skip_all)]
    pub(crate) async fn scalar_index_info_for_segments_ignoring(
        &self,
        indices: &[IndexMetadata],
        ignored_index_names: &HashSet<String>,
    ) -> Result<ScalarIndexInfo> {
        self.scalar_index_info_with_plugins(indices, ignored_index_names, IndexDetails::get_plugin)
            .await
    }

    // Production passes `IndexDetails::get_plugin`. Tests can inject a lookup
    // while keeping the process-wide registry shared across tests.
    pub(crate) async fn scalar_index_info_with_plugins(
        &self,
        indices: &[IndexMetadata],
        ignored_index_names: &HashSet<String>,
        plugin_for: impl Fn(&IndexDetails) -> Result<&dyn ScalarIndexPlugin>,
    ) -> Result<ScalarIndexInfo> {
        self.build_scalar_index_info(
            indices,
            ignored_index_names,
            plugin_for,
            None,
            ScalarIndexPlanning::Query(None),
        )
        .await
    }

    async fn build_scalar_index_info(
        &self,
        indices: &[IndexMetadata],
        ignored_index_names: &HashSet<String>,
        plugin_for: impl Fn(&IndexDetails) -> Result<&dyn ScalarIndexPlugin>,
        filter: Option<&Expr>,
        planning: ScalarIndexPlanning<'_>,
    ) -> Result<ScalarIndexInfo> {
        let metadata_only = matches!(planning, ScalarIndexPlanning::MetadataOnly);
        let schema = self.schema();
        // Legacy V1 scans materialize index results in `MaterializeIndexExec`,
        // which panics on the `AtLeast` result a planner's search may return.
        let registers_planners = self.manifest.data_storage_format.lance_file_format()
            != lance_file::version::ConcreteFileVersion::V1;
        let mut planners = BTreeMap::new();
        // (column, index_name) → union of every contributing IndexMetadata's
        // fragment_bitmap. Multiple entries can land here for delta-merged
        // indices that share a name. We only insert when every contributing
        // entry has a bitmap; if any are missing, we leave the entry absent
        // so the optimizer treats coverage as unknown.
        let mut fragment_bitmaps: HashMap<(String, String), Option<RoaringBitmap>> = HashMap::new();
        // Single-key parsers are resolved after this loop, together with the
        // other segments registered under the same name, because a search opens
        // every segment of the name a parser reports and asks all of them.
        let mut pending_parsers = Vec::new();
        let live = self.load_fragment_bitmap().await?;
        for index in indices {
            if ignored_index_names.contains(&index.name) {
                continue;
            }
            let input_fields = match input_field_ids(index) {
                Ok(fields) => fields,
                Err(error) => {
                    log::warn!("Skipping index '{}': {error}", index.name);
                    continue;
                }
            };
            if input_fields.len() > 1 && !registers_planners {
                continue;
            }

            // Dropping one uncertain segment could select a different parser or
            // give a logical index a misleading partial coverage bitmap.
            if metadata_only && (index.index_details.is_none() || index.fragment_bitmap.is_none()) {
                return Ok(ScalarIndexInfo::default());
            }

            // Only include indices with non-empty fragment bitmaps: a search needs a
            // segment that covers a fragment of the dataset.
            let has_non_empty_bitmap = index
                .fragment_bitmap
                .as_ref()
                .is_some_and(|bitmap| !bitmap.is_empty() && !(bitmap & live.as_ref()).is_empty());

            // Dependencies and carried columns do not add query inputs.
            if input_fields.is_empty() || !has_non_empty_bitmap {
                continue;
            }
            let keyed_columns = input_fields
                .iter()
                .map(|&field_id| {
                    schema.field_by_id(field_id).ok_or_else(|| {
                        Error::internal(format!(
                            "Index referenced a field with id {field_id} which did not exist in the schema"
                        ))
                    })
                })
                .collect::<Result<Vec<&Field>>>()?;
            let keys = keyed_columns
                .iter()
                .map(|field| {
                    // Build the full field path for nested fields
                    let field_path = if let Some(ancestors) = schema.field_ancestry_by_id(field.id)
                    {
                        let field_refs: Vec<&str> =
                            ancestors.iter().map(|f| f.name.as_str()).collect();
                        lance_core::datatypes::format_field_path(&field_refs)
                    } else {
                        field.name.clone()
                    };
                    ArrowField::new(field_path, field.data_type(), field.nullable)
                })
                .collect::<Fields>();
            let field_path = keys[0].name().clone();

            let mut index_details = IndexDetails(match index.index_details.as_ref() {
                Some(d) if scalar::inverted::has_blank_inverted_details(d) => d.clone(),
                Some(_) => fetch_index_details(self, &field_path, index).await?,
                None => {
                    Box::pin(scalar::infer_scalar_index_details(self, &field_path, index)).await?
                }
            });
            if index_details.is_vector() {
                continue;
            }
            // A list-element index finds its key fields by ID; plan with the
            // names they have now, or not at all if one is gone or changed.
            if list_element::is_list_element(&index_details.0) {
                match list_element::bind_key_fields(keyed_columns[0], &index_details.0) {
                    Ok(Some(bound)) => index_details = IndexDetails(Arc::new(bound)),
                    Ok(None) => {
                        log::warn!(
                            "Skipping index '{}' on column '{}': a key field was dropped or \
                             changed type since it was built. Queries on this column will \
                             fall back to a full scan; drop and recreate the index.",
                            index.name,
                            field_path,
                        );
                        continue;
                    }
                    Err(err) => {
                        log::warn!(
                            "Skipping index '{}' on column '{}': {err}. Queries on this column \
                             will fall back to a full scan.",
                            index.name,
                            field_path,
                        );
                        continue;
                    }
                }
            }

            let plugin = match plugin_for(&index_details) {
                Ok(plugin) => plugin,
                Err(e) => {
                    log::warn!(
                        "Skipping index '{}' on column '{}': {}. \
                         Queries on this column will fall back to a full scan.",
                        index.name,
                        field_path,
                        e
                    );
                    continue;
                }
            };
            if keys.len() > 1 {
                if !planners.contains_key(&index.name) {
                    let planner = plugin.new_planner(index.name.clone(), &index_details.0, &keys);
                    let Some(planner) = planner else {
                        continue;
                    };
                    planners.insert(index.name.clone(), planner);
                }
                union_fragment_bitmap(&mut fragment_bitmaps, &field_path, index);
            } else {
                let parser = plugin.new_query_parser(index.name.clone(), &index_details.0);
                if metadata_only
                    && parser.is_none()
                    && plugin.query_domain_recovery_support(&index_details.0) != Some(false)
                {
                    return Ok(ScalarIndexInfo::default());
                }
                let domain = plugin.recorded_query_domain(
                    &index_details.0,
                    u32::try_from(index.index_version).unwrap_or(0),
                );
                pending_parsers.push(PendingQueryParser {
                    field_path,
                    column_type: keys[0].data_type().clone(),
                    index,
                    index_details,
                    parser,
                    domain,
                });
            }
        }
        let Some(indexed_fields) = resolve_query_parsers(
            self,
            &plugin_for,
            pending_parsers,
            filter,
            planning,
            &mut fragment_bitmaps,
        )
        .await?
        else {
            return Ok(ScalarIndexInfo::default());
        };
        let mut index_info_map = HashMap::with_capacity(indexed_fields.len());
        for indexed_field in indexed_fields {
            // Need to wrap in an option here because we know that only one of and_modify and or_insert will be called
            // but the rust compiler does not.
            let mut parser = Some(indexed_field.1.1);
            let parser = &mut parser;
            index_info_map
                .entry(indexed_field.0)
                .and_modify(|existing: &mut (DataType, Box<MultiQueryParser>)| {
                    // If there are two indices on the same column, they must have the same type
                    debug_assert_eq!(existing.0, indexed_field.1.0);

                    existing.1.add(parser.take().unwrap());
                })
                .or_insert_with(|| {
                    (
                        indexed_field.1.0,
                        Box::new(MultiQueryParser::single(parser.take().unwrap())),
                    )
                });
        }
        // Drop entries we couldn't pin to a known bitmap.
        let fragment_bitmaps: HashMap<(String, String), Arc<RoaringBitmap>> = fragment_bitmaps
            .into_iter()
            .filter_map(|(k, v)| v.map(|bm| (k, Arc::new(bm))))
            .collect();
        // A column with several indices uses coverage to choose between them.
        for ((column, index_name), fragment_bitmap) in &fragment_bitmaps {
            if let Some((_, parser)) = index_info_map.get_mut(column) {
                parser.set_fragment_bitmap(index_name.clone(), fragment_bitmap.clone());
            }
        }
        Ok(ScalarIndexInfo {
            indexed_columns: index_info_map,
            fragment_bitmaps,
            planners: planners.into_values().collect(),
        })
    }

    /// The segment's metadata for the given purpose. A query sees the derived
    /// listing only. Maintenance also reaches a registered segment the tagged
    /// reader left out of the listing (its coverage was withdrawn by an
    /// in-place rewrite, or its translation cannot be honored): it gets the
    /// stored metadata and opens the segment as contributing nothing, to
    /// rebuild or replace it.
    pub(crate) async fn load_index_with_purpose(
        &self,
        uuid: &Uuid,
        purpose: frag_reuse::OpenPurpose,
    ) -> Result<Option<IndexMetadata>> {
        if let Some(index) = self
            .load_indices()
            .await?
            .iter()
            .find(|idx| idx.uuid == *uuid)
        {
            let mut index = index.clone();
            self.verify_fts_coverage(std::slice::from_mut(&mut index))
                .await?;
            return Ok(Some(index));
        }
        if purpose == frag_reuse::OpenPurpose::Query {
            return Ok(None);
        }
        Ok(load_all_indices(self)
            .await?
            .iter()
            .find(|idx| idx.uuid == *uuid && !is_system_index(idx) && index_is_usable(idx))
            .cloned())
    }

    pub(crate) async fn open_generic_index_with_purpose(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
        purpose: frag_reuse::OpenPurpose,
    ) -> Result<Arc<dyn Index>> {
        // Checking for cache existence is cheap so we just check the vector caches.
        // Scalar indices cache themselves inside `open_scalar_index` (the cache
        // key is a plugin detail), so there is no cheap scalar check here.
        let frag_reuse_uuid = v0_frag_reuse_cache_id(self).await;

        // Portable state is looked up after resolving the segment's physical
        // location and current remapping below. A UUID-only probe cannot check
        // either, and must not bypass the current segment's visibility rules.
        // Fallback: in-memory cache for legacy indices.
        let vector_cache_key = LegacyVectorIndexCacheKey::new(uuid, frag_reuse_uuid.as_ref());
        if let Some(cached) = self.index_cache.get_with_key(&vector_cache_key).await {
            return Ok(cached.0.clone().as_index());
        }

        let frag_reuse_cache_key = FragReuseIndexCacheKey::new(uuid, frag_reuse_uuid.as_ref());
        if let Some(index) = self.index_cache.get_with_key(&frag_reuse_cache_key).await {
            return Ok(Arc::new(CompactFragReuseIndexHandle(index)).as_index());
        }

        // Sometimes we want to open an index and we don't care if it is a scalar or vector index.
        // For example, we might want to get statistics for an index, regardless of type.
        //
        // We determine if this is a vector index by checking if INDEX_FILE_NAME exists in the
        // file list (available since file sizes tracking was added). If the file list is not
        // available (older indices), we fall back to checking file existence via HEAD request.
        let index_meta = self
            .load_index_with_purpose(uuid, purpose)
            .await?
            .ok_or_else(|| Error::index(format!("Index with id {} does not exist", uuid)))?;

        let is_vector_index = self.is_vector_index_segment(&index_meta).await?;

        if is_vector_index {
            let index = self
                .open_vector_index_from_metadata_with_purpose(column, &index_meta, metrics, purpose)
                .await?;
            Ok(index.as_index())
        } else {
            let index = self
                .open_scalar_index_with_purpose(column, uuid, metrics, purpose)
                .await?;
            Ok(index.as_index())
        }
    }

    /// Determine whether an index segment is a vector index.
    ///
    /// Declared type first, and the legacy file name only for segments that
    /// predate details: an index awaiting training declares itself a vector
    /// index and has no file, so a file-based answer would send it to the
    /// scalar reader.
    pub(super) async fn is_vector_index_segment(&self, index_meta: &IndexMetadata) -> Result<bool> {
        if index_meta.index_details.is_some() {
            Ok(segment_has_vector_details(index_meta))
        } else if let Some(files) = &index_meta.files {
            Ok(files.iter().any(|f| f.path == INDEX_FILE_NAME))
        } else {
            self.legacy_index_has_file(index_meta, &[INDEX_FILE_NAME])
                .await
        }
    }

    /// Probe a legacy segment without a file inventory in its own base store.
    pub(super) async fn legacy_index_has_file(
        &self,
        segment: &IndexMetadata,
        names: &[&str],
    ) -> Result<bool> {
        let directory = self
            .indice_files_dir(segment)?
            .join(segment.uuid.to_string());
        let store = self.storage_for_index(segment).await?;
        for name in names {
            if store.exists(&directory.clone().join(*name)).await? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    #[instrument(level = "debug", skip_all)]
    pub(crate) async fn open_scalar_index_with_purpose(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
        purpose: frag_reuse::OpenPurpose,
    ) -> Result<Arc<dyn ScalarIndex>> {
        // Caching (including the choice of in-memory vs. serializable state) is
        // a plugin implementation detail handled inside `scalar::open_scalar_index`.
        let index_meta = self
            .load_index_with_purpose(uuid, purpose)
            .await?
            .ok_or_else(|| Error::index(format!("Index with id {} does not exist", uuid)))?;

        scalar::open_scalar_index_with_plan(self, column, &index_meta, None, purpose, metrics).await
    }

    pub(crate) async fn open_vector_index_with_purpose(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
        purpose: frag_reuse::OpenPurpose,
    ) -> Result<Arc<dyn VectorIndex>> {
        let index_meta = self
            .load_index_with_purpose(uuid, purpose)
            .await?
            .ok_or_else(|| Error::index(format!("Index with id {} does not exist", uuid)))?;
        self.open_vector_index_from_metadata_with_purpose(column, &index_meta, metrics, purpose)
            .await
    }

    pub(crate) async fn open_vector_index_from_metadata_with_purpose(
        &self,
        column: &str,
        index_meta: &IndexMetadata,
        metrics: &dyn MetricsCollector,
        purpose: frag_reuse::OpenPurpose,
    ) -> Result<Arc<dyn VectorIndex>> {
        self.open_vector_index_from_metadata_with_plan(column, index_meta, None, purpose, metrics)
            .await
    }

    pub(crate) async fn open_vector_index_from_metadata_with_purpose_and_schedulers(
        &self,
        column: &str,
        index_meta: &IndexMetadata,
        metrics: &dyn MetricsCollector,
        purpose: frag_reuse::OpenPurpose,
        shared_schedulers: Option<&VectorOpenSchedulers>,
    ) -> Result<Arc<dyn VectorIndex>> {
        self.open_vector_index_from_metadata_with_plan_inner(
            column,
            index_meta,
            None,
            purpose,
            metrics,
            false,
            shared_schedulers,
            false,
            None,
        )
        .await
    }

    /// Query-path open that reuses a live reconstructed `Arc<dyn VectorIndex>`
    /// handle cached on this [`Dataset`] snapshot, avoiding per-query
    /// `ScanScheduler` spawning and file reopening on warm searches.
    pub(crate) async fn open_vector_index_for_query(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn VectorIndex>> {
        let index_meta = self
            .load_index_with_purpose(uuid, frag_reuse::OpenPurpose::Query)
            .await?
            .ok_or_else(|| Error::index(format!("Index with id {} does not exist", uuid)))?;
        self.open_vector_index_from_metadata_for_query(column, &index_meta, metrics)
            .await
    }

    pub(crate) async fn open_vector_index_from_metadata_for_query(
        &self,
        column: &str,
        index_meta: &IndexMetadata,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn VectorIndex>> {
        self.open_vector_index_from_metadata_with_plan_inner(
            column,
            index_meta,
            None,
            frag_reuse::OpenPurpose::Query,
            metrics,
            true,
            None,
            false,
            None,
        )
        .await
    }

    /// Query-path open that shares one `ScanScheduler` per resolved object
    /// store across segments in a batch open. Callers must flush
    /// `shared_schedulers` once after the open phase finishes so open I/O is
    /// attributed once rather than per segment.
    pub(crate) async fn open_vector_index_from_metadata_for_query_with_schedulers(
        &self,
        column: &str,
        index_meta: &IndexMetadata,
        metrics: &dyn MetricsCollector,
        shared_schedulers: Option<&VectorOpenSchedulers>,
    ) -> Result<Arc<dyn VectorIndex>> {
        self.open_vector_index_from_metadata_with_plan_inner(
            column,
            index_meta,
            None,
            frag_reuse::OpenPurpose::Query,
            metrics,
            true,
            shared_schedulers,
            false,
            None,
        )
        .await
    }

    /// [`Self::open_vector_index_from_metadata`] with the reuse translation
    /// settled by the caller: `staged` is the plan of a segment the manifest
    /// does not list (its merge planned it), `None` looks the segment up in
    /// the snapshot plan.
    pub(crate) async fn open_vector_index_from_metadata_with_plan(
        &self,
        column: &str,
        index_meta: &IndexMetadata,
        staged: Option<&frag_reuse::SegmentRemappingPlan>,
        purpose: frag_reuse::OpenPurpose,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn VectorIndex>> {
        self.open_vector_index_from_metadata_with_plan_inner(
            column, index_meta, staged, purpose, metrics, false, None, false, None,
        )
        .await
    }

    /// Compatibility-only full-open fallback used by Tier 2 of
    /// `commit_existing_index_segments` and the `validate_committed_vector_segments`
    /// commit hook when lightweight header probing cannot prove equivalence.
    ///
    /// Suppresses all `index_cache` / `metadata_cache` admissions and
    /// unconditionally disables resident-column loads (even if
    /// `LANCE_RQ_RESIDENT_COLUMNS=on` is set in the environment), while running
    /// fallible quantizer validation before type erasure and reusing any
    /// per-decision [`frag_reuse::CompatibilityFriSession`].
    pub(crate) async fn open_vector_index_from_metadata_for_compatibility(
        &self,
        column: &str,
        index_meta: &IndexMetadata,
        staged: Option<&frag_reuse::SegmentRemappingPlan>,
        fri_session: Option<&frag_reuse::CompatibilityFriSession>,
    ) -> Result<Arc<dyn VectorIndex>> {
        self.index_cache
            .without_admission(self.open_vector_index_from_metadata_with_plan_inner(
                column,
                index_meta,
                staged,
                frag_reuse::OpenPurpose::Maintenance,
                &NoOpMetricsCollector,
                false,
                None,
                true,
                fri_session,
            ))
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn open_vector_index_from_metadata_with_plan_inner(
        &self,
        column: &str,
        index_meta: &IndexMetadata,
        staged: Option<&frag_reuse::SegmentRemappingPlan>,
        purpose: frag_reuse::OpenPurpose,
        metrics: &dyn MetricsCollector,
        reuse_live: bool,
        shared_schedulers: Option<&VectorOpenSchedulers>,
        compatibility_mode: bool,
        fri_session: Option<&frag_reuse::CompatibilityFriSession>,
    ) -> Result<Arc<dyn VectorIndex>> {
        if !index_meta.local_fragment_aliases.is_empty() {
            return Err(Error::not_supported(format!(
                "Vector segment {} stores provisional fragment ids",
                index_meta.uuid
            )));
        }
        let uuid = &index_meta.uuid;
        let can_reuse_live = reuse_live
            && purpose == frag_reuse::OpenPurpose::Query
            && staged.is_none()
            && self.index_cache.capacity_bytes() != Some(0);
        let live_key = OpenedVectorIndexKey {
            uuid: *uuid,
            base_id: index_meta.base_id,
        };
        if can_reuse_live {
            let env = OpenedVectorIndexEnvKey::current();
            let manifest_ptr = Arc::as_ptr(&self.manifest) as usize;
            let manifest_version = self.manifest.version;
            let storage_ptr = Arc::as_ptr(&self.table_state.storage) as usize;
            let session_ptr = Arc::as_ptr(&self.session) as usize;
            let index_cache_ptr = Arc::as_ptr(&self.index_cache) as usize;
            let stale = {
                let guard = self
                    .opened_vector_indices
                    .read()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(cached) = guard.by_key.get(&live_key) {
                    if cached.is_live()
                        && cached.manifest_ptr == manifest_ptr
                        && cached.manifest_version == manifest_version
                        && cached.storage_ptr == storage_ptr
                        && cached.session_ptr == session_ptr
                        && cached.index_cache_ptr == index_cache_ptr
                        && cached.env == env
                        && let Some(index) = cached.index.upgrade()
                    {
                        return Ok(index);
                    }
                    true
                } else {
                    false
                }
            };
            if stale {
                let mut guard = self
                    .opened_vector_indices
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                guard.by_key.remove(&live_key);
            }
        }
        // Box the cold/reconstruct path so callers keep small async state
        // machines and the warm live-cache hit above stays zero-allocation.
        Box::pin(self.open_vector_index_from_metadata_slow(
            column,
            index_meta,
            staged,
            purpose,
            metrics,
            can_reuse_live,
            live_key,
            shared_schedulers,
            compatibility_mode,
            fri_session,
            true,
            false,
        ))
        .await
    }

    /// Open a vector index segment for background compaction/remap without
    /// admitting state, partitions, resident columns, or live handles into
    /// foreground caches, and without reading/promoting disk-backed cache tiers.
    /// Already RAM-resident `IvfIndexState` entries are still reused cleanly.
    pub(crate) async fn open_vector_index_without_cache_admission(
        &self,
        column: &str,
        index_meta: &IndexMetadata,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn VectorIndex>> {
        if !index_meta.local_fragment_aliases.is_empty() {
            return Err(Error::not_supported(format!(
                "Vector segment {} stores provisional fragment ids",
                index_meta.uuid
            )));
        }
        let live_key = OpenedVectorIndexKey {
            uuid: index_meta.uuid,
            base_id: index_meta.base_id,
        };
        Box::pin(self.open_vector_index_from_metadata_slow(
            column,
            index_meta,
            None,
            frag_reuse::OpenPurpose::Query,
            metrics,
            false,
            live_key,
            None,
            false,
            None,
            false,
            false,
        ))
        .await
    }

    /// Open a single vector index segment strictly for maintenance inspection
    /// (Tier-2 fallback). Bypasses and never promotes or admits into
    /// `Session.index_cache` or `metadata_cache`, disables IVF_RQ resident
    /// column loading, and eagerly validates quantizer metadata at open time.
    pub(crate) async fn open_vector_index_from_metadata_for_inspection(
        &self,
        column: &str,
        index_meta: &IndexMetadata,
        staged: Option<&frag_reuse::SegmentRemappingPlan>,
        purpose: frag_reuse::OpenPurpose,
    ) -> Result<Arc<dyn VectorIndex>> {
        self.open_vector_index_from_metadata_for_inspection_in_session(
            column, index_meta, staged, purpose, None,
        )
        .await
    }

    /// Like [`Self::open_vector_index_from_metadata_for_inspection`], reusing a
    /// per-decision [`frag_reuse::CompatibilityFriSession`] so Tier-2 fallback
    /// opens on a cold v1 FRI snapshot share the snapshot-wide `FriQueryPlan`
    /// without admitting into `Session.index_cache`.
    pub(crate) async fn open_vector_index_from_metadata_for_inspection_in_session(
        &self,
        column: &str,
        index_meta: &IndexMetadata,
        staged: Option<&frag_reuse::SegmentRemappingPlan>,
        purpose: frag_reuse::OpenPurpose,
        fri_session: Option<&frag_reuse::CompatibilityFriSession>,
    ) -> Result<Arc<dyn VectorIndex>> {
        if !index_meta.local_fragment_aliases.is_empty() {
            return Err(Error::not_supported(format!(
                "Vector segment {} stores provisional fragment ids",
                index_meta.uuid
            )));
        }
        let live_key = OpenedVectorIndexKey {
            uuid: index_meta.uuid,
            base_id: index_meta.base_id,
        };
        Box::pin(self.open_vector_index_from_metadata_slow(
            column,
            index_meta,
            staged,
            purpose,
            &NoOpMetricsCollector,
            false,
            live_key,
            None,
            false,
            fri_session,
            false,
            true,
        ))
        .await
    }

    /// Load all maintenance-visible segment metadatas for a logical vector
    /// index in manifest order, validating non-emptiness and column ownership.
    ///
    /// Callers that preserve exact `open_logical_vector_index_for_maintenance`
    /// error precedence should run physical openability checks on every segment
    /// before calling `vector::vector_segments_are_address_domain(metadatas.iter())`.
    pub(crate) async fn load_logical_vector_segment_metadatas_for_maintenance(
        &self,
        column: &str,
        name: &str,
    ) -> Result<Vec<IndexMetadata>> {
        // Every segment of the name the manifest registers, each with the
        // metadata its open sees: the listed one (derived coverage) for a
        // listed segment, the stored one for a segment the reader excludes.
        let registered: Vec<Uuid> = load_all_indices(self)
            .await?
            .iter()
            .filter(|metadata| {
                metadata.name == name && !is_system_index(metadata) && index_is_usable(metadata)
            })
            .map(|metadata| metadata.uuid)
            .collect();
        let mut metadatas = Vec::with_capacity(registered.len());
        for uuid in registered {
            if let Some(metadata) = self
                .load_index_with_purpose(&uuid, frag_reuse::OpenPurpose::Maintenance)
                .await?
            {
                metadatas.push(metadata);
            }
        }
        if metadatas.is_empty() {
            return Err(Error::index_not_found(format!("name={name}")));
        }
        let field_id = self.schema().field_id(column)?;
        if let Some(invalid_metadata) = metadatas
            .iter()
            .find(|metadata| metadata.fields.first() != Some(&field_id))
        {
            return Err(Error::invalid_input(format!(
                "Logical vector index '{}' contains segment {} that does not belong to column '{}'",
                name, invalid_metadata.uuid, column
            )));
        }
        Ok(metadatas)
    }

    /// Probe compact physical descriptors for every maintenance-visible segment
    /// of a logical vector index in manifest order, then validate the group's
    /// row-identity domain, preserving `open_logical_vector_index_for_maintenance`
    /// error ordering without retaining O(N) live `VectorIndex` handles.
    pub(crate) async fn probe_logical_vector_descriptors_for_maintenance(
        &self,
        column: &str,
        name: &str,
    ) -> Result<
        Vec<(
            IndexMetadata,
            vector::ivf::descriptor::PhysicalVectorSegmentDescriptor,
        )>,
    > {
        let metadatas = self
            .load_logical_vector_segment_metadatas_for_maintenance(column, name)
            .await?;
        let mut pairs = Vec::with_capacity(metadatas.len());
        for metadata in metadatas {
            let descriptor = vector::ivf::descriptor::probe_vector_segment_descriptor(
                self,
                column,
                &metadata,
                None,
                frag_reuse::OpenPurpose::Maintenance,
            )
            .await?;
            pairs.push((metadata, descriptor));
        }
        vector::vector_segments_are_address_domain(pairs.iter().map(|(metadata, _)| metadata))?;
        Ok(pairs)
    }

    #[allow(clippy::too_many_arguments)]
    async fn open_vector_index_from_metadata_slow(
        &self,
        column: &str,
        index_meta: &IndexMetadata,
        staged: Option<&frag_reuse::SegmentRemappingPlan>,
        purpose: frag_reuse::OpenPurpose,
        metrics: &dyn MetricsCollector,
        can_reuse_live: bool,
        live_key: OpenedVectorIndexKey,
        shared_schedulers: Option<&VectorOpenSchedulers>,
        compatibility_mode: bool,
        fri_session: Option<&frag_reuse::CompatibilityFriSession>,
        admit_to_cache: bool,
        inspection_only: bool,
    ) -> Result<Arc<dyn VectorIndex>> {
        let uuid = &index_meta.uuid;
        let storage = self.storage_for_index(index_meta).await?;
        let index_dir = self.indice_files_dir(index_meta)?;
        let index_file = index_dir
            .clone()
            .join(uuid.to_string())
            .join(INDEX_FILE_NAME);
        // Hold the shared allocation before cache accesses can evict it.
        // The handle is dropped if this index does not use resident columns.
        // Physical file keys also let shallow clones share immutable columns.
        // Translated partitions remain scoped to the dataset and FRI below.
        let file_cache = self.session.index_cache.with_key_prefix("ivf-file");
        let aux_key = aux_file_key(&storage, &index_dir, uuid);
        let resident_columns_probe = ResidentColumns::shared(&aux_key);
        let resident_columns_handle = admit_to_cache.then(|| resident_columns_probe.clone());
        let file_cache_for_live = file_cache.clone();
        // What the session declares about the index, for whichever IVF open
        // or reconstruction below runs, and where a reconstruction adds the
        // I/O of a resident store load.
        let owner = lance_core::cache::CacheEntryOwner {
            collection: self.index_cache.index_collection(&index_meta.name),
            segment: lance_core::cache::InternalCacheKey::from_bytes(*uuid.as_bytes()),
            version: self.version_id(),
        };
        // An inspection adds no I/O to the query, so it reports no timings either.
        let open_timings = metrics
            .io_stats()
            .filter(|_| !inspection_only)
            .map(|io_stats| Arc::new(OpenReadTimings::new(io_stats.recorder())));
        let open_context = IvfOpenContext {
            rabit_scan_factory: self.session.rabit_scan_factory.clone(),
            origin_latency_hint: self.session.index_origin_latency(),
            resident_columns: if admit_to_cache {
                self.session.index_resident_columns()
            } else {
                ResidentColumnsSetting::Off
            },
            request_planner: self.session.ivf_request_planner().cloned(),
            file_cache: admit_to_cache.then_some(file_cache),
            file_owner: (admit_to_cache && index_meta.base_id.is_none()).then_some(owner),
            resident_columns_handle,
            io_stats: metrics.io_stats(),
            open_timings: open_timings.clone(),
            disable_resident_columns: compatibility_mode || !admit_to_cache,
            validate_quantizer_at_open: compatibility_mode || inspection_only,
        };
        let no_meta_cache = LanceCache::no_cache();
        let file_metadata_cache = if compatibility_mode || !admit_to_cache {
            &no_meta_cache
        } else {
            self.table_state.metadata_cache.as_ref()
        };
        // Snapshot listings and remapping metadata can be read when warming a
        // segment, but charging each new snapshot would accumulate entries that
        // cannot be reclaimed with the retired segment.
        let resolved = if admit_to_cache {
            self.index_cache
                .without_admission_during_prewarm(frag_reuse::open_row_id_remapping_with_session(
                    self,
                    index_meta,
                    staged,
                    purpose,
                    metrics,
                    fri_session,
                ))
                .await?
        } else {
            self.index_cache
                .without_admission(frag_reuse::open_row_id_remapping_with_session(
                    self,
                    index_meta,
                    staged,
                    purpose,
                    metrics,
                    fri_session,
                ))
                .await?
        };
        // Portable file state is independent of this mapping. Legacy live
        // indices and decoded partitions still use the resolved translation
        // identity, including the current v0 history or tagged fingerprint.
        let frag_reuse_uuid = frag_reuse::fri_cache_id(&resolved).copied();
        let query_cache = frag_reuse::scoped_index_cache(self, &resolved);
        let state_cache = self.index_cache.with_index_owner(owner);
        let remapping = resolved.map(|(_, remapping)| remapping);

        let state_key = state_cache.prepare_key(IvfIndexStateCacheKey::new(
            uuid,
            &storage.store_prefix,
            index_file.as_ref(),
        ));
        let cache_key = LegacyVectorIndexCacheKey::new(uuid, frag_reuse_uuid.as_ref());
        let cached_state = if inspection_only {
            None
        } else if admit_to_cache {
            state_cache.get_with_key(&state_key).await
        } else {
            state_cache.get_resident_with_key(&state_key).await
        };
        let ticket = if !inspection_only && cached_state.is_none() {
            let legacy_hit = if admit_to_cache {
                self.index_cache.get_with_key(&cache_key).await
            } else {
                self.index_cache.get_resident_with_key(&cache_key).await
            };
            if let Some(cached) = legacy_hit {
                return Ok(cached.0.clone());
            }
            // A legacy and a current IVF index can declare the same index type.
            // Coordinate the miss before reading the file to discover its format.
            if can_reuse_live && admit_to_cache {
                state_key
                    .precomputed_key(state_cache.namespace())
                    .map(|key| self.session.vector_index_opens.ticket(key))
            } else {
                None
            }
        } else {
            None
        };
        let mut opening = match ticket.as_ref() {
            Some(ticket) => Some(ticket.state.lock().await),
            None => None,
        };
        let (cached_state, state_admitted) = match opening.as_deref() {
            Some(VectorIndexOpenState::Legacy) => {
                drop(opening.take());
                (None, false)
            }
            Some(state) => {
                // Another caller can populate the cache between our miss and lock.
                let entry = state_cache.get_with_key(&state_key).await;
                let is_admitted = entry.is_some();
                let entry = entry.or_else(|| match state {
                    VectorIndexOpenState::Portable(state) => Some(state.clone()),
                    _ => None,
                });
                (entry, is_admitted)
            }
            None => (cached_state, admit_to_cache),
        };
        if let Some(entry) = cached_state {
            drop(opening);
            drop(ticket);
            log::debug!("Found IvfIndexState in cache uuid: {}", uuid);
            let partition_cache = if admit_to_cache {
                query_cache
                    .for_index(uuid, frag_reuse_uuid.as_ref())
                    .with_index_owner(owner)
            } else {
                LanceCache::no_cache()
            };
            let index = entry
                .state
                .reconstruct(
                    storage,
                    file_metadata_cache,
                    partition_cache,
                    remapping,
                    open_context,
                )
                .await?;
            if can_reuse_live && admit_to_cache {
                self.record_live_vector_index(
                    live_key,
                    &index,
                    &entry,
                    state_admitted,
                    &resident_columns_probe,
                    &file_cache_for_live,
                    &aux_key,
                )
                .await;
            }
            return Ok(index);
        }

        if ticket.is_some()
            && let Some(cached) = self.index_cache.get_with_key(&cache_key).await
        {
            return Ok(cached.0.clone());
        }

        let prepare_start = Instant::now();
        let file_sizes = index_meta.file_size_map();
        let file_metadata_sizes = index_meta.file_metadata_size_map();

        // Namespace the index cache by the UUID of the index. v2+ partition
        // entries are store-free and remain reusable across object-store
        // generations alongside their serializable state.
        let index_cache = if admit_to_cache {
            query_cache
                .for_index(uuid, frag_reuse_uuid.as_ref())
                .with_index_owner(owner)
        } else {
            LanceCache::no_cache()
        };

        // Extract the cacheable state before type-erasing to Arc<dyn VectorIndex>.
        fn wrap_ivf<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
            ivf: IVFIndex<S, Q>,
            admit_to_cache: bool,
        ) -> (Arc<dyn VectorIndex>, Option<IvfStateEntryBox>) {
            let entry = admit_to_cache.then(|| ivf.to_state_entry());
            (Arc::new(ivf), entry)
        }

        const INDEX_FULL_READ_MAX_BYTES: u64 = 16 * 1024 * 1024;
        const AUX_DEFAULT_METADATA_READ_BYTES: u64 = 512 * 1024;
        const AUX_METADATA_SLACK_BYTES: u64 = 128 * 1024;

        let scheduler_config = SchedulerConfig::max_bandwidth(&storage);
        let io_buffer_size = scheduler_config.io_buffer_size_bytes;
        let bound_read_size = |bytes: u64| -> Option<usize> {
            let bounded = if io_buffer_size > 0 {
                bytes.min(io_buffer_size)
            } else {
                bytes
            };
            usize::try_from(bounded).ok().filter(|&n| n > 0)
        };

        let scheduler = match shared_schedulers {
            Some(shared) => shared.scheduler_for(&storage).await,
            None => ScanScheduler::new(storage.clone(), scheduler_config),
        };
        let index_known_size = file_sizes.get(INDEX_FILE_NAME).copied();
        let index_can_dispatch = index_known_size.is_none_or(|s| s >= FOOTER_LEN as u64);
        let index_cached_size = index_known_size
            .map(CachedFileSize::new)
            .unwrap_or_else(CachedFileSize::unknown);
        let index_meta_read_size: Option<usize> = match index_known_size {
            Some(size) if size >= FOOTER_LEN as u64 => {
                let target = if size <= INDEX_FULL_READ_MAX_BYTES {
                    size
                } else if let Some(&meta_size) = file_metadata_sizes.get(INDEX_FILE_NAME)
                    && meta_size >= FOOTER_LEN as u64
                    && meta_size <= size
                {
                    meta_size
                } else {
                    (storage.block_size() as u64)
                        .max(FOOTER_LEN as u64)
                        .min(size)
                };
                bound_read_size(target.max(FOOTER_LEN as u64).min(size))
            }
            None if storage.block_size() < FOOTER_LEN => bound_read_size(FOOTER_LEN as u64),
            _ => None,
        };

        let aux_file = index_dir
            .clone()
            .join(uuid.to_string())
            .join(INDEX_AUXILIARY_FILE_NAME);
        let aux_known_size = file_sizes.get(INDEX_AUXILIARY_FILE_NAME).copied();
        let aux_meta_read_size = |known_size: Option<u64>| -> Option<usize> {
            match known_size {
                Some(size) if size >= FOOTER_LEN as u64 => {
                    let valid_hint = file_metadata_sizes
                        .get(INDEX_AUXILIARY_FILE_NAME)
                        .copied()
                        .filter(|&meta_size| {
                            meta_size >= FOOTER_LEN as u64
                                && meta_size <= size
                                && (io_buffer_size == 0 || meta_size <= io_buffer_size)
                        });
                    let target = match valid_hint {
                        Some(meta_size) => {
                            meta_size.saturating_add(AUX_METADATA_SLACK_BYTES).min(size)
                        }
                        None => AUX_DEFAULT_METADATA_READ_BYTES.min(size),
                    };
                    bound_read_size(target.max(FOOTER_LEN as u64).min(size))
                }
                None => bound_read_size(AUX_DEFAULT_METADATA_READ_BYTES),
                _ => None,
            }
        };
        let open_aux_reader = |known_size: Option<u64>| {
            let scheduler = scheduler.clone();
            let aux_file = aux_file.clone();
            let read_size = aux_meta_read_size(known_size);
            let open_timings = open_timings.clone();
            let cached_size = known_size
                .map(CachedFileSize::new)
                .unwrap_or_else(CachedFileSize::unknown);
            async move {
                let mut file_scheduler = scheduler.open_file(&aux_file, &cached_size).await?;
                if let Some(bytes) = read_size {
                    file_scheduler = file_scheduler.with_metadata_read_size(bytes)?;
                }
                if let Some(open_timings) = open_timings {
                    file_scheduler = file_scheduler.with_io_stats(open_timings);
                }
                FileReader::try_open(
                    file_scheduler,
                    None,
                    Default::default(),
                    file_metadata_cache,
                    FileReaderOptions::default(),
                )
                .await
            }
        };

        let index_scheduler = scheduler.clone();
        let open_index_dispatch = async {
            let mut file_scheduler = index_scheduler
                .open_file(&index_file, &index_cached_size)
                .await?;
            if let Some(bytes) = index_meta_read_size {
                file_scheduler = file_scheduler.with_metadata_read_size(bytes)?;
            }
            if let Some(open_timings) = &open_timings {
                file_scheduler = file_scheduler.with_io_stats(open_timings.clone());
            }
            FileReader::try_open_for_dispatch(
                file_scheduler,
                None,
                Default::default(),
                file_metadata_cache,
                FileReaderOptions::default(),
            )
            .await
        };

        let (index_res, aux_res) = if index_can_dispatch {
            if let Some(aux_size) = aux_known_size {
                // Use `tokio::join!` (not `try_join!`): legacy v0.2 fixtures can
                // carry `auxiliary.idx` in `files` where v2 `FileReader::try_open`
                // returns `VersionConflict`; we must dispatch on `index_res` first
                // and drop `aux_res` on V1.
                let (idx_res, aux_res) =
                    tokio::join!(open_index_dispatch, open_aux_reader(Some(aux_size)));
                (Some(idx_res), Some(aux_res))
            } else {
                (Some(open_index_dispatch.await), None)
            }
        } else {
            (None, None)
        };

        // Determine whether we have a current-format reader or need the legacy
        // v0.0/v0.1/v0.2 fallback path (including `< 40 B` legacy v0.1 files).
        let dispatch_outcome: Result<OpenedFileReader> = match index_res {
            Some(Ok(opened)) => Ok(opened),
            Some(Err(err @ Error::CorruptFile { .. })) => {
                // Files shorter than FOOTER_LEN (40 B) fail v2 footer decode;
                // fall back to legacy 16-byte `read_version` to handle v0.1.
                let reader: Arc<dyn Reader> = vector::open_index_file(
                    storage.as_ref(),
                    &index_file,
                    INDEX_FILE_NAME,
                    &file_sizes,
                )
                .await?
                .into();
                let tailing_bytes = read_last_block(reader.as_ref()).await?;
                match read_version(&tailing_bytes) {
                    Ok((major_version, minor_version))
                        if matches!((major_version, minor_version), (0, 0) | (0, 1) | (0, 2)) =>
                    {
                        Ok(OpenedFileReader::V1 {
                            major_version,
                            minor_version,
                        })
                    }
                    _ => Err(err),
                }
            }
            Some(Err(err)) => Err(err),
            None => {
                let reader: Arc<dyn Reader> = vector::open_index_file(
                    storage.as_ref(),
                    &index_file,
                    INDEX_FILE_NAME,
                    &file_sizes,
                )
                .await?
                .into();
                let tailing_bytes = read_last_block(reader.as_ref()).await?;
                let (major_version, minor_version) = read_version(&tailing_bytes)?;
                Ok(OpenedFileReader::V1 {
                    major_version,
                    minor_version,
                })
            }
        };

        let mut opened_file_type: Option<lance_index::IndexType> = None;
        let result: Result<(Arc<dyn VectorIndex>, Option<IvfStateEntryBox>)> =
            match dispatch_outcome? {
                OpenedFileReader::V1 {
                    major_version,
                    minor_version,
                } => {
                    if let Some(opening) = &mut opening {
                        **opening = VectorIndexOpenState::Legacy;
                    }
                    // Legacy handles are cached separately with their store binding.
                    drop(opening.take());
                    drop(aux_res);
                    // Only legacy vector file readers consume the V1 handle. A tagged
                    // history is handled by the shared remapper above, including identity.
                    let open_v1_fri = async {
                        let has_tagged_history =
                            load_all_indices(self).await?.iter().any(|index| {
                                index.name == FRAG_REUSE_INDEX_NAME && index.index_version != 0
                            });
                        if has_tagged_history {
                            Ok(None)
                        } else {
                            self.open_frag_reuse_index(metrics).await
                        }
                    };
                    let frag_reuse_index = if admit_to_cache {
                        self.index_cache
                            .without_admission_during_prewarm(open_v1_fri)
                            .await?
                    } else {
                        self.index_cache.without_admission(open_v1_fri).await?
                    };

                    // Legacy vector indexes are cached whole and can outlive the files they
                    // were opened from: cleanup unlinks old index files while the cache still
                    // holds an entry for them. Anything stored in the cached index must
                    // therefore reopen the file per read instead of pinning a descriptor.
                    let lazy_reader = vector::open_cache_reader(
                        storage.clone(),
                        &index_file,
                        INDEX_FILE_NAME,
                        &file_sizes,
                    )
                    .await?;

                    match (major_version, minor_version) {
                        (0, 1) | (0, 0) => {
                            info!(target: TRACE_IO_EVENTS, index_uuid=%uuid, r#type=IO_TYPE_OPEN_VECTOR, prepare_us=i64::try_from(prepare_start.elapsed().as_micros()).unwrap_or(i64::MAX), version="0.1", index_type="IVF_PQ");
                            let reader: Arc<dyn Reader> = vector::open_index_file(
                                storage.as_ref(),
                                &index_file,
                                INDEX_FILE_NAME,
                                &file_sizes,
                            )
                            .await?
                            .into();
                            let (proto, metadata_offset) =
                                open_index_proto(reader.as_ref()).await?;
                            match &proto.implementation {
                                Some(Implementation::VectorIndex(vector_index)) => {
                                    let dataset = Arc::new(self.clone());
                                    let idx = vector::open_vector_index(
                                        dataset,
                                        uuid,
                                        vector_index,
                                        lazy_reader,
                                        metadata_offset,
                                        frag_reuse_index,
                                    )
                                    .await?;
                                    Ok((idx, None::<IvfStateEntryBox>))
                                }
                                None => Err(Error::internal(
                                    "Index proto was missing implementation field",
                                )),
                            }
                        }

                        (0, 2) => {
                            info!(target: TRACE_IO_EVENTS, index_uuid=%uuid, r#type=IO_TYPE_OPEN_VECTOR, prepare_us=i64::try_from(prepare_start.elapsed().as_micros()).unwrap_or(i64::MAX), version="0.2", index_type="IVF_PQ");
                            let v1_meta_cache = if compatibility_mode || !admit_to_cache {
                                LanceCache::no_cache()
                            } else {
                                self.table_state
                                    .metadata_cache
                                    .file_metadata_cache(&index_file)
                            };
                            let reader = V1FileReader::try_new_self_described_from_reader(
                                lazy_reader,
                                Some(&v1_meta_cache),
                            )
                            .await?;
                            let idx = vector::open_vector_index_v2(
                                Arc::new(self.clone()),
                                column,
                                index_meta,
                                reader,
                                frag_reuse_index,
                            )
                            .await?;
                            Ok((idx, None::<IvfStateEntryBox>))
                        }

                        _ => Err(Error::index(
                            "unsupported index version (maybe need to upgrade your lance version)"
                                .to_owned(),
                        )),
                    }
                }

                OpenedFileReader::Current(index_reader) => {
                    let index_metadata: lance_index::IndexMetadata = serde_json::from_str(
                        index_reader
                            .schema()
                            .metadata
                            .get(INDEX_METADATA_SCHEMA_KEY)
                            .ok_or(Error::index("Index Metadata not found".to_owned()))?,
                    )?;
                    opened_file_type = Some(
                        vector::ivf::compatibility::index_type_from_file_metadata(&index_metadata)?,
                    );

                    // Resolve the column name and field
                    let (field_path, field) =
                        resolve_index_column(self.schema(), index_meta, column)?;

                    let (_, element_type) = get_vector_type(self.schema(), &field_path)?;

                    let storage_reader = match aux_res {
                        Some(res) => res?,
                        None => open_aux_reader(None).await?,
                    };
                    // One check for every subtype below: the auxiliary file's
                    // identity column has to name the domain the manifest
                    // declares, or its `u64`s would be read as the other
                    // numbering system.
                    vector::check_vector_identity_domain(storage_reader.schema(), index_meta)?;

                    info!(target: TRACE_IO_EVENTS, index_uuid=%uuid, r#type=IO_TYPE_OPEN_VECTOR, prepare_us=i64::try_from(prepare_start.elapsed().as_micros()).unwrap_or(i64::MAX), version="0.3", index_type=index_metadata.index_type);

                    match index_metadata.index_type.as_str() {
                        "IVF_FLAT" => match element_type {
                            DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                                let ivf =
                                    IVFIndex::<FlatIndex, FlatQuantizer>::try_new_with_readers(
                                        storage.clone(),
                                        index_dir,
                                        uuid.to_owned(),
                                        remapping,
                                        file_metadata_cache,
                                        index_cache,
                                        scheduler.clone(),
                                        index_reader,
                                        storage_reader,
                                        open_context,
                                    )
                                    .await?;
                                Ok(wrap_ivf(ivf, admit_to_cache))
                            }
                            DataType::UInt8 => {
                                let ivf =
                                    IVFIndex::<FlatIndex, FlatBinQuantizer>::try_new_with_readers(
                                        storage.clone(),
                                        index_dir,
                                        uuid.to_owned(),
                                        remapping,
                                        file_metadata_cache,
                                        index_cache,
                                        scheduler.clone(),
                                        index_reader,
                                        storage_reader,
                                        open_context,
                                    )
                                    .await?;
                                Ok(wrap_ivf(ivf, admit_to_cache))
                            }
                            _ => Err(Error::index(format!(
                                "the field type {} is not supported for FLAT index",
                                field.data_type()
                            ))),
                        },

                        "IVF_PQ" => {
                            let ivf =
                                IVFIndex::<FlatIndex, ProductQuantizer>::try_new_with_readers(
                                    storage.clone(),
                                    index_dir,
                                    uuid.to_owned(),
                                    remapping,
                                    file_metadata_cache,
                                    index_cache,
                                    scheduler.clone(),
                                    index_reader,
                                    storage_reader,
                                    open_context,
                                )
                                .await?;
                            Ok(wrap_ivf(ivf, admit_to_cache))
                        }

                        "IVF_SQ" => {
                            let ivf = IVFIndex::<FlatIndex, ScalarQuantizer>::try_new_with_readers(
                                storage.clone(),
                                index_dir,
                                uuid.to_owned(),
                                remapping,
                                file_metadata_cache,
                                index_cache,
                                scheduler.clone(),
                                index_reader,
                                storage_reader,
                                open_context,
                            )
                            .await?;
                            Ok(wrap_ivf(ivf, admit_to_cache))
                        }

                        "IVF_RQ" => {
                            let ivf = IVFIndex::<FlatIndex, RabitQuantizer>::try_new_with_readers(
                                storage.clone(),
                                index_dir,
                                uuid.to_owned(),
                                remapping,
                                file_metadata_cache,
                                index_cache,
                                scheduler.clone(),
                                index_reader,
                                storage_reader,
                                open_context,
                            )
                            .await?;
                            Ok(wrap_ivf(ivf, admit_to_cache))
                        }

                        "IVF_HNSW_FLAT" => match element_type {
                            DataType::UInt8 => {
                                let ivf = IVFIndex::<HNSW, FlatBinQuantizer>::try_new_with_readers(
                                    storage.clone(),
                                    index_dir,
                                    uuid.to_owned(),
                                    remapping,
                                    file_metadata_cache,
                                    index_cache,
                                    scheduler.clone(),
                                    index_reader,
                                    storage_reader,
                                    open_context,
                                )
                                .await?;
                                Ok(wrap_ivf(ivf, admit_to_cache))
                            }
                            _ => {
                                let ivf = IVFIndex::<HNSW, FlatQuantizer>::try_new_with_readers(
                                    storage.clone(),
                                    index_dir,
                                    uuid.to_owned(),
                                    remapping,
                                    file_metadata_cache,
                                    index_cache,
                                    scheduler.clone(),
                                    index_reader,
                                    storage_reader,
                                    open_context,
                                )
                                .await?;
                                Ok(wrap_ivf(ivf, admit_to_cache))
                            }
                        },

                        "IVF_HNSW_RQ" => {
                            let ivf = IVFIndex::<HNSW, RabitQuantizer>::try_new_with_readers(
                                storage.clone(),
                                index_dir,
                                uuid.to_owned(),
                                remapping,
                                file_metadata_cache,
                                index_cache,
                                scheduler.clone(),
                                index_reader,
                                storage_reader,
                                open_context,
                            )
                            .await?;
                            Ok(wrap_ivf(ivf, admit_to_cache))
                        }

                        "IVF_HNSW_SQ" => {
                            let ivf = IVFIndex::<HNSW, ScalarQuantizer>::try_new_with_readers(
                                storage.clone(),
                                index_dir,
                                uuid.to_owned(),
                                remapping,
                                file_metadata_cache,
                                index_cache,
                                scheduler.clone(),
                                index_reader,
                                storage_reader,
                                open_context,
                            )
                            .await?;
                            Ok(wrap_ivf(ivf, admit_to_cache))
                        }

                        "IVF_HNSW_PQ" => {
                            let ivf = IVFIndex::<HNSW, ProductQuantizer>::try_new_with_readers(
                                storage.clone(),
                                index_dir,
                                uuid.to_owned(),
                                remapping,
                                file_metadata_cache,
                                index_cache,
                                scheduler.clone(),
                                index_reader,
                                storage_reader,
                                open_context,
                            )
                            .await?;
                            Ok(wrap_ivf(ivf, admit_to_cache))
                        }

                        _ => Err(Error::index(format!(
                            "Unsupported index type: {}",
                            index_metadata.index_type
                        ))),
                    }
                }
            };
        let (index, ivf_entry) = result?;
        // Before the index is cached below, where other queries can read it.
        if let Some(open_timings) = &open_timings {
            open_timings.close();
        }
        if inspection_only {
            return Ok(index);
        }
        if admit_to_cache && !compatibility_mode {
            self.cache_vector_file_type(&storage, &index_file, opened_file_type)
                .await;
        }
        metrics.record_index_load();
        // Attribute the one-time index-open I/O (file footers, IVF centroids,
        // quantization metadata) to this query's metrics.  This runs only on a
        // real open; cache hits return earlier, so a warm query reports zero
        // index-open I/O.
        if shared_schedulers.is_none()
            && let Some(io_stats) = metrics.io_stats()
            && let Some(open_stats) = index.open_io_stats()
        {
            io_stats.add_scan_stats(&open_stats);
        }
        if !admit_to_cache {
            return Ok(index);
        }
        if let Some(ivf_entry) = ivf_entry {
            let entry_arc = Arc::new(ivf_entry);
            state_cache
                .insert_with_key(&state_key, entry_arc.clone())
                .await;
            if let Some(opening) = &mut opening {
                // Waiting opens can reuse the state even if admission refused
                // it. The ticket holds no store-bound readers.
                **opening = VectorIndexOpenState::Portable(entry_arc.clone());
            }
            drop(opening);
            drop(ticket);
            if can_reuse_live {
                if let Some(shared) = shared_schedulers {
                    // Defer live-handle publication until after the batch
                    // flushes shared open-phase I/O stats so concurrent
                    // queries on this snapshot cannot read through the shared
                    // scheduler mid-batch.
                    shared
                        .defer_live_vector_index(PendingLiveVectorIndex {
                            live_key,
                            index: index.clone(),
                            state_entry: entry_arc,
                            state_cache,
                            state_uuid: *uuid,
                            state_store: storage.store_prefix.clone(),
                            state_path: index_file.as_ref().to_owned(),
                            resident_probe: resident_columns_probe,
                            file_cache: file_cache_for_live,
                            aux_key,
                        })
                        .await;
                } else {
                    // Verify the state entry was actually admitted to `state_cache`
                    // before pinning a live handle to it.
                    let state_admitted = state_cache
                        .get_with_key(&state_key)
                        .await
                        .is_some_and(|cached| Arc::ptr_eq(&cached, &entry_arc));
                    self.record_live_vector_index(
                        live_key,
                        &index,
                        &entry_arc,
                        state_admitted,
                        &resident_columns_probe,
                        &file_cache_for_live,
                        &aux_key,
                    )
                    .await;
                }
            }
        } else {
            self.index_cache
                .insert_with_key(&cache_key, Arc::new(CachedLegacyVectorIndex(index.clone())))
                .await;
        }
        Ok(index)
    }

    /// Pin a live query handle to the cache entries that actually own and
    /// account for its memory.
    ///
    /// When the index holds a resident column store, pin the handle on
    /// `ResidentColumnsEntry` and register a weak unpin link on
    /// `IvfStateEntryBox` so evicting EITHER entry (in either order)
    /// immediately releases the handle. If either entry was refused admission
    /// to its cache, do not pin the handle at all.
    #[allow(clippy::too_many_arguments)]
    async fn record_live_vector_index(
        &self,
        live_key: OpenedVectorIndexKey,
        index: &Arc<dyn VectorIndex>,
        state_entry: &Arc<IvfStateEntryBox>,
        state_admitted: bool,
        resident_probe: &ResidentColumns,
        file_cache: &lance_core::cache::LanceCache,
        aux_key: &lance_index::vector::storage::IndexFileKey,
    ) {
        if !state_admitted {
            return;
        }
        let resident_weak = if resident_probe.loaded_bytes().is_some() {
            let res_key = lance_index::vector::storage::ResidentColumnsKey::new(aux_key);
            let Some(res_entry) = file_cache.get_with_key(&res_key).await else {
                // Resident columns were not admitted to the cache; never pin
                // the handle outside cache capacity accounting.
                return;
            };
            let handle_id = Arc::as_ptr(index) as *const () as usize;
            res_entry.pin_live_handle(handle_id, Arc::new(index.clone()));
            let res_weak = Arc::downgrade(&res_entry);
            state_entry.link_resident_handle(handle_id, res_weak.clone());
            Some(res_weak)
        } else {
            state_entry.pin_live_handle(index.clone());
            None
        };

        let mut guard = self
            .opened_vector_indices
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.by_key.retain(|_, e| e.is_live());
        guard.by_key.insert(
            live_key,
            OpenedVectorIndexEntry {
                index: Arc::downgrade(index),
                state_weak: Arc::downgrade(state_entry),
                resident_weak,
                manifest_ptr: Arc::as_ptr(&self.manifest) as usize,
                manifest_version: self.manifest.version,
                storage_ptr: Arc::as_ptr(&self.table_state.storage) as usize,
                session_ptr: Arc::as_ptr(&self.session) as usize,
                index_cache_ptr: Arc::as_ptr(&self.index_cache) as usize,
                env: OpenedVectorIndexEnvKey::current(),
            },
        );
    }

    pub(super) async fn open_vector_index_metadata_reader(
        &self,
        storage: &Arc<lance_io::storage::Storage>,
        index_file: &lance_io::storage::Path,
        file_sizes: &HashMap<String, u64>,
    ) -> Result<FileReader> {
        let scheduler =
            ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(storage));
        let cached_size = file_sizes
            .get(INDEX_FILE_NAME)
            .map(|&size| CachedFileSize::new(size))
            .unwrap_or_else(CachedFileSize::unknown);
        let file = scheduler.open_file(index_file, &cached_size).await?;
        FileReader::try_open(
            file,
            None,
            Default::default(),
            &self
                .table_state
                .metadata_cache
                .file_metadata_cache(index_file),
            FileReaderOptions::default(),
        )
        .await
    }
}

#[async_trait]
impl DatasetIndexInternalExt for Dataset {
    async fn open_generic_index(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn Index>> {
        self.open_generic_index_with_purpose(column, uuid, metrics, frag_reuse::OpenPurpose::Query)
            .await
    }

    async fn open_scalar_index(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn ScalarIndex>> {
        self.open_scalar_index_with_purpose(column, uuid, metrics, frag_reuse::OpenPurpose::Query)
            .await
    }

    async fn open_vector_index(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn VectorIndex>> {
        self.open_vector_index_with_purpose(column, uuid, metrics, frag_reuse::OpenPurpose::Query)
            .await
    }

    async fn open_vector_index_from_metadata(
        &self,
        column: &str,
        index_meta: &IndexMetadata,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn VectorIndex>> {
        self.open_vector_index_from_metadata_with_purpose(
            column,
            index_meta,
            metrics,
            frag_reuse::OpenPurpose::Query,
        )
        .await
    }

    async fn open_generic_index_for_maintenance(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn Index>> {
        self.open_generic_index_with_purpose(
            column,
            uuid,
            metrics,
            frag_reuse::OpenPurpose::Maintenance,
        )
        .await
    }

    async fn open_scalar_index_for_maintenance(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn ScalarIndex>> {
        self.open_scalar_index_with_purpose(
            column,
            uuid,
            metrics,
            frag_reuse::OpenPurpose::Maintenance,
        )
        .await
    }

    async fn open_vector_index_for_maintenance(
        &self,
        column: &str,
        uuid: &Uuid,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn VectorIndex>> {
        self.open_vector_index_with_purpose(
            column,
            uuid,
            metrics,
            frag_reuse::OpenPurpose::Maintenance,
        )
        .await
    }

    async fn open_logical_vector_index(
        &self,
        column: &str,
        name: &str,
    ) -> Result<LogicalVectorIndex> {
        let metadatas = self.load_indices_by_name(name).await?;
        if metadatas.is_empty() {
            return Err(Error::index_not_found(format!("name={name}")));
        }

        let field_id = self.schema().field_id(column)?;
        if let Some(invalid_metadata) = metadatas
            .iter()
            .find(|metadata| metadata.fields.first() != Some(&field_id))
        {
            return Err(Error::invalid_input(format!(
                "Logical vector index '{}' contains segment {} that does not belong to column '{}'",
                name, invalid_metadata.uuid, column
            )));
        }

        let mut segments = Vec::with_capacity(metadatas.len());
        for metadata in metadatas {
            let index = self
                .open_vector_index(column, &metadata.uuid, &NoOpMetricsCollector)
                .await?;
            segments.push((metadata, index));
        }

        LogicalVectorIndex::try_new(name.to_string(), column.to_string(), segments)
    }

    async fn open_logical_vector_index_for_maintenance(
        &self,
        column: &str,
        name: &str,
    ) -> Result<LogicalVectorIndex> {
        let metadatas = self
            .load_logical_vector_segment_metadatas_for_maintenance(column, name)
            .await?;
        let mut segments = Vec::with_capacity(metadatas.len());
        for metadata in metadatas {
            let index = self
                .open_vector_index_from_metadata_with_purpose(
                    column,
                    &metadata,
                    &NoOpMetricsCollector,
                    frag_reuse::OpenPurpose::Maintenance,
                )
                .await?;
            segments.push((metadata, index));
        }
        LogicalVectorIndex::try_new(name.to_string(), column.to_string(), segments)
    }

    async fn open_frag_reuse_index(
        &self,
        metrics: &dyn MetricsCollector,
    ) -> Result<Option<Arc<CompactFragReuseIndex>>> {
        if let Some(frag_reuse_index_meta) = find_frag_reuse_index_meta(self).await? {
            if frag_reuse_index_meta.index_version != 0 {
                // Version-1 consumers are installed separately. The planner excludes
                // affected segments; independent segments need no legacy remapper.
                // Maintenance is rejected before entering the legacy write path.
                return match frag_reuse_index_meta.index_version {
                    // None means this legacy API cannot provide a reader for FRI index
                    // version 1; it does not mean the dataset has no FRI.
                    // Callers must not use this result to authorize index maintenance.
                    1 => Ok(None),
                    version => Err(Error::not_supported(format!(
                        "FRI index_version {version} is unsupported. Please upgrade to a newer version",
                    ))),
                };
            }
            Ok(Some(
                open_v0_fri(self, &frag_reuse_index_meta, metrics).await?,
            ))
        } else {
            Ok(None)
        }
    }

    async fn open_mem_wal_index(
        &self,
        metrics: &dyn MetricsCollector,
    ) -> Result<Option<Arc<MemWalIndex>>> {
        let Some(mem_wal_meta) = self.load_index_by_name(MEM_WAL_INDEX_NAME).await? else {
            return Ok(None);
        };

        let frag_reuse_uuid = frag_reuse_cache_scope(self).await;
        let cache_key = MemWalCacheKey::new(&mem_wal_meta.uuid, frag_reuse_uuid.as_ref());
        if let Some(index) = self.index_cache.get_with_key(&cache_key).await {
            log::debug!("Found MemWAL index in cache uuid: {}", mem_wal_meta.uuid);
            return Ok(Some(index));
        }

        let uuid = mem_wal_meta.uuid;

        let index_meta = self
            .load_index(&uuid)
            .await?
            .ok_or_else(|| Error::index(format!("Index with id {} does not exist", uuid)))?;
        let index = open_mem_wal_index(index_meta)?;

        info!(target: TRACE_IO_EVENTS, index_uuid=%uuid, r#type=IO_TYPE_OPEN_MEM_WAL);
        metrics.record_index_load();

        self.index_cache
            .insert_with_key(&cache_key, index.clone())
            .await;
        Ok(Some(index))
    }

    async fn frag_reuse_index_uuid(&self) -> Option<Uuid> {
        // Bookkeeping-only lookup: the uuid comes off the raw manifest listing,
        // so it must not drive the query reader's coverage rewrite (nor parse the
        // mapping, nor fail on a corrupt ledger). Use load_all_indices; the FRI
        // entry itself is identical in the raw and derived listings.
        if let Ok(indices) = load_all_indices(self).await {
            indices
                .iter()
                .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
                .map(|idx| idx.uuid)
        } else {
            None
        }
    }

    #[instrument(level = "trace", skip_all)]
    async fn scalar_index_info(&self) -> Result<ScalarIndexInfo> {
        self.scalar_index_info_ignoring(&HashSet::new()).await
    }

    #[instrument(level = "trace", skip_all)]
    async fn scalar_index_info_for_segments(
        &self,
        segments: &[IndexMetadata],
    ) -> Result<ScalarIndexInfo> {
        self.scalar_index_info_for_segments_ignoring(segments, &HashSet::new())
            .await
    }

    async fn unindexed_fragments(&self, name: &str) -> Result<Vec<Fragment>> {
        let indices = self
            .load_indices_with_verified_legacy_json_coverage(name)
            .await?;
        let mut total_fragment_bitmap = RoaringBitmap::new();
        for idx in indices.iter() {
            total_fragment_bitmap |= idx.fragment_bitmap.as_ref().ok_or(Error::index(
                "Please upgrade lance to 0.8+ to use this function".to_string(),
            ))?;
        }
        let live = self.load_fragment_bitmap().await?;
        if live.len() as usize != self.count_fragments() {
            let all_fragments = self.load_all_fragments().await?;
            return Ok(all_fragments
                .iter()
                .filter(|f| !total_fragment_bitmap.contains(f.id as u32))
                .cloned()
                .collect());
        }
        let uncovered: Vec<u64> = (live.as_ref() - &total_fragment_bitmap)
            .iter()
            .map(u64::from)
            .collect();
        let fragments = self.load_fragments(&uncovered).await?;
        Ok(fragments
            .into_iter()
            .flatten()
            .map(Cow::into_owned)
            .collect())
    }

    async fn indexed_fragments(&self, name: &str) -> Result<Vec<Vec<Fragment>>> {
        let indices = self
            .load_indices_with_verified_legacy_json_coverage(name)
            .await?;
        let all_fragments = self.load_all_fragments().await?;
        indices
            .iter()
            .map(|index| {
                let fragment_bitmap = index.fragment_bitmap.as_ref().ok_or(Error::index(
                    "Please upgrade lance to 0.8+ to use this function".to_string(),
                ))?;
                let mut indexed_frags = Vec::with_capacity(fragment_bitmap.len() as usize);
                for frag in all_fragments.iter() {
                    if fragment_bitmap.contains(frag.id as u32) {
                        indexed_frags.push(frag.clone());
                    }
                }
                Ok(indexed_frags)
            })
            .collect()
    }

    async fn initialize_index(&mut self, source_dataset: &Dataset, index_name: &str) -> Result<()> {
        let source_indices = source_dataset.load_indices_by_name(index_name).await?;

        if source_indices.is_empty() {
            return Err(Error::index(format!(
                "Index '{}' not found in source dataset",
                index_name
            )));
        }

        let source_index = source_indices
            .iter()
            .min_by_key(|idx| idx.created_at)
            .ok_or_else(|| {
                Error::index(format!(
                    "Could not determine oldest index for '{}'",
                    index_name
                ))
            })?;

        // Rebuild from the query inputs. The target build records its own field
        // IDs for additional dependencies and does not read carried columns.
        let keyed_fields = input_field_ids(source_index)?;
        let mut field_paths = Vec::with_capacity(keyed_fields.len());
        for field_id in keyed_fields.iter() {
            let source_field = source_dataset
                .schema()
                .field_by_id(*field_id)
                .ok_or_else(|| {
                    Error::index(format!(
                        "Field with id {} not found in source dataset",
                        field_id
                    ))
                })?;
            let source_field_path = source_dataset.schema().field_path(*field_id)?;

            let target_field = self.schema().field(&source_field_path).ok_or_else(|| {
                Error::index(format!(
                    "Field '{}' required by index '{}' not found in target dataset",
                    source_field_path, index_name
                ))
            })?;

            if source_field.data_type() != target_field.data_type() {
                return Err(Error::index(format!(
                    "Field '{}' has different types in source ({:?}) and target ({:?}) datasets",
                    source_field_path,
                    source_field.data_type(),
                    target_field.data_type()
                )));
            }

            field_paths.push(source_field_path);
        }

        if field_paths.is_empty() {
            return Err(Error::index(format!(
                "Index '{}' has no fields",
                index_name
            )));
        }

        let field_names = field_paths.iter().map(String::as_str).collect::<Vec<_>>();
        if let Some(index_details) = &source_index.index_details {
            let index_details_wrapper = IndexDetails(index_details.clone());

            if index_details_wrapper.is_vector() {
                vector::initialize_vector_index(self, source_dataset, source_index, &field_names)
                    .await?;
            } else {
                scalar::initialize_scalar_index(self, source_dataset, source_index, &field_names)
                    .await?;
            }
        } else {
            log::warn!(
                "Index '{}' has no index_details, skipping",
                source_index.name
            );
        }

        Ok(())
    }

    async fn initialize_indices(&mut self, source_dataset: &Dataset) -> Result<()> {
        let source_indices = source_dataset.load_indices().await?;
        let non_system_indices: Vec<_> = source_indices
            .iter()
            .filter(|idx| !lance_index::is_system_index(idx))
            .collect();

        if non_system_indices.is_empty() {
            return Ok(());
        }

        let mut unique_index_names = HashSet::new();
        for index in non_system_indices.iter() {
            unique_index_names.insert(index.name.clone());
        }

        for index_name in unique_index_names {
            self.initialize_index(source_dataset, &index_name).await?;
        }

        Ok(())
    }
}

/// Resolves the column name and field for an index operation.
///
/// This function handles the case where the caller passes an index name instead of a column name.
/// It returns the full field path and the field reference.
pub(crate) fn resolve_index_column(
    schema: &LanceSchema,
    index_meta: &IndexMetadata,
    column_arg: &str,
) -> Result<(String, Arc<Field>)> {
    // First, try to find the column directly in the schema
    if let Some(field) = schema.field(column_arg) {
        // Column exists in schema, use it
        return Ok((column_arg.to_string(), Arc::new(field.clone())));
    }

    // Column doesn't exist in schema, check if it's the index name
    if column_arg == index_meta.name {
        // Get the actual column from index metadata
        if let Some(field_id) = index_meta.fields.first() {
            let field = schema.field_by_id(*field_id).ok_or_else(|| {
                Error::index(format!(
                    "Index '{}' references field with id {} which does not exist in schema",
                    index_meta.name, field_id
                ))
            })?;
            let field_path = schema.field_path(*field_id)?;
            return Ok((field_path, Arc::new(field.clone())));
        } else {
            return Err(Error::index(format!(
                "Index '{}' has no fields",
                index_meta.name
            )));
        }
    }

    // Column doesn't exist and is not the index name
    Err(Error::index(format!(
        "Column '{}' does not exist in the schema",
        column_arg
    )))
}

#[cfg(test)]
mod tests;
