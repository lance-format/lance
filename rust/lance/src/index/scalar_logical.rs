// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Query-time logical views over scalar index segments.

use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index::scalar::RowAddrTranslator;
use std::any::Any;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, Weak};

use arrow_array::{ArrayRef, RecordBatch};
use futures::stream::{self, BoxStream};
use futures::{Stream, StreamExt, TryStreamExt};
use lance_core::cache::{CacheKey, CacheKeySchema, KeyBuilder};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_derive::async_trait;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::metrics::MetricsCollector;
use lance_index::scalar::{
    AnyQuery, CreatedIndex, InternalScalarIndexCostEstimate, ScalarIndex, SearchOptions,
    SearchResult, UpdateCriteria, estimate_scalar_index_search_cost,
};
use lance_index::{Index, IndexType};
use lance_select::NullableRowAddrSet;
use lance_table::format::{IndexDetailsType, IndexMetadata, Manifest};
use roaring::RoaringBitmap;
use serde_json::json;

use crate::dataset::Dataset;
use crate::index::loading::{DatasetIndexInternalExt, load_all_indices, open_v0_fri};
use crate::index::scalar::{
    fetch_index_details, index_details_type_matches, open_scalar_index_from_metadata,
    open_scalar_index_with_remapping,
};
use crate::index::segment_coverage::{SegmentCoverage, SegmentRowDomain};

/// Query-time view that exposes several physical scalar index segments as a single [`ScalarIndex`].
///
/// A named scalar index can be built incrementally, producing multiple physical segments that
/// each cover a disjoint set of fragments. When such an index is opened, the loader bundles
/// the segments into a `LogicalScalarIndex` so the scanner can treat them as one index: queries
/// are fanned out to every segment in parallel and the row-address results are unioned together.
///
/// All segments must share the same [`IndexType`] and result row domain; mixing either is
/// rejected at construction.
/// Per-segment [`SearchResult`] precision is preserved when combining: a union of `Exact`
/// results stays `Exact`, a union containing `AtMost` results yields `AtMost`, and a union
/// containing `AtLeast` results yields `AtLeast`. Combining `AtMost` and `AtLeast` segments in
/// the same query is not supported.
///
/// A segment's files can still hold entries for fragments it no longer covers, so each
/// segment's hits (and lookup matches) are restricted to the fragments it covers (row-id
/// segments under stable row ids: to the live rows stored in them) before the results are
/// combined (see `SegmentCoverage`).
///
/// This is a read-only wrapper. [`ScalarIndex::remap`] and [`ScalarIndex::update`] both return
/// an error — callers must rebuild the index to consolidate segments before mutating it.
#[derive(Debug)]
pub struct LogicalScalarIndex {
    name: String,
    column: String,
    index_type: IndexType,
    segments: Vec<Arc<dyn ScalarIndex>>,
    segment_rows: Arc<[u64]>,
    coverage: Option<Arc<SegmentCoverage>>,
    fanout: Arc<SegmentFanout>,
}

pub fn next_cache_snapshot() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Copy)]
struct BloomQueryCacheKey<'a> {
    snapshot: u64,
    manifest: usize,
    column: &'a str,
    name: &'a str,
}

/// Detached logical view metadata for remote multi-segment Bloom queries.
///
/// Holds no `LanceIndexStore`, `Storage`, `LanceCache`, or `ScanScheduler` so
/// shared index caches never retain session-private metadata caches or dead
/// runtime schedulers; each query rebinds request-local stores on hit.
struct CachedBloomQueryView {
    // Preserve the allocation identity without retaining the manifest contents.
    _manifest: Weak<Manifest>,
    name: String,
    column: String,
    index_type: IndexType,
    segments: Vec<IndexMetadata>,
    segment_rows: Arc<[u64]>,
    coverage: Option<Arc<SegmentCoverage>>,
    fanout: Arc<SegmentFanout>,
}

impl CachedBloomQueryView {
    async fn rebind(
        &self,
        dataset: &Dataset,
        metrics: &dyn MetricsCollector,
    ) -> Result<LogicalScalarIndex> {
        let mut opened: Vec<_> = self
            .fanout
            .run(|i| {
                let metadata = &self.segments[i];
                let column = self.column.as_str();
                async move {
                    // `CachedBloomQueryView` is only admitted when
                    // `bloom_query_reads_physical_addresses` is true, so each
                    // segment's resolved remapping is `None` and the shared
                    // opener rebinds or reloads through one cache lookup path.
                    let index =
                        open_scalar_index_with_remapping(dataset, column, metadata, None, metrics)
                            .await?;
                    Ok::<_, Error>((i, index))
                }
            })
            .try_collect()
            .await?;
        opened.sort_unstable_by_key(|(i, _)| *i);
        Ok(LogicalScalarIndex {
            name: self.name.clone(),
            column: self.column.clone(),
            index_type: self.index_type,
            segments: opened.into_iter().map(|(_, s)| s).collect(),
            segment_rows: self.segment_rows.clone(),
            coverage: self.coverage.clone(),
            fanout: self.fanout.clone(),
        })
    }
}

impl DeepSizeOf for CachedBloomQueryView {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.name.deep_size_of_children(context)
            + self.column.deep_size_of_children(context)
            + self.segments.deep_size_of_children(context)
            + self.segment_rows.len() * std::mem::size_of::<u64>()
            + self.fanout.deep_size_of_children(context)
            + self
                .coverage
                .as_ref()
                .map_or(0, |coverage| coverage.deep_size_of_children(context))
    }
}

impl CacheKey for BloomQueryCacheKey<'_> {
    type ValueType = CachedBloomQueryView;

    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!(
            "{}:{}:{}:{}",
            self.snapshot, self.manifest, self.column, self.name
        ))
    }

    fn type_name() -> &'static str {
        "BloomQueryView"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.bloom-query-view", 3)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.snapshot);
        builder.write_u64(self.manifest as u64);
        builder.write_str(self.column);
        builder.write_str(self.name);
    }
}

// Keep original ordinals for coverage and metadata. All local bases share a
// descriptor budget; remote work can progress while the local lane is full.
#[derive(Debug, Default, DeepSizeOf)]
struct SegmentFanout {
    local: Vec<usize>,
    remote: Vec<usize>,
    local_limit: usize,
}

impl SegmentFanout {
    async fn resolve<'a>(
        dataset: &Dataset,
        indices: impl Iterator<Item = &'a IndexMetadata>,
    ) -> Result<Self> {
        let mut plan = Self {
            local_limit: usize::MAX,
            ..Self::default()
        };
        let mut by_base = HashMap::new();
        for (i, index) in indices.enumerate() {
            let limit = match by_base.entry(index.base_id) {
                std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let store = dataset.storage_for_index(index).await?;
                    *entry.insert(store.is_local().then(|| store.io_parallelism()))
                }
            };
            if let Some(limit) = limit {
                plan.local_limit = plan.local_limit.min(limit);
                plan.local.push(i);
            } else {
                plan.remote.push(i);
            }
        }
        Ok(plan)
    }

    fn run<F: Future>(&self, op: impl Fn(usize) -> F + Copy) -> impl Stream<Item = F::Output> {
        stream::select(
            stream::iter(self.local.iter().copied())
                .map(op)
                .buffer_unordered(self.local_limit),
            stream::iter(self.remote.iter().copied())
                .map(op)
                .buffer_unordered(self.remote.len().max(1)),
        )
    }

    fn lookup<'a>(
        &'a self,
        open: impl Fn(usize) -> Result<BoxStream<'a, Result<RecordBatch>>> + Clone + Send + 'a,
    ) -> Result<BoxStream<'a, Result<RecordBatch>>> {
        // Opening a segment can allocate a hash table for every probe key.
        // Limit construction as well as polling, including for remote stores.
        const MAX_ACTIVE: usize = 16;
        let lane = |indices: &'a [usize], limit: usize| {
            let mut indices = indices.iter().copied();
            // Surface unsupported lookups and key type errors synchronously.
            let first = indices.next().map(&open).transpose()?;
            let rest = indices.map(open.clone());
            Ok::<_, Error>(
                stream::iter(first.into_iter().map(Ok).chain(rest)).try_flatten_unordered(limit),
            )
        };
        Ok(stream::select(
            lane(&self.local, self.local_limit.min(MAX_ACTIVE))?,
            lane(&self.remote, MAX_ACTIVE)?,
        )
        .boxed())
    }
}

impl LogicalScalarIndex {
    /// Merge several already-opened segments of one scalar index into a single
    /// searchable [`ScalarIndex`].
    ///
    /// With more than one segment, each segment's hits are limited to its coverage, so the
    /// metadata must come from `dataset`'s own listing (see [`load_named_scalar_segments`]):
    /// every segment needs a fragment bitmap, and on a tagged history one the listing serves.
    ///
    /// Used internally by `open_named_scalar_index`, and exposed so a
    /// distributed query engine can open an explicit subset of a scalar
    /// index's segments and present them as one index.
    pub async fn try_new(
        dataset: &Dataset,
        name: String,
        column: String,
        segments: Vec<(IndexMetadata, Arc<dyn ScalarIndex>)>,
    ) -> Result<Self> {
        let fanout = SegmentFanout::resolve(dataset, segments.iter().map(|(meta, _)| meta)).await?;
        Self::with_fanout(dataset, name, column, segments, fanout).await
    }

    async fn with_fanout(
        dataset: &Dataset,
        name: String,
        column: String,
        segments: Vec<(IndexMetadata, Arc<dyn ScalarIndex>)>,
        fanout: SegmentFanout,
    ) -> Result<Self> {
        let Some((_, first)) = segments.first() else {
            return Err(Error::invalid_input(format!(
                "LogicalScalarIndex '{}' on column '{}' must contain at least one segment",
                name, column
            )));
        };
        let index_type = first.index_type();
        if segments
            .iter()
            .any(|(_, segment)| segment.index_type() != index_type)
        {
            return Err(Error::invalid_input(format!(
                "LogicalScalarIndex '{}' on column '{}' mixes scalar index types",
                name, column
            )));
        }
        if segments.iter().any(|(_, segment)| {
            segment.results_are_row_addresses() != first.results_are_row_addresses()
        }) {
            return Err(Error::invalid_input(format!(
                "LogicalScalarIndex '{}' on column '{}' mixes row-ID and row-address segments; \
                 rebuild every segment in one commit",
                name, column
            )));
        }

        // Without stable row ids a row id is the row's address.
        let row_domain =
            if first.results_are_row_addresses() || !dataset.manifest.uses_stable_row_ids() {
                SegmentRowDomain::RowAddress
            } else {
                SegmentRowDomain::RowId
            };
        let metadata = segments
            .iter()
            .map(|(metadata, _)| metadata)
            .collect::<Vec<_>>();
        let coverage = SegmentCoverage::resolve(dataset, &metadata, row_domain)
            .await?
            .map(Arc::new);
        let all_fragments = dataset.load_all_fragments().await?;
        let all_physical_rows: u64 = all_fragments
            .iter()
            .map(|frag| frag.physical_rows.unwrap_or(0) as u64)
            .sum();
        let segment_rows: Arc<[u64]> = metadata
            .iter()
            .map(|meta| match meta.fragment_bitmap.as_ref() {
                Some(bitmap) => all_fragments
                    .iter()
                    .filter(|frag| bitmap.contains(frag.id as u32))
                    .map(|frag| frag.physical_rows.unwrap_or(0) as u64)
                    .sum(),
                None => all_physical_rows,
            })
            .collect::<Vec<_>>()
            .into();

        Ok(Self {
            name,
            column,
            index_type,
            fanout: Arc::new(fanout),
            segments: segments.into_iter().map(|(_, segment)| segment).collect(),
            segment_rows,
            coverage,
        })
    }

    pub(crate) async fn estimate_search_cost(
        &self,
        query: &dyn AnyQuery,
        options: SearchOptions,
    ) -> Result<Option<InternalScalarIndexCostEstimate>> {
        let mut combined = InternalScalarIndexCostEstimate::default();
        let mut weighted_selectivity = 0.0f64;
        let mut total_weight = 0.0f64;
        for (segment, seg_rows) in self.segments.iter().zip(self.segment_rows.iter().copied()) {
            let as_index = segment.clone().as_index();
            let Some(est) =
                estimate_scalar_index_search_cost(as_index.as_ref(), query, options, seg_rows)
                    .await?
            else {
                return Ok(None);
            };
            combined.read_pages = combined.read_pages.saturating_add(est.read_pages);
            combined.total_pages = combined.total_pages.saturating_add(est.total_pages);
            combined.postings_to_merge = combined
                .postings_to_merge
                .saturating_add(est.postings_to_merge);
            combined.index_payload_bytes = combined
                .index_payload_bytes
                .saturating_add(est.index_payload_bytes);
            combined.search_peak_bytes = combined
                .search_peak_bytes
                .saturating_add(est.search_peak_bytes);
            combined.estimated_true_rows = combined
                .estimated_true_rows
                .saturating_add(est.estimated_true_rows);
            combined.estimated_unknown_rows = combined
                .estimated_unknown_rows
                .saturating_add(est.estimated_unknown_rows);
            let weight = seg_rows.max(1) as f64;
            weighted_selectivity += est.selectivity.clamp(0.0, 1.0) * weight;
            total_weight += weight;
        }
        if total_weight > 0.0 {
            combined.selectivity = (weighted_selectivity / total_weight).clamp(0.0, 1.0);
        }
        Ok(Some(combined))
    }
}

impl DeepSizeOf for LogicalScalarIndex {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.name.deep_size_of_children(context)
            + self.column.deep_size_of_children(context)
            + self.segments.deep_size_of_children(context)
            + self.segment_rows.len() * std::mem::size_of::<u64>()
            + self.fanout.deep_size_of_children(context)
            + self
                .coverage
                .as_ref()
                .map_or(0, |coverage| coverage.deep_size_of_children(context))
    }
}

#[async_trait]
impl Index for LogicalScalarIndex {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        Ok(json!({
            "index_name": self.name,
            "column": self.column,
            "index_type": self.index_type.to_string(),
            "num_segments": self.segments.len(),
        }))
    }

    async fn prewarm(&self) -> Result<()> {
        self.fanout
            .run(|i| self.segments[i].prewarm())
            .try_collect::<()>()
            .await
    }

    fn index_type(&self) -> IndexType {
        self.index_type
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        let mut sets = self
            .fanout
            .run(|i| self.segments[i].calculate_included_frags());
        let mut combined = RoaringBitmap::new();
        while let Some(set) = sets.try_next().await? {
            combined |= set;
        }
        Ok(combined)
    }
}

#[async_trait]
impl ScalarIndex for LogicalScalarIndex {
    async fn search(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        self.search_with_options(query, SearchOptions::default(), metrics)
            .await
    }

    async fn search_with_options(
        &self,
        query: &dyn AnyQuery,
        options: SearchOptions,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        let results = self
            .fanout
            .run(|i| async move {
                let result = self.segments[i]
                    .search_with_options(query, options, metrics)
                    .await?;
                match &self.coverage {
                    Some(coverage) => coverage.restrict(i, result).await,
                    None => Ok(result),
                }
            })
            .try_collect()
            .await?;
        combine_search_results(results)
    }

    fn lookup<'a>(
        &'a self,
        keys: ArrayRef,
        metrics: &'a dyn MetricsCollector,
    ) -> Result<BoxStream<'a, Result<RecordBatch>>> {
        // See `lance_index::scalar::lookup_schema`.
        let row_column = if self.results_are_row_addresses() {
            ROW_ADDR
        } else {
            ROW_ID
        };
        // The planner uses an empty probe to check every segment's support.
        if keys.is_empty() {
            for segment in &self.segments {
                drop(segment.lookup(keys.clone(), metrics)?);
            }
            return Ok(stream::empty().boxed());
        }
        self.fanout.lookup(move |i| {
            let matches = self.segments[i].lookup(keys.clone(), metrics)?;
            Ok(match &self.coverage {
                Some(coverage) => coverage.restrict_lookup(i, row_column, matches),
                None => matches,
            })
        })
    }

    fn results_are_row_addresses(&self) -> bool {
        // Construction validates that every segment uses this result domain.
        self.segments[0].results_are_row_addresses()
    }

    fn can_remap(&self) -> bool {
        false
    }

    async fn remap(
        &self,
        _mapping: &RowAddrRemap,
        _dest_store: &dyn lance_index::scalar::IndexStore,
    ) -> Result<CreatedIndex> {
        Err(Error::invalid_input(format!(
            "LogicalScalarIndex '{}' is a query-time wrapper and does not support remap; rebuild the index to consolidate segments before remapping",
            self.name
        )))
    }

    async fn remap_streaming(
        &self,
        _translator: &RowAddrTranslator,
        _dest_store: &dyn lance_index::scalar::IndexStore,
    ) -> Result<CreatedIndex> {
        Err(Error::invalid_input(format!(
            "LogicalScalarIndex '{}' is a query-time wrapper and does not support remap; rebuild the index to consolidate segments before remapping",
            self.name
        )))
    }

    async fn update(
        &self,
        _new_data: datafusion::physical_plan::SendableRecordBatchStream,
        _dest_store: &dyn lance_index::scalar::IndexStore,
        _old_data_filter: Option<lance_index::scalar::OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        Err(Error::invalid_input(format!(
            "LogicalScalarIndex '{}' is a query-time wrapper and does not support update; rebuild the index to consolidate segments before updating",
            self.name
        )))
    }

    fn update_criteria(&self) -> UpdateCriteria {
        self.segments[0].update_criteria()
    }

    fn derive_index_params(&self) -> Result<lance_index::scalar::ScalarIndexParams> {
        self.segments[0].derive_index_params()
    }
}

fn combine_search_results(results: Vec<SearchResult>) -> Result<SearchResult> {
    let mut saw_at_most = false;
    let mut saw_at_least = false;
    let mut sets = Vec::with_capacity(results.len());

    for result in results {
        match result {
            SearchResult::Exact(set) => sets.push(set),
            SearchResult::AtMost(set) => {
                saw_at_most = true;
                sets.push(set);
            }
            SearchResult::AtLeast(set) => {
                saw_at_least = true;
                sets.push(set);
            }
        }
    }

    if saw_at_most && saw_at_least {
        return Err(Error::not_supported(
            "Logical scalar index cannot combine mixed AtMost and AtLeast segment results",
        ));
    }

    let combined = NullableRowAddrSet::union_all(&sets);
    Ok(if saw_at_most {
        SearchResult::AtMost(combined)
    } else if saw_at_least {
        SearchResult::AtLeast(combined)
    } else {
        SearchResult::Exact(combined)
    })
}

fn index_intersects_dataset(index: &IndexMetadata, live_fragments: &RoaringBitmap) -> bool {
    index
        .fragment_bitmap
        .as_ref()
        .is_some_and(|index_bitmap| index_bitmap.intersection_len(live_fragments) > 0)
}

/// List the committed, dataset-intersecting segments of a named scalar index.
///
/// Returns one [`IndexMetadata`] per usable segment. The result length is the
/// segment count: `1` means a single (non-segmented) index, `> 1` means the
/// index is split across multiple segments that a distributed engine may route
/// to different executors. All returned segments are validated to share the
/// same underlying index type.
pub async fn load_named_scalar_segments(
    dataset: &Dataset,
    column: &str,
    index_name: &str,
) -> Result<Vec<IndexMetadata>> {
    let live_fragments = dataset.load_fragment_bitmap().await?;
    let usable_indices = dataset
        .load_indices_with_verified_legacy_json_coverage(index_name)
        .await?
        .into_iter()
        .filter(|index| index_intersects_dataset(index, &live_fragments))
        .collect::<Vec<_>>();

    let mut index_type_url = None::<String>;
    for index in &usable_indices {
        let segment_type_url = match index.index_details.as_ref() {
            Some(index_details) => index_details.type_url.clone(),
            None => {
                // Legacy manifests may omit embedded details, so fetch only the missing ones.
                fetch_index_details(dataset, column, index)
                    .await?
                    .type_url
                    .clone()
            }
        };
        match &index_type_url {
            Some(expected) if !index_details_type_matches(expected, &segment_type_url) => {
                return Err(Error::invalid_input(format!(
                    "Scalar index '{}' on column '{}' mixes incompatible segment types",
                    index_name, column
                )));
            }
            None => index_type_url = Some(segment_type_url),
            Some(_) => {}
        }
    }

    Ok(usable_indices)
}

fn union_fragment_bitmaps(indices: &[IndexMetadata], index_name: &str) -> Result<RoaringBitmap> {
    let mut combined = RoaringBitmap::new();
    for index in indices {
        let fragment_bitmap = index.fragment_bitmap.as_ref().ok_or_else(|| {
            Error::invalid_input(format!(
                "Scalar index '{}' segment {} is missing fragment coverage",
                index_name, index.uuid
            ))
        })?;
        combined |= fragment_bitmap.clone();
    }
    Ok(combined)
}

/// Return the union of fragment bitmaps across every usable segment of a named scalar index.
///
/// Only segments whose fragment bitmap intersects the dataset's current fragment set are
/// considered. Returns `Ok(None)` when no such segment exists, `Ok(Some(bitmap))` otherwise.
/// Errors if the segments disagree on their underlying index type.
pub async fn scalar_index_fragment_bitmap(
    dataset: &Dataset,
    column: &str,
    index_name: &str,
) -> Result<Option<RoaringBitmap>> {
    let indices = load_named_scalar_segments(dataset, column, index_name).await?;
    match indices.len() {
        0 => Ok(None),
        1 => Ok(indices
            .into_iter()
            .next()
            .and_then(|index| index.fragment_bitmap)),
        _ => union_fragment_bitmaps(&indices, index_name).map(Some),
    }
}

/// Open a named scalar index, transparently bundling multiple segments when present.
///
/// Loads every segment registered under `index_name` whose fragment bitmap intersects the
/// dataset. If exactly one usable segment exists it is returned directly; if multiple exist
/// they are wrapped in a [`LogicalScalarIndex`] so the caller sees a single [`ScalarIndex`].
/// Errors if no usable segment exists (the scanner planned a query against an index that is
/// not present) or if the segments mix incompatible types.
pub async fn open_named_scalar_index(
    dataset: &Dataset,
    column: &str,
    index_name: &str,
    metrics: &dyn MetricsCollector,
) -> Result<Arc<dyn ScalarIndex>> {
    open_scalar_index_segments(dataset, column, index_name, None, None, metrics).await
}

pub(super) fn segment_intersects_scope(index: &IndexMetadata, fragments: &RoaringBitmap) -> bool {
    index
        .fragment_bitmap
        .as_ref()
        .is_none_or(|coverage| !coverage.is_disjoint(fragments))
}

/// Default per-execution decoded-byte cap for [`OpenedScalarIndexCache`] (8 MiB).
///
/// Keeps execution-local reuse strictly bounded under tight worker memory limits
/// while accommodating typical ZoneMap/BloomFilter segments reused within a scan.
pub const DEFAULT_OPENED_SCALAR_INDEX_CACHE_MAX_BYTES: usize = 8 * 1024 * 1024;

type OpenedSegmentKey = (String, uuid::Uuid);

struct CachedOpenedSegment {
    index: Arc<dyn ScalarIndex>,
    bytes: usize,
}

struct OpenedScalarIndexCacheInner {
    max_bytes: usize,
    retained_bytes: usize,
    peak_retained_bytes: usize,
    order: VecDeque<OpenedSegmentKey>,
    entries: HashMap<OpenedSegmentKey, CachedOpenedSegment>,
}

/// Execution-scoped, byte-bounded cache of already-opened scalar index segments
/// keyed by `(column, segment_uuid)` for a single pinned [`Dataset`] snapshot.
///
/// Reuses opened fragment-pruning segment handles across compound predicates
/// (e.g. `Between` + `IsIn`), watched dynamic-filter generations, and read-only
/// lookups from child `ScalarIndexExec` nodes within the same scan execution so
/// cold queries (`index_cache_size == 0`) do not issue redundant storage GETs
/// while strictly bounding retained decoded memory.
#[derive(Clone)]
pub struct OpenedScalarIndexCache {
    inner: Arc<StdMutex<OpenedScalarIndexCacheInner>>,
}

impl std::fmt::Debug for OpenedScalarIndexCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self.inner.lock().unwrap_or_else(|err| err.into_inner());
        f.debug_struct("OpenedScalarIndexCache")
            .field("max_bytes", &guard.max_bytes)
            .field("retained_bytes", &guard.retained_bytes)
            .field("entries", &guard.entries.len())
            .finish()
    }
}

impl Default for OpenedScalarIndexCache {
    fn default() -> Self {
        Self::with_max_bytes(DEFAULT_OPENED_SCALAR_INDEX_CACHE_MAX_BYTES)
    }
}

impl OpenedScalarIndexCache {
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            inner: Arc::new(StdMutex::new(OpenedScalarIndexCacheInner {
                max_bytes,
                retained_bytes: 0,
                peak_retained_bytes: 0,
                order: VecDeque::new(),
                entries: HashMap::new(),
            })),
        }
    }

    pub fn get(&self, column: &str, uuid: &uuid::Uuid) -> Option<Arc<dyn ScalarIndex>> {
        let guard = self.inner.lock().unwrap_or_else(|err| err.into_inner());
        guard
            .entries
            .get(&(column.to_string(), *uuid))
            .map(|entry| entry.index.clone())
    }

    /// Insert an opened segment if its decoded footprint fits within `max_bytes`,
    /// evicting oldest entries as needed so `retained_bytes <= max_bytes` always holds.
    /// Oversized entries (`bytes > max_bytes`) are skipped immediately to preserve
    /// streaming release.
    pub fn insert(&self, column: String, uuid: uuid::Uuid, index: Arc<dyn ScalarIndex>) {
        let bytes = std::mem::size_of_val(index.as_ref())
            .saturating_add(index.deep_size_of_children(&mut Context::default()))
            .max(1);
        let mut guard = self.inner.lock().unwrap_or_else(|err| err.into_inner());
        if bytes > guard.max_bytes {
            return;
        }
        let key = (column, uuid);
        if let Some(prev) = guard.entries.remove(&key) {
            guard.retained_bytes = guard.retained_bytes.saturating_sub(prev.bytes);
            if let Some(pos) = guard.order.iter().position(|k| k == &key) {
                guard.order.remove(pos);
            }
        }
        while guard.retained_bytes.saturating_add(bytes) > guard.max_bytes {
            let Some(evict_key) = guard.order.pop_front() else {
                break;
            };
            if let Some(evicted) = guard.entries.remove(&evict_key) {
                guard.retained_bytes = guard.retained_bytes.saturating_sub(evicted.bytes);
            }
        }
        if guard.retained_bytes.saturating_add(bytes) <= guard.max_bytes {
            guard.retained_bytes = guard.retained_bytes.saturating_add(bytes);
            guard.peak_retained_bytes = guard.peak_retained_bytes.max(guard.retained_bytes);
            guard.order.push_back(key.clone());
            guard
                .entries
                .insert(key, CachedOpenedSegment { index, bytes });
        }
    }

    #[cfg(test)]
    pub fn max_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .max_bytes
    }

    #[cfg(test)]
    pub fn retained_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .retained_bytes
    }

    #[cfg(test)]
    pub fn peak_retained_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .peak_retained_bytes
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .entries
            .len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Reuse an already-opened segment from `opened_cache` (read-only lookup) or open it
/// from `dataset`. Never inserts into `opened_cache` so child `ScalarIndexExec` nodes
/// cannot retain unrelated scalar indices (e.g. BTree/Bitmap/FTS) during watched scans.
async fn open_or_reuse_scalar_segment(
    dataset: &Dataset,
    column: &str,
    uuid: &uuid::Uuid,
    metrics: &dyn MetricsCollector,
    opened_cache: Option<&OpenedScalarIndexCache>,
) -> Result<Arc<dyn ScalarIndex>> {
    if let Some(index) = opened_cache.and_then(|cache| cache.get(column, uuid)) {
        return Ok(index);
    }
    dataset.open_scalar_index(column, uuid, metrics).await
}

/// Open selected scalar index segments whose coverage intersects `fragments`.
///
/// A `None` scope preserves the unscoped behavior for that dimension. UUID selection happens
/// before any segment is opened.
pub async fn open_scalar_index_segments(
    dataset: &Dataset,
    column: &str,
    index_name: &str,
    fragments: Option<&RoaringBitmap>,
    segment_uuids: Option<&HashSet<uuid::Uuid>>,
    metrics: &dyn MetricsCollector,
) -> Result<Arc<dyn ScalarIndex>> {
    open_scalar_index_segments_with_cache(
        dataset,
        column,
        index_name,
        fragments,
        segment_uuids,
        metrics,
        None,
    )
    .await
}

pub async fn open_scalar_index_segments_with_cache(
    dataset: &Dataset,
    column: &str,
    index_name: &str,
    fragments: Option<&RoaringBitmap>,
    segment_uuids: Option<&HashSet<uuid::Uuid>>,
    metrics: &dyn MetricsCollector,
    opened_cache: Option<&OpenedScalarIndexCache>,
) -> Result<Arc<dyn ScalarIndex>> {
    open_scalar_index_segments_with_physical_rows(
        dataset,
        column,
        index_name,
        fragments,
        segment_uuids,
        metrics,
        opened_cache,
    )
    .await
    .map(|(index, _)| index)
}

pub async fn open_scalar_index_segments_with_physical_rows(
    dataset: &Dataset,
    column: &str,
    index_name: &str,
    fragments: Option<&RoaringBitmap>,
    segment_uuids: Option<&HashSet<uuid::Uuid>>,
    metrics: &dyn MetricsCollector,
    opened_cache: Option<&OpenedScalarIndexCache>,
) -> Result<(Arc<dyn ScalarIndex>, u64)> {
    let mut indices = load_named_scalar_segments(dataset, column, index_name).await?;
    if let Some(segment_uuids) = segment_uuids {
        indices.retain(|index| segment_uuids.contains(&index.uuid));
    }
    if let Some(fragments) = fragments {
        indices.retain(|index| segment_intersects_scope(index, fragments));
    }
    if metrics.records_index_segments() {
        metrics.record_index_segments(
            &indices
                .iter()
                .map(|index| index.uuid.to_string())
                .collect::<Vec<_>>(),
        );
    }
    let all_fragments = dataset.load_all_fragments().await?;
    let all_physical_rows: u64 = all_fragments
        .iter()
        .map(|frag| frag.physical_rows.unwrap_or(0) as u64)
        .sum();
    let segment_physical_rows: u64 = indices
        .iter()
        .map(|meta| match meta.fragment_bitmap.as_ref() {
            Some(bitmap) => all_fragments
                .iter()
                .filter(|frag| bitmap.contains(frag.id as u32))
                .map(|frag| frag.physical_rows.unwrap_or(0) as u64)
                .sum(),
            None => all_physical_rows,
        })
        .fold(0u64, u64::saturating_add)
        .min(all_physical_rows);
    let index = match indices.len() {
        0 => {
            return Err(Error::internal(format!(
                "Scanner created plan for index query on index {} for column {} but no usable index exists with that name",
                index_name, column
            )));
        }
        1 => {
            open_or_reuse_scalar_segment(dataset, column, &indices[0].uuid, metrics, opened_cache)
                .await?
        }
        _ => {
            if let Some(opened_cache) = opened_cache {
                // Keep handles from the execution cache within that execution.
                let fanout = SegmentFanout::resolve(dataset, indices.iter()).await?;
                let view = open_logical_segments(
                    dataset,
                    column,
                    index_name,
                    indices,
                    LogicalSegmentOpen::ByUuid(Some(opened_cache)),
                    fanout,
                    metrics,
                )
                .await?;
                return Ok((Arc::new(view), segment_physical_rows));
            }
            // Bloom filters already have verified query metadata here.
            // Reusing it avoids rediscovering every segment by UUID and
            // opening the stored index listing once per segment.
            let bloom = indices.iter().all(|segment| {
                segment.index_details.as_ref().is_some_and(|details| {
                    IndexDetailsType::from_url(&details.type_url)
                        == Some(IndexDetailsType::BloomFilter)
                })
            });
            let cache_key = if bloom
                && segment_uuids.is_none()
                && fragments.is_none_or(|scope| scope == dataset.fragment_bitmap().as_ref())
                && dataset.staged_indices.is_none()
                && dataset.index_cache.capacity_bytes() != Some(0)
                && indices.iter().all(|segment| {
                    segment.fragment_bitmap.is_some() && segment.local_fragment_aliases.is_empty()
                }) {
                Some(BloomQueryCacheKey {
                    snapshot: dataset.scalar_index_cache_snapshot,
                    manifest: Arc::as_ptr(&dataset.manifest) as usize,
                    column,
                    name: index_name,
                })
            } else {
                None
            };
            if let Some(key) = cache_key
                && let Some(cached) = dataset.index_cache.get_with_key(&key).await
            {
                let view = cached.rebind(dataset, metrics).await?;
                return Ok((
                    Arc::new(view) as Arc<dyn ScalarIndex>,
                    segment_physical_rows,
                ));
            }
            let fanout = SegmentFanout::resolve(dataset, indices.iter()).await?;
            let stored = if bloom {
                Some(load_all_indices(dataset).await?)
            } else {
                None
            };
            if let Some(key) = cache_key
                && fanout.local.is_empty()
                && let Some(stored) = stored.as_deref()
                && bloom_query_reads_physical_addresses(dataset, stored, metrics).await?
            {
                let leader_view: StdMutex<Option<LogicalScalarIndex>> = StdMutex::new(None);
                let cached = futures::FutureExt::boxed(dataset.index_cache.get_or_insert_with_key(
                    key,
                    || async {
                        let metadata = indices.clone();
                        let view = open_logical_segments(
                            dataset,
                            column,
                            index_name,
                            indices,
                            LogicalSegmentOpen::FromMetadata(stored),
                            fanout,
                            metrics,
                        )
                        .await?;
                        if view
                            .coverage
                            .as_ref()
                            .is_some_and(|coverage| coverage.retains_dataset())
                        {
                            return Err(Error::internal(
                                "Bloom query view coverage unexpectedly retained dataset state",
                            ));
                        }
                        let entry = CachedBloomQueryView {
                            _manifest: Arc::downgrade(&dataset.manifest),
                            name: view.name.clone(),
                            column: view.column.clone(),
                            index_type: view.index_type,
                            segments: metadata,
                            segment_rows: view.segment_rows.clone(),
                            coverage: view.coverage.clone(),
                            fanout: view.fanout.clone(),
                        };
                        *leader_view.lock().unwrap_or_else(|err| err.into_inner()) = Some(view);
                        Ok(entry)
                    },
                ))
                .await?;
                let view = match leader_view
                    .into_inner()
                    .unwrap_or_else(|err| err.into_inner())
                {
                    Some(view) => view,
                    None => cached.rebind(dataset, metrics).await?,
                };
                return Ok((
                    Arc::new(view) as Arc<dyn ScalarIndex>,
                    segment_physical_rows,
                ));
            }
            Arc::new(
                open_logical_segments(
                    dataset,
                    column,
                    index_name,
                    indices,
                    stored
                        .as_deref()
                        .map_or(LogicalSegmentOpen::ByUuid(None), |stored| {
                            LogicalSegmentOpen::FromMetadata(stored)
                        }),
                    fanout,
                    metrics,
                )
                .await?,
            ) as Arc<dyn ScalarIndex>
        }
    };
    Ok((index, segment_physical_rows))
}

// The budgeted view holds remote lazy handles. Fragment-reuse remappers and
// local readers keep their existing request lifetime.
async fn bloom_query_reads_physical_addresses(
    dataset: &Dataset,
    stored: &[IndexMetadata],
    metrics: &dyn MetricsCollector,
) -> Result<bool> {
    let Some(fri) = stored
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME)
    else {
        return Ok(true);
    };
    if fri.index_version != 0 {
        return Ok(false);
    }
    let history = open_v0_fri(dataset, fri, metrics).await?;
    Ok(history.details.versions.is_empty() && history.is_empty())
}

enum LogicalSegmentOpen<'a> {
    ByUuid(Option<&'a OpenedScalarIndexCache>),
    FromMetadata(&'a [IndexMetadata]),
}

fn open_logical_segments<'a>(
    dataset: &'a Dataset,
    column: &'a str,
    index_name: &'a str,
    indices: Vec<IndexMetadata>,
    source: LogicalSegmentOpen<'a>,
    fanout: SegmentFanout,
    metrics: &'a dyn MetricsCollector,
) -> futures::future::BoxFuture<'a, Result<LogicalScalarIndex>> {
    Box::pin(async move {
        let mut opened: Vec<_> = fanout
            .run(|i| {
                let index = &indices[i];
                let source = &source;
                async move {
                    let opened = match source {
                        LogicalSegmentOpen::ByUuid(opened_cache) => {
                            open_or_reuse_scalar_segment(
                                dataset,
                                column,
                                &index.uuid,
                                metrics,
                                *opened_cache,
                            )
                            .await?
                        }
                        LogicalSegmentOpen::FromMetadata(stored) => {
                            open_scalar_index_from_metadata(
                                dataset, column, index, stored, None, None, metrics,
                            )
                            .await?
                        }
                    };
                    Ok::<_, Error>((i, opened))
                }
            })
            .try_collect()
            .await?;
        opened.sort_unstable_by_key(|(i, _)| *i);
        let segments = indices
            .into_iter()
            .zip(opened.into_iter().map(|(_, s)| s))
            .collect();
        LogicalScalarIndex::with_fanout(
            dataset,
            index_name.to_string(),
            column.to_string(),
            segments,
            fanout,
        )
        .await
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::ops::Bound;

    use arrow::array::AsArray;
    use arrow::datatypes::{Int32Type, UInt32Type, UInt64Type};
    use datafusion::scalar::ScalarValue;
    use futures::TryStreamExt;
    use lance_core::utils::address::RowAddress;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datagen::{ArrayGeneratorExt, array};
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::optimize::OptimizeOptions;
    use lance_index::scalar::bitmap::BITMAP_LOOKUP_NAME;
    use lance_index::scalar::lookup_schema;
    use lance_index::scalar::{
        BuiltinIndexType, SargableQuery, ScalarIndexParams, SearchOptions, SearchResult,
    };
    use lance_select::{RowAddrTreeMap, RowSetOps};
    use rstest::rstest;

    use crate::Dataset;
    use crate::dataset::UpdateBuilder;
    use crate::dataset::WriteParams;
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::write::WriteMode;
    use crate::dataset::{MergeInsertBuilder, MergeInsertWriteMode, WhenMatched, WhenNotMatched};
    use crate::index::{DatasetIndexExt, create::CreateIndexBuilder};
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount, copy_test_data_to_tmp};

    use super::*;

    #[rstest::rstest]
    #[case::legacy_first(false)]
    #[case::address_first(true)]
    #[tokio::test]
    async fn test_staged_btree_row_domains_reject_mixed_logical_view(#[case] reverse: bool) {
        let dir = copy_test_data_to_tmp("v14.0.0-beta.15/stable_row_id_btree.lance").unwrap();
        let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
        let legacy = dataset.load_indices_by_name("value_idx").await.unwrap();
        let legacy = legacy
            .iter()
            .find(|segment| segment.fragment_bitmap.as_ref().unwrap().contains(0))
            .unwrap();
        let legacy_index = dataset
            .open_scalar_index("value", &legacy.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(!legacy_index.results_are_row_addresses());

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        let mut current = Vec::with_capacity(2);
        for fragment_id in [0, 1] {
            current.push(
                dataset
                    .create_index_builder(&["value"], IndexType::BTree, &params)
                    .name("value_idx".into())
                    .replace(true)
                    .fragments(vec![fragment_id])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("value_idx", "value", current.clone())
            .await
            .unwrap();
        let current_index = dataset
            .open_scalar_index("value", &current[1].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(current_index.results_are_row_addresses());

        let mut segments = vec![
            (legacy.clone(), legacy_index),
            (current[1].clone(), current_index),
        ];
        if reverse {
            segments.reverse();
        }
        let error =
            LogicalScalarIndex::try_new(&dataset, "value_idx".into(), "value".into(), segments)
                .await
                .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("mixes row-ID and row-address"));
    }

    /// A legacy row-id segment still maps a value to a row that an update moved
    /// out of its fragments, keeping its stable row id. Neither search nor lookup
    /// may report that row for its old value.
    #[tokio::test]
    async fn test_search_and_lookup_drop_rows_moved_out_of_legacy_row_id_segments() {
        let dir = copy_test_data_to_tmp("v14.0.0-beta.15/stable_row_id_btree.lance").unwrap();
        let dataset = Dataset::open(&dir.path_str()).await.unwrap();
        let dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("value = 9")
            .unwrap()
            .set("value", "100")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;

        let logical =
            open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                .await
                .unwrap();
        assert!(!logical.results_are_row_addresses());
        for (value, matches) in [(9, 0), (10, 1)] {
            let result = logical
                .search(
                    &SargableQuery::Equals(ScalarValue::Int32(Some(value))),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap();
            assert_eq!(
                result.row_addrs().selected_rows().len(),
                Some(matches),
                "value = {value}"
            );
        }
        let keys = Arc::new(arrow_array::Int32Array::from(vec![9, 10]));
        let batches: Vec<RecordBatch> = logical
            .lookup(keys, &NoOpMetricsCollector)
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let key_indices = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<UInt32Type>()
                    .values()
                    .to_vec()
            })
            .collect::<Vec<_>>();
        assert_eq!(key_indices, vec![1]);
    }

    #[rstest]
    #[case::addresses(false, false)]
    #[case::stable_ids(true, false)]
    #[case::addresses_null(false, true)]
    #[case::stable_ids_null(true, true)]
    #[tokio::test]
    async fn test_segment_ownership_after_update(
        #[case] stable_row_ids: bool,
        #[case] nullable: bool,
        #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
    ) {
        let batch = arrow_array::record_batch!(
            (
                "value",
                Int32,
                [
                    Some(0),
                    if nullable { None } else { Some(1) },
                    Some(2),
                    Some(3),
                    Some(4),
                    Some(5),
                    Some(6),
                    Some(7)
                ]
            ),
            (
                "text",
                Utf8,
                [
                    "token", "token", "token", "token", "token", "token", "token", "token"
                ]
            )
        )
        .unwrap();
        let mut dataset = Dataset::write(
            arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = ScalarIndexParams::for_builtin(match index_type {
            IndexType::Bitmap => BuiltinIndexType::Bitmap,
            _ => BuiltinIndexType::BTree,
        });
        let old = dataset
            .create_index_builder(&["value"], index_type, &params)
            .name("value_idx".to_owned())
            .fragments(vec![0, 1])
            .execute_uncommitted()
            .await
            .unwrap();
        dataset
            .commit_existing_index_segments("value_idx", "value", vec![old.clone()])
            .await
            .unwrap();
        dataset = crate::dataset::UpdateBuilder::new(Arc::new(dataset))
            .update_where(if nullable {
                "value IS NULL"
            } else {
                "value = 1"
            })
            .unwrap()
            .set("value", "101")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        let moved_fragment = dataset.fragments().last().unwrap().id as u32;
        let new = dataset
            .create_index_builder(&["value"], index_type, &params)
            .name("value_idx".to_owned())
            .replace(true)
            .fragments(vec![moved_fragment])
            .execute_uncommitted()
            .await
            .unwrap();
        dataset
            .commit_existing_index_segments("value_idx", "value", vec![old, new])
            .await
            .unwrap();
        let predicates = if nullable {
            [
                "value IS NULL",
                "value = 101",
                "NOT (value IS NULL)",
                "NOT (value < 5)",
                "NOT (value < 0)",
            ]
        } else {
            [
                "value = 1",
                "value = 101",
                "NOT (value = 1)",
                "NOT (value < 5)",
                "NOT (value < 0)",
            ]
        };
        for predicate in predicates {
            let mut indexed = dataset.scan();
            indexed.filter(predicate).unwrap().with_row_id();
            let actual = indexed.try_into_batch().await.unwrap();
            indexed.use_scalar_index(false);
            let expected = indexed.try_into_batch().await.unwrap();
            let ids = |batch: &arrow_array::RecordBatch| {
                batch[lance_core::ROW_ID]
                    .as_primitive::<arrow_array::types::UInt64Type>()
                    .values()
                    .iter()
                    .copied()
                    .collect::<BTreeSet<_>>()
            };
            assert_eq!(
                ids(&actual),
                ids(&expected),
                "{predicate}, stable_row_ids={stable_row_ids}"
            );
        }
        let missing =
            arrow_array::record_batch!(("value", Int32, [202]), ("text", Utf8, ["token"])).unwrap();
        dataset
            .append(
                arrow_array::RecordBatchIterator::new(vec![Ok(missing.clone())], missing.schema()),
                None,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                None,
                &lance_index::scalar::inverted::tokenizer::InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let mut scan = dataset.scan();
        scan.prefilter(true)
            .filter(if nullable {
                "value IS NULL OR value = 202"
            } else {
                "value = 1 OR value = 202"
            })
            .unwrap();
        scan.full_text_search(lance_index::scalar::FullTextSearchQuery::new(
            "token".to_owned(),
        ))
        .unwrap();
        let result = scan.try_into_batch().await.unwrap();
        assert_eq!(
            result["value"]
                .as_primitive::<Int32Type>()
                .values()
                .as_ref(),
            &[202]
        );
    }

    async fn segmented_zoned_dataset_with_session(
        builtin: BuiltinIndexType,
        index_type: IndexType,
        session: Option<Arc<crate::session::Session>>,
    ) -> Dataset {
        let mut dataset = lance_datagen::gen_batch()
            .col("value", array::step::<Int32Type>())
            .into_ram_dataset_with_params(
                FragmentCount::from(4),
                FragmentRowCount::from(16),
                Some(WriteParams {
                    max_rows_per_file: 16,
                    session,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let fragments = dataset.get_fragments();
        let params = ScalarIndexParams::for_builtin(builtin);
        let mut segments = Vec::new();

        for fragment in &fragments {
            let segment = CreateIndexBuilder::new(&mut dataset, &["value"], index_type, &params)
                .name("value_idx".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap();
            segments.push(segment);
        }

        dataset
            .commit_existing_index_segments("value_idx", "value", segments)
            .await
            .unwrap();
        dataset
    }

    async fn segmented_zoned_dataset(builtin: BuiltinIndexType, index_type: IndexType) -> Dataset {
        segmented_zoned_dataset_with_session(builtin, index_type, None).await
    }

    #[rstest]
    #[case::zonemap(BuiltinIndexType::ZoneMap, IndexType::ZoneMap)]
    #[case::bloom(BuiltinIndexType::BloomFilter, IndexType::BloomFilter)]
    #[tokio::test]
    async fn test_open_named_scalar_index_uses_all_zoned_segments(
        #[case] builtin: BuiltinIndexType,
        #[case] index_type: IndexType,
    ) {
        let mut dataset = segmented_zoned_dataset(builtin, index_type).await;
        let fragments = dataset.get_fragments();

        let committed = dataset.load_indices_by_name("value_idx").await.unwrap();
        assert_eq!(committed.len(), fragments.len());

        let logical =
            open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                .await
                .unwrap();
        assert_eq!(
            logical.calculate_included_frags().await.unwrap(),
            dataset.fragment_bitmap().as_ref().clone()
        );

        let combined_bitmap = scalar_index_fragment_bitmap(&dataset, "value", "value_idx")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(combined_bitmap, dataset.fragment_bitmap().as_ref().clone());

        let mut scan = dataset.scan();
        scan.filter("value IN (0, 17, 49)").unwrap();
        let indexed = scan.try_into_batch().await.unwrap();
        let flat = scan.use_scalar_index(false).try_into_batch().await.unwrap();
        let values = |batch: RecordBatch| {
            let mut values = batch["value"].as_primitive::<Int32Type>().values().to_vec();
            values.sort_unstable();
            values
        };
        let expected = values(flat);
        assert!(!expected.is_empty());
        assert_eq!(values(indexed), expected);

        if index_type == IndexType::BloomFilter {
            fn as_logical(index: &Arc<dyn ScalarIndex>) -> &LogicalScalarIndex {
                index
                    .as_any()
                    .downcast_ref::<LogicalScalarIndex>()
                    .expect("expected LogicalScalarIndex")
            }
            let pinned = dataset.clone();
            let again =
                open_named_scalar_index(&pinned, "value", "value_idx", &NoOpMetricsCollector)
                    .await
                    .unwrap();
            assert!(!Arc::ptr_eq(&logical, &again));
            assert!(Arc::ptr_eq(
                &as_logical(&logical).fanout,
                &as_logical(&again).fanout
            ));
            assert!(Arc::ptr_eq(
                as_logical(&logical).coverage.as_ref().unwrap(),
                as_logical(&again).coverage.as_ref().unwrap()
            ));

            let rebound = pinned
                .reconfigure(crate::dataset::DatasetRuntimeConfig {
                    block_size: Some(128 * 1024),
                    ..Default::default()
                })
                .await
                .unwrap();
            let reopened =
                open_named_scalar_index(&rebound, "value", "value_idx", &NoOpMetricsCollector)
                    .await
                    .unwrap();
            assert!(!Arc::ptr_eq(&logical, &reopened));
            assert!(!Arc::ptr_eq(
                &as_logical(&logical).fanout,
                &as_logical(&reopened).fanout
            ));

            let scope = RoaringBitmap::from_iter([fragments[0].id() as u32]);
            let scoped = open_scalar_index_segments(
                &dataset,
                "value",
                "value_idx",
                Some(&scope),
                None,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            assert_eq!(scoped.calculate_included_frags().await.unwrap(), scope);

            let extra = arrow_array::record_batch!(("value", Int32, [128])).unwrap();
            dataset
                .append(
                    arrow_array::RecordBatchIterator::new(vec![Ok(extra.clone())], extra.schema()),
                    None,
                )
                .await
                .unwrap();
            let latest =
                open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                    .await
                    .unwrap();
            assert!(!Arc::ptr_eq(&logical, &latest));
            assert!(!Arc::ptr_eq(
                &as_logical(&logical).fanout,
                &as_logical(&latest).fanout
            ));
            let original =
                open_named_scalar_index(&pinned, "value", "value_idx", &NoOpMetricsCollector)
                    .await
                    .unwrap();
            assert!(!Arc::ptr_eq(&logical, &original));
            assert!(Arc::ptr_eq(
                &as_logical(&logical).fanout,
                &as_logical(&original).fanout
            ));
        }
    }

    #[test]
    fn bloom_query_can_read_after_the_opening_runtime_shuts_down() {
        use lance_index::scalar::{BloomFilterQuery, bloomfilter::BLOOMFILTER_FILENAME};
        use std::time::Duration;
        use tokio::runtime::Builder;

        let first = Builder::new_current_thread().enable_all().build().unwrap();
        let (dataset, first_view) = first.block_on(async {
            let dataset =
                segmented_zoned_dataset(BuiltinIndexType::BloomFilter, IndexType::BloomFilter)
                    .await;
            let view =
                open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                    .await
                    .unwrap();
            let cached =
                open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                    .await
                    .unwrap();
            let first_logical = view.as_any().downcast_ref::<LogicalScalarIndex>().unwrap();
            let cached_logical = cached
                .as_any()
                .downcast_ref::<LogicalScalarIndex>()
                .unwrap();
            assert!(!Arc::ptr_eq(&view, &cached));
            assert!(Arc::ptr_eq(&first_logical.fanout, &cached_logical.fanout));
            // Leave the Bloom payload cold so a later probe needs the scheduler.
            (dataset, view)
        });
        drop(first);

        let second = Builder::new_current_thread().enable_all().build().unwrap();
        second.block_on(async {
            tokio::time::timeout(Duration::from_secs(5), async {
                let view =
                    open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                        .await
                        .unwrap();
                let store = &dataset.table_state.storage;
                store.io_stats_incremental();
                let result = view
                    .search(
                        &BloomFilterQuery::Equals(ScalarValue::Int32(Some(0))),
                        &NoOpMetricsCollector,
                    )
                    .await
                    .unwrap();
                assert!(result.row_addrs().selected_rows().len().unwrap() > 0);
                assert!(
                    store
                        .io_stats_incremental()
                        .requests
                        .iter()
                        .any(|request| request.path.as_ref().ends_with(BLOOMFILTER_FILENAME))
                );
                let first_logical = first_view
                    .as_any()
                    .downcast_ref::<LogicalScalarIndex>()
                    .unwrap();
                let second_logical = view.as_any().downcast_ref::<LogicalScalarIndex>().unwrap();
                assert!(!Arc::ptr_eq(&view, &first_view));
                assert!(Arc::ptr_eq(&first_logical.fanout, &second_logical.fanout));
            })
            .await
            .expect("a deferred Bloom read should complete on the second runtime");
        });
    }

    #[tokio::test]
    async fn bloom_query_cache_reuses_shared_backend_without_leaking() {
        use crate::session::{CacheSpec, Session};
        use lance_core::cache::{CacheBackend, QuickCacheBackend};
        use lance_index::scalar::{BloomFilterQuery, bloomfilter::BLOOMFILTER_FILENAME};

        let weak_backend: Weak<dyn CacheBackend>;
        {
            let shared_backend: Arc<dyn CacheBackend> =
                Arc::new(QuickCacheBackend::with_capacity(16 * 1024 * 1024));
            weak_backend = Arc::downgrade(&shared_backend);
            let session = Arc::new(Session::with_cache_backends(
                CacheSpec::Backend(shared_backend.clone()),
                CacheSpec::Backend(shared_backend),
                Default::default(),
            ));
            let dataset = segmented_zoned_dataset_with_session(
                BuiltinIndexType::BloomFilter,
                IndexType::BloomFilter,
                Some(session.clone()),
            )
            .await;

            // Warm every physical Bloom segment and its cached payload first.
            let first =
                open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                    .await
                    .unwrap();
            let first_result = first
                .search(
                    &BloomFilterQuery::Equals(ScalarValue::Int32(Some(17))),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap();
            assert!(first_result.row_addrs().selected_rows().len().unwrap() > 0);
            drop(first);

            // Confirm physical segment snapshots and the detached logical view
            // remain resident and warm hits serve subsequent reopens without
            // re-reading bloomfilter.lance.
            let before = dataset.index_cache.stats().await;
            assert!(
                before.num_entries > 0,
                "detached Bloom query view and physical snapshots should remain resident"
            );
            dataset.table_state.storage.io_stats_incremental();

            // Reopen with all physical segments already warm in the shared backend.
            let second =
                open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                    .await
                    .unwrap();
            let third =
                open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                    .await
                    .unwrap();
            let second_logical = second
                .as_any()
                .downcast_ref::<LogicalScalarIndex>()
                .unwrap();
            let third_logical = third.as_any().downcast_ref::<LogicalScalarIndex>().unwrap();
            assert!(
                !Arc::ptr_eq(&second, &third),
                "rebound logical Bloom views must allocate fresh request-local handles"
            );
            assert!(
                Arc::ptr_eq(&second_logical.fanout, &third_logical.fanout),
                "detached logical Bloom view should hit even on a shared index/metadata backend"
            );
            let warm_result = second
                .search(
                    &BloomFilterQuery::Equals(ScalarValue::Int32(Some(49))),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap();
            assert!(warm_result.row_addrs().selected_rows().len().unwrap() > 0);

            let after = dataset.index_cache.stats().await;
            assert!(
                after.hits > before.hits,
                "warm Bloom logical view and physical segments should hit in the shared backend"
            );
            assert!(
                dataset
                    .table_state
                    .storage
                    .io_stats_incremental()
                    .requests
                    .iter()
                    .all(|request| !request.path.as_ref().ends_with(BLOOMFILTER_FILENAME)),
                "warm physical Bloom reopen and search should not re-read bloomfilter.lance"
            );
        }

        assert!(
            weak_backend.upgrade().is_none(),
            "shared CacheBackend must be reclaimed once dataset, session, and query handles drop"
        );
    }

    #[tokio::test]
    async fn bloom_query_cache_releases_distinct_metadata_backend_while_shared_index_lives() {
        use crate::session::{CacheSpec, Session};
        use lance_core::cache::{CacheBackend, LanceCache, QuickCacheBackend};
        use lance_index::scalar::{BloomFilterQuery, bloomfilter::BLOOMFILTER_FILENAME};

        let shared_index_backend: Arc<dyn CacheBackend> =
            Arc::new(QuickCacheBackend::with_capacity(16 * 1024 * 1024));
        let weak_metadata: Weak<dyn CacheBackend>;
        {
            let private_metadata_backend: Arc<dyn CacheBackend> =
                Arc::new(QuickCacheBackend::with_capacity(16 * 1024 * 1024));
            weak_metadata = Arc::downgrade(&private_metadata_backend);
            let session = Arc::new(Session::with_cache_backends(
                CacheSpec::Backend(shared_index_backend.clone()),
                CacheSpec::Backend(private_metadata_backend),
                Default::default(),
            ));
            let dataset = segmented_zoned_dataset_with_session(
                BuiltinIndexType::BloomFilter,
                IndexType::BloomFilter,
                Some(session),
            )
            .await;

            let first =
                open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                    .await
                    .unwrap();
            let first_result = first
                .search(
                    &BloomFilterQuery::Equals(ScalarValue::Int32(Some(17))),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap();
            assert!(first_result.row_addrs().selected_rows().len().unwrap() > 0);

            dataset.table_state.storage.io_stats_incremental();
            let second =
                open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                    .await
                    .unwrap();
            let first_logical = first.as_any().downcast_ref::<LogicalScalarIndex>().unwrap();
            let second_logical = second
                .as_any()
                .downcast_ref::<LogicalScalarIndex>()
                .unwrap();
            assert!(!Arc::ptr_eq(&first, &second));
            assert!(
                Arc::ptr_eq(&first_logical.fanout, &second_logical.fanout),
                "detached logical Bloom view should be admitted and reused in shared_index_backend"
            );
            let warm_result = second
                .search(
                    &BloomFilterQuery::Equals(ScalarValue::Int32(Some(49))),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap();
            assert!(warm_result.row_addrs().selected_rows().len().unwrap() > 0);
            assert!(
                dataset
                    .table_state
                    .storage
                    .io_stats_incremental()
                    .requests
                    .iter()
                    .all(|request| !request.path.as_ref().ends_with(BLOOMFILTER_FILENAME)),
                "warm rebound search must not re-read bloomfilter.lance"
            );
            let key = BloomQueryCacheKey {
                snapshot: dataset.scalar_index_cache_snapshot,
                manifest: Arc::as_ptr(&dataset.manifest) as usize,
                column: "value",
                name: "value_idx",
            };
            assert!(
                dataset.index_cache.get_with_key(&key).await.is_some(),
                "detached BloomQueryCacheKey entry must be resident in shared_index_backend"
            );
        }

        // Keep shared_index_backend alive with its cached entries and verify
        // that the dropped session's distinct metadata backend was reclaimed.
        let shared_cache = LanceCache::with_backend(shared_index_backend.clone());
        assert!(
            shared_cache.stats().await.num_entries > 0,
            "shared_index_backend must still retain the cached Bloom entries"
        );
        assert!(
            weak_metadata.upgrade().is_none(),
            "distinct session metadata backend must be released while shared_index_backend remains alive"
        );

        // Also exercise the CacheSpec::Default private metadata path directly.
        {
            let session = Arc::new(Session::with_cache_backends(
                CacheSpec::Backend(shared_index_backend.clone()),
                CacheSpec::Default,
                Default::default(),
            ));
            let dataset = segmented_zoned_dataset_with_session(
                BuiltinIndexType::BloomFilter,
                IndexType::BloomFilter,
                Some(session),
            )
            .await;
            let view =
                open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                    .await
                    .unwrap();
            let result = view
                .search(
                    &BloomFilterQuery::Equals(ScalarValue::Int32(Some(17))),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap();
            assert!(result.row_addrs().selected_rows().len().unwrap() > 0);
        }
        drop(shared_cache);
        drop(shared_index_backend);
    }

    #[tokio::test]
    async fn bloom_query_cache_rebinds_after_physical_segment_eviction() {
        use crate::session::Session;
        use lance_core::cache::CacheSnapshotMode;
        use lance_index::metrics::LocalMetricsCollector;
        use lance_index::scalar::BloomFilterQuery;

        let session = Arc::new(Session::default());
        let dataset = segmented_zoned_dataset_with_session(
            BuiltinIndexType::BloomFilter,
            IndexType::BloomFilter,
            Some(session.clone()),
        )
        .await;
        let segments = dataset.load_indices_by_name("value_idx").await.unwrap();
        assert!(segments.len() >= 2);

        let scalar_index_misses = || {
            let session = session.clone();
            async move {
                session
                    .cache_diagnostics_by_type(CacheSnapshotMode::Approximate)
                    .await
                    .index
                    .by_type
                    .unwrap()
                    .activity
                    .iter()
                    .find(|t| t.type_name == "ScalarIndex")
                    .map_or(0, |t| t.activity.misses)
            }
        };

        let cold_misses_before = scalar_index_misses().await;
        let cold_metrics = LocalMetricsCollector::default();
        let first = open_named_scalar_index(&dataset, "value", "value_idx", &cold_metrics)
            .await
            .unwrap();
        let cold_scalar_misses = scalar_index_misses().await - cold_misses_before;
        assert_eq!(
            cold_metrics.index_loads.load(Ordering::Relaxed),
            segments.len()
        );
        assert!(cold_scalar_misses >= segments.len() as u64);

        let warm_misses_before = scalar_index_misses().await;
        let warm_metrics = LocalMetricsCollector::default();
        let warm = open_named_scalar_index(&dataset, "value", "value_idx", &warm_metrics)
            .await
            .unwrap();
        assert_eq!(warm_metrics.index_loads.load(Ordering::Relaxed), 0);
        assert_eq!(scalar_index_misses().await, warm_misses_before);

        let first_logical = first.as_any().downcast_ref::<LogicalScalarIndex>().unwrap();
        let warm_logical = warm.as_any().downcast_ref::<LogicalScalarIndex>().unwrap();
        assert!(Arc::ptr_eq(&first_logical.fanout, &warm_logical.fanout));

        // Evict all physical BloomFilter segment entries from the isolated cache
        // while keeping the detached logical Bloom view resident.
        let logical_key = BloomQueryCacheKey {
            snapshot: dataset.scalar_index_cache_snapshot,
            manifest: Arc::as_ptr(&dataset.manifest) as usize,
            column: "value",
            name: "value_idx",
        };
        let cached_view = dataset
            .index_cache
            .get_with_key(&logical_key)
            .await
            .expect("detached logical Bloom view should be cached");
        dataset.index_cache.clear().await;
        dataset
            .index_cache
            .insert_with_key(&logical_key, cached_view)
            .await;
        assert!(
            dataset
                .index_cache
                .peek_resident_with_key(&logical_key)
                .await,
            "detached logical Bloom view must remain resident after physical segment eviction"
        );

        let evicted_misses_before = scalar_index_misses().await;
        let evicted_stats_before = dataset.index_cache.stats().await;
        let evicted_metrics = LocalMetricsCollector::default();
        let rebound = open_named_scalar_index(&dataset, "value", "value_idx", &evicted_metrics)
            .await
            .unwrap();
        let evicted_scalar_misses = scalar_index_misses().await - evicted_misses_before;
        let evicted_stats_after = dataset.index_cache.stats().await;
        let rebound_logical = rebound
            .as_any()
            .downcast_ref::<LogicalScalarIndex>()
            .unwrap();
        assert!(
            Arc::ptr_eq(&first_logical.fanout, &rebound_logical.fanout),
            "rebind must hit the resident logical view after physical eviction"
        );
        assert_eq!(
            evicted_metrics.index_loads.load(Ordering::Relaxed),
            segments.len(),
            "each evicted physical Bloom segment must reload exactly once"
        );
        assert_eq!(
            evicted_scalar_misses, cold_scalar_misses,
            "rebind after physical eviction must match the shared opener ScalarIndex miss count without extra pre-probe misses"
        );
        assert!(
            evicted_stats_after.hits > evicted_stats_before.hits,
            "logical BloomQueryCacheKey lookup must record a cache hit"
        );

        let result = rebound
            .search(
                &BloomFilterQuery::Equals(ScalarValue::Int32(Some(17))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert!(result.row_addrs().selected_rows().len().unwrap() > 0);

        let post_misses_before = scalar_index_misses().await;
        let post_metrics = LocalMetricsCollector::default();
        let _post = open_named_scalar_index(&dataset, "value", "value_idx", &post_metrics)
            .await
            .unwrap();
        assert_eq!(post_metrics.index_loads.load(Ordering::Relaxed), 0);
        assert_eq!(scalar_index_misses().await, post_misses_before);
    }

    #[rstest]
    #[case::local_source(true)]
    #[case::local_clone(false)]
    #[tokio::test]
    async fn shallow_clone_schedules_segments_on_their_backing_store(
        #[case] local_source: bool,
    ) -> Result<()> {
        let dir = TempStrDir::default();
        let local_clone_dir = TempStrDir::default();
        let local_clone_url = url::Url::from_directory_path(local_clone_dir.as_str()).unwrap();
        let storage_clone_uri = format!("file-object-store://{}", local_clone_url.path());
        let (source_uri, clone_uri) = if local_source {
            (dir.as_str(), storage_clone_uri.as_str())
        } else {
            ("memory:///fanout-source", dir.as_str())
        };
        // The memory provider creates a fresh store on open. Give the clone
        // the same source store when it resolves the inherited index base.
        let mut params = WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        };
        if !local_source {
            let session = Arc::new(crate::session::Session::default());
            session.store_registry().insert(
                "memory",
                Arc::new(
                    lance_io::storage::providers::shared_memory::SharedMemoryStoreProvider::default(
                    ),
                ),
            );
            params.session = Some(session);
            params.commit_handler = Some(Arc::new(
                lance_table::io::commit::ConditionalPutCommitHandler,
            ));
        }
        let keys = arrow_array::Int32Array::from(vec![1, 1]);
        let batch = RecordBatch::try_from_iter([("key", Arc::new(keys) as ArrayRef)])?;
        let schema = batch.schema();
        let mut source = Dataset::write(
            arrow_array::RecordBatchIterator::new([Ok(batch)], schema),
            source_uri,
            Some(params),
        )
        .await?;
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        let mut segments = Vec::new();
        for fragment in source.get_fragments() {
            segments.push(
                source
                    .create_index_builder(&["key"], IndexType::BTree, &params)
                    .name("key_idx".into())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await?,
            );
        }
        source
            .commit_existing_index_segments("key_idx", "key", segments)
            .await?;
        let clone = source
            .shallow_clone(clone_uri, source.version_id(), Some(Default::default()))
            .await?;
        let index =
            open_named_scalar_index(&clone, "key", "key_idx", &NoOpMetricsCollector).await?;
        let logical = index.as_any().downcast_ref::<LogicalScalarIndex>().unwrap();
        let plan = &logical.fanout;
        assert_eq!(clone.table_state.storage.is_local(), !local_source);
        if local_source {
            assert_eq!(plan.local, [0, 1]);
            assert_eq!(
                plan.local_limit,
                source.table_state.storage.io_parallelism()
            );
            assert!(plan.remote.is_empty());
        } else {
            assert_eq!(plan.remote, [0, 1]);
            assert!(plan.local.is_empty());
        }
        let hits = index
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(1))),
                &NoOpMetricsCollector,
            )
            .await?;
        assert_eq!(hits.row_addrs().selected_rows().len(), Some(2));
        Ok(())
    }

    #[test]
    fn mixed_lookup_holds_local_slots_until_the_child_stream_finishes() {
        use futures::FutureExt;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let opened = [const { AtomicUsize::new(0) }; 4];
        let plan = SegmentFanout {
            local: vec![0, 1],
            remote: vec![2, 3],
            local_limit: 1,
        };
        let opened = &opened;
        let mut lookup = plan
            .lookup(move |i| {
                opened[i].fetch_add(1, Ordering::Relaxed);
                Ok(stream::poll_fn(move |_| std::task::Poll::Pending).boxed())
            })
            .unwrap();
        assert!(lookup.next().now_or_never().is_none());
        assert!(opened[0].load(Ordering::Relaxed) > 0);
        assert_eq!(opened[1].load(Ordering::Relaxed), 0);
        assert!(opened[2].load(Ordering::Relaxed) > 0);
        assert!(opened[3].load(Ordering::Relaxed) > 0);
    }

    #[tokio::test]
    async fn test_wide_local_btree_search_and_lookup() -> Result<()> {
        // Lower only the child test's descriptor limit; sibling tests share this process.
        #[cfg(unix)]
        if std::env::var_os("LANCE_TEST_WIDE_BTREE_CHILD").is_none() {
            const TEST: &str =
                "index::scalar_logical::tests::test_wide_local_btree_search_and_lookup";
            let output = std::process::Command::new("sh")
                .args([
                    "-c",
                    r#"ulimit -S -n 64 && exec "$0" --exact "$1" --nocapture"#,
                ])
                .arg(std::env::current_exe()?)
                .arg(TEST)
                .env("LANCE_TEST_WIDE_BTREE_CHILD", "1")
                .output()?;
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
            return Ok(());
        }
        const SEGMENTS: usize = 96;
        let dir = TempStrDir::default();
        let keys =
            arrow_array::StringArray::from_iter_values((0..1024).map(|i| format!("key-{i:08}")));
        let batch = RecordBatch::try_from_iter([("key", Arc::new(keys) as ArrayRef)])?;
        let reader = arrow_array::RecordBatchIterator::new(
            std::iter::repeat_n(batch.clone(), SEGMENTS).map(Ok),
            batch.schema(),
        );
        let mut dataset = Dataset::write(
            reader,
            dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: batch.num_rows(),
                ..Default::default()
            }),
        )
        .await?;
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        let mut segments = Vec::new();
        for fragment in dataset.get_fragments() {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &["key"], IndexType::BTree, &params)
                    .name("key_idx".to_owned())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await?,
            );
        }
        assert_eq!(segments.len(), SEGMENTS);
        dataset
            .commit_existing_index_segments("key_idx", "key", segments)
            .await?;

        // Each probe starts with a cold session. Every segment contains this key.
        let key = "key-00000512";
        let metrics = NoOpMetricsCollector;
        let open = || async {
            let dataset = Dataset::open(dir.as_str()).await?;
            open_named_scalar_index(&dataset, "key", "key_idx", &metrics).await
        };
        let hits = open()
            .await?
            .search(&SargableQuery::Equals(ScalarValue::from(key)), &metrics)
            .await?;
        assert_eq!(
            hits.row_addrs().selected_rows().len(),
            Some(SEGMENTS as u64)
        );
        let index = open().await?;
        let keys = Arc::new(arrow_array::StringArray::from(vec![key]));
        let rows: Vec<_> = index.lookup(keys, &metrics)?.try_collect().await?;
        assert_eq!(
            rows.iter().map(RecordBatch::num_rows).sum::<usize>(),
            SEGMENTS
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_open_named_scalar_index_uses_all_btree_segments() {
        let test_dir = TempStrDir::default();
        let dataset = lance_datagen::gen_batch()
            .col(
                "value",
                array::fill::<Int32Type>(7).with_nulls(&[true, false, true, true]),
            )
            .into_dataset(
                test_dir.as_str(),
                FragmentCount::from(4),
                FragmentRowCount::from(16),
            )
            .await
            .unwrap();
        let mut dataset = dataset;
        let fragments = dataset.get_fragments();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        let mut segments = Vec::new();

        for fragment in &fragments {
            let segment =
                CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
                    .name("value_btree".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap();
            segments.push(segment);
        }

        dataset
            .commit_existing_index_segments("value_btree", "value", segments)
            .await
            .unwrap();

        let committed = dataset.load_indices_by_name("value_btree").await.unwrap();
        assert_eq!(committed.len(), fragments.len());

        let target_fragment = fragments[1].id() as u32;
        let scope = RoaringBitmap::from_iter([target_fragment]);
        let scoped = open_scalar_index_segments(
            &dataset,
            "value",
            "value_btree",
            Some(&scope),
            None,
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        assert_eq!(scoped.calculate_included_frags().await.unwrap(), scope);

        let logical =
            open_named_scalar_index(&dataset, "value", "value_btree", &NoOpMetricsCollector)
                .await
                .unwrap();
        assert_eq!(logical.index_type(), IndexType::BTree);
        assert_eq!(
            logical.calculate_included_frags().await.unwrap(),
            dataset.fragment_bitmap().as_ref().clone()
        );

        let query = SargableQuery::Equals(ScalarValue::Int32(Some(99)));
        let tracked = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
        let SearchResult::Exact(tracked) = tracked else {
            panic!("BTree search should be exact");
        };
        assert!(tracked.true_rows().is_empty());
        assert!(!tracked.null_rows().is_empty());

        let untracked = logical
            .search_with_options(
                &query,
                SearchOptions::default().with_track_nulls(false),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(untracked, SearchResult::exact(RowAddrTreeMap::default()));

        let combined_bitmap = scalar_index_fragment_bitmap(&dataset, "value", "value_btree")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(combined_bitmap, dataset.fragment_bitmap().as_ref().clone());
    }

    #[tokio::test]
    async fn test_open_scalar_index_segments_keeps_partial_overlap() {
        let test_dir = TempStrDir::default();
        let mut dataset = lance_datagen::gen_batch()
            .col("value", array::step::<Int32Type>())
            .into_dataset(
                test_dir.as_str(),
                FragmentCount::from(4),
                FragmentRowCount::from(16),
            )
            .await
            .unwrap();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        let fragments = dataset.get_fragments();
        let mut segments = Vec::with_capacity(2);
        for pair in fragments.chunks(2) {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
                    .name("value_btree_pairs".to_string())
                    .fragments(pair.iter().map(|fragment| fragment.id() as u32).collect())
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("value_btree_pairs", "value", segments)
            .await
            .unwrap();

        let target_fragment = fragments[1].id() as u32;
        let scoped = open_scalar_index_segments(
            &dataset,
            "value",
            "value_btree_pairs",
            Some(&RoaringBitmap::from_iter([target_fragment])),
            None,
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();

        assert_eq!(
            scoped.calculate_included_frags().await.unwrap(),
            RoaringBitmap::from_iter([fragments[0].id() as u32, target_fragment])
        );
    }

    #[tokio::test]
    async fn test_btree_segment_search_is_exact_across_fragments() {
        let test_dir = TempStrDir::default();
        let dataset = lance_datagen::gen_batch()
            .col("value", array::step::<Int32Type>())
            .into_dataset(
                test_dir.as_str(),
                FragmentCount::from(4),
                FragmentRowCount::from(16),
            )
            .await
            .unwrap();
        let mut dataset = dataset;
        let fragments = dataset.get_fragments();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        let mut segments = Vec::new();

        for fragment in &fragments {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
                    .name("value_btree_search".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }

        dataset
            .commit_existing_index_segments("value_btree_search", "value", segments)
            .await
            .unwrap();

        let logical = open_named_scalar_index(
            &dataset,
            "value",
            "value_btree_search",
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();

        let query = SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(20))),
            Bound::Included(ScalarValue::Int32(Some(43))),
        );
        let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
        let row_addrs = match result {
            SearchResult::Exact(row_addrs) => row_addrs,
            other => panic!(
                "expected exact result from segmented btree, got {:?}",
                other
            ),
        };

        let searched_fragments = row_addrs
            .true_rows()
            .row_addrs()
            .unwrap()
            .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
            .collect::<Vec<_>>();
        assert_eq!(searched_fragments.len(), 24);
        assert_eq!(
            searched_fragments.into_iter().collect::<BTreeSet<_>>(),
            BTreeSet::from([1, 2])
        );
    }

    #[rstest]
    #[case::btree(IndexType::BTree, BuiltinIndexType::BTree)]
    #[case::bitmap(IndexType::Bitmap, BuiltinIndexType::Bitmap)]
    #[tokio::test]
    async fn test_segmented_lookup(
        #[case] index_type: IndexType,
        #[case] builtin: BuiltinIndexType,
    ) {
        let test_dir = TempStrDir::default();
        let mut dataset = lance_datagen::gen_batch()
            .col("value", array::step::<Int32Type>())
            .into_dataset(
                test_dir.as_str(),
                FragmentCount::from(4),
                FragmentRowCount::from(16),
            )
            .await
            .unwrap();
        let params = ScalarIndexParams::for_builtin(builtin);
        let mut segments = Vec::new();
        for fragment in dataset.get_fragments() {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &["value"], index_type, &params)
                    .name("value_idx".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("value_idx", "value", segments)
            .await
            .unwrap();
        let logical =
            open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                .await
                .unwrap();

        // Keys resolve in whichever segment covers them; one absent.
        let keys = Arc::new(arrow_array::Int32Array::from(vec![20, 43, 99, 20, 0]));
        let batches: Vec<RecordBatch> = logical
            .lookup(keys, &NoOpMetricsCollector)
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut pairs = Vec::new();
        for batch in &batches {
            assert_eq!(
                batch.schema(),
                lookup_schema(logical.results_are_row_addresses())
            );
            pairs.extend(
                batch
                    .column(0)
                    .as_primitive::<UInt32Type>()
                    .values()
                    .iter()
                    .copied()
                    .zip(
                        batch
                            .column(1)
                            .as_primitive::<UInt64Type>()
                            .values()
                            .iter()
                            .copied(),
                    ),
            );
        }
        pairs.sort_unstable();
        let addr = |value: u32| u64::from(RowAddress::new_from_parts(value / 16, value % 16));
        assert_eq!(
            pairs,
            vec![(0, addr(20)), (1, addr(43)), (3, addr(20)), (4, addr(0))]
        );

        // A segment's error surfaces before any stream is returned.
        let wrong_type = Arc::new(arrow_array::Int64Array::from(vec![20]));
        let err = logical
            .lookup(wrong_type, &NoOpMetricsCollector)
            .err()
            .unwrap();
        assert!(
            err.to_string().contains("lookup keys have type Int64"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn test_bitmap_segments_commit_and_query_as_logical_index() {
        let test_dir = TempStrDir::default();
        let dataset = lance_datagen::gen_batch()
            .col("value", array::step::<Int32Type>())
            .into_dataset(
                test_dir.as_str(),
                FragmentCount::from(4),
                FragmentRowCount::from(16),
            )
            .await
            .unwrap();
        let mut dataset = dataset;
        let fragments = dataset.get_fragments();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
        let mut staged = Vec::new();

        for fragment_group in fragments.chunks(2) {
            let fragment_ids = fragment_group
                .iter()
                .map(|fragment| fragment.id() as u32)
                .collect::<Vec<_>>();
            let segment =
                CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::Bitmap, &params)
                    .name("value_bitmap".to_string())
                    .fragments(fragment_ids.clone())
                    .execute_uncommitted()
                    .await
                    .unwrap();
            assert_eq!(
                segment
                    .fragment_bitmap
                    .as_ref()
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>(),
                fragment_ids
            );
            let files = segment.files.as_ref().unwrap();
            assert!(files.iter().any(|file| file.path == BITMAP_LOOKUP_NAME));
            assert!(files.iter().all(|file| !file.path.starts_with("part_")));
            staged.push(segment);
        }

        let staged_uuids = staged
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>();
        let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
        assert!(!staged_uuids.contains(&merged.uuid));
        assert_eq!(
            merged
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            fragments
                .iter()
                .map(|fragment| fragment.id() as u32)
                .collect::<Vec<_>>()
        );
        let files = merged.files.as_ref().unwrap();
        assert!(files.iter().any(|file| file.path == BITMAP_LOOKUP_NAME));
        assert!(files.iter().all(|file| !file.path.starts_with("part_")));

        dataset
            .commit_existing_index_segments("value_bitmap", "value", vec![merged])
            .await
            .unwrap();

        let committed = dataset.load_indices_by_name("value_bitmap").await.unwrap();
        assert_eq!(committed.len(), 1);
        assert_eq!(
            scalar_index_fragment_bitmap(&dataset, "value", "value_bitmap")
                .await
                .unwrap()
                .unwrap(),
            dataset.fragment_bitmap().as_ref().clone()
        );

        let logical =
            open_named_scalar_index(&dataset, "value", "value_bitmap", &NoOpMetricsCollector)
                .await
                .unwrap();
        assert_eq!(logical.index_type(), IndexType::Bitmap);

        let query = SargableQuery::Equals(ScalarValue::Int32(Some(20)));
        let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
        let row_addrs = match result {
            SearchResult::Exact(row_addrs) => row_addrs,
            other => panic!(
                "expected exact result from segmented bitmap, got {:?}",
                other
            ),
        };

        let searched_fragments = row_addrs
            .true_rows()
            .row_addrs()
            .unwrap()
            .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
            .collect::<Vec<_>>();
        assert_eq!(searched_fragments, vec![1]);
    }

    #[tokio::test]
    async fn test_zonemap_segment_search_keeps_fragment_ids() {
        let dataset = lance_datagen::gen_batch()
            .col("value", array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(16))
            .await
            .unwrap();
        let mut dataset = dataset;
        let target_fragment = dataset.get_fragments()[2].id() as u32;
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);

        let segment =
            CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                .name("value_zonemap_single_fragment".to_string())
                .fragments(vec![target_fragment])
                .execute_uncommitted()
                .await
                .unwrap();

        dataset
            .commit_existing_index_segments("value_zonemap_single_fragment", "value", vec![segment])
            .await
            .unwrap();

        let logical = open_named_scalar_index(
            &dataset,
            "value",
            "value_zonemap_single_fragment",
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();

        assert_eq!(
            logical
                .calculate_included_frags()
                .await
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![target_fragment]
        );

        let query = SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(0))),
            Bound::Included(ScalarValue::Int32(Some(10_000))),
        );
        let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
        let searched_fragments = result
            .row_addrs()
            .true_rows()
            .row_addrs()
            .unwrap()
            .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
            .collect::<Vec<_>>();
        assert!(!searched_fragments.is_empty());
        assert!(
            searched_fragments
                .iter()
                .all(|fragment_id| *fragment_id == target_fragment)
        );
    }

    #[tokio::test]
    async fn test_merge_existing_index_segments_supports_zonemap_segments() {
        let dataset = lance_datagen::gen_batch()
            .col("value", array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(16))
            .await
            .unwrap();
        let mut dataset = dataset;
        let fragments = dataset.get_fragments();
        let zonemap_params = lance_index::scalar::zonemap::ZoneMapIndexBuilderParams::new(8);
        let params_json = serde_json::to_value(&zonemap_params).unwrap();
        let params =
            ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap).with_params(&params_json);
        let mut staged = Vec::new();

        for fragment in &fragments {
            let segment =
                CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                    .name("value_zonemap_merged".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap();
            staged.push(segment);
        }

        let staged_uuids = staged
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>();
        let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
        assert!(!staged_uuids.contains(&merged.uuid));
        assert_eq!(
            merged
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            fragments
                .iter()
                .map(|fragment| fragment.id() as u32)
                .collect::<Vec<_>>()
        );
        assert!(
            merged
                .files
                .as_ref()
                .unwrap()
                .iter()
                .any(|file| file.path == "zonemap.lance")
        );

        dataset
            .commit_existing_index_segments("value_zonemap_merged", "value", vec![merged])
            .await
            .unwrap();

        let committed = dataset
            .load_indices_by_name("value_zonemap_merged")
            .await
            .unwrap();
        assert_eq!(committed.len(), 1);

        let logical = open_named_scalar_index(
            &dataset,
            "value",
            "value_zonemap_merged",
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        assert_eq!(logical.index_type(), IndexType::ZoneMap);
        assert_eq!(
            logical.statistics().unwrap()["rows_per_zone"],
            serde_json::json!(8)
        );
        assert_eq!(
            logical.calculate_included_frags().await.unwrap(),
            dataset.fragment_bitmap().as_ref().clone()
        );

        let query = SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(0))),
            Bound::Included(ScalarValue::Int32(Some(10_000))),
        );
        let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
        let searched_fragments = result
            .row_addrs()
            .true_rows()
            .row_addrs()
            .unwrap()
            .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
            .collect::<BTreeSet<_>>();
        assert_eq!(
            searched_fragments,
            fragments
                .iter()
                .map(|fragment| fragment.id() as u32)
                .collect::<BTreeSet<_>>()
        );

        let selective_query = SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(20))),
            Bound::Included(ScalarValue::Int32(Some(43))),
        );
        let selective_result = logical
            .search(&selective_query, &NoOpMetricsCollector)
            .await
            .unwrap();
        let selective_fragments = selective_result
            .row_addrs()
            .true_rows()
            .row_addrs()
            .unwrap()
            .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
            .collect::<BTreeSet<_>>();
        assert_eq!(
            selective_fragments,
            fragments[1..=2]
                .iter()
                .map(|fragment| fragment.id() as u32)
                .collect::<BTreeSet<_>>()
        );
    }

    #[tokio::test]
    async fn test_merge_existing_zonemap_segments_drops_retired_fragments() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let reader = lance_datagen::gen_batch()
            .col("value", array::step::<Int32Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(64),
                lance_datagen::BatchCount::from(2),
            );
        let mut dataset = Dataset::write(
            reader,
            &dataset_uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                mode: WriteMode::Overwrite,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
        let mut staged = Vec::new();
        for fragment in dataset.get_fragments() {
            staged.push(
                CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                    .name("value_zonemap_retired".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("value_zonemap_retired", "value", staged)
            .await
            .unwrap();

        dataset.delete("value < 16").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 64,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let live_frags = dataset.fragment_bitmap().as_ref().clone();
        assert!(!live_frags.contains(0), "compaction should retire frag 0");

        let merged = dataset
            .merge_existing_index_segments(
                dataset
                    .load_indices_by_name("value_zonemap_retired")
                    .await
                    .unwrap(),
            )
            .await
            .unwrap();
        let coverage = merged.fragment_bitmap.as_ref().unwrap();
        assert!(!coverage.contains(0), "must drop retired frag 0");
        assert!(coverage.contains(1), "must keep live indexed frag 1");

        let field_path = dataset.schema().field_path(merged.fields[0]).unwrap();
        let index = crate::index::scalar::open_scalar_index(
            &dataset,
            &field_path,
            &merged,
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        let query = SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(0))),
            Bound::Excluded(ScalarValue::Int32(Some(16))),
        );
        let searched_fragments = index
            .search(&query, &NoOpMetricsCollector)
            .await
            .unwrap()
            .row_addrs()
            .true_rows()
            .row_addrs()
            .unwrap()
            .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
            .collect::<BTreeSet<_>>();
        assert!(
            searched_fragments.is_empty(),
            "must filter retired-fragment zones"
        );
    }

    #[tokio::test]
    async fn test_merge_then_commit_zonemap_segment_ignores_retired_fragment_coverage() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let reader = lance_datagen::gen_batch()
            .col("value", array::step::<Int32Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(64),
                lance_datagen::BatchCount::from(2),
            );
        let mut dataset = Dataset::write(
            reader,
            &dataset_uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                mode: WriteMode::Overwrite,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
        let segment =
            CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                .name("value_zonemap_replace_retired".to_string())
                .execute_uncommitted()
                .await
                .unwrap();
        let original_coverage = segment.fragment_bitmap.as_ref().unwrap().clone();
        assert!(original_coverage.contains(0));
        assert!(original_coverage.contains(1));

        dataset
            .commit_existing_index_segments("value_zonemap_replace_retired", "value", vec![segment])
            .await
            .unwrap();

        dataset.delete("value < 16").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 64,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let live_frags = dataset.fragment_bitmap().as_ref().clone();
        assert!(!live_frags.contains(0), "compaction should retire frag 0");

        let merged = dataset
            .merge_existing_index_segments(
                dataset
                    .load_indices_by_name("value_zonemap_replace_retired")
                    .await
                    .unwrap(),
            )
            .await
            .unwrap();
        let merged_coverage = merged.fragment_bitmap.as_ref().unwrap().clone();
        let merged_uuid = merged.uuid;

        dataset
            .commit_existing_index_segments("value_zonemap_replace_retired", "value", vec![merged])
            .await
            .unwrap();

        let committed = dataset
            .load_indices_by_name("value_zonemap_replace_retired")
            .await
            .unwrap();
        assert_eq!(committed.len(), 1);
        assert_eq!(committed[0].uuid, merged_uuid);

        let combined_bitmap =
            scalar_index_fragment_bitmap(&dataset, "value", "value_zonemap_replace_retired")
                .await
                .unwrap()
                .unwrap();
        assert_eq!(combined_bitmap, merged_coverage);
    }

    #[tokio::test]
    async fn test_merge_existing_index_segments_rejects_mismatched_zonemap_params() {
        let dataset = lance_datagen::gen_batch()
            .col("value", array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(16))
            .await
            .unwrap();
        let mut dataset = dataset;
        let fragments = dataset.get_fragments();
        let mut staged = Vec::new();

        for (fragment, rows_per_zone) in fragments.iter().zip([8, 16]) {
            let zonemap_params =
                lance_index::scalar::zonemap::ZoneMapIndexBuilderParams::new(rows_per_zone);
            let params_json = serde_json::to_value(&zonemap_params).unwrap();
            let params =
                ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap).with_params(&params_json);
            let segment =
                CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                    .name("value_zonemap_mismatched".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap();
            staged.push(segment);
        }

        let err = dataset
            .merge_existing_index_segments(staged)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("different rows_per_zone values"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_commit_existing_zonemap_segments_replaces_overlapping_segments() {
        let dataset = lance_datagen::gen_batch()
            .col("value", array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(16))
            .await
            .unwrap();
        let mut dataset = dataset;
        let fragments = dataset.get_fragments();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);

        let mut first_segments = Vec::new();
        for fragment in &fragments {
            first_segments.push(
                CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                    .name("value_zonemap_replace".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }

        dataset
            .commit_existing_index_segments("value_zonemap_replace", "value", first_segments)
            .await
            .unwrap();

        let mut replacement_segments = Vec::new();
        for fragment in &fragments {
            replacement_segments.push(
                CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::ZoneMap, &params)
                    .name("value_zonemap_replace".to_string())
                    .replace(true)
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        let replacement_uuids = replacement_segments
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>();

        dataset
            .commit_existing_index_segments("value_zonemap_replace", "value", replacement_segments)
            .await
            .unwrap();

        let committed = dataset
            .load_indices_by_name("value_zonemap_replace")
            .await
            .unwrap();
        assert_eq!(committed.len(), fragments.len());
        assert_eq!(
            committed
                .iter()
                .map(|segment| segment.uuid)
                .collect::<Vec<_>>(),
            replacement_uuids
        );
        assert_eq!(
            scalar_index_fragment_bitmap(&dataset, "value", "value_zonemap_replace")
                .await
                .unwrap()
                .unwrap(),
            dataset.fragment_bitmap().as_ref().clone()
        );
    }

    #[tokio::test]
    async fn test_fmindex_segments_commit_and_query_as_logical_index() {
        let test_dir = TempStrDir::default();

        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "text",
            arrow_schema::DataType::Utf8,
            false,
        )]));
        let write_params = crate::dataset::write::WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        };
        let batches = vec![
            arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::StringArray::from(vec![
                    "the quick brown fox",
                    "jumps over the lazy dog",
                    "hello world from rust",
                    "pack my box with five dozen liquor jugs",
                    "how vexingly quick daft zebras jump",
                    "the five boxing wizards jump quickly",
                    "sphinx of black quartz judge my vow",
                    "two driven jocks help fax my big quiz",
                    "waltz bad nymph for quick jigs vex",
                    "glib jocks quiz nymph to vex dwarf",
                    "quick brown fox jumps again here",
                    "lazy dog sleeps under the tree",
                ]))],
            )
            .unwrap(),
        ];
        let reader =
            arrow_array::RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(reader, test_dir.as_str(), Some(write_params))
            .await
            .unwrap();

        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 3);

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
        let mut segments = Vec::new();
        for fragment in &fragments {
            let segment = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Fm, &params)
                .name("text_fmindex".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap();

            assert_eq!(
                segment
                    .fragment_bitmap
                    .as_ref()
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>(),
                vec![fragment.id() as u32]
            );
            segments.push(segment);
        }

        dataset
            .commit_existing_index_segments("text_fmindex", "text", segments)
            .await
            .unwrap();

        let committed = dataset.load_indices_by_name("text_fmindex").await.unwrap();
        assert_eq!(committed.len(), fragments.len());

        let logical =
            open_named_scalar_index(&dataset, "text", "text_fmindex", &NoOpMetricsCollector)
                .await
                .unwrap();
        assert_eq!(logical.index_type(), IndexType::Fm);

        let query = lance_index::scalar::TextQuery::StringContains("quick".to_string());
        let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
        let row_addrs = match result {
            SearchResult::Exact(row_addrs) => row_addrs,
            other => panic!(
                "expected exact result from segmented fmindex, got {:?}",
                other
            ),
        };
        let match_count = row_addrs.true_rows().row_addrs().unwrap().count();
        assert_eq!(
            match_count, 5,
            "expected exactly 5 matches for 'quick', got {match_count}"
        );

        // Verify fragment coverage via manifest metadata (not calculate_included_frags,
        // which derives from row addresses and may not encode fragment IDs for all layouts)
        assert_eq!(
            scalar_index_fragment_bitmap(&dataset, "text", "text_fmindex")
                .await
                .unwrap()
                .unwrap(),
            dataset.fragment_bitmap().as_ref().clone()
        );
    }

    #[tokio::test]
    async fn test_fmindex_segments_merge_and_query() {
        let test_dir = TempStrDir::default();

        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "text",
            arrow_schema::DataType::Utf8,
            false,
        )]));
        let write_params = crate::dataset::write::WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        };
        let batches = vec![
            arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::StringArray::from(vec![
                    "alpha beta gamma delta",
                    "beta gamma delta epsilon",
                    "gamma delta epsilon zeta",
                    "delta epsilon zeta eta",
                    "epsilon zeta eta theta",
                    "zeta eta theta iota",
                    "eta theta iota kappa",
                    "theta iota kappa lambda",
                ]))],
            )
            .unwrap(),
        ];
        let reader =
            arrow_array::RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(reader, test_dir.as_str(), Some(write_params))
            .await
            .unwrap();

        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 2);

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
        let mut staged = Vec::new();
        for fragment in &fragments {
            let segment = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Fm, &params)
                .name("text_fmindex_merge".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap();
            staged.push(segment);
        }
        assert_eq!(staged.len(), 2);

        let staged_uuids = staged.iter().map(|s| s.uuid).collect::<Vec<_>>();
        let merged = dataset.merge_existing_index_segments(staged).await.unwrap();

        assert!(!staged_uuids.contains(&merged.uuid));
        assert_eq!(
            merged
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            fragments.iter().map(|f| f.id() as u32).collect::<Vec<_>>()
        );

        dataset
            .commit_existing_index_segments("text_fmindex_merge", "text", vec![merged])
            .await
            .unwrap();

        let committed = dataset
            .load_indices_by_name("text_fmindex_merge")
            .await
            .unwrap();
        assert_eq!(committed.len(), 1);

        let logical = open_named_scalar_index(
            &dataset,
            "text",
            "text_fmindex_merge",
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        assert_eq!(logical.index_type(), IndexType::Fm);

        let query = lance_index::scalar::TextQuery::StringContains("delta".to_string());
        let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
        let row_addrs = match result {
            SearchResult::Exact(row_addrs) => row_addrs,
            other => panic!("expected exact result from merged fmindex, got {:?}", other),
        };
        assert_eq!(row_addrs.true_rows().row_addrs().unwrap().count(), 4);

        let query = lance_index::scalar::TextQuery::StringContains("nonexistent".to_string());
        let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
        let row_addrs = match result {
            SearchResult::Exact(row_addrs) => row_addrs,
            other => panic!("expected exact result from merged fmindex, got {:?}", other),
        };
        assert_eq!(row_addrs.true_rows().row_addrs().unwrap().count(), 0);
    }

    #[tokio::test]
    async fn test_fmindex_merge_after_compaction_drops_retired_fragments() {
        use crate::dataset::write::WriteParams;

        let test_dir = TempStrDir::default();

        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "text",
            arrow_schema::DataType::Utf8,
            false,
        )]));
        // Create two fragments with 4 rows each so compaction can retire one
        let write_params = WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let batches = vec![
            arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::StringArray::from(vec![
                    "alpha beta gamma",
                    "beta gamma delta",
                    "gamma delta epsilon",
                    "delta epsilon zeta",
                    "epsilon zeta eta",
                    "zeta eta theta",
                    "eta theta iota",
                    "theta iota kappa",
                ]))],
            )
            .unwrap(),
        ];
        let reader =
            arrow_array::RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(reader, test_dir.as_str(), Some(write_params))
            .await
            .unwrap();

        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 2);

        // Build per-fragment FM-Index segments and commit
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
        let mut staged = Vec::new();
        for fragment in &fragments {
            let segment = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Fm, &params)
                .name("text_fmindex_compact".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap();
            staged.push(segment);
        }
        dataset
            .commit_existing_index_segments("text_fmindex_compact", "text", staged)
            .await
            .unwrap();

        // Verify initial state: 2 segments, both fragments live
        let committed = dataset
            .load_indices_by_name("text_fmindex_compact")
            .await
            .unwrap();
        assert_eq!(committed.len(), 2);

        // Delete rows from fragment 0 to trigger compaction retirement
        dataset.delete("text = 'alpha beta gamma'").await.unwrap();
        dataset.delete("text = 'beta gamma delta'").await.unwrap();
        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 4,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let live_frags: RoaringBitmap = dataset
            .get_fragments()
            .iter()
            .map(|f| f.id() as u32)
            .collect();
        assert!(
            !live_frags.contains(0),
            "compaction should retire fragment 0"
        );

        // Merge: the retired fragment should be dropped from coverage
        let segments = dataset
            .load_indices_by_name("text_fmindex_compact")
            .await
            .unwrap();
        let merged = dataset
            .merge_existing_index_segments(segments)
            .await
            .unwrap();

        let coverage = merged.fragment_bitmap.as_ref().unwrap();
        assert!(
            !coverage.contains(0),
            "merged coverage must drop retired fragment 0"
        );
        assert!(
            coverage.contains(1),
            "merged coverage must keep live fragment 1"
        );

        // Commit the merged segment and verify search works
        dataset
            .commit_existing_index_segments("text_fmindex_compact", "text", vec![merged])
            .await
            .unwrap();

        let committed = dataset
            .load_indices_by_name("text_fmindex_compact")
            .await
            .unwrap();
        assert_eq!(committed.len(), 1);

        let logical = open_named_scalar_index(
            &dataset,
            "text",
            "text_fmindex_compact",
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();

        // "alpha" only existed in the deleted/retired rows
        let query = lance_index::scalar::TextQuery::StringContains("alpha".to_string());
        let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
        let row_addrs = match result {
            SearchResult::Exact(row_addrs) => row_addrs,
            other => panic!("expected exact result from merged fmindex, got {:?}", other),
        };
        assert_eq!(
            row_addrs.true_rows().row_addrs().unwrap().count(),
            0,
            "deleted rows from retired fragment should not appear in merged index"
        );

        // "theta" exists in fragment 1 rows only
        let query = lance_index::scalar::TextQuery::StringContains("theta".to_string());
        let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
        let row_addrs = match result {
            SearchResult::Exact(row_addrs) => row_addrs,
            other => panic!("expected exact result from merged fmindex, got {:?}", other),
        };
        assert!(
            row_addrs.true_rows().row_addrs().unwrap().count() > 0,
            "rows from live fragment should still be searchable"
        );
    }

    #[rstest::rstest]
    #[case::plain(false)]
    #[case::json(true)]
    #[tokio::test]
    async fn test_ngram_segment_merge_rebuilds_after_deferred_compaction(#[case] json: bool) {
        let test_dir = TempStrDir::default();
        let mut field = arrow_schema::Field::new("text", arrow_schema::DataType::Utf8, true);
        if json {
            field = field.with_metadata(std::collections::HashMap::from([(
                lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
                lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
            )]));
        }
        let schema = Arc::new(arrow_schema::Schema::new(vec![field]));
        let make_batch = |values: Vec<Option<&str>>| {
            let values = values
                .into_iter()
                .map(|value| {
                    value.map(|value| {
                        if json {
                            serde_json::json!({"x": value}).to_string()
                        } else {
                            value.to_string()
                        }
                    })
                })
                .collect::<Vec<_>>();
            arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::StringArray::from(values))],
            )
            .unwrap()
        };
        let reader = arrow_array::RecordBatchIterator::new(
            vec![Ok(make_batch(vec![Some("alpha needle"), None]))],
            schema.clone(),
        );
        Dataset::write(
            reader,
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let appended = arrow_array::RecordBatchIterator::new(
            vec![Ok(make_batch(vec![
                Some("beta needle"),
                Some("gamma stack"),
            ]))],
            schema.clone(),
        );
        let mut dataset = Dataset::write(
            appended,
            test_dir.as_str(),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let (index_type, params) = if json {
            (
                IndexType::Scalar,
                ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
                    "path": "x", "target_index_type": "ngram",
                })),
            )
        } else {
            (
                IndexType::NGram,
                ScalarIndexParams::for_builtin(BuiltinIndexType::NGram),
            )
        };
        let mut segments = Vec::new();
        for fragment in dataset.get_fragments() {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &["text"], index_type, &params)
                    .name("text_ngram".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        let source_version = segments[0].dataset_version;
        dataset
            .create_index(
                &["text"],
                index_type,
                Some("compaction_guard".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();

        let metrics = compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 10,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(metrics.fragments_removed > 0 && metrics.fragments_added > 0);
        assert!(dataset.version().version > source_version);

        if !json {
            let direct_commit_err = dataset
                .commit_existing_index_segments("text_ngram_direct", "text", segments.clone())
                .await
                .unwrap_err();
            assert!(
                direct_commit_err
                    .to_string()
                    .contains("must be rebuilt or merged")
            );
        }

        let old_postings: Vec<_> = segments
            .iter()
            .map(|segment| {
                format!(
                    "{}/{}",
                    segment.uuid,
                    lance_index::scalar::ngram::POSTINGS_FILENAME,
                )
            })
            .collect();
        let store = dataset.storage(None).await.unwrap();
        store.io_stats_incremental();
        let rebuild_version = dataset.version().version;
        let merged = dataset
            .merge_existing_index_segments(segments)
            .await
            .unwrap();
        let reads = store.io_stats_incremental();
        assert!(
            reads.requests.iter().all(|request| {
                request.method == "head"
                    || old_postings
                        .iter()
                        .all(|file| !request.path.as_ref().ends_with(file))
            }),
            "rebuilding must not read the old postings"
        );
        assert_eq!(merged.dataset_version, rebuild_version);
        dataset
            .commit_existing_index_segments("text_ngram", "text", vec![merged])
            .await
            .unwrap();

        let committed = dataset.load_indices_by_name("text_ngram").await.unwrap();
        assert_eq!(committed.len(), 1);
        assert_eq!(committed[0].dataset_version, rebuild_version);
        assert_eq!(
            committed[0].fragment_bitmap.as_ref().unwrap(),
            dataset.fragment_bitmap().as_ref()
        );

        let logical =
            open_named_scalar_index(&dataset, "text", "text_ngram", &NoOpMetricsCollector)
                .await
                .unwrap();
        let query = lance_index::scalar::TextQuery::StringContains("needle".to_string());
        let query: Arc<dyn lance_index::scalar::AnyQuery> = if json {
            Arc::new(lance_index::scalar::json::JsonQuery::new(
                Arc::new(query),
                "x".into(),
            ))
        } else {
            Arc::new(query)
        };
        let result = logical
            .search(query.as_ref(), &NoOpMetricsCollector)
            .await
            .unwrap();
        let row_addrs = match result {
            SearchResult::AtMost(row_addrs) => row_addrs,
            other => panic!("expected AtMost result from ngram, got {other:?}"),
        };

        let predicate = if json {
            "contains(json_get_string(text, 'x'), 'needle')"
        } else {
            "contains(text, 'needle')"
        };
        let expected = dataset
            .scan()
            .use_scalar_index(false)
            .with_row_address()
            .filter(predicate)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let expected_addrs: RowAddrTreeMap = expected[ROW_ADDR]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .collect();
        assert_eq!(row_addrs.true_rows(), expected_addrs);
    }

    #[tokio::test]
    async fn test_ngram_segment_merge_rejects_retired_coverage_without_remap() {
        let test_dir = TempStrDir::default();
        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "text",
            arrow_schema::DataType::Utf8,
            true,
        )]));
        let make_batch = |values| {
            arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::StringArray::from(values))],
            )
            .unwrap()
        };
        let reader = arrow_array::RecordBatchIterator::new(
            vec![Ok(make_batch(vec!["alpha", "beta"]))],
            schema.clone(),
        );
        Dataset::write(
            reader,
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let appended = arrow_array::RecordBatchIterator::new(
            vec![Ok(make_batch(vec!["gamma", "delta"]))],
            schema,
        );
        let mut dataset = Dataset::write(
            appended,
            test_dir.as_str(),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::NGram);
        let mut segments = Vec::new();
        for fragment in dataset.get_fragments() {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::NGram, &params)
                    .name("text_ngram".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 10,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        // No committed index needs the compaction's record, so trim drops it
        // and nothing maps the retired coverage.
        crate::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut dataset)
            .await
            .unwrap();

        let direct_err = dataset
            .commit_existing_index_segments("text_ngram", "text", segments.clone())
            .await
            .unwrap_err();
        assert!(direct_err.to_string().contains("must be rebuilt or merged"));

        let merge_err = dataset
            .merge_existing_index_segments(segments)
            .await
            .unwrap_err();
        assert!(
            merge_err
                .to_string()
                .contains("no applicable fragment-reuse mapping is available")
        );
    }

    #[tokio::test]
    async fn test_fmindex_merge_filters_retired_fragment_addresses() {
        let test_dir = TempStrDir::default();

        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "text",
            arrow_schema::DataType::Utf8,
            false,
        )]));
        let write_params = crate::dataset::write::WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let batches = vec![
            arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::StringArray::from(vec![
                    "alpha beta gamma",
                    "beta gamma delta",
                    "gamma delta epsilon",
                    "delta epsilon zeta",
                    "epsilon zeta eta",
                    "zeta eta theta",
                    "eta theta iota",
                    "theta iota kappa",
                ]))],
            )
            .unwrap(),
        ];
        let reader =
            arrow_array::RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(reader, test_dir.as_str(), Some(write_params))
            .await
            .unwrap();

        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 2);

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
        let segment = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Fm, &params)
            .name("text_fmindex_shrink".to_string())
            .fragments(fragments.iter().map(|f| f.id() as u32).collect())
            .execute_uncommitted()
            .await
            .unwrap();
        let source_uuid = segment.uuid;
        let unchanged = dataset
            .merge_existing_index_segments(vec![segment.clone()])
            .await
            .unwrap();
        assert_eq!(unchanged.uuid, source_uuid);

        // Retire fragment 0: delete its rows and compact it away.
        dataset.delete("text = 'alpha beta gamma'").await.unwrap();
        dataset.delete("text = 'beta gamma delta'").await.unwrap();
        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 4,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let live_frags: RoaringBitmap = dataset
            .get_fragments()
            .iter()
            .map(|f| f.id() as u32)
            .collect();
        assert!(
            !live_frags.contains(0),
            "compaction should retire fragment 0"
        );
        assert!(live_frags.contains(1), "fragment 1 should stay live");

        // Filter the retired fragment without rebuilding its BWT.
        let merged = dataset
            .merge_existing_index_segments(vec![segment])
            .await
            .unwrap();
        assert_ne!(
            merged.uuid, source_uuid,
            "filtered partitions must be written to a new segment"
        );
        assert_eq!(
            merged
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![1]
        );
    }

    /// Legacy storage counts through MaterializeIndexExec. Deleting the unselected
    /// segment directory must still leave the selected segment countable.
    #[tokio::test]
    async fn legacy_storage_count_opens_only_selected_segment() {
        let test_dir = TempStrDir::default();
        let mut dataset = lance_datagen::gen_batch()
            .col("i", array::step::<Int32Type>())
            .into_dataset_with_params(
                test_dir.as_str(),
                FragmentCount::from(2),
                FragmentRowCount::from(4),
                Some(WriteParams {
                    max_rows_per_file: 4,
                    data_storage_version: Some(lance_file::version::LanceFileVersion::Legacy),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        assert_eq!(
            dataset.manifest.data_storage_format.lance_file_format(),
            lance_file::version::ConcreteFileVersion::V1
        );

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        let fragment_ids: Vec<u32> = dataset
            .get_fragments()
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect();
        let mut segments = Vec::new();
        for fragment_id in &fragment_ids {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &["i"], IndexType::BTree, &params)
                    .name("i_idx".to_string())
                    .fragments(vec![*fragment_id])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("i_idx", "i", segments)
            .await
            .unwrap();
        let committed = dataset.load_indices_by_name("i_idx").await.unwrap();
        let selected = committed[0].uuid;
        let omitted = committed[1].uuid;
        assert_eq!(
            dataset
                .count_indexed_rows("i_idx", "i >= 0", Some(&[selected]), None)
                .await
                .unwrap(),
            4
        );

        let omitted_dir = std::path::Path::new(test_dir.as_str())
            .join("_indices")
            .join(omitted.to_string());
        assert!(omitted_dir.is_dir(), "{}", omitted_dir.display());
        std::fs::remove_dir_all(&omitted_dir).unwrap();
        drop(dataset);

        let dataset = Dataset::open(test_dir.as_str()).await.unwrap();
        assert_eq!(
            dataset
                .count_indexed_rows("i_idx", "i >= 0", Some(&[selected]), None)
                .await
                .unwrap(),
            4
        );
        dataset
            .count_indexed_rows("i_idx", "i >= 0", Some(&[omitted]), None)
            .await
            .unwrap_err();
    }

    /// Rows matching `filter`; asserts the plan uses the scalar index iff `use_index`.
    async fn count(dataset: &Dataset, filter: &str, use_index: bool) -> usize {
        let mut scan = dataset.scan();
        scan.project(&["id"])
            .unwrap()
            .use_scalar_index(use_index)
            .filter(filter)
            .unwrap();
        let plan = scan.explain_plan(true).await.unwrap();
        assert_eq!(plan.contains("ScalarIndexQuery"), use_index, "{plan}");
        scan.try_into_batch().await.unwrap().num_rows()
    }

    /// An update moves the row with `id = 0` to a new fragment (keeping its row id) and an
    /// append-only optimize gives that fragment its own segment, so the old segment still
    /// maps `id = 0` to the moved row. That stale posting must not be reported. On a
    /// stable-row-id dataset, Bitmap, BTree and zone map hits are all row addresses, so none
    /// of them must be restricted by the row-id mask.
    #[rstest]
    #[case::bitmap(IndexType::Bitmap, BuiltinIndexType::Bitmap, true)]
    #[case::btree(IndexType::BTree, BuiltinIndexType::BTree, true)]
    #[case::zone_map(IndexType::ZoneMap, BuiltinIndexType::ZoneMap, true)]
    #[tokio::test]
    async fn stale_posting_after_update_with_stable_row_ids(
        #[case] index_type: IndexType,
        #[case] builtin: BuiltinIndexType,
        #[case] row_addresses: bool,
    ) {
        let dir = TempStrDir::default();
        let batch =
            arrow_array::record_batch!(("id", UInt32, (0..256u32).collect::<Vec<_>>())).unwrap();
        let reader = arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let params = WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let mut dataset = Dataset::write(reader, dir.as_str(), Some(params))
            .await
            .unwrap();
        let index_params = ScalarIndexParams::for_builtin(builtin);
        dataset
            .create_index(
                &["id"],
                index_type,
                Some("id_idx".into()),
                &index_params,
                true,
            )
            .await
            .unwrap();
        let segments = dataset.load_indices_by_name("id_idx").await.unwrap();
        assert_eq!(segments[0].results_are_row_addrs(), row_addresses);
        assert_eq!(count(&dataset, "id = 0", true).await, 1);

        let mut dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id = 0")
            .unwrap()
            .set("id", "1000")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        assert_eq!(count(&dataset, "id = 0", true).await, 0);

        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_eq!(
            dataset.load_indices_by_name("id_idx").await.unwrap().len(),
            2
        );

        assert_eq!(count(&dataset, "id = 0", false).await, 0);
        assert_eq!(count(&dataset, "id = 1000", true).await, 1);
        assert_eq!(count(&dataset, "id = 0", true).await, 0);

        // Lookup leaves deletions to the caller, so with row-address hits the
        // stale posting comes back only as the deleted old copy of the row.
        if index_type != IndexType::ZoneMap {
            let logical = open_named_scalar_index(&dataset, "id", "id_idx", &NoOpMetricsCollector)
                .await
                .unwrap();
            assert!(logical.results_are_row_addresses());
            let keys = Arc::new(arrow_array::UInt32Array::from(vec![0, 1000]));
            let batches: Vec<RecordBatch> = logical
                .lookup(keys, &NoOpMetricsCollector)
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let mut matches = Vec::new();
            for batch in &batches {
                let key_indices = batch.column(0).as_primitive::<UInt32Type>();
                let rows = batch.column(1).as_primitive::<UInt64Type>();
                for (key_index, row) in key_indices.values().iter().zip(rows.values()) {
                    let row = RowAddress::from(*row);
                    let deleted = dataset
                        .get_fragment(row.fragment_id() as usize)
                        .unwrap()
                        .get_deletion_vector()
                        .await
                        .unwrap()
                        .is_some_and(|deletions| deletions.contains(row.row_offset()));
                    matches.push((*key_index, deleted));
                }
            }
            matches.sort_unstable();
            assert_eq!(matches, vec![(0, true), (1, false)]);
        }
    }

    /// Sorted `id`s of the rows matching `filter`, with or without the scalar index.
    async fn matching_ids(dataset: &Dataset, filter: &str, use_index: bool) -> Vec<i32> {
        let mut scan = dataset.scan();
        scan.project(&["id"])
            .unwrap()
            .use_scalar_index(use_index)
            .filter(filter)
            .unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        ids
    }

    async fn value_idx_coverage(dataset: &Dataset, uuid: uuid::Uuid) -> RoaringBitmap {
        dataset
            .load_indices_by_name("value_idx")
            .await
            .unwrap()
            .into_iter()
            .find(|segment| segment.uuid == uuid)
            .and_then(|segment| segment.fragment_bitmap)
            .unwrap()
    }

    /// A `RewriteColumns` merge_insert gives ids 5 (a null) and 6 of fragment 1 new values in
    /// place: the rows keep their addresses, and the commit takes fragment 1 out of segment
    /// A's coverage while A's files keep the old entries. Once an optimize indexes fragment 1
    /// into another segment, the union of coverage spans it again, so only restricting each
    /// segment to its own coverage keeps A's old entries out of the answer.
    #[rstest]
    #[tokio::test]
    async fn stale_entries_after_in_place_rewrite(
        #[values(
            IndexType::BTree,
            IndexType::Bitmap,
            IndexType::BloomFilter,
            IndexType::ZoneMap
        )]
        index_type: IndexType,
        #[values(false, true)] stable_row_ids: bool,
        #[values(false, true)] append_optimize: bool,
    ) {
        let first = arrow_array::record_batch!(
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
            (
                "value",
                Int32,
                [
                    Some(0),
                    None,
                    Some(2),
                    Some(3),
                    Some(4),
                    None,
                    Some(6),
                    Some(7)
                ]
            ),
            ("other", Utf8, ["a", "b", "c", "d", "e", "f", "g", "h"])
        )
        .unwrap();
        let mut dataset = Dataset::write(
            arrow_array::RecordBatchIterator::new(vec![Ok(first.clone())], first.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["value"],
                index_type,
                Some("value_idx".into()),
                &ScalarIndexParams::for_builtin(index_type.try_into().unwrap()),
                false,
            )
            .await
            .unwrap();
        let segment_a = dataset.load_indices_by_name("value_idx").await.unwrap()[0].uuid;
        let second = arrow_array::record_batch!(
            ("id", Int32, [8, 9, 10, 11]),
            ("value", Int32, [Some(8), None, Some(10), Some(11)]),
            ("other", Utf8, ["i", "j", "k", "l"])
        )
        .unwrap();
        dataset
            .append(
                arrow_array::RecordBatchIterator::new(vec![Ok(second.clone())], second.schema()),
                None,
            )
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_eq!(
            dataset
                .load_indices_by_name("value_idx")
                .await
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            value_idx_coverage(&dataset, segment_a).await,
            RoaringBitmap::from_iter([0, 1])
        );

        let source =
            arrow_array::record_batch!(("id", Int32, [5, 6]), ("value", Int32, [500, 600]))
                .unwrap();
        let (dataset, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_owned()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .write_mode(MergeInsertWriteMode::RewriteColumns)
            .try_build()
            .unwrap()
            .execute_batches(vec![source])
            .await
            .unwrap();
        let mut dataset = dataset.as_ref().clone();
        assert_eq!(
            dataset
                .fragments()
                .iter()
                .map(|fragment| fragment.id)
                .collect::<Vec<_>>(),
            vec![0, 1, 2],
            "the rewrite patches fragment 1 in place"
        );
        assert_eq!(
            value_idx_coverage(&dataset, segment_a).await,
            RoaringBitmap::from_iter([0])
        );

        let options = if append_optimize {
            OptimizeOptions::append()
        } else {
            OptimizeOptions::default()
        };
        dataset.optimize_indices(&options).await.unwrap();
        let segments = dataset.load_indices_by_name("value_idx").await.unwrap();
        assert_eq!(segments.len(), if append_optimize { 3 } else { 2 });
        assert_eq!(
            value_idx_coverage(&dataset, segment_a).await,
            RoaringBitmap::from_iter([0]),
            "segment A is left as it was"
        );
        assert!(
            segments.iter().any(|segment| segment.uuid != segment_a
                && segment.fragment_bitmap.as_ref().unwrap().contains(1)),
            "another segment indexes fragment 1 again"
        );
        assert_eq!(
            segments[0].results_are_row_addrs(),
            stable_row_ids || matches!(index_type, IndexType::BloomFilter | IndexType::ZoneMap),
            "without stable row ids BTree and Bitmap segments are labeled row-id domain"
        );

        assert_eq!(
            matching_ids(&dataset, "value IS NULL", true).await,
            vec![1, 9]
        );
        assert_eq!(
            matching_ids(&dataset, "value = 6", true).await,
            Vec::<i32>::new()
        );
        // Zone map and bloom filter answers are rechecked, so they cannot serve a NOT.
        let serves_not = matches!(index_type, IndexType::BTree | IndexType::Bitmap);
        for filter in [
            "value IS NULL",
            "NOT (value IS NULL)",
            "value = 6",
            "NOT (value = 6)",
            "value = 600",
        ] {
            if serves_not || !filter.starts_with("NOT") {
                let mut scan = dataset.scan();
                scan.filter(filter).unwrap();
                let plan = scan.explain_plan(false).await.unwrap();
                assert!(plan.contains("@value_idx"), "{filter}: {plan}");
            }
            assert_eq!(
                matching_ids(&dataset, filter, true).await,
                matching_ids(&dataset, filter, false).await,
                "{filter}"
            );
        }

        if matches!(index_type, IndexType::BTree | IndexType::Bitmap) {
            let logical =
                open_named_scalar_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                    .await
                    .unwrap();
            let keys = Arc::new(arrow_array::Int32Array::from(vec![6, 600]));
            let batches: Vec<RecordBatch> = logical
                .lookup(keys, &NoOpMetricsCollector)
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let row_column = if stable_row_ids { ROW_ADDR } else { ROW_ID };
            assert!(
                batches
                    .iter()
                    .all(|batch| batch.schema().field(1).name() == row_column)
            );
            let matches = batches
                .iter()
                .flat_map(|batch| {
                    let key_indices = batch.column(0).as_primitive::<UInt32Type>();
                    let rows = batch.column(1).as_primitive::<UInt64Type>();
                    key_indices
                        .values()
                        .iter()
                        .copied()
                        .zip(rows.values().iter().copied())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            assert_eq!(
                matches,
                vec![(1, u64::from(RowAddress::new_from_parts(1, 2)))]
            );
        }
    }
}
