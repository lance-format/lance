// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Query-time logical views over scalar index segments.

use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index::scalar::RowAddrTranslator;
use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch};
use futures::stream::{self, BoxStream};
use futures::{Stream, StreamExt, TryStreamExt};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_derive::async_trait;
use lance_index::metrics::MetricsCollector;
use lance_index::scalar::{
    AnyQuery, CreatedIndex, ScalarIndex, SearchOptions, SearchResult, UpdateCriteria,
};
use lance_index::{Index, IndexType};
use lance_select::NullableRowAddrSet;
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;
use serde_json::json;

use crate::dataset::Dataset;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::scalar::{fetch_index_details, index_details_type_matches};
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
    coverage: Option<SegmentCoverage>,
    fanout: SegmentFanout,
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
                    let store = dataset.object_store_for_index(index).await?;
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
        let coverage = SegmentCoverage::resolve(dataset, &metadata, row_domain).await?;

        Ok(Self {
            name,
            column,
            index_type,
            fanout,
            segments: segments.into_iter().map(|(_, segment)| segment).collect(),
            coverage,
        })
    }
}

impl DeepSizeOf for LogicalScalarIndex {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.name.deep_size_of_children(context)
            + self.column.deep_size_of_children(context)
            + self.segments.deep_size_of_children(context)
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

fn index_intersects_dataset(index: &IndexMetadata, dataset: &Dataset) -> bool {
    index.fragment_bitmap.as_ref().is_some_and(|index_bitmap| {
        index_bitmap.intersection_len(&dataset.table_state.fragment_bitmap) > 0
    })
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
    let usable_indices = dataset
        .load_indices_with_verified_legacy_json_coverage(index_name)
        .await?
        .into_iter()
        .filter(|index| index_intersects_dataset(index, dataset))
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
    match indices.len() {
        0 => Err(Error::internal(format!(
            "Scanner created plan for index query on index {} for column {} but no usable index exists with that name",
            index_name, column
        ))),
        1 => {
            dataset
                .open_scalar_index(column, &indices[0].uuid, metrics)
                .await
        }
        _ => {
            let fanout = SegmentFanout::resolve(dataset, indices.iter()).await?;
            let mut opened: Vec<_> = fanout
                .run(|i| {
                    let index = &indices[i];
                    async move {
                        Ok::<_, Error>((
                            i,
                            dataset
                                .open_scalar_index(column, &index.uuid, metrics)
                                .await?,
                        ))
                    }
                })
                .try_collect()
                .await?;
            opened.sort_unstable_by_key(|(i, _)| *i);
            let segments = indices
                .into_iter()
                .zip(opened.into_iter().map(|(_, s)| s))
                .collect();
            Ok(Arc::new(
                LogicalScalarIndex::with_fanout(
                    dataset,
                    index_name.to_string(),
                    column.to_string(),
                    segments,
                    fanout,
                )
                .await?,
            ) as Arc<dyn ScalarIndex>)
        }
    }
}

#[cfg(test)]
mod tests {

    use datafusion::scalar::ScalarValue;

    use lance_core::utils::tempfile::TempStrDir;

    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;

    use lance_index::scalar::{BuiltinIndexType, SargableQuery, ScalarIndexParams};
    use lance_select::RowSetOps;
    use rstest::rstest;

    use crate::Dataset;

    use crate::dataset::WriteParams;

    use crate::index::DatasetIndexExt;

    use super::*;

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
        let object_store_clone_uri = format!("file-object-store://{}", local_clone_url.path());
        let (source_uri, clone_uri) = if local_source {
            (dir.as_str(), object_store_clone_uri.as_str())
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
            #[allow(deprecated)]
            let store = lance_io::object_store::ObjectStoreParams {
                object_store: Some((
                    Arc::new(object_store::memory::InMemory::new()),
                    lance_io::object_store::uri_to_url(source_uri)?,
                )),
                ..Default::default()
            };
            params.store_params = Some(store);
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
        assert_eq!(clone.table_state.object_store.is_local(), !local_source);
        if local_source {
            assert_eq!(plan.local, [0, 1]);
            assert_eq!(
                plan.local_limit,
                source.table_state.object_store.io_parallelism()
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
}
