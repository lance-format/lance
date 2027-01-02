// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::scalar::RowAddrTranslatorRef;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index_core::remapping::RowAddrTranslator;
use lance_index_core::remapping::{BatchRowIdRemapper, remap_row_addrs_tree_map_async};
use std::{
    any::Any,
    collections::HashSet,
    fmt::Debug,
    ops::{Bound, RangeBounds},
    sync::{Arc, Mutex},
};

use arrow::array::AsArray;
use arrow_array::{
    Array, ArrayRef, GenericListArray, OffsetSizeTrait, RecordBatch, UInt64Array, types::UInt64Type,
};
use arrow_schema::{DataType, Field, Schema, SortOptions};
use bytes::Bytes;
use datafusion_common::{DataFusionError, ScalarValue};
use datafusion_execution::memory_pool::MemoryPool;
use datafusion_physical_expr::{PhysicalSortExpr, expressions::Column};
use datafusion_physical_plan::{
    ExecutionPlan, SendableRecordBatchStream, sorts::sort::SortExec,
    stream::RecordBatchStreamAdapter,
};
use futures::{StreamExt, TryStream, TryStreamExt, future::Either, stream::BoxStream};
use lance_arrow::deepcopy::deep_copy_array_sliced;
use lance_arrow::memory::byte_view_descriptor_bytes;
use lance_core::cache::{
    CacheCodec, CacheCodecImpl, CacheEntryReader, CacheEntryWriter, CacheKey, CacheKeySchema,
    KeyBuilder, LanceCache,
};
use lance_core::deepsize::DeepSizeOf;
use lance_core::error::LanceOptionExt;
use lance_core::memory::cgroup_memory_limit_bytes;
use lance_core::{Error, ROW_ADDR, Result};
use lance_datafusion_exec::exec::{
    LanceExecutionOptions, OneShotExec, execute_plan, execute_plan_with_pool, new_session_config,
    new_tracked_memory_pool,
};
use lance_derive::async_trait;
use lance_select::{NullableRowAddrSet, RowAddrTreeMap, RowSetOps};
use roaring::RoaringBitmap;
use tracing::instrument;

use super::btree::OrderableScalarValue;
use super::scan_postings::{StoredPostingStatistics, dictionary, read_posting_statistics};
use super::{
    AnyQuery, IndexFile, IndexStore, LabelListQuery, OldIndexDataFilter, ScalarIndex,
    SearchOptions, bitmap::BitmapIndex,
};
use super::{BuiltinIndexType, SargableQuery, ScalarIndexParams};
use super::{MetricsCollector, SearchResult};
use crate::metrics::reserve_index_load;
use crate::pbold;
use crate::progress::{IndexBuildProgress, NoopIndexBuildProgress};
#[cfg(test)]
use crate::scalar::bitmap::new_bitmap_batch_writer;
use crate::scalar::bitmap::{
    BitmapIndexState, OldSegment, PostingRemap, build_index_map, merge_index_maps,
    merge_source_entry_count, new_bounded_bitmap_batch_writer_with_pool, remap_index_map,
};
use crate::scalar::expression::{LabelListQueryParser, ScalarQueryParser};
use crate::scalar::memory_pool::{ScalarMemoryStats, default_scalar_memory_pool, pool_limit_bytes};
use crate::scalar::registry::{
    BasicTrainer, DefaultTrainingRequest, ScalarIndexLoad, ScalarIndexPlugin, TrainingCriteria,
    TrainingOrdering, TrainingRequest, VALUE_COLUMN_NAME, single_flight_open,
};
use crate::scalar::{CreatedIndex, RowIdRemapper, UpdateCriteria};
use crate::{Index, IndexType};

pub const BITMAP_LOOKUP_NAME: &str = "bitmap_page_lookup.lance";
pub const LABEL_LIST_NULLS_METADATA_KEY: &str = "lance:label_list_nulls";
/// File-level schema metadata key proving that `lance:label_list_nulls` was
/// written with exact list-null coverage rather than promoted from a legacy v0
/// segment with an empty null buffer.
#[doc(hidden)]
pub const LABEL_LIST_NULLS_EXACT_METADATA_KEY: &str = "lance:label_list_nulls_exact";
const LABEL_LIST_NULLS_EXACT_VALUE: &str = "true";
pub const LABEL_LIST_NULLS_MIN_VERSION: i32 = 1;
/// Limit speculative work on an intersection whose next posting can empty it.
const INTERSECTION_POSTING_READS: usize = 8;
/// A wide union can benefit from the storage scheduler's I/O parallelism.
const UNION_POSTING_READS: usize = 64;
/// LabelList index format version 1: the underlying bitmap stores row ids
/// (`_rowid`). Also the version floor for list-null metadata support (see
/// [`LABEL_LIST_NULLS_MIN_VERSION`]); row-address-domain support came later,
/// so every row-id-domain segment this build can still read already has that
/// metadata.
pub const LABEL_LIST_ROW_ID_DOMAIN_VERSION: u32 = 1;
/// LabelList index format version 2: the underlying bitmap stores physical
/// row addresses (`_rowaddr`).
///
/// The older version (1) stored row ids (`_rowid`).
pub const LABEL_LIST_ROW_ADDR_DOMAIN_VERSION: u32 = 2;
/// The latest index format version (mainly used in tests that don't want to
/// target a specific version)
const LABEL_LIST_INDEX_VERSION: u32 = LABEL_LIST_ROW_ADDR_DOMAIN_VERSION;

/// The index format version for a segment of the given domain: preserve a
/// segment's own domain (row-id or row-address) rather than always writing
/// the latest version this build can produce.
fn label_list_version_for_domain(results_are_row_addresses: bool) -> u32 {
    if results_are_row_addresses {
        LABEL_LIST_ROW_ADDR_DOMAIN_VERSION
    } else {
        LABEL_LIST_ROW_ID_DOMAIN_VERSION
    }
}

#[async_trait]
trait LabelListSubIndex: ScalarIndex + DeepSizeOf {
    async fn search_exact(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<NullableRowAddrSet> {
        let result = self
            .search_with_options(
                query,
                SearchOptions::default().with_track_nulls(false),
                metrics,
            )
            .await?;
        match result {
            SearchResult::Exact(row_ids) => {
                // Label list semantics treat NULL elements as non-matches, so only TRUE/FALSE
                // results should remain for array_has_any/array_has_all when the list itself
                // is non-NULL. Clear nulls to avoid propagating element-level NULLs.
                Ok(row_ids.with_nulls(RowAddrTreeMap::new()))
            }
            _ => Err(Error::internal(
                "Label list sub-index should return exact results".to_string(),
            )),
        }
    }
}

impl<T: ScalarIndex + DeepSizeOf> LabelListSubIndex for T {}

/// Total-ordered certainty about whether `list_nulls` covers every NULL list
/// row in a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, DeepSizeOf)]
enum ListNullsCoverage {
    /// Legacy pre-v1 segment (`index_version < 1`) or missing `lance:label_list_nulls`.
    UnknownLegacyV0 = 0,
    /// Row-id-domain `v1` segment carrying `lance:label_list_nulls` without the
    /// explicit `lance:label_list_nulls_exact == "true"` marker. Earlier Lance
    /// builds could promote a `v0` segment to `v1` on remap with an empty null
    /// buffer, so `IS NULL` must fall back until rebuilt.
    UnverifiedV1 = 1,
    /// Provably exact list-null coverage: `lance:label_list_nulls` is present and
    /// either `index_version >= 2` (row-address domain, never promoted from v0)
    /// or `lance:label_list_nulls_exact == "true"`.
    Exact = 2,
}

impl ListNullsCoverage {
    fn from_u8(byte: u8) -> Result<Self> {
        match byte {
            0 => Ok(Self::UnknownLegacyV0),
            1 => Ok(Self::UnverifiedV1),
            2 => Ok(Self::Exact),
            other => Err(Error::io(format!(
                "LabelListIndexState: invalid nulls_coverage byte {other}"
            ))),
        }
    }
}

fn list_nulls_coverage(
    index_version: u32,
    has_nulls_metadata: bool,
    has_exact_marker: bool,
) -> ListNullsCoverage {
    if !has_nulls_metadata || index_version < LABEL_LIST_NULLS_MIN_VERSION as u32 {
        ListNullsCoverage::UnknownLegacyV0
    } else if index_version >= LABEL_LIST_ROW_ADDR_DOMAIN_VERSION || has_exact_marker {
        ListNullsCoverage::Exact
    } else {
        ListNullsCoverage::UnverifiedV1
    }
}

/// A scalar index that can be used on `List<T>` columns to
/// accelerate list membership filters such as `array_has_all`, `array_has_any`,
/// and `array_has` / `array_contains`, using an underlying bitmap index.
#[derive(Clone, Debug, DeepSizeOf)]
pub struct LabelListIndex {
    values_index: Arc<BitmapIndex>,
    list_nulls: Arc<RowAddrTreeMap>,
    nulls_coverage: ListNullsCoverage,
}

impl LabelListIndex {
    fn new(
        values_index: Arc<BitmapIndex>,
        list_nulls: Arc<RowAddrTreeMap>,
        nulls_coverage: ListNullsCoverage,
    ) -> Self {
        Self {
            values_index,
            list_nulls,
            nulls_coverage,
        }
    }

    /// Iterate over distinct, non-null labels stored in this segment in index order.
    ///
    /// The iterator borrows the open index's dictionary and reads no posting lists.
    /// Use `..` for all labels. Bounds must be non-null and have the label's
    /// data type. Empty and reversed ranges yield no labels.
    ///
    /// This is a source of candidate labels. A key can remain after its last row
    /// was deleted. Other segments and unindexed rows may contain additional labels.
    ///
    /// This example finds up to ten labels with a given prefix in a UTF-8 index.
    ///
    /// ```
    /// # use datafusion_common::ScalarValue;
    /// # use lance_index::scalar::label_list::LabelListIndex;
    /// # fn example(index: &LabelListIndex) -> lance_core::Result<()> {
    /// let prefix = "region:";
    /// let labels = index.labels_in_range(ScalarValue::from(prefix)..)?
    ///     .map_while(|label| label.try_as_str().flatten())
    ///     .take_while(|label| label.starts_with(prefix))
    ///     .take(10)
    ///     .collect::<Vec<_>>();
    /// # Ok(())
    /// # }
    /// ```
    pub fn labels_in_range(
        &self,
        range: impl RangeBounds<ScalarValue>,
    ) -> Result<impl Iterator<Item = &ScalarValue>> {
        let start = range.start_bound();
        let end = range.end_bound();
        let label_type = self.values_index.value_type();
        for bound in [start, end] {
            if let Bound::Included(value) | Bound::Excluded(value) = bound
                && (value.is_null() || &value.data_type() != label_type)
            {
                return Err(Error::invalid_input(format!(
                    "Expected a non-null LabelList bound of type {label_type}, got {value:?}"
                )));
            }
        }
        Ok(self
            .values_index
            .entries_in_range(start, end)
            .map(|(key, _)| key))
    }

    async fn load(
        store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        index_cache: &LanceCache,
        index_version: u32,
    ) -> Result<Arc<Self>> {
        let results_are_row_addresses = index_version >= LABEL_LIST_ROW_ADDR_DOMAIN_VERSION;
        let values_index = BitmapIndex::load(
            store.clone(),
            frag_reuse_index.clone(),
            index_cache,
            results_are_row_addresses,
        )
        .await?
        .into_eager_null_map()
        .await?;
        let (list_nulls, has_nulls_metadata, has_exact_marker) =
            read_list_nulls(store, frag_reuse_index).await?;
        let nulls_coverage =
            list_nulls_coverage(index_version, has_nulls_metadata, has_exact_marker);
        Ok(Arc::new(Self::new(
            values_index,
            Arc::new(list_nulls),
            nulls_coverage,
        )))
    }

    /// Additive sibling of [`Self::load`] for mappings that require
    /// asynchronous batch row-ID translation.
    async fn load_with_remapping(
        store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        index_cache: &LanceCache,
        index_version: u32,
    ) -> Result<Arc<Self>> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        let results_are_row_addresses = index_version >= LABEL_LIST_ROW_ADDR_DOMAIN_VERSION;
        let values_index = BitmapIndex::load_with_remapping(
            store.clone(),
            remapping.clone(),
            index_cache,
            results_are_row_addresses,
        )
        .await?
        .into_eager_null_map()
        .await?;
        let (list_nulls, has_nulls_metadata, has_exact_marker) =
            read_list_nulls_with_remapping(store, remapping).await?;
        let nulls_coverage =
            list_nulls_coverage(index_version, has_nulls_metadata, has_exact_marker);
        Ok(Arc::new(Self::new(
            values_index,
            Arc::new(list_nulls),
            nulls_coverage,
        )))
    }
}

#[async_trait]
impl Index for LabelListIndex {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    async fn prewarm(&self) -> Result<()> {
        self.values_index.prewarm().await
    }

    fn index_type(&self) -> IndexType {
        IndexType::LabelList
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        self.values_index.statistics()
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        // The values index and the null-list set are both keyed by row id
        // (trained with `with_row_id`), which no longer identifies a fragment
        // once stable row ids are enabled; the fragment bitmap recorded in the
        // index metadata is authoritative. Return not_supported like MinHash
        // LSH rather than derive a wrong set (`migrate_indices` handles it).
        Err(Error::not_supported(
            "label list indices do not recalculate fragment coverage from their files; \
             the fragment bitmap of the index metadata is authoritative"
                .to_string(),
        ))
    }
}

impl LabelListIndex {
    fn can_resolve_labels(&self, labels: &[ScalarValue]) -> bool {
        labels.len() > 1
            && labels.iter().all(|value| {
                !value.is_null() && value.data_type() == *self.values_index.value_type()
            })
    }

    async fn search_all_labels(
        &self,
        labels: &[ScalarValue],
        metrics: &dyn MetricsCollector,
    ) -> Result<NullableRowAddrSet> {
        if !self.can_resolve_labels(labels) {
            return self
                .set_intersection(self.search_values(labels, metrics), labels.len() == 1)
                .await;
        }

        // An absent key rules out every positive match in this segment.
        // Resolve all keys before loading any posting. The caller adds NULL lists.
        let offsets: Option<Vec<_>> = labels
            .iter()
            .map(|value| {
                self.values_index
                    .bitmap_offset(&OrderableScalarValue(value.clone()))
            })
            .collect();
        let Some(offsets) = offsets else {
            return Ok(NullableRowAddrSet::empty());
        };

        // Keep the first two reads serial, so a disjoint pair doesn't open a
        // window of speculative reads. The initial posting can also be empty.
        let mut result = self
            .values_index
            .search_exact_at(offsets[0], metrics, true)
            .await?
            .into_owned();
        if !result.is_empty() {
            let second = self
                .values_index
                .search_exact_at(offsets[1], metrics, true)
                .await?;
            result &= second.as_ref();
        }
        if result.is_empty() || offsets.len() == 2 {
            return Ok(NullableRowAddrSet::new(result, RowAddrTreeMap::new()));
        }

        let mut seen = HashSet::from([offsets[0], offsets[1]]);
        let remaining: Vec<_> = offsets[2..]
            .iter()
            .copied()
            .filter(|row| seen.insert(*row))
            .collect();
        self.combine_label_postings(remaining, Some(result), metrics)
            .await
    }

    async fn search_any_labels(
        &self,
        labels: &[ScalarValue],
        metrics: &dyn MetricsCollector,
    ) -> Result<NullableRowAddrSet> {
        if !self.can_resolve_labels(labels) {
            return self
                .set_union(self.search_values(labels, metrics), labels.len() == 1)
                .await;
        }
        let mut offsets: Vec<_> = labels
            .iter()
            .filter_map(|label| {
                self.values_index
                    .bitmap_offset(&OrderableScalarValue(label.clone()))
            })
            .collect();
        offsets.sort_unstable();
        offsets.dedup();
        metrics.record_comparisons(labels.len() - offsets.len());
        self.combine_label_postings(offsets, None, metrics).await
    }

    async fn combine_label_postings(
        &self,
        offsets: Vec<usize>,
        intersection: Option<RowAddrTreeMap>,
        metrics: &dyn MetricsCollector,
    ) -> Result<NullableRowAddrSet> {
        let cap = if intersection.is_some() {
            INTERSECTION_POSTING_READS
        } else {
            UNION_POSTING_READS
        };
        let parallel = self
            .values_index
            .parallel_posting_reads(&offsets, cap, metrics)
            .await?;
        // Reserve one window outside all point-cache loads. If admission isn't
        // bounded we use each point's ordinary reservation and consume serially.
        let _window = match &parallel {
            Some(reads) => reserve_index_load(metrics, || async { Ok(reads.bytes) }).await,
            None => None,
        };
        let (width, windows) = match &parallel {
            Some(reads) => (reads.width, reads.windows(offsets)),
            None => (1, vec![offsets]),
        };
        let reserve = parallel.is_none();
        let mut postings = futures::stream::iter(windows)
            .map(|window| {
                futures::stream::iter(window)
                    .map(move |row| self.values_index.search_exact_at(row, metrics, reserve))
                    .buffer_unordered(width)
            })
            .flatten();
        // Only the accumulator needs ownership. Borrow each remaining posting
        // until it has been combined, releasing its read charge before the next poll.
        let result = if let Some(mut result) = intersection {
            while !result.is_empty()
                && let Some(posting) = postings.try_next().await?
            {
                result &= posting.as_ref();
            }
            result
        } else {
            let Some(first) = postings.try_next().await? else {
                return Ok(NullableRowAddrSet::empty());
            };
            let mut result = first.into_owned();
            while let Some(posting) = postings.try_next().await? {
                result |= posting.as_ref();
            }
            result
        };
        Ok(NullableRowAddrSet::new(result, RowAddrTreeMap::new()))
    }

    fn search_values<'a>(
        &'a self,
        values: &'a [ScalarValue],
        metrics: &'a dyn MetricsCollector,
    ) -> BoxStream<'a, Result<NullableRowAddrSet>> {
        futures::stream::iter(values)
            .then(move |value| {
                let value_query = SargableQuery::Equals(value.clone());
                async move { self.values_index.search_exact(&value_query, metrics).await }
            })
            .boxed()
    }

    async fn set_union<'a>(
        &'a self,
        mut sets: impl TryStream<Ok = NullableRowAddrSet, Error = Error> + 'a + Unpin,
        single_set: bool,
    ) -> Result<NullableRowAddrSet> {
        let Some(mut union_bitmap) = sets.try_next().await? else {
            return Ok(NullableRowAddrSet::empty());
        };
        if single_set {
            return Ok(union_bitmap);
        }
        while let Some(next) = sets.try_next().await? {
            union_bitmap |= &next;
        }
        Ok(union_bitmap)
    }

    async fn set_intersection<'a>(
        &'a self,
        mut sets: impl TryStream<Ok = NullableRowAddrSet, Error = Error> + 'a + Unpin,
        single_set: bool,
    ) -> Result<NullableRowAddrSet> {
        let mut intersect_bitmap = sets.try_next().await?.unwrap();
        if single_set {
            return Ok(intersect_bitmap);
        }
        // An empty intersection can never recover, so stop pulling the stream
        // once the accumulator is empty: every remaining pull is a per-label
        // bitmap search (a disk round trip on a cold cache) for a result that
        // is already decided. This is exact here because `search_exact`
        // clears nulls on every element, so `is_empty` (which tests only the
        // selected set) cannot miss rows hiding in `nulls`, and `&=` cannot
        // make an empty selected set non-empty again.
        while !intersect_bitmap.is_empty()
            && let Some(next) = sets.try_next().await?
        {
            intersect_bitmap &= &next;
        }
        Ok(intersect_bitmap)
    }
}

impl LabelListIndex {
    /// The one remap implementation: the legacy `remap` (an in-memory
    /// mapping, borrowed as a synchronous translator) and `remap_streaming`
    /// both come here, so neither copies a map nor delegates to the other.
    async fn remap_with(
        &self,
        mapping: RowAddrTranslatorRef<'_>,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("LabelList remap")?;
        let mut mapping = PostingRemap::new(mapping);
        let mut writer = new_bounded_bitmap_batch_writer_with_pool(
            dest_store,
            BITMAP_LOOKUP_NAME,
            self.values_index.value_type(),
            cgroup_memory_limit_bytes(),
            default_scalar_memory_pool(),
            Arc::new(ScalarMemoryStats::default()),
        )
        .await?;
        let index_version = match self.nulls_coverage {
            ListNullsCoverage::Exact => {
                let remapped_nulls = mapping.apply(&self.list_nulls).await?;
                writer
                    .add_global_buffer(
                        LABEL_LIST_NULLS_METADATA_KEY.to_string(),
                        serialize_list_nulls(&remapped_nulls)?,
                    )
                    .await?;
                writer.add_metadata(
                    LABEL_LIST_NULLS_EXACT_METADATA_KEY.to_string(),
                    LABEL_LIST_NULLS_EXACT_VALUE.to_string(),
                );
                // Preserve this segment's own domain rather than the latest
                // version this build can write: remapping a row-id-domain
                // segment (valid on a dataset without stable row ids, where a
                // row id already is a row address) must not silently flip it to
                // address-domain.
                label_list_version_for_domain(self.results_are_row_addresses())
            }
            ListNullsCoverage::UnverifiedV1 => {
                // Preserve existing v1 format and its list-null buffer without
                // fabricating the exactness marker.
                let remapped_nulls = mapping.apply(&self.list_nulls).await?;
                writer
                    .add_global_buffer(
                        LABEL_LIST_NULLS_METADATA_KEY.to_string(),
                        serialize_list_nulls(&remapped_nulls)?,
                    )
                    .await?;
                LABEL_LIST_ROW_ID_DOMAIN_VERSION
            }
            ListNullsCoverage::UnknownLegacyV0 => {
                if self.results_are_row_addresses() {
                    return Err(Error::invalid_input(
                        "Cannot remap row-address-domain LabelList segment without exact \
                         list-null metadata"
                            .to_string(),
                    ));
                }
                // Preserve legacy pre-list-nulls segments at index_version = 0 so
                // readers never treat their null bitmap as exact. Still remap any
                // known list-null rows already present (e.g. from an earlier legacy
                // merge/update) so negated label queries keep excluding them.
                if !self.list_nulls.is_empty() {
                    let remapped_nulls = mapping.apply(&self.list_nulls).await?;
                    if !remapped_nulls.is_empty() {
                        writer
                            .add_global_buffer(
                                LABEL_LIST_NULLS_METADATA_KEY.to_string(),
                                serialize_list_nulls(&remapped_nulls)?,
                            )
                            .await?;
                    }
                }
                0
            }
        };
        remap_index_map(&self.values_index, &mut mapping, &mut writer).await?;
        let file = writer.finish().await?;

        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pbold::LabelListIndexDetails::default())
                .unwrap(),
            index_version,
            files: vec![file],
        })
    }

    /// Merge existing LabelList segments and optional new list rows into one segment.
    ///
    /// `old_data_filters` carries one filter per segment, in the same order.
    /// Each filter applies to both the label postings and list-null rows.
    /// `new_data` starts with a list-valued `value` column and includes a
    /// `UInt64` `_rowaddr` column.
    /// Retained source rows and new rows must be disjoint and use the same row
    /// identifier domain.
    /// With `new_data` set to `None`, progress reports consumed source entries and
    /// the final index file write.
    ///
    /// # Examples
    ///
    /// ```
    /// use datafusion_physical_plan::SendableRecordBatchStream;
    /// use lance_core::Result;
    /// use lance_index::progress::NoopIndexBuildProgress;
    /// use lance_index::scalar::{IndexStore, OldIndexDataFilter, label_list::LabelListIndex};
    ///
    /// async fn merge(
    ///     segments: &[&LabelListIndex],
    ///     new_data: SendableRecordBatchStream,
    ///     destination: &dyn IndexStore,
    ///     old_data_filters: &[Option<OldIndexDataFilter>],
    /// ) -> Result<()> {
    ///     LabelListIndex::merge_segments(
    ///         segments,
    ///         Some(new_data),
    ///         destination,
    ///         old_data_filters,
    ///         &NoopIndexBuildProgress,
    ///     )
    ///     .await?;
    ///     Ok(())
    /// }
    /// ```
    pub async fn merge_segments(
        segments: &[&Self],
        new_data: Option<SendableRecordBatchStream>,
        dest_store: &dyn IndexStore,
        old_data_filters: &[Option<OldIndexDataFilter>],
        progress: &dyn IndexBuildProgress,
    ) -> Result<CreatedIndex> {
        Self::merge_segments_with_memory_pool(
            segments,
            new_data,
            dest_store,
            old_data_filters,
            progress,
            default_scalar_memory_pool(),
        )
        .await
    }

    #[doc(hidden)]
    pub async fn merge_segments_with_memory_pool(
        segments: &[&Self],
        new_data: Option<SendableRecordBatchStream>,
        dest_store: &dyn IndexStore,
        old_data_filters: &[Option<OldIndexDataFilter>],
        progress: &dyn IndexBuildProgress,
        memory_pool: Arc<dyn MemoryPool>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("label list segment merge")?;
        let Some(first) = segments.first() else {
            return Err(Error::invalid_input(
                "LabelList segment merge requires at least one source segment".to_string(),
            ));
        };
        if old_data_filters.len() != segments.len() {
            return Err(Error::invalid_input(format!(
                "LabelList merge: expected one old-data filter per source segment \
                 (segments={}, filters={})",
                segments.len(),
                old_data_filters.len()
            )));
        }

        let value_type = first.values_index.value_type();
        let row_addresses = first.results_are_row_addresses();
        let nulls_coverage = segments
            .iter()
            .map(|index| index.nulls_coverage)
            .min()
            .unwrap_or(ListNullsCoverage::UnknownLegacyV0);
        if nulls_coverage != ListNullsCoverage::Exact && row_addresses {
            return Err(Error::invalid_input(
                "Cannot merge row-address-domain LabelList segments without exact list-null \
                 metadata"
                    .to_string(),
            ));
        }
        let mut old_segments = Vec::with_capacity(segments.len());
        let mut list_nulls = RowAddrTreeMap::new();
        for (&index, filter) in segments.iter().zip(old_data_filters) {
            validate_merge_source(index, value_type, row_addresses)?;
            let filter = filter.as_ref();
            old_segments.push(OldSegment {
                index: &index.values_index,
                filter,
            });

            // Prune each source before adding replacements, which may reuse row IDs.
            // Always preserve known list-null rows even when coverage is not Exact
            // so negated label filters (`NOT array_has_any(...)`) keep excluding
            // known NULL lists while `IS NULL` remains guarded.
            if let Some(filter) = filter {
                let mut nulls = index.list_nulls.as_ref().clone();
                filter.retain_old_rows(&mut nulls);
                list_nulls |= &nulls;
            } else {
                list_nulls |= index.list_nulls.as_ref();
            }
        }

        let file = if let Some(new_data) = new_data {
            let schema = new_data.schema();
            let value_field = schema
                .fields()
                .first()
                .filter(|field| field.name() == VALUE_COLUMN_NAME)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "LabelList merge requires {VALUE_COLUMN_NAME} as the first column"
                    ))
                })?;
            validate_label_list_data_type(value_field.data_type())?;
            let row_addr_field = schema.field_with_name(ROW_ADDR).map_err(|_| {
                Error::invalid_input(format!("LabelList merge requires a {ROW_ADDR} column"))
            })?;
            if row_addr_field.data_type() != &DataType::UInt64 {
                return Err(Error::invalid_input(format!(
                    "LabelList merge requires {ROW_ADDR} to be UInt64, got {}",
                    row_addr_field.data_type()
                )));
            }

            let memory_limit = cgroup_memory_limit_bytes();
            let new_nulls = Arc::new(Mutex::new(RowAddrTreeMap::new()));
            let (sorted, _sort_plan) = sort_labels_by_value_with_pool(
                new_data,
                new_nulls.clone(),
                None,
                memory_limit,
                Some(Arc::clone(&memory_pool)),
            )?;
            let new_value_type = sorted.schema().field(0).data_type().clone();
            if &new_value_type != value_type {
                return Err(Error::invalid_input(format!(
                    "Cannot update a LabelList index with value type {value_type} \
                     from new data whose list items are {new_value_type}"
                )));
            }
            write_label_list_index_with_pool(
                dest_store,
                value_type,
                sorted,
                old_segments,
                LabelListWriteOptions {
                    memory_limit,
                    memory_pool,
                    nulls_coverage,
                },
                move || {
                    list_nulls |= &*new_nulls.lock().unwrap();
                    list_nulls
                },
            )
            .await?
        } else {
            let entry_count =
                merge_source_entry_count(old_segments.iter().map(|source| source.index));
            progress
                .stage_start("merge_label_list_segments", Some(entry_count), "entries")
                .await?;

            let mut writer = new_bounded_bitmap_batch_writer_with_pool(
                dest_store,
                BITMAP_LOOKUP_NAME,
                value_type,
                cgroup_memory_limit_bytes(),
                memory_pool,
                Arc::new(ScalarMemoryStats::default()),
            )
            .await?;
            if nulls_coverage != ListNullsCoverage::UnknownLegacyV0 || !list_nulls.is_empty() {
                writer
                    .add_global_buffer(
                        LABEL_LIST_NULLS_METADATA_KEY.to_string(),
                        serialize_list_nulls(&list_nulls)?,
                    )
                    .await?;
            }
            if nulls_coverage == ListNullsCoverage::Exact {
                writer.add_metadata(
                    LABEL_LIST_NULLS_EXACT_METADATA_KEY.to_string(),
                    LABEL_LIST_NULLS_EXACT_VALUE.to_string(),
                );
            }
            merge_index_maps(
                old_segments,
                &mut writer,
                Some((progress, "merge_label_list_segments")),
            )
            .await?;
            progress.stage_complete("merge_label_list_segments").await?;

            progress
                .stage_start("write_label_list_index", Some(1), "files")
                .await?;
            let file = writer.finish().await?;
            progress.stage_progress("write_label_list_index", 1).await?;
            progress.stage_complete("write_label_list_index").await?;
            file
        };

        let index_version = match nulls_coverage {
            ListNullsCoverage::Exact => label_list_version_for_domain(row_addresses),
            ListNullsCoverage::UnverifiedV1 => LABEL_LIST_ROW_ID_DOMAIN_VERSION,
            // Preserve unknown list-null coverage honestly when any source lacks exact
            // null metadata so direct `merge_segments` / `update` never fabricate a v1
            // segment with an incomplete null bitmap.
            ListNullsCoverage::UnknownLegacyV0 => 0,
        };

        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pbold::LabelListIndexDetails::default())?,
            index_version,
            files: vec![file],
        })
    }
}

#[async_trait]
impl ScalarIndex for LabelListIndex {
    #[instrument(skip_all, level = "debug")]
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
        let query = query
            .as_any()
            .downcast_ref::<LabelListQuery>()
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "LabelListIndex received unsupported query type: {}",
                    query.format("<col>")
                ))
            })?;

        if matches!(query, LabelListQuery::IsNull) {
            if self.nulls_coverage != ListNullsCoverage::Exact {
                return Err(Error::not_supported(
                    "LabelList index lacks verified list-null exactness metadata and cannot \
                     answer IS NULL queries; rebuild the index",
                ));
            }
            metrics.record_comparisons(1);
            // IS NULL evaluates to TRUE or FALSE, never SQL NULL, even when
            // `options.track_nulls()` is enabled (e.g. under `NOT` for `IS NOT NULL`).
            return Ok(SearchResult::Exact(NullableRowAddrSet::new(
                (*self.list_nulls).clone(),
                RowAddrTreeMap::new(),
            )));
        }

        let row_ids = match query {
            LabelListQuery::HasAllLabels(labels) => self.search_all_labels(labels, metrics).await,
            LabelListQuery::HasAnyLabel(labels) => self.search_any_labels(labels, metrics).await,
            LabelListQuery::IsNull => unreachable!(),
        }?;
        if !options.track_nulls() {
            return Ok(SearchResult::Exact(row_ids));
        }
        let row_ids = if self.list_nulls.as_ref().is_empty() {
            row_ids
        } else {
            let mut nulls = row_ids.null_rows().clone();
            nulls |= self.list_nulls.as_ref();
            row_ids.with_nulls(nulls)
        };
        if self.nulls_coverage == ListNullsCoverage::Exact {
            Ok(SearchResult::Exact(row_ids))
        } else {
            // `list_nulls` may omit NULL list rows on legacy v0 or unverified v1
            // segments. Every row in `true_rows` is guaranteed TRUE and every row
            // in `null_rows` is guaranteed NULL, while remaining rows may be FALSE
            // or NULL. Returning `AtLeast` ensures callers evaluating `NOT` never
            // treat unverified NULL coverage as an exact complement.
            Ok(SearchResult::AtLeast(row_ids))
        }
    }

    fn results_are_row_addresses(&self) -> bool {
        self.values_index.results_are_row_addresses()
    }

    fn can_remap(&self) -> bool {
        true
    }

    /// Remap the row ids, creating a new remapped version of this index in `dest_store`
    async fn remap(
        &self,
        mapping: &RowAddrRemap,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.remap_with(mapping.into(), dest_store).await
    }

    async fn remap_streaming(
        &self,
        translator: &RowAddrTranslator,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.remap_with(translator.as_ref(), dest_store).await
    }

    /// Add the new data into the index, creating an updated version of the index in `dest_store`
    async fn update(
        &self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<super::OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("label list update")?;
        Self::merge_segments(
            &[self],
            Some(new_data),
            dest_store,
            &[old_data_filter],
            &NoopIndexBuildProgress,
        )
        .await
    }

    fn update_criteria(&self) -> UpdateCriteria {
        UpdateCriteria::only_new_data(TrainingCriteria::new(TrainingOrdering::None).with_row_addr())
    }

    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        Ok(ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList))
    }
}

/// Return the byte size of an unnested label slice plus its paired row addresses.
fn label_slice_bytes(slice: &dyn Array) -> Result<usize> {
    let bytes = match slice.data_type() {
        DataType::Utf8View => byte_view_descriptor_bytes(slice)
            .saturating_add(slice.as_string_view().total_buffer_bytes_used()),
        DataType::BinaryView => byte_view_descriptor_bytes(slice)
            .saturating_add(slice.as_binary_view().total_buffer_bytes_used()),
        _ => slice.to_data().get_slice_memory_size()?,
    };
    Ok(bytes.saturating_add(slice.len().saturating_mul(size_of::<u64>())))
}

/// Return the largest prefix of this contiguous child window that fits `max_bytes`,
/// plus whether the result is an oversized singleton (`singleton_bytes > max_bytes`).
///
/// If even a single label exceeds `max_singleton_bytes` (the sort's memory pool),
/// fail fast with `ResourcesExhausted` before allocating or copying the label.
fn labels_that_fit(
    labels: &dyn Array,
    max_bytes: usize,
    max_singleton_bytes: Option<usize>,
) -> datafusion_common::Result<(usize, bool)> {
    let fits = |len| -> datafusion_common::Result<bool> {
        let bytes =
            label_slice_bytes(labels.slice(0, len).as_ref()).map_err(DataFusionError::from)?;
        Ok(bytes <= max_bytes)
    };
    let mut upper = labels.len();
    if upper == 0 {
        return Ok((0, false));
    }
    if fits(upper)? {
        return Ok((upper, false));
    }
    let singleton_bytes =
        label_slice_bytes(labels.slice(0, 1).as_ref()).map_err(DataFusionError::from)?;
    if singleton_bytes > max_bytes {
        if let Some(pool_bytes) = max_singleton_bytes
            && singleton_bytes > pool_bytes
        {
            return Err(DataFusionError::ResourcesExhausted(format!(
                "Single LabelList element requires {singleton_bytes} bytes, exceeding sort memory pool of {pool_bytes} bytes"
            )));
        }
        return Ok((1, true));
    }
    let mut lower = 1;
    while upper - lower > 1 {
        let middle = lower.midpoint(upper);
        if fits(middle)? {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    Ok((lower, false))
}

fn expand_labels<O: OffsetSizeTrait>(
    lists: GenericListArray<O>,
    rows: UInt64Array,
    list_nulls: Arc<Mutex<RowAddrTreeMap>>,
    schema: Arc<Schema>,
    max_rows: usize,
    max_bytes: usize,
    max_singleton_bytes: Option<usize>,
) -> impl Iterator<Item = datafusion_common::Result<RecordBatch>> {
    // Compute once per input batch so alternating visible/masked chunks stay O(n).
    let view_has_unreferenced_bytes = match lists.values().data_type() {
        DataType::Utf8View => {
            let view = lists.values().as_string_view();
            let allocated: usize = view.data_buffers().iter().map(|b| b.len()).sum();
            allocated > view.total_buffer_bytes_used()
        }
        DataType::BinaryView => {
            let view = lists.values().as_binary_view();
            let allocated: usize = view.data_buffers().iter().map(|b| b.len()).sum();
            allocated > view.total_buffer_bytes_used()
        }
        _ => false,
    };
    let mut row = 0;
    let mut child = lists.value_offsets()[0].as_usize();
    std::iter::from_fn(move || {
        let offsets = lists.value_offsets();
        let mut nulls = list_nulls.lock().unwrap();
        while row < lists.len() {
            let end = offsets[row + 1].as_usize();
            if lists.is_null(row) {
                nulls.insert(rows.value(row));
            } else if child < end {
                break;
            }
            child = end;
            row += 1;
        }
        if row == lists.len() {
            return None;
        }

        // Bound the candidate window to the contiguous visible child run before
        // sizing or reserving row identifiers, so masked children in null lists
        // cannot amplify identifier allocation capacity.
        let start = child;
        let max_end = start.saturating_add(max_rows);
        let mut contiguous_end = start;
        let mut scan_row = row;
        while scan_row < lists.len() && contiguous_end < max_end {
            let end = offsets[scan_row + 1].as_usize();
            if lists.is_null(scan_row) {
                if contiguous_end < end {
                    break;
                }
            } else {
                contiguous_end = end.min(max_end);
            }
            scan_row += 1;
        }
        let available = contiguous_end - start;
        let values = lists.values();
        let window = values.slice(start, available);
        let (count, oversized_singleton) =
            match labels_that_fit(window.as_ref(), max_bytes, max_singleton_bytes) {
                Ok(res) => res,
                Err(err) => {
                    row = lists.len();
                    return Some(Err(err));
                }
            };
        let can_zero_copy_singleton = oversized_singleton
            && !view_has_unreferenced_bytes
            && values.get_array_memory_size() <= max_singleton_bytes.unwrap_or(usize::MAX);
        if oversized_singleton
            && !can_zero_copy_singleton
            && let Some(pool_bytes) = max_singleton_bytes
        {
            row = lists.len();
            return Some(Err(DataFusionError::ResourcesExhausted(format!(
                "Oversized LabelList element exceeds per-batch target ({max_bytes} bytes) and cannot be detached zero-copy within sort memory pool ({pool_bytes} bytes)"
            ))));
        }

        let limit = start + count;
        let mut identifiers = Vec::with_capacity(count);
        while child < limit {
            let end = offsets[row + 1].as_usize();
            if lists.is_null(row) {
                debug_assert_eq!(child, end);
                nulls.insert(rows.value(row));
            } else {
                let next = end.min(limit);
                identifiers.extend(std::iter::repeat_n(rows.value(row), next - child));
                child = next;
            }
            if child == end {
                row += 1;
            }
        }
        drop(nulls);

        // Detach the output before the sorter can retain a whole scan batch.
        // For byte views, compact via `.gc()` before deep-copying so unreferenced
        // backing buffers are never duplicated.
        let whole_array = start == 0 && child == values.len();
        let labels: ArrayRef = if whole_array
            && !view_has_unreferenced_bytes
            && values.get_array_memory_size() <= max_bytes
        {
            values.clone()
        } else if can_zero_copy_singleton {
            // Avoid doubling a large singleton buffer while the input batch is live.
            values.slice(start, child - start)
        } else {
            let slice = values.slice(start, child - start);
            match slice.data_type() {
                DataType::Utf8View => {
                    let compacted = slice.as_string_view().gc();
                    deep_copy_array_sliced(&compacted)
                }
                DataType::BinaryView => {
                    let compacted = slice.as_binary_view().gc();
                    deep_copy_array_sliced(&compacted)
                }
                _ => deep_copy_array_sliced(slice.as_ref()),
            }
        };
        Some(
            RecordBatch::try_new(
                schema.clone(),
                vec![labels, Arc::new(UInt64Array::from(identifiers))],
            )
            .map_err(DataFusionError::from),
        )
    })
}

/// Expand each list into (label, identifier) pairs. A null list emits no labels,
/// so record its identifier separately before expanding the batch.
fn unnest_labels(
    source: SendableRecordBatchStream,
    list_nulls: Arc<Mutex<RowAddrTreeMap>>,
    max_rows: usize,
    max_bytes: usize,
    max_singleton_bytes: Option<usize>,
) -> Result<SendableRecordBatchStream> {
    let row_column = ROW_ADDR;
    let schema = source.schema();
    let values = schema.field_with_name(VALUE_COLUMN_NAME)?;
    let (DataType::List(item) | DataType::LargeList(item)) = values.data_type() else {
        return Err(Error::invalid_input(format!(
            "LabelList requires a List or LargeList {VALUE_COLUMN_NAME} column, got {}",
            values.data_type()
        )));
    };
    let id = schema
        .field_with_name(row_column)
        .ok()
        .filter(|f| f.data_type() == &DataType::UInt64)
        .ok_or_else(|| {
            Error::invalid_input(format!("LabelList requires a UInt64 {row_column} column"))
        })?;
    let output = Arc::new(Schema::new(vec![
        Field::new(
            VALUE_COLUMN_NAME,
            item.data_type().clone(),
            item.is_nullable() || values.is_nullable(),
        ),
        id.clone(),
    ]));
    let output_schema = output.clone();
    let batches = source
        .map(move |batch| {
            let batch = batch?;
            let values = batch.column_by_name(VALUE_COLUMN_NAME).expect_ok()?;
            let rows = batch
                .column_by_name(row_column)
                .expect_ok()?
                .as_primitive::<UInt64Type>();
            if rows.null_count() != 0 {
                return Err(DataFusionError::Execution(format!(
                    "LabelList {row_column} contains null identifiers"
                )));
            }
            let chunks = if let Some(lists) = values.as_list_opt::<i32>() {
                Either::Left(futures::stream::iter(expand_labels(
                    lists.clone(),
                    rows.clone(),
                    list_nulls.clone(),
                    output.clone(),
                    max_rows,
                    max_bytes,
                    max_singleton_bytes,
                )))
            } else {
                Either::Right(futures::stream::iter(expand_labels(
                    values.as_list::<i64>().clone(),
                    rows.clone(),
                    list_nulls.clone(),
                    output.clone(),
                    max_rows,
                    max_bytes,
                    max_singleton_bytes,
                )))
            };
            Ok(chunks)
        })
        .try_flatten();
    Ok(Box::pin(RecordBatchStreamAdapter::new(
        output_schema,
        batches,
    )))
}

/// Dictionary structure of a stored LabelList index.
pub struct LabelListScanSummary {
    pub num_labels: u64,
    pub has_null_element_bitmap: bool,
    pub has_null_list_bitmap: bool,
}

/// Inspect the native LabelList dictionary without reading bitmap values.
pub async fn read_label_list_scan_summary(
    store: &dyn IndexStore,
    label_type: &DataType,
) -> Result<LabelListScanSummary> {
    let reader = store.open_index_file(BITMAP_LOOKUP_NAME).await?;
    let keys = dictionary(
        reader.as_ref(),
        BITMAP_LOOKUP_NAME,
        "keys",
        label_type,
        "bitmaps",
        |_| true,
    )
    .await?;
    let reference = reader.schema().metadata.get(LABEL_LIST_NULLS_METADATA_KEY);
    if let Some(reference) = reference
        && !reference.parse::<u32>().is_ok_and(|index| index > 0)
    {
        return Err(Error::corrupt_file_named(
            BITMAP_LOOKUP_NAME,
            format!("invalid {LABEL_LIST_NULLS_METADATA_KEY} buffer reference {reference:?}"),
        ));
    }
    Ok(LabelListScanSummary {
        num_labels: keys.keys.len() as u64,
        has_null_element_bitmap: keys.has_null,
        has_null_list_bitmap: reference.is_some(),
    })
}

/// Measure raw postings for distinct non-null native LabelList keys.
pub async fn read_label_list_postings(
    store: &dyn IndexStore,
    label_type: &DataType,
    labels: &[ScalarValue],
) -> Result<Vec<StoredPostingStatistics>> {
    if labels
        .iter()
        .any(|label| label.is_null() || label.data_type() != *label_type)
    {
        return Err(Error::invalid_input(format!(
            "expected non-null LabelList keys of type {label_type}"
        )));
    }
    let reader = store.open_index_file(BITMAP_LOOKUP_NAME).await?;
    let keys = dictionary(
        reader.as_ref(),
        BITMAP_LOOKUP_NAME,
        "keys",
        label_type,
        "bitmaps",
        |_| true,
    )
    .await?;
    read_posting_statistics(
        reader.as_ref(),
        BITMAP_LOOKUP_NAME,
        "bitmaps",
        labels
            .iter()
            .map(|label| keys.keys.get(&OrderableScalarValue(label.clone())).copied())
            .collect(),
        store.io_parallelism(),
        |value| {
            super::bitmap::deserialize_bitmap(value, BITMAP_LOOKUP_NAME)?
                .len()
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        BITMAP_LOOKUP_NAME,
                        "bitmap has non-enumerable memberships",
                    )
                })
        },
    )
    .await
}

async fn read_list_nulls(
    store: Arc<dyn IndexStore>,
    frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
) -> Result<(RowAddrTreeMap, bool, bool)> {
    let reader = store.open_index_file(BITMAP_LOOKUP_NAME).await?;
    let metadata = &reader.schema().metadata;
    let has_exact_marker = metadata
        .get(LABEL_LIST_NULLS_EXACT_METADATA_KEY)
        .is_some_and(|v| v == LABEL_LIST_NULLS_EXACT_VALUE);
    if let Some(buffer_idx_str) = metadata.get(LABEL_LIST_NULLS_METADATA_KEY) {
        let buffer_idx = buffer_idx_str.parse::<u32>().map_err(|err| {
            Error::internal(format!(
                "LabelList metadata key {} had invalid global buffer index {}: {}",
                LABEL_LIST_NULLS_METADATA_KEY, buffer_idx_str, err
            ))
        })?;
        let bytes = reader.read_global_buffer(buffer_idx).await?;
        let null_map = RowAddrTreeMap::deserialize_from(bytes.as_ref())?;
        let remapped = if let Some(frag_reuse_index) = frag_reuse_index {
            frag_reuse_index.remap_row_addrs_tree_map(&null_map)
        } else {
            null_map
        };
        return Ok((remapped, true, has_exact_marker));
    }
    Ok((RowAddrTreeMap::default(), false, false))
}

async fn read_list_nulls_with_remapping(
    store: Arc<dyn IndexStore>,
    remapping: Option<Arc<dyn BatchRowIdRemapper>>,
) -> Result<(RowAddrTreeMap, bool, bool)> {
    let reader = store.open_index_file(BITMAP_LOOKUP_NAME).await?;
    let metadata = &reader.schema().metadata;
    let has_exact_marker = metadata
        .get(LABEL_LIST_NULLS_EXACT_METADATA_KEY)
        .is_some_and(|v| v == LABEL_LIST_NULLS_EXACT_VALUE);
    if let Some(buffer_idx_str) = metadata.get(LABEL_LIST_NULLS_METADATA_KEY) {
        let buffer_idx = buffer_idx_str.parse::<u32>().map_err(|err| {
            Error::internal(format!(
                "LabelList metadata key {} had invalid global buffer index {}: {}",
                LABEL_LIST_NULLS_METADATA_KEY, buffer_idx_str, err
            ))
        })?;
        let bytes = reader.read_global_buffer(buffer_idx).await?;
        let null_map = RowAddrTreeMap::deserialize_from(bytes.as_ref())?;
        let remapped = if let Some(remapper) = remapping {
            remap_row_addrs_tree_map_async(remapper.as_ref(), &null_map).await?
        } else {
            null_map
        };
        return Ok((remapped, true, has_exact_marker));
    }
    Ok((RowAddrTreeMap::default(), false, false))
}

fn serialize_list_nulls(null_map: &RowAddrTreeMap) -> Result<Bytes> {
    let mut bytes = Vec::new();
    null_map.serialize_into(&mut bytes)?;
    Ok(Bytes::from(bytes))
}

/// Sort unnested `(label, row_addr)` pairs by label so that
/// [`build_index_map`] can stream one label at a time.
///
/// This is DataFusion's sort, so it spills under its memory budget to
/// `LANCE_MAX_TEMP_DIRECTORY_SIZE` rather than through a mechanism belonging to
/// this index. `JsonIndexPlugin::sort_stream_by_value` sorts its training
/// stream the same way. Note this is a full blocking sort, which buffers or
/// spills the whole unnested stream -- unlike `BTreeIndexPlugin::merge_segments`,
/// whose `SortPreservingMergeExec` streams over already-ordered inputs and never
/// buffers the data volume at all.
///
/// Nulls sort first because `OrderableScalarValue` orders them below every
/// value. [`build_index_map`] would accept a single null run anywhere -- nulls
/// are collected separately rather than merge-joined by value -- but null-first
/// is also what [`remap_index_map`] emits and what the plain bitmap index's
/// training scan produces.
///
/// `mem_pool_size`, when set, overrides the session's memory pool for this
/// sort instead of leaving it to `LANCE_MEM_POOL_SIZE` or the cgroup-aware
/// default. Production callers pass `None`; the spill test sets an explicit size so it
/// can force a spill without mutating the process-wide environment variable
/// that every other cached session shares.
///
/// Also returns the `SortExec` node itself (not just its output stream), so a
/// caller can inspect its metrics -- e.g. `spill_count` -- once the stream is
/// fully drained. Production call sites have no use for it and bind it as
/// `_`; the spilling-equivalence test uses it to confirm a forced-spill build
/// actually spilled, rather than trusting the pool-size math alone.
#[cfg(test)]
fn sort_labels_by_value(
    data: SendableRecordBatchStream,
    list_nulls: Arc<Mutex<RowAddrTreeMap>>,
    mem_pool_size: Option<u64>,
    memory_limit: Option<u64>,
) -> Result<(SendableRecordBatchStream, Arc<dyn ExecutionPlan>)> {
    sort_labels_by_value_with_pool(data, list_nulls, mem_pool_size, memory_limit, None)
}

fn sort_labels_by_value_with_pool(
    data: SendableRecordBatchStream,
    list_nulls: Arc<Mutex<RowAddrTreeMap>>,
    mem_pool_size: Option<u64>,
    memory_limit: Option<u64>,
    memory_pool: Option<Arc<dyn MemoryPool>>,
) -> Result<(SendableRecordBatchStream, Arc<dyn ExecutionPlan>)> {
    let explicit_pool_size = mem_pool_size.or_else(|| {
        memory_pool
            .as_deref()
            .and_then(pool_limit_bytes)
            .map(|limit| limit as u64)
    });
    let mut options = LanceExecutionOptions {
        use_spilling: true,
        mem_pool_size: explicit_pool_size,
        ..Default::default()
    };
    if let Some(limit) = memory_limit
        && explicit_pool_size.is_none()
        && !std::env::var("LANCE_MEM_POOL_SIZE").is_ok_and(|bytes| bytes.parse::<u64>().is_ok())
        && options.use_spilling()
    {
        // The DataFusion pool covers reservations for this sort alone. Leave
        // room for the reader, bitmap writer, and memory outside reservations.
        options.mem_pool_size = Some(options.mem_pool_size().min((limit / 4).max(1)));
    }

    // Keep each input batch within one sorted output chunk. DataFusion's
    // in-memory merge reserves comparison keys as it reads each chunk;
    // multi-chunk inputs can exhaust the pool while other chunks remain buffered.
    let chunk_rows = new_session_config(&options).batch_size();
    // Pin the sort's chunk size to the split's, so the two cannot drift apart.
    options.batch_size = Some(chunk_rows);
    // Leave room for sort and merge overhead. Apply the byte limit before
    // copying labels, even when the row count is already within one chunk.
    let max_batch_bytes = (options.mem_pool_size() / 6).max(1) as usize;
    let max_singleton_bytes = options
        .use_spilling()
        .then(|| usize::try_from(options.mem_pool_size()).unwrap_or(usize::MAX));
    let unnested = unnest_labels(
        data,
        list_nulls,
        chunk_rows,
        max_batch_bytes,
        max_singleton_bytes,
    )?;

    let input: Arc<dyn ExecutionPlan> = Arc::new(OneShotExec::new(unnested));
    // Resolved by name: `Column::evaluate` only bounds-checks the index it is
    // given and never consults the name, so a hardcoded index would silently
    // sort by whatever column ends up there if the unnest schema's column
    // order ever changed.
    let value_idx = input.schema().index_of(VALUE_COLUMN_NAME)?;
    let sort_expr = PhysicalSortExpr {
        expr: Arc::new(Column::new(VALUE_COLUMN_NAME, value_idx)),
        options: SortOptions {
            descending: false,
            nulls_first: true,
        },
    };

    let sorted: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new([sort_expr].into(), input));
    let stream = if let Some(pool) = memory_pool {
        execute_plan_with_pool(sorted.clone(), options, pool)?
    } else {
        execute_plan(sorted.clone(), options)?
    };
    Ok((stream, sorted))
}

/// Write a LabelList index: a bitmap index over `sorted_labels`, plus the
/// `list_nulls` set as a global buffer in the same file.
///
/// `list_nulls` is a closure, not a value, because it is only correct to read
/// after `sorted_labels` is drained -- `unnest_labels` fills its set as rows
/// flow through it, and the sort upstream means no row reaches here until every
/// input row has passed it. The buffer is attached after the data pages for the
/// same reason; `add_global_buffer` records its index in the file metadata, so
/// position does not matter to readers.
struct LabelListWriteOptions {
    memory_limit: Option<u64>,
    memory_pool: Arc<dyn MemoryPool>,
    nulls_coverage: ListNullsCoverage,
}

#[cfg(test)]
async fn write_label_list_index(
    store: &dyn IndexStore,
    value_type: &DataType,
    sorted_labels: SendableRecordBatchStream,
    old_segments: Vec<OldSegment<'_>>,
    memory_limit: Option<u64>,
    nulls_coverage: ListNullsCoverage,
    list_nulls: impl FnOnce() -> RowAddrTreeMap,
) -> Result<IndexFile> {
    write_label_list_index_with_pool(
        store,
        value_type,
        sorted_labels,
        old_segments,
        LabelListWriteOptions {
            memory_limit,
            memory_pool: default_scalar_memory_pool(),
            nulls_coverage,
        },
        list_nulls,
    )
    .await
}

async fn write_label_list_index_with_pool(
    store: &dyn IndexStore,
    value_type: &DataType,
    sorted_labels: SendableRecordBatchStream,
    old_segments: Vec<OldSegment<'_>>,
    options: LabelListWriteOptions,
    list_nulls: impl FnOnce() -> RowAddrTreeMap,
) -> Result<IndexFile> {
    // The sort is still streaming when postings start to accumulate. Tightening
    // writer staging and encoder cache under small cgroups avoids overlapping peaks.
    let mut writer = new_bounded_bitmap_batch_writer_with_pool(
        store,
        BITMAP_LOOKUP_NAME,
        value_type,
        options.memory_limit,
        options.memory_pool,
        Arc::new(ScalarMemoryStats::default()),
    )
    .await?;
    build_index_map(sorted_labels, old_segments, &mut writer, ROW_ADDR).await?;
    let nulls = list_nulls();
    if options.nulls_coverage != ListNullsCoverage::UnknownLegacyV0 || !nulls.is_empty() {
        writer
            .add_global_buffer(
                LABEL_LIST_NULLS_METADATA_KEY.to_string(),
                serialize_list_nulls(&nulls)?,
            )
            .await?;
    }
    if options.nulls_coverage == ListNullsCoverage::Exact {
        writer.add_metadata(
            LABEL_LIST_NULLS_EXACT_METADATA_KEY.to_string(),
            LABEL_LIST_NULLS_EXACT_VALUE.to_string(),
        );
    }
    writer.finish().await
}

/// Build a LabelList index from a `(list column, row_addr)` stream, also
/// returning the sort's `SortExec` node.
///
/// The list column is unnested and the resulting labels sorted, so the bitmap
/// builder holds one label's bitmap at a time instead of the whole map. The sort
/// is DataFusion's and spills under `LANCE_MEM_POOL_SIZE`.
///
/// [`train_label_list_index`] is a thin wrapper over this that discards the
/// plan handle and always passes `None` for `mem_pool_size` -- production has
/// no use for either. The spilling-equivalence test calls this directly,
/// passing an explicit `mem_pool_size`, so its forced-spill build can assert
/// on `spill_count` while still running the exact sequence production does,
/// rather than a hand-maintained copy of it that could quietly drift out of
/// step.
#[cfg(test)]
async fn train_label_list_index_with_plan(
    data: SendableRecordBatchStream,
    index_store: &dyn IndexStore,
    mem_pool_size: Option<u64>,
    progress: &dyn crate::progress::IndexBuildProgress,
) -> Result<(IndexFile, Arc<dyn ExecutionPlan>)> {
    train_label_list_index_with_plan_and_pool(data, index_store, mem_pool_size, progress, None)
        .await
}

async fn train_label_list_index_with_plan_and_pool(
    data: SendableRecordBatchStream,
    index_store: &dyn IndexStore,
    mem_pool_size: Option<u64>,
    progress: &dyn crate::progress::IndexBuildProgress,
    memory_pool: Option<Arc<dyn MemoryPool>>,
) -> Result<(IndexFile, Arc<dyn ExecutionPlan>)> {
    let list_nulls = Arc::new(Mutex::new(RowAddrTreeMap::new()));
    let memory_limit = cgroup_memory_limit_bytes();
    let shared_pool: Arc<dyn MemoryPool> = match (memory_pool, mem_pool_size) {
        (Some(pool), _) => pool,
        (None, Some(pool_size)) => {
            let pool_bytes = usize::try_from(pool_size).unwrap_or(usize::MAX).max(1);
            new_tracked_memory_pool(pool_bytes) as Arc<dyn MemoryPool>
        }
        (None, None) => default_scalar_memory_pool(),
    };
    let (sorted, sort_plan) = sort_labels_by_value_with_pool(
        data,
        list_nulls.clone(),
        mem_pool_size,
        memory_limit,
        Some(Arc::clone(&shared_pool)),
    )?;
    let value_type = sorted.schema().field(0).data_type().clone();
    let sorted = crate::progress::stage_until_first_batch(progress, "sort_values", sorted).await?;

    progress
        .stage_start("write_label_list_index", None, "files")
        .await?;
    let file = write_label_list_index_with_pool(
        index_store,
        &value_type,
        sorted,
        Vec::new(),
        LabelListWriteOptions {
            memory_limit,
            memory_pool: shared_pool,
            nulls_coverage: ListNullsCoverage::Exact,
        },
        || list_nulls.lock().unwrap().clone(),
    )
    .await?;
    progress.stage_complete("write_label_list_index").await?;
    Ok((file, sort_plan))
}

/// Build a LabelList index from a `(list column, row_addr)` stream.
#[cfg(test)]
async fn train_label_list_index(
    data: SendableRecordBatchStream,
    index_store: &dyn IndexStore,
    progress: &dyn crate::progress::IndexBuildProgress,
) -> Result<IndexFile> {
    train_label_list_index_with_plan_and_pool(data, index_store, None, progress, None)
        .await
        .map(|(file, _sort_plan)| file)
}

fn validate_merge_source(
    index: &LabelListIndex,
    value_type: &DataType,
    row_addresses: bool,
) -> Result<()> {
    if index.values_index.value_type() != value_type {
        return Err(Error::invalid_input(format!(
            "LabelList segment has value type {:?}, expected {:?}",
            index.values_index.value_type(),
            value_type
        )));
    }
    if index.results_are_row_addresses() != row_addresses {
        return Err(Error::index(
            "cannot merge LabelList segments that disagree on whether they store row \
             ids or row addresses -- rebuild them into one segment first"
                .to_string(),
        ));
    }
    Ok(())
}

/// Merge built LabelList segments with a shared old-data filter.
///
/// Forwards to [`LabelListIndex::merge_segments`] with no new list rows.
#[deprecated(note = "use LabelListIndex::merge_segments")]
pub async fn merge_label_list_indices(
    source_indices: &[Arc<LabelListIndex>],
    dest_store: &dyn IndexStore,
    old_data_filter: Option<OldIndexDataFilter>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<CreatedIndex> {
    crate::resources::admission::check_unscoped_index_build("label list segment merge")?;
    let segments = source_indices.iter().map(Arc::as_ref).collect::<Vec<_>>();
    let old_data_filters = vec![old_data_filter; segments.len()];
    LabelListIndex::merge_segments(
        &segments,
        None,
        dest_store,
        &old_data_filters,
        progress.as_ref(),
    )
    .await
}

/// The serializable state of a [`LabelListIndex`].
///
/// `LabelListIndex` is a thin wrapper around a [`BitmapIndex`] plus a separate
/// row bitmap tracking which list values were `NULL` (lost by unnest at build
/// time). Its cache state is the corresponding [`BitmapIndexState`] plus the
/// already-loaded `list_nulls`.
#[derive(Debug, Clone)]
pub struct LabelListIndexState {
    bitmap_state: BitmapIndexState,
    list_nulls: Arc<RowAddrTreeMap>,
    nulls_coverage: ListNullsCoverage,
}

impl DeepSizeOf for LabelListIndexState {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.bitmap_state.deep_size_of_children(context)
            + self.list_nulls.deep_size_of_children(context)
    }
}

impl LabelListIndexState {
    fn from_index(index: &LabelListIndex) -> Result<Self> {
        Ok(Self {
            bitmap_state: BitmapIndexState::from_index(&index.values_index)?,
            list_nulls: index.list_nulls.clone(),
            nulls_coverage: index.nulls_coverage,
        })
    }

    fn from_scalar_index(index: &dyn ScalarIndex) -> Result<Self> {
        let label_list = index
            .as_any()
            .downcast_ref::<LabelListIndex>()
            .ok_or_else(|| {
                Error::internal(
                    "LabelListIndexState::from_scalar_index called with a non-label-list index",
                )
            })?;
        Self::from_index(label_list)
    }

    fn into_label_list_index(
        self,
        store: Arc<dyn IndexStore>,
        index_cache: &LanceCache,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Arc<LabelListIndex>> {
        let bitmap = self
            .bitmap_state
            .to_bitmap_index(store, index_cache, frag_reuse_index)?;
        Ok(Arc::new(LabelListIndex::new(
            bitmap,
            self.list_nulls,
            self.nulls_coverage,
        )))
    }
}

impl CacheCodecImpl for LabelListIndexState {
    const TYPE_ID: &'static str = "lance.scalar.LabelListIndexState";
    /// Version 4 adds the `nulls_coverage` discriminant and an explicit inner
    /// [`BitmapIndexState`] version so pre-v4 cache entries (which could have
    /// folded missing v0 or unverified v1 metadata into an empty bitmap) miss
    /// and reload from storage, and future `BitmapIndexState` bumps stay decoupled.
    const CURRENT_VERSION: u32 = 4;

    /// Wire format (v4):
    /// ```text
    /// U8       : nulls_coverage (0 = UnknownLegacyV0, 1 = UnverifiedV1, 2 = Exact)
    /// RAW_BLOB : list_nulls (roaring tree map, portable encoding)
    /// RAW_BLOB : inner BitmapIndexState version (4-byte LE u32)
    /// <nested BitmapIndexState body (self-delimiting)>
    /// ```
    fn serialize(&self, w: &mut CacheEntryWriter<'_>) -> Result<()> {
        w.write_u8(self.nulls_coverage as u8)?;
        let mut nulls_bytes = Vec::with_capacity(self.list_nulls.serialized_size());
        self.list_nulls.serialize_into(&mut nulls_bytes)?;
        w.write_raw(&nulls_bytes)?;
        w.write_raw(&BitmapIndexState::CURRENT_VERSION.to_le_bytes())?;
        // The bitmap state writes its own self-delimiting body inline.
        self.bitmap_state.serialize(w)?;
        Ok(())
    }

    fn deserialize(r: &mut CacheEntryReader<'_>) -> Result<Self> {
        if r.version() < Self::CURRENT_VERSION {
            return Err(Error::io(format!(
                "LabelListIndexState cache version {} predates v{} list-null exactness metadata",
                r.version(),
                Self::CURRENT_VERSION
            )));
        }
        let nulls_coverage = ListNullsCoverage::from_u8(r.read_u8()?)?;
        let nulls_bytes = r.read_raw()?;
        let list_nulls = Arc::new(RowAddrTreeMap::deserialize_from(nulls_bytes.as_ref())?);
        let bitmap_version_bytes = r.read_raw()?;
        let bitmap_version_arr: [u8; 4] =
            bitmap_version_bytes.as_ref().try_into().map_err(|_| {
                Error::io(format!(
                    "LabelListIndexState: expected 4-byte bitmap version, got {} bytes",
                    bitmap_version_bytes.len()
                ))
            })?;
        let bitmap_version = u32::from_le_bytes(bitmap_version_arr);
        if bitmap_version > BitmapIndexState::CURRENT_VERSION {
            return Err(Error::io(format!(
                "LabelListIndexState: unsupported inner BitmapIndexState version {bitmap_version} > {}",
                BitmapIndexState::CURRENT_VERSION
            )));
        }
        // The bitmap state is self-delimiting (header + length-prefixed null map
        // + Arrow IPC stream with EOS marker); it continues reading the body
        // from where the bitmap version left off.
        let bitmap_state = BitmapIndexState::deserialize_version(r, bitmap_version)?;
        Ok(Self {
            bitmap_state,
            list_nulls,
            nulls_coverage,
        })
    }
}

struct LabelListIndexStateKey;

impl CacheKey for LabelListIndexStateKey {
    type ValueType = LabelListIndexState;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        "state".into()
    }

    fn type_name() -> &'static str {
        "LabelListIndexState"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.label-list-index-state-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_variant(0);
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<LabelListIndexState>())
    }
}

#[derive(Debug, Default)]
pub struct LabelListIndexPlugin;

pub(super) fn validate_label_list_data_type(data_type: &DataType) -> Result<()> {
    let item_type = match data_type {
        DataType::List(item_field) | DataType::LargeList(item_field) => item_field.data_type(),
        _ => {
            return Err(Error::invalid_input_source(
                format!(
                    "LabelList index can only be created on List or LargeList type columns. Column has type {:?}",
                    data_type
                )
                .into(),
            ));
        }
    };

    if item_type.is_nested() {
        return Err(Error::invalid_input_source(
            format!(
                "LabelList index item type must be non-nested. Column has type {:?}",
                data_type
            )
            .into(),
        ));
    }

    Ok(())
}

#[async_trait]
impl BasicTrainer for LabelListIndexPlugin {
    fn new_training_request(
        &self,
        _params: &str,
        field: &Field,
    ) -> Result<Box<dyn TrainingRequest>> {
        validate_label_list_data_type(field.data_type())?;

        Ok(Box::new(DefaultTrainingRequest::new(
            TrainingCriteria::new(TrainingOrdering::None).with_row_addr(),
        )))
    }

    /// Train a new index
    ///
    /// The provided data must fulfill all the criteria returned by `training_criteria`
    /// and the plugin can rely on this fact.
    async fn train_index(
        &self,
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        request: Box<dyn TrainingRequest>,
        // Training over a fragment subset is supported for distributed builds: the
        // provided `data` stream is already scoped to those fragments, so a partial
        // index covering exactly those rows is produced. Segments are recombined by
        // `LabelListIndex::merge_segments`.
        _fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn crate::progress::IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("label_list trainer")?;
        let schema = data.schema();
        let field = schema
            .column_with_name(VALUE_COLUMN_NAME)
            .ok_or_else(|| {
                Error::invalid_input_source(
                    "Index training data missing value column"
                        .to_string()
                        .into(),
                )
            })?
            .1;

        validate_label_list_data_type(field.data_type())?;

        let memory_pool = request
            .as_any()
            .downcast_ref::<DefaultTrainingRequest>()
            .and_then(DefaultTrainingRequest::memory_pool);
        let (file, _) = train_label_list_index_with_plan_and_pool(
            data,
            index_store,
            None,
            progress.as_ref(),
            memory_pool,
        )
        .await?;
        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pbold::LabelListIndexDetails::default())
                .unwrap(),
            index_version: LABEL_LIST_INDEX_VERSION,
            files: vec![file],
        })
    }
}

#[async_trait]
impl ScalarIndexPlugin for LabelListIndexPlugin {
    fn can_remap(&self, _details: &prost_types::Any) -> Result<bool> {
        Ok(true)
    }

    fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
        Some(self)
    }

    fn name(&self) -> &str {
        "LabelList"
    }

    fn provides_exact_answer(&self) -> bool {
        // It answers list membership, not equality on the whole list, which is
        // what a merge-insert join on the column asks for.
        false
    }

    fn current_minor_version(
        &self,
        index_version: u32,
        _index_details: &prost_types::Any,
    ) -> Option<u32> {
        match index_version {
            LABEL_LIST_ROW_ID_DOMAIN_VERSION | LABEL_LIST_ROW_ADDR_DOMAIN_VERSION => Some(1),
            _ => None,
        }
    }

    fn version(&self) -> u32 {
        LABEL_LIST_INDEX_VERSION
    }

    fn new_query_parser(
        &self,
        index_name: String,
        _index_details: &prost_types::Any,
    ) -> Option<Box<dyn ScalarQueryParser>> {
        Some(Box::new(LabelListQueryParser::new(
            index_name,
            self.name().to_string(),
        )))
    }

    /// Load an index from storage
    async fn load_index(
        &self,
        index_store: Arc<dyn IndexStore>,
        _index_details: &prost_types::Any,
        index_version: u32,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        Ok(
            LabelListIndex::load(index_store, frag_reuse_index, cache, index_version).await?
                as Arc<dyn ScalarIndex>,
        )
    }

    fn supports_batch_row_id_remapping(&self) -> bool {
        true
    }

    fn row_address_version(&self) -> Option<u32> {
        Some(LABEL_LIST_ROW_ADDR_DOMAIN_VERSION)
    }

    fn supports_eager_remap(&self) -> bool {
        true
    }

    fn supports_merge(&self) -> bool {
        true
    }

    async fn load_index_with_remapping(
        &self,
        index_store: Arc<dyn IndexStore>,
        _index_details: &prost_types::Any,
        index_version: u32,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        Ok(
            LabelListIndex::load_with_remapping(index_store, remapping, cache, index_version)
                .await?,
        )
    }

    async fn get_from_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        let Some(state) = cache.get_with_key(&LabelListIndexStateKey).await else {
            return Ok(None);
        };
        let state = (*state).clone();
        let index = state.into_label_list_index(index_store, cache, frag_reuse_index)?;
        Ok(Some(index as Arc<dyn ScalarIndex>))
    }

    async fn put_in_cache(
        &self,
        _index_store: Arc<dyn IndexStore>,
        cache: &LanceCache,
        index: Arc<dyn ScalarIndex>,
    ) -> Result<()> {
        let state = LabelListIndexState::from_scalar_index(index.as_ref())?;
        cache
            .insert_with_key(&LabelListIndexStateKey, Arc::new(state))
            .await;
        Ok(())
    }

    async fn get_or_insert_in_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
        load: ScalarIndexLoad<'_>,
    ) -> Result<Arc<dyn ScalarIndex>> {
        single_flight_open(
            cache,
            LabelListIndexStateKey,
            load,
            LabelListIndexState::from_scalar_index,
            move |state| {
                Ok((*state)
                    .clone()
                    .into_label_list_index(index_store, cache, frag_reuse_index)?
                    as Arc<dyn ScalarIndex>)
            },
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use lance_core::utils::row_addr_remap::RowAddrRemap;
    use std::collections::BTreeMap;

    use std::{ops::Range, sync::atomic::Ordering, time::Duration};

    use arrow_array::builder::{GenericListBuilder, LargeListBuilder, ListBuilder, StringBuilder};
    use arrow_schema::SchemaRef;
    use datafusion_common::ScalarValue;
    use lance_core::cache::CacheCodec;
    use lance_core::utils::address::RowAddress;
    use rstest::rstest;
    use tokio::{sync::Notify, time::timeout};

    use super::super::bitmap::BitmapIndexState;
    use super::super::btree::OrderableScalarValue;
    use super::*;
    use crate::metrics::{LocalMetricsCollector, NoOpMetricsCollector};
    use crate::progress::NoopIndexBuildProgress;
    use crate::scalar::bitmap::test_util::{self, row_addrs};
    use crate::scalar::{IndexReader, budget_test_util::budgeted};
    use lance_core::utils::tempfile::TempObjDir;

    #[rstest]
    #[case::utf8_view(DataType::Utf8View)]
    #[case::binary_view(DataType::BinaryView)]
    fn test_label_slice_bytes_counts_only_used_view_payload(#[case] data_type: DataType) {
        let long = ["x".repeat(100), "y".repeat(20), "z".repeat(30)];
        // "short" is stored inline, so it adds no payload.
        let labels = arrow_array::StringArray::from(vec![
            Some(long[0].as_str()),
            Some(long[1].as_str()),
            None,
            Some("short"),
            Some(long[2].as_str()),
        ]);
        let labels = arrow::compute::cast(&labels, &data_type).unwrap();
        // Each row costs a 16-byte view and an 8-byte row address.
        for (offset, len, expected) in [
            (1, 4, 4 * 24 + 1 + 50),
            (0, 2, 2 * 24 + 120),
            (3, 1, 24),
            (0, 0, 0),
        ] {
            assert_eq!(
                label_slice_bytes(labels.slice(offset, len).as_ref()).unwrap(),
                expected,
                "[{offset}, {len}]"
            );
        }
    }

    #[rstest]
    #[case::list(DataType::List(Arc::new(Field::new(
        "item",
        DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
        true,
    ))))]
    #[case::large_list(DataType::LargeList(Arc::new(Field::new(
        "item",
        DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
        true,
    ))))]
    fn test_rejects_nested_item_type(#[case] data_type: DataType) {
        let field = Field::new(VALUE_COLUMN_NAME, data_type, true);
        let error = LabelListIndexPlugin
            .new_training_request("", &field)
            .err()
            .expect("nested item type should be rejected");

        assert!(
            matches!(error, Error::InvalidInput { .. }),
            "expected invalid input error, got: {error}"
        );
        assert!(
            error
                .to_string()
                .contains("LabelList index item type must be non-nested"),
            "unexpected error: {error}"
        );
    }

    fn sample_state() -> LabelListIndexState {
        let mut index_map = BTreeMap::new();
        for k in 0..32i32 {
            index_map.insert(
                OrderableScalarValue(ScalarValue::Int32(Some(k))),
                k as usize,
            );
        }
        let mut bitmap_nulls = RowAddrTreeMap::new();
        bitmap_nulls.insert(RowAddress::new_from_parts(0, 3).into());
        let bitmap_state = BitmapIndexState::new_for_test(index_map, bitmap_nulls, DataType::Int32);

        let mut list_nulls = RowAddrTreeMap::new();
        list_nulls.insert(RowAddress::new_from_parts(0, 9).into());
        LabelListIndexState {
            bitmap_state,
            list_nulls: Arc::new(list_nulls),
            nulls_coverage: ListNullsCoverage::Exact,
        }
    }

    #[test]
    fn test_label_list_state_codec_roundtrip() {
        let state = sample_state();
        let mut buf = Vec::new();
        state
            .serialize(&mut CacheEntryWriter::new(&mut buf))
            .unwrap();
        let data = Bytes::from(buf);
        let mut reader = CacheEntryReader::new(&data, 0, LabelListIndexState::CURRENT_VERSION);
        let restored = LabelListIndexState::deserialize(&mut reader).unwrap();

        assert_eq!(&*restored.list_nulls, &*state.list_nulls);
        assert_eq!(
            restored.bitmap_state.index_map(),
            state.bitmap_state.index_map()
        );
        assert_eq!(
            restored.bitmap_state.null_map(),
            state.bitmap_state.null_map()
        );
    }

    /// The nested bitmap state must decode through the full envelope after the
    /// leading `list_nulls` RAW_BLOB, from a buffer whose sections do not start
    /// at the offsets the writer saw.
    #[test]
    fn test_label_list_state_codec_envelope_roundtrip() {
        const ALIGN: usize = 64;
        let state = sample_state();
        let codec = CacheCodec::from_impl::<LabelListIndexState>();
        let any: Arc<dyn std::any::Any + Send + Sync> = Arc::new(state.clone());
        let mut buf = Vec::new();
        codec.serialize(&any, &mut buf).unwrap();

        let mut v = vec![0u8; buf.len() + ALIGN];
        let pad = (ALIGN - (v.as_ptr() as usize % ALIGN)) % ALIGN;
        v[pad..pad + buf.len()].copy_from_slice(&buf);
        let data = Bytes::from(v).slice(pad..pad + buf.len());

        let restored = codec.deserialize(&data).hit().unwrap();
        let restored = restored.downcast::<LabelListIndexState>().unwrap();
        assert_eq!(&*restored.list_nulls, &*state.list_nulls);
        assert_eq!(
            restored.bitmap_state.index_map(),
            state.bitmap_state.index_map()
        );
    }

    // One scan batch unnests to more bytes than the small pool can admit at once.
    // The separate spill test checks the multi-batch merge path.
    #[tokio::test]
    async fn test_train_index_handles_a_wide_list_in_one_scan_batch() {
        const ROWS: usize = 256;
        const LABELS_PER_ROW: usize = 512;
        const LABEL_PAD: usize = 200;
        let labels: Vec<String> = (0..LABELS_PER_ROW)
            .map(|label| format!("label-{label:04}{}", "p".repeat(LABEL_PAD)))
            .collect();

        let schema = label_list_schema();
        let mut builder =
            arrow_array::builder::ListBuilder::new(arrow_array::builder::StringBuilder::new());
        for _ in 0..ROWS {
            for label in &labels {
                builder.values().append_value(label);
            }
            builder.append(true);
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(builder.finish()),
                Arc::new(UInt64Array::from_iter_values(0..ROWS as u64)),
            ],
        )
        .unwrap();
        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::once(std::future::ready(Ok(batch))),
        ));

        let (_tmpdir, store) = test_util::index_store();
        train_label_list_index_with_plan(
            stream,
            store.as_ref(),
            Some(32 * 1024 * 1024),
            &NoopIndexBuildProgress,
        )
        .await
        .expect("the wide-list fixture must build with the selected pool");

        // Every row carries every label, so each posting covers all rows.
        let expected = IndexContents {
            labels: labels
                .into_iter()
                .map(|label| (Some(label), (0..ROWS as u64).collect()))
                .collect(),
            list_nulls: vec![],
        };
        assert_eq!(read_index_contents(store.as_ref()).await, expected);
    }

    // ---- shared fixtures for the spill-build tests ------------------------

    /// One test row: its address, and either a null list or a list whose
    /// elements may individually be null. Both null shapes matter — a null list
    /// is recorded in `list_nulls`, a null element survives unnesting as a null
    /// index key.
    type SampleRow = (u64, Option<Vec<Option<String>>>);

    /// Deterministic rows with heavy label reuse, a null list every 17th row,
    /// and a null element every 11th, so every code path sees both.
    fn sample_label_list_rows(count: usize, addr_offset: u64) -> Vec<SampleRow> {
        let rows: Vec<SampleRow> = (0..count)
            .map(|i| {
                let addr = addr_offset + i as u64;
                if i % 17 == 0 {
                    return (addr, None);
                }
                let mut labels: Vec<Option<String>> = (0..(i % 4) + 1)
                    .map(|k| Some(format!("label-{:04}", (i * 7 + k * 13) % 200)))
                    .collect();
                if i % 11 == 0 {
                    labels.push(None);
                }
                (addr, Some(labels))
            })
            .collect();

        // Guarded here rather than in each caller: several tests rely on this
        // fixture carrying both null shapes, and a change to the pattern above
        // would otherwise silently stop exercising them everywhere at once.
        // That the shapes then reach the right places in the index is
        // `test_null_element_null_list_and_empty_list_stay_distinct`'s job.
        assert!(
            rows.iter().any(|(_, labels)| labels.is_none()),
            "fixture must contain a null list; {count} rows is too few"
        );
        assert!(
            rows.iter()
                .any(|(_, labels)| labels.as_ref().is_some_and(|l| l.contains(&None))),
            "fixture must contain a null label; {count} rows is too few"
        );
        rows
    }

    fn label_list_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new(
                VALUE_COLUMN_NAME,
                DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                true,
            ),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]))
    }

    /// Chunk the rows into several batches so the builder crosses batch
    /// boundaries the way a real scan does.
    fn sample_rows_to_stream(rows: &[SampleRow]) -> SendableRecordBatchStream {
        let schema = label_list_schema();
        let batches: Vec<_> = rows
            .chunks(64)
            .map(|chunk| {
                let mut builder = arrow_array::builder::ListBuilder::new(
                    arrow_array::builder::StringBuilder::new(),
                );
                for (_, labels) in chunk {
                    match labels {
                        Some(labels) => {
                            for label in labels {
                                builder.values().append_option(label.as_deref());
                            }
                            builder.append(true);
                        }
                        None => builder.append(false),
                    }
                }
                let addrs = UInt64Array::from_iter_values(chunk.iter().map(|(addr, _)| *addr));
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(builder.finish()), Arc::new(addrs)],
                )
                .unwrap()
            })
            .collect();

        Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(batches.into_iter().map(Ok)),
        ))
    }

    /// The index as a comparable value: labels (nulls included) each mapped to
    /// their sorted row addresses, plus the separately-stored `list_nulls`.
    /// Read from the file rather than the loaded index so that the on-disk
    /// format itself is what the assertions compare.
    #[derive(Debug, PartialEq, Eq)]
    struct IndexContents {
        labels: Vec<(Option<String>, Vec<u64>)>,
        list_nulls: Vec<u64>,
    }

    /// Also asserts that the directory holds nothing but the index. Spill files
    /// belong in local scratch, and every path that writes an index here --
    /// build, update, remap, merge -- must leave none of them behind, so the
    /// check lives where all of them are already read back.
    async fn read_index_contents(store: &dyn IndexStore) -> IndexContents {
        let files: Vec<String> = store
            .list_files_with_sizes()
            .await
            .unwrap()
            .into_iter()
            .map(|file| file.path)
            .collect();
        assert_eq!(files, vec![BITMAP_LOOKUP_NAME.to_string()]);

        let mut labels: Vec<(Option<String>, Vec<u64>)> =
            test_util::read_key_bitmaps(store, BITMAP_LOOKUP_NAME)
                .await
                .into_iter()
                .map(|(key, bitmap)| (key, row_addrs(&bitmap)))
                .collect();
        // The build path emits keys in sorted order; older indexes on disk are
        // in arbitrary order. Sort so the comparison is order-independent.
        labels.sort();

        let (list_nulls, _, _) = read_list_nulls(store.clone_arc(), None).await.unwrap();
        IndexContents {
            labels,
            list_nulls: row_addrs(&list_nulls),
        }
    }

    async fn build_label_list_index(rows: &[SampleRow]) -> IndexContents {
        let (_tmpdir, store) = test_util::index_store();
        train_label_list_index(
            sample_rows_to_stream(rows),
            store.as_ref(),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        read_index_contents(store.as_ref()).await
    }

    // Every LabelList build or update now sorts through DataFusion with spilling
    // enabled. Most tests below get that from the default, process-cached
    // session, whose pool `LANCE_MEM_POOL_SIZE` governs, and so share that
    // resource group -- see the same pattern in btree.rs and json.rs.
    // The spill-forcing test below passes an explicit `mem_pool_size` for the
    // spilling half, but its baseline build goes through the default session
    // like everything else, so it joins the group too.
    /// A pool this small forces the sort below to spill: `new_session_context`
    /// reserves `(pool / 3).min(40 MiB)` up front, leaving only `2 * pool / 3`
    /// (about 171 KiB here) for in-memory accumulation, which the fixture's
    /// unnested data clears. A smaller pool (tried down to 64 KiB) instead
    /// fails the final spill-merge with `ResourcesExhausted`, since that step
    /// also draws on the same budget -- this size was picked empirically to
    /// leave it enough room. Measured at this size: 3 spills, 108,096 bytes and
    /// 4,878 rows spilled, consistent across repeated runs.
    const SPILL_FORCING_POOL_BYTES: u64 = 256 * 1024;

    /// The sort spills through DataFusion's memory pool, so a build that spills
    /// must produce the same index as one that does not. Forced via an explicit
    /// `mem_pool_size` rather than by mutating the process-wide
    /// `LANCE_MEM_POOL_SIZE` that every other cached session shares, so this
    /// test needs no serialization against them.
    ///
    /// A small pool alone does not prove a spill happened -- the sort could stay
    /// under budget, or a regression could silently drop `use_spilling` -- so this
    /// also reads the `SortExec`'s own metrics after the build completes and
    /// asserts `spill_count > 0`. Calling [`train_label_list_index_with_plan`]
    /// directly (rather than the equivalent hand-written unnest/sort/write
    /// sequence) is what lets the forced-spill build assert on the plan while
    /// still running the exact production build path -- the same one `generous`
    /// below runs through `build_label_list_index`, which uses the shared
    /// default session and is why this joins the serial group.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_train_index_identical_when_the_sort_spills() {
        // Large enough that the unnested data clears the spill-forcing pool's
        // remaining budget with room to spare; small enough to sort and spill
        // well within the one-second test budget.
        const ROWS: usize = 2_000;
        let rows = sample_label_list_rows(ROWS, 0);

        let generous = build_label_list_index(&rows).await;

        let (_tmpdir, store) = test_util::index_store();
        let (_file, sort_plan) = train_label_list_index_with_plan(
            sample_rows_to_stream(&rows),
            store.as_ref(),
            Some(SPILL_FORCING_POOL_BYTES),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        let metrics = sort_plan.metrics().expect("SortExec must report metrics");
        assert!(
            metrics.spill_count().unwrap_or(0) > 0,
            "fixture and pool size must force a real spill, or this test \
             cannot tell a working spill path from a broken one; got \
             metrics: {metrics:?}"
        );

        let tiny = read_index_contents(store.as_ref()).await;

        assert_eq!(generous, tiny, "a spilling sort must not change the index");
    }

    // Unsplit inputs would produce multiple chunks in the in-memory spill merge.
    // DataFusion's spawn_buffered reads ahead only on a multi-thread runtime.
    #[tokio::test(flavor = "multi_thread")]
    async fn test_train_index_spills_wide_labels_in_a_large_pool() {
        const POOL_BYTES: u64 = 256 * 1024 * 1024;
        const LABEL_BYTES: usize = 1024;
        const DISTINCT_LABELS: usize = 1024;
        // 64 rows x 256 labels unnest to 16,384 rows: two of the sort's 8,192-row
        // chunks.
        const ROWS_PER_BATCH: usize = 64;
        const LABELS_PER_ROW: usize = 256;
        // 128 MiB of labels forces spilling with sort overhead and the 40 MiB
        // merge reservation. Without row splitting, this fails in ExternalSorterMerge.
        const BATCHES: usize = 8;

        let labels: Vec<String> = (0..DISTINCT_LABELS)
            .map(|i| format!("label-{i:04}-{}", "p".repeat(LABEL_BYTES - 11)))
            .collect();
        let schema = label_list_schema();
        let batch_schema = schema.clone();
        let input_labels = labels.clone();
        let batches = (0..BATCHES).map(move |batch_idx| {
            let mut builder =
                arrow_array::builder::ListBuilder::new(arrow_array::builder::StringBuilder::new());
            let first_row = batch_idx * ROWS_PER_BATCH;
            for row in first_row..first_row + ROWS_PER_BATCH {
                for slot in row * LABELS_PER_ROW..(row + 1) * LABELS_PER_ROW {
                    builder
                        .values()
                        .append_value(&input_labels[slot % DISTINCT_LABELS]);
                }
                builder.append(true);
            }
            let addrs = UInt64Array::from_iter_values(
                (first_row..first_row + ROWS_PER_BATCH).map(|row| row as u64),
            );
            Ok(RecordBatch::try_new(
                batch_schema.clone(),
                vec![Arc::new(builder.finish()), Arc::new(addrs)],
            )
            .unwrap())
        });
        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(batches),
        ));

        let (_tmpdir, store) = test_util::index_store();
        let (_file, sort_plan) = train_label_list_index_with_plan(
            stream,
            store.as_ref(),
            Some(POOL_BYTES),
            &NoopIndexBuildProgress,
        )
        .await
        .expect("wide labels must build when a large pool's sort spills");

        let metrics = sort_plan.metrics().expect("SortExec must report metrics");
        assert!(
            metrics.spill_count().unwrap_or(0) > 0,
            "the fixture must force a spill; got metrics: {metrics:?}"
        );

        let expected = IndexContents {
            labels: labels
                .into_iter()
                .enumerate()
                .map(|(i, label)| {
                    // Each group of 256 labels belongs to one of four row classes.
                    let addrs = (i / LABELS_PER_ROW..BATCHES * ROWS_PER_BATCH)
                        .step_by(DISTINCT_LABELS / LABELS_PER_ROW)
                        .map(|row| row as u64)
                        .collect();
                    (Some(label), addrs)
                })
                .collect(),
            list_nulls: vec![],
        };
        assert_eq!(read_index_contents(store.as_ref()).await, expected);
    }

    async fn build_label_list_segment(rows: &[SampleRow]) -> (TempObjDir, Arc<LabelListIndex>) {
        let (tmpdir, store) = test_util::index_store();
        train_label_list_index(
            sample_rows_to_stream(rows),
            store.as_ref(),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        let index = LabelListIndex::load(
            store,
            None,
            &LanceCache::no_cache(),
            LABEL_LIST_INDEX_VERSION,
        )
        .await
        .unwrap();
        (tmpdir, index)
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_labels_in_range_borrows_distinct_non_null_keys() {
        let rows = [
            (0, Some(vec![Some("b".into()), None, Some("a".into())])),
            (1, None),
            (2, Some(vec![])),
            (1 << 32, Some(vec![Some("c".into()), Some("b".into())])),
        ];
        let (_dir, index) = build_label_list_segment(&rows).await;
        let labels: Vec<_> = index.labels_in_range(..).unwrap().collect();
        assert_eq!(labels, ["a", "b", "c"].map(ScalarValue::from).each_ref());

        let mut subset = index
            .labels_in_range(ScalarValue::from("b")..ScalarValue::from("c"))
            .unwrap();
        assert!(std::ptr::eq(subset.next().unwrap(), labels[1]));
        assert_eq!(subset.next(), None);
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_labels_in_range_without_non_null_keys() {
        let rows = [(0, None), (1, Some(vec![])), (2, Some(vec![None]))];
        let (_dir, index) = build_label_list_segment(&rows).await;
        assert_eq!(index.labels_in_range(..).unwrap().next(), None);
    }

    #[tokio::test]
    async fn test_labels_in_range_from_cached_state_without_postings() {
        // The store is empty. Only the cached dictionary is available.
        let (_dir, store) = test_util::index_store();
        let index = sample_state()
            .into_label_list_index(store, &LanceCache::no_cache(), None)
            .unwrap();
        let bounds = (
            Bound::Excluded(ScalarValue::from(28)),
            Bound::Included(ScalarValue::from(30)),
        );
        assert!(
            index
                .labels_in_range(bounds)
                .unwrap()
                .cloned()
                .eq([29, 30].map(ScalarValue::from))
        );
        let key = ScalarValue::from(10);
        let equal = (Bound::Excluded(key.clone()), Bound::Excluded(key.clone()));
        assert_eq!(index.labels_in_range(equal).unwrap().next(), None);
        assert_eq!(
            index
                .labels_in_range(key..ScalarValue::from(3))
                .unwrap()
                .next(),
            None
        );
    }

    #[rstest]
    #[case::null(ScalarValue::Int32(None))]
    #[case::wrong_type(ScalarValue::from("a"))]
    #[tokio::test]
    async fn test_labels_in_range_rejects_invalid_bounds(#[case] bound: ScalarValue) {
        let (_dir, store) = test_util::index_store();
        let index = sample_state()
            .into_label_list_index(store, &LanceCache::no_cache(), None)
            .unwrap();
        let error = index
            .labels_in_range(..=bound)
            .err()
            .expect("invalid upper bound");
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("non-null LabelList bound of type Int32")
        );
    }

    #[rstest]
    #[case::any(LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some("a".into()))]))]
    #[case::all(LabelListQuery::HasAllLabels(vec![ScalarValue::Utf8(Some("a".into()))]))]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_search_options_preserve_true_rows_without_tracking_list_nulls(
        #[case] query: LabelListQuery,
    ) {
        let other_fragment = 1u64 << 32;
        let rows: Vec<SampleRow> = vec![
            (0, Some(vec![Some("a".into())])),
            (1, None),
            (other_fragment, Some(vec![Some("a".into()), None])),
            (other_fragment + 1, Some(vec![])),
            (other_fragment + 2, Some(vec![None])),
        ];
        let (_dir, index) = build_label_list_segment(&rows).await;
        let SearchResult::Exact(tracked) =
            index.search(&query, &NoOpMetricsCollector).await.unwrap()
        else {
            panic!("label-list search must be exact");
        };
        let SearchResult::Exact(untracked) = index
            .search_with_options(
                &query,
                SearchOptions::default().with_track_nulls(false),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("label-list search must be exact");
        };
        assert_eq!(row_addrs(tracked.null_rows()), vec![1]);
        assert!(untracked.null_rows().is_empty());
        assert_eq!(row_addrs(&tracked.true_rows()), vec![0, other_fragment]);
        assert_eq!(untracked.true_rows(), tracked.true_rows());
    }

    /// `calculate_included_frags` reports that coverage cannot be rebuilt from
    /// the index files rather than panicking (it was `unimplemented!()`): the
    /// values index and null-list set are keyed by row id, which does not
    /// identify a fragment once stable row ids are enabled. `migrate_indices`
    /// relies on this error to keep the authoritative fragment bitmap.
    #[tokio::test]
    async fn test_label_list_calculate_included_frags_is_unsupported() {
        let rows: Vec<SampleRow> = vec![
            (1u64 << 32, Some(vec![Some("a".to_string())])),
            (2u64 << 32, Some(vec![Some("b".to_string())])),
            (3u64 << 32, None),
        ];
        let (_dir, index) = build_label_list_segment(&rows).await;

        let err = index.calculate_included_frags().await.unwrap_err();
        assert!(
            err.to_string()
                .contains("do not recalculate fragment coverage from their files"),
            "label list coverage recovery must be not_supported, got: {err}"
        );
    }

    /// `set_intersection` must stop pulling the per-label search stream once
    /// the accumulator is empty: each remaining pull is a bitmap load (a disk
    /// round trip on a cold cache) whose result cannot revive an empty
    /// intersection. Counted through the metrics collector, so the assertion
    /// is deterministic rather than a timing claim.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_has_all_labels_stops_searching_once_intersection_is_empty() {
        // 'a' covers rows 0, 1 and 12 and 'b' covers rows 2-3 -- disjoint, so
        // the accumulator empties after the second label and none of
        // 'c'..='j', each present in the index, can change the answer. Row 12
        // (a null element) must not leak into the null rows; row 13 (a null
        // list) must stay NULL after the early stop.
        let mut rows: Vec<SampleRow> = vec![
            (0, Some(vec![Some("a".to_string())])),
            (1, Some(vec![Some("a".to_string())])),
            (2, Some(vec![Some("b".to_string())])),
            (3, Some(vec![Some("b".to_string())])),
        ];
        for (offset, label) in ('c'..='j').enumerate() {
            rows.push((4 + offset as u64, Some(vec![Some(label.to_string())])));
        }
        rows.push((12, Some(vec![Some("a".to_string()), None])));
        rows.push((13, None));
        let (_dir, index) = build_label_list_segment(&rows).await;

        let labels: Vec<ScalarValue> = ('a'..='j')
            .map(|label| ScalarValue::Utf8(Some(label.to_string())))
            .collect();
        let query = LabelListQuery::HasAllLabels(labels);
        // The segment loads through a no-op cache, so every label search that
        // runs records exactly one part load.
        let metrics = LocalMetricsCollector::default();
        let result = index.search(&query, &metrics).await.unwrap();

        let SearchResult::Exact(found) = result else {
            panic!("label list search must be exact");
        };
        assert!(
            found.true_rows().is_empty(),
            "disjoint 'a' and 'b' must select no rows"
        );
        assert_eq!(row_addrs(found.null_rows()), vec![13]);
        assert_eq!(
            metrics.parts_loaded.load(Ordering::Relaxed),
            2,
            "the search must stop after the label that empties the intersection"
        );
    }

    #[rstest]
    #[case::missing_last(["a", "missing"])]
    #[case::missing_first(["missing", "a"])]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_has_all_missing_key_skips_postings(#[case] labels: [&str; 2]) {
        let rows = [
            (0, Some(vec![Some("a".into()), None])),
            (1, None),
            (2, Some(vec![])),
        ];
        let (_dir, index) = build_label_list_segment(&rows).await;
        let query = LabelListQuery::HasAllLabels(
            labels
                .map(|label| ScalarValue::Utf8(Some(label.into())))
                .to_vec(),
        );
        for track_nulls in [false, true] {
            let metrics = LocalMetricsCollector::default();
            let SearchResult::Exact(found) = index
                .search_with_options(
                    &query,
                    SearchOptions::default().with_track_nulls(track_nulls),
                    &metrics,
                )
                .await
                .unwrap()
            else {
                panic!("label-list search must be exact");
            };
            assert!(found.true_rows().is_empty());
            assert_eq!(
                row_addrs(found.null_rows()),
                if track_nulls { vec![1] } else { vec![] }
            );
            assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), 0);
        }
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_has_any_labels_unions_distinct_postings_with_a_budget() {
        let rows = [
            (0, Some(vec![Some("a".into()), None])),
            (1, Some(vec![Some("b".into())])),
            (2, Some(vec![Some("a".into()), Some("b".into())])),
            (3, None),
            (4, Some(vec![Some("other".into())])),
        ];
        let (_dir, index) = build_label_list_segment(&rows).await;
        let query = LabelListQuery::HasAnyLabel(
            ["b", "a", "missing", "a"]
                .map(|label| ScalarValue::Utf8(Some(label.into())))
                .to_vec(),
        );
        let (budget, metrics) = budgeted();
        let SearchResult::Exact(found) =
            timeout(Duration::from_secs(5), index.search(&query, &metrics))
                .await
                .unwrap()
                .unwrap()
        else {
            panic!("label-list search must be exact");
        };
        assert_eq!(row_addrs(&found.true_rows()), vec![0, 1, 2]);
        assert_eq!(row_addrs(found.null_rows()), vec![3]);
        assert!(budget.stats().peak_reserved_bytes > 0);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn test_cancelled_parallel_labels_release_the_read_window() {
        use arrow_array::Int32Array;

        use crate::scalar::budget_test_util::PausedBitmapLoads;

        let postings = [17u64, 23].map(|row| {
            let mut result = RowAddrTreeMap::default();
            result.insert(row);
            result
        });
        let (_directory, store) =
            test_util::full_zip_posting_store(Arc::new(Int32Array::from(vec![7, 9])), &postings)
                .await;
        let paused = Arc::new(PausedBitmapLoads::new());
        let cache = LanceCache::with_backend(paused.clone());
        let bitmap = BitmapIndex::load(store, None, &cache, true).await.unwrap();
        let index = LabelListIndex::new(
            bitmap,
            Arc::new(RowAddrTreeMap::default()),
            ListNullsCoverage::Exact,
        );
        let (budget, metrics) = budgeted();
        let reads = index
            .values_index
            .parallel_posting_reads(&[0, 1], UNION_POSTING_READS, &metrics)
            .await
            .unwrap()
            .expect("the native fixture must qualify for parallel reads");
        assert_eq!(reads.width, 2);
        let query = LabelListQuery::HasAnyLabel(vec![7.into(), 9.into()]);
        let mut search = Box::pin(index.search(&query, &metrics));
        timeout(Duration::from_secs(5), async {
            tokio::select! {
                result = &mut search => panic!("label reads completed before cancellation: {result:?}"),
                started = paused.started.acquire_many(2) => started.unwrap().forget(),
            }
        })
        .await
        .expect("both label reads must be in flight");
        assert_eq!(budget.reserved_bytes(), reads.bytes);
        drop(search);
        assert_eq!(budget.reserved_bytes(), 0);

        paused.resume.add_permits(2);
        let SearchResult::Exact(found) =
            timeout(Duration::from_secs(5), index.search(&query, &metrics))
                .await
                .unwrap()
                .unwrap()
        else {
            panic!("label-list search must be exact");
        };
        assert_eq!(row_addrs(&found.true_rows()), vec![17, 23]);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[rstest]
    #[case::three_windows(&[140, 1, 40, 7, 79, 39], false)]
    #[case::outside_of_all_windows(&[1, 40, 7, 81], false)]
    #[case::shared_postings(&[1, 1, 100, 40, 100], true)]
    #[tokio::test]
    async fn test_labels_of_several_pages_stay_within_the_read_budget(
        #[case] labels: &[i32],
        #[case] cached: bool,
    ) {
        use lance_io::read_budget::{QueryId, ReadMemoryBudget};

        use crate::scalar::budget_test_util::Budgeted;

        let (_directory, store, postings) = test_util::four_page_postings().await;
        let cache = if cached {
            LanceCache::with_capacity(16 << 20)
        } else {
            LanceCache::no_cache()
        };
        let bitmap = BitmapIndex::load(store, None, &cache, true).await.unwrap();
        let index = LabelListIndex::new(
            bitmap,
            Arc::new(RowAddrTreeMap::default()),
            ListNullsCoverage::Exact,
        );
        let budget = Arc::new(ReadMemoryBudget::new(16 << 20));
        let metrics = Budgeted(budget.reader(QueryId::unique()));
        let selected: Vec<_> = labels.iter().map(|&key| &postings[key as usize]).collect();
        let values: Vec<ScalarValue> = labels.iter().map(|&key| key.into()).collect();

        let query = LabelListQuery::HasAnyLabel(values.clone());
        let SearchResult::Exact(any) = index.search(&query, &metrics).await.unwrap() else {
            panic!("label-list search must be exact");
        };
        assert_eq!(any.true_rows(), RowAddrTreeMap::union_all(&selected));
        assert!(budget.stats().peak_reserved_bytes <= budget.unit_bytes());

        let query = LabelListQuery::HasAllLabels(values);
        let SearchResult::Exact(all) = index.search(&query, &metrics).await.unwrap() else {
            panic!("label-list search must be exact");
        };
        assert_eq!(row_addrs(&all.true_rows()), vec![test_util::SHARED_ROW]);
        assert_eq!(budget.reserved_bytes(), 0);
        if cached {
            // Neither the union nor the intersection may change a cached posting.
            for (&key, expected) in labels.iter().zip(selected) {
                let single = LabelListQuery::HasAnyLabel(vec![key.into()]);
                let SearchResult::Exact(rows) = index.search(&single, &metrics).await.unwrap()
                else {
                    panic!("label-list search must be exact");
                };
                assert_eq!(rows.selected_rows(), expected);
            }
        }
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_has_all_present_posting_error_and_cancellation_release_budget() {
        #[derive(Clone, Copy)]
        enum PostingRead {
            Pause,
            Fail,
            Pass,
        }

        struct ControlledReader {
            inner: Arc<dyn IndexReader>,
            mode: Mutex<PostingRead>,
            started: Notify,
        }

        #[async_trait]
        impl IndexReader for ControlledReader {
            async fn read_record_batch(&self, n: u64, size: u64) -> Result<RecordBatch> {
                self.inner.read_record_batch(n, size).await
            }
            async fn estimate_read(
                &self,
                ranges: &[Range<usize>],
                columns: Option<&[&str]>,
            ) -> Result<u64> {
                self.inner.estimate_read(ranges, columns).await
            }
            async fn read_range(
                &self,
                range: Range<usize>,
                columns: Option<&[&str]>,
            ) -> Result<RecordBatch> {
                assert_eq!(columns, Some(["bitmaps"].as_slice()));
                let mode = *self.mode.lock().unwrap();
                match mode {
                    PostingRead::Pause => {
                        self.started.notify_one();
                        std::future::pending().await
                    }
                    PostingRead::Fail => Err(Error::io("injected posting read failure")),
                    PostingRead::Pass => self.inner.read_range(range, columns).await,
                }
            }
            async fn num_batches(&self, size: u64) -> u32 {
                self.inner.num_batches(size).await
            }
            fn num_rows(&self) -> usize {
                self.inner.num_rows()
            }
            fn schema(&self) -> &lance_core::datatypes::Schema {
                self.inner.schema()
            }
        }

        let (_dir, store) = test_util::index_store();
        let rows = [(0, Some(vec![Some("a".into()), Some("b".into())]))];
        train_label_list_index(
            sample_rows_to_stream(&rows),
            store.as_ref(),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        let index = LabelListIndex::load(
            store.clone(),
            None,
            &LanceCache::no_cache(),
            LABEL_LIST_INDEX_VERSION,
        )
        .await
        .unwrap();
        // Intercept the posting read itself, even if the file reader can satisfy
        // that range from bytes it already prefetched while opening the file.
        let reader = Arc::new(ControlledReader {
            inner: store.open_index_file(BITMAP_LOOKUP_NAME).await.unwrap(),
            mode: Mutex::new(PostingRead::Pause),
            started: Notify::new(),
        });
        test_util::set_posting_reader(&index.values_index, reader.clone()).await;
        let query = LabelListQuery::HasAllLabels(
            ["a", "b"]
                .map(|label| ScalarValue::Utf8(Some(label.into())))
                .to_vec(),
        );
        let (budget, metrics) = budgeted();
        let mut search = Box::pin(index.search(&query, &metrics));
        timeout(Duration::from_secs(5), async {
            tokio::select! {
                result = &mut search => panic!("posting completed before cancellation: {result:?}"),
                _ = reader.started.notified() => {},
            }
        })
        .await
        .expect("posting did not start");
        assert!(budget.reserved_bytes() > 0);
        drop(search);
        assert_eq!(budget.reserved_bytes(), 0);
        *reader.mode.lock().unwrap() = PostingRead::Fail;
        let failure = timeout(Duration::from_secs(5), index.search(&query, &metrics))
            .await
            .unwrap()
            .unwrap_err();
        assert!(matches!(failure, Error::IO { .. }), "{failure}");
        assert!(
            failure
                .to_string()
                .contains("injected posting read failure"),
            "{failure}"
        );
        assert_eq!(budget.reserved_bytes(), 0);
        *reader.mode.lock().unwrap() = PostingRead::Pass;
        let SearchResult::Exact(found) =
            timeout(Duration::from_secs(5), index.search(&query, &metrics))
                .await
                .unwrap()
                .unwrap()
        else {
            panic!("label-list search must be exact");
        };
        assert_eq!(row_addrs(&found.true_rows()), vec![0]);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    /// `remap` carries `list_nulls` in a global buffer written through the
    /// streaming writer, and nothing else covers that path. If the buffer or its
    /// metadata key were dropped, `read_list_nulls` would return an empty set and
    /// the index would be classified as pre-nulls, so `NOT` filters over nullable
    /// list columns would return wrong rows with only a warning -- no error.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_remap_rewrites_addresses_and_preserves_list_nulls() {
        const OLD_FRAGMENT: u64 = 1 << 32;
        const NEW_FRAGMENT: u64 = 3 << 32;
        const ROWS: usize = 120;

        let rows = sample_label_list_rows(ROWS, OLD_FRAGMENT);
        // Built here rather than via build_label_list_segment so the source
        // store stays reachable, to compare against after the remap.
        let (_src_dir, src_store) = test_util::index_store();
        train_label_list_index(
            sample_rows_to_stream(&rows),
            src_store.as_ref(),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        let index = LabelListIndex::load(
            src_store.clone(),
            None,
            &LanceCache::no_cache(),
            LABEL_LIST_INDEX_VERSION,
        )
        .await
        .unwrap();

        let before = read_index_contents(src_store.as_ref()).await;

        // Move every row to a new fragment, and delete one so the dropped-row
        // path is covered too.
        let deleted = OLD_FRAGMENT + 1;
        let mapping = RowAddrRemap::direct(
            (0..ROWS as u64)
                .map(|i| {
                    let old = OLD_FRAGMENT + i;
                    (old, (old != deleted).then_some(NEW_FRAGMENT + i))
                })
                .collect(),
        );

        let (_dest_dir, dest_store) = test_util::index_store();
        index.remap(&mapping, dest_store.as_ref()).await.unwrap();
        let after = read_index_contents(dest_store.as_ref()).await;

        let remapped = |addrs: &[u64]| -> Vec<u64> {
            addrs
                .iter()
                .filter(|addr| **addr != deleted)
                .map(|addr| addr - OLD_FRAGMENT + NEW_FRAGMENT)
                .collect()
        };

        // The nulls buffer must survive, remapped, not silently become empty.
        assert_eq!(
            after.list_nulls,
            remapped(&before.list_nulls),
            "list_nulls must be carried through remap with its addresses rewritten"
        );

        assert_eq!(
            after.labels,
            before
                .labels
                .iter()
                .map(|(key, addrs)| (key.clone(), remapped(addrs)))
                .collect::<Vec<_>>(),
            "every label must survive with its addresses rewritten to the new fragment"
        );
    }

    /// Many segments whose keys interleave without overlapping is the case key
    /// selection must handle in `log(segments)` rather than by scanning every
    /// segment for every key. Covers both shapes at once: a vocabulary unique to
    /// each segment, plus one label every segment holds.
    ///
    /// The merge must equal a single build over the same rows, and being
    /// key-driven it must also report progress as it goes -- reporting once on
    /// return leaves a long merge indistinguishable from a hung one -- against a
    /// denominator it actually reaches. Source entries give one; emitted keys do
    /// not, since the shared label emits one row for `NUM_SEGMENTS` entries.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_segment_merge_matches_single_build_and_reports_progress() {
        const NUM_SEGMENTS: usize = 5;
        const ROWS_PER_SEGMENT: usize = 40;
        const SHARED_LABEL: &str = "shared";

        fn segment_rows(segment: usize) -> Vec<SampleRow> {
            (0..ROWS_PER_SEGMENT)
                .map(|i| {
                    let addr = ((segment as u64) << 32) | i as u64;
                    // A null list every 7th row and a null label every 5th, so
                    // the merge carries both null shapes as well.
                    if i % 7 == 0 {
                        return (addr, None);
                    }
                    // Striding by the segment count interleaves the vocabularies,
                    // so each segment's keys fall between its neighbours' rather
                    // than alongside them.
                    let mut labels = vec![
                        Some(format!("label-{:04}", i * NUM_SEGMENTS + segment)),
                        Some(SHARED_LABEL.to_string()),
                    ];
                    if i % 5 == 0 {
                        labels.push(None);
                    }
                    (addr, Some(labels))
                })
                .collect()
        }

        let mut all_rows = Vec::new();
        let mut segments = Vec::new();
        let mut _dirs = Vec::new();
        for segment in 0..NUM_SEGMENTS {
            let rows = segment_rows(segment);
            all_rows.extend(rows.clone());
            let (dir, index) = build_label_list_segment(&rows).await;
            _dirs.push(dir);
            segments.push(index);
        }

        let (_dest_dir, dest_store) = test_util::index_store();
        let progress = Arc::new(RecordingProgress::default());
        let segments = segments.iter().map(Arc::as_ref).collect::<Vec<_>>();
        LabelListIndex::merge_segments(
            &segments,
            None,
            dest_store.as_ref(),
            &[const { None }; NUM_SEGMENTS],
            progress.as_ref(),
        )
        .await
        .unwrap();

        let merged = read_index_contents(dest_store.as_ref()).await;
        assert_eq!(
            merged,
            build_label_list_index(&all_rows).await,
            "merging {NUM_SEGMENTS} interleaved segments must equal a single build"
        );
        assert!(
            merged.labels.iter().any(|(key, _)| key.is_none()),
            "fixture must exercise null labels"
        );
        assert!(
            !merged.list_nulls.is_empty(),
            "fixture must exercise null lists"
        );

        let merge_counts = progress.counts("merge_label_list_segments");
        let declared_total = progress.declared_total("merge_label_list_segments");
        let merged_keys = merged.labels.len() as u64;
        // The shared label makes entries outnumber output rows. This is what an
        // emitted-key denominator cannot express, and reverting to one fails here
        // rather than silently under-reporting.
        assert!(
            declared_total > merged_keys,
            "fixture must have segments sharing labels so entries ({declared_total}) \
             exceed emitted keys ({merged_keys})"
        );
        // Pins "reports as it goes", which the monotonicity check below cannot:
        // a throttle that collapsed to a single terminal report would satisfy
        // both that and the declared-total check while leaving a long merge
        // indistinguishable from a hung one.
        assert!(
            merge_counts.len() > 1,
            "the merge must report incrementally, got {} report(s)",
            merge_counts.len()
        );
        assert!(
            merge_counts.windows(2).all(|pair| pair[0] <= pair[1]),
            "reported progress must never go backwards: {merge_counts:?}"
        );
        assert_eq!(
            merge_counts.last().copied(),
            Some(declared_total),
            "the merge must finish on exactly the total it declared"
        );
    }

    /// Records what a build reported, so progress can be asserted on.
    #[derive(Debug, Default)]
    struct RecordingProgress {
        /// `(stage, completed)` for every progress call, in order.
        calls: std::sync::Mutex<Vec<(String, u64)>>,
        /// `(stage, total)` for every stage start.
        totals: std::sync::Mutex<Vec<(String, Option<u64>)>>,
    }

    impl RecordingProgress {
        fn counts(&self, stage: &str) -> Vec<u64> {
            self.calls
                .lock()
                .unwrap()
                .iter()
                .filter(|(reported, _)| reported == stage)
                .map(|(_, completed)| *completed)
                .collect()
        }

        fn declared_total(&self, stage: &str) -> u64 {
            self.totals
                .lock()
                .unwrap()
                .iter()
                .find(|(reported, _)| reported == stage)
                .unwrap_or_else(|| panic!("stage {stage} was never started"))
                .1
                .unwrap_or_else(|| panic!("stage {stage} declared no total"))
        }
    }

    #[async_trait]
    impl crate::progress::IndexBuildProgress for RecordingProgress {
        async fn stage_start(&self, stage: &str, total: Option<u64>, _: &str) -> Result<()> {
            self.totals.lock().unwrap().push((stage.to_string(), total));
            Ok(())
        }
        async fn stage_progress(&self, stage: &str, completed: u64) -> Result<()> {
            self.calls
                .lock()
                .unwrap()
                .push((stage.to_string(), completed));
            Ok(())
        }
        async fn stage_complete(&self, _: &str) -> Result<()> {
            Ok(())
        }
    }

    /// Segment merge prunes rows from retired fragments. This is existing
    /// behaviour and the streaming merge must not quietly drop it.
    ///
    /// A key whose rows are all retired emits nothing but still consumed its
    /// source entries. Progress has to count it, or a merge that drops a
    /// segment's exclusive labels ends below the total it declared -- the
    /// stalled bar this reporting exists to remove.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_segment_merge_applies_old_data_filter() {
        const FRAGMENT_1: u64 = 1 << 32;
        const RETIRED_ONLY: &str = "retired-only-";

        let kept = sample_label_list_rows(150, 0);
        let retired: Vec<SampleRow> = sample_label_list_rows(150, FRAGMENT_1)
            .into_iter()
            .enumerate()
            .map(|(i, (addr, labels))| {
                // A label the kept segment does not have, so the filter empties
                // that key outright rather than merely trimming it. Rows with a
                // null list keep it, so retired `list_nulls` are pruned too.
                let labels = labels.map(|mut labels| {
                    labels.push(Some(format!("{RETIRED_ONLY}{i:04}")));
                    labels
                });
                (addr, labels)
            })
            .collect();

        let expected = build_label_list_index(&kept).await;

        let (_kept_dir, kept_index) = build_label_list_segment(&kept).await;
        let (_retired_dir, retired_index) = build_label_list_segment(&retired).await;
        let (_dest_dir, dest_store) = test_util::index_store();
        let progress = Arc::new(RecordingProgress::default());
        let segments = [kept_index.as_ref(), retired_index.as_ref()];
        let filter = OldIndexDataFilter::Fragments {
            to_keep: RoaringBitmap::from_iter([0u32]),
            to_remove: RoaringBitmap::from_iter([1u32]),
        };
        let Err(error) = LabelListIndex::merge_segments(
            &segments,
            None,
            dest_store.as_ref(),
            &[None],
            &NoopIndexBuildProgress,
        )
        .await
        else {
            panic!("a missing segment filter must be rejected");
        };
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("segments=2, filters=1"));

        LabelListIndex::merge_segments(
            &segments,
            None,
            dest_store.as_ref(),
            &[None, Some(filter)],
            progress.as_ref(),
        )
        .await
        .unwrap();

        assert!(
            retired.iter().any(|(_, labels)| labels
                .as_ref()
                .is_some_and(|l| l.iter().flatten().any(|k| k.starts_with(RETIRED_ONLY)))),
            "the retired segment must own labels the kept one lacks, or the filter \
             only trims keys instead of emptying them outright"
        );

        let merged = read_index_contents(dest_store.as_ref()).await;
        assert_eq!(
            expected, merged,
            "rows from the retired fragment must not survive the merge"
        );

        let declared_total = progress.declared_total("merge_label_list_segments");
        assert_eq!(
            progress.counts("merge_label_list_segments").last().copied(),
            Some(declared_total),
            "entries consumed by keys the filter emptied must still be reported"
        );
    }

    #[rstest]
    #[case::stable_row_ids(true)]
    #[case::row_addresses(false)]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_update_applies_old_data_filter(#[case] stable_row_ids: bool) {
        const KEPT: u64 = 1 << 32;
        let initial = vec![
            (
                0,
                Some(vec![Some("old".into()), Some("shared".into()), None]),
            ),
            (1, None),
            (2, Some(vec![Some("old".into())])),
            (3, None),
            (KEPT, Some(vec![Some("kept".into())])),
            (KEPT + 1, None),
        ];
        let updated_start = if stable_row_ids { 0 } else { 2 << 32 };
        let replacements = vec![
            (
                updated_start,
                Some(vec![Some("new".into()), Some("shared".into())]),
            ),
            (updated_start + 1, Some(vec![Some("new".into())])),
            (updated_start + 2, None),
            (updated_start + 3, Some(vec![])),
        ];
        let filter = if stable_row_ids {
            OldIndexDataFilter::RowIds([KEPT, KEPT + 1].into_iter().collect())
        } else {
            OldIndexDataFilter::Fragments {
                to_keep: RoaringBitmap::from_iter([1]),
                to_remove: RoaringBitmap::from_iter([0]),
            }
        };
        let (_src_dir, index) = build_label_list_segment(&initial).await;
        let (_dest_dir, dest_store) = test_util::index_store();
        index
            .update(
                sample_rows_to_stream(&replacements),
                dest_store.as_ref(),
                Some(filter),
            )
            .await
            .unwrap();

        let mut actual = read_index_contents(dest_store.as_ref()).await;
        // Bitmap updates retain empty keys; compare the surviving memberships.
        actual.labels.retain(|(_, rows)| !rows.is_empty());
        let expected_rows = [initial[4..].to_vec(), replacements].concat();
        assert_eq!(build_label_list_index(&expected_rows).await, actual);
    }

    #[rstest]
    #[case::empty(None, None, "requires value as the first column")]
    #[case::non_list(Some(DataType::Utf8), Some(DataType::UInt64), "List or LargeList")]
    #[case::missing_row_addr(
        Some(DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)))),
        None,
        "requires a _rowaddr column"
    )]
    #[case::wrong_row_addr(
        Some(DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)))),
        Some(DataType::Int64),
        "requires _rowaddr to be UInt64, got Int64"
    )]
    #[tokio::test]
    async fn test_segment_merge_rejects_invalid_new_data_schema(
        #[case] value_type: Option<DataType>,
        #[case] row_addr_type: Option<DataType>,
        #[case] expected_error: &str,
    ) {
        let (_src_dir, index) =
            build_label_list_segment(&[(0, Some(vec![Some("label".to_string())]))]).await;
        let (_dest_dir, dest_store) = test_util::index_store();
        let fields = value_type
            .map(|data_type| Field::new(VALUE_COLUMN_NAME, data_type, true))
            .into_iter()
            .chain(row_addr_type.map(|data_type| Field::new(ROW_ADDR, data_type, false)))
            .collect::<Vec<_>>();
        let new_data = Box::pin(RecordBatchStreamAdapter::new(
            Arc::new(Schema::new(fields)),
            futures::stream::empty(),
        ));

        let Err(error) = LabelListIndex::merge_segments(
            &[index.as_ref()],
            Some(new_data),
            dest_store.as_ref(),
            &[None],
            &NoopIndexBuildProgress,
        )
        .await
        else {
            panic!("an invalid stream schema must be rejected");
        };
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(expected_error), "{error}");
    }

    /// The spill and destination file schemas are declared from the existing
    /// index while the keys come from the new stream, so a disagreement must be
    /// rejected rather than written as a file whose schema lies about its keys.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_update_rejects_a_mismatched_value_type() {
        let (_src_dir, index) = build_label_list_segment(&sample_label_list_rows(64, 0)).await;
        let (_dest_dir, dest_store) = test_util::index_store();

        // The index above is List<Utf8>; feed the update List<LargeUtf8>.
        let mut list_builder =
            arrow_array::builder::ListBuilder::new(arrow_array::builder::LargeStringBuilder::new());
        list_builder.values().append_value("a");
        list_builder.append(true);
        let labels = list_builder.finish();
        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, labels.data_type().clone(), true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(labels),
                Arc::new(UInt64Array::from(vec![1u64 << 32])),
            ],
        )
        .unwrap();
        let new_data: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(vec![Ok(batch)]),
        ));

        let Err(error) = index.update(new_data, dest_store.as_ref(), None).await else {
            panic!("a value-type mismatch must be rejected");
        };
        let message = error.to_string();
        assert!(
            message.contains("value type Utf8") && message.contains("items are LargeUtf8"),
            "the error must name both value types, got: {message}"
        );
    }

    /// Every LabelList index written before spill-based builds landed has its
    /// keys in arbitrary order on disk, because the old writer iterated a HashMap.
    /// Nothing added here may assume sorted files: reading, updating and
    /// merging such an index must all still be correct.
    ///
    /// This is also the primary update-equals-rebuild coverage. A separate test
    /// over a current-format index would assert the same equality through the
    /// same merge-join over strictly easier input, since `index_map` is sorted
    /// regardless of file order.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_reads_updates_and_merges_an_unsorted_legacy_index() {
        const FRAGMENT_1: u64 = 1 << 32;

        /// Write the same index the old HashMap-consuming writer would have:
        /// identical contents, keys in an order that is not sorted.
        async fn write_unsorted_index(rows: &[SampleRow], store: &dyn IndexStore) {
            let sorted = build_label_list_index(rows).await;
            let mut writer = new_bitmap_batch_writer(store, BITMAP_LOOKUP_NAME, &DataType::Utf8)
                .await
                .unwrap();
            writer
                .add_global_buffer(
                    LABEL_LIST_NULLS_METADATA_KEY.to_string(),
                    serialize_list_nulls(&RowAddrTreeMap::from_iter(
                        sorted.list_nulls.iter().copied(),
                    ))
                    .unwrap(),
                )
                .await
                .unwrap();
            // Reverse order is sorted-ness's clearest counterexample.
            for (key, addrs) in sorted.labels.iter().rev() {
                writer
                    .emit(
                        ScalarValue::Utf8(key.clone()),
                        &RowAddrTreeMap::from_iter(addrs.iter().copied()),
                    )
                    .await
                    .unwrap();
            }
            writer.finish().await.unwrap();
        }

        let initial = sample_label_list_rows(200, 0);
        let expected_initial = build_label_list_index(&initial).await;

        let (_legacy_dir, legacy_store) = test_util::index_store();
        write_unsorted_index(&initial, legacy_store.as_ref()).await;

        // Reading: the loaded index must match one built by the current path.
        assert_eq!(
            expected_initial,
            read_index_contents(legacy_store.as_ref()).await,
            "an unsorted file must carry the same contents"
        );
        let legacy = LabelListIndex::load(
            legacy_store.clone(),
            None,
            &LanceCache::no_cache(),
            LABEL_LIST_INDEX_VERSION,
        )
        .await
        .unwrap();

        // Updating: streaming the unsorted index in as a merge input must still
        // produce the same index as a full rebuild.
        let additional = sample_label_list_rows(100, FRAGMENT_1);
        let mut all = initial.clone();
        all.extend(additional.clone());
        let (_updated_dir, updated_store) = test_util::index_store();
        legacy
            .update(
                sample_rows_to_stream(&additional),
                updated_store.as_ref(),
                None,
            )
            .await
            .unwrap();
        assert_eq!(
            build_label_list_index(&all).await,
            read_index_contents(updated_store.as_ref()).await,
            "update over an unsorted index diverged from a full rebuild"
        );

        // Merging: an unsorted segment must merge correctly with a sorted one.
        let (_other_dir, other_index) = build_label_list_segment(&additional).await;
        let (_merged_dir, merged_store) = test_util::index_store();
        LabelListIndex::merge_segments(
            &[legacy.as_ref(), other_index.as_ref()],
            None,
            merged_store.as_ref(),
            &[None, None],
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        assert_eq!(
            build_label_list_index(&all).await,
            read_index_contents(merged_store.as_ref()).await,
            "merging an unsorted segment diverged from a full build"
        );
    }

    #[rstest]
    #[case::list(ListBuilder::new(StringBuilder::new()))]
    #[case::large_list(LargeListBuilder::new(StringBuilder::new()))]
    #[tokio::test]
    async fn test_label_list_ignores_children_of_null_lists<O: OffsetSizeTrait>(
        #[case] mut lists: GenericListBuilder<O, StringBuilder>,
        #[values(false, true)] merge_new_rows: bool,
    ) {
        lists.values().append_value("outside slice");
        lists.append(true);
        lists.values().append_value("hidden");
        lists.append(false);
        lists.append(true);
        lists.values().append_null();
        lists.values().append_value("visible");
        lists.append(true);

        let lists = lists.finish().slice(1, 3);
        let batch = RecordBatch::try_from_iter([
            (VALUE_COLUMN_NAME, Arc::new(lists) as ArrayRef),
            (ROW_ADDR, Arc::new(UInt64Array::from(vec![10, 11, 12]))),
        ])
        .unwrap();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch)]),
        ));
        let (_dir, store) = test_util::index_store();
        let mut expected = IndexContents {
            labels: vec![(None, vec![12]), (Some("visible".into()), vec![12])],
            list_nulls: vec![10],
        };
        if merge_new_rows {
            let old_addr = u64::from(RowAddress::new_from_parts(1, 0));
            let (_source_dir, source) =
                build_label_list_segment(&[(old_addr, Some(vec![Some("old".into())]))]).await;
            LabelListIndex::merge_segments(
                &[source.as_ref()],
                Some(stream),
                store.as_ref(),
                &[None],
                &NoopIndexBuildProgress,
            )
            .await
            .unwrap();
            expected.labels.push((Some("old".into()), vec![old_addr]));
            expected.labels.sort();
        } else {
            train_label_list_index(stream, store.as_ref(), &NoopIndexBuildProgress)
                .await
                .unwrap();
        }
        assert_eq!(read_index_contents(store.as_ref()).await, expected);
    }

    #[rstest]
    #[case::list(ListBuilder::new(StringBuilder::new()))]
    #[case::large_list(LargeListBuilder::new(StringBuilder::new()))]
    #[tokio::test]
    async fn test_unnest_splits_wide_labels_before_copying<O: OffsetSizeTrait>(
        #[case] mut lists: GenericListBuilder<O, StringBuilder>,
    ) {
        const MAX_ROWS: usize = 64;
        const MAX_BYTES: usize = 2_000;
        const FIRST: u64 = 11;
        const LAST: u64 = (1 << 32) + 7;
        let wide_label = "x".repeat(512);

        lists.values().append_value("outside the slice");
        lists.append(true);
        for _ in 0..10 {
            lists.values().append_value(&wide_label);
        }
        lists.append(true);
        lists.values().append_value("masked");
        lists.append(false);
        lists.values().append_null();
        lists.values().append_value("tail");
        lists.append(true);
        let input = lists.finish().slice(1, 3);
        lists.append(false);
        lists.append(true);
        let tail = lists.finish();

        let batch = RecordBatch::try_from_iter([
            (VALUE_COLUMN_NAME, Arc::new(input) as ArrayRef),
            (ROW_ADDR, Arc::new(UInt64Array::from(vec![FIRST, 25, LAST]))),
        ])
        .unwrap();
        let tail = RecordBatch::try_new(
            batch.schema(),
            vec![
                Arc::new(tail),
                Arc::new(UInt64Array::from(vec![LAST + 2, LAST + 3])),
            ],
        )
        .unwrap();
        let input = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch), Ok(tail)]),
        ));
        let list_nulls = Arc::new(Mutex::new(RowAddrTreeMap::new()));
        let mut batches =
            unnest_labels(input, list_nulls.clone(), MAX_ROWS, MAX_BYTES, None).unwrap();
        let mut pairs = Vec::new();
        while let Some(batch) = batches.try_next().await.unwrap() {
            if pairs.is_empty() {
                assert_eq!(batch.num_rows(), 3);
            }
            let bytes: usize = batch
                .columns()
                .iter()
                .map(|col| col.get_buffer_memory_size())
                .sum();
            assert!(bytes <= MAX_BYTES);
            let values = batch[VALUE_COLUMN_NAME].as_string::<i32>();
            let addresses = batch[ROW_ADDR].as_primitive::<UInt64Type>();
            pairs.extend(
                values
                    .iter()
                    .zip(addresses.values())
                    .map(|(value, address)| (value.map(str::to_owned), *address)),
            );
        }
        let mut expected = vec![(Some(wide_label), FIRST); 10];
        expected.extend([(None, LAST), (Some("tail".to_string()), LAST)]);
        assert_eq!(pairs, expected);
        assert_eq!(
            *list_nulls.lock().unwrap(),
            [25, LAST + 2].into_iter().collect::<RowAddrTreeMap>()
        );
    }

    #[tokio::test]
    async fn test_unnest_alternating_masked_null_gaps_bound_identifier_capacity() {
        const PAIRS: usize = 64;
        const MAX_ROWS: usize = 8_192;
        const MAX_BYTES: usize = 1 << 20;

        let mut lists = ListBuilder::new(StringBuilder::new());
        let mut row_ids = Vec::with_capacity(PAIRS * 2);
        let mut expected_pairs = Vec::with_capacity(PAIRS);
        let mut expected_nulls = RowAddrTreeMap::new();
        for i in 0..PAIRS {
            let valid_row = (i * 2) as u64;
            let null_row = (i * 2 + 1) as u64;
            let label = format!("k{i}");
            lists.values().append_value(&label);
            lists.append(true);
            row_ids.push(valid_row);
            expected_pairs.push((Some(label), valid_row));

            // Null list with one physical masked child slot.
            lists.values().append_value("masked");
            lists.append(false);
            row_ids.push(null_row);
            expected_nulls.insert(null_row);
        }

        let batch = RecordBatch::try_from_iter([
            (VALUE_COLUMN_NAME, Arc::new(lists.finish()) as ArrayRef),
            (ROW_ADDR, Arc::new(UInt64Array::from(row_ids))),
        ])
        .unwrap();
        let input = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch)]),
        ));
        let list_nulls = Arc::new(Mutex::new(RowAddrTreeMap::new()));
        let mut batches =
            unnest_labels(input, list_nulls.clone(), MAX_ROWS, MAX_BYTES, None).unwrap();
        let mut actual_pairs = Vec::new();
        while let Some(out) = batches.try_next().await.unwrap() {
            assert_eq!(out.num_rows(), 1);
            // Must reserve for the 1-element visible run, not the 8,192-row cap (64 KiB).
            let id_bytes = out[ROW_ADDR].get_buffer_memory_size();
            assert!(
                id_bytes <= 64,
                "identifier buffer amplified across null gap: {id_bytes} bytes for 1 row"
            );
            let values = out[VALUE_COLUMN_NAME].as_string::<i32>();
            let addresses = out[ROW_ADDR].as_primitive::<UInt64Type>();
            actual_pairs.push((values.value(0).to_string().into(), addresses.value(0)));
        }
        assert_eq!(actual_pairs, expected_pairs);
        assert_eq!(*list_nulls.lock().unwrap(), expected_nulls);
    }

    #[tokio::test]
    async fn test_oversized_singleton_errors_before_copy_and_fits_pool_zero_copy() {
        // Case 1: Single label larger than the sort pool fails fast with ResourcesExhausted.
        let mut lists = ListBuilder::new(StringBuilder::new());
        lists.values().append_value("x".repeat(2_048));
        lists.append(true);
        let batch = RecordBatch::try_from_iter([
            (VALUE_COLUMN_NAME, Arc::new(lists.finish()) as ArrayRef),
            (ROW_ADDR, Arc::new(UInt64Array::from(vec![7_u64]))),
        ])
        .unwrap();
        let input = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch.clone())]),
        ));
        let list_nulls = Arc::new(Mutex::new(RowAddrTreeMap::new()));
        let mut batches = unnest_labels(input, list_nulls, 64, 256, Some(1_024)).unwrap();
        let err = batches.try_next().await.unwrap_err();
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "expected ResourcesExhausted, got {err:?}"
        );

        // Also verify full train_label_list_index_with_plan surfaces a controlled error.
        let (_dir, store) = test_util::index_store();
        let train_input = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch)]),
        ));
        let train_err = train_label_list_index_with_plan(
            train_input,
            store.as_ref(),
            Some(1_024),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap_err();
        assert!(
            train_err.to_string().contains("exceeding sort memory pool"),
            "unexpected training error: {train_err}"
        );

        // Case 2: Singleton > max_bytes but <= pool with parent <= pool reuses the slice zero-copy.
        let mut lists = ListBuilder::with_capacity(StringBuilder::with_capacity(1, 512), 1);
        lists.values().append_value("y".repeat(512));
        lists.append(true);
        let list_array = lists.finish();
        assert!(list_array.values().get_array_memory_size() <= 1_024);
        let orig_ptr = list_array.values().as_string::<i32>().value_data().as_ptr();
        let batch = RecordBatch::try_from_iter([
            (VALUE_COLUMN_NAME, Arc::new(list_array) as ArrayRef),
            (ROW_ADDR, Arc::new(UInt64Array::from(vec![9_u64]))),
        ])
        .unwrap();
        let input = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch)]),
        ));
        let list_nulls = Arc::new(Mutex::new(RowAddrTreeMap::new()));
        let mut batches = unnest_labels(input, list_nulls, 64, 256, Some(1_024)).unwrap();
        let out = batches.try_next().await.unwrap().unwrap();
        assert_eq!(out.num_rows(), 1);
        assert_eq!(
            out[VALUE_COLUMN_NAME]
                .as_string::<i32>()
                .value_data()
                .as_ptr(),
            orig_ptr,
            "oversized singleton within pool should avoid doubling buffer"
        );
        assert!(batches.try_next().await.unwrap().is_none());

        // Case 3: Singleton > max_bytes and <= pool, but parent buffer > pool:
        // must fail fast with ResourcesExhausted instead of copying while parent is live.
        let mut lists = ListBuilder::with_capacity(StringBuilder::with_capacity(3, 1_536), 3);
        for _ in 0..3 {
            lists.values().append_value("z".repeat(512));
            lists.append(true);
        }
        let list_array = lists.finish();
        assert!(list_array.values().get_array_memory_size() > 1_024);
        let batch = RecordBatch::try_from_iter([
            (VALUE_COLUMN_NAME, Arc::new(list_array) as ArrayRef),
            (ROW_ADDR, Arc::new(UInt64Array::from(vec![1_u64, 2, 3]))),
        ])
        .unwrap();
        let input = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch)]),
        ));
        let list_nulls = Arc::new(Mutex::new(RowAddrTreeMap::new()));
        let mut batches = unnest_labels(input, list_nulls, 64, 256, Some(1_024)).unwrap();
        let err = batches.try_next().await.unwrap_err();
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "expected ResourcesExhausted when oversized singleton cannot detach zero-copy, got {err:?}"
        );
    }

    #[tokio::test]
    async fn test_unnest_compacts_short_byte_view_slices_from_large_buffers() {
        const TOTAL_ITEMS: usize = 256;
        let large_padding = "p".repeat(512);

        // Utf8View: short visible slice backed by a >128 KiB buffer.
        let mut str_items: Vec<String> = (0..TOTAL_ITEMS)
            .map(|i| format!("{i:04}_{large_padding}"))
            .collect();
        str_items[10] = "visible_label_alpha_01".to_string();
        str_items[11] = "visible_label_beta_02".to_string();
        let full_str_views = arrow_array::StringViewArray::from_iter_values(&str_items);
        let sliced_str_views: ArrayRef = Arc::new(full_str_views.slice(10, 2));
        assert!(sliced_str_views.get_array_memory_size() > 64 * 1024);

        let str_list = arrow_array::ListArray::try_new(
            Arc::new(Field::new("item", DataType::Utf8View, true)),
            arrow::buffer::OffsetBuffer::from_lengths([2]),
            sliced_str_views,
            None,
        )
        .unwrap();
        let batch = RecordBatch::try_from_iter([
            (VALUE_COLUMN_NAME, Arc::new(str_list) as ArrayRef),
            (ROW_ADDR, Arc::new(UInt64Array::from(vec![42_u64]))),
        ])
        .unwrap();
        let input = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch)]),
        ));
        let list_nulls = Arc::new(Mutex::new(RowAddrTreeMap::new()));
        // Even with a large max_bytes ceiling, unreferenced view buffer bytes must be compacted.
        let mut batches = unnest_labels(input, list_nulls, 64, 256 * 1024, None).unwrap();
        let out = batches.try_next().await.unwrap().unwrap();
        assert_eq!(out.num_rows(), 2);
        assert!(
            out[VALUE_COLUMN_NAME].get_array_memory_size() < 2_048,
            "Utf8View slice retained oversized backing buffer: {} bytes",
            out[VALUE_COLUMN_NAME].get_array_memory_size()
        );
        let vals = out[VALUE_COLUMN_NAME].as_string_view();
        assert_eq!(vals.value(0), "visible_label_alpha_01");
        assert_eq!(vals.value(1), "visible_label_beta_02");
        assert!(batches.try_next().await.unwrap().is_none());

        // BinaryView: short visible slice backed by a >128 KiB buffer.
        let bin_items: Vec<Vec<u8>> = str_items.iter().map(|s| s.as_bytes().to_vec()).collect();
        let full_bin_views =
            arrow_array::BinaryViewArray::from_iter_values(bin_items.iter().map(|v| v.as_slice()));
        let sliced_bin_views: ArrayRef = Arc::new(full_bin_views.slice(10, 2));
        assert!(sliced_bin_views.get_array_memory_size() > 64 * 1024);

        let bin_list = arrow_array::ListArray::try_new(
            Arc::new(Field::new("item", DataType::BinaryView, true)),
            arrow::buffer::OffsetBuffer::from_lengths([2]),
            sliced_bin_views,
            None,
        )
        .unwrap();
        let batch = RecordBatch::try_from_iter([
            (VALUE_COLUMN_NAME, Arc::new(bin_list) as ArrayRef),
            (ROW_ADDR, Arc::new(UInt64Array::from(vec![99_u64]))),
        ])
        .unwrap();
        let input = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch)]),
        ));
        let list_nulls = Arc::new(Mutex::new(RowAddrTreeMap::new()));
        let mut batches = unnest_labels(input, list_nulls, 64, 256 * 1024, None).unwrap();
        let out = batches.try_next().await.unwrap().unwrap();
        assert_eq!(out.num_rows(), 2);
        assert!(
            out[VALUE_COLUMN_NAME].get_array_memory_size() < 2_048,
            "BinaryView slice retained oversized backing buffer: {} bytes",
            out[VALUE_COLUMN_NAME].get_array_memory_size()
        );
        let vals = out[VALUE_COLUMN_NAME].as_binary_view();
        assert_eq!(vals.value(0), b"visible_label_alpha_01");
        assert_eq!(vals.value(1), b"visible_label_beta_02");
        assert!(batches.try_next().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_bounded_writer_merges_new_postings_and_list_nulls() {
        let (_source_dir, source) = build_label_list_segment(&[
            (0, Some(vec![Some("a".into()), Some("c".into())])),
            (1, None),
        ])
        .await;
        let new_rows = [
            (4, Some(vec![Some("a".into()), Some("b".into()), None])),
            (5, None),
        ];
        let new_nulls = Arc::new(Mutex::new(RowAddrTreeMap::new()));
        let (sorted, _) = sort_labels_by_value(
            sample_rows_to_stream(&new_rows),
            new_nulls.clone(),
            None,
            None,
        )
        .unwrap();
        let (_dest_dir, dest) = test_util::index_store();
        // A 64-byte staging target forces consecutive keys into separate batches.
        write_label_list_index(
            dest.as_ref(),
            &DataType::Utf8,
            sorted,
            vec![OldSegment {
                index: &source.values_index,
                filter: None,
            }],
            Some(4096),
            ListNullsCoverage::Exact,
            || source.list_nulls.as_ref().clone() | &*new_nulls.lock().unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(
            read_index_contents(dest.as_ref()).await,
            IndexContents {
                labels: vec![
                    (None, vec![4]),
                    (Some("a".into()), vec![0, 4]),
                    (Some("b".into()), vec![4]),
                    (Some("c".into()), vec![0]),
                ],
                list_nulls: vec![1, 5],
            }
        );
    }

    /// A null element has a posting, a null list is recorded in the list-null
    /// bitmap, and an empty list contributes to neither.
    #[rstest]
    #[case::build("build")]
    #[case::update("update")]
    #[case::merge("merge")]
    #[case::remap("remap")]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_null_element_null_list_and_empty_list_stay_distinct(#[case] path: &str) {
        let rows: Vec<SampleRow> = vec![
            (0, Some(vec![Some("b".to_string()), Some("a".to_string())])),
            (1, None),                                    // null list
            (2, Some(vec![])),                            // empty list
            (3, Some(vec![Some("a".to_string()), None])), // null element
        ];

        // `LabelListIndex::merge_segments` assumes that its segments cover
        // disjoint fragments, and every other merge test in this file honors
        // that by giving each segment its own fragment rather than by relying
        // on addresses 0-3 happening not to collide. Follow the same
        // convention here: the merge case's second segment (rows 2 and 3)
        // moves to fragment 1, taking the null-element row's expected address
        // with it. Every other path keeps the original addresses.
        const FRAGMENT_1: u64 = 1 << 32;
        let null_element_addr = if path == "merge" { FRAGMENT_1 + 1 } else { 3 };

        let expected_labels = vec![
            (None, vec![null_element_addr]), // the null element
            (Some("a".to_string()), vec![0, null_element_addr]),
            (Some("b".to_string()), vec![0]),
        ];

        let actual = match path {
            "build" => build_label_list_index(&rows).await,
            "update" => {
                // Split so both halves carry one of the null shapes.
                let (first, second) = rows.split_at(2);
                let (_src_dir, index) = build_label_list_segment(first).await;
                let (_dest_dir, dest_store) = test_util::index_store();
                index
                    .update(sample_rows_to_stream(second), dest_store.as_ref(), None)
                    .await
                    .unwrap();
                read_index_contents(dest_store.as_ref()).await
            }
            "merge" => {
                let (first, second) = rows.split_at(2);
                let second: Vec<SampleRow> = second
                    .iter()
                    .map(|(addr, labels)| (*addr - 2 + FRAGMENT_1, labels.clone()))
                    .collect();
                let (_a_dir, a) = build_label_list_segment(first).await;
                let (_b_dir, b) = build_label_list_segment(&second).await;
                let (_dest_dir, dest_store) = test_util::index_store();
                LabelListIndex::merge_segments(
                    &[a.as_ref(), b.as_ref()],
                    None,
                    dest_store.as_ref(),
                    &[None, None],
                    &NoopIndexBuildProgress,
                )
                .await
                .unwrap();
                read_index_contents(dest_store.as_ref()).await
            }
            "remap" => {
                let (_src_dir, src_store) = test_util::index_store();
                train_label_list_index(
                    sample_rows_to_stream(&rows),
                    src_store.as_ref(),
                    &NoopIndexBuildProgress,
                )
                .await
                .unwrap();
                let index = LabelListIndex::load(
                    src_store,
                    None,
                    &LanceCache::no_cache(),
                    LABEL_LIST_INDEX_VERSION,
                )
                .await
                .unwrap();
                // Identity mapping: the addresses must survive untouched.
                let (_dest_dir, dest_store) = test_util::index_store();
                let mapping =
                    RowAddrRemap::direct((0..4u64).map(|addr| (addr, Some(addr))).collect());
                index.remap(&mapping, dest_store.as_ref()).await.unwrap();
                read_index_contents(dest_store.as_ref()).await
            }
            other => panic!("unknown path {other}"),
        };

        assert_eq!(
            actual.labels, expected_labels,
            "the null element belongs to the null key, and nothing else does"
        );
        assert_eq!(
            actual.list_nulls,
            vec![1],
            "only the null list belongs to list_nulls -- not the empty list, \
             and not the row with a null element"
        );
    }

    /// Null labels on both sides of a split point keep their rows. The fixture is
    /// sized from the session's batch size, so it crosses a split point whatever
    /// that size is.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_null_labels_keep_their_rows_across_a_split_point() {
        const FRAGMENT_1: u64 = 1 << 32;
        let chunk_rows = new_session_config(&LanceExecutionOptions {
            use_spilling: true,
            ..Default::default()
        })
        .batch_size();
        // Row 0 unnests to rows 0..chunk_rows, so its trailing null ends the first
        // piece and the next row's leading null starts the second.
        let mut first_labels = vec![Some("a".to_string()); chunk_rows - 1];
        first_labels.push(None);
        let rows: Vec<SampleRow> = vec![
            (0, Some(first_labels)),
            (1, None),
            (FRAGMENT_1, Some(vec![None, Some("b".to_string())])),
        ];

        let contents = build_label_list_index(&rows).await;

        assert_eq!(
            contents.labels,
            vec![
                (None, vec![0, FRAGMENT_1]),
                (Some("a".to_string()), vec![0]),
                (Some("b".to_string()), vec![FRAGMENT_1]),
            ]
        );
        assert_eq!(contents.list_nulls, vec![1]);
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_label_list_is_null_search_exact_and_track_nulls() {
        let rows: Vec<SampleRow> = vec![
            (0, None),                                    // NULL list
            (1, Some(vec![])),                            // empty list []
            (2, Some(vec![None])),                        // [NULL]
            (3, Some(vec![None, Some("a".to_string())])), // [NULL, 'a']
            (4, Some(vec![Some("a".to_string()), Some("b".to_string())])),
            (5, None), // NULL list
        ];
        let (_dir, index) = build_label_list_segment(&rows).await;

        for track_nulls in [false, true] {
            let metrics = LocalMetricsCollector::default();
            let SearchResult::Exact(result) = index
                .search_with_options(
                    &LabelListQuery::IsNull,
                    SearchOptions::default().with_track_nulls(track_nulls),
                    &metrics,
                )
                .await
                .unwrap()
            else {
                panic!("LabelListQuery::IsNull must return Exact");
            };
            assert_eq!(row_addrs(&result.true_rows()), vec![0, 5]);
            assert!(
                result.null_rows().is_empty(),
                "IS NULL must never report SQL NULL rows (track_nulls={track_nulls})"
            );
            assert_eq!(
                metrics
                    .comparisons
                    .load(std::sync::atomic::Ordering::Relaxed),
                1
            );
        }

        // Unrelated query type returns InvalidInput rather than panicking.
        let err = index
            .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_label_list_v0_rejects_is_null_and_remap_preserves_v0() {
        use crate::scalar::bitmap::BitmapIndexPlugin;
        use arrow_array::{StringArray, UInt64Array};
        use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
        use lance_core::ROW_ADDR;

        // Case A: legacy bitmap-only store with NO `lance:label_list_nulls` metadata key.
        let (_dir_a, store_a) = test_util::index_store();
        let bitmap_schema = Arc::new(arrow_schema::Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let bitmap_batch = RecordBatch::try_new(
            bitmap_schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![Some("a")])),
                Arc::new(UInt64Array::from(vec![0u64])),
            ],
        )
        .unwrap();
        let bitmap_stream = Box::pin(RecordBatchStreamAdapter::new(
            bitmap_schema,
            futures::stream::iter(vec![Ok(bitmap_batch)]),
        ));
        BitmapIndexPlugin::train_bitmap_index(bitmap_stream, store_a.as_ref())
            .await
            .unwrap();

        let legacy_no_meta = LabelListIndexPlugin
            .load_index(
                store_a.clone(),
                &prost_types::Any::default(),
                0,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        let err = legacy_no_meta
            .search(&LabelListQuery::IsNull, &NoOpMetricsCollector)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");
        let SearchResult::AtLeast(found) = legacy_no_meta
            .search(
                &LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some("a".into()))]),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected AtLeast for track_nulls=true on v0 segment");
        };
        assert_eq!(row_addrs(&found.true_rows()), vec![0]);
        let SearchResult::Exact(found_pos) = legacy_no_meta
            .search_with_options(
                &LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some("a".into()))]),
                SearchOptions::default().with_track_nulls(false),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected Exact for track_nulls=false on v0 segment");
        };
        assert_eq!(row_addrs(&found_pos.true_rows()), vec![0]);

        // Case B: legacy v0 store carrying a synthetic empty `lance:label_list_nulls`
        // buffer (as written by older Lance compaction remaps). Because index_version == 0,
        // `has_exact_list_nulls` MUST remain false.
        let (_dir_b, store_b) = test_util::index_store();
        train_label_list_index(
            sample_rows_to_stream(&[(0, Some(vec![Some("a".to_string())]))]),
            store_b.as_ref(),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        let legacy_synthetic = LabelListIndexPlugin
            .load_index(
                store_b.clone(),
                &prost_types::Any::default(),
                0,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        let err = legacy_synthetic
            .search(&LabelListQuery::IsNull, &NoOpMetricsCollector)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");

        // Remapping a `!has_exact_list_nulls` segment must omit the nulls global buffer
        // AND return index_version == 0 so deferred `remap_column_index` stays at v0.
        let (_dest_dir, dest_store) = test_util::index_store();
        let mapping = RowAddrRemap::direct([(0u64, Some(10u64))].into());
        let created = legacy_synthetic
            .remap(&mapping, dest_store.as_ref())
            .await
            .unwrap();
        assert_eq!(created.index_version, 0);
        let reader = dest_store
            .open_index_file(BITMAP_LOOKUP_NAME)
            .await
            .unwrap();
        assert!(
            !reader
                .schema()
                .metadata
                .contains_key(LABEL_LIST_NULLS_METADATA_KEY),
            "remapping a legacy v0 segment must not fabricate list-nulls metadata"
        );
    }

    #[tokio::test]
    async fn test_label_list_legacy_merge_and_update_preserve_unknown_nulls() {
        // Build a legacy v0 file without `lance:label_list_nulls` (simulating a pre-v1
        // segment that may have unrecorded NULL list rows).
        let (_v0_dir, v0_store) = test_util::index_store();
        let mut writer =
            new_bitmap_batch_writer(v0_store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
                .await
                .unwrap();
        writer
            .emit(
                ScalarValue::Utf8(Some("a".to_string())),
                &RowAddrTreeMap::from_iter([0u64]),
            )
            .await
            .unwrap();
        writer.finish().await.unwrap();

        let v0 = LabelListIndex::load(v0_store.clone(), None, &LanceCache::no_cache(), 0)
            .await
            .unwrap();
        assert_eq!(v0.nulls_coverage, ListNullsCoverage::UnknownLegacyV0);

        // 1) Direct `merge_segments` with `new_data = None` must preserve v0 and omit
        // `lance:label_list_nulls`.
        let (_m1_dir, m1_store) = test_util::index_store();
        let created_m1 = LabelListIndex::merge_segments(
            &[v0.as_ref()],
            None,
            m1_store.as_ref(),
            &[None],
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        assert_eq!(created_m1.index_version, 0);
        let reader_m1 = m1_store.open_index_file(BITMAP_LOOKUP_NAME).await.unwrap();
        assert!(
            !reader_m1
                .schema()
                .metadata
                .contains_key(LABEL_LIST_NULLS_METADATA_KEY),
            "merging a v0 segment must not fabricate list-nulls metadata"
        );
        let reopened_m1 = LabelListIndex::load(
            m1_store.clone(),
            None,
            &LanceCache::no_cache(),
            created_m1.index_version,
        )
        .await
        .unwrap();
        assert!(matches!(
            reopened_m1
                .search(&LabelListQuery::IsNull, &NoOpMetricsCollector)
                .await
                .unwrap_err(),
            Error::NotSupported { .. }
        ));
        let SearchResult::AtLeast(found_m1) = reopened_m1
            .search(
                &LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some("a".to_string()))]),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected AtLeast for track_nulls=true on v0 segment");
        };
        assert_eq!(row_addrs(&found_m1.true_rows()), vec![0]);
        let SearchResult::Exact(found_m1_pos) = reopened_m1
            .search_with_options(
                &LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some("a".to_string()))]),
                SearchOptions::default().with_track_nulls(false),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected Exact for track_nulls=false on v0 segment");
        };
        assert_eq!(row_addrs(&found_m1_pos.true_rows()), vec![0]);

        // 2) Direct `merge_segments` mixing v0 + v1 (both row-id domain) must NOT promote
        // the result to v1.
        let (_v1_dir, v1_store) = test_util::index_store();
        train_label_list_index(
            sample_rows_to_stream(&[(10, Some(vec![Some("b".to_string())])), (11, None)]),
            v1_store.as_ref(),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        let v1 = LabelListIndex::load(
            v1_store.clone(),
            None,
            &LanceCache::no_cache(),
            LABEL_LIST_ROW_ID_DOMAIN_VERSION,
        )
        .await
        .unwrap();
        assert_eq!(v1.nulls_coverage, ListNullsCoverage::Exact);
        let (_m2_dir, m2_store) = test_util::index_store();
        let created_m2 = LabelListIndex::merge_segments(
            &[v0.as_ref(), v1.as_ref()],
            None,
            m2_store.as_ref(),
            &[None, None],
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        assert_eq!(created_m2.index_version, 0);
        let reopened_m2 = LabelListIndex::load(
            m2_store.clone(),
            None,
            &LanceCache::no_cache(),
            created_m2.index_version,
        )
        .await
        .unwrap();
        assert!(matches!(
            reopened_m2
                .search(&LabelListQuery::IsNull, &NoOpMetricsCollector)
                .await
                .unwrap_err(),
            Error::NotSupported { .. }
        ));
        // Known NULL row 11 from the v1 source must still be preserved for
        // negated label queries (`track_nulls = true`), while returning `AtLeast`
        // (not `Exact`) because coverage is unverified.
        let SearchResult::AtLeast(found_m2) = reopened_m2
            .search_with_options(
                &LabelListQuery::HasAnyLabel(vec![
                    ScalarValue::Utf8(Some("a".to_string())),
                    ScalarValue::Utf8(Some("b".to_string())),
                ]),
                SearchOptions::default().with_track_nulls(true),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected AtLeast for track_nulls=true on v0 segment");
        };
        assert_eq!(row_addrs(&found_m2.true_rows()), vec![0, 10]);
        assert_eq!(row_addrs(found_m2.null_rows()), vec![11]);

        // 3) Direct `ScalarIndex::update` (i.e. `merge_segments` with `Some(new_data)`)
        // over v0 must preserve v0 for `IS NULL` while still recording newly added
        // NULL row 21 for negated label queries.
        let (_upd_dir, upd_store) = test_util::index_store();
        let created_upd = v0
            .update(
                sample_rows_to_stream(&[(20, Some(vec![Some("c".to_string())])), (21, None)]),
                upd_store.as_ref(),
                None,
            )
            .await
            .unwrap();
        assert_eq!(created_upd.index_version, 0);
        let reopened_upd = LabelListIndex::load(
            upd_store.clone(),
            None,
            &LanceCache::no_cache(),
            created_upd.index_version,
        )
        .await
        .unwrap();
        assert!(matches!(
            reopened_upd
                .search(&LabelListQuery::IsNull, &NoOpMetricsCollector)
                .await
                .unwrap_err(),
            Error::NotSupported { .. }
        ));
        let SearchResult::AtLeast(found_upd) = reopened_upd
            .search_with_options(
                &LabelListQuery::HasAnyLabel(vec![
                    ScalarValue::Utf8(Some("a".to_string())),
                    ScalarValue::Utf8(Some("c".to_string())),
                ]),
                SearchOptions::default().with_track_nulls(true),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected AtLeast for track_nulls=true on v0 segment");
        };
        assert_eq!(row_addrs(&found_upd.true_rows()), vec![0, 20]);
        assert_eq!(row_addrs(found_upd.null_rows()), vec![21]);

        // Remapping that updated v0 segment must stay at v0 while preserving the
        // remapped known NULL row for negated label queries.
        let (_remap_dir, remap_store) = test_util::index_store();
        let remap_map = RowAddrRemap::direct(
            [
                (0u64, Some(100u64)),
                (20u64, Some(120u64)),
                (21u64, Some(121u64)),
            ]
            .into(),
        );
        let created_remap = reopened_upd
            .remap(&remap_map, remap_store.as_ref())
            .await
            .unwrap();
        assert_eq!(created_remap.index_version, 0);
        let reopened_remap = LabelListIndex::load(
            remap_store.clone(),
            None,
            &LanceCache::no_cache(),
            created_remap.index_version,
        )
        .await
        .unwrap();
        assert!(matches!(
            reopened_remap
                .search(&LabelListQuery::IsNull, &NoOpMetricsCollector)
                .await
                .unwrap_err(),
            Error::NotSupported { .. }
        ));
        let SearchResult::AtLeast(found_remap) = reopened_remap
            .search_with_options(
                &LabelListQuery::HasAnyLabel(vec![
                    ScalarValue::Utf8(Some("a".to_string())),
                    ScalarValue::Utf8(Some("c".to_string())),
                ]),
                SearchOptions::default().with_track_nulls(true),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected AtLeast for track_nulls=true on v0 segment");
        };
        assert_eq!(row_addrs(&found_remap.true_rows()), vec![100, 120]);
        assert_eq!(row_addrs(found_remap.null_rows()), vec![121]);

        // 4) A row-address-domain (v2) segment missing null metadata must be rejected
        // rather than downgraded to v0 (which would flip its row domain).
        let stripped_v2 = LabelListIndex::load(
            v0_store.clone(),
            None,
            &LanceCache::no_cache(),
            LABEL_LIST_ROW_ADDR_DOMAIN_VERSION,
        )
        .await
        .unwrap();
        assert_eq!(
            stripped_v2.nulls_coverage,
            ListNullsCoverage::UnknownLegacyV0
        );
        assert!(stripped_v2.results_are_row_addresses());
        let (_err_dir, err_store) = test_util::index_store();
        let Err(err) = LabelListIndex::merge_segments(
            &[stripped_v2.as_ref()],
            None,
            err_store.as_ref(),
            &[None],
            &NoopIndexBuildProgress,
        )
        .await
        else {
            panic!("expected InvalidInput when merging row-address segment without list nulls");
        };
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    }

    #[tokio::test]
    async fn test_label_list_unverified_v1_rejects_is_null_and_preserves_unmarked_v1() {
        // Construct a file resembling a v1 segment written by an earlier Lance build
        // (or promoted from v0 by a v15.0.0 remap): carries `lance:label_list_nulls`
        // (here containing known NULL row 1), WITHOUT `lance:label_list_nulls_exact`.
        let (_dir, unverified_store) = test_util::index_store();
        let mut writer = new_bitmap_batch_writer(
            unverified_store.as_ref(),
            BITMAP_LOOKUP_NAME,
            &DataType::Utf8,
        )
        .await
        .unwrap();
        writer
            .emit(
                ScalarValue::Utf8(Some("a".to_string())),
                &RowAddrTreeMap::from_iter([0u64]),
            )
            .await
            .unwrap();
        writer
            .add_global_buffer(
                LABEL_LIST_NULLS_METADATA_KEY.to_string(),
                serialize_list_nulls(&RowAddrTreeMap::from_iter([1u64])).unwrap(),
            )
            .await
            .unwrap();
        writer.finish().await.unwrap();

        // Loading at v1 classifies it as UnverifiedV1 and rejects `IsNull`, while
        // preserving known NULL row 1 for negated label lookups (`track_nulls = true`).
        let unverified = LabelListIndex::load(
            unverified_store.clone(),
            None,
            &LanceCache::no_cache(),
            LABEL_LIST_ROW_ID_DOMAIN_VERSION,
        )
        .await
        .unwrap();
        assert_eq!(unverified.nulls_coverage, ListNullsCoverage::UnverifiedV1);
        assert!(matches!(
            unverified
                .search(&LabelListQuery::IsNull, &NoOpMetricsCollector)
                .await
                .unwrap_err(),
            Error::NotSupported { .. }
        ));
        // Positive membership (`track_nulls = false`) remains Exact, while
        // `track_nulls = true` returns `AtLeast` preserving known NULL row 1.
        let SearchResult::Exact(found_pos) = unverified
            .search_with_options(
                &LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some("a".to_string()))]),
                SearchOptions::default().with_track_nulls(false),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected Exact for track_nulls=false");
        };
        assert_eq!(row_addrs(&found_pos.true_rows()), vec![0]);

        let SearchResult::AtLeast(found) = unverified
            .search_with_options(
                &LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some("a".to_string()))]),
                SearchOptions::default().with_track_nulls(true),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected AtLeast for track_nulls=true on UnverifiedV1");
        };
        assert_eq!(row_addrs(&found.true_rows()), vec![0]);
        assert_eq!(row_addrs(found.null_rows()), vec![1]);

        // Loading the same unmarked file at v2 (row-address domain, never promoted
        // from v0) treats `lance:label_list_nulls` as Exact.
        let v2_unmarked = LabelListIndex::load(
            unverified_store.clone(),
            None,
            &LanceCache::no_cache(),
            LABEL_LIST_ROW_ADDR_DOMAIN_VERSION,
        )
        .await
        .unwrap();
        assert_eq!(v2_unmarked.nulls_coverage, ListNullsCoverage::Exact);
        let SearchResult::Exact(v2_nulls) = v2_unmarked
            .search(&LabelListQuery::IsNull, &NoOpMetricsCollector)
            .await
            .unwrap()
        else {
            panic!("expected Exact");
        };
        assert_eq!(row_addrs(&v2_nulls.true_rows()), vec![1]);

        // Remapping an UnverifiedV1 segment keeps index_version = 1 + nulls buffer
        // while omitting `lance:label_list_nulls_exact`.
        let (_remap_dir, remap_store) = test_util::index_store();
        let mapping = RowAddrRemap::direct([(0u64, Some(10u64)), (1u64, Some(11u64))].into());
        let remapped_created = unverified
            .remap(&mapping, remap_store.as_ref())
            .await
            .unwrap();
        assert_eq!(
            remapped_created.index_version,
            LABEL_LIST_ROW_ID_DOMAIN_VERSION
        );
        let remap_reader = remap_store
            .open_index_file(BITMAP_LOOKUP_NAME)
            .await
            .unwrap();
        assert!(
            remap_reader
                .schema()
                .metadata
                .contains_key(LABEL_LIST_NULLS_METADATA_KEY)
        );
        assert!(
            !remap_reader
                .schema()
                .metadata
                .contains_key(LABEL_LIST_NULLS_EXACT_METADATA_KEY)
        );
        let remapped_loaded = LabelListIndex::load(
            remap_store,
            None,
            &LanceCache::no_cache(),
            remapped_created.index_version,
        )
        .await
        .unwrap();
        assert_eq!(
            remapped_loaded.nulls_coverage,
            ListNullsCoverage::UnverifiedV1
        );
        assert!(matches!(
            remapped_loaded
                .search(&LabelListQuery::IsNull, &NoOpMetricsCollector)
                .await
                .unwrap_err(),
            Error::NotSupported { .. }
        ));

        // Merging an UnverifiedV1 segment with an Exact v1 segment stays at v1
        // WITHOUT fabricating `lance:label_list_nulls_exact`.
        let (_exact_dir, exact_store) = test_util::index_store();
        train_label_list_index(
            sample_rows_to_stream(&[(20, Some(vec![Some("b".to_string())])), (21, None)]),
            exact_store.as_ref(),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        let exact_v1 = LabelListIndex::load(
            exact_store,
            None,
            &LanceCache::no_cache(),
            LABEL_LIST_ROW_ID_DOMAIN_VERSION,
        )
        .await
        .unwrap();
        assert_eq!(exact_v1.nulls_coverage, ListNullsCoverage::Exact);
        let (_merge_dir, merge_store) = test_util::index_store();
        let merged = LabelListIndex::merge_segments(
            &[unverified.as_ref(), exact_v1.as_ref()],
            None,
            merge_store.as_ref(),
            &[None, None],
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        assert_eq!(merged.index_version, LABEL_LIST_ROW_ID_DOMAIN_VERSION);
        let merge_reader = merge_store
            .open_index_file(BITMAP_LOOKUP_NAME)
            .await
            .unwrap();
        assert!(
            merge_reader
                .schema()
                .metadata
                .contains_key(LABEL_LIST_NULLS_METADATA_KEY)
        );
        assert!(
            !merge_reader
                .schema()
                .metadata
                .contains_key(LABEL_LIST_NULLS_EXACT_METADATA_KEY)
        );
        let merged_loaded = LabelListIndex::load(
            merge_store,
            None,
            &LanceCache::no_cache(),
            merged.index_version,
        )
        .await
        .unwrap();
        assert_eq!(
            merged_loaded.nulls_coverage,
            ListNullsCoverage::UnverifiedV1
        );
        assert!(matches!(
            merged_loaded
                .search(&LabelListQuery::IsNull, &NoOpMetricsCollector)
                .await
                .unwrap_err(),
            Error::NotSupported { .. }
        ));
    }

    #[test]
    fn test_label_list_state_codec_v4_exact_flag_and_v3_miss() {
        let codec = CacheCodec::from_impl::<LabelListIndexState>();
        for (coverage, empty_nulls) in [
            (ListNullsCoverage::Exact, false),
            (ListNullsCoverage::Exact, true),
            (ListNullsCoverage::UnverifiedV1, false),
            (ListNullsCoverage::UnverifiedV1, true),
            (ListNullsCoverage::UnknownLegacyV0, true),
        ] {
            let mut state = sample_state();
            state.nulls_coverage = coverage;
            if empty_nulls {
                state.list_nulls = Arc::new(RowAddrTreeMap::new());
            }
            let any: Arc<dyn std::any::Any + Send + Sync> = Arc::new(state.clone());
            let mut buf = Vec::new();
            codec.serialize(&any, &mut buf).unwrap();
            let restored = codec
                .deserialize(&Bytes::from(buf))
                .hit()
                .expect("v4 envelope must decode")
                .downcast::<LabelListIndexState>()
                .unwrap();
            assert_eq!(restored.nulls_coverage, coverage);
            assert_eq!(&*restored.list_nulls, &*state.list_nulls);
        }

        // Synthetic v3 envelope (pre-has_exact_list_nulls) must fail deserialize and
        // surface as a clean CacheDecode::Miss rather than fabricating exact nulls.
        let state = sample_state();
        let mut v3_body = Vec::new();
        {
            let mut w = CacheEntryWriter::new(&mut v3_body);
            let mut nulls_bytes = Vec::new();
            state.list_nulls.serialize_into(&mut nulls_bytes).unwrap();
            w.write_raw(&nulls_bytes).unwrap();
            state.bitmap_state.serialize(&mut w).unwrap();
        }
        let v3_body_bytes = Bytes::from(v3_body.clone());
        let mut reader = CacheEntryReader::new(&v3_body_bytes, 0, 3);
        assert!(LabelListIndexState::deserialize(&mut reader).is_err());

        // Construct a full v3 cache envelope and verify CacheCodec returns Miss.
        let mut env_buf = Vec::new();
        let any: Arc<dyn std::any::Any + Send + Sync> = Arc::new(state);
        codec.serialize(&any, &mut env_buf).unwrap();
        // Envelope layout: magic(4) + env_ver(1) + type_id_len(2) + type_id + type_version(4) + body
        let type_id_len = u16::from_le_bytes([env_buf[5], env_buf[6]]) as usize;
        let version_offset = 4 + 1 + 2 + type_id_len;
        let mut v3_env = env_buf[..version_offset].to_vec();
        v3_env.extend_from_slice(&3u32.to_le_bytes());
        v3_env.extend_from_slice(&v3_body);
        assert!(
            codec.deserialize(&Bytes::from(v3_env)).hit().is_none(),
            "pre-v4 cache entry must miss and reload from storage"
        );
    }

    #[tokio::test]
    async fn test_label_list_threads_shared_memory_pool_through_train_and_merge() {
        use datafusion_execution::memory_pool::{FairSpillPool, PeakRecordingPool};

        let plugin = LabelListIndexPlugin;
        let field = Field::new(
            VALUE_COLUMN_NAME,
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        );
        let mut req = plugin.new_training_request("{}", &field).unwrap();
        let train_pool = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            16 * 1024 * 1024,
        ))));
        req.set_memory_pool(Arc::clone(&train_pool) as Arc<dyn MemoryPool>);

        let rows_a: Vec<SampleRow> = (0..64u64)
            .map(|i| (i, Some(vec![Some(format!("lbl_{}", i % 16))])))
            .collect();
        let (_dir_a, store_a) = test_util::index_store();
        plugin
            .train_index(
                sample_rows_to_stream(&rows_a),
                store_a.as_ref(),
                req,
                None,
                Arc::new(NoopIndexBuildProgress),
            )
            .await
            .unwrap();
        assert!(train_pool.peak_reserved() > 0);
        assert_eq!(train_pool.reserved(), 0);

        let seg_a = LabelListIndex::load(
            store_a,
            None,
            &LanceCache::no_cache(),
            LABEL_LIST_ROW_ADDR_DOMAIN_VERSION,
        )
        .await
        .unwrap();
        let rows_b: Vec<SampleRow> = (64..128u64)
            .map(|i| (i, Some(vec![Some(format!("lbl_{}", i % 16))])))
            .collect();
        let merge_pool = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            16 * 1024 * 1024,
        ))));
        let (_dest_dir, dest_store) = test_util::index_store();
        LabelListIndex::merge_segments_with_memory_pool(
            &[seg_a.as_ref()],
            Some(sample_rows_to_stream(&rows_b)),
            dest_store.as_ref(),
            &[None],
            &NoopIndexBuildProgress,
            Arc::clone(&merge_pool) as Arc<dyn MemoryPool>,
        )
        .await
        .unwrap();
        assert!(merge_pool.peak_reserved() > 0);
        assert_eq!(merge_pool.reserved(), 0);

        let merged = LabelListIndex::load(
            dest_store,
            None,
            &LanceCache::no_cache(),
            LABEL_LIST_ROW_ADDR_DOMAIN_VERSION,
        )
        .await
        .unwrap();
        let query = LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some("lbl_0".into()))]);
        let result = merged
            .search(&query, &crate::metrics::NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            result,
            SearchResult::exact(RowAddrTreeMap::from_iter((0..128u64).step_by(16)))
        );
    }
}
