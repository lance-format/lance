// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bloom Filter Index
//!
//! Bloom Filter is a probabilistic data structure that allows for fast membership testing.
//! It is a space-efficient data structure that can be used to test whether an element is a member of a set.
//! It's an inexact filter - they may include false positives that require rechecking.

use crate::pb;
use crate::scalar::expression::{BloomFilterQueryParser, ScalarQueryParser};
use crate::scalar::registry::{
    BasicTrainer, ScalarIndexCacheKey, ScalarIndexLoad, ScalarIndexPlugin,
    StoreBoundScalarIndexCacheEntry, TrainingCriteria, TrainingOrdering, TrainingRequest,
    single_flight_store_bound_open_with_snapshot,
};
use crate::scalar::{
    BloomFilterQuery, BuiltinIndexType, CreatedIndex, IndexFile, ScalarIndexParams, UpdateCriteria,
};
use arrow_array::{Array, BooleanArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use lance_arrow::stats::StatisticsAccumulator;
use lance_core::utils::bloomfilter::as_bytes;
use lance_core::utils::bloomfilter::sbbf::{Sbbf, SbbfBuilder};
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index_core::remapping::RowAddrTranslator;
use lance_index_core::remapping::{
    BatchRowIdRemapper, remap_row_addrs_tree_map_async, remap_row_ids_async,
    stored_addresses_unchanged,
};
use lance_select::{RowAddrTreeMap, RowSetOps};
use serde::{Deserialize, Serialize};
use std::any::Any;

use std::collections::HashMap;
use std::sync::LazyLock;

use datafusion_execution::SendableRecordBatchStream;
use futures::{StreamExt, TryStreamExt, stream};
use std::sync::Arc;

use crate::scalar::{
    AnyQuery, IndexStore, MetricsCollector, OldIndexDataFilter, RowIdRemapper, ScalarIndex,
    SearchResult,
};
use crate::{Index, IndexType};
use arrow_array::{ArrayRef, RecordBatch};
use lance_core::Error;
use lance_core::Result;
use lance_core::cache::LanceCache;
use lance_core::deepsize::DeepSizeOf;
use lance_derive::async_trait;
use roaring::RoaringBitmap;

use super::zoned::{
    ParallelZoneTrainer, ZoneBound, ZoneProcessor, matching_zone_fragments, rebuild_zones_parallel,
    search_zones,
};

mod lazy;
#[cfg(test)]
mod lazy_tests;
mod query;

use lazy::LazyBloomFilterData;
use query::BloomFilterProbe;

pub const BLOOMFILTER_FILENAME: &str = "bloomfilter.lance";
const BLOOMFILTER_ITEM_META_KEY: &str = "bloomfilter_item";
const NULL_BITMAP_META_KEY: &str = "null_bitmap";
const BLOOMFILTER_PROBABILITY_META_KEY: &str = "bloomfilter_probability";
/// Upper bound on the total serialized bytes packed into a single bloom filter
/// `BinaryArray`. Its offsets are `i32`, so the concatenated payload cannot exceed
/// `i32::MAX`. We reserve a 1 MiB margin below that hard limit so per-row Arrow
/// bookkeeping (offset and validity buffers) cannot push a batch over the edge.
const MAX_BLOOMFILTER_ARRAY_LENGTH: usize = i32::MAX as usize - 1024 * 1024;
const BLOOMFILTER_INDEX_VERSION: u32 = 0;

#[derive(Debug, Clone)]
struct BloomFilterStatistics {
    // Bound of this zone within the fragment. Persisted as three separate columns
    // (fragment_id, zone_start, zone_length) in the index file.
    bound: ZoneBound,
    // Whether this zone contains any null values
    has_null: bool,
    // The actual bloom filter (SBBF) for efficient querying
    bloom_filter: Sbbf,
}

impl DeepSizeOf for BloomFilterStatistics {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        // Identical to `to_bytes().len()` but O(1): the serialized payload is
        // exactly `blocks.len() * 32` bytes, so there is no need to materialize
        // it just to measure the filter.
        self.bloom_filter.size_bytes()
    }
}

impl AsRef<ZoneBound> for BloomFilterStatistics {
    fn as_ref(&self) -> &ZoneBound {
        &self.bound
    }
}

#[derive(Debug, Clone)]
pub struct BloomFilterIndex {
    zones: Vec<BloomFilterStatistics>,
    // Number of items in the filter
    number_of_items: u64,
    // Probability of false positives, fraction between 0 and 1
    probability: f64,
    // Exact set of null row addresses; None for older indices without this bitmap.
    null_rows: Option<RowAddrTreeMap>,
    /// Legacy synchronous remapper (index_version 0). Mutually exclusive with
    /// `batch_remapper`; both `None` means no translation is needed.
    frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    /// Asynchronous batch remapper (tagged histories).
    batch_remapper: Option<Arc<dyn BatchRowIdRemapper>>,
    /// Lazy v0 file backing used for indices loaded from storage. `None` only
    /// for in-memory eager test fixtures.
    lazy: Option<Box<LazyBloomFilterData>>,
}

enum MaintenanceData<'a> {
    Borrowed {
        zones: &'a [BloomFilterStatistics],
        null_rows: Option<&'a RowAddrTreeMap>,
    },
    Owned {
        zones: Vec<BloomFilterStatistics>,
        null_rows: Option<RowAddrTreeMap>,
    },
}

impl<'a> MaintenanceData<'a> {
    fn zones(&self) -> &[BloomFilterStatistics] {
        match self {
            Self::Borrowed { zones, .. } => zones,
            Self::Owned { zones, .. } => zones,
        }
    }

    fn null_rows(&self) -> Option<&RowAddrTreeMap> {
        match self {
            Self::Borrowed { null_rows, .. } => *null_rows,
            Self::Owned { null_rows, .. } => null_rows.as_ref(),
        }
    }

    fn into_null_rows(self) -> Option<RowAddrTreeMap> {
        match self {
            Self::Borrowed { null_rows, .. } => null_rows.cloned(),
            Self::Owned { null_rows, .. } => null_rows,
        }
    }
}

impl DeepSizeOf for BloomFilterIndex {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.zones.deep_size_of_children(context)
            + self.null_rows.deep_size_of_children(context)
            + self.lazy.deep_size_of_children(context)
    }
}

impl BloomFilterIndex {
    async fn load(
        store: Arc<dyn IndexStore>,
        fri: Option<Arc<dyn RowIdRemapper>>,
        index_cache: &LanceCache,
    ) -> Result<Arc<Self>> {
        Ok(Arc::new(
            Self::load_with_max_array_length(store, fri, index_cache, MAX_BLOOMFILTER_ARRAY_LENGTH)
                .await?,
        ))
    }

    /// Additive sibling of [`Self::load`] for mappings that require
    /// asynchronous batch row-ID translation.
    async fn load_with_remapping(
        store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        index_cache: &LanceCache,
    ) -> Result<Arc<Self>> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        let mut index = Self::load_with_max_array_length(
            store,
            None,
            index_cache,
            MAX_BLOOMFILTER_ARRAY_LENGTH,
        )
        .await?;
        index.batch_remapper = remapping;
        debug_assert!(index.frag_reuse_index.is_none() || index.batch_remapper.is_none());
        Ok(Arc::new(index))
    }

    /// Load the index metadata lazily, returning it owned rather than shared.
    /// `load` and `load_with_remapping` wrap the result in an [`Arc`] at their
    /// boundary; `load_with_remapping` relies on the unique ownership to attach
    /// its remapper without copying the zone payload.
    async fn load_with_max_array_length(
        store: Arc<dyn IndexStore>,
        fri: Option<Arc<dyn RowIdRemapper>>,
        index_cache: &LanceCache,
        max_array_length: usize,
    ) -> Result<Self> {
        let index_file = store.open_index_file(BLOOMFILTER_FILENAME).await?;
        let file_schema = index_file.schema();
        let params = BloomFilterIndexBuilderParams::from_file_metadata(&file_schema.metadata);
        let BloomFilterIndexBuilderParams {
            number_of_items,
            probability,
        } = params;

        let null_bitmap_buf_idx =
            if let Some(idx_str) = file_schema.metadata.get(NULL_BITMAP_META_KEY) {
                let idx = idx_str.parse::<u32>().map_err(|e| {
                    Error::invalid_input(format!("invalid null bitmap buffer index: {e}"))
                })?;
                Some(idx)
            } else {
                None
            };

        let read_batch_size =
            Self::read_batch_size(number_of_items, probability, max_array_length)?;
        let expected_filter_bytes = BloomFilterProcessor::build_filter(&params)?.size_bytes();
        let num_zones = index_file.num_rows();
        let lazy = LazyBloomFilterData::new(
            store,
            index_cache,
            null_bitmap_buf_idx,
            num_zones,
            expected_filter_bytes,
            read_batch_size,
            max_array_length,
        );

        Ok(Self {
            zones: Vec::new(),
            number_of_items,
            probability,
            null_rows: None,
            frag_reuse_index: fri,
            batch_remapper: None,
            lazy: Some(Box::new(lazy)),
        })
    }

    fn num_zones(&self) -> usize {
        self.lazy
            .as_ref()
            .map_or(self.zones.len(), |lazy| lazy.num_zones())
    }

    fn rebind_for_request(
        &self,
        store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        batch_remapper: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: Option<&LanceCache>,
    ) -> Self {
        debug_assert!(frag_reuse_index.is_none() || batch_remapper.is_none());
        Self {
            zones: self.zones.clone(),
            number_of_items: self.number_of_items,
            probability: self.probability,
            null_rows: self.null_rows.clone(),
            frag_reuse_index,
            batch_remapper,
            lazy: self
                .lazy
                .as_ref()
                .map(|lazy| Box::new(lazy.rebind(store, cache))),
        }
    }

    fn cache_snapshot_state(&self) -> Option<Self> {
        // Snap off request-bound remappers and the request store so cached
        // Bloom snapshots never retain a request scheduler or caller metadata
        // cache across queries.
        Some(Self {
            zones: if self.lazy.is_some() {
                Vec::new()
            } else {
                self.zones.clone()
            },
            number_of_items: self.number_of_items,
            probability: self.probability,
            null_rows: if self.lazy.is_some() {
                None
            } else {
                self.null_rows.clone()
            },
            frag_reuse_index: None,
            batch_remapper: None,
            lazy: self.lazy.as_ref().map(|lazy| Box::new(lazy.detach_store())),
        })
    }

    async fn materialize_for_maintenance(&self) -> Result<MaintenanceData<'_>> {
        if let Some(lazy) = &self.lazy {
            let (zones, null_rows) = lazy.materialize_for_maintenance().await?;
            Ok(MaintenanceData::Owned { zones, null_rows })
        } else {
            Ok(MaintenanceData::Borrowed {
                zones: &self.zones,
                null_rows: self.null_rows.as_ref(),
            })
        }
    }

    #[cfg(test)]
    fn has_null_bitmap(&self) -> bool {
        self.lazy
            .as_ref()
            .map_or(self.null_rows.is_some(), |lazy| lazy.has_null_bitmap())
    }

    #[cfg(test)]
    async fn materialize_for_test(&self) -> (Vec<BloomFilterStatistics>, Option<RowAddrTreeMap>) {
        let data = self
            .materialize_for_maintenance()
            .await
            .expect("Failed to materialize BloomFilterIndex for test");
        match data {
            MaintenanceData::Borrowed { zones, null_rows } => (zones.to_vec(), null_rows.cloned()),
            MaintenanceData::Owned { zones, null_rows } => (zones, null_rows),
        }
    }

    #[cfg(test)]
    async fn convert_to_eager_for_test(&mut self) {
        if self.lazy.is_some() {
            let (zones, null_rows) = self.materialize_for_test().await;
            self.zones = zones;
            self.null_rows = null_rows;
            self.lazy = None;
        }
    }

    async fn zone_retained(
        &self,
        filter: &OldIndexDataFilter,
        bound: &ZoneBound,
        translates: bool,
    ) -> Result<bool> {
        if zone_kept_by(filter, bound) {
            return Ok(true);
        }
        if !translates {
            return Ok(false);
        }
        let start = (bound.fragment_id << 32).saturating_add(bound.start);
        let mut rows = start..start.saturating_add(bound.length as u64);
        // The rows of a zone move together, so its first row mostly decides.
        if let Some(first) = rows.next() {
            return Ok(self
                .translated_rows_kept(filter, &[first])
                .await?
                .true_count()
                > 0
                || self
                    .translated_rows_kept(filter, &rows.collect::<Vec<_>>())
                    .await?
                    .true_count()
                    > 0);
        }
        Ok(false)
    }

    /// The zones and null rows `filter` keeps, as the file stores them. The
    /// filter names the fragments this segment answers for now. An entry of
    /// any other fragment may hold rows a deferred compaction moved into one
    /// of them, so a zone stays when the filter keeps any of its rows
    /// translated through the segment's remapper, and a null row when it
    /// keeps its translation. The reader translates the file again on load.
    async fn retained_old_data(
        &self,
        filter: &OldIndexDataFilter,
    ) -> Result<(Vec<BloomFilterStatistics>, Option<RowAddrTreeMap>)> {
        let data = self.materialize_for_maintenance().await?;
        let translates = self.frag_reuse_index.is_some() || self.batch_remapper.is_some();
        let (zones, owned_null_rows) = match data {
            MaintenanceData::Owned { zones, null_rows } => {
                // Move kept zones by value instead of cloning every `Sbbf` into a
                // second `Vec` while the cached slab may also be resident.
                let mut kept_zones = Vec::with_capacity(zones.len());
                for zone in zones {
                    if self.zone_retained(filter, &zone.bound, translates).await? {
                        kept_zones.push(zone);
                    }
                }
                (kept_zones, null_rows)
            }
            MaintenanceData::Borrowed { zones, null_rows } => {
                let mut kept_zones = Vec::with_capacity(zones.len());
                for zone in zones {
                    if self.zone_retained(filter, &zone.bound, translates).await? {
                        kept_zones.push(zone.clone());
                    }
                }
                (kept_zones, null_rows.cloned())
            }
        };

        let Some(null_rows) = owned_null_rows else {
            return Ok((zones, None));
        };
        if !translates {
            let mut kept_null_rows = null_rows;
            filter.retain_old_rows(&mut kept_null_rows);
            return Ok((zones, Some(kept_null_rows)));
        }
        let mut kept_null_rows = null_rows.clone();
        filter.retain_old_rows(&mut kept_null_rows);
        let others = null_rows - &kept_null_rows;
        let mut other_rows = others
            .row_addrs()
            .ok_or_else(|| Error::internal("BloomFilterIndex: null rows select a whole fragment"))?
            .map(u64::from);
        loop {
            let rows = other_rows.by_ref().take(64 * 1024).collect::<Vec<_>>();
            if rows.is_empty() {
                break;
            }
            let keep = self.translated_rows_kept(filter, &rows).await?;
            kept_null_rows.extend(
                rows.into_iter()
                    .zip(&keep)
                    .filter_map(|(row, is_kept)| (is_kept == Some(true)).then_some(row)),
            );
        }
        Ok((zones, Some(kept_null_rows)))
    }

    /// For each of `rows`, whether `filter` keeps it translated through the
    /// segment's remapper. A row the remapper drops is not kept.
    async fn translated_rows_kept(
        &self,
        filter: &OldIndexDataFilter,
        rows: &[u64],
    ) -> Result<BooleanArray> {
        let translated: UInt64Array = if let Some(remapper) = &self.frag_reuse_index {
            rows.iter().map(|row| remapper.remap_row_id(*row)).collect()
        } else if let Some(remapper) = &self.batch_remapper {
            remap_row_ids_async(remapper.as_ref(), rows)
                .await?
                .into_iter()
                .collect()
        } else {
            rows.iter().copied().map(Some).collect()
        };
        Ok(filter.filter_row_ids(&translated))
    }

    fn read_batch_size(
        number_of_items: u64,
        probability: f64,
        max_array_length: usize,
    ) -> Result<usize> {
        // Bloom filters are stored in an Arrow BinaryArray, whose offsets are i32.
        // The serialized filter size is fixed by the index parameters, so bound
        // reads by total serialized bytes instead of row count alone.
        let params = BloomFilterIndexBuilderParams {
            number_of_items,
            probability,
        };
        let filter_size = BloomFilterProcessor::build_filter(&params)?.size_bytes();
        if filter_size > max_array_length {
            return Err(Error::invalid_input(format!(
                "Serialized bloom filter size {} exceeds max supported batch bytes {}",
                filter_size, max_array_length
            )));
        }
        Ok((max_array_length / filter_size).max(1))
    }

    fn try_from_serialized(
        data: RecordBatch,
        max_array_length: usize,
    ) -> Result<Vec<BloomFilterStatistics>> {
        if data.num_rows() == 0 {
            return Ok(Vec::new());
        }

        let fragment_id_col = data
            .column_by_name("fragment_id")
            .ok_or_else(|| Error::invalid_input("BloomFilterIndex: missing 'fragment_id' column"))?
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .ok_or_else(|| {
                Error::invalid_input("BloomFilterIndex: 'fragment_id' column is not UInt64")
            })?;

        let zone_start_col = data
            .column_by_name("zone_start")
            .ok_or_else(|| Error::invalid_input("BloomFilterIndex: missing 'zone_start' column"))?
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .ok_or_else(|| {
                Error::invalid_input("BloomFilterIndex: 'zone_start' column is not UInt64")
            })?;

        let zone_length_col = data
            .column_by_name("zone_length")
            .ok_or_else(|| Error::invalid_input("BloomFilterIndex: missing 'zone_length' column"))?
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .ok_or_else(|| {
                Error::invalid_input("BloomFilterIndex: 'zone_length' column is not UInt64")
            })?;

        let bloom_filter_data_col = data
            .column_by_name("bloom_filter_data")
            .ok_or_else(|| {
                Error::invalid_input("BloomFilterIndex: missing 'bloom_filter_data' column")
            })?
            .as_any()
            .downcast_ref::<arrow_array::BinaryArray>()
            .ok_or_else(|| {
                Error::invalid_input("BloomFilterIndex: 'bloom_filter_data' column is not Binary")
            })?;

        // Enforce the i32-offset cap on read, symmetric to the write side. A batch this
        // large means the read chunking was bypassed; reject it before it overflows the
        // BinaryArray offsets instead of panicking deep inside Arrow.
        let offsets = bloom_filter_data_col.value_offsets();
        let batch_bytes = (offsets[offsets.len() - 1] - offsets[0]) as usize;
        if batch_bytes > max_array_length {
            return Err(Error::invalid_input(format!(
                "Serialized bloom filter batch size {} exceeds max supported batch bytes {}",
                batch_bytes, max_array_length
            )));
        }

        let has_null_col = data
            .column_by_name("has_null")
            .ok_or_else(|| Error::invalid_input("BloomFilterIndex: missing 'has_null' column"))?
            .as_any()
            .downcast_ref::<arrow_array::BooleanArray>()
            .ok_or_else(|| {
                Error::invalid_input("BloomFilterIndex: 'has_null' column is not Boolean")
            })?;

        let num_blocks = data.num_rows();
        let mut blocks = Vec::with_capacity(num_blocks);

        for i in 0..num_blocks {
            let bloom_filter_bytes = if bloom_filter_data_col.is_valid(i) {
                bloom_filter_data_col.value(i).to_vec()
            } else {
                Vec::new()
            };

            let bloom_filter = Sbbf::new(&bloom_filter_bytes).map_err(|e| {
                Error::invalid_input(format!("Failed to deserialize bloom filter: {:?}", e))
            })?;

            blocks.push(BloomFilterStatistics {
                bound: ZoneBound {
                    fragment_id: fragment_id_col.value(i),
                    start: zone_start_col.value(i),
                    length: zone_length_col.value(i) as usize,
                },
                has_null: has_null_col.value(i),
                bloom_filter,
            });
        }

        Ok(blocks)
    }
}

#[async_trait]
impl Index for BloomFilterIndex {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    async fn prewarm(&self) -> Result<()> {
        if let Some(lazy) = &self.lazy {
            lazy.prewarm().await?;
        }
        Ok(())
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        Ok(serde_json::json!({
            "type": "BloomFilter",
            "num_blocks": self.num_zones(),
            "number_of_items": self.number_of_items,
            "probability": self.probability,
        }))
    }

    fn index_type(&self) -> IndexType {
        IndexType::BloomFilter
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        if let Some(lazy) = &self.lazy {
            let meta = lazy.load_zone_meta().await?;
            return super::zoned::zone_bounds_included_frags(
                meta.bounds.iter(),
                self.frag_reuse_index.as_deref(),
                self.batch_remapper.as_deref(),
            )
            .await;
        }
        super::zoned::zone_bounds_included_frags(
            self.zones.iter().map(|block| &block.bound),
            self.frag_reuse_index.as_deref(),
            self.batch_remapper.as_deref(),
        )
        .await
    }
}

#[async_trait]
impl ScalarIndex for BloomFilterIndex {
    async fn search(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        let query = query.as_any().downcast_ref::<BloomFilterQuery>().unwrap();
        let result = if let Some(lazy) = &self.lazy {
            lazy.search(query, metrics).await?
        } else if let BloomFilterQuery::IsNull() = query
            && let Some(null_rows) = &self.null_rows
        {
            SearchResult::exact(null_rows.clone())
        } else {
            let mut probe = BloomFilterProbe::new(query);
            search_zones(&self.zones, metrics, |block| probe.matches(block))?
        };

        let (selected, nulls) = if let Some(remapper) = &self.frag_reuse_index {
            // Legacy synchronous remapping path.
            (
                remapper.remap_row_addrs_tree_map(result.row_addrs().selected_rows()),
                remapper.remap_row_addrs_tree_map(result.row_addrs().null_rows()),
            )
        } else if let Some(remapper) = &self.batch_remapper {
            // Tagged asynchronous path.
            (
                remap_row_addrs_tree_map_async(
                    remapper.as_ref(),
                    result.row_addrs().selected_rows(),
                )
                .await?,
                remap_row_addrs_tree_map_async(remapper.as_ref(), result.row_addrs().null_rows())
                    .await?,
            )
        } else {
            return Ok(result);
        };

        Ok(match result {
            SearchResult::Exact(_) => SearchResult::exact(selected).with_nulls(nulls),
            SearchResult::AtMost(_) => SearchResult::at_most(selected).with_nulls(nulls),
            SearchResult::AtLeast(_) => SearchResult::at_least(selected).with_nulls(nulls),
        })
    }

    async fn candidate_fragment_ids(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<Option<RoaringBitmap>> {
        let Some(typed_query) = query.as_any().downcast_ref::<BloomFilterQuery>() else {
            return Ok(None);
        };
        // Translating a matching zone through a row remapper can enumerate every
        // row in the zone. Keep the segment's coverage for the worker to filter.
        if self.frag_reuse_index.is_some() || self.batch_remapper.is_some() {
            return Ok(None);
        }
        if let Some(lazy) = &self.lazy {
            return lazy
                .candidate_fragment_ids(typed_query, metrics)
                .await
                .map(Some);
        }
        if matches!(typed_query, BloomFilterQuery::IsNull())
            && let Some(null_rows) = &self.null_rows
        {
            return Ok(Some(null_rows.iter().map(|(&id, _)| id).collect()));
        }
        let mut probe = BloomFilterProbe::new(typed_query);
        matching_zone_fragments(&self.zones, metrics, |zone| probe.matches(zone)).map(Some)
    }

    fn results_are_row_addresses(&self) -> bool {
        true
    }

    fn can_remap(&self) -> bool {
        false
    }

    async fn remap(
        &self,
        _mapping: &RowAddrRemap,
        _dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        Err(Error::invalid_input_source(
            "BloomFilter does not support remap".into(),
        ))
    }

    async fn remap_streaming(
        &self,
        _translator: &RowAddrTranslator,
        _dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        // No mapping to materialize for an index that cannot be remapped.
        Err(Error::invalid_input_source(
            "BloomFilter does not support remap".into(),
        ))
    }

    async fn update(
        &self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("Bloom filter update")?;
        // Re-train bloom filters for the appended data using the shared trainer
        let params = BloomFilterIndexBuilderParams {
            number_of_items: self.number_of_items,
            probability: self.probability,
        };

        let factory_params = params.clone();
        let trainer = ParallelZoneTrainer::new(
            move || BloomFilterProcessor::new(factory_params.clone()),
            params.number_of_items,
        )?;
        let (updated_blocks, new_null_rows, old_null_rows) = match &old_data_filter {
            None => {
                let data = self.materialize_for_maintenance().await?;
                let (blocks, new_null_rows) =
                    rebuild_zones_parallel(data.zones(), trainer, new_data).await?;
                (blocks, new_null_rows, data.into_null_rows())
            }
            Some(filter) => {
                let (mut blocks, old_null_rows) = self.retained_old_data(filter).await?;
                let (mut new_blocks, new_null_rows) = trainer.train(new_data).await?;
                blocks.append(&mut new_blocks);
                (blocks, new_null_rows, old_null_rows)
            }
        };

        // Merge existing and new null rows.  If the existing index had no null bitmap
        // (legacy format — null positions unknown), preserve that None: updating cannot
        // recover the missing information, and claiming the result has zero nulls would
        // be a false negative.  Only a full retrain produces a fresh, complete bitmap.
        let merged_null_rows = old_null_rows.map(|mut merged| {
            merged |= &new_null_rows;
            merged
        });

        // Write the combined zones back to storage
        let mut builder = BloomFilterIndexBuilder::try_new(params)?;
        builder.blocks = updated_blocks;
        builder.null_rows = merged_null_rows;
        let files = builder.write_index(dest_store).await?;

        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pb::BloomFilterIndexDetails::default())?,
            index_version: BLOOMFILTER_INDEX_VERSION,
            files,
        })
    }

    fn update_criteria(&self) -> UpdateCriteria {
        UpdateCriteria::only_new_data(
            TrainingCriteria::new(TrainingOrdering::Addresses).with_row_addr(),
        )
    }

    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        let params = serde_json::to_value(BloomFilterIndexBuilderParams {
            number_of_items: self.number_of_items,
            probability: self.probability,
        })?;
        Ok(ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter).with_params(&params))
    }

    async fn is_all_null(&self) -> Result<bool> {
        if self.num_zones() == 0 {
            return Ok(true);
        }
        let (bounds, null_rows) = if let Some(lazy) = &self.lazy {
            let meta = lazy.load_zone_meta().await?;
            if meta.bounds.iter().enumerate().any(|(i, bound)| {
                bound.length > 0 && meta.has_null_bits[i / 8] & (1 << (i % 8)) == 0
            }) {
                return Ok(false);
            }
            let null_rows = lazy.load_null_rows(None).await?;
            (meta.bounds.clone(), null_rows)
        } else {
            (
                self.zones.iter().map(|zone| zone.bound.clone()).collect(),
                self.null_rows.clone().map(Arc::new),
            )
        };
        let Some(null_rows) = null_rows else {
            return Ok(false);
        };
        let all_null = bounds.iter().all(|bound| {
            if bound.length == 0 {
                return true;
            }
            let Ok(fragment_id) = u32::try_from(bound.fragment_id) else {
                return false;
            };
            match null_rows.get(&fragment_id) {
                Some(lance_select::RowAddrSelection::Full) => true,
                Some(lance_select::RowAddrSelection::Partial(rows)) => {
                    let Some(end) = bound.start.checked_add(bound.length as u64) else {
                        return false;
                    };
                    let (Ok(start), Ok(last)) =
                        (u32::try_from(bound.start), u32::try_from(end - 1))
                    else {
                        return false;
                    };
                    rows.range_cardinality(start..=last) == bound.length as u64
                }
                None => false,
            }
        });
        if all_null {
            return Ok(true);
        }
        // Bounds include gaps from deletions made before training. An empty
        // filter proves no non-null keys were inserted, regardless of the span.
        if let Some(lazy) = &self.lazy {
            return lazy.has_no_values().await;
        }
        Ok(self
            .zones
            .iter()
            .all(|zone| zone.bloom_filter.to_bytes().iter().all(|&byte| byte == 0)))
    }
}

/// Upper bound on extra Bloom filter summary bytes cloned when a synchronous
/// fragment-reuse remapper splits source zones into multiple destination runs.
/// Matches `zone_repair`'s `MAX_NEW_SUMMARY_BYTES` (128 MiB) so a coarse filter
/// split across many destination fragments or discontiguous runs cannot explode
/// working memory before serialization.
const MAX_REMAPPED_BLOOMFILTER_EXPANSION_BYTES: usize = 128 * 1024 * 1024;
/// Per-zone fixed bookkeeping bytes (bounds + flags), matching `zone_repair`.
const BLOOMFILTER_ZONE_FIXED_BYTES: usize = 29;

enum ZoneFilter<'a> {
    Owned(Sbbf),
    Borrowed(&'a Sbbf),
}

impl ZoneFilter<'_> {
    fn size_bytes(&self) -> usize {
        match self {
            Self::Owned(filter) => filter.size_bytes(),
            Self::Borrowed(filter) => filter.size_bytes(),
        }
    }
}

fn collect_remapped_runs(
    bound: &ZoneBound,
    remapper: &dyn RowIdRemapper,
    fragment_filter: &RoaringBitmap,
) -> Vec<(u64, u64)> {
    let zone_start = (bound.fragment_id << 32).saturating_add(bound.start);
    let mut remapped = (0..bound.length as u64)
        .filter_map(|offset| remapper.remap_row_id(zone_start.saturating_add(offset)))
        .filter(|row_id| {
            u32::try_from(row_id >> 32)
                .is_ok_and(|fragment_id| fragment_filter.contains(fragment_id))
        })
        .collect::<Vec<_>>();
    remapped.sort_unstable();
    remapped.dedup();

    let mut runs = Vec::new();
    let mut run_start = None;
    let mut previous = 0u64;
    for row_id in remapped {
        if run_start.is_none() {
            run_start = Some(row_id);
        } else if row_id != previous.saturating_add(1) || row_id >> 32 != previous >> 32 {
            let start = run_start.take().unwrap();
            runs.push((start, previous));
            run_start = Some(row_id);
        }
        previous = row_id;
    }
    if let Some(start) = run_start {
        runs.push((start, previous));
    }
    runs
}

struct RemapZoneSource<'a> {
    bound: &'a ZoneBound,
    has_null: bool,
    filter: ZoneFilter<'a>,
}

struct RemapExpansionBudget {
    used_bytes: usize,
    max_bytes: usize,
}

impl RemapExpansionBudget {
    fn new(max_bytes: usize) -> Self {
        Self {
            used_bytes: 0,
            max_bytes,
        }
    }

    fn charge(&mut self, bound: &ZoneBound, runs: usize, zone_bytes: usize) -> Result<()> {
        let added_bytes = runs.saturating_sub(1).saturating_mul(zone_bytes);
        let next = self.used_bytes.saturating_add(added_bytes);
        if next > self.max_bytes {
            return Err(Error::not_supported(format!(
                "remapping BloomFilter zone (fragment_id={}, start={}, length={}) into {} runs \
                 exceeds expansion budget ({} > {} bytes)",
                bound.fragment_id, bound.start, bound.length, runs, next, self.max_bytes,
            )));
        }
        self.used_bytes = next;
        Ok(())
    }
}

fn remap_zone_into(
    source: RemapZoneSource<'_>,
    remapper: &dyn RowIdRemapper,
    fragment_filter: &RoaringBitmap,
    budget: &mut RemapExpansionBudget,
    out: &mut Vec<BloomFilterStatistics>,
) -> Result<()> {
    let RemapZoneSource {
        bound,
        has_null,
        filter,
    } = source;
    let runs = collect_remapped_runs(bound, remapper, fragment_filter);
    if runs.is_empty() {
        return Ok(());
    }
    let zone_bytes = filter
        .size_bytes()
        .saturating_add(BLOOMFILTER_ZONE_FIXED_BYTES);
    budget.charge(bound, runs.len(), zone_bytes)?;
    let last_idx = runs.len() - 1;
    let mut filter = Some(filter);
    out.reserve(runs.len());
    for (idx, (start, end)) in runs.into_iter().enumerate() {
        let bloom_filter = if idx == last_idx {
            match filter.take().expect("filter available for final run") {
                ZoneFilter::Owned(sbbf) => sbbf,
                ZoneFilter::Borrowed(sbbf) => sbbf.clone(),
            }
        } else {
            match filter.as_ref().expect("filter available for run") {
                ZoneFilter::Owned(sbbf) => sbbf.clone(),
                ZoneFilter::Borrowed(sbbf) => (*sbbf).clone(),
            }
        };
        out.push(BloomFilterStatistics {
            bound: ZoneBound {
                fragment_id: start >> 32,
                start: start & u64::from(u32::MAX),
                length: (end - start + 1) as usize,
            },
            has_null,
            bloom_filter,
        });
    }
    Ok(())
}

/// What a stored BloomFilter index file records about itself.
#[derive(Debug, Clone, PartialEq)]
pub struct BloomFilterFileInfo {
    /// The parameters the index was built with.
    pub params: BloomFilterIndexBuilderParams,
    /// Whether the file records the exact null rows. Older files only mark
    /// which zones hold a null.
    pub has_null_rows: bool,
}

/// Read what a stored BloomFilter index records about itself, from its file
/// metadata, without loading its zones. A parameter the metadata lacks reads
/// as the default that loading the index falls back to.
///
/// # Examples
///
/// ```no_run
/// use lance_core::Result;
/// use lance_index::scalar::IndexStore;
/// use lance_index::scalar::bloomfilter::read_bloomfilter_file_info;
///
/// async fn share_params(left: &dyn IndexStore, right: &dyn IndexStore) -> Result<bool> {
///     let left = read_bloomfilter_file_info(left).await?;
///     let right = read_bloomfilter_file_info(right).await?;
///     Ok(left.params == right.params)
/// }
/// ```
pub async fn read_bloomfilter_file_info(store: &dyn IndexStore) -> Result<BloomFilterFileInfo> {
    let index_file = store.open_index_file(BLOOMFILTER_FILENAME).await?;
    let metadata = &index_file.schema().metadata;
    Ok(BloomFilterFileInfo {
        params: BloomFilterIndexBuilderParams::from_file_metadata(metadata),
        has_null_rows: metadata.contains_key(NULL_BITMAP_META_KEY),
    })
}

/// Physical Bloom filter block count and the build parameters recorded in its footer.
#[derive(Debug)]
#[non_exhaustive]
pub struct BloomFilterScanSummary {
    pub num_blocks: u64,
    pub expected_items_per_block: Option<u64>,
    pub target_false_positive_probability: Option<f64>,
}

/// Inspect the Bloom filter footer without loading filter blocks or null membership.
pub async fn read_bloomfilter_scan_summary(
    store: &dyn IndexStore,
) -> Result<BloomFilterScanSummary> {
    let reader = store.open_index_file(BLOOMFILTER_FILENAME).await?;
    let metadata = &reader.schema().metadata;
    let expected_items_per_block = metadata
        .get(BLOOMFILTER_ITEM_META_KEY)
        .map(|value| {
            value.parse::<u64>().map_err(|error| {
                Error::corrupt_file_named(
                    BLOOMFILTER_FILENAME,
                    format!("invalid {BLOOMFILTER_ITEM_META_KEY}: {error}"),
                )
            })
        })
        .transpose()?;
    let target_false_positive_probability = metadata
        .get(BLOOMFILTER_PROBABILITY_META_KEY)
        .map(|value| {
            value
                .parse::<f64>()
                .ok()
                .filter(|value| (0.0..1.0).contains(value) && *value > 0.0)
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        BLOOMFILTER_FILENAME,
                        format!("invalid {BLOOMFILTER_PROBABILITY_META_KEY}: {value}"),
                    )
                })
        })
        .transpose()?;
    Ok(BloomFilterScanSummary {
        num_blocks: reader.num_rows() as u64,
        expected_items_per_block,
        target_false_positive_probability,
    })
}

/// Read the fragments the zones of a stored BloomFilter index belong to, from
/// the `fragment_id` column of its zones, without loading the filters. The
/// ids are as stored, untranslated by any fragment reuse index, so they may
/// name fragments deleted or compacted away since the zones were trained.
///
/// # Examples
///
/// ```no_run
/// use lance_core::Result;
/// use lance_index::scalar::IndexStore;
/// use lance_index::scalar::bloomfilter::read_bloomfilter_zone_fragments;
/// use roaring::RoaringBitmap;
///
/// /// The live fragments the index holds zones of but does not cover.
/// async fn uncovered_zone_fragments(
///     store: &dyn IndexStore,
///     live: &RoaringBitmap,
///     covered: &RoaringBitmap,
/// ) -> Result<RoaringBitmap> {
///     Ok((read_bloomfilter_zone_fragments(store).await? & live) - covered)
/// }
/// ```
pub async fn read_bloomfilter_zone_fragments(store: &dyn IndexStore) -> Result<RoaringBitmap> {
    super::zoned::read_zone_file_fragments(store, BLOOMFILTER_FILENAME, "BloomFilterIndex").await
}

/// Whether `filter` keeps the zone at `bound`: a fragment filter keeps the
/// zones of its fragments, an allow-list the zones holding an allowed row.
fn zone_kept_by(filter: &OldIndexDataFilter, bound: &ZoneBound) -> bool {
    match filter {
        OldIndexDataFilter::Fragments { to_keep, .. }
        | OldIndexDataFilter::RowAddresses { to_keep, .. } => {
            u32::try_from(bound.fragment_id).is_ok_and(|fragment_id| to_keep.contains(fragment_id))
        }
        OldIndexDataFilter::RowIds(_) => {
            let zone_start = (bound.fragment_id << 32).saturating_add(bound.start);
            let mut rows = RowAddrTreeMap::new();
            rows.insert_range(zone_start..zone_start.saturating_add(bound.length as u64));
            filter.retain_old_rows(&mut rows);
            !rows.is_empty()
        }
    }
}

/// Merge caller-selected BloomFilter segments into one self-contained segment.
///
/// Each source contributes the zones and null rows of the fragments its filter
/// keeps, and a source with an empty filter contributes nothing. At least one
/// source is required. The contributing sources must share their parameters,
/// and a source that translates row ids asynchronously is accepted only when its
/// translator returns every address it stores unchanged. If a contributing source
/// does not record its null rows, the merged segment does not either.
pub async fn merge_bloomfilter_indices(
    source_indices: &[(&BloomFilterIndex, &RoaringBitmap)],
    dest_store: &dyn IndexStore,
) -> Result<CreatedIndex> {
    merge_bloomfilter_segments(source_indices, None, dest_store).await
}

/// [`merge_bloomfilter_indices`], together with the zones trained from
/// `new_data` with the parameters of the sources.
///
/// `new_data` carries the indexed values followed by `_rowaddr`, as the scalar
/// index training scan emits them.
///
/// # Examples
///
/// ```no_run
/// use datafusion_execution::SendableRecordBatchStream;
/// use lance_core::Result;
/// use lance_index::scalar::IndexStore;
/// use lance_index::scalar::bloomfilter::{
///     BloomFilterIndex, merge_bloomfilter_indices_with_new_data,
/// };
/// use roaring::RoaringBitmap;
///
/// async fn merge(
///     segments: &[(&BloomFilterIndex, &RoaringBitmap)],
///     new_data: SendableRecordBatchStream,
///     destination: &dyn IndexStore,
/// ) -> Result<()> {
///     merge_bloomfilter_indices_with_new_data(segments, new_data, destination).await?;
///     Ok(())
/// }
/// ```
pub async fn merge_bloomfilter_indices_with_new_data(
    source_indices: &[(&BloomFilterIndex, &RoaringBitmap)],
    new_data: SendableRecordBatchStream,
    dest_store: &dyn IndexStore,
) -> Result<CreatedIndex> {
    merge_bloomfilter_segments(source_indices, Some(new_data), dest_store).await
}

async fn merge_bloomfilter_segments(
    source_indices: &[(&BloomFilterIndex, &RoaringBitmap)],
    new_data: Option<SendableRecordBatchStream>,
    dest_store: &dyn IndexStore,
) -> Result<CreatedIndex> {
    crate::resources::admission::check_unscoped_index_build("Bloom filter segment merge")?;
    let first = source_indices
        .iter()
        .find(|(_, fragment_filter)| !fragment_filter.is_empty())
        .or_else(|| source_indices.first())
        .ok_or_else(|| {
            Error::invalid_input("a BloomFilter merge requires at least one source index")
        })?;
    let params = BloomFilterIndexBuilderParams {
        number_of_items: first.0.number_of_items,
        probability: first.0.probability,
    };

    if new_data.is_none()
        && let Some(files) = try_stream_ordered_merge(source_indices, &params, dest_store).await?
    {
        return Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pb::BloomFilterIndexDetails::default())?,
            index_version: BLOOMFILTER_INDEX_VERSION,
            files,
        });
    }

    let mut blocks = Vec::new();
    let mut merged_null_rows = RowAddrTreeMap::new();
    let mut has_missing_null_bitmap = false;
    let mut expansion_budget = RemapExpansionBudget::new(MAX_REMAPPED_BLOOMFILTER_EXPANSION_BYTES);
    for (source, fragment_filter) in source_indices {
        let needs_remapper_check = source.batch_remapper.is_some();
        if !needs_remapper_check && fragment_filter.is_empty() {
            continue;
        }
        if !needs_remapper_check
            && (source.number_of_items != params.number_of_items
                || source.probability != params.probability)
        {
            return Err(Error::invalid_input(format!(
                "cannot merge BloomFilter segments with different parameters: \
                 number_of_items={}, probability={} and number_of_items={}, probability={}",
                params.number_of_items,
                params.probability,
                source.number_of_items,
                source.probability
            )));
        }
        let data = source.materialize_for_maintenance().await?;
        // A source whose stored addresses the remapper leaves unchanged needs
        // no translation and takes the plain filter path below.
        if let Some(remapper) = source.batch_remapper.as_deref()
            && !stored_addresses_unchanged(
                remapper,
                data.zones().iter().map(|block| block.bound.fragment_id),
                data.null_rows(),
            )
        {
            return Err(Error::not_supported(
                "this index maintenance operation does not support asynchronous row-ID remapping",
            ));
        }
        if fragment_filter.is_empty() {
            continue;
        }
        if source.number_of_items != params.number_of_items
            || source.probability != params.probability
        {
            return Err(Error::invalid_input(format!(
                "cannot merge BloomFilter segments with different parameters: \
                 number_of_items={}, probability={} and number_of_items={}, probability={}",
                params.number_of_items,
                params.probability,
                source.number_of_items,
                source.probability
            )));
        }
        match data {
            MaintenanceData::Owned { zones, null_rows } => {
                if let Some(remapper) = source.frag_reuse_index.as_deref() {
                    for block in zones {
                        remap_zone_into(
                            RemapZoneSource {
                                bound: &block.bound,
                                has_null: block.has_null,
                                filter: ZoneFilter::Owned(block.bloom_filter),
                            },
                            remapper,
                            fragment_filter,
                            &mut expansion_budget,
                            &mut blocks,
                        )?;
                    }
                } else {
                    blocks.extend(zones.into_iter().filter(|block| {
                        u32::try_from(block.bound.fragment_id)
                            .is_ok_and(|fragment_id| fragment_filter.contains(fragment_id))
                    }));
                }
                match null_rows {
                    Some(null_rows) => {
                        let mut filtered =
                            if let Some(remapper) = source.frag_reuse_index.as_deref() {
                                remapper.remap_row_addrs_tree_map(&null_rows)
                            } else {
                                null_rows
                            };
                        filtered.retain_fragments(fragment_filter.iter());
                        merged_null_rows |= &filtered;
                    }
                    None => has_missing_null_bitmap = true,
                }
            }
            MaintenanceData::Borrowed { zones, null_rows } => {
                if let Some(remapper) = source.frag_reuse_index.as_deref() {
                    for block in zones {
                        remap_zone_into(
                            RemapZoneSource {
                                bound: &block.bound,
                                has_null: block.has_null,
                                filter: ZoneFilter::Borrowed(&block.bloom_filter),
                            },
                            remapper,
                            fragment_filter,
                            &mut expansion_budget,
                            &mut blocks,
                        )?;
                    }
                } else {
                    blocks.extend(
                        zones
                            .iter()
                            .filter(|block| {
                                u32::try_from(block.bound.fragment_id)
                                    .is_ok_and(|fragment_id| fragment_filter.contains(fragment_id))
                            })
                            .cloned(),
                    );
                }
                match null_rows {
                    Some(null_rows) => {
                        let mut filtered = source.frag_reuse_index.as_deref().map_or_else(
                            || null_rows.clone(),
                            |remapper| remapper.remap_row_addrs_tree_map(null_rows),
                        );
                        filtered.retain_fragments(fragment_filter.iter());
                        merged_null_rows |= &filtered;
                    }
                    None => has_missing_null_bitmap = true,
                }
            }
        }
    }
    if let Some(new_data) = new_data {
        let trainer_params = params.clone();
        let trainer = ParallelZoneTrainer::new(
            move || BloomFilterProcessor::new(trainer_params.clone()),
            params.number_of_items,
        )?;
        let (mut new_blocks, new_null_rows) = trainer.train(new_data).await?;
        blocks.append(&mut new_blocks);
        merged_null_rows |= &new_null_rows;
    }
    blocks.sort_by_key(|block| (block.bound.fragment_id, block.bound.start));

    let mut builder = BloomFilterIndexBuilder::try_new(params)?;
    builder.blocks = blocks;
    if !has_missing_null_bitmap {
        builder.null_rows = Some(merged_null_rows);
    }
    let files = builder.write_index(dest_store).await?;

    Ok(CreatedIndex {
        index_details: prost_types::Any::from_msg(&pb::BloomFilterIndexDetails::default())?,
        index_version: BLOOMFILTER_INDEX_VERSION,
        files,
    })
}

/// Upper bound on concurrent metadata / null-bitmap loads during ordered merge.
/// Caps buffered in-flight payloads when object stores advertise high
/// `io_parallelism` (for example 64+ on S3) behind a slow or failing source.
const MAX_MERGE_META_CONCURRENCY: usize = 16;

fn merge_meta_concurrency(
    sources: &[(&LazyBloomFilterData, &RoaringBitmap)],
    dest_store: &dyn IndexStore,
) -> usize {
    sources
        .iter()
        .map(|(lazy, _)| lazy.io_parallelism())
        .chain(std::iter::once(dest_store.io_parallelism()))
        .min()
        .unwrap_or(1)
        .clamp(1, MAX_MERGE_META_CONCURRENCY)
        .min(sources.len())
}

type ZoneKey = (u64, u64);

fn ordered_zone_range(
    bounds: &[ZoneBound],
    fragments: &RoaringBitmap,
) -> Option<(Option<ZoneKey>, Option<ZoneKey>)> {
    let mut kept = bounds.iter().filter_map(|bound| {
        u32::try_from(bound.fragment_id)
            .is_ok_and(|f| fragments.contains(f))
            .then_some((bound.fragment_id, bound.start))
    });
    let first = kept.next();
    let mut last = first;
    for key in kept {
        if last.is_some_and(|prev| prev > key) {
            return None;
        }
        last = Some(key);
    }
    Some((first, last))
}

/// Stream ordered, disjoint ranges without retaining all filter payloads.
async fn try_stream_ordered_merge(
    source_indices: &[(&BloomFilterIndex, &RoaringBitmap)],
    params: &BloomFilterIndexBuilderParams,
    dest_store: &dyn IndexStore,
) -> Result<Option<Vec<IndexFile>>> {
    const TARGET_BATCH_BYTES: usize = 8 * 1024 * 1024;
    let mut candidates = Vec::with_capacity(source_indices.len());
    for (source, fragments) in source_indices {
        if source.batch_remapper.is_some() {
            return Ok(None);
        }
        if fragments.is_empty() {
            continue;
        }
        let Some(lazy) = source.lazy.as_deref() else {
            return Ok(None);
        };
        if source.frag_reuse_index.is_some()
            || source.number_of_items != params.number_of_items
            || source.probability != params.probability
        {
            return Ok(None);
        }
        candidates.push((lazy, *fragments));
    }
    if candidates.is_empty() {
        return Ok(None);
    }

    let concurrency = merge_meta_concurrency(&candidates, dest_store);
    let mut sources = Vec::with_capacity(candidates.len());
    if candidates.len() <= 1 || concurrency == 1 {
        for (lazy, fragments) in candidates {
            let meta = lazy.load_zone_meta().await?;
            let Some((first, last)) = ordered_zone_range(&meta.bounds, fragments) else {
                return Ok(None);
            };
            sources.push((first, last, lazy, fragments));
        }
    } else {
        let meta_futs: Vec<_> = candidates
            .into_iter()
            .map(|(lazy, fragments)| async move {
                let meta = lazy.load_zone_meta().await?;
                Ok::<_, Error>((meta, lazy, fragments))
            })
            .collect();
        let mut meta_stream = stream::iter(meta_futs).buffered(concurrency);
        while let Some((meta, lazy, fragments)) = meta_stream.try_next().await? {
            let Some((first, last)) = ordered_zone_range(&meta.bounds, fragments) else {
                return Ok(None);
            };
            sources.push((first, last, lazy, fragments));
        }
    }
    // Preserve the previous stable sort, including within-source ties. Equal
    // ranges across sources (including edge ties) use the old full merge.
    sources.sort_by_key(|item| item.0);
    if sources.windows(2).any(|pair| {
        pair[0]
            .1
            .zip(pair[1].0)
            .is_some_and(|(end, start)| end >= start)
    }) {
        return Ok(None);
    }

    let mut null_rows = RowAddrTreeMap::new();
    let mut has_missing_null_bitmap = false;
    if sources.len() <= 1 || concurrency == 1 {
        for (_, _, lazy, fragments) in &sources {
            match lazy.load_null_rows(None).await? {
                Some(rows) => {
                    let mut filtered = rows.as_ref().clone();
                    filtered.retain_fragments(fragments.iter());
                    null_rows |= &filtered;
                }
                None => has_missing_null_bitmap = true,
            }
        }
    } else {
        let null_futs: Vec<_> = sources
            .iter()
            .map(|(_, _, lazy, fragments)| async move {
                let rows = lazy.load_null_rows(None).await?;
                Ok::<_, Error>((rows, *fragments))
            })
            .collect();
        let mut null_stream = stream::iter(null_futs).buffered(concurrency);
        while let Some((rows, fragments)) = null_stream.try_next().await? {
            match rows {
                Some(rows) => {
                    let mut filtered = rows.as_ref().clone();
                    filtered.retain_fragments(fragments.iter());
                    null_rows |= &filtered;
                    drop(rows);
                }
                None => has_missing_null_bitmap = true,
            }
        }
    }

    let mut schema = BLOOMFILTER_SCHEMA.as_ref().clone();
    schema.metadata.insert(
        BLOOMFILTER_ITEM_META_KEY.to_string(),
        params.number_of_items.to_string(),
    );
    schema.metadata.insert(
        BLOOMFILTER_PROBABILITY_META_KEY.to_string(),
        params.probability.to_string(),
    );
    let file = dest_store
        .new_index_file(BLOOMFILTER_FILENAME, Arc::new(schema))
        .await?;
    let mut writer = BloomFilterBatchWriter::new(file, MAX_BLOOMFILTER_ARRAY_LENGTH);
    for (_, _, lazy, fragments) in sources {
        lazy.emit_merge_zones(fragments, &mut writer, TARGET_BATCH_BYTES)
            .await?;
    }
    let file = writer
        .finish((!has_missing_null_bitmap).then_some(null_rows))
        .await?;
    Ok(Some(vec![file]))
}

fn default_number_of_items() -> u64 {
    *DEFAULT_NUMBER_OF_ITEMS
}

fn default_probability() -> f64 {
    *DEFAULT_PROBABILITY
}

/// Schema of the per-zone bloom filter statistics batch.
static BLOOMFILTER_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Arc::new(Schema::new(vec![
        Field::new("fragment_id", DataType::UInt64, false),
        Field::new("zone_start", DataType::UInt64, false),
        Field::new("zone_length", DataType::UInt64, false),
        Field::new("has_null", DataType::Boolean, false),
        Field::new("bloom_filter_data", DataType::Binary, false),
    ]))
});

// NumberOfItems: 8192 + Probability: 0.00057(1 in 1754) -> NumberOfBytes: 16384(16KiB) + 8 SALT values
// reference: https://hur.st/bloomfilter/?n=8192&p=&m=16KiB&k=8
static DEFAULT_NUMBER_OF_ITEMS: LazyLock<u64> = LazyLock::new(|| {
    lance_core::utils::parse::parse_env_int_or("LANCE_BLOOMFILTER_DEFAULT_NUMBER_OF_ITEMS", 8192, 0)
});

#[allow(clippy::manual_inspect)]
static DEFAULT_PROBABILITY: LazyLock<f64> = LazyLock::new(|| {
    std::env::var("LANCE_BLOOMFILTER_DEFAULT_PROBABILITY")
        // 0.00057 ≈ 1 in 1754 false positive rate
        .unwrap_or_else(|_| "0.00057".to_string())
        .parse()
        .map(|prob: f64| {
            assert!(
                (0.0..=1.0).contains(&prob),
                "LANCE_BLOOMFILTER_DEFAULT_PROBABILITY must be between 0 and 1, got {}",
                prob
            );
            prob
        })
        .expect("failed to parse LANCE_BLOOMFILTER_DEFAULT_PROBABILITY")
});

/// The parameters of a BloomFilter index: the rows of each zone, which is also
/// the number of distinct values its filter is sized for, and the filter's
/// false-positive probability.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BloomFilterIndexBuilderParams {
    #[serde(default = "default_number_of_items")]
    number_of_items: u64,
    #[serde(default = "default_probability")]
    probability: f64,
}

impl Default for BloomFilterIndexBuilderParams {
    fn default() -> Self {
        Self {
            number_of_items: *DEFAULT_NUMBER_OF_ITEMS,
            probability: *DEFAULT_PROBABILITY,
        }
    }
}

impl BloomFilterIndexBuilderParams {
    #[cfg(test)]
    fn new(number_of_items: u64, probability: f64) -> Self {
        Self {
            number_of_items,
            probability,
        }
    }

    fn from_file_metadata(metadata: &HashMap<String, String>) -> Self {
        Self {
            number_of_items: metadata
                .get(BLOOMFILTER_ITEM_META_KEY)
                .and_then(|value| value.parse().ok())
                .unwrap_or(*DEFAULT_NUMBER_OF_ITEMS),
            probability: metadata
                .get(BLOOMFILTER_PROBABILITY_META_KEY)
                .and_then(|value| value.parse().ok())
                .unwrap_or(*DEFAULT_PROBABILITY),
        }
    }
}

pub struct BloomFilterIndexBuilder {
    params: BloomFilterIndexBuilderParams,
    blocks: Vec<BloomFilterStatistics>,
    // None means "legacy index — null positions unknown"; Some means a complete bitmap.
    // write_index omits the null-bitmap global buffer when this is None, preserving the
    // legacy format so that downstream searches remain conservative.
    null_rows: Option<RowAddrTreeMap>,
}

impl BloomFilterIndexBuilder {
    pub fn try_new(params: BloomFilterIndexBuilderParams) -> Result<Self> {
        Ok(Self {
            params,
            blocks: Vec::new(),
            null_rows: None,
        })
    }

    /// Train the builder using the shared parallel zone trainer. The input stream is expected to
    /// contain the value column followed by `_rowaddr`, matching the order emitted by
    /// the scalar index training pipeline.
    pub async fn train(&mut self, batches_source: SendableRecordBatchStream) -> Result<()> {
        crate::resources::admission::check_unscoped_index_build("bloomfilter build")?;
        let params = self.params.clone();
        let trainer = ParallelZoneTrainer::new(
            move || BloomFilterProcessor::new(params.clone()),
            self.params.number_of_items,
        )?;
        let (blocks, null_rows) = trainer.train(batches_source).await?;
        self.blocks = blocks;
        self.null_rows = Some(null_rows);
        Ok(())
    }

    fn bloomfilter_stats_as_batch(
        fragment_ids: Vec<u64>,
        zone_starts: Vec<u64>,
        zone_lengths: Vec<u64>,
        has_nulls: Vec<bool>,
        binary_data: Vec<Vec<u8>>,
    ) -> Result<RecordBatch> {
        let fragment_ids = UInt64Array::from(fragment_ids);
        let zone_starts = UInt64Array::from(zone_starts);
        let zone_lengths = UInt64Array::from(zone_lengths);
        let has_nulls = arrow_array::BooleanArray::from(has_nulls);
        let bloom_filter_data = if binary_data.is_empty() {
            Arc::new(arrow_array::BinaryArray::new_null(0)) as ArrayRef
        } else {
            let binary_refs: Vec<Option<&[u8]>> = binary_data
                .iter()
                .map(|bytes| Some(bytes.as_slice()))
                .collect();
            Arc::new(arrow_array::BinaryArray::from_opt_vec(binary_refs)) as ArrayRef
        };

        let columns: Vec<ArrayRef> = vec![
            Arc::new(fragment_ids) as ArrayRef,
            Arc::new(zone_starts) as ArrayRef,
            Arc::new(zone_lengths) as ArrayRef,
            Arc::new(has_nulls) as ArrayRef,
            bloom_filter_data,
        ];

        Ok(RecordBatch::try_new(BLOOMFILTER_SCHEMA.clone(), columns)?)
    }

    /// Serialize the trained bloom filter zone statistics into an index file in
    /// `index_store`, returning the resulting [`IndexFile`]s.
    ///
    /// Zones are flushed as one or more record batches, each bounded by
    /// `MAX_BLOOMFILTER_ARRAY_LENGTH` serialized bytes so the underlying Arrow
    /// `BinaryArray` never overflows its `i32` offsets. Any optional null-row bitmap
    /// is persisted as a global buffer on the same [`IndexFile`] via [`IndexStore`].
    pub async fn write_index(self, index_store: &dyn IndexStore) -> Result<Vec<IndexFile>> {
        self.write_index_with_max_array_length(index_store, MAX_BLOOMFILTER_ARRAY_LENGTH)
            .await
    }

    async fn write_index_with_max_array_length(
        self,
        index_store: &dyn IndexStore,
        max_array_length: usize,
    ) -> Result<Vec<IndexFile>> {
        crate::resources::admission::check_unscoped_index_build("Bloom filter index write")?;
        let mut file_schema = BLOOMFILTER_SCHEMA.as_ref().clone();
        file_schema.metadata.insert(
            BLOOMFILTER_ITEM_META_KEY.to_string(),
            self.params.number_of_items.to_string(),
        );
        file_schema.metadata.insert(
            BLOOMFILTER_PROBABILITY_META_KEY.to_string(),
            self.params.probability.to_string(),
        );

        let index_file = index_store
            .new_index_file(BLOOMFILTER_FILENAME, Arc::new(file_schema))
            .await?;

        let mut writer = BloomFilterBatchWriter::new(index_file, max_array_length);
        for block in self.blocks {
            writer.emit(block).await?;
        }
        let bloomfilter_file = writer.finish(self.null_rows).await?;
        Ok(vec![bloomfilter_file])
    }
}

/// Buffers serialized bloom filter zone statistics and flushes them as record batches
/// to the index file, respecting the `max_array_length` limit.
struct BloomFilterBatchWriter {
    file: Box<dyn super::IndexWriter>,
    max_array_length: usize,
    fragment_ids: Vec<u64>,
    zone_starts: Vec<u64>,
    zone_lengths: Vec<u64>,
    has_nulls: Vec<bool>,
    bloom_filter_data: Vec<Vec<u8>>,
    current_bytes: usize,
    has_written: bool,
}

impl BloomFilterBatchWriter {
    fn new(file: Box<dyn super::IndexWriter>, max_array_length: usize) -> Self {
        Self {
            file,
            max_array_length,
            fragment_ids: Vec::new(),
            zone_starts: Vec::new(),
            zone_lengths: Vec::new(),
            has_nulls: Vec::new(),
            bloom_filter_data: Vec::new(),
            current_bytes: 0,
            has_written: false,
        }
    }

    async fn emit(&mut self, block: BloomFilterStatistics) -> Result<()> {
        let serialized_filter = block.bloom_filter.to_bytes();
        let serialized_len = serialized_filter.len();

        if serialized_len > self.max_array_length {
            return Err(Error::invalid_input(format!(
                "Serialized bloom filter size {} exceeds max supported batch bytes {}",
                serialized_len, self.max_array_length
            )));
        }

        let next_bytes = self
            .current_bytes
            .checked_add(serialized_len)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "Bloom filter batch size overflow when adding {} bytes to {} bytes",
                    serialized_len, self.current_bytes
                ))
            })?;

        if !self.bloom_filter_data.is_empty() && next_bytes > self.max_array_length {
            self.flush().await?;
        }

        self.fragment_ids.push(block.bound.fragment_id);
        self.zone_starts.push(block.bound.start);
        self.zone_lengths.push(block.bound.length as u64);
        self.has_nulls.push(block.has_null);
        self.bloom_filter_data.push(serialized_filter);
        self.current_bytes += serialized_len;
        Ok(())
    }

    async fn flush(&mut self) -> Result<()> {
        if self.bloom_filter_data.is_empty() {
            return Ok(());
        }

        let batch = BloomFilterIndexBuilder::bloomfilter_stats_as_batch(
            std::mem::take(&mut self.fragment_ids),
            std::mem::take(&mut self.zone_starts),
            std::mem::take(&mut self.zone_lengths),
            std::mem::take(&mut self.has_nulls),
            std::mem::take(&mut self.bloom_filter_data),
        )?;
        self.file.write_record_batch(batch).await?;
        self.current_bytes = 0;
        self.has_written = true;
        Ok(())
    }

    async fn finish(mut self, null_rows: Option<RowAddrTreeMap>) -> Result<IndexFile> {
        self.flush().await?;
        if !self.has_written {
            self.file
                .write_record_batch(BloomFilterIndexBuilder::bloomfilter_stats_as_batch(
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )?)
                .await?;
        }

        if let Some(null_rows) = null_rows {
            let mut null_bitmap_bytes = Vec::with_capacity(null_rows.serialized_size());
            null_rows.serialize_into(&mut null_bitmap_bytes)?;
            let null_bitmap_idx = self
                .file
                .add_global_buffer(bytes::Bytes::from(null_bitmap_bytes))
                .await?;
            self.file
                .finish_with_metadata(HashMap::from([(
                    NULL_BITMAP_META_KEY.to_string(),
                    null_bitmap_idx.to_string(),
                )]))
                .await
        } else {
            self.file.finish_with_metadata(HashMap::new()).await
        }
    }
}

/// Index-specific processor that inserts values into the split block Bloom filter.
struct BloomFilterProcessor {
    params: BloomFilterIndexBuilderParams,
    sbbf: Option<Sbbf>,
    statistics: Option<StatisticsAccumulator>,
}

impl BloomFilterProcessor {
    fn new(params: BloomFilterIndexBuilderParams) -> Result<Self> {
        let mut processor = Self {
            params,
            sbbf: None,
            statistics: None,
        };
        processor.reset()?;
        Ok(processor)
    }

    fn build_filter(params: &BloomFilterIndexBuilderParams) -> Result<Sbbf> {
        SbbfBuilder::new()
            .expected_items(params.number_of_items)
            .false_positive_probability(params.probability)
            .build()
            .map_err(|e| {
                Error::invalid_input_source(format!("Failed to build SBBF: {:?}", e).into())
            })
    }

    fn process_primitive_array<T>(sbbf: &mut Sbbf, array: &arrow_array::PrimitiveArray<T>) -> bool
    where
        T: arrow_array::ArrowPrimitiveType,
        T::Native: as_bytes::AsBytes,
    {
        let mut has_null = false;
        for i in 0..array.len() {
            if array.is_valid(i) {
                sbbf.insert(&array.value(i));
            } else {
                has_null = true;
            }
        }
        has_null
    }

    fn process_string_array(sbbf: &mut Sbbf, array: &arrow_array::StringArray) -> bool {
        let mut has_null = false;
        for i in 0..array.len() {
            if array.is_valid(i) {
                sbbf.insert(array.value(i));
            } else {
                has_null = true;
            }
        }
        has_null
    }

    fn process_large_string_array(sbbf: &mut Sbbf, array: &arrow_array::LargeStringArray) -> bool {
        let mut has_null = false;
        for i in 0..array.len() {
            if array.is_valid(i) {
                sbbf.insert(array.value(i));
            } else {
                has_null = true;
            }
        }
        has_null
    }

    fn process_binary_array(sbbf: &mut Sbbf, array: &arrow_array::BinaryArray) -> bool {
        let mut has_null = false;
        for i in 0..array.len() {
            if array.is_valid(i) {
                sbbf.insert(array.value(i));
            } else {
                has_null = true;
            }
        }
        has_null
    }

    fn process_large_binary_array(sbbf: &mut Sbbf, array: &arrow_array::LargeBinaryArray) -> bool {
        let mut has_null = false;
        for i in 0..array.len() {
            if array.is_valid(i) {
                sbbf.insert(array.value(i));
            } else {
                has_null = true;
            }
        }
        has_null
    }
}

impl ZoneProcessor for BloomFilterProcessor {
    type ZoneStatistics = BloomFilterStatistics;

    fn process_chunk(&mut self, array: &ArrayRef) -> Result<()> {
        let sbbf = self.sbbf.as_mut().ok_or_else(|| {
            Error::invalid_input("BloomFilterProcessor did not initialize bloom filter")
        })?;

        let statistics = self
            .statistics
            .get_or_insert_with(|| StatisticsAccumulator::new(array.data_type()));
        statistics.update(array)?;

        let has_null = match array.data_type() {
            // Signed integers
            DataType::Int8 => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::Int8Array>()
                    .unwrap();
                Self::process_primitive_array(sbbf, typed_array)
            }
            DataType::Int16 => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::Int16Array>()
                    .unwrap();
                Self::process_primitive_array(sbbf, typed_array)
            }
            DataType::Int32 => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::Int32Array>()
                    .unwrap();
                Self::process_primitive_array(sbbf, typed_array)
            }
            DataType::Int64 => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::Int64Array>()
                    .unwrap();
                Self::process_primitive_array(sbbf, typed_array)
            }
            // Unsigned integers
            DataType::UInt8 => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::UInt8Array>()
                    .unwrap();
                Self::process_primitive_array(sbbf, typed_array)
            }
            DataType::UInt16 => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::UInt16Array>()
                    .unwrap();
                Self::process_primitive_array(sbbf, typed_array)
            }
            DataType::UInt32 => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::UInt32Array>()
                    .unwrap();
                Self::process_primitive_array(sbbf, typed_array)
            }
            DataType::UInt64 => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::UInt64Array>()
                    .unwrap();
                Self::process_primitive_array(sbbf, typed_array)
            }
            // Floating point numbers
            DataType::Float32 => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::Float32Array>()
                    .unwrap();
                Self::process_primitive_array(sbbf, typed_array)
            }
            DataType::Float64 => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::Float64Array>()
                    .unwrap();
                Self::process_primitive_array(sbbf, typed_array)
            }
            // Date and time types (stored as i32 internally)
            DataType::Date32 => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::Date32Array>()
                    .unwrap();
                Self::process_primitive_array(sbbf, typed_array)
            }
            DataType::Time32(time_unit) => match time_unit {
                arrow_schema::TimeUnit::Second => {
                    let typed_array = array
                        .as_any()
                        .downcast_ref::<arrow_array::Time32SecondArray>()
                        .unwrap();
                    Self::process_primitive_array(sbbf, typed_array)
                }
                arrow_schema::TimeUnit::Millisecond => {
                    let typed_array = array
                        .as_any()
                        .downcast_ref::<arrow_array::Time32MillisecondArray>()
                        .unwrap();
                    Self::process_primitive_array(sbbf, typed_array)
                }
                _ => {
                    return Err(Error::invalid_input_source(
                        format!("Unsupported Time32 unit: {:?}", time_unit).into(),
                    ));
                }
            },
            // Date and time types (stored as i64 internally)
            DataType::Date64 => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::Date64Array>()
                    .unwrap();
                Self::process_primitive_array(sbbf, typed_array)
            }
            DataType::Time64(time_unit) => match time_unit {
                arrow_schema::TimeUnit::Microsecond => {
                    let typed_array = array
                        .as_any()
                        .downcast_ref::<arrow_array::Time64MicrosecondArray>()
                        .unwrap();
                    Self::process_primitive_array(sbbf, typed_array)
                }
                arrow_schema::TimeUnit::Nanosecond => {
                    let typed_array = array
                        .as_any()
                        .downcast_ref::<arrow_array::Time64NanosecondArray>()
                        .unwrap();
                    Self::process_primitive_array(sbbf, typed_array)
                }
                _ => {
                    return Err(Error::invalid_input_source(
                        format!("Unsupported Time64 unit: {:?}", time_unit).into(),
                    ));
                }
            },
            DataType::Timestamp(time_unit, _) => match time_unit {
                arrow_schema::TimeUnit::Second => {
                    let typed_array = array
                        .as_any()
                        .downcast_ref::<arrow_array::TimestampSecondArray>()
                        .unwrap();
                    Self::process_primitive_array(sbbf, typed_array)
                }
                arrow_schema::TimeUnit::Millisecond => {
                    let typed_array = array
                        .as_any()
                        .downcast_ref::<arrow_array::TimestampMillisecondArray>()
                        .unwrap();
                    Self::process_primitive_array(sbbf, typed_array)
                }
                arrow_schema::TimeUnit::Microsecond => {
                    let typed_array = array
                        .as_any()
                        .downcast_ref::<arrow_array::TimestampMicrosecondArray>()
                        .unwrap();
                    Self::process_primitive_array(sbbf, typed_array)
                }
                arrow_schema::TimeUnit::Nanosecond => {
                    let typed_array = array
                        .as_any()
                        .downcast_ref::<arrow_array::TimestampNanosecondArray>()
                        .unwrap();
                    Self::process_primitive_array(sbbf, typed_array)
                }
            },
            DataType::Utf8 => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::StringArray>()
                    .unwrap();
                Self::process_string_array(sbbf, typed_array)
            }
            DataType::LargeUtf8 => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::LargeStringArray>()
                    .unwrap();
                Self::process_large_string_array(sbbf, typed_array)
            }
            DataType::Binary => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::BinaryArray>()
                    .unwrap();
                Self::process_binary_array(sbbf, typed_array)
            }
            DataType::LargeBinary => {
                let typed_array = array
                    .as_any()
                    .downcast_ref::<arrow_array::LargeBinaryArray>()
                    .unwrap();
                Self::process_large_binary_array(sbbf, typed_array)
            }
            _ => {
                return Err(Error::invalid_input_source(
                    format!(
                        "Bloom filter does not support data type: {:?}",
                        array.data_type()
                    )
                    .into(),
                ));
            }
        };

        // Update the current zone's null tracking
        debug_assert_eq!(has_null, array.null_count() > 0);
        Ok(())
    }

    fn finish_zone(&mut self, bound: ZoneBound) -> Result<Self::ZoneStatistics> {
        let bloom_filter = self.sbbf.as_ref().ok_or_else(|| {
            Error::invalid_input("BloomFilterProcessor did not initialize bloom filter")
        })?;
        let has_null = self
            .statistics
            .as_ref()
            .map(|statistics| statistics.statistics().null_count > 0)
            .unwrap_or(false);
        Ok(BloomFilterStatistics {
            bound,
            has_null,
            bloom_filter: bloom_filter.clone(),
        })
    }

    fn reset(&mut self) -> Result<()> {
        self.sbbf = Some(Self::build_filter(&self.params)?);
        self.statistics = None;
        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct BloomFilterIndexPlugin;

impl BloomFilterIndexPlugin {
    async fn train_bloomfilter_index(
        batches_source: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        options: Option<BloomFilterIndexBuilderParams>,
        progress: &dyn crate::progress::IndexBuildProgress,
    ) -> Result<Vec<IndexFile>> {
        let mut builder = BloomFilterIndexBuilder::try_new(options.unwrap_or_default())?;

        progress.stage_start("train_zones", None, "rows").await?;
        builder.train(batches_source).await?;
        progress.stage_complete("train_zones").await?;

        progress
            .stage_start("write_bloomfilter_index", None, "files")
            .await?;
        let files = builder.write_index(index_store).await?;
        progress.stage_complete("write_bloomfilter_index").await?;
        Ok(files)
    }
}

#[async_trait]
impl BasicTrainer for BloomFilterIndexPlugin {
    fn new_training_request(
        &self,
        params: &str,
        field: &Field,
    ) -> Result<Box<dyn TrainingRequest>> {
        if field.data_type().is_nested() {
            return Err(Error::invalid_input_source(
                "A bloom filter index can only be created on a non-nested field.".into(),
            ));
        }

        // Check if the data type is supported by bloom filter
        match field.data_type() {
            // Signed integers
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            // Unsigned integers
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            // Floating point
            | DataType::Float32
            | DataType::Float64
            // String types
            | DataType::Utf8
            | DataType::LargeUtf8
            // Binary types
            | DataType::Binary
            | DataType::LargeBinary
            // Date and time types
            | DataType::Date32
            | DataType::Date64
            | DataType::Time32(_)
            | DataType::Time64(_)
            | DataType::Timestamp(_, _) => {
                // Type is supported, continue
            }
            _ => {
                return Err(Error::invalid_input_source(format!(
                    "Bloom filter index does not support data type: {:?}. Supported types: Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float32, Float64, Utf8, LargeUtf8, Binary, LargeBinary, Date32, Date64, Time32, Time64, Timestamp",
                    field.data_type()
                ).into()));
            }
        }

        let params = serde_json::from_str::<BloomFilterIndexBuilderParams>(params)?;

        Ok(Box::new(BloomFilterIndexTrainingRequest::new(params)))
    }

    async fn train_index(
        &self,
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        request: Box<dyn TrainingRequest>,
        _fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn crate::progress::IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("bloomfilter trainer")?;
        let request = (request as Box<dyn std::any::Any>)
            .downcast::<BloomFilterIndexTrainingRequest>()
            .map_err(|_| {
                Error::invalid_input_source(
                    "must provide training request created by new_training_request".into(),
                )
            })?;
        let files = Self::train_bloomfilter_index(
            data,
            index_store,
            Some(request.params),
            progress.as_ref(),
        )
        .await?;
        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pb::BloomFilterIndexDetails::default())
                .unwrap(),
            index_version: BLOOMFILTER_INDEX_VERSION,
            files,
        })
    }
}

#[async_trait]
impl ScalarIndexPlugin for BloomFilterIndexPlugin {
    fn can_remap(&self, _details: &prost_types::Any) -> Result<bool> {
        Ok(false)
    }

    fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
        Some(self)
    }

    fn provides_exact_answer(&self) -> bool {
        false
    }

    fn current_minor_version(
        &self,
        _index_version: u32,
        _index_details: &prost_types::Any,
    ) -> Option<u32> {
        Some(0)
    }

    fn version(&self) -> u32 {
        BLOOMFILTER_INDEX_VERSION
    }

    fn name(&self) -> &str {
        "BloomFilter"
    }

    fn supports_fragment_pruning(&self) -> bool {
        true
    }

    fn query_domain_recovery_support(&self, _index_details: &prost_types::Any) -> Option<bool> {
        Some(false)
    }

    fn new_query_parser(
        &self,
        index_name: String,
        _index_details: &prost_types::Any,
    ) -> Option<Box<dyn ScalarQueryParser>> {
        Some(Box::new(BloomFilterQueryParser::new(
            index_name,
            self.name().to_string(),
            true,
        )))
    }

    async fn load_index(
        &self,
        index_store: Arc<dyn IndexStore>,
        _index_details: &prost_types::Any,
        _index_version: u32,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        Ok(
            BloomFilterIndex::load(index_store, frag_reuse_index, cache).await?
                as Arc<dyn ScalarIndex>,
        )
    }

    fn supports_batch_row_id_remapping(&self) -> bool {
        true
    }

    fn row_address_version(&self) -> Option<u32> {
        Some(0)
    }

    fn supports_merge(&self) -> bool {
        true
    }

    fn old_data_address_domain(&self, _reference_index: &dyn ScalarIndex) -> bool {
        true
    }

    async fn load_index_with_remapping(
        &self,
        index_store: Arc<dyn IndexStore>,
        _index_details: &prost_types::Any,
        _index_version: u32,
        frag_reuse_index: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        Ok(
            BloomFilterIndex::load_with_remapping(index_store, frag_reuse_index, cache).await?
                as Arc<dyn ScalarIndex>,
        )
    }

    async fn get_from_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        let Some(entry) = cache.get_unsized_with_key(&ScalarIndexCacheKey).await else {
            return Ok(None);
        };
        let cached = entry.index();
        let bf = cached
            .as_any()
            .downcast_ref::<BloomFilterIndex>()
            .ok_or_else(|| Error::internal("cached BloomFilter index has an unexpected type"))?;
        Ok(Some(
            Arc::new(bf.rebind_for_request(index_store, frag_reuse_index, None, Some(cache)))
                as Arc<dyn ScalarIndex>,
        ))
    }

    async fn get_or_insert_in_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
        load: ScalarIndexLoad<'_>,
    ) -> Result<Arc<dyn ScalarIndex>> {
        // Rebinds even for the same storage binding, because every request's
        // store has its own scheduler.
        if let Some(index) = self
            .get_from_cache(index_store.clone(), frag_reuse_index.clone(), cache)
            .await?
        {
            return Ok(index);
        }
        let rebind_store = index_store.clone();
        single_flight_store_bound_open_with_snapshot(
            index_store,
            cache,
            load,
            |index| async move {
                let bf = index
                    .as_any()
                    .downcast_ref::<BloomFilterIndex>()
                    .ok_or_else(|| {
                        Error::internal("cached BloomFilter index has an unexpected type")
                    })?;
                Ok(Some(Arc::new(bf.rebind_for_request(
                    rebind_store,
                    frag_reuse_index,
                    None,
                    Some(cache),
                )) as Arc<dyn ScalarIndex>))
            },
            |index| self.cache_snapshot(index),
        )
        .await
    }

    async fn put_in_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        cache: &LanceCache,
        index: Arc<dyn ScalarIndex>,
    ) -> Result<()> {
        let snapshot = self.cache_snapshot(index.as_ref())?;
        cache
            .insert_unsized_with_key(
                &ScalarIndexCacheKey,
                Arc::new(StoreBoundScalarIndexCacheEntry::with_snapshot(
                    index_store,
                    index,
                    snapshot,
                    cache,
                )),
            )
            .await;
        Ok(())
    }

    fn cache_snapshot(&self, index: &dyn ScalarIndex) -> Result<Option<Arc<dyn ScalarIndex>>> {
        let bf = index
            .as_any()
            .downcast_ref::<BloomFilterIndex>()
            .ok_or_else(|| Error::internal("cached BloomFilter index has an unexpected type"))?;
        Ok(bf
            .cache_snapshot_state()
            .map(|snap| Arc::new(snap) as Arc<dyn ScalarIndex>))
    }

    fn rebind_with_remapping(
        &self,
        index: &dyn ScalarIndex,
        index_store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        let bf = index
            .as_any()
            .downcast_ref::<BloomFilterIndex>()
            .ok_or_else(|| Error::internal("cached BloomFilter index has an unexpected type"))?;
        Ok(Some(
            Arc::new(bf.rebind_for_request(index_store, None, remapping, None))
                as Arc<dyn ScalarIndex>,
        ))
    }

    fn rebind_with_remapping_and_cache(
        &self,
        index: &dyn ScalarIndex,
        index_store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        let bf = index
            .as_any()
            .downcast_ref::<BloomFilterIndex>()
            .ok_or_else(|| Error::internal("cached BloomFilter index has an unexpected type"))?;
        Ok(Some(
            Arc::new(bf.rebind_for_request(index_store, None, remapping, Some(cache)))
                as Arc<dyn ScalarIndex>,
        ))
    }

    async fn load_statistics(
        &self,
        _index_store: Arc<dyn IndexStore>,
        _index_details: &prost_types::Any,
    ) -> Result<Option<serde_json::Value>> {
        Ok(None)
    }
}

#[derive(Debug)]
pub struct BloomFilterIndexTrainingRequest {
    pub params: BloomFilterIndexBuilderParams,
    pub criteria: TrainingCriteria,
}

impl BloomFilterIndexTrainingRequest {
    pub fn new(params: BloomFilterIndexBuilderParams) -> Self {
        Self {
            params,
            criteria: TrainingCriteria::new(TrainingOrdering::Addresses).with_row_addr(),
        }
    }
}

impl TrainingRequest for BloomFilterIndexTrainingRequest {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn criteria(&self) -> &TrainingCriteria {
        &self.criteria
    }
}

#[cfg(test)]
mod tests {
    use super::BloomFilterProbe;
    use crate::frag_reuse::{FragReuseIndex, FragReuseIndexDetails, FragReuseIndexHandle};
    use crate::progress::NoopIndexBuildProgress;
    use crate::scalar::registry::VALUE_COLUMN_NAME;
    use std::collections::HashMap;
    use std::sync::Arc;

    use crate::scalar::bloomfilter::BloomFilterIndexPlugin;
    use arrow_array::{RecordBatch, UInt64Array, record_batch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_common::ScalarValue;
    use datafusion_execution::SendableRecordBatchStream;
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use futures::{StreamExt, stream};
    use lance_core::deepsize::DeepSizeOf;
    use lance_core::utils::address::RowAddress;
    use lance_core::{Error, ROW_ADDR, cache::LanceCache, utils::tempfile::TempObjDir};
    use lance_index_core::remapping::BatchRowIdRemapper;
    use lance_io::storage::Storage;
    use lance_select::RowAddrTreeMap;
    use rstest::rstest;

    use crate::scalar::{
        BloomFilterQuery, CreatedIndex, IndexStore, OldIndexDataFilter, ScalarIndex, SearchResult,
        bloomfilter::{
            BloomFilterFileInfo, BloomFilterIndex, BloomFilterIndexBuilder,
            BloomFilterIndexBuilderParams, BloomFilterProcessor, BloomFilterStatistics, ZoneBound,
            merge_bloomfilter_indices, merge_bloomfilter_indices_with_new_data,
            read_bloomfilter_file_info, read_bloomfilter_zone_fragments,
        },
        lance_format::LanceIndexStore,
    };
    use lance_core::utils::bloomfilter::sbbf::Sbbf;

    use crate::Index; // Import Index trait to access calculate_included_frags
    use crate::metrics::NoOpMetricsCollector;
    use roaring::RoaringBitmap; // Import RoaringBitmap for the test

    // Adds a _rowaddr column emulating each batch as a new fragment
    fn add_row_addr(stream: SendableRecordBatchStream) -> SendableRecordBatchStream {
        let schema = stream.schema();
        let schema_with_row_addr = Arc::new(Schema::new(vec![
            schema.field(0).clone(),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let schema = schema_with_row_addr.clone();
        let stream = stream.enumerate().map(move |(frag_id, batch)| {
            let batch = batch.unwrap();
            let row_addr = Arc::new(UInt64Array::from_iter_values(
                (0..batch.num_rows() as u64).map(|off| off + ((frag_id as u64) << 32)),
            ));
            Ok(RecordBatch::try_new(
                schema_with_row_addr.clone(),
                vec![batch.column(0).clone(), row_addr],
            )?)
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }

    #[tokio::test]
    async fn test_empty_bloomfilter_index() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let data = arrow_array::Int32Array::from(Vec::<i32>::new());
        let schema = Arc::new(Schema::new(vec![Field::new(
            VALUE_COLUMN_NAME,
            DataType::Int32,
            false,
        )]));
        let data = RecordBatch::try_new(schema.clone(), vec![Arc::new(data)]).unwrap();

        let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let data_stream = add_row_addr(data_stream);

        BloomFilterIndexPlugin::train_bloomfilter_index(
            data_stream,
            test_store.as_ref(),
            None,
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        log::debug!("Successfully wrote the index file");

        // Read the index file back and check its contents
        let index = BloomFilterIndex::load(test_store.clone(), None, &LanceCache::no_cache())
            .await
            .expect("Failed to load BloomFilterIndex");
        assert_eq!(index.num_zones(), 0);
        assert_eq!(index.number_of_items, 8192);
        assert_eq!(index.probability, 0.00057); // Default probability

        // Equals query: null (should match nothing, as there are no nulls in empty index)
        let query = BloomFilterQuery::Equals(ScalarValue::Int32(None));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        assert_eq!(result, SearchResult::at_most(RowAddrTreeMap::new()));
    }

    #[tokio::test]
    async fn test_basic_bloomfilter_index() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let data = arrow_array::Int32Array::from_iter_values(0..100);
        let schema = Arc::new(Schema::new(vec![Field::new(
            VALUE_COLUMN_NAME,
            DataType::Int32,
            false,
        )]));
        let data = RecordBatch::try_new(schema.clone(), vec![Arc::new(data)]).unwrap();
        let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let data_stream = add_row_addr(data_stream);

        BloomFilterIndexPlugin::train_bloomfilter_index(
            data_stream,
            test_store.as_ref(),
            Some(BloomFilterIndexBuilderParams::new(100, 0.01)), // ~1% false positive rate
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        log::debug!("Successfully wrote the index file");

        // Read the index file back and check its contents
        let index = BloomFilterIndex::load(test_store.clone(), None, &LanceCache::no_cache())
            .await
            .expect("Failed to load BloomFilterIndex");

        let (zones, _) = index.materialize_for_test().await;
        assert_eq!(zones.len(), 1);
        assert_eq!(index.number_of_items, 100);
        assert_eq!(index.probability, 0.01);

        // Check that we have one zone (since 100 items fit exactly in one zone of size 100)
        assert_eq!(zones[0].bound.fragment_id, 0u64);
        assert_eq!(zones[0].bound.start, 0u64);
        assert_eq!(zones[0].bound.length, 100);

        // Test search functionality
        // The bloom filter should work correctly and find the value
        let query = BloomFilterQuery::Equals(ScalarValue::Int32(Some(50)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should match the block since value 50 is in the range [0, 100)
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(0..100);
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for a value that shouldn't exist
        let query = BloomFilterQuery::Equals(ScalarValue::Int32(Some(500))); // Value not in [0, 100)
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should return empty result since bloom filter correctly filters out this value
        assert_eq!(result, SearchResult::at_most(RowAddrTreeMap::new()));

        // Test calculate_included_frags
        assert_eq!(
            index.calculate_included_frags().await.unwrap(),
            RoaringBitmap::from_iter(0..1)
        );
    }

    #[tokio::test]
    async fn test_multiple_fragments_bloomfilter() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let schema = Arc::new(Schema::new(vec![Field::new(
            VALUE_COLUMN_NAME,
            DataType::Int64,
            false,
        )]));

        // Create multiple fragments with data
        // Fragment 0: values 0-99
        let fragment0_data = arrow_array::Int64Array::from_iter_values(0..100);
        let fragment0_batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(fragment0_data)]).unwrap();

        // Fragment 1: values 100-199
        let fragment1_data = arrow_array::Int64Array::from_iter_values(100..200);
        let fragment1_batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(fragment1_data)]).unwrap();

        // Create a stream with multiple batches (fragments)
        let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema.clone(),
            stream::iter(vec![
                Ok(fragment0_batch.clone()),
                Ok(fragment1_batch.clone()),
            ]),
        ));
        let data_stream = add_row_addr(data_stream);

        BloomFilterIndexPlugin::train_bloomfilter_index(
            data_stream,
            test_store.as_ref(),
            Some(BloomFilterIndexBuilderParams::new(50, 0.05)), // ~5% false positive rate
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        // Read the index file back and check its contents
        let index = BloomFilterIndex::load(test_store.clone(), None, &LanceCache::no_cache())
            .await
            .expect("Failed to load BloomFilterIndex");

        // Should have 4 zones total (2 zones per fragment)
        let (zones, _) = index.materialize_for_test().await;
        assert_eq!(zones.len(), 4);

        // Check fragment 0 zones
        assert_eq!(zones[0].bound.fragment_id, 0u64);
        assert_eq!(zones[0].bound.start, 0u64);
        assert_eq!(zones[0].bound.length, 50);

        assert_eq!(zones[1].bound.fragment_id, 0u64);
        assert_eq!(zones[1].bound.start, 50u64);
        assert_eq!(zones[1].bound.length, 50);

        // Check fragment 1 zones
        assert_eq!(zones[2].bound.fragment_id, 1u64);
        assert_eq!(zones[2].bound.start, 0u64);
        assert_eq!(zones[2].bound.length, 50);

        assert_eq!(zones[3].bound.fragment_id, 1u64);
        assert_eq!(zones[3].bound.start, 50u64);
        assert_eq!(zones[3].bound.length, 50);

        // Test search functionality
        let query = BloomFilterQuery::Equals(ScalarValue::Int64(Some(150)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should only match fragment 1 blocks since bloom filter correctly filters
        // Value 150 is only in fragment 1 (values 100-199), not in fragment 0 (values 0-99)
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range((1u64 << 32) + 50..((1u64 << 32) + 100)); // Only the block containing 150
        assert_eq!(result, SearchResult::at_most(expected));

        // Test calculate_included_frags
        assert_eq!(
            index.calculate_included_frags().await.unwrap(),
            RoaringBitmap::from_iter(0..2)
        );
    }

    #[tokio::test]
    async fn test_nan_bloomfilter_index() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Create deterministic data with NaN values
        // Pattern: [1.0, 2.0, NaN, 3.0, 4.0, 5.0, NaN, 6.0, 7.0, 8.0, ...]
        let mut values = Vec::new();
        for i in 0..500 {
            if i % 5 == 2 {
                values.push(f32::NAN);
            } else {
                values.push(i as f32);
            }
        }

        let float_data = arrow_array::Float32Array::from(values);
        let schema = Arc::new(Schema::new(vec![Field::new(
            VALUE_COLUMN_NAME,
            DataType::Float32,
            true,
        )]));
        let data =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(float_data.clone())]).unwrap();
        let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let data_stream = add_row_addr(data_stream);

        BloomFilterIndexPlugin::train_bloomfilter_index(
            data_stream,
            test_store.as_ref(),
            Some(BloomFilterIndexBuilderParams::new(100, 0.01)), // ~1% false positive rate
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        // Load the index
        let index = BloomFilterIndex::load(test_store.clone(), None, &LanceCache::no_cache())
            .await
            .expect("Failed to load BloomFilterIndex");

        // Should have 5 zones since we have 500 rows and zone size is 100
        assert_eq!(index.num_zones(), 5);

        // Test search for NaN values using Equals with NaN
        let query = BloomFilterQuery::Equals(ScalarValue::Float32(Some(f32::NAN)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should match all blocks since they all contain NaN values
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(0..500); // All rows since NaN is in every block
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for a specific finite value that exists in the data
        let query = BloomFilterQuery::Equals(ScalarValue::Float32(Some(5.0)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should match only the first block since 5.0 only exists in rows 0-99
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(0..100);
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for a value that doesn't exist but is within expected range
        let query = BloomFilterQuery::Equals(ScalarValue::Float32(Some(250.0)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should match the third block since 250.0 would be in that range if it existed
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(200..300);
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for a value way outside the range
        let query = BloomFilterQuery::Equals(ScalarValue::Float32(Some(10000.0)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should return empty since bloom filter correctly filters out this value
        assert_eq!(result, SearchResult::at_most(RowAddrTreeMap::new()));

        // Test IsIn query with NaN and finite values
        let query = BloomFilterQuery::IsIn(Arc::new(arrow_array::Float32Array::from(vec![
            f32::NAN,
            5.0,
            150.0, // This value exists in the second block
        ])));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should match all blocks since they all contain NaN values
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(0..500);
        assert_eq!(result, SearchResult::at_most(expected));
    }

    #[tokio::test]
    async fn test_complex_bloomfilter_index() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Create data that will produce multiple blocks
        let data_size = 10000;
        let data = arrow_array::Int64Array::from_iter_values(0..data_size as i64);
        let schema = Arc::new(Schema::new(vec![Field::new(
            VALUE_COLUMN_NAME,
            DataType::Int64,
            false,
        )]));
        let data = RecordBatch::try_new(schema.clone(), vec![Arc::new(data)]).unwrap();
        let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let data_stream = add_row_addr(data_stream);

        BloomFilterIndexPlugin::train_bloomfilter_index(
            data_stream,
            test_store.as_ref(),
            Some(BloomFilterIndexBuilderParams::new(1000, 0.001)), // 10 blocks total
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        // Load the index
        let index = BloomFilterIndex::load(test_store.clone(), None, &LanceCache::no_cache())
            .await
            .expect("Failed to load BloomFilterIndex");

        // Should have 10 zones since we have 10000 rows and zone size is 1000
        let (zones, _) = index.materialize_for_test().await;
        assert_eq!(zones.len(), 10);
        assert_eq!(index.number_of_items, 1000);
        assert_eq!(index.probability, 0.001);

        // Verify zone structure
        for (i, block) in zones.iter().enumerate() {
            assert_eq!(block.bound.fragment_id, 0u64);
            assert_eq!(block.bound.start, (i * 1000) as u64);
            assert_eq!(block.bound.length, 1000);
            // Check that the bloom filter has some data (non-zero bytes when serialized)
            assert!(!block.bloom_filter.to_bytes().is_empty());
        }

        // Test search for a value in a specific zone
        let query = BloomFilterQuery::Equals(ScalarValue::Int64(Some(2500))); // In zone 2 (2000-2999)
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should match zone 2
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(2000..3000);
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for a value way outside the range
        let query = BloomFilterQuery::Equals(ScalarValue::Int64(Some(50000)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should return empty since bloom filter correctly filters out this value
        assert_eq!(result, SearchResult::at_most(RowAddrTreeMap::new()));

        // Test IsIn query with values from different zones
        let query = BloomFilterQuery::IsIn(Arc::new(arrow_array::Int64Array::from(vec![
            500,   // Zone 0 (0-999)
            2500,  // Zone 2 (2000-2999)
            7500,  // Zone 7 (7000-7999)
            50000, // Not in any zone
        ])));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should match zones 0, 2, and 7
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(0..1000); // Zone 0
        expected.insert_range(2000..3000); // Zone 2
        expected.insert_range(7000..8000); // Zone 7
        assert_eq!(result, SearchResult::at_most(expected));

        // Test calculate_included_frags
        assert_eq!(
            index.calculate_included_frags().await.unwrap(),
            RoaringBitmap::from_iter(0..1)
        );
    }

    #[tokio::test]
    async fn test_string_bloomfilter_index() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Create string data
        let string_values: Vec<String> = (0..200).map(|i| format!("value_{:03}", i)).collect();
        let string_data = arrow_array::StringArray::from_iter_values(string_values.iter());
        let schema = Arc::new(Schema::new(vec![Field::new(
            VALUE_COLUMN_NAME,
            DataType::Utf8,
            false,
        )]));
        let data = RecordBatch::try_new(schema.clone(), vec![Arc::new(string_data)]).unwrap();
        let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let data_stream = add_row_addr(data_stream);

        BloomFilterIndexPlugin::train_bloomfilter_index(
            data_stream,
            test_store.as_ref(),
            Some(BloomFilterIndexBuilderParams::new(100, 0.01)), // ~1% false positive rate
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        // Load the index
        let index = BloomFilterIndex::load(test_store.clone(), None, &LanceCache::no_cache())
            .await
            .expect("Failed to load BloomFilterIndex");

        // Should have 2 zones since we have 200 rows and zone size is 100
        assert_eq!(index.num_zones(), 2);

        // Test search for a value in the first zone
        let query = BloomFilterQuery::Equals(ScalarValue::Utf8(Some("value_050".to_string())));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should match the first zone
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(0..100);
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for a value in the second zone
        let query = BloomFilterQuery::Equals(ScalarValue::Utf8(Some("value_150".to_string())));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should match the second zone
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(100..200);
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for a value that doesn't exist
        let query =
            BloomFilterQuery::Equals(ScalarValue::Utf8(Some("nonexistent_value".to_string())));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should return empty since bloom filter correctly filters out this value
        assert_eq!(result, SearchResult::at_most(RowAddrTreeMap::new()));

        // Test IsIn query with string values
        let query = BloomFilterQuery::IsIn(Arc::new(arrow_array::StringArray::from(vec![
            "value_025",   // First zone
            "value_175",   // Second zone
            "nonexistent", // Not present
        ])));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should match both zones
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(0..200);
        assert_eq!(result, SearchResult::at_most(expected));
    }

    #[tokio::test]
    async fn test_binary_bloomfilter_index() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Create binary data
        let binary_values: Vec<Vec<u8>> = (0..100)
            .map(|i| vec![i as u8, (i + 1) as u8, (i + 2) as u8])
            .collect();
        let binary_data = arrow_array::BinaryArray::from_iter_values(binary_values.iter());
        let schema = Arc::new(Schema::new(vec![Field::new(
            VALUE_COLUMN_NAME,
            DataType::Binary,
            false,
        )]));
        let data = RecordBatch::try_new(schema.clone(), vec![Arc::new(binary_data)]).unwrap();
        let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let data_stream = add_row_addr(data_stream);

        BloomFilterIndexPlugin::train_bloomfilter_index(
            data_stream,
            test_store.as_ref(),
            Some(BloomFilterIndexBuilderParams::new(50, 0.05)),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        // Load the index
        let index = BloomFilterIndex::load(test_store.clone(), None, &LanceCache::no_cache())
            .await
            .expect("Failed to load BloomFilterIndex");

        // Should have 2 zones since we have 100 rows and zone size is 50
        assert_eq!(index.num_zones(), 2);

        // Test search for a value in the first zone
        let query = BloomFilterQuery::Equals(ScalarValue::Binary(Some(vec![25, 26, 27])));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should match the first zone
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(0..50);
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for a value in the second zone
        let query = BloomFilterQuery::Equals(ScalarValue::Binary(Some(vec![75, 76, 77])));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should match the second zone
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(50..100);
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for a value that doesn't exist
        let query = BloomFilterQuery::Equals(ScalarValue::Binary(Some(vec![255, 254, 253])));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should return empty since bloom filter correctly filters out this value
        assert_eq!(result, SearchResult::at_most(RowAddrTreeMap::new()));
    }

    #[tokio::test]
    async fn test_large_data_types_bloomfilter_index() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Test LargeUtf8 data type
        let large_string_values: Vec<String> =
            (0..100).map(|i| format!("large_value_{:05}", i)).collect();
        let large_string_data =
            arrow_array::LargeStringArray::from_iter_values(large_string_values.iter());
        let schema = Arc::new(Schema::new(vec![Field::new(
            VALUE_COLUMN_NAME,
            DataType::LargeUtf8,
            false,
        )]));
        let data = RecordBatch::try_new(schema.clone(), vec![Arc::new(large_string_data)]).unwrap();
        let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let data_stream = add_row_addr(data_stream);

        BloomFilterIndexPlugin::train_bloomfilter_index(
            data_stream,
            test_store.as_ref(),
            Some(BloomFilterIndexBuilderParams::new(50, 0.05)),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        // Load the index
        let index = BloomFilterIndex::load(test_store.clone(), None, &LanceCache::no_cache())
            .await
            .expect("Failed to load BloomFilterIndex");

        assert_eq!(index.num_zones(), 2);

        // Test search functionality
        let query = BloomFilterQuery::Equals(ScalarValue::LargeUtf8(Some(
            "large_value_00025".to_string(),
        )));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should match the first zone
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(0..50);
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for a value that doesn't exist
        let query = BloomFilterQuery::Equals(ScalarValue::LargeUtf8(Some(
            "nonexistent_large_value".to_string(),
        )));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Should return empty since bloom filter correctly filters out this value
        assert_eq!(result, SearchResult::at_most(RowAddrTreeMap::new()));
    }

    #[tokio::test]
    async fn test_timestamp_bloomfilter_index() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Test Date32 (days since Unix epoch)
        let date32_values: Vec<i32> = (0..100).collect(); // Days since Unix epoch
        let date32_data = arrow_array::Date32Array::from(date32_values.clone());
        let schema = Arc::new(Schema::new(vec![Field::new(
            VALUE_COLUMN_NAME,
            DataType::Date32,
            false,
        )]));
        let data = RecordBatch::try_new(schema.clone(), vec![Arc::new(date32_data)]).unwrap();
        let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let data_stream = add_row_addr(data_stream);

        BloomFilterIndexPlugin::train_bloomfilter_index(
            data_stream,
            test_store.as_ref(),
            Some(BloomFilterIndexBuilderParams::new(50, 0.01)),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        // Load the Date32 index
        let index = BloomFilterIndex::load(test_store.clone(), None, &LanceCache::no_cache())
            .await
            .expect("Failed to load Date32 BloomFilterIndex");

        assert_eq!(index.num_zones(), 2); // 100 rows, zone size 50

        // Test search for Date32 value in first zone
        let query = BloomFilterQuery::Equals(ScalarValue::Date32(Some(25)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(0..50);
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for Date32 value in second zone
        let query = BloomFilterQuery::Equals(ScalarValue::Date32(Some(75)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(50..100);
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for Date32 value that doesn't exist
        let query = BloomFilterQuery::Equals(ScalarValue::Date32(Some(500)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        assert_eq!(result, SearchResult::at_most(RowAddrTreeMap::new()));
    }

    #[tokio::test]
    async fn test_timestamp_types_bloomfilter_index() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Test Timestamp with nanosecond precision - use simple incrementing values
        let timestamp_values: Vec<i64> = (0..100).map(|i| 1_000_000_000i64 + (i as i64)).collect();

        let timestamp_data = arrow_array::TimestampNanosecondArray::from(timestamp_values.clone());
        let schema = Arc::new(Schema::new(vec![Field::new(
            VALUE_COLUMN_NAME,
            DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, None),
            false,
        )]));
        let data = RecordBatch::try_new(schema.clone(), vec![Arc::new(timestamp_data)]).unwrap();
        let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let data_stream = add_row_addr(data_stream);

        BloomFilterIndexPlugin::train_bloomfilter_index(
            data_stream,
            test_store.as_ref(),
            Some(BloomFilterIndexBuilderParams::new(50, 0.01)),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        // Load the Timestamp index
        let index = BloomFilterIndex::load(test_store.clone(), None, &LanceCache::no_cache())
            .await
            .expect("Failed to load Timestamp BloomFilterIndex");

        assert_eq!(index.num_zones(), 2); // 100 rows, zone size 50

        // Test search for Timestamp value in first zone
        let first_timestamp = timestamp_values[25];
        let query = BloomFilterQuery::Equals(ScalarValue::TimestampNanosecond(
            Some(first_timestamp),
            None,
        ));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(0..50);
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for Timestamp value in second zone
        let second_timestamp = timestamp_values[75];
        let query = BloomFilterQuery::Equals(ScalarValue::TimestampNanosecond(
            Some(second_timestamp),
            None,
        ));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(50..100);
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for Timestamp value that doesn't exist
        let query =
            BloomFilterQuery::Equals(ScalarValue::TimestampNanosecond(Some(999_999_999i64), None));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        assert_eq!(result, SearchResult::at_most(RowAddrTreeMap::new()));

        // Test IsIn query with multiple timestamp values
        let query =
            BloomFilterQuery::IsIn(Arc::new(arrow_array::TimestampNanosecondArray::from(vec![
                timestamp_values[10], // First zone
                timestamp_values[85], // Second zone
                999_999_999i64,       // Not present
            ])));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(0..100); // Should match both zones
        assert_eq!(result, SearchResult::at_most(expected));
    }

    #[tokio::test]
    async fn test_time_types_bloomfilter_index() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Test Time64 with microsecond precision (stored as i64)
        let time_values: Vec<i64> = (0..100)
            .map(|i| (i as i64) * 3_600_000_000) // Hours in microseconds
            .collect();

        let time_data = arrow_array::Time64MicrosecondArray::from(time_values.clone());
        let schema = Arc::new(Schema::new(vec![Field::new(
            VALUE_COLUMN_NAME,
            DataType::Time64(arrow_schema::TimeUnit::Microsecond),
            false,
        )]));
        let data = RecordBatch::try_new(schema.clone(), vec![Arc::new(time_data)]).unwrap();
        let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let data_stream = add_row_addr(data_stream);

        BloomFilterIndexPlugin::train_bloomfilter_index(
            data_stream,
            test_store.as_ref(),
            Some(BloomFilterIndexBuilderParams::new(25, 0.05)),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        // Load the Time64 index
        let index = BloomFilterIndex::load(test_store.clone(), None, &LanceCache::no_cache())
            .await
            .expect("Failed to load Time64 BloomFilterIndex");

        assert_eq!(index.num_zones(), 4); // 100 rows, zone size 25

        // Test search for Time64 value in first zone
        let first_time = time_values[10];
        let query = BloomFilterQuery::Equals(ScalarValue::Time64Microsecond(Some(first_time)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(0..25);
        assert_eq!(result, SearchResult::at_most(expected));

        // Test search for Time64 value that doesn't exist
        let query = BloomFilterQuery::Equals(ScalarValue::Time64Microsecond(Some(999_999_999i64)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        assert_eq!(result, SearchResult::at_most(RowAddrTreeMap::new()));
    }

    #[tokio::test]
    async fn test_bloomfilter_supported_operations() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let data = arrow_array::Int32Array::from_iter_values(0..1000);
        let schema = Arc::new(Schema::new(vec![Field::new(
            VALUE_COLUMN_NAME,
            DataType::Int32,
            false,
        )]));
        let data = RecordBatch::try_new(schema.clone(), vec![Arc::new(data)]).unwrap();
        let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let data_stream = add_row_addr(data_stream);

        BloomFilterIndexPlugin::train_bloomfilter_index(
            data_stream,
            test_store.as_ref(),
            Some(BloomFilterIndexBuilderParams::new(250, 0.01)), // 4 zones total
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        // Load the index
        let index = BloomFilterIndex::load(test_store.clone(), None, &LanceCache::no_cache())
            .await
            .expect("Failed to load BloomFilterIndex");

        assert_eq!(index.num_zones(), 4);

        // Test that bloom filters support the operations they are designed for
        // Test a specific equality query
        let query = BloomFilterQuery::Equals(ScalarValue::Int32(Some(500)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(500..750); // Should match the zone containing 500
        assert_eq!(result, SearchResult::at_most(expected));

        // Test IsNull query (no nulls in data, should return exact empty set)
        let query = BloomFilterQuery::IsNull();
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        assert_eq!(result, SearchResult::exact(RowAddrTreeMap::new()));

        // Test IsIn query
        let query = BloomFilterQuery::IsIn(Arc::new(arrow_array::Int32Array::from(vec![100, 600])));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        let mut expected = RowAddrTreeMap::new();
        expected.insert_range(0..250); // Zone containing 100
        expected.insert_range(500..750); // Zone containing 600
        assert_eq!(result, SearchResult::at_most(expected));
    }

    #[tokio::test]
    async fn test_bloomfilter_null_handling_in_queries() {
        // Test that bloomfilter index correctly returns null_list for queries
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Create test data: [0, 5, null]
        let batch = record_batch!(
            (VALUE_COLUMN_NAME, Int64, [Some(0), Some(5), None]),
            (ROW_ADDR, UInt64, [0, 1, 2])
        )
        .unwrap();
        let schema = batch.schema();
        let stream = stream::once(async move { Ok(batch) });
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));

        // Train and write the bloomfilter index
        BloomFilterIndexPlugin::train_bloomfilter_index(
            stream,
            store.as_ref(),
            None,
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        let cache = LanceCache::with_capacity(1024 * 1024);
        let index = BloomFilterIndex::load(store.clone(), None, &cache)
            .await
            .unwrap();

        // Test 1: Search for value 5 - bloomfilter should return at_most with all rows
        // Like ZoneMap, BloomFilter returns AtMost (superset) and includes nulls
        let query = BloomFilterQuery::Equals(ScalarValue::Int64(Some(5)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        match result {
            SearchResult::AtMost(row_addrs) => {
                // Bloomfilter returns all rows in the zone including nulls
                let all_rows: Vec<u64> = row_addrs
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert_eq!(
                    all_rows,
                    vec![0, 1, 2],
                    "Should return all rows (including nulls) since BloomFilter is inexact"
                );

                // For AtMost results, nulls are included in the superset
            }
            _ => panic!("Expected AtMost search result from bloomfilter"),
        }

        // Test 2: IsIn query - should also return all rows
        let query = BloomFilterQuery::IsIn(Arc::new(arrow_array::Int64Array::from(vec![0, 10])));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        match result {
            SearchResult::AtMost(row_addrs) => {
                let all_rows: Vec<u64> = row_addrs
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert_eq!(
                    all_rows,
                    vec![0, 1, 2],
                    "Should return all rows in zone as possible matches"
                );
            }
            _ => panic!("Expected AtMost search result from bloomfilter"),
        }
        let (zones, _) = index.materialize_for_test().await;
        let block = &zones[0];
        let empty = BloomFilterQuery::IsIn(arrow_array::new_empty_array(&DataType::Int64));
        assert!(!BloomFilterProbe::new(&empty).matches(block).unwrap());
        let only_null = BloomFilterQuery::IsIn(arrow_array::new_null_array(&DataType::Null, 1));
        assert!(BloomFilterProbe::new(&only_null).matches(block).unwrap());

        let unsupported =
            |values| BloomFilterQuery::IsIn(Arc::new(arrow_array::BooleanArray::from(values)));
        let error = BloomFilterProbe::new(&unsupported(vec![Some(true), None]))
            .matches(block)
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("Boolean"));
        assert!(
            BloomFilterProbe::new(&unsupported(vec![None, Some(true)]))
                .matches(block)
                .unwrap()
        );
    }

    #[tokio::test]
    async fn test_bloomfilter_candidate_fragment_validation_order() {
        let (_dir, store) = test_store();
        write_two_fragment_index(store.as_ref()).await;
        let mut index = BloomFilterIndex::load_with_max_array_length(
            store,
            None,
            &LanceCache::no_cache(),
            super::MAX_BLOOMFILTER_ARRAY_LENGTH,
        )
        .await
        .unwrap();

        // The first zone has a null, the second does not. Once the first
        // matches, the fragment path skips the second zone.
        index.convert_to_eager_for_test().await;
        index.zones.truncate(2);
        index.zones[1].has_null = false;
        let query = BloomFilterQuery::IsIn(Arc::new(arrow_array::BooleanArray::from(vec![
            None,
            Some(true),
        ])));
        let metrics = &NoOpMetricsCollector;
        let equals_null = BloomFilterQuery::Equals(ScalarValue::Int64(None));
        let result = index.search(&equals_null, metrics).await.unwrap();
        let SearchResult::AtMost(mask) = result else {
            panic!("null equality must remain a zone-level result");
        };
        assert_eq!(mask.selected_rows(), &row_addrs(&[(0, 0), (0, 1)]));
        assert_eq!(
            index
                .candidate_fragment_ids(&equals_null, metrics)
                .await
                .unwrap(),
            Some(RoaringBitmap::from_iter([0]))
        );
        assert_eq!(
            index.candidate_fragment_ids(&query, metrics).await.unwrap(),
            Some(RoaringBitmap::from_iter([0]))
        );
        let error = index.search(&query, metrics).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("Boolean"));

        index.zones[0].bound.length = 0;
        index.zones[1].bound.fragment_id = u64::from(u32::MAX) + 1;
        let error = index
            .candidate_fragment_ids(&query, metrics)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("Invalid zone fragment ID"));
    }

    #[test]
    fn test_bloomfilter_read_batch_size_is_byte_bounded() {
        let number_of_items = 1;
        let probability = 0.25;
        let max_test_batch_bytes = 48;
        let filter_bytes = Sbbf::with_ndv_fpp(number_of_items, probability)
            .unwrap()
            .to_bytes();

        assert!(filter_bytes.len() <= max_test_batch_bytes);
        assert!(filter_bytes.len() * 2 > max_test_batch_bytes);

        assert_eq!(
            BloomFilterIndex::read_batch_size(number_of_items, probability, max_test_batch_bytes,)
                .unwrap(),
            1
        );
    }

    #[test]
    fn test_bloomfilter_read_batch_size_rejects_oversized_filter() {
        let number_of_items = 1;
        let probability = 0.25;
        let filter_bytes = Sbbf::with_ndv_fpp(number_of_items, probability)
            .unwrap()
            .to_bytes();

        let error =
            BloomFilterIndex::read_batch_size(number_of_items, probability, filter_bytes.len() - 1)
                .unwrap_err();
        assert!(
            matches!(error, Error::InvalidInput { .. }),
            "unexpected error variant: {error:?}"
        );
        assert!(
            error
                .to_string()
                .contains("exceeds max supported batch bytes"),
            "unexpected error: {error}"
        );
    }

    #[tokio::test]
    async fn test_bloomfilter_chunked_write_and_load() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let row_count = 5_000;
        // Sprinkle nulls at known positions (none of which are asserted individually
        // below) so the chunked write must carry a non-empty null-row bitmap through
        // multiple flushes and reload it correctly via add_global_buffer.
        let expected_null_count = (0..row_count).filter(|&i| i % 100 == 50).count();
        let values = (0..row_count)
            .map(|i| (i % 100 != 50).then_some(i))
            .collect::<Vec<_>>();
        let data = record_batch!((VALUE_COLUMN_NAME, Int32, values)).unwrap();
        let schema = data.schema();
        let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let data_stream = add_row_addr(data_stream);

        let mut builder =
            BloomFilterIndexBuilder::try_new(BloomFilterIndexBuilderParams::new(1, 0.25)).unwrap();
        builder.train(data_stream).await.unwrap();
        assert_eq!(builder.blocks.len(), row_count as usize);

        // Small byte limit forces the writer to emit many on-disk batches and the
        // reader to chunk its reads. The total payload is far larger than the limit,
        // so a load that concatenated everything into one BinaryArray would trip the
        // read-side cap; a correctly chunked load must still succeed.
        let max_array_length = 64;
        let filter_bytes = Sbbf::with_ndv_fpp(1, 0.25).unwrap().size_bytes();
        assert!(filter_bytes * row_count as usize > max_array_length);

        builder
            .write_index_with_max_array_length(test_store.as_ref(), max_array_length)
            .await
            .unwrap();

        let index = BloomFilterIndex::load_with_max_array_length(
            test_store.clone(),
            None,
            &LanceCache::no_cache(),
            max_array_length,
        )
        .await
        .expect("Failed to load chunked BloomFilterIndex");

        let (zones, null_rows) = index.materialize_for_test().await;
        assert_eq!(zones.len(), row_count as usize);
        assert_eq!(zones[0].bound.start, 0);
        assert_eq!(zones[4096].bound.start, 4096);
        assert_eq!(zones[4999].bound.start, 4999);
        assert_eq!(zones[4999].bound.length, 1);
        assert!(!zones[4096].bloom_filter.to_bytes().is_empty());

        // The null-row bitmap is stored as a global buffer, independent of the chunked
        // zone batches. Verify it survives the multi-flush write and reloads intact.
        let null_rows = null_rows
            .as_ref()
            .expect("chunked write must preserve the null-row bitmap");
        let loaded_null_count = null_rows
            .row_addrs()
            .map(|addrs| addrs.count())
            .unwrap_or(0);
        assert_eq!(loaded_null_count, expected_null_count);
    }

    #[tokio::test]
    async fn test_bloomfilter_load_rejects_unchunked_oversized_read() {
        // Guards the read-side invariant directly: a batch whose concatenated filter
        // payload exceeds the cap must be rejected rather than building an oversized
        // BinaryArray. This is what protects `load` if its chunking ever regresses.
        let filter_bytes = Sbbf::with_ndv_fpp(1, 0.25).unwrap().to_bytes();
        let batch = BloomFilterIndexBuilder::bloomfilter_stats_as_batch(
            vec![0, 0],
            vec![0, 1],
            vec![1, 1],
            vec![false, false],
            vec![filter_bytes.clone(), filter_bytes.clone()],
        )
        .unwrap();

        // One filter fits, two together do not.
        let max_array_length = filter_bytes.len();
        let error = BloomFilterIndex::try_from_serialized(batch, max_array_length).unwrap_err();
        assert!(
            matches!(error, Error::InvalidInput { .. }),
            "unexpected error variant: {error:?}"
        );
        assert!(
            error
                .to_string()
                .contains("exceeds max supported batch bytes"),
            "unexpected error: {error}"
        );
    }

    #[tokio::test]
    async fn test_bloomfilter_chunked_write_rejects_oversized_filter() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let data = record_batch!((VALUE_COLUMN_NAME, Int32, [0])).unwrap();
        let schema = data.schema();
        let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(std::future::ready(Ok(data))),
        ));
        let data_stream = add_row_addr(data_stream);

        let mut builder =
            BloomFilterIndexBuilder::try_new(BloomFilterIndexBuilderParams::new(1, 0.25)).unwrap();
        builder.train(data_stream).await.unwrap();

        let error = builder
            .write_index_with_max_array_length(test_store.as_ref(), 16)
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::InvalidInput { .. }),
            "unexpected error variant: {error:?}"
        );
        assert!(
            error
                .to_string()
                .contains("exceeds max supported batch bytes 16"),
            "unexpected error: {error}"
        );
    }

    // Writes a bloomfilter file in the legacy format (no null bitmap global buffer),
    // simulating an index created before the null bitmap feature was added.
    async fn write_legacy_bloomfilter(store: &dyn IndexStore, has_null: bool) {
        use crate::scalar::bloomfilter::{
            BLOOMFILTER_FILENAME, BLOOMFILTER_ITEM_META_KEY, BLOOMFILTER_PROBABILITY_META_KEY,
        };
        use arrow_array::BooleanArray;
        // Even a legacy index stores a real SBBF payload; only the null bitmap
        // global buffer is absent. One 32-byte block is the minimum valid filter.
        let bloom_filter_data = Sbbf::with_log2_num_bytes(5).to_bytes();
        assert_eq!(bloom_filter_data.len(), 32);
        let schema = Arc::new(Schema::new(vec![
            Field::new("fragment_id", DataType::UInt64, false),
            Field::new("zone_start", DataType::UInt64, false),
            Field::new("zone_length", DataType::UInt64, false),
            Field::new("has_null", DataType::Boolean, false),
            Field::new("bloom_filter_data", DataType::Binary, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(vec![0u64])) as _,
                Arc::new(UInt64Array::from(vec![0u64])) as _,
                Arc::new(UInt64Array::from(vec![3u64])) as _,
                Arc::new(BooleanArray::from(vec![has_null])) as _,
                Arc::new(arrow_array::BinaryArray::from_vec(vec![
                    bloom_filter_data.as_slice(),
                ])) as _,
            ],
        )
        .unwrap();
        let mut file_schema = schema.as_ref().clone();
        file_schema
            .metadata
            .insert(BLOOMFILTER_ITEM_META_KEY.to_string(), "1000".to_string());
        file_schema.metadata.insert(
            BLOOMFILTER_PROBABILITY_META_KEY.to_string(),
            "0.01".to_string(),
        );
        let mut writer = store
            .new_index_file(BLOOMFILTER_FILENAME, Arc::new(file_schema))
            .await
            .unwrap();
        writer.write_record_batch(batch).await.unwrap();
        writer.finish().await.unwrap();
    }

    // Updating a legacy (null_rows = None) index must not silently treat None as
    // "no nulls".  The bug: `self.null_rows.clone().unwrap_or_default()` collapses
    // None into an empty RowAddrTreeMap; after the merge the updated index has
    // `null_rows = Some(empty)`, so an IsNull search returns `exact(empty)` — a
    // false negative even though the legacy zone recorded has_null = true.
    // With a filter the legacy zone is kept, directly or, under a remapper
    // that moved fragment 0 to fragment 3, by its translation.
    #[rstest]
    #[case::no_filter(None, None)]
    #[case::fragment_filter(Some(0), None)]
    #[case::legacy_remapper(Some(3), Some(false))]
    #[case::tagged_remapper(Some(3), Some(true))]
    #[tokio::test]
    async fn test_update_legacy_none_null_rows_not_treated_as_no_nulls(
        #[case] kept_fragment: Option<u32>,
        #[case] tagged: Option<bool>,
    ) {
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Write a legacy-format index (no null bitmap) with has_null=true in its zone.
        write_legacy_bloomfilter(store.as_ref(), true).await;

        let index = match tagged {
            None => BloomFilterIndex::load(store.clone(), None, &LanceCache::no_cache())
                .await
                .unwrap(),
            Some(tagged) => {
                let mapping: HashMap<u64, Option<u64>> = (0..3)
                    .map(|offset| (offset, Some((3 << 32) + offset)))
                    .collect();
                load_remapped(store.clone(), &mapping, tagged).await
            }
        };
        let old_data_filter = kept_fragment.map(|fragment_id| OldIndexDataFilter::Fragments {
            to_keep: RoaringBitmap::from_iter([fragment_id]),
            to_remove: RoaringBitmap::new(),
        });
        assert!(
            !index.has_null_bitmap(),
            "precondition: legacy null_rows is None"
        );

        // Update with new data from fragment 1 (no nulls).  The destination is the
        // same store so we can reload from it afterwards.
        let new_schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Int32, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let new_batch = RecordBatch::try_new(
            new_schema.clone(),
            vec![
                Arc::new(arrow_array::Int32Array::from(vec![
                    Some(10i32),
                    Some(20),
                    Some(30),
                ])) as _,
                Arc::new(UInt64Array::from_iter_values(
                    (0u64..3).map(|i| (1u64 << 32) | i),
                )) as _,
            ],
        )
        .unwrap();
        let new_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            new_schema,
            stream::once(std::future::ready(Ok(new_batch))),
        ));

        index
            .update(new_stream, store.as_ref(), old_data_filter)
            .await
            .unwrap();

        let updated_index = BloomFilterIndex::load(store.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap();

        // The legacy zone had has_null=true, so there ARE nulls at unknown positions.
        // An IsNull search on the updated index must NOT claim "no nulls" (exact empty).
        // It must be conservative and return AtMost, falling back to the has_null scan.
        let result = updated_index
            .search(&BloomFilterQuery::IsNull(), &NoOpMetricsCollector)
            .await
            .unwrap();

        // With the bug: null_rows = Some(empty) → returns exact(empty) ← FALSE NEGATIVE
        // With the fix: null_rows = None        → falls through to has_null scan → AtMost
        assert!(
            !result.is_exact(),
            "IsNull on an updated legacy index must not return exact(empty); \
             the legacy zone had has_null=true so nulls exist at unknown positions"
        );
        assert_eq!(
            result.row_addrs().selected_rows(),
            &row_addrs(&[(0, 0), (0, 1), (0, 2)])
        );
    }

    fn test_store() -> (TempObjDir, Arc<LanceIndexStore>) {
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        (tmpdir, store)
    }

    fn row_addrs(rows: &[(u32, u32)]) -> RowAddrTreeMap {
        rows.iter()
            .map(|&(fragment_id, offset)| {
                u64::from(RowAddress::new_from_parts(fragment_id, offset))
            })
            .collect()
    }

    /// Zones of two rows over fragment 0, `[10, null, 30, null, 40, 60]`, and
    /// fragment 1, `[50, null, 70, 80]`.
    async fn write_two_fragment_index(store: &dyn IndexStore) {
        let batch = record_batch!(
            (
                VALUE_COLUMN_NAME,
                Int64,
                [
                    Some(10),
                    None,
                    Some(30),
                    None,
                    Some(40),
                    Some(60),
                    Some(50),
                    None,
                    Some(70),
                    Some(80)
                ]
            ),
            (
                ROW_ADDR,
                UInt64,
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                    5,
                    1_u64 << 32,
                    (1_u64 << 32) + 1,
                    (1_u64 << 32) + 2,
                    (1_u64 << 32) + 3
                ]
            )
        )
        .unwrap();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::once(async move { Ok(batch) }),
        ));
        BloomFilterIndexPlugin::train_bloomfilter_index(
            stream,
            store,
            Some(BloomFilterIndexBuilderParams::new(2, 0.01)),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
    }

    /// The rows an update indexes: fragment 2, `[90, null]`.
    fn fragment_two_stream() -> SendableRecordBatchStream {
        let batch = record_batch!(
            (VALUE_COLUMN_NAME, Int64, [Some(90), None]),
            (ROW_ADDR, UInt64, [2_u64 << 32, (2_u64 << 32) + 1])
        )
        .unwrap();
        Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::once(async move { Ok(batch) }),
        ))
    }

    /// `(fragment_id, start, length)` of every zone, sorted.
    async fn zone_bounds(index: &BloomFilterIndex) -> Vec<(u64, u64, usize)> {
        let (zones, _) = index.materialize_for_test().await;
        let mut bounds = zones
            .iter()
            .map(|zone| (zone.bound.fragment_id, zone.bound.start, zone.bound.length))
            .collect::<Vec<_>>();
        bounds.sort_unstable();
        bounds
    }

    async fn assert_exact_nulls(index: &BloomFilterIndex, expected: RowAddrTreeMap) {
        let result = index
            .search(&BloomFilterQuery::IsNull(), &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(result.is_exact(), "{result:?}");
        assert_eq!(result.row_addrs().selected_rows(), &expected);
    }

    // Without a remapper `update` keeps the old zones and null rows its filter
    // keeps, and all of them without a filter.
    #[rstest]
    #[case::no_filter(
        None,
        &[(0, 0, 2), (0, 2, 2), (0, 4, 2), (1, 0, 2), (1, 2, 2)],
        &[(0, 1), (0, 3), (1, 1)]
    )]
    #[case::fragments(
        Some(OldIndexDataFilter::Fragments {
            to_keep: RoaringBitmap::from_iter([0]),
            to_remove: RoaringBitmap::from_iter([1]),
        }),
        &[(0, 0, 2), (0, 2, 2), (0, 4, 2)],
        &[(0, 1), (0, 3)]
    )]
    #[case::row_addresses(
        Some(OldIndexDataFilter::RowAddresses {
            to_keep: RoaringBitmap::from_iter([0, 1]),
            to_remove: RoaringBitmap::new(),
            deleted_rows: row_addrs(&[(0, 3)]),
        }),
        &[(0, 0, 2), (0, 2, 2), (0, 4, 2), (1, 0, 2), (1, 2, 2)],
        &[(0, 1), (1, 1)]
    )]
    #[case::row_ids(
        Some(OldIndexDataFilter::RowIds(row_addrs(&[(0, 0), (0, 1), (1, 3)]))),
        &[(0, 0, 2), (1, 2, 2)],
        &[(0, 1)]
    )]
    #[tokio::test]
    async fn test_update_keeps_the_old_data_its_filter_keeps(
        #[case] old_data_filter: Option<OldIndexDataFilter>,
        #[case] kept_zones: &[(u64, u64, usize)],
        #[case] kept_nulls: &[(u32, u32)],
    ) {
        let (_old_dir, old_store) = test_store();
        write_two_fragment_index(old_store.as_ref()).await;
        let index = BloomFilterIndex::load(old_store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        let (_new_dir, new_store) = test_store();
        index
            .update(fragment_two_stream(), new_store.as_ref(), old_data_filter)
            .await
            .unwrap();

        let updated = BloomFilterIndex::load(new_store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        let mut zones = kept_zones.to_vec();
        zones.push((2, 0, 2));
        assert_eq!(zone_bounds(&updated).await, zones);
        let mut nulls = kept_nulls.to_vec();
        nulls.push((2, 1));
        assert_exact_nulls(&updated, row_addrs(&nulls)).await;
    }

    /// The asynchronous counterpart of a one-version `FragReuseIndex`: a
    /// mapped address moves or is dropped, any other address stays.
    #[derive(Debug)]
    struct MappedRows(HashMap<u64, Option<u64>>);

    #[lance_derive::async_trait]
    impl BatchRowIdRemapper for MappedRows {
        async fn remap_row_ids(&self, row_ids: &[u64]) -> lance_core::Result<Vec<Option<u64>>> {
            Ok(row_ids
                .iter()
                .map(|row_id| self.0.get(row_id).copied().unwrap_or(Some(*row_id)))
                .collect())
        }
    }

    async fn load_remapped(
        store: Arc<LanceIndexStore>,
        mapping: &HashMap<u64, Option<u64>>,
        tagged: bool,
    ) -> Arc<BloomFilterIndex> {
        if tagged {
            BloomFilterIndex::load_with_remapping(
                store,
                Some(Arc::new(MappedRows(mapping.clone()))),
                &LanceCache::no_cache(),
            )
            .await
            .unwrap()
        } else {
            let remapper = FragReuseIndexHandle(Arc::new(FragReuseIndex::new(
                uuid::Uuid::new_v4(),
                vec![mapping.clone()],
                FragReuseIndexDetails { versions: vec![] },
            )));
            BloomFilterIndex::load(store, Some(Arc::new(remapper)), &LanceCache::no_cache())
                .await
                .unwrap()
        }
    }

    // A deferred compaction moved fragment 0 to fragment 3, reordering its rows
    // and dropping rows 2, 4 and 5, and fragment 1 was rewritten in place, so
    // the filter keeps fragment 3 alone. Old entries of other fragments are
    // judged by their translation and kept as the file stores them: both
    // zones holding a row that moved to fragment 3 stay, even the one whose
    // first row was dropped, while the zone of dropped rows and fragment 1's
    // zones go, and a reader that translates finds the nulls in fragment 3.
    #[rstest]
    #[case::legacy(false)]
    #[case::tagged(true)]
    #[tokio::test]
    async fn test_update_keeps_old_data_whose_translation_the_filter_keeps(#[case] tagged: bool) {
        let moved = |offset| Some(u64::from(RowAddress::new_from_parts(3, offset)));
        let mapping = HashMap::from([
            (0, moved(0)),
            (1, moved(2)),
            (2, None),
            (3, moved(1)),
            (4, None),
            (5, None),
        ]);
        let (_old_dir, old_store) = test_store();
        write_two_fragment_index(old_store.as_ref()).await;
        let index = load_remapped(old_store, &mapping, tagged).await;
        let query = BloomFilterQuery::IsIn(Arc::new(arrow_array::Int64Array::from(vec![10])));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        let SearchResult::AtMost(mask) = result else {
            panic!("expected an inexact result");
        };
        assert_eq!(mask.selected_rows(), &row_addrs(&[(3, 0), (3, 2)]));
        assert_eq!(
            index
                .candidate_fragment_ids(&query, &NoOpMetricsCollector)
                .await
                .unwrap(),
            None
        );

        let (_new_dir, new_store) = test_store();
        let old_data_filter = OldIndexDataFilter::Fragments {
            to_keep: RoaringBitmap::from_iter([3]),
            to_remove: RoaringBitmap::from_iter([0]),
        };
        index
            .update(
                fragment_two_stream(),
                new_store.as_ref(),
                Some(old_data_filter),
            )
            .await
            .unwrap();

        let stored = BloomFilterIndex::load(new_store.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap();
        assert_eq!(
            zone_bounds(&stored).await,
            vec![(0, 0, 2), (0, 2, 2), (2, 0, 2)]
        );
        assert_exact_nulls(&stored, row_addrs(&[(0, 1), (0, 3), (2, 1)])).await;
        let translated = load_remapped(new_store, &mapping, tagged).await;
        assert_exact_nulls(&translated, row_addrs(&[(2, 1), (3, 1), (3, 2)])).await;
    }

    #[tokio::test]
    async fn test_legacy_bloomfilter_no_null_bitmap() {
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        write_legacy_bloomfilter(store.as_ref(), true).await;

        let index = BloomFilterIndex::load(store, None, &LanceCache::no_cache())
            .await
            .expect("failed to load legacy bloomfilter");

        assert!(
            !index.has_null_bitmap(),
            "legacy index should have no null bitmap"
        );

        // IS NULL should fall back to the has_null zone scan and return AtMost, not Exact.
        let result = index
            .search(&BloomFilterQuery::IsNull(), &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(
            !result.is_exact(),
            "IS NULL on a legacy index should not be exact"
        );
    }

    fn index_store() -> (TempObjDir, Arc<LanceIndexStore>) {
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        (tmpdir, store)
    }

    /// The values of each fragment with their row addresses, a batch per fragment.
    fn fragment_values(fragments: &[(u64, Vec<Option<i64>>)]) -> SendableRecordBatchStream {
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Int64, true),
            Field::new(ROW_ADDR, DataType::UInt64, true),
        ]));
        let batches = fragments
            .iter()
            .map(|(fragment_id, values)| {
                let row_addrs = (0..values.len() as u64)
                    .map(|offset| (fragment_id << 32) + offset)
                    .collect::<Vec<_>>();
                Ok(record_batch!(
                    (VALUE_COLUMN_NAME, Int64, values.clone()),
                    (ROW_ADDR, UInt64, row_addrs)
                )
                .unwrap())
            })
            .collect::<Vec<_>>();
        Box::pin(RecordBatchStreamAdapter::new(schema, stream::iter(batches)))
    }

    async fn load_index(store: Arc<LanceIndexStore>) -> Arc<BloomFilterIndex> {
        BloomFilterIndex::load(store, None, &LanceCache::no_cache())
            .await
            .unwrap()
    }

    async fn train_segment(
        params: &BloomFilterIndexBuilderParams,
        fragments: &[(u64, Vec<Option<i64>>)],
    ) -> (TempObjDir, Arc<LanceIndexStore>, Arc<BloomFilterIndex>) {
        let (tmpdir, store) = index_store();
        BloomFilterIndexPlugin::train_bloomfilter_index(
            fragment_values(fragments),
            store.as_ref(),
            Some(params.clone()),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        let index = load_index(store.clone()).await;
        (tmpdir, store, index)
    }

    async fn zone_fragments(index: &BloomFilterIndex) -> Vec<u64> {
        let (zones, _) = index.materialize_for_test().await;
        zones.iter().map(|zone| zone.bound.fragment_id).collect()
    }

    async fn null_search(index: &BloomFilterIndex) -> SearchResult {
        index
            .search(&BloomFilterQuery::IsNull(), &NoOpMetricsCollector)
            .await
            .unwrap()
    }

    fn reuse_index(moves: &[(u64, u64)]) -> FragReuseIndexHandle {
        FragReuseIndexHandle(Arc::new(FragReuseIndex::new(
            uuid::Uuid::new_v4(),
            vec![
                moves
                    .iter()
                    .map(|(from, to)| (*from, Some(*to)))
                    .collect::<HashMap<_, _>>(),
            ],
            FragReuseIndexDetails { versions: vec![] },
        )))
    }

    #[tokio::test]
    async fn test_merge_with_new_data_matches_update() {
        let params = BloomFilterIndexBuilderParams::new(2, 0.01);
        let (_source_dir, _, source) =
            train_segment(&params, &[(0, vec![Some(1), None, Some(3)])]).await;
        let new_fragments = [(1, vec![Some(4), Some(5), None]), (2, vec![None, Some(7)])];

        let (_updated_dir, updated_store) = index_store();
        source
            .update(
                fragment_values(&new_fragments),
                updated_store.as_ref(),
                None,
            )
            .await
            .unwrap();
        let (_merged_dir, merged_store) = index_store();
        merge_bloomfilter_indices_with_new_data(
            &[(source.as_ref(), &RoaringBitmap::from_iter([0]))],
            fragment_values(&new_fragments),
            merged_store.as_ref(),
        )
        .await
        .unwrap();

        let updated = load_index(updated_store).await;
        let merged = load_index(merged_store).await;
        let (updated_zones, updated_null_rows) = updated.materialize_for_test().await;
        let (merged_zones, merged_null_rows) = merged.materialize_for_test().await;
        let zones = |zones: &[BloomFilterStatistics]| {
            zones
                .iter()
                .map(|zone| {
                    (
                        zone.bound.fragment_id,
                        zone.bound.start,
                        zone.bound.length,
                        zone.has_null,
                        zone.bloom_filter.to_bytes(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(zones(&merged_zones), zones(&updated_zones));
        assert_eq!(merged_null_rows, updated_null_rows);
        assert_eq!(
            (merged.number_of_items, merged.probability),
            (updated.number_of_items, updated.probability)
        );
        // Both the old zones and the new ones are there.
        assert_eq!(
            zone_fragments(&merged)
                .await
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>(),
            std::collections::BTreeSet::from([0, 1, 2])
        );
        assert_eq!(
            merged_null_rows,
            Some(RowAddrTreeMap::from_iter([1, (1 << 32) + 2, 2 << 32]))
        );
    }

    #[tokio::test]
    async fn test_merge_with_new_data_remaps_only_the_old_zones() {
        let params = BloomFilterIndexBuilderParams::new(1000, 0.01);
        let (_source_dir, source_store, _) =
            train_segment(&params, &[(0, vec![Some(10), None])]).await;
        // The old rows moved to fragment 5. The new rows sit at the addresses
        // they left, which a remap of the new zones would move as well.
        let destination = 5_u64 << 32;
        let remapper = reuse_index(&[(0, destination), (1, destination + 1)]);
        let remapped = BloomFilterIndex::load(
            source_store,
            Some(Arc::new(remapper)),
            &LanceCache::no_cache(),
        )
        .await
        .unwrap();

        let (_merged_dir, merged_store) = index_store();
        merge_bloomfilter_indices_with_new_data(
            &[(remapped.as_ref(), &RoaringBitmap::from_iter([5]))],
            fragment_values(&[(0, vec![None, Some(40)])]),
            merged_store.as_ref(),
        )
        .await
        .unwrap();
        let merged = load_index(merged_store).await;
        assert_eq!(zone_fragments(&merged).await, vec![0, 5]);
        assert_eq!(
            null_search(&merged).await,
            SearchResult::exact(RowAddrTreeMap::from_iter([0, destination + 1]))
        );
    }

    #[tokio::test]
    async fn test_read_bloomfilter_file_info() {
        use crate::scalar::bloomfilter::BLOOMFILTER_ITEM_META_KEY;

        let params = BloomFilterIndexBuilderParams::new(500, 0.01);
        let (_trained_dir, trained_store, _) = train_segment(
            &params,
            &[
                (0, vec![Some(1), None]),
                (3, vec![None]),
                (7, vec![Some(2)]),
            ],
        )
        .await;
        assert_eq!(
            read_bloomfilter_file_info(trained_store.as_ref())
                .await
                .unwrap(),
            BloomFilterFileInfo {
                params,
                has_null_rows: true,
            }
        );
        assert_eq!(
            read_bloomfilter_zone_fragments(trained_store.as_ref())
                .await
                .unwrap(),
            RoaringBitmap::from_iter([0, 3, 7])
        );

        let (_legacy_dir, legacy_store) = index_store();
        write_legacy_bloomfilter(legacy_store.as_ref(), false).await;
        assert_eq!(
            read_bloomfilter_file_info(legacy_store.as_ref())
                .await
                .unwrap(),
            BloomFilterFileInfo {
                params: BloomFilterIndexBuilderParams::new(1000, 0.01),
                has_null_rows: false,
            }
        );
        assert_eq!(
            read_bloomfilter_zone_fragments(legacy_store.as_ref())
                .await
                .unwrap(),
            RoaringBitmap::from_iter([0])
        );

        // A parameter the metadata lacks, or cannot parse, reads as its default.
        let defaults = BloomFilterIndexBuilderParams::default();
        assert_eq!(
            BloomFilterIndexBuilderParams::from_file_metadata(&HashMap::new()),
            defaults
        );
        let unparsable =
            HashMap::from([(BLOOMFILTER_ITEM_META_KEY.to_string(), "many".to_string())]);
        assert_eq!(
            BloomFilterIndexBuilderParams::from_file_metadata(&unparsable),
            defaults
        );
    }

    /// The rows a merge in
    /// `test_merge_bloomfilter_indices_preserves_exact_and_legacy_nulls` takes
    /// in besides its sources.
    #[derive(Clone, Copy, Debug)]
    enum NewData {
        Absent,
        Empty,
        Rows,
    }

    /// The null row of the new rows `NewData::Rows` merges in.
    const NEW_NULL: u64 = 9 << 32;

    async fn merge_sources(
        sources: &[(&BloomFilterIndex, &RoaringBitmap)],
        new_data: NewData,
        store: &dyn IndexStore,
    ) -> lance_core::Result<CreatedIndex> {
        match new_data {
            NewData::Absent => merge_bloomfilter_indices(sources, store).await,
            NewData::Empty => {
                merge_bloomfilter_indices_with_new_data(sources, fragment_values(&[]), store).await
            }
            NewData::Rows => {
                let rows = fragment_values(&[(9, vec![None, Some(90)])]);
                merge_bloomfilter_indices_with_new_data(sources, rows, store).await
            }
        }
    }

    /// `nulls` as the exact null rows of a merge, with the new null row when
    /// the merge takes new rows.
    fn exact_nulls(new_data: NewData, nulls: &[u64]) -> SearchResult {
        let new_null = matches!(new_data, NewData::Rows).then_some(NEW_NULL);
        SearchResult::exact(RowAddrTreeMap::from_iter(
            nulls.iter().copied().chain(new_null),
        ))
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_merge_bloomfilter_indices_preserves_exact_and_legacy_nulls(
        #[values(NewData::Absent, NewData::Empty, NewData::Rows)] new_data: NewData,
    ) {
        let params = BloomFilterIndexBuilderParams::new(1000, 0.01);
        // The first segment also holds fragment 3, which its filter leaves out.
        let (_first_dir, first_store, first) = train_segment(
            &params,
            &[(0, vec![Some(10), None, Some(30)]), (3, vec![None])],
        )
        .await;
        let (_second_dir, _, second) =
            train_segment(&params, &[(1, vec![Some(10), None, Some(30)])]).await;
        let new_fragment = matches!(new_data, NewData::Rows).then_some(NEW_NULL >> 32);

        let (_merged_dir, merged_store) = index_store();
        merge_sources(
            &[
                (first.as_ref(), &RoaringBitmap::from_iter([0])),
                (second.as_ref(), &RoaringBitmap::from_iter([1])),
            ],
            new_data,
            merged_store.as_ref(),
        )
        .await
        .unwrap();
        let merged = load_index(merged_store).await;
        assert_eq!(
            zone_fragments(&merged).await,
            [0, 1].into_iter().chain(new_fragment).collect::<Vec<_>>()
        );
        assert_eq!(
            null_search(&merged).await,
            exact_nulls(new_data, &[1, (1 << 32) + 1])
        );

        let remapped_base = 2_u64 << 32;
        let remapper = reuse_index(&[
            (0, remapped_base),
            (1, remapped_base + 1),
            (2, remapped_base + 2),
        ]);
        let remapped_first = BloomFilterIndex::load(
            first_store,
            Some(Arc::new(remapper)),
            &LanceCache::no_cache(),
        )
        .await
        .unwrap();
        let (_remapped_dir, remapped_store) = index_store();
        merge_sources(
            &[(remapped_first.as_ref(), &RoaringBitmap::from_iter([2]))],
            new_data,
            remapped_store.as_ref(),
        )
        .await
        .unwrap();
        let remapped = load_index(remapped_store).await;
        assert_eq!(
            null_search(&remapped).await,
            exact_nulls(new_data, &[remapped_base + 1])
        );
        let candidates = remapped
            .search(
                &BloomFilterQuery::Equals(ScalarValue::Int64(Some(10))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert!(
            candidates
                .row_addrs()
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(u64::from)
                .any(|row_id| row_id == remapped_base)
        );

        // A contributing legacy segment knows no null positions, so neither
        // does the merge, which falls back to the zones that hold a null.
        let (_legacy_dir, legacy_store) = index_store();
        write_legacy_bloomfilter(legacy_store.as_ref(), true).await;
        let legacy = load_index(legacy_store).await;
        let (_legacy_merged_dir, legacy_merged_store) = index_store();
        merge_sources(
            &[
                (legacy.as_ref(), &RoaringBitmap::from_iter([0])),
                (second.as_ref(), &RoaringBitmap::from_iter([1])),
            ],
            new_data,
            legacy_merged_store.as_ref(),
        )
        .await
        .unwrap();
        let legacy_merged = load_index(legacy_merged_store).await;
        let legacy_nulls = null_search(&legacy_merged).await;
        assert!(!legacy_nulls.is_exact());
        let candidates = legacy_nulls
            .row_addrs()
            .true_rows()
            .row_addrs()
            .unwrap()
            .map(u64::from)
            .collect::<Vec<_>>();
        let new_null = new_fragment.map(|_| NEW_NULL);
        for row_addr in [0, (1 << 32) + 1].into_iter().chain(new_null) {
            assert!(
                candidates.contains(&row_addr),
                "{row_addr} in {candidates:?}"
            );
        }

        // A legacy segment that contributes nothing leaves the merge exact.
        let mut ignored_legacy = legacy.as_ref().clone();
        ignored_legacy.probability = 0.5;
        let (_trimmed_dir, trimmed_store) = index_store();
        merge_sources(
            &[
                (&ignored_legacy, &RoaringBitmap::new()),
                (second.as_ref(), &RoaringBitmap::from_iter([1])),
            ],
            new_data,
            trimmed_store.as_ref(),
        )
        .await
        .unwrap();
        let trimmed = load_index(trimmed_store).await;
        assert_eq!(
            null_search(&trimmed).await,
            exact_nulls(new_data, &[(1 << 32) + 1])
        );

        let (_empty_dir, empty_store) = index_store();
        merge_sources(
            &[(&ignored_legacy, &RoaringBitmap::new())],
            new_data,
            empty_store.as_ref(),
        )
        .await
        .unwrap();
        let empty = load_index(empty_store).await;
        assert_eq!(null_search(&empty).await, exact_nulls(new_data, &[]));

        let other_params = BloomFilterIndexBuilderParams::new(500, 0.01);
        let (_other_dir, _, other) = train_segment(&other_params, &[(0, vec![Some(10)])]).await;
        let (_refused_dir, refused_store) = index_store();
        let Err(error) = merge_sources(
            &[
                (other.as_ref(), &RoaringBitmap::from_iter([0])),
                (second.as_ref(), &RoaringBitmap::from_iter([1])),
            ],
            new_data,
            refused_store.as_ref(),
        )
        .await
        else {
            panic!("segments with different parameters were merged");
        };
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("different parameters"),
            "{error}"
        );
    }

    /// Returns every address as it is and reports the fragments in `.0` as
    /// unchanged.
    #[derive(Debug)]
    struct UnchangedFragments(RoaringBitmap);

    #[lance_derive::async_trait]
    impl BatchRowIdRemapper for UnchangedFragments {
        async fn remap_row_ids(&self, row_ids: &[u64]) -> lance_core::Result<Vec<Option<u64>>> {
            Ok(row_ids.iter().copied().map(Some).collect())
        }

        fn returns_fragment_unchanged(&self, fragment: u32) -> bool {
            self.0.contains(fragment)
        }
    }

    fn with_batch_remapper(
        index: &BloomFilterIndex,
        remapper: Arc<dyn BatchRowIdRemapper>,
    ) -> BloomFilterIndex {
        let mut index = index.clone();
        index.batch_remapper = Some(remapper);
        index
    }

    fn unchanged(fragments: &[u32]) -> Arc<dyn BatchRowIdRemapper> {
        Arc::new(UnchangedFragments(RoaringBitmap::from_iter(
            fragments.iter().copied(),
        )))
    }

    fn assert_remapping_refused(result: lance_core::Result<CreatedIndex>) {
        let Err(error) = result else {
            panic!("a source with a batch remapper was merged");
        };
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("does not support asynchronous row-ID remapping"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_merge_keeps_sources_whose_remapper_leaves_their_addresses_unchanged() {
        let params = BloomFilterIndexBuilderParams::new(1000, 0.01);
        let (_first_dir, _, first) =
            train_segment(&params, &[(10, vec![Some(10), None, Some(30)])]).await;
        let (_second_dir, _, second) = train_segment(&params, &[(11, vec![Some(40), None])]).await;
        let first = with_batch_remapper(&first, unchanged(&[10, 11]));
        let second = with_batch_remapper(&second, unchanged(&[10, 11]));

        let (_merged_dir, merged_store) = index_store();
        merge_bloomfilter_indices(
            &[
                (&first, &RoaringBitmap::from_iter([10])),
                (&second, &RoaringBitmap::from_iter([11])),
            ],
            merged_store.as_ref(),
        )
        .await
        .unwrap();
        let merged = load_index(merged_store).await;
        assert_eq!(zone_fragments(&merged).await, vec![10, 11]);
        assert_eq!(
            null_search(&merged).await,
            SearchResult::exact(RowAddrTreeMap::from_iter([
                (10u64 << 32) + 1,
                (11u64 << 32) + 1
            ]))
        );
    }

    #[tokio::test]
    async fn test_merge_refuses_a_remapped_source_unless_every_stored_address_is_unchanged() {
        let params = BloomFilterIndexBuilderParams::new(1000, 0.01);
        let (_dir, _, trained) =
            train_segment(&params, &[(10, vec![Some(10), None]), (12, vec![Some(20)])]).await;
        let refused = async |source: &BloomFilterIndex, filter: RoaringBitmap| {
            let (_merged_dir, merged_store) = index_store();
            assert_remapping_refused(
                merge_bloomfilter_indices(&[(source, &filter)], merged_store.as_ref()).await,
            );
        };

        // A block in a fragment the remapper does not vouch for, even one the
        // filter leaves out, and even when the filter is empty.
        let source = with_batch_remapper(&trained, unchanged(&[10]));
        refused(&source, RoaringBitmap::from_iter([10])).await;
        refused(&source, RoaringBitmap::new()).await;

        // Every block is vouched for, a null-row key is not.
        let mut source = with_batch_remapper(&trained, unchanged(&[10, 12]));
        source.convert_to_eager_for_test().await;
        source.null_rows.as_mut().unwrap().insert(13u64 << 32);
        refused(&source, RoaringBitmap::from_iter([10, 12])).await;

        // A null-row entry selecting a whole fragment has no explicit addresses.
        let mut source = with_batch_remapper(&trained, unchanged(&[10, 12]));
        source.convert_to_eager_for_test().await;
        source.null_rows.as_mut().unwrap().insert_fragment(10);
        refused(&source, RoaringBitmap::from_iter([10, 12])).await;

        // Nothing stored vouches for an empty source.
        let mut source = with_batch_remapper(&trained, unchanged(&[10, 12]));
        source.convert_to_eager_for_test().await;
        source.zones.clear();
        source.null_rows = Some(RowAddrTreeMap::new());
        refused(&source, RoaringBitmap::from_iter([10, 12])).await;

        // A remapper that does not answer keeps the refusal.
        let source = with_batch_remapper(&trained, Arc::new(MappedRows(HashMap::new())));
        refused(&source, RoaringBitmap::from_iter([10, 12])).await;
    }

    // Deep size counts each zone's filter as its serialized payload size.
    #[test]
    fn test_bloomfilter_deep_size_equals_serialized_payload() {
        // Default parameters yield a zone payload of tens of KiB.
        let params = BloomFilterIndexBuilderParams::new(8192, 0.00057);
        let filter = BloomFilterProcessor::build_filter(&params).unwrap();
        let zone_payload = filter.size_bytes();
        assert!(
            zone_payload >= 8 * 1024,
            "fixture too small to be meaningful: {zone_payload} bytes"
        );

        let make_zone = |fragment_id: u64| BloomFilterStatistics {
            bound: ZoneBound {
                fragment_id,
                start: 0,
                length: 1,
            },
            has_null: false,
            bloom_filter: filter.clone(),
        };
        let index = BloomFilterIndex {
            zones: vec![make_zone(0), make_zone(1)],
            number_of_items: params.number_of_items,
            probability: params.probability,
            null_rows: None,
            frag_reuse_index: None,
            batch_remapper: None,
            lazy: None,
        };

        assert_eq!(
            index.deep_size_of(),
            std::mem::size_of::<BloomFilterIndex>()
                + index.zones.capacity() * std::mem::size_of::<BloomFilterStatistics>()
                + 2 * zone_payload
        );
    }

    #[derive(Debug)]
    struct ConcurrencyTracker {
        in_flight: std::sync::atomic::AtomicUsize,
        peak: std::sync::atomic::AtomicUsize,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl ConcurrencyTracker {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                in_flight: std::sync::atomic::AtomicUsize::new(0),
                peak: std::sync::atomic::AtomicUsize::new(0),
                calls: std::sync::atomic::AtomicUsize::new(0),
            })
        }

        fn enter(&self) -> InFlightGuard<'_> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let cur = self
                .in_flight
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1;
            self.peak
                .fetch_max(cur, std::sync::atomic::Ordering::SeqCst);
            InFlightGuard { tracker: self }
        }

        fn in_flight(&self) -> usize {
            self.in_flight.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn peak(&self) -> usize {
            self.peak.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn calls(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    struct InFlightGuard<'a> {
        tracker: &'a ConcurrencyTracker,
    }

    impl Drop for InFlightGuard<'_> {
        fn drop(&mut self) {
            self.tracker
                .in_flight
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[derive(Clone, Debug)]
    struct DelayedMergeConfig {
        io_parallelism: usize,
        delay: std::time::Duration,
        fail_meta: Option<String>,
        fail_null: Option<String>,
        meta_tracker: Arc<ConcurrencyTracker>,
        null_tracker: Arc<ConcurrencyTracker>,
    }

    struct DelayedMergeReader {
        inner: Arc<dyn crate::scalar::IndexReader>,
        config: DelayedMergeConfig,
    }

    #[lance_derive::async_trait]
    impl crate::scalar::IndexReader for DelayedMergeReader {
        async fn read_record_batch(
            &self,
            n: u64,
            batch_size: u64,
        ) -> lance_core::Result<RecordBatch> {
            self.inner.read_record_batch(n, batch_size).await
        }

        async fn read_range(
            &self,
            range: std::ops::Range<usize>,
            projection: Option<&[&str]>,
        ) -> lance_core::Result<RecordBatch> {
            let is_meta_only = projection.is_some_and(|cols| !cols.contains(&"bloom_filter_data"));
            let _guard = is_meta_only.then(|| self.config.meta_tracker.enter());
            if is_meta_only {
                tokio::time::sleep(self.config.delay).await;
                if let Some(msg) = &self.config.fail_meta {
                    return Err(lance_core::Error::io(msg.clone()));
                }
            }
            self.inner.read_range(range, projection).await
        }

        async fn read_range_stream(
            &self,
            range: std::ops::Range<usize>,
            projection: Option<&[&str]>,
            batch_size: u64,
            batch_readahead: u32,
        ) -> lance_core::Result<lance_io::stream::SendableRecordBatchStream> {
            self.inner
                .read_range_stream(range, projection, batch_size, batch_readahead)
                .await
        }

        async fn num_batches(&self, batch_size: u64) -> u32 {
            self.inner.num_batches(batch_size).await
        }

        fn num_rows(&self) -> usize {
            self.inner.num_rows()
        }

        fn schema(&self) -> &lance_core::datatypes::Schema {
            self.inner.schema()
        }

        async fn read_global_buffer(&self, index: u32) -> lance_core::Result<bytes::Bytes> {
            let _guard = self.config.null_tracker.enter();
            tokio::time::sleep(self.config.delay).await;
            if let Some(msg) = &self.config.fail_null {
                return Err(lance_core::Error::io(msg.clone()));
            }
            self.inner.read_global_buffer(index).await
        }
    }

    #[derive(Debug)]
    struct DelayedMergeStore {
        inner: Arc<dyn IndexStore>,
        config: DelayedMergeConfig,
    }

    impl DeepSizeOf for DelayedMergeStore {
        fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }

    #[lance_derive::async_trait]
    impl IndexStore for DelayedMergeStore {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.clone_arc(),
                config: self.config.clone(),
            })
        }

        fn io_parallelism(&self) -> usize {
            self.config.io_parallelism
        }

        async fn new_index_file(
            &self,
            name: &str,
            schema: Arc<Schema>,
        ) -> lance_core::Result<Box<dyn crate::scalar::IndexWriter>> {
            self.inner.new_index_file(name, schema).await
        }

        async fn open_index_file(
            &self,
            name: &str,
        ) -> lance_core::Result<Arc<dyn crate::scalar::IndexReader>> {
            let inner = self.inner.open_index_file(name).await?;
            Ok(Arc::new(DelayedMergeReader {
                inner,
                config: self.config.clone(),
            }))
        }

        fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_priority(io_priority),
                config: self.config.clone(),
            })
        }

        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_buffer_size(bytes),
                config: self.config.clone(),
            })
        }

        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> lance_core::Result<crate::scalar::IndexFile> {
            self.inner.copy_index_file(name, dest_store).await
        }

        async fn rename_index_file(
            &self,
            name: &str,
            new_name: &str,
        ) -> lance_core::Result<crate::scalar::IndexFile> {
            self.inner.rename_index_file(name, new_name).await
        }

        async fn delete_index_file(&self, name: &str) -> lance_core::Result<()> {
            self.inner.delete_index_file(name).await
        }

        async fn list_files_with_sizes(&self) -> lance_core::Result<Vec<crate::scalar::IndexFile>> {
            self.inner.list_files_with_sizes().await
        }
    }

    async fn wrapped_segment(
        params: &BloomFilterIndexBuilderParams,
        frag_id: u64,
        config: DelayedMergeConfig,
    ) -> (TempObjDir, Arc<BloomFilterIndex>) {
        let (dir, raw_store, _idx) =
            train_segment(params, &[(frag_id, vec![Some(10), None, Some(30)])]).await;
        let wrapped: Arc<dyn IndexStore> = Arc::new(DelayedMergeStore {
            inner: raw_store,
            config,
        });
        let idx = BloomFilterIndex::load(wrapped, None, &LanceCache::no_cache())
            .await
            .unwrap();
        (dir, idx)
    }

    #[tokio::test]
    async fn test_ordered_merge_loads_meta_and_nulls_concurrently_with_tightest_cap() {
        let params = BloomFilterIndexBuilderParams::new(1000, 0.01);
        let meta_tracker = ConcurrencyTracker::new();
        let null_tracker = ConcurrencyTracker::new();

        // Tightest store parallelism across all participating sources and dest is 2.
        let parallelisms = [64, 2, 32, 16];
        let mut dirs = Vec::new();
        let mut indices = Vec::new();
        let mut filters = Vec::new();
        for (frag_id, io_parallelism) in parallelisms.into_iter().enumerate() {
            let (dir, idx) = wrapped_segment(
                &params,
                frag_id as u64,
                DelayedMergeConfig {
                    io_parallelism,
                    delay: std::time::Duration::from_millis(40),
                    fail_meta: None,
                    fail_null: None,
                    meta_tracker: meta_tracker.clone(),
                    null_tracker: null_tracker.clone(),
                },
            )
            .await;
            dirs.push(dir);
            indices.push(idx);
            filters.push(RoaringBitmap::from_iter([frag_id as u32]));
        }

        let source_refs: Vec<_> = indices
            .iter()
            .zip(filters.iter())
            .map(|(idx, f)| (idx.as_ref(), f))
            .collect();
        let (_dest_dir, raw_dest) = index_store();
        let dest = DelayedMergeStore {
            inner: raw_dest.clone(),
            config: DelayedMergeConfig {
                io_parallelism: 64,
                delay: std::time::Duration::ZERO,
                fail_meta: None,
                fail_null: None,
                meta_tracker: ConcurrencyTracker::new(),
                null_tracker: ConcurrencyTracker::new(),
            },
        };

        let merged_files = super::try_stream_ordered_merge(&source_refs, &params, &dest)
            .await
            .unwrap();
        assert!(merged_files.is_some());

        assert_eq!(meta_tracker.calls(), 4);
        assert!(
            (2..=2).contains(&meta_tracker.peak()),
            "expected meta peak in 2..=2, got {}",
            meta_tracker.peak()
        );
        assert_eq!(meta_tracker.in_flight(), 0);

        assert_eq!(null_tracker.calls(), 4);
        assert!(
            (2..=2).contains(&null_tracker.peak()),
            "expected null peak in 2..=2, got {}",
            null_tracker.peak()
        );
        assert_eq!(null_tracker.in_flight(), 0);

        let merged = load_index(raw_dest).await;
        assert_eq!(zone_fragments(&merged).await, vec![0, 1, 2, 3]);
        assert_eq!(
            null_search(&merged).await,
            exact_nulls(
                NewData::Absent,
                &[1, (1 << 32) + 1, (2 << 32) + 1, (3 << 32) + 1]
            )
        );
    }

    #[tokio::test]
    async fn test_ordered_merge_preserves_first_error_precedence() {
        let params = BloomFilterIndexBuilderParams::new(1000, 0.01);

        // Phase 1: zone meta error precedence (source 0 fails slower than source 1).
        let meta_tracker = ConcurrencyTracker::new();
        let null_tracker = ConcurrencyTracker::new();
        let (_d0, s0) = wrapped_segment(
            &params,
            0,
            DelayedMergeConfig {
                io_parallelism: 4,
                delay: std::time::Duration::from_millis(60),
                fail_meta: Some("first meta boom".to_string()),
                fail_null: None,
                meta_tracker: meta_tracker.clone(),
                null_tracker: null_tracker.clone(),
            },
        )
        .await;
        let (_d1, s1) = wrapped_segment(
            &params,
            1,
            DelayedMergeConfig {
                io_parallelism: 4,
                delay: std::time::Duration::from_millis(5),
                fail_meta: Some("second meta boom".to_string()),
                fail_null: None,
                meta_tracker: meta_tracker.clone(),
                null_tracker: null_tracker.clone(),
            },
        )
        .await;
        let (_d2, s2) = wrapped_segment(
            &params,
            2,
            DelayedMergeConfig {
                io_parallelism: 4,
                delay: std::time::Duration::from_millis(5),
                fail_meta: None,
                fail_null: None,
                meta_tracker: meta_tracker.clone(),
                null_tracker: null_tracker.clone(),
            },
        )
        .await;
        let f0 = RoaringBitmap::from_iter([0]);
        let f1 = RoaringBitmap::from_iter([1]);
        let f2 = RoaringBitmap::from_iter([2]);
        let (_dest_dir, dest) = index_store();
        let err = super::try_stream_ordered_merge(
            &[(s0.as_ref(), &f0), (s1.as_ref(), &f1), (s2.as_ref(), &f2)],
            &params,
            dest.as_ref(),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("first meta boom"),
            "unexpected error: {err}"
        );
        assert_eq!(meta_tracker.in_flight(), 0);

        // Phase 2: null bitmap error precedence (source 0 fails slower than source 1).
        let meta_tracker = ConcurrencyTracker::new();
        let null_tracker = ConcurrencyTracker::new();
        let (_d0, s0) = wrapped_segment(
            &params,
            0,
            DelayedMergeConfig {
                io_parallelism: 4,
                delay: std::time::Duration::from_millis(60),
                fail_meta: None,
                fail_null: Some("first null boom".to_string()),
                meta_tracker: meta_tracker.clone(),
                null_tracker: null_tracker.clone(),
            },
        )
        .await;
        let (_d1, s1) = wrapped_segment(
            &params,
            1,
            DelayedMergeConfig {
                io_parallelism: 4,
                delay: std::time::Duration::from_millis(5),
                fail_meta: None,
                fail_null: Some("second null boom".to_string()),
                meta_tracker: meta_tracker.clone(),
                null_tracker: null_tracker.clone(),
            },
        )
        .await;
        let (_d2, s2) = wrapped_segment(
            &params,
            2,
            DelayedMergeConfig {
                io_parallelism: 4,
                delay: std::time::Duration::from_millis(5),
                fail_meta: None,
                fail_null: None,
                meta_tracker: meta_tracker.clone(),
                null_tracker: null_tracker.clone(),
            },
        )
        .await;
        let err = super::try_stream_ordered_merge(
            &[(s0.as_ref(), &f0), (s1.as_ref(), &f1), (s2.as_ref(), &f2)],
            &params,
            dest.as_ref(),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("first null boom"),
            "unexpected error: {err}"
        );
        assert_eq!(null_tracker.in_flight(), 0);
    }

    #[test]
    fn test_remap_zone_into_bounds_expansion_and_filters_early() {
        #[derive(Debug)]
        struct MapRemapper(HashMap<u64, u64>);
        impl super::RowIdRemapper for MapRemapper {
            fn remap_row_id(&self, row_id: u64) -> Option<u64> {
                self.0.get(&row_id).copied()
            }
            fn remap_row_addrs_tree_map(&self, rows: &RowAddrTreeMap) -> RowAddrTreeMap {
                rows.clone()
            }
            fn remap_row_ids_roaring_tree_map(
                &self,
                rows: &roaring::RoaringTreemap,
            ) -> roaring::RoaringTreemap {
                rows.clone()
            }
            fn remap_row_ids_record_batch(
                &self,
                batch: RecordBatch,
                _col_idx: usize,
            ) -> lance_core::Result<RecordBatch> {
                Ok(batch)
            }
        }

        let mut sbbf = super::SbbfBuilder::new()
            .expected_items(8192)
            .false_positive_probability(0.001)
            .build()
            .unwrap();
        sbbf.insert(&42i32);
        let zone_bytes = sbbf.size_bytes() + super::BLOOMFILTER_ZONE_FIXED_BYTES;
        let bound = ZoneBound {
            fragment_id: 0,
            start: 0,
            length: 8,
        };

        // Map the 8 rows into 4 discontiguous runs in fragment 1 (rows 0, 10, 20, 30)
        // and 4 discontiguous runs in excluded fragment 2 (rows 0, 10, 20, 30).
        let mut mapping = HashMap::new();
        for i in 0..4u64 {
            mapping.insert(i, (1u64 << 32) | (i * 10));
            mapping.insert(4 + i, (2u64 << 32) | (i * 10));
        }
        let remapper = MapRemapper(mapping);
        let keep_frag1 = RoaringBitmap::from_iter([1]);

        // Budget for 2 extra runs fails before cloning any block for 4 kept runs.
        let mut tight_budget = super::RemapExpansionBudget::new(2 * zone_bytes);
        let mut out = Vec::new();
        let err = super::remap_zone_into(
            super::RemapZoneSource {
                bound: &bound,
                has_null: true,
                filter: super::ZoneFilter::Borrowed(&sbbf),
            },
            &remapper,
            &keep_frag1,
            &mut tight_budget,
            &mut out,
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }),
            "expected NotSupported on expansion overflow, got: {err}"
        );
        assert!(out.is_empty(), "must fail before pushing any cloned blocks");
        assert_eq!(tight_budget.used_bytes, 0);

        // Budget for exactly 3 extra runs succeeds because excluded fragment 2's
        // runs are dropped before counting expansion bytes.
        let mut exact_budget = super::RemapExpansionBudget::new(3 * zone_bytes);
        super::remap_zone_into(
            super::RemapZoneSource {
                bound: &bound,
                has_null: true,
                filter: super::ZoneFilter::Owned(sbbf),
            },
            &remapper,
            &keep_frag1,
            &mut exact_budget,
            &mut out,
        )
        .unwrap();
        assert_eq!(out.len(), 4);
        assert_eq!(exact_budget.used_bytes, 3 * zone_bytes);
        assert!(out.iter().all(|block| {
            block.bound.fragment_id == 1 && block.has_null && block.bloom_filter.check(&42i32)
        }));
    }
}
