// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Module for statistics related to the dataset.

mod blob_objects;

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, HashSet, hash_map::Entry},
    future::Future,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering},
    },
};

use arrow_array::{
    Array, ArrayRef, DictionaryArray, Int32Array, RecordBatch, UInt32Array, UInt64Array,
    new_empty_array, types::Int32Type,
};
use arrow_schema::{DataType, Field, Schema};
use arrow_select::concat::concat_batches;
use datafusion::scalar::ScalarValue;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::datatypes::FieldId;
use lance_core::memory::{cached_cgroup_memory_limit_bytes, constrained_cgroup_limit_bytes};
use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::bitmap::BitmapIndex;
use lance_index::scalar::{
    ScalarIndex,
    zonemap::{ZONEMAP_INDEX_FILENAME, ZoneMapIndex},
};
use lance_io::read_budget::{BudgetReader, QueryId, ReadMemoryBudget};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Storage;
use lance_io::utils::tracking_store::IoStats;
use lance_select::{RowAddrSelection, RowAddrTreeMap};
use lance_table::format::{Fragment, IndexMetadata, ROW_ID_FIELD_ID, RowIdMeta};
use roaring::{RoaringBitmap, RoaringTreemap};

use super::index::IndexReadSchedulers;
use super::overlay::{collect_overlay_stale_frags, overlaid_fragments};
use super::rowids::{get_row_id_index_with, load_row_id_sequence, load_row_id_sequences};
use super::transaction::Operation;
use super::{Dataset, fragment::FileFragment, versions};
use crate::index::{
    DatasetIndexExt,
    loading::{DatasetIndexInternalExt, load_all_indices},
    scalar::{open_scalar_index_for_pruning, open_scalar_index_from_metadata_admitted},
};

impl Dataset {
    /// Read IO counters without resetting them.
    /// This includes the primary store and only base stores already opened through this handle.
    /// Stores shared with other handles include their activity too.
    ///
    /// ```
    /// # fn inspect(dataset: &lance::Dataset) {
    /// let bytes = dataset.io_stats_snapshot().read_bytes;
    /// # }
    /// ```
    pub fn io_stats_snapshot(&self) -> IoStats {
        self.io_stats(Storage::io_stats_snapshot)
    }

    /// Read and reset each distinct tracker counted by [Self::io_stats_snapshot].
    /// Resets affect all handles sharing a tracker and occur separately for each tracker.
    ///
    /// ```
    /// # fn measure(dataset: &lance::Dataset) {
    /// let reads = dataset.io_stats_incremental().read_iops;
    /// # }
    /// ```
    pub fn io_stats_incremental(&self) -> IoStats {
        self.io_stats(Storage::io_stats_incremental)
    }

    fn io_stats(&self, collect: fn(&Storage) -> IoStats) -> IoStats {
        let primary = &self.table_state.storage;
        let mut total = collect(primary);
        if self.manifest.base_paths.is_empty() {
            return total;
        }
        let storage = self.table_view().table_storage();
        let mut seen = HashSet::from([primary.io_tracker().counter_id()]);
        for &id in self.manifest.base_paths.keys() {
            if let Some(store) = storage.resolved_storage(Some(id), &self.manifest.base_paths)
                && seen.insert(store.io_tracker().counter_id())
            {
                total += collect(&store);
            }
        }
        total
    }
}

/// Statistics about a single field in the dataset
pub struct FieldStatistics {
    /// Id of the field
    pub id: FieldId,
    /// Amount of data in the field (after compression, if any)
    ///
    /// This will be 0 if the data storage version is less than 2
    pub bytes_on_disk: u64,
}

/// Statistics about the data in the dataset
pub struct DataStatistics {
    /// Statistics about each field in the dataset
    pub fields: Vec<FieldStatistics>,
}

pub trait DatasetStatisticsExt {
    /// Get statistics about the data in the dataset
    fn calculate_data_stats(
        self: &Arc<Self>,
    ) -> impl Future<Output = Result<DataStatistics>> + Send;
}

impl DatasetStatisticsExt for Dataset {
    async fn calculate_data_stats(self: &Arc<Self>) -> Result<DataStatistics> {
        let field_ids = self.schema().field_ids();
        let mut field_stats: HashMap<FieldId, FieldStatistics> =
            HashMap::from_iter(field_ids.iter().map(|id| {
                (
                    *id,
                    FieldStatistics {
                        id: *id,
                        bytes_on_disk: 0,
                    },
                )
            }));
        versions::collect_data_stats(
            self.manifest().data_storage_format.lance_file_format(),
            self,
            &mut field_stats,
        )
        .await?;
        let field_stats = field_ids
            .into_iter()
            .map(|id| field_stats.remove(&id).unwrap())
            .collect();
        Ok(DataStatistics {
            fields: field_stats,
        })
    }
}

pub(super) async fn collect_current_data_stats(
    dataset: &Arc<Dataset>,
    field_stats: &mut HashMap<FieldId, FieldStatistics>,
) -> Result<()> {
    let scan_scheduler = ScanScheduler::new(
        dataset.table_state.storage.clone(),
        SchedulerConfig::max_bandwidth(dataset.table_state.storage.as_ref()),
    );
    let schema = dataset.schema().clone();
    let fragments = dataset
        .table_view()
        .load_all_fragments()
        .await?
        .as_ref()
        .clone();
    futures::stream::iter(fragments)
        .map(|fragment| {
            let file_fragment = FileFragment::new(dataset.clone(), fragment);
            let schema = schema.clone();
            let scan_scheduler = scan_scheduler.clone();
            async move {
                file_fragment
                    .storage_stats_with(&schema, scan_scheduler)
                    .await
            }
        })
        .buffer_unordered(dataset.table_state.storage.io_parallelism())
        .try_for_each(|fragment_stats| {
            for (field_id, bytes) in fragment_stats {
                if let Some(stats) = field_stats.get_mut(&field_id) {
                    stats.bytes_on_disk += bytes;
                }
            }
            futures::future::ready(Ok(()))
        })
        .await
}

/// A read-only handle for cheap, index-derived statistics about a [`Dataset`].
///
/// Obtained via [`Dataset::statistics`]. Groups statistics accessors behind one
/// handle instead of accreting one-off methods on [`Dataset`]. Every accessor is
/// served from index metadata and never scans data.
#[derive(Debug, Clone, Copy)]
pub struct DatasetStatistics<'a> {
    dataset: &'a Dataset,
}

impl<'a> DatasetStatistics<'a> {
    pub(crate) fn new(dataset: &'a Dataset) -> Self {
        Self { dataset }
    }

    /// Global `[min, max]` for `column` from its min/max-capable scalar index
    /// (currently ZoneMap), without a scan.
    ///
    /// `None` unless the column's index segments *jointly* cover every live
    /// fragment and the column can be soundly bounded — fragments appended after
    /// the index was built, a data overlay committed after a segment was built,
    /// or a NaN-bearing column all yield `None`. The disjoint segments of a
    /// multi-segment index are folded together.
    ///
    /// When `Some`, the range is a superset of live values, conservative under
    /// deletion vectors: safe to prune with. See [`ScalarIndex::value_range`].
    ///
    /// [`ScalarIndex::value_range`]: lance_index::scalar::ScalarIndex::value_range
    pub async fn column_value_range(
        &self,
        column: &str,
    ) -> Result<Option<(ScalarValue, ScalarValue)>> {
        let dataset = self.dataset;
        let Some(field) = dataset.schema().field(column) else {
            return Err(Error::invalid_input(format!(
                "column_value_range: column '{column}' not found in dataset schema"
            )));
        };
        let field_id = field.id;
        let field_path = dataset.schema().field_path(field_id)?;

        // A multi-segment ZoneMap is several index entries over the same column,
        // each covering a disjoint fragment subset. Match the field, then the
        // details type (the column may also carry e.g. a BTree).
        let indices = dataset.load_indices().await?;
        let segments: Vec<_> = indices
            .iter()
            .filter(|idx| {
                // A covered index still answers for its keyed column; only
                // the keyed prefix decides whether this index matches, not
                // the full `fields` vector including carried columns.
                idx.keyed_field() == Some(field_id)
            })
            .filter(|idx| {
                idx.index_details
                    .as_ref()
                    .is_some_and(|d| d.type_url.ends_with("ZoneMapIndexDetails"))
            })
            .collect();
        if segments.is_empty() {
            return Ok(None);
        }

        // Soundness: the segments must *jointly* cover every live fragment, else
        // the fold sees only a subset and could prune live rows (e.g. fragments
        // appended after the index was built). Extra dead fragments are harmless.
        let mut covered = RoaringBitmap::new();
        for idx in &segments {
            let Some(bitmap) = idx.fragment_bitmap.as_ref() else {
                return Ok(None);
            };
            covered |= bitmap.clone();
        }
        let live_bitmap = dataset.load_fragment_bitmap().await?;
        if !live_bitmap.as_ref().is_subset(&covered) {
            return Ok(None);
        }

        // Soundness: a data overlay committed after a segment was built can move a value
        // outside that segment's summaries without the ZoneMap ever seeing it, so the fold
        // would no longer bound the live values. There is no way to widen the range without
        // reading the overlay, so report "unknown" instead.
        let all_frags = dataset.load_all_fragments().await?;
        let overlaid = overlaid_fragments(&all_frags);
        if !overlaid.is_empty() {
            let mut stale = RoaringBitmap::new();
            for idx in &segments {
                collect_overlay_stale_frags(idx, &overlaid, &mut stale, dataset.schema())?;
            }
            if !stale.is_disjoint(live_bitmap.as_ref()) {
                return Ok(None);
            }
        }

        // Reduce extrema into a single shared accumulator while each segment's
        // admission guard is still held, returning `()` through the ordered
        // stream so `.buffered(concurrency)` cannot retain large per-segment
        // extrema behind a slow earlier segment while still preserving `#13338`'s
        // bounded concurrency and deterministic manifest-ordered open errors.
        // Once any segment poisons the fold (e.g. NaN), skip per-zone scanning of
        // later segments while still opening every segment to preserve open-error
        // precedence.
        let poisoned = AtomicBool::new(false);
        let folded = Mutex::new(SegmentRangeFold::Empty);
        try_fold_zonemap_segments(
            dataset,
            &segments,
            |_| Ok(field_path.clone()),
            (),
            |_idx, opened| {
                if poisoned.load(Ordering::Relaxed) {
                    return Ok(());
                }
                let projected = project_zonemap_range(opened);
                if matches!(projected, SegmentRangeFold::Poisoned) {
                    poisoned.store(true, Ordering::Relaxed);
                }
                let mut guard = folded
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let prev = std::mem::replace(&mut *guard, SegmentRangeFold::Empty);
                let next = prev.merge(projected);
                if matches!(next, SegmentRangeFold::Poisoned) {
                    poisoned.store(true, Ordering::Relaxed);
                }
                *guard = next;
                Ok(())
            },
            |(), projected| projected,
        )
        .await?;
        Ok(folded
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .into_option())
    }

    /// Returns per-zone statistics for the ZoneMap index named `index_name`.
    ///
    /// The result concatenates same-named physical segments and exposes their
    /// persisted zone entries without reading data files. It is not a snapshot
    /// of the current dataset: `fragment_id` and `zone_start` remain in each
    /// segment's original index address domain, `zone_length` is the recorded
    /// offset span rather than a post-deletion row count, and data overlays or
    /// fragments appended after a segment was built are not represented.
    ///
    /// The columns are `min`, `max`, `null_count`, `nan_count`,
    /// `negative_nan_count`, `fragment_id`, `zone_start`, and `zone_length`.
    /// `negative_nan_count` is null when a legacy zone contains NaNs but did
    /// not persist their sign split.
    ///
    /// The `rows_per_zone` schema metadata is present only when every returned
    /// segment reports the same value. It is omitted when segments use
    /// different values.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// let zones = dataset.statistics().zone_statistics("x_zonemap").await?;
    /// assert_eq!(zones.num_columns(), 8);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn zone_statistics(&self, index_name: &str) -> Result<RecordBatch> {
        let dataset = self.dataset;
        let indices = dataset.load_indices().await?;
        let segments: Vec<_> = indices
            .iter()
            .filter(|idx| idx.name == index_name)
            .filter(|idx| {
                idx.index_details
                    .as_ref()
                    .is_some_and(|details| details.type_url.ends_with("ZoneMapIndexDetails"))
            })
            .collect();
        if segments.is_empty() {
            if indices.iter().any(|idx| idx.name == index_name) {
                return Err(Error::invalid_input(format!(
                    "zone_statistics: index '{index_name}' is not a ZoneMap index"
                )));
            }
            return Err(Error::invalid_input(format!(
                "zone_statistics: index '{index_name}' not found"
            )));
        }

        let (mut batches, common_rows_per_zone, first_proj_err) = try_fold_zonemap_segments(
            dataset,
            &segments,
            |idx| {
                let Some(field_id) = idx.keyed_field() else {
                    return Err(Error::invalid_input(format!(
                        "zone_statistics: index '{index_name}' segment {} has no keyed field",
                        idx.uuid
                    )));
                };
                dataset.schema().field_path(field_id)
            },
            (
                Vec::with_capacity(segments.len()),
                None::<Option<u64>>,
                None::<Error>,
            ),
            |idx, opened| {
                let Some(zonemap) = opened.as_any().downcast_ref::<ZoneMapIndex>() else {
                    return Err(Error::invalid_input(format!(
                        "zone_statistics: index '{index_name}' segment {} is not a ZoneMapIndex",
                        idx.uuid
                    )));
                };
                Ok((zonemap.rows_per_zone(), zonemap.zones_as_batch()?))
            },
            |(mut batches, mut common_rpz, mut first_proj_err), projected| {
                if first_proj_err.is_none() {
                    match projected {
                        Ok((rpz, batch)) => {
                            common_rpz = match common_rpz {
                                None => Some(Some(rpz)),
                                Some(Some(prev)) if prev == rpz => Some(Some(prev)),
                                Some(_) => Some(None),
                            };
                            batches.push(batch);
                        }
                        Err(err) => {
                            batches.clear();
                            first_proj_err = Some(err);
                        }
                    }
                }
                Ok((batches, common_rpz, first_proj_err))
            },
        )
        .await?;

        if let Some(err) = first_proj_err {
            return Err(err);
        }

        if batches.len() == 1 {
            return Ok(batches.remove(0));
        }
        let mut schema = batches[0].schema().as_ref().clone();
        if matches!(common_rows_per_zone, Some(None)) {
            schema.metadata.remove("rows_per_zone");
        }
        let schema = Arc::new(schema);
        concat_batches(&schema, &batches).map_err(|err| {
            Error::invalid_input(format!(
                "zone_statistics: failed to combine segments of '{index_name}': {err}"
            ))
        })
    }

    /// Exact null row positions persisted by a ZoneMap index.
    ///
    /// Returns `None` when any segment of `index_name` has no persisted null
    /// bitmap. Otherwise returns a sorted `uint64` array of the stored null
    /// positions. Values are row addresses when the table does not use stable
    /// row ids, and row ids when it does. The positions come from the index
    /// bitmap and do not scan data files. Later deletions do not remove stored
    /// positions. Each segment leaves out the positions it stored for a fragment
    /// that is still in the table but no longer in the segment's `fragment_bitmap`,
    /// so values replaced by an in-place column rewrite are not reported as null.
    /// The same holds for a fragment that a segment covers when a data overlay
    /// committed after the segment was built replaced its indexed values. That
    /// leaves out the rows the overlay did not touch as well, and positions stored
    /// before a compaction with a deferred index remap or, with stable row ids, an
    /// update moved the row into that fragment. Positions stored for a fragment
    /// that has since left the table, because compaction replaced it or all its
    /// rows were deleted, can still be returned, also when the row is no longer
    /// null. Rebuild the index to get the current positions. After compaction and
    /// version cleanup, stable row ids are recovered from remaining rewrite
    /// metadata when the training snapshot is gone. If those exact positions cannot
    /// be reconstructed, the call returns an error instead of a partial list.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// let null_rows = dataset.statistics().zone_null_rows("x_zonemap").await?;
    /// assert!(null_rows.is_some());
    /// # Ok(())
    /// # }
    /// ```
    pub async fn zone_null_rows(&self, index_name: &str) -> Result<Option<UInt64Array>> {
        let dataset = self.dataset;
        let indices = dataset.load_indices().await?;
        let segments: Vec<_> = indices
            .iter()
            .filter(|idx| idx.name == index_name)
            .filter(|idx| {
                idx.index_details
                    .as_ref()
                    .is_some_and(|details| details.type_url.ends_with("ZoneMapIndexDetails"))
            })
            .collect();
        if segments.is_empty() {
            if indices.iter().any(|idx| idx.name == index_name) {
                return Err(Error::invalid_input(format!(
                    "zone_null_rows: index '{index_name}' is not a ZoneMap index"
                )));
            }
            return Err(Error::invalid_input(format!(
                "zone_null_rows: index '{index_name}' not found"
            )));
        }

        // Resolve each segment in its own address and lineage context before
        // combining results. Stored bitmaps keep training-time fragment ids, so
        // unioning them first would treat provisional or compacted addresses as
        // current dataset rows.
        let stable_row_ids = dataset.manifest.uses_stable_row_ids();
        let live_bitmap = dataset.load_fragment_bitmap().await?;
        let all_frags = dataset.load_all_fragments().await?;
        let overlaid = overlaid_fragments(&all_frags);
        let mut values = Vec::new();
        let mut stored_rows = Vec::new();
        let mut stale_fragments = RoaringBitmap::new();
        let mut lineage_snapshots = HashMap::new();
        let mut remaining_fragments = None;
        for idx in &segments {
            let Some(field_id) = idx.keyed_field() else {
                return Err(Error::invalid_input(format!(
                    "zone_null_rows: index '{index_name}' segment {} has no keyed field",
                    idx.uuid
                )));
            };
            let field_path = dataset.schema().field_path(field_id)?;
            let opened = dataset
                .open_generic_index(&field_path, &idx.uuid, &NoOpMetricsCollector)
                .await?;
            let Some(zonemap) = opened.as_any().downcast_ref::<ZoneMapIndex>() else {
                return Err(Error::invalid_input(format!(
                    "zone_null_rows: index '{index_name}' segment {} is not a ZoneMapIndex",
                    idx.uuid
                )));
            };
            let Some(stored_nulls) = zonemap.persisted_null_rows().await? else {
                return Ok(None);
            };
            let stale = overlay_stale_fragments(dataset, idx, &overlaid)?;
            let withdrawn = withdrawn_fragments(
                live_bitmap.as_ref(),
                idx.fragment_bitmap.as_ref(),
                stored_nulls.as_ref(),
                &idx.local_fragment_aliases,
            ) | &stale;
            if stable_row_ids {
                let aliased = apply_local_fragment_aliases(
                    stored_nulls.as_ref(),
                    &idx.local_fragment_aliases,
                );
                let segment_rows = stable_row_ids_for_segment(
                    dataset,
                    zonemap,
                    idx.dataset_version,
                    &aliased,
                    &withdrawn,
                    &mut lineage_snapshots,
                    &mut remaining_fragments,
                )
                .await?;
                stored_rows.extend(segment_rows);
                stale_fragments |= stale;
            } else {
                let Some(segment_nulls) = zonemap.remapped_null_rows().await? else {
                    return Ok(None);
                };
                let segment_nulls = without_fragments(&segment_nulls, &withdrawn);
                values.extend(expand_null_row_addrs(dataset, &segment_nulls).await?);
            }
        }

        // An update or a deferred compaction can have moved a row into an overlaid
        // fragment after a segment stored it under an older one.
        if !stale_fragments.is_empty() {
            let row_ids = stored_rows.iter().map(|(_, row_id)| *row_id).collect();
            let moved = newest_fragments_listing(dataset, &row_ids, &stale_fragments).await?;
            stored_rows.retain(|(stored_in, row_id)| {
                moved
                    .get(row_id)
                    .is_none_or(|fragment| fragment <= stored_in)
            });
        }
        values.extend(stored_rows.into_iter().map(|(_, row_id)| row_id));

        values.sort_unstable();
        values.dedup();
        Ok(Some(UInt64Array::from(values)))
    }

    /// Per-fragment value counts from a BITMAP index.
    ///
    /// The table has columns `fragment_id`, `value`, and `count`. `value` is
    /// nullable: a null means the indexed column's null value. Counts are
    /// membership at index-build time and do not subtract later deletions.
    ///
    /// `fragment_ids` limits the result to those fragments. An empty list, or
    /// a selection outside the current BITMAP coverage, returns a zero-row
    /// table with the same three columns. Segments of the named index are
    /// opened and their `RowAddrTreeMap` postings decoded from the canonical
    /// `bitmap_page_lookup.lance` file, the same lookup queries read.
    /// Row-address and row-id domains are both attributed back to fragment
    /// ids. Each segment contributes only fragments in its current
    /// `fragment_bitmap`, so postings left behind after an in-place rewrite
    /// are not counted with a later replacement. A fragment whose indexed
    /// values were replaced by a data overlay committed after the segment was
    /// built is left out in the same way, including its rows that the overlay
    /// did not touch, until the index is rebuilt.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// let counts = dataset
    ///     .statistics()
    ///     .bitmap_value_counts("status_bitmap", None)
    ///     .await?;
    /// assert_eq!(counts.schema().field(0).name(), "fragment_id");
    /// # Ok(())
    /// # }
    /// ```
    pub async fn bitmap_value_counts(
        &self,
        index_name: &str,
        fragment_ids: Option<&[u32]>,
    ) -> Result<RecordBatch> {
        let lease = zonemap_stats_limiter_for_dataset(self.dataset).await;
        let limiter = lease.limiter();
        self.bitmap_value_counts_with_limiter(index_name, fragment_ids, limiter)
            .await
    }

    async fn bitmap_value_counts_with_limiter(
        &self,
        index_name: &str,
        fragment_ids: Option<&[u32]>,
        limiter: Arc<ZoneMapStatsLimiter>,
    ) -> Result<RecordBatch> {
        let dataset = self.dataset;
        let indices = dataset.load_indices().await?;
        let segments: Vec<_> = indices
            .iter()
            .filter(|idx| idx.name == index_name)
            .filter(|idx| {
                idx.index_details
                    .as_ref()
                    .is_some_and(|details| details.type_url.ends_with("BitmapIndexDetails"))
            })
            .collect();
        if segments.is_empty() {
            if indices.iter().any(|idx| idx.name == index_name) {
                return Err(Error::invalid_input(format!(
                    "bitmap_value_counts: index '{index_name}' is not a BITMAP index"
                )));
            }
            return Err(Error::invalid_input(format!(
                "bitmap_value_counts: index '{index_name}' not found"
            )));
        }

        let fragment_filter = fragment_ids.map(|ids| ids.iter().copied().collect::<HashSet<_>>());
        let resolved_fragments = dataset.load_all_fragments().await?;
        let live_bitmap = dataset.load_fragment_bitmap().await?;
        let physical_rows = fragment_physical_rows(&resolved_fragments);
        let overlaid = overlaid_fragments(&resolved_fragments);
        let stable_row_ids = dataset.manifest.uses_stable_row_ids();
        let row_id_index = if stable_row_ids {
            get_row_id_index_with(dataset, false).await?
        } else {
            None
        };

        let mut value_type: Option<DataType> = None;
        let mut counts: HashMap<(u32, CountKey), u64> = HashMap::new();
        let mut merge_segment = |(segment_type, segment_counts): (
            DataType,
            HashMap<(u32, CountKey), u64>,
        )|
         -> Result<()> {
            match &value_type {
                Some(existing) if existing != &segment_type => {
                    return Err(Error::invalid_input(format!(
                        "bitmap_value_counts: index '{index_name}' segments disagree on value type ({existing:?} vs {segment_type:?})"
                    )));
                }
                None => value_type = Some(segment_type),
                Some(_) => {}
            }
            for (key, count) in segment_counts {
                *counts.entry(key).or_insert(0) += count;
            }
            Ok(())
        };

        if segments.len() <= 1 {
            if let Some(idx) = segments.first() {
                let Some(field_id) = idx.keyed_field() else {
                    return Err(Error::invalid_input(format!(
                        "bitmap_value_counts: index '{index_name}' segment {} has no keyed field",
                        idx.uuid
                    )));
                };
                let field_path = dataset.schema().field_path(field_id)?;
                let loaded = load_and_fold_bitmap_segment(
                    dataset,
                    idx,
                    &field_path,
                    stable_row_ids,
                    None,
                    fragment_filter.as_ref(),
                    &live_bitmap,
                    &overlaid,
                    &physical_rows,
                    row_id_index.as_deref(),
                )
                .await?;
                merge_segment(loaded)?;
            }
        } else {
            // Reuse one manifest index listing across all segments so manifests
            // without an ETag do not re-read storage on every segment open, and
            // share read schedulers per resolved object store.
            let stored = load_all_indices(dataset).await?;
            let stored = stored.as_slice();
            let concurrency = segment_open_concurrency(dataset, &segments).await?;
            let schedulers = IndexReadSchedulers::default();
            let schedulers = &schedulers;
            let limiter = &limiter;
            let limit = limiter.budget.limit();
            let is_constrained = limiter.is_constrained();
            let fragment_filter = fragment_filter.as_ref();
            let live_bitmap = live_bitmap.as_ref();
            let overlaid = &overlaid;
            let physical_rows = &physical_rows;
            let row_id_index = row_id_index.as_deref();
            let futures: Vec<_> = segments
                .iter()
                .copied()
                .map(|idx| async move {
                    let Some(field_id) = idx.keyed_field() else {
                        return Err(Error::invalid_input(format!(
                            "bitmap_value_counts: index '{index_name}' segment {} has no keyed field",
                            idx.uuid
                        )));
                    };
                    let field_path = dataset.schema().field_path(field_id)?;
                    let file_bytes = bitmap_lookup_file_size_bytes(idx);
                    let estimate = bitmap_segment_estimate_bytes(file_bytes, limit, is_constrained);

                    // Strict lock hierarchy: acquire the constrained concurrency slot
                    // BEFORE reserving on the shared `BudgetReader`.
                    let _slot = match &limiter.constrained_slots {
                        Some(sem) => Some(
                            Arc::clone(sem)
                                .acquire_owned()
                                .await
                                .expect("bitmap stats semaphore is never closed"),
                        ),
                        None => None,
                    };
                    let _reservation = limiter.reader.admission().reserve_when(|| Some(estimate)).await;

                    // Fold postings and drop decoded bitmaps, opened index, and budget
                    // guards inside the future before yielding into `buffered(concurrency)`.
                    let folded = load_and_fold_bitmap_segment(
                        dataset,
                        idx,
                        &field_path,
                        stable_row_ids,
                        Some((stored, schedulers)),
                        fragment_filter,
                        live_bitmap,
                        overlaid,
                        physical_rows,
                        row_id_index,
                    )
                    .await;
                    drop(_reservation);
                    drop(_slot);
                    folded
                })
                .collect();

            let mut stream = std::pin::pin!(stream::iter(futures).buffered(concurrency));
            while let Some(loaded) = stream.try_next().await? {
                merge_segment(loaded)?;
            }
        }

        let value_type = value_type.unwrap_or(DataType::Null);
        counts_to_batch(counts, &value_type)
    }
}

fn apply_local_fragment_aliases(
    null_addrs: &RowAddrTreeMap,
    aliases: &BTreeMap<u32, u32>,
) -> RowAddrTreeMap {
    if aliases.is_empty() {
        return null_addrs.clone();
    }
    let mut translated = RowAddrTreeMap::new();
    for (fragment, selection) in null_addrs.iter() {
        let fragment = aliases.get(fragment).copied().unwrap_or(*fragment);
        let mut selected = RowAddrTreeMap::new();
        match selection {
            RowAddrSelection::Full => selected.insert_fragment(fragment),
            RowAddrSelection::Partial(offsets) => {
                selected.insert_bitmap(fragment, offsets.clone());
            }
        }
        translated |= selected;
    }
    translated
}

/// Fragments the segment covers whose indexed values were replaced by a data
/// overlay committed after the segment was built.
fn overlay_stale_fragments(
    dataset: &Dataset,
    idx: &IndexMetadata,
    overlaid: &HashMap<u32, &Fragment>,
) -> Result<RoaringBitmap> {
    let mut stale = RoaringBitmap::new();
    collect_overlay_stale_frags(idx, overlaid, &mut stale, dataset.schema())?;
    Ok(stale)
}

/// The newest of `fragments` that lists each of `row_ids`, for the rows any of them lists.
///
/// A row that moves keeps its id and goes to a newer fragment. The older one still lists
/// it, and a deletion does not change what a fragment lists.
async fn newest_fragments_listing(
    dataset: &Dataset,
    row_ids: &RoaringTreemap,
    fragments: &RoaringBitmap,
) -> Result<HashMap<u64, u32>> {
    let ids: Vec<u64> = fragments.iter().map(u64::from).collect();
    let fragments: Vec<Fragment> = dataset
        .load_fragments(&ids)
        .await?
        .into_iter()
        .flatten()
        .map(Cow::into_owned)
        .collect();
    let mut sequences = std::pin::pin!(load_row_id_sequences(dataset, &fragments));
    let mut newest: HashMap<u64, u32> = HashMap::new();
    while let Some((fragment_id, sequence)) = sequences.try_next().await? {
        for row_id in sequence.to_treemap() & row_ids {
            let fragment = newest.entry(row_id).or_insert(fragment_id);
            *fragment = fragment_id.max(*fragment);
        }
    }
    Ok(newest)
}

/// Fragments a segment stored null positions for that are still in the table
/// but no longer in the segment's coverage.
///
/// An in-place column rewrite removes a fragment from the segment's coverage
/// and leaves its positions in the index file, where they describe values
/// that were replaced. The ids are the committed ones, after `aliases`. A
/// fragment that is no longer in the table is never listed: deletion and
/// compaction do not remove stored positions.
fn withdrawn_fragments(
    live: &RoaringBitmap,
    segment_coverage: Option<&RoaringBitmap>,
    stored_nulls: &RowAddrTreeMap,
    aliases: &BTreeMap<u32, u32>,
) -> RoaringBitmap {
    let Some(coverage) = segment_coverage else {
        return RoaringBitmap::new();
    };
    stored_nulls
        .iter()
        .map(|(fragment_id, _)| aliases.get(fragment_id).copied().unwrap_or(*fragment_id))
        .filter(|fragment_id| live.contains(*fragment_id) && !coverage.contains(*fragment_id))
        .collect()
}

/// `null_addrs` without the positions of the `withdrawn` fragments.
///
/// A fragment that lost its coverage was not compacted, so it has the same id
/// before and after fragment-reuse remapping. An overlaid fragment can be the
/// output of a deferred compaction, and then only remapped positions name it.
fn without_fragments<'a>(
    null_addrs: &'a RowAddrTreeMap,
    withdrawn: &RoaringBitmap,
) -> Cow<'a, RowAddrTreeMap> {
    if withdrawn.is_empty() {
        return Cow::Borrowed(null_addrs);
    }
    let mut kept = null_addrs.clone();
    kept.retain_fragments(
        null_addrs
            .iter()
            .map(|(fragment_id, _)| *fragment_id)
            .filter(|fragment_id| !withdrawn.contains(*fragment_id)),
    );
    Cow::Owned(kept)
}

async fn segment_fragments_present(dataset: &Dataset, null_addrs: &RowAddrTreeMap) -> Result<bool> {
    let live = dataset.load_fragment_bitmap().await?;
    Ok(null_addrs
        .iter()
        .all(|(fragment_id, _)| live.contains(*fragment_id)))
}

async fn lineage_snapshot<'a>(
    dataset: &'a Dataset,
    dataset_version: u64,
    cache: &'a mut HashMap<u64, Dataset>,
) -> Result<&'a Dataset> {
    if dataset_version == 0 || dataset_version == dataset.version().version {
        return Ok(dataset);
    }
    if let Entry::Vacant(entry) = cache.entry(dataset_version) {
        entry.insert(dataset.checkout_version(dataset_version).await?);
    }
    cache.get(&dataset_version).ok_or_else(|| {
        Error::internal(format!(
            "zone_null_rows: missing cached lineage snapshot for dataset version {dataset_version}"
        ))
    })
}

async fn stable_row_ids_for_segment(
    dataset: &Dataset,
    zonemap: &ZoneMapIndex,
    dataset_version: u64,
    stored_nulls: &RowAddrTreeMap,
    withdrawn: &RoaringBitmap,
    lineage_snapshots: &mut HashMap<u64, Dataset>,
    remaining_fragments: &mut Option<HashMap<u32, Fragment>>,
) -> Result<Vec<(u32, u64)>> {
    let aliased_nulls = without_fragments(stored_nulls, withdrawn);
    let aliased_nulls: &RowAddrTreeMap = &aliased_nulls;

    // Live fragments still hold the stored addresses, including after cleanup
    // removes the training snapshot. Resolve IDs from the current snapshot and
    // skip retained-history reconstruction.
    if segment_fragments_present(dataset, aliased_nulls).await? {
        let addresses = expand_null_row_addrs(dataset, aliased_nulls).await?;
        return row_addrs_to_stable_row_ids(dataset, &addresses).await;
    }

    // Persisted IDs come from the segment's own lineage: stored addresses,
    // after alias translation, belong to the fragments that existed when the
    // segment was trained or last updated. Compaction removes those fragments
    // from the current snapshot, so looking them up on the live dataset would
    // either miss the fragment or read IDs from an unrelated replacement.
    if let Ok(lineage) = lineage_snapshot(dataset, dataset_version, lineage_snapshots).await
        && segment_fragments_present(lineage, aliased_nulls).await?
    {
        let addresses = expand_null_row_addrs(lineage, aliased_nulls).await?;
        return row_addrs_to_stable_row_ids(lineage, &addresses).await;
    }

    // Cleanup can delete the training snapshot while leaving rewrite
    // transactions that still carry the retired fragments' row-id sequences.
    // Those sequences recover the stored ids, including rows deleted before
    // compaction. Share one history scan across every affected segment.
    if let Some(row_ids) =
        stable_row_ids_from_remaining_fragments(dataset, aliased_nulls, remaining_fragments).await?
    {
        return Ok(row_ids);
    }

    // Fragment reuse can translate surviving addresses after the training
    // snapshot is gone. It drops rows deleted before compaction, so a shorter
    // remapped set is not the exact stored positions.
    // Compare the counts before leaving out the withdrawn fragments, so this
    // step accepts and refuses the same segments as it would without them.
    let stored_count = count_null_row_addrs(stored_nulls);
    let Some(remapped) = zonemap.remapped_null_rows().await? else {
        return Err(Error::invalid_input(
            "zone_null_rows: persisted null bitmap disappeared while resolving stable row ids",
        ));
    };
    if stored_count.is_some() && count_null_row_addrs(&remapped) == stored_count {
        let remapped = without_fragments(&remapped, withdrawn);
        if segment_fragments_present(dataset, &remapped).await? {
            let addresses = expand_null_row_addrs(dataset, &remapped).await?;
            return row_addrs_to_stable_row_ids(dataset, &addresses).await;
        }
    }

    Err(Error::invalid_input(
        "zone_null_rows: exact stored null positions cannot be reconstructed from remaining dataset metadata",
    ))
}

fn count_null_row_addrs(null_addrs: &RowAddrTreeMap) -> Option<usize> {
    // Full-fragment selections cannot be counted without the training-time
    // physical row count, so they are not treated as a complete remap.
    null_addrs.row_addrs().map(|addrs| addrs.count())
}

/// Cap concurrent transaction / row-id sequence loads in `zone_null_rows`
/// history fallback to bound in-flight metadata behind a slow or failing head
/// read on high-parallelism object stores.
const MAX_ZONE_NULL_HISTORY_CONCURRENCY: usize = 16;

async fn load_rewrite_fragments_for_versions(
    dataset: &Dataset,
    version_numbers: Vec<u64>,
    fragments: &mut HashMap<u32, Fragment>,
) -> Result<()> {
    let concurrency = dataset
        .table_state
        .storage
        .io_parallelism()
        .clamp(1, MAX_ZONE_NULL_HISTORY_CONCURRENCY);
    let load_rewrite_fragments = |version_number: u64| async move {
        let Some(transaction) = dataset.read_transaction_by_version(version_number).await? else {
            return Ok::<Option<Vec<Fragment>>, Error>(None);
        };
        let Operation::Rewrite { groups, .. } = transaction.operation else {
            return Ok(None);
        };
        let old_fragments = groups
            .into_iter()
            .flat_map(|group| group.old_fragments)
            .collect::<Vec<_>>();
        Ok(Some(old_fragments))
    };
    if version_numbers.len() > 1 && concurrency > 1 {
        let mut tx_stream = stream::iter(
            version_numbers
                .into_iter()
                .map(load_rewrite_fragments)
                .collect::<Vec<_>>(),
        )
        .buffered(concurrency);
        while let Some(maybe_old_fragments) = tx_stream.try_next().await? {
            if let Some(old_fragments) = maybe_old_fragments {
                for fragment in old_fragments {
                    fragments.entry(fragment.id as u32).or_insert(fragment);
                }
            }
        }
    } else {
        for version_number in version_numbers {
            if let Some(old_fragments) = load_rewrite_fragments(version_number).await? {
                for fragment in old_fragments {
                    fragments.entry(fragment.id as u32).or_insert(fragment);
                }
            }
        }
    }
    Ok(())
}

async fn remaining_fragments_for_row_ids<'a>(
    dataset: &Dataset,
    cache: &'a mut Option<HashMap<u32, Fragment>>,
) -> Result<&'a HashMap<u32, Fragment>> {
    if cache.is_none() {
        let mut fragments = HashMap::new();
        for fragment in dataset.table_view().load_all_fragments().await?.iter() {
            fragments.insert(fragment.id as u32, fragment.clone());
        }
        let version_numbers = dataset
            .versions()
            .await?
            .into_iter()
            .map(|version| version.version)
            .collect();
        load_rewrite_fragments_for_versions(dataset, version_numbers, &mut fragments).await?;
        *cache = Some(fragments);
    }
    cache.as_ref().ok_or_else(|| {
        Error::internal("zone_null_rows: missing cached remaining fragment metadata")
    })
}

fn fragment_map_covers_nulls(
    fragments: &HashMap<u32, Fragment>,
    null_addrs: &RowAddrTreeMap,
) -> bool {
    null_addrs
        .iter()
        .all(|(fragment_id, _)| fragments.contains_key(fragment_id))
}

async fn stable_row_ids_from_remaining_fragments(
    dataset: &Dataset,
    aliased_nulls: &RowAddrTreeMap,
    remaining_fragments: &mut Option<HashMap<u32, Fragment>>,
) -> Result<Option<Vec<(u32, u64)>>> {
    let fragments = remaining_fragments_for_row_ids(dataset, remaining_fragments).await?;
    if !fragment_map_covers_nulls(fragments, aliased_nulls) {
        return Ok(None);
    }
    let mut seen = HashSet::new();
    let mut to_load = Vec::new();
    for (fragment_id, _) in aliased_nulls.iter() {
        let fragment = fragments.get(fragment_id).ok_or_else(|| {
            Error::invalid_input(format!(
                "zone_null_rows: fragment {fragment_id} is missing from remaining dataset metadata"
            ))
        })?;
        if seen.insert(*fragment_id) {
            to_load.push((*fragment_id, fragment));
        }
    }
    let mut sequences = HashMap::with_capacity(to_load.len());
    let concurrency = if to_load.len() > 1 {
        let storage = dataset.table_view().table_storage();
        let mut min_parallelism = dataset.table_state.storage.io_parallelism().max(1);
        let mut seen_bases = HashSet::new();
        for (_, fragment) in &to_load {
            if matches!(fragment.row_id_meta, Some(RowIdMeta::Column))
                && let Ok(Some(data_file)) = fragment.row_lineage_file(ROW_ID_FIELD_ID)
                && let Some(base_id) = data_file.base_id
                && seen_bases.insert(base_id)
                && let Ok(store) = storage
                    .storage(Some(base_id), &dataset.manifest.base_paths)
                    .await
            {
                min_parallelism = min_parallelism.min(store.io_parallelism().max(1));
            }
        }
        min_parallelism
            .min(to_load.len())
            .clamp(1, MAX_ZONE_NULL_HISTORY_CONCURRENCY)
    } else {
        1
    };
    if to_load.len() > 1 && concurrency > 1 {
        let mut seq_stream = stream::iter(
            to_load
                .into_iter()
                .map(|(fragment_id, fragment)| async move {
                    load_row_id_sequence(dataset, fragment)
                        .await
                        .map(|sequence| (fragment_id, sequence))
                })
                .collect::<Vec<_>>(),
        )
        .buffered(concurrency);
        while let Some(result) = seq_stream.next().await {
            match result {
                Ok((fragment_id, sequence)) => {
                    sequences.insert(fragment_id, sequence);
                }
                Err(_) => return Ok(None),
            }
        }
    } else {
        for (fragment_id, fragment) in to_load {
            match load_row_id_sequence(dataset, fragment).await {
                Ok(sequence) => {
                    sequences.insert(fragment_id, sequence);
                }
                Err(_) => return Ok(None),
            }
        }
    }
    let mut row_ids = Vec::new();
    for (fragment_id, selection) in aliased_nulls.iter() {
        let fragment = fragments.get(fragment_id).ok_or_else(|| {
            Error::invalid_input(format!(
                "zone_null_rows: fragment {fragment_id} is missing from remaining dataset metadata"
            ))
        })?;
        let Some(sequence) = sequences.get(fragment_id) else {
            return Ok(None);
        };
        match selection {
            RowAddrSelection::Full => {
                let Some(physical_rows) = fragment.physical_rows else {
                    return Ok(None);
                };
                row_ids.reserve(physical_rows);
                for offset in 0..physical_rows {
                    let Some(row_id) = sequence.get(offset) else {
                        return Ok(None);
                    };
                    row_ids.push((*fragment_id, row_id));
                }
            }
            RowAddrSelection::Partial(offsets) => {
                row_ids.reserve(offsets.len() as usize);
                for offset in offsets {
                    let Some(row_id) = sequence.get(offset as usize) else {
                        return Ok(None);
                    };
                    row_ids.push((*fragment_id, row_id));
                }
            }
        }
    }
    Ok(Some(row_ids))
}

async fn expand_null_row_addrs(dataset: &Dataset, null_addrs: &RowAddrTreeMap) -> Result<Vec<u64>> {
    let full_ids: Vec<u64> = null_addrs
        .iter()
        .filter_map(|(fragment_id, sel)| {
            matches!(sel, RowAddrSelection::Full).then_some(u64::from(*fragment_id))
        })
        .collect();
    let full_frags: HashMap<u32, Fragment> = if full_ids.is_empty() {
        HashMap::new()
    } else {
        dataset
            .load_fragments(&full_ids)
            .await?
            .into_iter()
            .flatten()
            .map(|f| {
                let frag = f.into_owned();
                (frag.id as u32, frag)
            })
            .collect()
    };
    let mut values = Vec::new();
    for (fragment_id, selection) in null_addrs.iter() {
        match selection {
            RowAddrSelection::Full => {
                let physical_rows = full_frags
                    .get(fragment_id)
                    .and_then(|fragment| fragment.physical_rows)
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "zone_null_rows: fragment {fragment_id} is fully selected but has no physical row count"
                        ))
                    })?;
                values.reserve(physical_rows);
                for offset in 0..physical_rows as u32 {
                    values.push(RowAddress::new_from_parts(*fragment_id, offset).into());
                }
            }
            RowAddrSelection::Partial(offsets) => {
                values.reserve(offsets.len() as usize);
                for offset in offsets {
                    values.push(RowAddress::new_from_parts(*fragment_id, offset).into());
                }
            }
        }
    }
    Ok(values)
}

async fn row_addrs_to_stable_row_ids(
    dataset: &Dataset,
    row_addrs: &[u64],
) -> Result<Vec<(u32, u64)>> {
    let mut sequences = HashMap::new();
    let mut row_ids = Vec::with_capacity(row_addrs.len());
    for &row_addr in row_addrs {
        let address = RowAddress::from(row_addr);
        let fragment_id = address.fragment_id();
        let sequence = if let Some(sequence) = sequences.get(&fragment_id) {
            sequence
        } else {
            let fragment = dataset
                .load_fragment(u64::from(fragment_id))
                .await?
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "zone_null_rows: fragment {fragment_id} is missing from the dataset"
                    ))
                })?;
            sequences.insert(fragment_id, load_row_id_sequence(dataset, &fragment).await?);
            sequences.get(&fragment_id).expect("sequence just inserted")
        };
        let Some(row_id) = sequence.get(address.row_offset() as usize) else {
            return Err(Error::invalid_input(format!(
                "zone_null_rows: fragment {fragment_id} has no row id at offset {}",
                address.row_offset()
            )));
        };
        row_ids.push((fragment_id, row_id));
    }
    Ok(row_ids)
}

/// Compute the tightest `io_parallelism` across the distinct object stores
/// backing `segments`, resolving bases in manifest traversal order.
async fn segment_open_concurrency(dataset: &Dataset, segments: &[&IndexMetadata]) -> Result<usize> {
    if segments.len() <= 1 {
        return Ok(1);
    }
    let mut seen_bases = Vec::<Option<u32>>::new();
    let mut min_parallelism = usize::MAX;
    for idx in segments {
        if !seen_bases.contains(&idx.base_id) {
            seen_bases.push(idx.base_id);
            let store = dataset.storage_for_index(idx).await?;
            min_parallelism = min_parallelism.min(store.io_parallelism().max(1));
        }
    }
    Ok(min_parallelism.min(segments.len()).max(1))
}

/// Minimum cgroup-derived ZoneMap decode budget (1 MiB).
const MIN_CGROUP_ZONEMAP_DECODE_BUDGET_BYTES: u64 = 1024 * 1024;
/// Default ZoneMap decode budget under ample memory (`>= 2 GiB` cgroup or uncapped).
/// Its 7/8 read-ahead share (224 MiB) lets standard multi-segment ZoneMaps run at
/// full S3 `io_parallelism = 64` while still bounding pathological giant segments.
const DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES: u64 = 256 * 1024 * 1024;
/// Fraction of a constrained `< 2 GiB` cgroup limit allocated to concurrent
/// ZoneMap decoding (`96 MiB / 6 = 16 MiB`).
const CONSTRAINED_CGROUP_BUDGET_DIVISOR: u64 = 6;
/// Permanent shared concurrency ceiling for multi-segment ZoneMap statistics
/// under constrained memory (`limit < 256 MiB`).
const CONSTRAINED_MAX_IN_FLIGHT_OPENS: usize = 4;
/// Fixed-point scale (1/16) for compressed-to-decoded expansion ratio feedback.
const ZONEMAP_EXPANSION_FP_SCALE: u64 = 16;
/// Conservative initial compressed-to-decoded expansion ratio (8.0x).
const INITIAL_ZONEMAP_EXPANSION_FP: u64 = 8 * ZONEMAP_EXPANSION_FP_SCALE;
/// Upper guard against arithmetic overflow on pathological expansion ratios.
const MAX_ZONEMAP_EXPANSION_FP: u64 = 1024 * ZONEMAP_EXPANSION_FP_SCALE;
/// Floor for known-size per-segment admission estimates (64 KiB).
const MIN_ZONEMAP_ESTIMATE_BYTES: u64 = 64 * 1024;

/// Independent admission limiter for multi-segment ZoneMap statistics calls.
///
/// Uses its own `ReadMemoryBudget` and single shared `BudgetReader` rather than
/// waiting on `Session::read_budget()`, so a paused `Dataset::scan()` holding
/// the session's overdraft can never deadlock `column_value_range` or
/// `zone_statistics`. Sharing one `BudgetReader` across concurrent statistics
/// calls prevents a second call from acquiring a fresh-reader overdraft while a
/// first call already holds `>= limit` bytes (e.g. unknown-size or oversized
/// decodes). The single-segment fast path bypasses this limiter.
#[derive(Debug)]
pub(crate) struct ZoneMapStatsLimiter {
    pub(crate) budget: Arc<ReadMemoryBudget>,
    pub(crate) reader: BudgetReader,
    pub(crate) constrained_slots: Option<Arc<tokio::sync::Semaphore>>,
}

fn effective_zonemap_decode_budget(session_limit: Option<u64>, cgroup_limit: Option<u64>) -> u64 {
    let cgroup_budget = match constrained_cgroup_limit_bytes(cgroup_limit) {
        Some(c) => (c / CONSTRAINED_CGROUP_BUDGET_DIVISOR).clamp(
            MIN_CGROUP_ZONEMAP_DECODE_BUDGET_BYTES,
            DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES,
        ),
        None => DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES,
    };
    match session_limit {
        Some(s) => s.min(cgroup_budget).max(1),
        None => cgroup_budget,
    }
}

impl ZoneMapStatsLimiter {
    #[cfg(test)]
    pub(crate) fn for_limits(session_limit: Option<u64>, cgroup_limit: Option<u64>) -> Self {
        Self::for_effective_limit(effective_zonemap_decode_budget(session_limit, cgroup_limit))
    }

    pub(crate) fn for_effective_limit(limit: u64) -> Self {
        let limit = limit.max(1);
        let is_constrained = limit < DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES;
        let budget = Arc::new(ReadMemoryBudget::new(limit));
        let reader = budget.reader(QueryId::unique());
        let constrained_slots = is_constrained
            .then(|| Arc::new(tokio::sync::Semaphore::new(CONSTRAINED_MAX_IN_FLIGHT_OPENS)));
        Self {
            budget,
            reader,
            constrained_slots,
        }
    }

    pub(crate) fn is_constrained(&self) -> bool {
        self.constrained_slots.is_some()
    }
}

type StatsLimiterDomain = Arc<tokio::sync::RwLock<Option<Arc<ZoneMapStatsLimiter>>>>;

struct PidStatsLimiterDomain {
    pid: u32,
    domain: StatsLimiterDomain,
}

/// Shared read lease holding a [`ZoneMapStatsLimiter`] generation active for
/// the duration of one statistics operation.
///
/// While any lease is alive, an effective-limit resize transition blocks on
/// the domain's fair write-preferring `RwLock`, preventing overlapping
/// overdrafts across limiter generations.
struct StatsLimiterLease {
    _guard: tokio::sync::OwnedRwLockReadGuard<Option<Arc<ZoneMapStatsLimiter>>>,
    limiter: Arc<ZoneMapStatsLimiter>,
}

impl StatsLimiterLease {
    fn limiter(&self) -> Arc<ZoneMapStatsLimiter> {
        Arc::clone(&self.limiter)
    }
}

/// Resize-aware, PID-isolated holder for a shared [`ZoneMapStatsLimiter`].
///
/// Stores the active `tokio::sync::RwLock` domain behind an `AtomicPtr` keyed
/// by `std::process::id()`. If a process forks while another thread holds an
/// internal lock, the child observes a different PID and installs a fresh
/// domain rather than touching inherited synchronization state.
pub(crate) struct CachedZoneMapStatsLimiter {
    slot: AtomicPtr<PidStatsLimiterDomain>,
}

impl std::fmt::Debug for CachedZoneMapStatsLimiter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedZoneMapStatsLimiter")
            .finish_non_exhaustive()
    }
}

impl Drop for CachedZoneMapStatsLimiter {
    fn drop(&mut self) {
        let ptr = *self.slot.get_mut();
        if !ptr.is_null() {
            // SAFETY: `self` is uniquely owned in `Drop`, and non-null pointers
            // come from `Box::into_raw` in `domain_for_pid`. Only reclaim
            // domains created in this process; a pointer inherited across
            // `fork()` may contain locked parent synchronization state and is
            // intentionally leaked.
            let pid = unsafe { (*ptr).pid };
            if pid == std::process::id() {
                // SAFETY: `self` is uniquely owned in `Drop`, `ptr` came from
                // `Box::into_raw` in `domain_for_pid`, and `pid == std::process::id()`
                // guarantees this domain was created in the current process (not
                // inherited across `fork()`), so reclaiming it is sound.
                unsafe { drop(Box::from_raw(ptr)) };
            }
        }
    }
}

impl CachedZoneMapStatsLimiter {
    pub(crate) const fn new() -> Self {
        Self {
            slot: AtomicPtr::new(std::ptr::null_mut()),
        }
    }

    fn domain_for_pid(&self, pid: u32) -> StatsLimiterDomain {
        loop {
            let current = self.slot.load(Ordering::Acquire);
            // SAFETY: non-null values of `slot` come from `Box::into_raw` below
            // and remain valid until `Drop` (when no concurrent callers exist).
            if let Some(installed) = unsafe { current.as_ref() }
                && installed.pid == pid
            {
                return Arc::clone(&installed.domain);
            }
            let fresh = Box::into_raw(Box::new(PidStatsLimiterDomain {
                pid,
                domain: Arc::new(tokio::sync::RwLock::new(None)),
            }));
            match self
                .slot
                .compare_exchange(current, fresh, Ordering::AcqRel, Ordering::Acquire)
            {
                // SAFETY: `fresh` came from `Box::into_raw` above and `slot`
                // now owns it. Any superseded non-null `current` belonged to a
                // parent PID and is intentionally leaked so concurrent readers
                // in the child never observe a freed pointer.
                Ok(_) => return Arc::clone(&unsafe { &*fresh }.domain),
                // SAFETY: another thread installed its domain first, so `fresh`
                // was never shared and can be freed here.
                Err(_) => drop(unsafe { Box::from_raw(fresh) }),
            }
        }
    }

    async fn acquire(&self, session_limit: Option<u64>) -> StatsLimiterLease {
        self.acquire_with(
            std::process::id(),
            session_limit,
            cached_cgroup_memory_limit_bytes,
        )
        .await
    }

    async fn acquire_with<F>(
        &self,
        pid: u32,
        session_limit: Option<u64>,
        read_cgroup_limit: F,
    ) -> StatsLimiterLease
    where
        F: Fn() -> Option<u64>,
    {
        let domain = self.domain_for_pid(pid);
        {
            let guard = Arc::clone(&domain).read_owned().await;
            if let Some(limiter) = guard.as_ref() {
                let target_limit =
                    effective_zonemap_decode_budget(session_limit, read_cgroup_limit());
                if limiter.budget.limit() == target_limit {
                    let limiter = Arc::clone(limiter);
                    return StatsLimiterLease {
                        _guard: guard,
                        limiter,
                    };
                }
            }
        }

        // Uninitialized or effective budget changed: drain all active leases on
        // the prior generation via Tokio's fair write-preferring RwLock before
        // installing a new limiter, then re-sample under write lock so a
        // delayed stale sample can never reinstall an older generation.
        let mut write_guard = Arc::clone(&domain).write_owned().await;
        let fresh_limit = effective_zonemap_decode_budget(session_limit, read_cgroup_limit());
        let limiter = match write_guard.as_ref() {
            Some(existing) if existing.budget.limit() == fresh_limit => Arc::clone(existing),
            _ => {
                let fresh = Arc::new(ZoneMapStatsLimiter::for_effective_limit(fresh_limit));
                *write_guard = Some(Arc::clone(&fresh));
                fresh
            }
        };
        let read_guard = write_guard.downgrade();
        StatsLimiterLease {
            _guard: read_guard,
            limiter,
        }
    }
}

async fn process_zonemap_stats_limiter() -> StatsLimiterLease {
    static PROCESS_LIMITER: CachedZoneMapStatsLimiter = CachedZoneMapStatsLimiter::new();
    PROCESS_LIMITER.acquire(None).await
}

async fn zonemap_stats_limiter_for_dataset(dataset: &Dataset) -> StatsLimiterLease {
    if let Some(session_budget) = dataset.session.read_budget() {
        dataset
            .session
            .zonemap_stats_limiter
            .acquire(Some(session_budget.limit()))
            .await
    } else {
        process_zonemap_stats_limiter().await
    }
}

/// Monotonic-upward per-call size feedback for ZoneMap admission estimates.
struct AdaptiveZoneMapSizing {
    observed_expansion_fp: AtomicU64,
    observed_unknown_bytes: AtomicU64,
}

impl AdaptiveZoneMapSizing {
    fn new() -> Self {
        Self {
            observed_expansion_fp: AtomicU64::new(INITIAL_ZONEMAP_EXPANSION_FP),
            observed_unknown_bytes: AtomicU64::new(0),
        }
    }

    fn estimate_bytes(&self, file_bytes: u64, limit: u64, is_constrained: bool) -> u64 {
        if file_bytes > 0 {
            let fp = self.observed_expansion_fp.load(Ordering::Acquire);
            file_bytes
                .saturating_mul(fp)
                .div_ceil(ZONEMAP_EXPANSION_FP_SCALE)
                .max(MIN_ZONEMAP_ESTIMATE_BYTES)
        } else if is_constrained {
            let obs = self.observed_unknown_bytes.load(Ordering::Acquire);
            limit.max(obs)
        } else {
            let obs = self.observed_unknown_bytes.load(Ordering::Acquire);
            (limit / 5).max(obs).max(MIN_ZONEMAP_ESTIMATE_BYTES)
        }
    }

    fn record_actual(&self, file_bytes: u64, actual_bytes: u64) {
        if file_bytes > 0 {
            let fp = actual_bytes
                .saturating_mul(ZONEMAP_EXPANSION_FP_SCALE)
                .div_ceil(file_bytes)
                .min(MAX_ZONEMAP_EXPANSION_FP);
            self.observed_expansion_fp.fetch_max(fp, Ordering::Release);
        } else {
            self.observed_unknown_bytes
                .fetch_max(actual_bytes, Ordering::Release);
        }
    }
}

fn zonemap_file_size_bytes(idx: &IndexMetadata) -> u64 {
    idx.files
        .as_deref()
        .and_then(|files| files.iter().find(|f| f.path == ZONEMAP_INDEX_FILENAME))
        .map_or(0, |f| f.size_bytes)
}

#[derive(Debug)]
enum SegmentRangeFold {
    Empty,
    Range(ScalarValue, ScalarValue),
    Poisoned,
}

impl SegmentRangeFold {
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Poisoned, _) | (_, Self::Poisoned) => Self::Poisoned,
            (Self::Empty, side) | (side, Self::Empty) => side,
            (Self::Range(mut acc_lo, mut acc_hi), Self::Range(lo, hi)) => {
                match lo.partial_cmp(&acc_lo) {
                    Some(std::cmp::Ordering::Less) => acc_lo = lo,
                    Some(_) => {}
                    None => return Self::Poisoned,
                }
                match hi.partial_cmp(&acc_hi) {
                    Some(std::cmp::Ordering::Greater) => acc_hi = hi,
                    Some(_) => {}
                    None => return Self::Poisoned,
                }
                Self::Range(acc_lo, acc_hi)
            }
        }
    }

    fn into_option(self) -> Option<(ScalarValue, ScalarValue)> {
        match self {
            Self::Range(lo, hi) => Some((lo, hi)),
            Self::Empty | Self::Poisoned => None,
        }
    }
}

fn project_zonemap_range(index: &dyn ScalarIndex) -> SegmentRangeFold {
    let Some(zonemap) = index.as_any().downcast_ref::<ZoneMapIndex>() else {
        return SegmentRangeFold::Poisoned;
    };
    if let Some((lo, hi)) = ZoneMapIndex::value_range_over([zonemap]) {
        return SegmentRangeFold::Range(lo, hi);
    }
    if zonemap.num_zones() == 0 {
        return SegmentRangeFold::Empty;
    }
    if zonemap.value_type().is_nested() {
        return SegmentRangeFold::Poisoned;
    }
    let Ok(batch) = zonemap.zones_as_batch() else {
        return SegmentRangeFold::Poisoned;
    };
    let (Some(min_col), Some(max_col)) = (batch.column_by_name("min"), batch.column_by_name("max"))
    else {
        return SegmentRangeFold::Poisoned;
    };
    if min_col.data_type().is_nested() || max_col.data_type().is_nested() {
        return SegmentRangeFold::Poisoned;
    }
    let Some(null_counts) = batch
        .column_by_name("null_count")
        .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
    else {
        return SegmentRangeFold::Poisoned;
    };
    let Some(nan_counts) = batch
        .column_by_name("nan_count")
        .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
    else {
        return SegmentRangeFold::Poisoned;
    };
    let Some(zone_lengths) = batch
        .column_by_name("zone_length")
        .and_then(|c| c.as_any().downcast_ref::<UInt64Array>())
    else {
        return SegmentRangeFold::Poisoned;
    };
    for i in 0..batch.num_rows() {
        if nan_counts.value(i) > 0 {
            return SegmentRangeFold::Poisoned;
        }
        if min_col.is_valid(i) || max_col.is_valid(i) {
            return SegmentRangeFold::Poisoned;
        }
        if zone_lengths.value(i) > u64::from(null_counts.value(i)) {
            return SegmentRangeFold::Poisoned;
        }
    }
    SegmentRangeFold::Empty
}

/// Open ZoneMap segments concurrently with bounded decoded-memory admission,
/// projecting and dropping each `Arc<dyn ScalarIndex>` inside its future and
/// folding projected results in manifest order.
///
/// Outer `Result` carries `resolve_field_path` and segment open errors; inner
/// `Result<T>` carries projection errors so open errors always precede
/// projection errors in manifest order.
async fn try_fold_zonemap_segments<F, P, Fold, Acc, T>(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    resolve_field_path: F,
    init: Acc,
    project: P,
    fold: Fold,
) -> Result<Acc>
where
    F: Fn(&IndexMetadata) -> Result<String> + Sync,
    P: Fn(&IndexMetadata, &dyn ScalarIndex) -> Result<T> + Sync,
    Fold: FnMut(Acc, Result<T>) -> Result<Acc>,
{
    let lease = zonemap_stats_limiter_for_dataset(dataset).await;
    let limiter = lease.limiter();
    try_fold_zonemap_segments_with_limiter(
        dataset,
        segments,
        resolve_field_path,
        limiter,
        init,
        project,
        fold,
    )
    .await
}

/// Admission guard held across a cold ZoneMap decode, projection, and handle
/// drop. Field order releases resources in exact reverse acquisition order:
/// `session_charge` -> `reservation` -> `_slot`.
struct ZoneMapAdmitGuard {
    session_charge: Option<lance_io::read_budget::Reservation>,
    reservation: lance_io::read_budget::Reservation,
    _slot: Option<tokio::sync::OwnedSemaphorePermit>,
}

async fn try_fold_zonemap_segments_with_limiter<F, P, Fold, Acc, T>(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    resolve_field_path: F,
    limiter: Arc<ZoneMapStatsLimiter>,
    mut acc: Acc,
    project: P,
    mut fold: Fold,
) -> Result<Acc>
where
    F: Fn(&IndexMetadata) -> Result<String> + Sync,
    P: Fn(&IndexMetadata, &dyn ScalarIndex) -> Result<T> + Sync,
    Fold: FnMut(Acc, Result<T>) -> Result<Acc>,
{
    match segments {
        [] => return Ok(acc),
        [idx] => {
            let field_path = resolve_field_path(idx)?;
            let opened = dataset
                .open_scalar_index(&field_path, &idx.uuid, &NoOpMetricsCollector)
                .await?;
            let projected = project(idx, opened.as_ref());
            drop(opened);
            return fold(acc, projected);
        }
        _ => {}
    }

    // Reuse one manifest index listing across all segments so manifests without
    // an ETag do not re-read storage on every segment open.
    let stored = load_all_indices(dataset).await?;
    let stored = stored.as_slice();
    let concurrency = segment_open_concurrency(dataset, segments).await?;
    let schedulers = IndexReadSchedulers::default();
    let schedulers = &schedulers;
    let resolve_field_path = &resolve_field_path;
    let project = &project;
    let limiter = &limiter;
    let sizing = AdaptiveZoneMapSizing::new();
    let sizing = &sizing;
    let limit = limiter.budget.limit();
    let is_constrained = limiter.is_constrained();

    let stream = stream::iter(0..segments.len())
        .map(|i| async move {
            let idx = segments[i];
            let field_path = resolve_field_path(idx)?;

            let (opened, _guard) = open_scalar_index_from_metadata_admitted(
                dataset,
                &field_path,
                idx,
                stored,
                None,
                Some(schedulers),
                &NoOpMetricsCollector,
                || async move {
                    let file_bytes = zonemap_file_size_bytes(idx);
                    // Strict lock hierarchy: acquire the constrained concurrency slot
                    // BEFORE taking a ticket on the shared `BudgetReader` so no ticket
                    // holder can ever wait on a future that does not hold a slot.
                    let _slot = match &limiter.constrained_slots {
                        Some(sem) => Some(
                            Arc::clone(sem)
                                .acquire_owned()
                                .await
                                .expect("zonemap stats semaphore is never closed"),
                        ),
                        None => None,
                    };

                    let reservation = limiter
                        .reader
                        .admission()
                        .reserve_when(|| {
                            Some(sizing.estimate_bytes(file_bytes, limit, is_constrained))
                        })
                        .await;
                    let reserved_bytes = reservation.bytes();

                    // Nonwaiting session accounting (matching `Dataset::take::charge_read`):
                    // a paused scan may hold the session's overdraft, so statistics never
                    // wait on `Session::read_budget()`.
                    let session_charge = dataset
                        .session
                        .read_budget()
                        .map(|b| b.reader(QueryId::unique()).charge(reserved_bytes));

                    Box::new(ZoneMapAdmitGuard {
                        session_charge,
                        reservation,
                        _slot,
                    })
                },
                |guard, opened| {
                    let file_bytes = zonemap_file_size_bytes(idx);
                    let actual_bytes = opened.deep_size_of() as u64;
                    // Keep at least the initially admitted estimate until `opened` is
                    // dropped so unknown-size, oversized, and `(7/8 * limit, limit]`
                    // reservations preserve strict handle-lifetime exclusion.
                    if actual_bytes > guard.reservation.bytes() {
                        guard.reservation.resize(actual_bytes);
                    }
                    if let Some(charge) = &guard.session_charge {
                        charge.resize(actual_bytes);
                    }
                    sizing.record_actual(file_bytes, actual_bytes);
                },
            )
            .await?;

            let projected = project(idx, opened.as_ref()).map_err(Box::new);
            drop(opened);
            drop(_guard);
            Ok::<std::result::Result<T, Box<Error>>, Error>(projected)
        })
        .buffered(concurrency);

    let mut stream = std::pin::pin!(stream);
    while let Some(projected) = stream.try_next().await? {
        acc = fold(acc, projected.map_err(|e| *e))?;
    }
    Ok(acc)
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum CountKey {
    Null,
    Value(ScalarValue),
}

impl CountKey {
    fn from_scalar(value: &ScalarValue) -> Self {
        if value.is_null() {
            Self::Null
        } else {
            Self::Value(value.clone())
        }
    }

    fn to_scalar(&self, value_type: &DataType) -> Result<ScalarValue> {
        match self {
            Self::Null => ScalarValue::try_from(value_type).map_err(|err| {
                Error::invalid_input(format!(
                    "bitmap_value_counts: cannot build a null of type {value_type}: {err}"
                ))
            }),
            Self::Value(value) => Ok(value.clone()),
        }
    }
}

fn bitmap_lookup_file_size_bytes(idx: &IndexMetadata) -> u64 {
    idx.files
        .as_deref()
        .and_then(|files| {
            files
                .iter()
                .find(|f| f.path == lance_index::scalar::bitmap::BITMAP_LOOKUP_NAME)
        })
        .map_or(0, |f| f.size_bytes)
}

fn bitmap_segment_estimate_bytes(file_bytes: u64, limit: u64, is_constrained: bool) -> u64 {
    if file_bytes > 0 {
        file_bytes.saturating_mul(4).max(MIN_ZONEMAP_ESTIMATE_BYTES)
    } else if is_constrained {
        limit
    } else {
        (limit / 5).max(MIN_ZONEMAP_ESTIMATE_BYTES)
    }
}

#[allow(clippy::too_many_arguments)]
async fn load_and_fold_bitmap_segment(
    dataset: &Dataset,
    idx: &lance_table::format::IndexMetadata,
    field_path: &str,
    stable_row_ids: bool,
    shared: Option<(&[IndexMetadata], &IndexReadSchedulers)>,
    fragment_filter: Option<&HashSet<u32>>,
    live_bitmap: &RoaringBitmap,
    overlaid: &HashMap<u32, &Fragment>,
    physical_rows: &HashMap<u32, u64>,
    row_id_index: Option<&lance_table::rowids::RowIdIndex>,
) -> Result<(DataType, HashMap<(u32, CountKey), u64>)> {
    let (segment_type, address_domain, value_bitmaps) =
        load_segment_value_bitmaps(dataset, idx, field_path, stable_row_ids, shared).await?;
    // Apply coverage after remapping so leftover postings from a
    // withdrawn fragment are dropped in the current fragment domain.
    let stale = overlay_stale_fragments(dataset, idx, overlaid)?;
    let coverage = if stale.is_empty() {
        idx.fragment_bitmap.clone()
    } else {
        // A segment without a bitmap covers every fragment.
        let recorded = idx.fragment_bitmap.as_ref();
        Some(recorded.unwrap_or(live_bitmap) - &stale)
    };
    let segment_filter = segment_fragment_filter(fragment_filter, coverage.as_ref());
    let mut segment_counts: HashMap<(u32, CountKey), u64> = HashMap::new();
    for (value, bitmap) in value_bitmaps {
        let key = CountKey::from_scalar(&value);
        add_bitmap_counts(
            &bitmap,
            &key,
            address_domain,
            segment_filter.as_ref(),
            physical_rows,
            row_id_index,
            &mut segment_counts,
        )?;
    }
    Ok((segment_type, segment_counts))
}

async fn load_segment_value_bitmaps(
    dataset: &Dataset,
    idx: &lance_table::format::IndexMetadata,
    field_path: &str,
    stable_row_ids: bool,
    shared: Option<(&[IndexMetadata], &IndexReadSchedulers)>,
) -> Result<(DataType, bool, Vec<(ScalarValue, RowAddrTreeMap)>)> {
    let opened = match shared {
        Some((stored, schedulers)) => {
            open_scalar_index_for_pruning(dataset, field_path, idx, stored, None, Some(schedulers))
                .await?
        }
        None => {
            dataset
                .open_scalar_index(field_path, &idx.uuid, &NoOpMetricsCollector)
                .await?
        }
    };
    let Some(bitmap_index) = opened.as_any().downcast_ref::<BitmapIndex>() else {
        return Err(Error::invalid_input(format!(
            "bitmap_value_counts: index segment {} is not a BitmapIndex",
            idx.uuid
        )));
    };
    Ok((
        bitmap_index.value_type().clone(),
        bitmap_index.stores_row_addresses() || !stable_row_ids,
        bitmap_index.value_bitmaps().await?,
    ))
}

fn fragment_physical_rows(fragments: &[Fragment]) -> HashMap<u32, u64> {
    fragments
        .iter()
        .filter_map(|fragment| {
            fragment
                .physical_rows
                .map(|rows| (fragment.id as u32, rows as u64))
        })
        .collect()
}

fn fragment_allowed(fragment_id: u32, fragment_filter: Option<&HashSet<u32>>) -> bool {
    fragment_filter.is_none_or(|ids| ids.contains(&fragment_id))
}

fn segment_fragment_filter(
    fragment_filter: Option<&HashSet<u32>>,
    segment_coverage: Option<&RoaringBitmap>,
) -> Option<HashSet<u32>> {
    match (fragment_filter, segment_coverage) {
        (None, None) => None,
        (Some(ids), None) => Some(ids.clone()),
        (None, Some(coverage)) => Some(coverage.iter().collect()),
        (Some(ids), Some(coverage)) => Some(
            ids.iter()
                .copied()
                .filter(|fragment_id| coverage.contains(*fragment_id))
                .collect(),
        ),
    }
}

fn add_bitmap_counts(
    bitmap: &RowAddrTreeMap,
    key: &CountKey,
    address_domain: bool,
    fragment_filter: Option<&HashSet<u32>>,
    physical_rows: &HashMap<u32, u64>,
    row_id_index: Option<&lance_table::rowids::RowIdIndex>,
    counts: &mut HashMap<(u32, CountKey), u64>,
) -> Result<()> {
    if address_domain {
        for (fragment_id, selection) in bitmap.iter() {
            if !fragment_allowed(*fragment_id, fragment_filter) {
                continue;
            }
            let count = match selection {
                RowAddrSelection::Full => physical_rows.get(fragment_id).copied().ok_or_else(|| {
                    Error::invalid_input(format!(
                        "bitmap_value_counts: fragment {fragment_id} is fully selected but has no physical row count"
                    ))
                })?,
                RowAddrSelection::Partial(rows) => rows.len(),
            };
            if count > 0 {
                *counts.entry((*fragment_id, key.clone())).or_default() += count;
            }
        }
        return Ok(());
    }

    let Some(row_ids) = bitmap.row_addrs() else {
        return Err(Error::invalid_input(
            "bitmap_value_counts: a row-id-domain bitmap used a whole-fragment marker",
        ));
    };
    let Some(row_id_index) = row_id_index else {
        return Err(Error::invalid_input(
            "bitmap_value_counts: stable row id table is missing a row id index",
        ));
    };
    for row_id in row_ids {
        let Some(address) = row_id_index.get(u64::from(row_id))? else {
            continue;
        };
        let fragment_id = address.fragment_id();
        if fragment_allowed(fragment_id, fragment_filter) {
            *counts.entry((fragment_id, key.clone())).or_default() += 1;
        }
    }
    Ok(())
}

fn counts_to_batch(
    counts: HashMap<(u32, CountKey), u64>,
    value_type: &DataType,
) -> Result<RecordBatch> {
    let mut rows: Vec<_> = counts.into_iter().collect();
    rows.sort_by(|left, right| {
        left.0
            .0
            .cmp(&right.0.0)
            .then_with(|| count_key_order(&left.0.1, &right.0.1))
    });

    let fragment_ids = UInt64Array::from_iter_values(
        rows.iter()
            .map(|((fragment_id, _), _)| u64::from(*fragment_id)),
    );
    let values = build_value_column(
        rows.iter()
            .map(|((_, key), _)| key.to_scalar(value_type))
            .collect::<Result<Vec<_>>>()?,
        value_type,
    )?;
    let count_values = UInt64Array::from_iter_values(rows.iter().map(|(_, count)| *count));

    let schema = Arc::new(Schema::new(vec![
        Field::new("fragment_id", DataType::UInt64, false),
        Field::new("value", value_type.clone(), true),
        Field::new("count", DataType::UInt64, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(fragment_ids) as ArrayRef,
            values,
            Arc::new(count_values) as ArrayRef,
        ],
    )
    .map_err(|err| {
        Error::invalid_input(format!(
            "bitmap_value_counts: failed to build the result table: {err}"
        ))
    })
}

/// Build the nullable `value` column for one result batch.
///
/// Dictionary keys are assigned by distinct value, not output row. DataFusion
/// 55.3's `iter_to_array` uses the row index as the key, so repeated categories
/// overflow a narrow key type even when the distinct set is small. Utf8 and
/// Binary arrays also use 32-bit offsets, which a single concatenated result
/// can exceed.
fn build_value_column(scalars: Vec<ScalarValue>, value_type: &DataType) -> Result<ArrayRef> {
    if scalars.is_empty() {
        // DataFusion rejects an empty iterator, so an empty selection builds a
        // typed zero-row column instead of calling `iter_to_array`.
        return Ok(new_empty_array(value_type));
    }
    if let DataType::Dictionary(key_type, inner_type) = value_type {
        return build_dictionary_value_column(&scalars, key_type, inner_type);
    }
    check_variable_width_offsets(&scalars, value_type)?;
    ScalarValue::iter_to_array(scalars).map_err(|err| {
        Error::invalid_input(format!(
            "bitmap_value_counts: failed to build the value column: {err}"
        ))
    })
}

fn dictionary_inner_scalar(value: &ScalarValue) -> &ScalarValue {
    match value {
        ScalarValue::Dictionary(_, inner) => dictionary_inner_scalar(inner),
        other => other,
    }
}

fn dictionary_key_capacity(key_type: &DataType) -> Result<usize> {
    match key_type {
        DataType::Int8 => Ok(i8::MAX as usize + 1),
        DataType::Int16 => Ok(i16::MAX as usize + 1),
        DataType::Int32 => Ok(i32::MAX as usize + 1),
        DataType::Int64 => Ok(usize::MAX),
        DataType::UInt8 => Ok(u8::MAX as usize + 1),
        DataType::UInt16 => Ok(u16::MAX as usize + 1),
        DataType::UInt32 => Ok(u32::MAX as usize + 1),
        DataType::UInt64 => Ok(usize::MAX),
        other => Err(Error::invalid_input(format!(
            "bitmap_value_counts: unsupported dictionary key type {other}"
        ))),
    }
}

fn build_dictionary_value_column(
    scalars: &[ScalarValue],
    key_type: &DataType,
    inner_type: &DataType,
) -> Result<ArrayRef> {
    let capacity = dictionary_key_capacity(key_type)?;
    let mut unique: Vec<ScalarValue> = Vec::new();
    let mut index: HashMap<ScalarValue, i32> = HashMap::new();
    let mut keys: Vec<Option<i32>> = Vec::with_capacity(scalars.len());

    for scalar in scalars {
        let inner = dictionary_inner_scalar(scalar);
        if inner.is_null() {
            keys.push(None);
            continue;
        }
        if let Some(&key) = index.get(inner) {
            keys.push(Some(key));
            continue;
        }
        if unique.len() >= capacity {
            return Err(Error::invalid_input(format!(
                "bitmap_value_counts: dictionary has {} distinct values, which exceeds the {key_type} key capacity of {capacity}",
                unique.len() + 1
            )));
        }
        let key = i32::try_from(unique.len()).map_err(|_| {
            Error::invalid_input(format!(
                "bitmap_value_counts: dictionary has more distinct values than Int32 keys can address ({})",
                unique.len()
            ))
        })?;
        unique.push(inner.clone());
        index.insert(inner.clone(), key);
        keys.push(Some(key));
    }

    let values = if unique.is_empty() {
        new_empty_array(inner_type)
    } else {
        check_variable_width_offsets(&unique, inner_type)?;
        ScalarValue::iter_to_array(unique).map_err(|err| {
            Error::invalid_input(format!(
                "bitmap_value_counts: failed to build dictionary values: {err}"
            ))
        })?
    };
    let dictionary = DictionaryArray::<Int32Type>::try_new(Int32Array::from(keys), values)
        .map_err(|err| {
            Error::invalid_input(format!(
                "bitmap_value_counts: failed to build the dictionary value column: {err}"
            ))
        })?;
    let dictionary_type =
        DataType::Dictionary(Box::new(key_type.clone()), Box::new(inner_type.clone()));
    if dictionary.data_type() == &dictionary_type {
        Ok(Arc::new(dictionary))
    } else {
        arrow_cast::cast(&dictionary, &dictionary_type).map_err(|err| {
            Error::invalid_input(format!(
                "bitmap_value_counts: failed to cast dictionary keys to {key_type}: {err}"
            ))
        })
    }
}

fn variable_width_bytes(value: &ScalarValue) -> usize {
    match dictionary_inner_scalar(value) {
        ScalarValue::Utf8(Some(text))
        | ScalarValue::LargeUtf8(Some(text))
        | ScalarValue::Utf8View(Some(text)) => text.len(),
        ScalarValue::Binary(Some(bytes))
        | ScalarValue::LargeBinary(Some(bytes))
        | ScalarValue::BinaryView(Some(bytes))
        | ScalarValue::FixedSizeBinary(_, Some(bytes)) => bytes.len(),
        _ => 0,
    }
}

fn uses_i32_offsets(value_type: &DataType) -> bool {
    matches!(value_type, DataType::Utf8 | DataType::Binary)
}

fn checked_add_offset_bytes(total: usize, extra: usize, value_type: &DataType) -> Result<usize> {
    let next = total.checked_add(extra).ok_or_else(|| {
        Error::invalid_input(format!(
            "bitmap_value_counts: {value_type} value column byte length overflowed while adding {extra} bytes to {total}"
        ))
    })?;
    if uses_i32_offsets(value_type) && next > i32::MAX as usize {
        return Err(Error::invalid_input(format!(
            "bitmap_value_counts: {value_type} value column is {next} bytes, which exceeds Arrow's 32-bit offset limit of {} bytes",
            i32::MAX
        )));
    }
    Ok(next)
}

fn check_variable_width_offsets(scalars: &[ScalarValue], value_type: &DataType) -> Result<()> {
    if !uses_i32_offsets(value_type) {
        return Ok(());
    }
    let mut total = 0usize;
    for scalar in scalars {
        total = checked_add_offset_bytes(total, variable_width_bytes(scalar), value_type)?;
    }
    Ok(())
}

fn count_key_order(left: &CountKey, right: &CountKey) -> std::cmp::Ordering {
    match (left, right) {
        (CountKey::Null, CountKey::Null) => std::cmp::Ordering::Equal,
        (CountKey::Null, CountKey::Value(_)) => std::cmp::Ordering::Less,
        (CountKey::Value(_), CountKey::Null) => std::cmp::Ordering::Greater,
        (CountKey::Value(left), CountKey::Value(right)) => {
            left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use arrow_array::{
        Array, ArrayRef, DictionaryArray, Int32Array, RecordBatch, RecordBatchIterator,
        StringArray, UInt64Array, record_batch, types::Int8Type,
    };
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use futures::stream::BoxStream;
    use lance_core::cache::LanceCache;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_encoding::decoder::DecoderPlugins;
    use lance_file::reader::{FileReader, FileReaderOptions};
    use lance_file::version::LanceFileVersion;
    use lance_io::storage::{
        BackendWrapper, CopyOptions, Error as StorageError, GetOptions, GetResult, ListResult,
        MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
        Result as StoreResult, StorageBackend,
    };
    use lance_table::format::DataFile;

    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::transaction::{Operation, Transaction};
    use crate::dataset::{
        MergeInsertBuilder, MergeInsertWriteMode, NewColumnTransform, WhenMatched, WhenNotMatched,
        WriteDestination, WriteParams,
    };
    use crate::index::DatasetIndexExt;
    use lance_index::optimize::OptimizeOptions;

    use super::*;

    #[tokio::test]
    async fn referenced_blob_object_bytes_follow_live_rows() {
        // Lance 11 wrote a 16-byte packed object and a 32-byte dedicated object
        // in separate fragments, alongside inline values and a null.
        let dir = crate::utils::test::copy_test_data_to_tmp("v11.0.0/blob_sidecars").unwrap();
        let snapshot = Dataset::open(dir.path_str().as_str()).await.unwrap();
        assert_eq!(snapshot.referenced_blob_object_bytes().await.unwrap(), 48);
        let mut latest = snapshot.clone();
        latest.delete("blob.kind = 1").await.unwrap();
        assert_eq!(latest.referenced_blob_object_bytes().await.unwrap(), 32);
        latest.delete("blob.kind = 2").await.unwrap();
        assert_eq!(latest.referenced_blob_object_bytes().await.unwrap(), 0);
        let report = tokio::spawn(async move { snapshot.referenced_blob_object_bytes().await });
        assert_eq!(report.await.unwrap().unwrap(), 48);
    }

    /// Read one physical Lance file directly and return the page-buffer bytes of
    /// each field it stores. This deliberately bypasses the dataset statistics
    /// path so tests can check what the production collector reports.
    async fn raw_file_field_bytes(dataset: &Dataset, data_file: &DataFile) -> BTreeMap<i32, u64> {
        let (store, path) = dataset.resolve_data_file_location(data_file).await.unwrap();
        let scheduler = ScanScheduler::new(
            store.clone(),
            SchedulerConfig::max_bandwidth(store.as_ref()),
        );
        let file_scheduler = scheduler
            .open_file(&path, &data_file.file_size_bytes)
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let stats = reader.file_statistics();
        assert_eq!(
            data_file.fields.len(),
            stats.columns.len(),
            "the fixture expects one physical column per stored field, got fields {:?}",
            data_file.fields
        );
        data_file
            .fields
            .iter()
            .zip(stats.columns.iter())
            .map(|(field_id, column)| (field_id.get(), column.size_bytes))
            .collect()
    }

    #[tokio::test]
    async fn test_calculate_data_stats_after_dropping_wide_dataset_columns() {
        let num_columns = 64;
        let num_rows = 128;
        let schema = Arc::new(ArrowSchema::new(
            (0..num_columns)
                .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
                .collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(
            schema.clone(),
            (0..num_columns)
                .map(|column_idx| {
                    Arc::new(Int32Array::from_iter_values(
                        (0..num_rows).map(|row_idx| row_idx + column_idx),
                    )) as ArrayRef
                })
                .collect::<Vec<_>>(),
        )
        .unwrap();

        let test_dir = TempStrDir::default();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let mut dataset = Dataset::write(
            reader,
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let columns_to_drop = (1..num_columns)
            .map(|idx| format!("col_{idx}"))
            .collect::<Vec<_>>();
        let column_refs = columns_to_drop
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        dataset.drop_columns(&column_refs).await.unwrap();

        let stats = Arc::new(dataset).calculate_data_stats().await.unwrap();
        assert_eq!(stats.fields.len(), 1);
        assert_eq!(stats.fields[0].id, FieldId::from(0));
        assert!(
            stats.fields[0].bytes_on_disk > 0,
            "bytes_on_disk should include the remaining column after drop_columns"
        );
    }

    #[tokio::test]
    async fn test_calculate_data_stats_counts_overlay_bytes() {
        let batch =
            record_batch!(("id", Int32, [0, 1, 2, 3]), ("val", Int32, [0, 10, 20, 30])).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 2, "expected two fragments");
        let dataset = Arc::new(dataset);
        let before = dataset.calculate_data_stats().await.unwrap();

        // The collector must count every fragment, including fragment 1, which
        // the overlay below never touches.
        let mut raw_base: BTreeMap<i32, u64> = BTreeMap::new();
        for fragment in dataset.fragments().iter() {
            for data_file in &fragment.files {
                for (field_id, bytes) in raw_file_field_bytes(&dataset, data_file).await {
                    *raw_base.entry(field_id).or_default() += bytes;
                }
            }
        }
        let before_id = field_bytes(&before, FieldId::from(0));
        let before_val = field_bytes(&before, FieldId::from(1));
        assert_eq!(
            before_id, raw_base[&0],
            "id bytes must cover both fragments"
        );
        assert_eq!(
            before_val, raw_base[&1],
            "val bytes must cover both fragments"
        );
        assert!(before_val > 0);

        // Overlay new values for `val` (field 1) on rows 0 and 1 of fragment 0.
        assert!(
            dataset
                .get_fragment(0)
                .unwrap()
                .metadata()
                .overlays
                .is_empty()
        );
        let mut overlay = dataset
            .get_fragment(0)
            .unwrap()
            .write_overlay(&dataset.schema().project_by_ids(&[FieldId::from(1)], true))
            .await
            .unwrap();
        let values = record_batch!(("_rowaddr", UInt64, [0, 1]), ("val", Int32, [5, 15])).unwrap();
        overlay.write_batch(&values).await.unwrap();
        let group = overlay.finish().await.unwrap().unwrap();
        let read_version = dataset.version().version;
        let dataset = Dataset::commit(
            WriteDestination::Dataset(dataset),
            Operation::DataOverlay {
                groups: vec![group],
            },
            Some(read_version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await
        .unwrap();

        assert_eq!(
            dataset.fragments().len(),
            2,
            "overlay must not add fragments"
        );
        let overlay_file = dataset.get_fragment(0).unwrap().metadata().overlays[0]
            .data_file
            .clone();
        assert!(
            dataset
                .get_fragment(1)
                .unwrap()
                .metadata()
                .overlays
                .is_empty(),
            "fragment 1 must stay untouched"
        );
        assert_eq!(
            overlay_file.fields.as_ref(),
            &[FieldId::from(1)],
            "the overlay file should hold only `val` (field 1)"
        );

        // Measure the overlay column from its raw Lance file metadata. This is
        // independent of `calculate_data_stats` and of the field aggregation it
        // performs.
        let dataset = Arc::new(dataset);
        let overlay_fields = raw_file_field_bytes(&dataset, &overlay_file).await;
        assert_eq!(overlay_fields.len(), 1);
        let overlay_bytes = overlay_fields[&1];
        assert!(overlay_bytes > 0, "the overlay column has no page bytes");

        let after = dataset.calculate_data_stats().await.unwrap();
        let after_id = field_bytes(&after, FieldId::from(0));
        let after_val = field_bytes(&after, FieldId::from(1));
        assert_eq!(after_id, before_id, "untouched id bytes must not change");
        assert_eq!(
            after_val - before_val,
            overlay_bytes,
            "val bytes must grow by exactly the overlay column's page-buffer bytes"
        );
        assert_eq!(after_val, raw_base[&1] + overlay_bytes);
    }

    fn field_bytes(stats: &DataStatistics, id: FieldId) -> u64 {
        stats
            .fields
            .iter()
            .find(|field| field.id == id)
            .unwrap_or_else(|| panic!("field {id} missing from data statistics"))
            .bytes_on_disk
    }

    async fn write_null_zonemap_dataset(
        enable_stable_row_ids: bool,
        store_null_bitmap: bool,
    ) -> Dataset {
        let batch = record_batch!(
            (
                "x",
                Int32,
                [
                    Some(1),
                    None,
                    Some(2),
                    None,
                    Some(3),
                    None,
                    Some(4),
                    Some(5)
                ]
            ),
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7])
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = lance_index::scalar::ScalarIndexParams::for_builtin(
            lance_index::scalar::BuiltinIndexType::ZoneMap,
        )
        .with_params(&serde_json::json!({
            "rows_per_zone": 2,
            "store_null_bitmap": store_null_bitmap
        }));
        dataset
            .create_index(
                &["x"],
                lance_index::IndexType::ZoneMap,
                Some("x_zonemap".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();
        dataset
    }

    async fn expected_null_positions(dataset: &Dataset, stable_row_ids: bool) -> Vec<u64> {
        let mut scanner = dataset.scan();
        scanner.filter("x IS NULL").unwrap();
        if stable_row_ids {
            scanner.with_row_id();
        } else {
            scanner.with_row_address();
        }
        let batch = scanner.try_into_batch().await.unwrap();
        let column = if stable_row_ids { "_rowid" } else { "_rowaddr" };
        let mut values = batch[column]
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .values()
            .to_vec();
        values.sort_unstable();
        values
    }

    #[rstest::rstest]
    #[case::row_address(false)]
    #[case::stable_row_id(true)]
    #[tokio::test]
    async fn test_zone_null_rows_match_nulls(#[case] enable_stable_row_ids: bool) {
        let dataset = write_null_zonemap_dataset(enable_stable_row_ids, true).await;
        assert_eq!(dataset.fragments().len(), 2);

        let rows = dataset
            .statistics()
            .zone_null_rows("x_zonemap")
            .await
            .unwrap()
            .expect("default ZoneMap stores a null bitmap");
        assert_eq!(
            rows.values().as_ref(),
            expected_null_positions(&dataset, enable_stable_row_ids)
                .await
                .as_slice()
        );
        assert_eq!(rows.len(), 3);
    }

    #[tokio::test]
    async fn test_zone_null_rows_absent_without_bitmap() {
        let dataset = write_null_zonemap_dataset(false, false).await;
        assert!(
            dataset
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn test_zone_null_rows_legacy_fixture_without_bitmap() {
        let dir = crate::utils::test::copy_test_data_to_tmp("v8.0.0/decimal_zonemap").unwrap();
        let dataset = Dataset::open(&dir.path_str()).await.unwrap();
        let indices = dataset.load_indices().await.unwrap();
        let zonemap = indices
            .iter()
            .find(|idx| {
                idx.index_details
                    .as_ref()
                    .is_some_and(|details| details.type_url.ends_with("ZoneMapIndexDetails"))
            })
            .expect("legacy fixture should contain a ZoneMap index");
        assert!(
            dataset
                .statistics()
                .zone_null_rows(&zonemap.name)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn test_zone_null_rows_rejects_missing_and_wrong_type() {
        let mut dataset = write_null_zonemap_dataset(false, true).await;
        dataset
            .create_index(
                &["id"],
                lance_index::IndexType::Scalar,
                Some("id_btree".to_string()),
                &lance_index::scalar::ScalarIndexParams::for_builtin(
                    lance_index::scalar::BuiltinIndexType::BTree,
                ),
                false,
            )
            .await
            .unwrap();

        let missing = dataset
            .statistics()
            .zone_null_rows("missing")
            .await
            .unwrap_err();
        assert!(matches!(missing, Error::InvalidInput { .. }));
        assert!(missing.to_string().contains("not found"));

        let wrong = dataset
            .statistics()
            .zone_null_rows("id_btree")
            .await
            .unwrap_err();
        assert!(matches!(wrong, Error::InvalidInput { .. }));
        assert!(wrong.to_string().contains("not a ZoneMap"));
    }

    #[rstest::rstest]
    #[case::eager(false)]
    #[case::deferred(true)]
    #[tokio::test]
    async fn test_zone_null_rows_stable_ids_after_compaction(#[case] defer_index_remap: bool) {
        let mut dataset = write_null_zonemap_dataset(true, true).await;
        assert_eq!(
            dataset
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .unwrap()
                .values()
                .as_ref(),
            &[1, 3, 5]
        );

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 1);
        assert_eq!(
            dataset
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .unwrap()
                .values()
                .as_ref(),
            &[1, 3, 5]
        );
    }

    async fn zone_null_rows(dataset: &Dataset) -> Vec<u64> {
        dataset
            .statistics()
            .zone_null_rows("x_zonemap")
            .await
            .unwrap()
            .unwrap()
            .values()
            .to_vec()
    }

    #[rstest::rstest]
    #[case::row_address(false)]
    #[case::stable_row_id(true)]
    #[tokio::test]
    async fn test_zone_null_rows_withdrawn_segment_coverage(#[case] stable_row_ids: bool) {
        // An in-place column rewrite withdraws fragment 1 from the segment
        // while leaving its null positions in the file. The row it filled in
        // must no longer be reported as null.
        let mut dataset = write_null_zonemap_dataset(stable_row_ids, true).await;
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("untouched".into(), "id".into())]),
                None,
                None,
            )
            .await
            .unwrap();
        let before = zone_null_rows(&dataset).await;
        assert_eq!(
            before,
            expected_null_positions(&dataset, stable_row_ids).await
        );
        assert_eq!(before.len(), 3);

        let source = record_batch!(("id", Int32, [5]), ("x", Int32, [50])).unwrap();
        let (updated, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .write_mode(MergeInsertWriteMode::RewriteColumns)
            .try_build()
            .unwrap()
            .execute_batches(vec![source])
            .await
            .unwrap();
        let mut dataset = updated.as_ref().clone();
        let indices = dataset.load_indices_by_name("x_zonemap").await.unwrap();
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([0])
        );
        let live_nulls = expected_null_positions(&dataset, stable_row_ids).await;
        assert_eq!(live_nulls, before[..2]);
        assert_eq!(zone_null_rows(&dataset).await, live_nulls);

        // A new segment takes over fragment 1. The old one still holds its
        // leftover position.
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_eq!(
            dataset
                .load_indices_by_name("x_zonemap")
                .await
                .unwrap()
                .len(),
            2
        );
        assert_eq!(zone_null_rows(&dataset).await, live_nulls);
    }

    /// Commits a data overlay that replaces the fields of `values` other than
    /// `_rowaddr` in one fragment.
    async fn commit_overlay(dataset: Dataset, fragment_id: usize, values: RecordBatch) -> Dataset {
        let columns = values.schema();
        let columns: Vec<_> = columns
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .filter(|name| *name != "_rowaddr")
            .collect();
        let mut overlay = dataset
            .get_fragment(fragment_id)
            .unwrap()
            .write_overlay(&dataset.schema().project(&columns).unwrap())
            .await
            .unwrap();
        overlay.write_batch(&values).await.unwrap();
        let group = overlay.finish().await.unwrap().unwrap();
        let read_version = dataset.version().version;
        Dataset::commit(
            WriteDestination::Dataset(Arc::new(dataset)),
            Operation::DataOverlay {
                groups: vec![group],
            },
            Some(read_version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await
        .unwrap()
    }

    #[rstest::rstest]
    #[case::row_address(false)]
    #[case::stable_row_id(true)]
    #[tokio::test]
    async fn test_zone_null_rows_leave_out_overlaid_fragment(#[case] stable_row_ids: bool) {
        // The overlay fills in the null of row 5 and clears row 4, both in
        // fragment 1. The segment still lists fragment 1 in its coverage.
        let dataset = write_null_zonemap_dataset(stable_row_ids, true).await;
        let before = zone_null_rows(&dataset).await;
        assert_eq!(before.len(), 3);
        let first = 1_u64 << 32;

        // An overlay of another column changes nothing.
        let ids = record_batch!(("_rowaddr", UInt64, [first]), ("id", Int32, [40])).unwrap();
        let dataset = commit_overlay(dataset, 1, ids).await;
        assert_eq!(zone_null_rows(&dataset).await, before);

        let values = record_batch!(
            ("_rowaddr", UInt64, [first, first + 1]),
            ("x", Int32, [None, Some(50)])
        )
        .unwrap();
        let mut dataset = commit_overlay(dataset, 1, values).await;
        let indices = dataset.load_indices_by_name("x_zonemap").await.unwrap();
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([0, 1])
        );
        assert_eq!(zone_null_rows(&dataset).await, before[..2]);

        // A rebuild indexes the overlaid fragment again, which brings its nulls back.
        dataset
            .create_index(
                &["x"],
                lance_index::IndexType::ZoneMap,
                Some("x_zonemap".to_string()),
                &zonemap_null_bitmap_params(),
                true,
            )
            .await
            .unwrap();
        let live_nulls = expected_null_positions(&dataset, stable_row_ids).await;
        assert_eq!(live_nulls.len(), 3);
        assert_eq!(zone_null_rows(&dataset).await, live_nulls);
    }

    #[tokio::test]
    async fn test_zone_null_rows_keep_row_moved_out_of_overlaid_fragment() {
        // The update moves rows 0 and 1 to fragment 2. Fragment 0 still lists their ids.
        let dataset = write_null_zonemap_dataset(true, true).await;
        let updated = crate::dataset::UpdateBuilder::new(Arc::new(dataset))
            .update_where("id <= 1")
            .unwrap()
            .set("id", "id + 100")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let mut dataset = updated.new_dataset.as_ref().clone();
        dataset
            .create_index(
                &["x"],
                lance_index::IndexType::ZoneMap,
                Some("x_zonemap".to_string()),
                &zonemap_null_bitmap_params(),
                true,
            )
            .await
            .unwrap();
        assert_eq!(zone_null_rows(&dataset).await, [1, 3, 5]);

        let values = record_batch!(("_rowaddr", UInt64, [2]), ("x", Int32, [10])).unwrap();
        let mut dataset = commit_overlay(dataset, 0, values).await;
        assert_eq!(zone_null_rows(&dataset).await, [1, 5]);

        // Later deletions do not remove the stored position, also not when the last one
        // takes fragment 2 out of the table.
        for deleted in ["id = 101", "id = 100"] {
            dataset.delete(deleted).await.unwrap();
            assert_eq!(zone_null_rows(&dataset).await, [1, 5]);
        }
        assert!(dataset.get_fragment(2).is_none());
    }

    #[rstest::rstest]
    #[case::merged_segment(OptimizeOptions::merge(10))]
    #[case::second_segment(OptimizeOptions::append())]
    #[tokio::test]
    async fn test_zone_null_rows_leave_out_row_moved_into_overlaid_fragment(
        #[case] options: OptimizeOptions,
    ) {
        // The update moves rows 0 and 1 to fragment 2, and the index then covers them
        // there. The position row 1 had in fragment 0 is still stored.
        let dataset = write_null_zonemap_dataset(true, true).await;
        let updated = crate::dataset::UpdateBuilder::new(Arc::new(dataset))
            .update_where("id <= 1")
            .unwrap()
            .set("id", "id + 100")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let mut dataset = updated.new_dataset.as_ref().clone();
        dataset.optimize_indices(&options).await.unwrap();
        assert_eq!(zone_null_rows(&dataset).await, [1, 3, 5]);

        let values = record_batch!(
            ("_rowaddr", UInt64, [(2_u64 << 32) + 1]),
            ("x", Int32, [10])
        );
        let mut dataset = commit_overlay(dataset, 2, values.unwrap()).await;
        assert_eq!(zone_null_rows(&dataset).await, [3, 5]);

        // A later deletion does not bring the replaced position back.
        dataset.delete("id = 101").await.unwrap();
        assert_eq!(zone_null_rows(&dataset).await, [3, 5]);
    }

    #[rstest::rstest]
    #[case::row_address(false)]
    #[case::stable_row_id(true)]
    #[tokio::test]
    async fn test_zone_null_rows_leave_out_overlay_after_deferred_compaction(
        #[case] stable_row_ids: bool,
    ) {
        // The positions are stored under fragments 0 and 1, and the overlay is
        // on the fragment that replaced them.
        let mut dataset = write_null_zonemap_dataset(stable_row_ids, true).await;
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(zone_null_rows(&dataset).await.len(), 3);

        let fragment_id = dataset.fragments()[0].id;
        let values = record_batch!(
            ("_rowaddr", UInt64, [(fragment_id << 32) + 1]),
            ("x", Int32, [20])
        )
        .unwrap();
        let mut dataset = commit_overlay(dataset, fragment_id as usize, values).await;
        assert!(zone_null_rows(&dataset).await.is_empty());

        // A later deletion or update does not bring a replaced position back.
        dataset.delete("id = 3").await.unwrap();
        assert!(zone_null_rows(&dataset).await.is_empty());
        let updated = crate::dataset::UpdateBuilder::new(Arc::new(dataset))
            .update_where("id = 1")
            .unwrap()
            .set("id", "101")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert!(zone_null_rows(&updated.new_dataset).await.is_empty());
    }

    #[rstest::rstest]
    #[case::row_address(false)]
    #[case::stable_row_id(true)]
    #[tokio::test]
    async fn test_zone_null_rows_keep_deleted_fragment(#[case] stable_row_ids: bool) {
        // Deleting every row of fragment 1 removes it from the table. Its
        // stored positions stay, as they do for any later deletion.
        let mut dataset = write_null_zonemap_dataset(stable_row_ids, true).await;
        let before = zone_null_rows(&dataset).await;
        assert_eq!(before.len(), 3);
        dataset.delete("id >= 4").await.unwrap();
        assert_eq!(dataset.fragments().len(), 1);
        assert_eq!(
            expected_null_positions(&dataset, stable_row_ids).await,
            before[..2]
        );
        assert_eq!(zone_null_rows(&dataset).await, before);
    }

    #[tokio::test]
    async fn test_zone_null_rows_row_addresses_after_deferred_compaction() {
        // The positions were stored for fragments that compaction replaced,
        // so the coverage rule leaves the remapped addresses alone.
        let mut dataset = write_null_zonemap_dataset(false, true).await;
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 1);
        let live_nulls = expected_null_positions(&dataset, false).await;
        assert_eq!(live_nulls.len(), 3);
        assert_eq!(zone_null_rows(&dataset).await, live_nulls);
    }

    #[rstest::rstest]
    #[case::eager(false)]
    #[case::deferred(true)]
    #[tokio::test]
    async fn test_zone_null_rows_withdrawn_fragment_beside_compaction(
        #[case] defer_index_remap: bool,
    ) {
        // Fragment 2 is withdrawn by an in-place rewrite and stays in the
        // table. Fragments 0 and 1 are compacted away and their training
        // snapshot is cleaned up, so their ids come from retained history.
        let dir = TempStrDir::default();
        let batch = record_batch!(
            (
                "x",
                Int32,
                [
                    Some(1),
                    None,
                    Some(2),
                    None,
                    Some(3),
                    None,
                    Some(4),
                    Some(5),
                    None,
                    Some(6),
                    Some(7),
                    Some(8)
                ]
            ),
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
            ("untouched", Int32, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(
            reader,
            &dir,
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["x"],
                lance_index::IndexType::ZoneMap,
                Some("x_zonemap".to_string()),
                &zonemap_null_bitmap_params(),
                false,
            )
            .await
            .unwrap();
        assert_eq!(zone_null_rows(&dataset).await, [1, 3, 5, 8]);

        let source = record_batch!(("id", Int32, [8]), ("x", Int32, [80])).unwrap();
        let (updated, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .write_mode(MergeInsertWriteMode::RewriteColumns)
            .try_build()
            .unwrap()
            .execute_batches(vec![source])
            .await
            .unwrap();
        let mut dataset = updated.as_ref().clone();
        assert_eq!(zone_null_rows(&dataset).await, [1, 3, 5]);

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 2);
        assert_eq!(zone_null_rows(&dataset).await, [1, 3, 5]);

        cleanup_retaining_latest(&dataset).await;
        let reopened = Dataset::open(dir.as_ref()).await.unwrap();
        assert_eq!(
            expected_null_positions(&reopened, true).await,
            vec![1, 3, 5]
        );
        assert_eq!(zone_null_rows(&reopened).await, [1, 3, 5]);

        if defer_index_remap {
            // One more commit lets cleanup remove the compaction transaction
            // as well. Only fragment reuse can still translate the positions.
            let mut dataset = reopened;
            append_one_row(&mut dataset, &batch).await;
            cleanup_retaining_latest(&dataset).await;
            let reopened = Dataset::open(dir.as_ref()).await.unwrap();
            assert_eq!(zone_null_rows(&reopened).await, [1, 3, 5]);
        }
    }

    #[tokio::test]
    async fn test_zone_null_rows_rewrite_after_compaction_ignores_history() {
        // Compaction replaced the fragments the positions were stored for
        // before the rewrite, so the coverage rule does not apply. The answer
        // must not depend on the history that cleanup removes.
        let dir = TempStrDir::default();
        let mut dataset = write_stable_null_zonemap_dir(&dir).await;
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("untouched".into(), "id".into())]),
                None,
                None,
            )
            .await
            .unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 1);

        let source = record_batch!(("id", Int32, [1, 3, 5]), ("x", Int32, [10, 30, 50])).unwrap();
        let (updated, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .write_mode(MergeInsertWriteMode::RewriteColumns)
            .try_build()
            .unwrap()
            .execute_batches(vec![source])
            .await
            .unwrap();
        let mut dataset = updated.as_ref().clone();
        let indices = dataset.load_indices_by_name("x_zonemap").await.unwrap();
        assert!(indices[0].fragment_bitmap.as_ref().unwrap().is_empty());
        let with_history = zone_null_rows(&dataset).await;

        let batch = dataset.scan().try_into_batch().await.unwrap();
        append_one_row(&mut dataset, &batch).await;
        cleanup_retaining_latest(&dataset).await;
        let reopened = Dataset::open(dir.as_ref()).await.unwrap();
        assert_eq!(zone_null_rows(&reopened).await, with_history);
    }

    /// Commits one more version of a stable-row-id table by appending the
    /// first row of `batch`.
    async fn append_one_row(dataset: &mut Dataset, batch: &RecordBatch) {
        let row = batch.slice(0, 1);
        let reader = RecordBatchIterator::new(vec![Ok(row.clone())], row.schema());
        dataset
            .append(
                reader,
                Some(WriteParams {
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_zone_null_rows_aliased_segments_use_committed_fragments() {
        let dir = TempStrDir::default();
        let batch = record_batch!(
            (
                "x",
                Int32,
                [
                    Some(1),
                    None,
                    Some(2),
                    None,
                    Some(3),
                    None,
                    Some(4),
                    Some(5)
                ]
            ),
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7])
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(
            reader,
            &dir,
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = lance_index::scalar::ScalarIndexParams::for_builtin(
            lance_index::scalar::BuiltinIndexType::ZoneMap,
        )
        .with_params(&serde_json::json!({
            "rows_per_zone": 2,
            "store_null_bitmap": true
        }));
        dataset
            .create_index(
                &["x"],
                lance_index::IndexType::ZoneMap,
                Some("x_zonemap".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();
        assert_eq!(
            dataset
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .unwrap()
                .values()
                .as_ref(),
            &[1, 3, 5]
        );

        let original = dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .find(|idx| idx.name == "x_zonemap")
            .cloned()
            .unwrap();

        let append = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        dataset
            .append(
                append,
                Some(WriteParams {
                    max_rows_per_file: 4,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let live_nulls = expected_null_positions(&dataset, true).await;
        assert_eq!(live_nulls, vec![1, 3, 5, 9, 11, 13]);

        let mut aliased = original.clone();
        aliased.dataset_version = dataset.version().version;
        aliased.fragment_bitmap = Some(RoaringBitmap::from_iter([2u32, 3]));
        aliased.local_fragment_aliases = BTreeMap::from([(0, 2), (1, 3)]);
        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::CreateIndex {
                        new_indices: vec![aliased],
                        removed_indices: vec![original],
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();

        assert_eq!(
            dataset
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .unwrap()
                .values()
                .as_ref(),
            &[9, 11, 13]
        );
    }

    async fn write_stable_null_zonemap_dir(dir: &TempStrDir) -> Dataset {
        let batch = record_batch!(
            (
                "x",
                Int32,
                [
                    Some(1),
                    None,
                    Some(2),
                    None,
                    Some(3),
                    None,
                    Some(4),
                    Some(5)
                ]
            ),
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7])
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(
            reader,
            dir,
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = lance_index::scalar::ScalarIndexParams::for_builtin(
            lance_index::scalar::BuiltinIndexType::ZoneMap,
        )
        .with_params(&serde_json::json!({
            "rows_per_zone": 2,
            "store_null_bitmap": true
        }));
        dataset
            .create_index(
                &["x"],
                lance_index::IndexType::ZoneMap,
                Some("x_zonemap".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();
        dataset
    }

    async fn cleanup_retaining_latest(dataset: &Dataset) {
        cleanup_retaining(dataset, 1).await;
    }

    async fn cleanup_retaining(dataset: &Dataset, versions: usize) {
        let policy = crate::dataset::cleanup::CleanupPolicyBuilder::default()
            .retain_n_versions(dataset, versions)
            .await
            .unwrap()
            .delete_unverified(true)
            .error_if_tagged_old_versions(false)
            .build();
        let removed = dataset.cleanup_with_policy(policy).await.unwrap();
        assert!(removed.old_versions > 0);
    }

    fn zonemap_null_bitmap_params() -> lance_index::scalar::ScalarIndexParams {
        lance_index::scalar::ScalarIndexParams::for_builtin(
            lance_index::scalar::BuiltinIndexType::ZoneMap,
        )
        .with_params(&serde_json::json!({
            "rows_per_zone": 2,
            "store_null_bitmap": true
        }))
    }

    async fn write_two_segment_stable_null_zonemap(dir: &TempStrDir) -> Dataset {
        let batch = record_batch!(
            (
                "x",
                Int32,
                [
                    Some(1),
                    None,
                    Some(2),
                    None,
                    Some(3),
                    None,
                    Some(4),
                    Some(5)
                ]
            ),
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7])
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(
            reader,
            dir,
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 2);
        let params = zonemap_null_bitmap_params();
        dataset
            .create_index(
                &["x"],
                lance_index::IndexType::ZoneMap,
                Some("x_zonemap".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();
        let append = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        dataset
            .append(
                append,
                Some(WriteParams {
                    max_rows_per_file: 4,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let segments = dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .filter(|idx| idx.name == "x_zonemap")
            .count();
        assert_eq!(segments, 2);
        dataset
    }

    async fn append_retained_versions(dataset: &mut Dataset, versions: usize) {
        for offset in 0..versions {
            let value = 100 + offset as i32;
            let batch = record_batch!(("x", Int32, [Some(value)]), ("id", Int32, [value])).unwrap();
            let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
            dataset
                .append(
                    reader,
                    Some(WriteParams {
                        max_rows_per_file: 4,
                        enable_stable_row_ids: true,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
        }
    }

    #[rstest::rstest]
    #[case::eager(false)]
    #[case::deferred(true)]
    #[tokio::test]
    async fn test_zone_null_rows_after_cleanup(#[case] defer_index_remap: bool) {
        let dir = TempStrDir::default();
        let mut dataset = write_stable_null_zonemap_dir(&dir).await;
        let indices = dataset.load_indices().await.unwrap();
        let segment_version = indices
            .iter()
            .find(|idx| idx.name == "x_zonemap")
            .unwrap()
            .dataset_version;
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            dataset
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .unwrap()
                .values()
                .as_ref(),
            &[1, 3, 5]
        );
        cleanup_retaining_latest(&dataset).await;
        let reopened = Dataset::open(dir.as_ref()).await.unwrap();
        assert!(reopened.checkout_version(segment_version).await.is_err());
        assert_eq!(
            expected_null_positions(&reopened, true).await,
            vec![1, 3, 5]
        );
        assert_eq!(
            reopened
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .unwrap()
                .values()
                .as_ref(),
            &[1, 3, 5]
        );
    }

    #[rstest::rstest]
    #[case::eager(false)]
    #[case::deferred(true)]
    #[tokio::test]
    async fn test_zone_null_rows_keep_deleted_ids_after_cleanup(#[case] defer_index_remap: bool) {
        let dir = TempStrDir::default();
        let mut dataset = write_stable_null_zonemap_dir(&dir).await;
        dataset.delete("id = 1").await.unwrap();
        let indices = dataset.load_indices().await.unwrap();
        let segment_version = indices
            .iter()
            .find(|idx| idx.name == "x_zonemap")
            .unwrap()
            .dataset_version;
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            dataset
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .unwrap()
                .values()
                .as_ref(),
            &[1, 3, 5]
        );
        cleanup_retaining_latest(&dataset).await;
        let reopened = Dataset::open(dir.as_ref()).await.unwrap();
        assert!(reopened.checkout_version(segment_version).await.is_err());
        assert_eq!(expected_null_positions(&reopened, true).await, vec![3, 5]);
        assert_eq!(
            reopened
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .unwrap()
                .values()
                .as_ref(),
            &[1, 3, 5]
        );
    }

    #[tokio::test]
    async fn test_zone_null_rows_skips_history_when_live_fragments_cover() {
        let dir = TempStrDir::default();
        let mut dataset = write_two_segment_stable_null_zonemap(&dir).await;
        let training_versions: Vec<u64> = dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .filter(|idx| idx.name == "x_zonemap")
            .map(|idx| idx.dataset_version)
            .collect();
        append_retained_versions(&mut dataset, 16).await;
        cleanup_retaining(&dataset, 16).await;
        let checked = Dataset::open(dir.as_ref()).await.unwrap();
        for version in training_versions {
            assert!(checked.checkout_version(version).await.is_err());
        }
        assert_eq!(checked.versions().await.unwrap().len(), 16);

        let history_probe = Dataset::open(dir.as_ref()).await.unwrap();
        let _ = history_probe.io_stats_incremental();
        let _ = history_probe.versions().await.unwrap();
        let history_iops = history_probe.io_stats_incremental().read_iops;
        assert!(
            history_iops >= 16,
            "versions() should read every retained manifest, got {history_iops} reads"
        );

        let reopened = Dataset::open(dir.as_ref()).await.unwrap();
        let _ = reopened.io_stats_incremental();
        let rows = reopened
            .statistics()
            .zone_null_rows("x_zonemap")
            .await
            .unwrap()
            .unwrap();
        let lookup_iops = reopened.io_stats_incremental().read_iops;
        assert_eq!(rows.values().as_ref(), &[1, 3, 5, 9, 11, 13]);
        assert!(
            lookup_iops < history_iops,
            "live fragment coverage should skip retained history; lookup reads={lookup_iops}, history reads={history_iops}"
        );
    }

    #[tokio::test]
    async fn test_zone_null_rows_shares_history_lookup_across_segments() {
        let dir = TempStrDir::default();
        let mut dataset = write_two_segment_stable_null_zonemap(&dir).await;
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        append_retained_versions(&mut dataset, 15).await;
        cleanup_retaining(&dataset, 16).await;
        let checked = Dataset::open(dir.as_ref()).await.unwrap();
        assert!(
            [0usize, 1, 2, 3]
                .into_iter()
                .all(|fragment_id| checked.get_fragment(fragment_id).is_none()),
            "compaction should retire the stored fragment addresses"
        );
        let segments = checked
            .load_indices()
            .await
            .unwrap()
            .iter()
            .filter(|idx| idx.name == "x_zonemap")
            .count();
        assert_eq!(segments, 2);
        assert_eq!(checked.versions().await.unwrap().len(), 16);

        let history_probe = Dataset::open(dir.as_ref()).await.unwrap();
        let _ = history_probe.io_stats_incremental();
        let versions = history_probe.versions().await.unwrap();
        let manifest_iops = history_probe.io_stats_incremental().read_iops;
        assert!(
            manifest_iops >= 16,
            "versions() should read every retained manifest, got {manifest_iops} reads"
        );
        let _ = history_probe.io_stats_incremental();
        for version in &versions {
            let _ = history_probe
                .read_transaction_by_version(version.version)
                .await
                .unwrap();
        }
        let history_scan_iops = manifest_iops + history_probe.io_stats_incremental().read_iops;

        let reopened = Dataset::open(dir.as_ref()).await.unwrap();
        let _ = reopened.io_stats_incremental();
        let rows = reopened
            .statistics()
            .zone_null_rows("x_zonemap")
            .await
            .unwrap()
            .unwrap();
        let lookup_iops = reopened.io_stats_incremental().read_iops;
        assert_eq!(rows.values().as_ref(), &[1, 3, 5, 9, 11, 13]);
        assert!(
            lookup_iops < history_scan_iops + manifest_iops,
            "history lookup should be shared across segments; lookup reads={lookup_iops}, one history scan reads={history_scan_iops}, manifest reads={manifest_iops}"
        );
    }

    #[derive(Clone, Debug)]
    struct DelayedTxStoreWrapper {
        delay: std::time::Duration,
        fail_versions: Vec<u64>,
        armed: Arc<AtomicBool>,
        in_flight: Arc<std::sync::atomic::AtomicUsize>,
        peak: Arc<std::sync::atomic::AtomicUsize>,
        reads: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl DelayedTxStoreWrapper {
        fn new(delay: std::time::Duration, fail_versions: Vec<u64>) -> Self {
            Self {
                delay,
                fail_versions,
                armed: Arc::new(AtomicBool::new(false)),
                in_flight: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                peak: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                reads: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            }
        }

        fn arm_and_reset(&self) {
            self.reads.store(0, Ordering::SeqCst);
            self.in_flight.store(0, Ordering::SeqCst);
            self.peak.store(0, Ordering::SeqCst);
            self.armed.store(true, Ordering::SeqCst);
        }
    }

    impl BackendWrapper for DelayedTxStoreWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            Arc::new(DelayedTxStore {
                target: original,
                probe: self.clone(),
            })
        }
    }

    #[derive(Debug)]
    struct DelayedTxStore {
        target: Arc<dyn StorageBackend>,
        probe: DelayedTxStoreWrapper,
    }

    impl std::fmt::Display for DelayedTxStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "DelayedTxStore")
        }
    }

    impl DelayedTxStore {
        fn tx_version(location: &Path) -> Option<u64> {
            let mut parts = location.parts();
            while let Some(part) = parts.next() {
                match part.as_ref() {
                    "_transactions" => {
                        let filename = parts.next()?;
                        let prefix = filename.as_ref().split('-').next()?;
                        return prefix.parse::<u64>().ok();
                    }
                    "_versions" => {
                        let filename = parts.next()?;
                        return lance_table::io::commit::ManifestNamingScheme::V2
                            .parse_version(filename.as_ref())
                            .or_else(|| {
                                lance_table::io::commit::ManifestNamingScheme::V1
                                    .parse_version(filename.as_ref())
                            });
                    }
                    _ => {}
                }
            }
            None
        }

        async fn on_tx_read(&self, location: &Path) -> StoreResult<()> {
            if !self.probe.armed.load(Ordering::SeqCst) {
                return Ok(());
            }
            let Some(version) = Self::tx_version(location) else {
                return Ok(());
            };
            self.probe.reads.fetch_add(1, Ordering::SeqCst);
            let current = self.probe.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.probe.peak.fetch_max(current, Ordering::SeqCst);
            tokio::time::sleep(self.probe.delay).await;
            self.probe.in_flight.fetch_sub(1, Ordering::SeqCst);
            if self.probe.fail_versions.contains(&version) {
                return Err(StorageError::Generic {
                    store: "DelayedTxStore",
                    source: format!("injected tx error for version {version}").into(),
                });
            }
            Ok(())
        }
    }

    #[lance_derive::async_trait]
    impl StorageBackend for DelayedTxStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> StoreResult<PutResult> {
            self.target.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> StoreResult<Box<dyn MultipartUpload>> {
            self.target.put_multipart_opts(location, opts).await
        }

        async fn get_opts(&self, location: &Path, options: GetOptions) -> StoreResult<GetResult> {
            self.on_tx_read(location).await?;
            self.target.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[std::ops::Range<u64>],
        ) -> StoreResult<Vec<bytes::Bytes>> {
            self.on_tx_read(location).await?;
            self.target.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, StoreResult<Path>>,
        ) -> BoxStream<'static, StoreResult<Path>> {
            self.target.delete_stream(locations)
        }

        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
            self.target.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, StoreResult<ObjectMeta>> {
            self.target.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StoreResult<ListResult> {
            self.target.list_with_delimiter(prefix).await
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> StoreResult<PaginatedListResult> {
            self.target.list_paginated(prefix, options).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StoreResult<()> {
            self.target.copy_opts(from, to, opts).await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: RenameOptions,
        ) -> StoreResult<()> {
            self.target.rename_opts(from, to, opts).await
        }
    }

    #[tokio::test]
    async fn test_zone_null_rows_loads_transactions_concurrently() {
        let dir = TempStrDir::default();
        let mut dataset = write_two_segment_stable_null_zonemap(&dir).await;
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        append_retained_versions(&mut dataset, 10).await;
        cleanup_retaining(&dataset, 11).await;

        let probe = DelayedTxStoreWrapper::new(std::time::Duration::from_millis(25), Vec::new());
        let params = lance_io::storage::StorageParams {
            backend_wrappers: vec![Arc::new(probe.clone())],
            ..Default::default()
        };
        let uri = format!("file-object-store://{}", dir.as_ref().replace('\\', "/"));
        let reopened = crate::dataset::builder::DatasetBuilder::from_uri(&uri)
            .with_store_params(params)
            .load()
            .await
            .unwrap();
        let io_parallelism = reopened.table_state.storage.io_parallelism().max(1);
        let version_numbers: Vec<u64> = reopened
            .versions()
            .await
            .unwrap()
            .into_iter()
            .map(|v| v.version)
            .collect();
        let mut fragments = HashMap::new();
        probe.arm_and_reset();
        load_rewrite_fragments_for_versions(&reopened, version_numbers, &mut fragments)
            .await
            .unwrap();
        assert!(probe.reads.load(Ordering::SeqCst) >= 2);
        let peak = probe.peak.load(Ordering::SeqCst);
        if io_parallelism >= 2 {
            assert!(
                peak >= 2,
                "expected concurrent transaction reads, got peak={peak} (io_parallelism={io_parallelism})"
            );
        }
        assert!(
            peak <= io_parallelism,
            "peak in-flight transaction reads {peak} exceeded io_parallelism {io_parallelism}"
        );
        probe.armed.store(false, Ordering::SeqCst);
        let rows = reopened
            .statistics()
            .zone_null_rows("x_zonemap")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(rows.values().as_ref(), &[1, 3, 5, 9, 11, 13]);
    }

    #[tokio::test]
    async fn test_zone_null_rows_preserves_first_transaction_error() {
        let dir = TempStrDir::default();
        let mut dataset = write_two_segment_stable_null_zonemap(&dir).await;
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        append_retained_versions(&mut dataset, 6).await;
        cleanup_retaining(&dataset, 7).await;

        let versions: Vec<u64> = dataset
            .versions()
            .await
            .unwrap()
            .into_iter()
            .map(|v| v.version)
            .collect();
        assert!(versions.len() >= 4);
        let earlier = versions[1];
        let later = versions[versions.len() - 1];

        let probe =
            DelayedTxStoreWrapper::new(std::time::Duration::from_millis(20), vec![earlier, later]);
        let params = lance_io::storage::StorageParams {
            backend_wrappers: vec![Arc::new(probe.clone())],
            ..Default::default()
        };
        let uri = format!("file-object-store://{}", dir.as_ref().replace('\\', "/"));
        let reopened = crate::dataset::builder::DatasetBuilder::from_uri(&uri)
            .with_store_params(params)
            .load()
            .await
            .unwrap();
        let mut fragments = HashMap::new();
        probe.arm_and_reset();
        let err =
            load_rewrite_fragments_for_versions(&reopened, vec![earlier, later], &mut fragments)
                .await
                .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains(&format!("version {earlier}")),
            "expected earliest failing version {earlier}, got: {msg}"
        );
    }

    async fn write_status_dataset(
        uri: &str,
        enable_stable_row_ids: bool,
    ) -> crate::dataset::Dataset {
        let batch = record_batch!(
            (
                "status",
                Utf8,
                [
                    Some("CREATED"),
                    Some("PAID"),
                    Some("CREATED"),
                    None,
                    Some("PAID"),
                    Some("UNKNOWN"),
                    Some("UNKNOWN"),
                    Some("PAID")
                ]
            ),
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7])
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["status"],
                lance_index::IndexType::Bitmap,
                Some("status_bitmap".to_string()),
                &lance_index::scalar::ScalarIndexParams::for_builtin(
                    lance_index::scalar::BuiltinIndexType::Bitmap,
                ),
                false,
            )
            .await
            .unwrap();
        dataset
    }

    fn counts_map(batch: &RecordBatch) -> BTreeMap<(u64, Option<String>), u64> {
        let fragment_ids = batch["fragment_id"]
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap();
        let values = batch["value"]
            .as_any()
            .downcast_ref::<arrow_array::StringArray>()
            .unwrap();
        let counts = batch["count"]
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap();
        (0..batch.num_rows())
            .map(|idx| {
                let value = if values.is_null(idx) {
                    None
                } else {
                    Some(values.value(idx).to_string())
                };
                ((fragment_ids.value(idx), value), counts.value(idx))
            })
            .collect()
    }

    #[rstest::rstest]
    #[case::row_address(false)]
    #[case::stable_row_id(true)]
    #[tokio::test]
    async fn test_bitmap_value_counts_multi_fragment_and_nulls(
        #[case] enable_stable_row_ids: bool,
    ) {
        let dataset = write_status_dataset("memory://", enable_stable_row_ids).await;
        assert_eq!(dataset.fragments().len(), 2);

        let batch = dataset
            .statistics()
            .bitmap_value_counts("status_bitmap", None)
            .await
            .unwrap();
        assert_eq!(
            batch
                .schema()
                .fields()
                .iter()
                .map(|field| field.name().as_str())
                .collect::<Vec<_>>(),
            vec!["fragment_id", "value", "count"]
        );
        assert_eq!(
            counts_map(&batch),
            BTreeMap::from([
                ((0, Some("CREATED".to_string())), 2),
                ((0, Some("PAID".to_string())), 1),
                ((0, None), 1),
                ((1, Some("PAID".to_string())), 2),
                ((1, Some("UNKNOWN".to_string())), 2),
            ])
        );

        let filtered = dataset
            .statistics()
            .bitmap_value_counts("status_bitmap", Some(&[1]))
            .await
            .unwrap();
        assert_eq!(
            counts_map(&filtered),
            BTreeMap::from([
                ((1, Some("PAID".to_string())), 2),
                ((1, Some("UNKNOWN".to_string())), 2),
            ])
        );
    }

    #[rstest::rstest]
    #[case::empty_selection(&[])]
    #[case::uncovered_fragment(&[99])]
    #[tokio::test]
    async fn test_bitmap_value_counts_empty_selection(#[case] fragment_ids: &[u32]) {
        let dataset = write_status_dataset("memory://", false).await;
        let batch = dataset
            .statistics()
            .bitmap_value_counts("status_bitmap", Some(fragment_ids))
            .await
            .unwrap();
        assert_eq!(batch.num_rows(), 0);
        assert_eq!(
            batch
                .schema()
                .fields()
                .iter()
                .map(|field| (
                    field.name().as_str(),
                    field.data_type().clone(),
                    field.is_nullable()
                ))
                .collect::<Vec<_>>(),
            vec![
                ("fragment_id", DataType::UInt64, false),
                ("value", DataType::Utf8, true),
                ("count", DataType::UInt64, false),
            ]
        );
    }

    #[rstest::rstest]
    #[case::row_address(false)]
    #[case::stable_row_id(true)]
    #[tokio::test]
    async fn test_bitmap_value_counts_keep_deleted_membership(#[case] enable_stable_row_ids: bool) {
        let mut dataset = write_status_dataset("memory://", enable_stable_row_ids).await;
        dataset.delete("status = 'UNKNOWN'").await.unwrap();
        let batch = dataset
            .statistics()
            .bitmap_value_counts("status_bitmap", Some(&[1]))
            .await
            .unwrap();
        assert_eq!(
            counts_map(&batch).get(&(1, Some("UNKNOWN".to_string()))),
            Some(&2)
        );
    }

    #[rstest::rstest]
    #[case::row_address(false)]
    #[case::stable_row_id(true)]
    #[tokio::test]
    async fn test_bitmap_value_counts_withdrawn_segment_coverage(#[case] stable_row_ids: bool) {
        // An in-place column rewrite withdraws fragment 0 from the old segment
        // while leaving its postings in the file. After an append, those
        // leftover postings must not be counted with the replacement segment.
        let dir = TempStrDir::default();
        let mut dataset = write_status_dataset(dir.as_str(), stable_row_ids).await;
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("untouched".into(), "id".into())]),
                None,
                None,
            )
            .await
            .unwrap();
        let source = record_batch!(("id", Int32, [0]), ("status", Utf8, ["CHANGED"])).unwrap();
        MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .write_mode(MergeInsertWriteMode::RewriteColumns)
            .try_build()
            .unwrap()
            .execute_batches(vec![source])
            .await
            .unwrap();
        let mut dataset = Dataset::open(dir.as_str()).await.unwrap();
        let indices = dataset.load_indices().await.unwrap();
        let bitmap = indices
            .iter()
            .find(|idx| idx.name == "status_bitmap")
            .unwrap();
        assert_eq!(
            bitmap.fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([1])
        );
        dataset
            .optimize_indices(&lance_index::optimize::OptimizeOptions::append())
            .await
            .unwrap();
        assert_eq!(
            dataset
                .load_indices_by_name("status_bitmap")
                .await
                .unwrap()
                .len(),
            2
        );
        let counts = dataset
            .statistics()
            .bitmap_value_counts("status_bitmap", None)
            .await
            .unwrap();
        assert_eq!(
            counts_map(&counts),
            BTreeMap::from([
                ((0, Some("CHANGED".to_owned())), 1),
                ((0, Some("CREATED".to_owned())), 1),
                ((0, Some("PAID".to_owned())), 1),
                ((0, None), 1),
                ((1, Some("PAID".to_owned())), 2),
                ((1, Some("UNKNOWN".to_owned())), 2),
            ])
        );
    }

    #[rstest::rstest]
    #[case::row_address(false)]
    #[case::stable_row_id(true)]
    #[tokio::test]
    async fn test_bitmap_value_counts_leave_out_overlaid_fragment(#[case] stable_row_ids: bool) {
        // The overlay replaces one value of fragment 0. The segment still lists
        // fragment 0 in its coverage.
        async fn counts(
            dataset: &Dataset,
            fragment_ids: Option<&[u32]>,
        ) -> BTreeMap<(u64, Option<String>), u64> {
            let batch = dataset
                .statistics()
                .bitmap_value_counts("status_bitmap", fragment_ids)
                .await
                .unwrap();
            counts_map(&batch)
        }
        let dataset = write_status_dataset("memory://", stable_row_ids).await;
        let values =
            record_batch!(("_rowaddr", UInt64, [0]), ("status", Utf8, ["CHANGED"])).unwrap();
        let mut dataset = commit_overlay(dataset, 0, values).await;

        let second_fragment = BTreeMap::from([
            ((1, Some("PAID".to_owned())), 2),
            ((1, Some("UNKNOWN".to_owned())), 2),
        ]);
        assert_eq!(counts(&dataset, None).await, second_fragment);
        assert_eq!(counts(&dataset, Some(&[0])).await, BTreeMap::new());

        // A rebuild indexes the overlaid fragment again, which brings its counts back.
        dataset
            .create_index(
                &["status"],
                lance_index::IndexType::Bitmap,
                Some("status_bitmap".to_string()),
                &lance_index::scalar::ScalarIndexParams::for_builtin(
                    lance_index::scalar::BuiltinIndexType::Bitmap,
                ),
                true,
            )
            .await
            .unwrap();
        let mut expected = second_fragment;
        expected.extend([
            ((0, Some("CHANGED".to_owned())), 1),
            ((0, Some("CREATED".to_owned())), 1),
            ((0, Some("PAID".to_owned())), 1),
            ((0, None), 1),
        ]);
        assert_eq!(counts(&dataset, None).await, expected);
    }

    #[tokio::test]
    async fn test_bitmap_value_counts_rejects_missing_and_wrong_type() {
        let mut dataset = write_status_dataset("memory://", false).await;
        dataset
            .create_index(
                &["id"],
                lance_index::IndexType::Scalar,
                Some("id_btree".to_string()),
                &lance_index::scalar::ScalarIndexParams::for_builtin(
                    lance_index::scalar::BuiltinIndexType::BTree,
                ),
                false,
            )
            .await
            .unwrap();

        let missing = dataset
            .statistics()
            .bitmap_value_counts("missing", None)
            .await
            .unwrap_err();
        assert!(matches!(missing, Error::InvalidInput { .. }));
        assert!(missing.to_string().contains("not found"));

        let wrong = dataset
            .statistics()
            .bitmap_value_counts("id_btree", None)
            .await
            .unwrap_err();
        assert!(matches!(wrong, Error::InvalidInput { .. }));
        assert!(wrong.to_string().contains("not a BITMAP"));
    }

    #[tokio::test]
    async fn test_bitmap_value_counts_ignores_leftover_partial_shard() {
        let test_dir = TempStrDir::default();
        let dataset = write_status_dataset(&test_dir, false).await;
        let expected = counts_map(
            &dataset
                .statistics()
                .bitmap_value_counts("status_bitmap", None)
                .await
                .unwrap(),
        );
        let uuid = dataset.load_indices().await.unwrap()[0].uuid;
        let index_dir = std::path::Path::new(test_dir.as_ref())
            .join("_indices")
            .join(uuid.to_string());

        // A leftover shard from a smaller index is incomplete relative to the
        // canonical lookup that queries still open.
        let shard_dir = TempStrDir::default();
        let shard_batch =
            record_batch!(("status", Utf8, [Some("CREATED")]), ("id", Int32, [0])).unwrap();
        let shard_reader =
            RecordBatchIterator::new(vec![Ok(shard_batch.clone())], shard_batch.schema());
        let mut shard_dataset = Dataset::write(shard_reader, shard_dir.as_ref(), None)
            .await
            .unwrap();
        shard_dataset
            .create_index(
                &["status"],
                lance_index::IndexType::Bitmap,
                Some("status_bitmap".to_string()),
                &lance_index::scalar::ScalarIndexParams::for_builtin(
                    lance_index::scalar::BuiltinIndexType::Bitmap,
                ),
                false,
            )
            .await
            .unwrap();
        let shard_uuid = shard_dataset.load_indices().await.unwrap()[0].uuid;
        let shard_lookup = std::path::Path::new(shard_dir.as_ref())
            .join("_indices")
            .join(shard_uuid.to_string())
            .join("bitmap_page_lookup.lance");
        std::fs::copy(
            &shard_lookup,
            index_dir.join("part_0_bitmap_page_lookup.lance"),
        )
        .unwrap();
        assert!(index_dir.join("bitmap_page_lookup.lance").exists());
        assert!(index_dir.join("part_0_bitmap_page_lookup.lance").exists());

        let dataset = Dataset::open(test_dir.as_ref()).await.unwrap();
        let batch = dataset
            .statistics()
            .bitmap_value_counts("status_bitmap", None)
            .await
            .unwrap();
        assert_eq!(counts_map(&batch), expected);
        assert_eq!(
            expected,
            BTreeMap::from([
                ((0, Some("CREATED".to_owned())), 2),
                ((0, Some("PAID".to_owned())), 1),
                ((0, None), 1),
                ((1, Some("PAID".to_owned())), 2),
                ((1, Some("UNKNOWN".to_owned())), 2),
            ])
        );
    }

    #[tokio::test]
    async fn test_bitmap_value_counts_preserves_canonical_open_error() {
        let test_dir = TempStrDir::default();
        let dataset = write_status_dataset(&test_dir, false).await;
        let uuid = dataset.load_indices().await.unwrap()[0].uuid;
        let index_dir = std::path::Path::new(test_dir.as_ref())
            .join("_indices")
            .join(uuid.to_string());
        std::fs::rename(
            index_dir.join("bitmap_page_lookup.lance"),
            index_dir.join("part_0_bitmap_page_lookup.lance"),
        )
        .unwrap();

        let dataset = Dataset::open(test_dir.as_ref()).await.unwrap();
        let err = dataset
            .statistics()
            .bitmap_value_counts("status_bitmap", None)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("bitmap_page_lookup.lance"),
            "open error should name the canonical lookup file, got: {err}"
        );
    }

    #[tokio::test]
    async fn test_bitmap_value_counts_legacy_row_id_domain_fixture() {
        let dir =
            crate::utils::test::copy_test_data_to_tmp("v0.20.0/old_btree_bitmap_indices.lance")
                .unwrap();
        let dataset = Dataset::open(&dir.path_str()).await.unwrap();
        let indices = dataset.load_indices().await.unwrap();
        let bitmap = indices
            .iter()
            .find(|idx| {
                idx.index_details
                    .as_ref()
                    .is_some_and(|details| details.type_url.ends_with("BitmapIndexDetails"))
            })
            .expect("legacy fixture should contain a bitmap index");
        let batch = dataset
            .statistics()
            .bitmap_value_counts(&bitmap.name, None)
            .await
            .unwrap();
        assert!(batch.num_rows() > 0);
        let total: u64 = batch["count"]
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap()
            .values()
            .iter()
            .sum();
        assert_eq!(total, dataset.count_rows(None).await.unwrap() as u64);
    }

    fn dictionary_utf8_scalar(value: &str) -> ScalarValue {
        ScalarValue::Dictionary(
            Box::new(DataType::Int8),
            Box::new(ScalarValue::Utf8(Some(value.to_string()))),
        )
    }

    #[test]
    fn test_counts_to_batch_repeated_dictionary_categories() {
        // DataFusion 55.3 assigns dictionary keys by output row. Two categories
        // repeated across 65 fragments produce 130 rows, which overflows Int8
        // keys even though only two distinct values are present.
        let value_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
        let mut counts = HashMap::new();
        for fragment_id in 0..65 {
            counts.insert(
                (
                    fragment_id,
                    CountKey::Value(dictionary_utf8_scalar("CREATED")),
                ),
                1,
            );
            counts.insert(
                (fragment_id, CountKey::Value(dictionary_utf8_scalar("PAID"))),
                1,
            );
        }

        let batch = counts_to_batch(counts, &value_type).unwrap();
        assert_eq!(batch.num_rows(), 130);
        assert_eq!(batch.schema().field(1).data_type(), &value_type);

        let values = batch["value"]
            .as_any()
            .downcast_ref::<DictionaryArray<Int8Type>>()
            .unwrap();
        let dictionary = values
            .values()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let decoded: Vec<_> = (0..values.len())
            .map(|idx| {
                dictionary
                    .value(values.keys().value(idx) as usize)
                    .to_string()
            })
            .collect();
        assert_eq!(
            decoded.iter().filter(|value| *value == "CREATED").count(),
            65
        );
        assert_eq!(decoded.iter().filter(|value| *value == "PAID").count(), 65);
        assert!(dictionary.len() <= 2);
    }

    #[rstest::rstest]
    #[case::utf8(DataType::Utf8)]
    #[case::binary(DataType::Binary)]
    fn test_counts_to_batch_rejects_i32_offset_overflow(#[case] value_type: DataType) {
        // A 2 GiB fixture is unnecessary: the bound is checked before Arrow
        // builds 32-bit offsets, so the unit test can feed the limit directly.
        let at_limit = checked_add_offset_bytes(i32::MAX as usize, 0, &value_type).unwrap();
        assert_eq!(at_limit, i32::MAX as usize);

        let err = checked_add_offset_bytes(i32::MAX as usize, 1, &value_type).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string().contains("32-bit offset"),
            "overflow should name the Arrow offset limit, got: {err}"
        );

        let scalars = match &value_type {
            DataType::Utf8 => vec![
                ScalarValue::Utf8(Some("CREATED".to_string())),
                ScalarValue::Utf8(Some("PAID".to_string())),
            ],
            DataType::Binary => vec![
                ScalarValue::Binary(Some(b"CREATED".to_vec())),
                ScalarValue::Binary(Some(b"PAID".to_vec())),
            ],
            other => panic!("unexpected value type {other}"),
        };
        check_variable_width_offsets(&scalars, &value_type).unwrap();
    }

    #[test]
    fn zonemap_statistics_futures_are_send() {
        fn assert_send<F: std::future::Future + Send>(_: F)
        where
            F::Output: Send,
        {
        }
        fn check(dataset: &Dataset) {
            assert_send(dataset.statistics().column_value_range("id"));
            assert_send(dataset.statistics().zone_statistics("id_idx"));
            assert_send(dataset.statistics().bitmap_value_counts("id_bitmap", None));
            assert_send(dataset.statistics().zone_null_rows("x_zonemap"));
        }
        let _ = check;
    }

    #[derive(Debug)]
    struct BitmapOutOfOrderReads {
        first: Path,
        second: Path,
        second_failed: tokio::sync::watch::Sender<bool>,
    }

    #[derive(Debug, Default)]
    struct BitmapReadProbe {
        in_flight: std::sync::atomic::AtomicUsize,
        peak: std::sync::atomic::AtomicUsize,
        head_in_flight: std::sync::atomic::AtomicUsize,
        head_peak: std::sync::atomic::AtomicUsize,
        lookup_reads: std::sync::atomic::AtomicUsize,
        hold_until: usize,
        out_of_order_reads: Option<BitmapOutOfOrderReads>,
    }

    impl BitmapReadProbe {
        fn new(hold_until: usize) -> Self {
            Self {
                hold_until,
                ..Default::default()
            }
        }

        fn reset(&self) {
            self.in_flight.store(0, Ordering::SeqCst);
            self.peak.store(0, Ordering::SeqCst);
            self.head_in_flight.store(0, Ordering::SeqCst);
            self.head_peak.store(0, Ordering::SeqCst);
            self.lookup_reads.store(0, Ordering::SeqCst);
        }
    }

    #[derive(Debug)]
    struct BitmapReadWrapper(Arc<BitmapReadProbe>);

    impl BackendWrapper for BitmapReadWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            store: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            Arc::new(ObservedBitmapStore {
                store,
                probe: self.0.clone(),
            })
        }
    }

    #[derive(Debug)]
    struct ObservedBitmapStore {
        store: Arc<dyn StorageBackend>,
        probe: Arc<BitmapReadProbe>,
    }

    impl std::fmt::Display for ObservedBitmapStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "ObservedBitmapStore({})", self.store)
        }
    }

    #[lance_derive::async_trait]
    impl StorageBackend for ObservedBitmapStore {
        async fn get_opts(&self, path: &Path, options: GetOptions) -> StoreResult<GetResult> {
            let is_lookup =
                path.filename() == Some(lance_index::scalar::bitmap::BITMAP_LOOKUP_NAME);
            if !is_lookup {
                return self.store.get_opts(path, options).await;
            }

            if let Some(reads) = &self.probe.out_of_order_reads {
                if path == &reads.second {
                    reads.second_failed.send_replace(true);
                    return Err(StorageError::NotFound {
                        path: path.to_string(),
                        source: "injected missing bitmap lookup".into(),
                    });
                }
                if path == &reads.first {
                    let mut rx = reads.second_failed.subscribe();
                    let _ = tokio::time::timeout(
                        std::time::Duration::from_millis(250),
                        rx.wait_for(|failed| *failed),
                    )
                    .await;
                }
                return self.store.get_opts(path, options).await;
            }

            if options.head {
                let in_flight = self.probe.head_in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                self.probe.head_peak.fetch_max(in_flight, Ordering::SeqCst);
                if self.probe.hold_until > 1 {
                    let _ = tokio::time::timeout(std::time::Duration::from_millis(150), async {
                        while self.probe.head_peak.load(Ordering::SeqCst) < self.probe.hold_until {
                            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                        }
                    })
                    .await;
                }
                let result = self.store.get_opts(path, options).await;
                self.probe.head_in_flight.fetch_sub(1, Ordering::SeqCst);
                return result;
            }

            self.probe.lookup_reads.fetch_add(1, Ordering::SeqCst);
            let in_flight = self.probe.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.probe.peak.fetch_max(in_flight, Ordering::SeqCst);
            if self.probe.hold_until > 1 {
                let _ = tokio::time::timeout(std::time::Duration::from_millis(300), async {
                    while self.probe.peak.load(Ordering::SeqCst) < self.probe.hold_until {
                        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                    }
                })
                .await;
            }
            let result = self.store.get_opts(path, options).await;
            self.probe.in_flight.fetch_sub(1, Ordering::SeqCst);
            result
        }

        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[std::ops::Range<u64>],
        ) -> StoreResult<Vec<bytes::Bytes>> {
            self.store.get_ranges(location, ranges).await
        }

        async fn put_opts(
            &self,
            path: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> StoreResult<PutResult> {
            self.store.put_opts(path, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            path: &Path,
            opts: PutMultipartOptions,
        ) -> StoreResult<Box<dyn MultipartUpload>> {
            self.store.put_multipart_opts(path, opts).await
        }

        fn delete_stream(
            &self,
            paths: BoxStream<'static, StoreResult<Path>>,
        ) -> BoxStream<'static, StoreResult<Path>> {
            self.store.delete_stream(paths)
        }

        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
            self.store.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, StoreResult<ObjectMeta>> {
            self.store.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StoreResult<ListResult> {
            self.store.list_with_delimiter(prefix).await
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> StoreResult<PaginatedListResult> {
            self.store.list_paginated(prefix, options).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> StoreResult<()> {
            self.store.copy_opts(from, to, options).await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            options: RenameOptions,
        ) -> StoreResult<()> {
            self.store.rename_opts(from, to, options).await
        }
    }

    async fn write_multi_segment_bitmap_dataset(uri: &str, num_segments: usize) -> Dataset {
        let values = ["A", "B", "C", "D"];
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("status", DataType::Utf8, true),
            ArrowField::new("id", DataType::Int32, false),
        ]));
        let mut status_vals = Vec::with_capacity(num_segments * 4);
        let mut id_vals = Vec::with_capacity(num_segments * 4);
        for seg in 0..num_segments {
            for row in 0..4usize {
                status_vals.push(if row == 3 {
                    None
                } else {
                    Some(values[(seg + row) % values.len()])
                });
                id_vals.push((seg * 4 + row) as i32);
            }
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(arrow_array::StringArray::from(status_vals)) as ArrayRef,
                Arc::new(arrow_array::Int32Array::from(id_vals)) as ArrayRef,
            ],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            uri,
            Some(WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), num_segments);

        let params = lance_index::scalar::ScalarIndexParams::for_builtin(
            lance_index::scalar::BuiltinIndexType::Bitmap,
        );
        let mut segments = Vec::with_capacity(num_segments);
        for frag in 0..num_segments {
            segments.push(
                dataset
                    .create_index_builder(&["status"], lance_index::IndexType::Bitmap, &params)
                    .name("status_bitmap".to_string())
                    .fragments(vec![frag as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("status_bitmap", "status", segments)
            .await
            .unwrap();
        dataset
    }

    #[rstest::rstest]
    #[case::limited(1, 1, 1)]
    #[case::pair(2, 2, 2)]
    #[case::overlapping(4, 2, 4)]
    #[tokio::test]
    async fn test_bitmap_value_counts_loads_segments_concurrently_within_cap(
        #[case] io_parallelism: usize,
        #[case] expected_min: usize,
        #[case] expected_max: usize,
    ) {
        let dir = TempStrDir::default();
        let dataset = write_multi_segment_bitmap_dataset(dir.as_str(), 6).await;
        let version = dataset.version_id();
        let expected = counts_map(
            &dataset
                .statistics()
                .bitmap_value_counts("status_bitmap", None)
                .await
                .unwrap(),
        );

        let probe = Arc::new(BitmapReadProbe::new(io_parallelism));
        let cold = crate::dataset::builder::DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(crate::session::Session::new(
                0,
                0,
                Default::default(),
            )))
            .with_version(version)
            .with_store_params(lance_io::storage::StorageParams {
                io_parallelism: Some(io_parallelism),
                backend_wrappers: vec![Arc::new(BitmapReadWrapper(Arc::clone(&probe)))],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();

        probe.reset();
        let actual = counts_map(
            &cold
                .statistics()
                .bitmap_value_counts("status_bitmap", None)
                .await
                .unwrap(),
        );
        let peak = probe.peak.load(Ordering::SeqCst);
        assert_eq!(actual, expected);
        assert!(
            probe.lookup_reads.load(Ordering::SeqCst) >= 6,
            "expected at least one lookup read per segment"
        );
        assert!(
            (expected_min..=expected_max).contains(&peak),
            "bitmap_value_counts peak {peak} not in {expected_min}..={expected_max}"
        );
    }

    #[tokio::test]
    async fn test_bitmap_value_counts_respects_shallow_clone_source_cap() {
        let base_uri = format!("shared-memory://bitmap-base-{}/table", uuid::Uuid::new_v4());
        let clone_dir = TempStrDir::default();
        let mut source = write_multi_segment_bitmap_dataset(&base_uri, 4).await;
        let source_version = source.version_id();
        let expected = counts_map(
            &source
                .statistics()
                .bitmap_value_counts("status_bitmap", None)
                .await
                .unwrap(),
        );

        source
            .shallow_clone(clone_dir.as_str(), source_version, None)
            .await
            .unwrap();

        let probe = Arc::new(BitmapReadProbe::new(2));
        let clone = crate::dataset::builder::DatasetBuilder::from_uri(clone_dir.as_str())
            .with_session(Arc::new(crate::session::Session::new(
                0,
                0,
                Default::default(),
            )))
            .with_store_params(lance_io::storage::StorageParams {
                io_parallelism: Some(2),
                backend_wrappers: vec![Arc::new(BitmapReadWrapper(Arc::clone(&probe)))],
                ..Default::default()
            })
            .with_base_store_params(
                &base_uri,
                lance_io::storage::StorageParams {
                    io_parallelism: Some(1),
                    backend_wrappers: vec![Arc::new(BitmapReadWrapper(Arc::clone(&probe)))],
                    ..Default::default()
                },
            )
            .load()
            .await
            .unwrap();

        let segs = clone.load_indices_by_name("status_bitmap").await.unwrap();
        assert_eq!(segs.len(), 4);
        assert!(segs.iter().all(|s| s.base_id.is_some()));

        probe.reset();
        let actual = counts_map(
            &clone
                .statistics()
                .bitmap_value_counts("status_bitmap", None)
                .await
                .unwrap(),
        );
        assert_eq!(actual, expected);
        assert_eq!(
            probe.peak.load(Ordering::SeqCst),
            1,
            "bitmap_value_counts must cap concurrency at source store io_parallelism=1"
        );
        assert!(
            probe.head_peak.load(Ordering::SeqCst) <= 1,
            "cold HEAD requests must also respect source store io_parallelism=1"
        );
    }

    #[tokio::test]
    async fn test_bitmap_value_counts_first_error_order_is_deterministic() {
        let dir = TempStrDir::default();
        let dataset = write_multi_segment_bitmap_dataset(dir.as_str(), 2).await;
        let version = dataset.version_id();
        let segments = dataset.load_indices_by_name("status_bitmap").await.unwrap();
        assert_eq!(segments.len(), 2);
        let lookup_path = |seg: &IndexMetadata| {
            dataset
                .indices_dir()
                .join(seg.uuid.to_string())
                .join(lance_index::scalar::bitmap::BITMAP_LOOKUP_NAME)
        };
        let [first, second] = [lookup_path(&segments[0]), lookup_path(&segments[1])];
        let store = dataset.storage(None).await.unwrap();
        store.delete(&first).await.unwrap();
        store.delete(&second).await.unwrap();

        let (second_failed, _rx) = tokio::sync::watch::channel(false);
        let probe = Arc::new(BitmapReadProbe {
            out_of_order_reads: Some(BitmapOutOfOrderReads {
                first: first.clone(),
                second,
                second_failed,
            }),
            ..Default::default()
        });
        let cold = crate::dataset::builder::DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(crate::session::Session::new(
                0,
                0,
                Default::default(),
            )))
            .with_version(version)
            .with_store_params(lance_io::storage::StorageParams {
                io_parallelism: Some(2),
                backend_wrappers: vec![Arc::new(BitmapReadWrapper(probe))],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();

        let err = cold
            .statistics()
            .bitmap_value_counts("status_bitmap", None)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains(first.as_ref()),
            "expected segment 0 error path {}, got: {err}",
            first
        );
    }

    #[tokio::test]
    async fn test_bitmap_value_counts_budget_bounds_concurrency_and_allows_oversized() {
        let dir = TempStrDir::default();
        let dataset = write_multi_segment_bitmap_dataset(dir.as_str(), 4).await;
        let version = dataset.version_id();
        let expected = counts_map(
            &dataset
                .statistics()
                .bitmap_value_counts("status_bitmap", None)
                .await
                .unwrap(),
        );
        let segs = dataset.load_indices_by_name("status_bitmap").await.unwrap();
        let est = bitmap_segment_estimate_bytes(
            bitmap_lookup_file_size_bytes(&segs[0]),
            MIN_ZONEMAP_ESTIMATE_BYTES,
            true,
        );

        // Tight budget fitting exactly one segment serializes concurrent opens.
        let tight_limiter = Arc::new(ZoneMapStatsLimiter::for_limits(Some(est), None));
        let tight_probe = Arc::new(BitmapReadProbe::new(2));
        let tight_ds = crate::dataset::builder::DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(crate::session::Session::new(
                0,
                0,
                Default::default(),
            )))
            .with_version(version)
            .with_store_params(lance_io::storage::StorageParams {
                io_parallelism: Some(4),
                backend_wrappers: vec![Arc::new(BitmapReadWrapper(Arc::clone(&tight_probe)))],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        tight_probe.reset();
        let tight_actual = counts_map(
            &tight_ds
                .statistics()
                .bitmap_value_counts_with_limiter("status_bitmap", None, Arc::clone(&tight_limiter))
                .await
                .unwrap(),
        );
        assert_eq!(tight_actual, expected);
        assert_eq!(tight_probe.peak.load(Ordering::SeqCst), 1);
        assert!(
            tight_limiter.budget.stats().waited > std::time::Duration::ZERO,
            "expected tight budget to serialize segments"
        );
        assert_eq!(tight_limiter.budget.reserved_bytes(), 0);

        // Budget smaller than a single segment's estimate still completes without deadlock.
        let oversized_limiter = Arc::new(ZoneMapStatsLimiter::for_limits(Some(est / 2), None));
        let oversized_probe = Arc::new(BitmapReadProbe::new(2));
        let oversized_ds = crate::dataset::builder::DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(crate::session::Session::new(
                0,
                0,
                Default::default(),
            )))
            .with_version(version)
            .with_store_params(lance_io::storage::StorageParams {
                io_parallelism: Some(4),
                backend_wrappers: vec![Arc::new(BitmapReadWrapper(Arc::clone(&oversized_probe)))],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        oversized_probe.reset();
        let oversized_actual = counts_map(
            &tokio::time::timeout(
                std::time::Duration::from_secs(10),
                oversized_ds.statistics().bitmap_value_counts_with_limiter(
                    "status_bitmap",
                    None,
                    Arc::clone(&oversized_limiter),
                ),
            )
            .await
            .expect("oversized segment must not deadlock under reserve_when")
            .unwrap(),
        );
        assert_eq!(oversized_actual, expected);
        assert_eq!(oversized_probe.peak.load(Ordering::SeqCst), 1);
        assert_eq!(oversized_limiter.budget.reserved_bytes(), 0);
    }

    #[test]
    fn test_zonemap_stats_limiter_for_limits() {
        // Ample / uncapped host without session budget -> 256 MiB, unconstrained.
        let ample = ZoneMapStatsLimiter::for_limits(None, None);
        assert_eq!(
            ample.budget.limit(),
            DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES
        );
        assert!(!ample.is_constrained());

        let ample_4g = ZoneMapStatsLimiter::for_limits(None, Some(4 * 1024 * 1024 * 1024));
        assert_eq!(
            ample_4g.budget.limit(),
            DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES
        );
        assert!(!ample_4g.is_constrained());

        // Explicit large session budget (1 GiB) on ample host stays unconstrained (no 4-wide cap).
        let large_session =
            ZoneMapStatsLimiter::for_limits(Some(1024 * 1024 * 1024), Some(4 * 1024 * 1024 * 1024));
        assert_eq!(
            large_session.budget.limit(),
            DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES
        );
        assert!(!large_session.is_constrained());

        // Constrained 96 MiB cgroup -> 16 MiB budget, constrained.
        let tight_96m = ZoneMapStatsLimiter::for_limits(None, Some(96 * 1024 * 1024));
        assert_eq!(tight_96m.budget.limit(), 16 * 1024 * 1024);
        assert!(tight_96m.is_constrained());

        // Large session budget inside a 96 MiB cgroup still honors the 16 MiB cgroup cap.
        let large_sess_in_tight =
            ZoneMapStatsLimiter::for_limits(Some(512 * 1024 * 1024), Some(96 * 1024 * 1024));
        assert_eq!(large_sess_in_tight.budget.limit(), 16 * 1024 * 1024);
        assert!(large_sess_in_tight.is_constrained());

        // Small explicit session budget (16 MiB or 1 byte) on ample host -> constrained.
        let tight_sess = ZoneMapStatsLimiter::for_limits(Some(16 * 1024 * 1024), None);
        assert_eq!(tight_sess.budget.limit(), 16 * 1024 * 1024);
        assert!(tight_sess.is_constrained());

        let one_byte = ZoneMapStatsLimiter::for_limits(Some(1), None);
        assert_eq!(one_byte.budget.limit(), 1);
        assert!(one_byte.is_constrained());

        // Zero cgroup limit clamps to 1 MiB minimum and stays constrained.
        let zero_cg = ZoneMapStatsLimiter::for_limits(None, Some(0));
        assert_eq!(
            zero_cg.budget.limit(),
            MIN_CGROUP_ZONEMAP_DECODE_BUDGET_BYTES
        );
        assert!(zero_cg.is_constrained());

        // 1536 MiB boundary: `constrained_cgroup_limit_bytes` still returns `Some`
        // for `< 2 GiB`, but `1536 MiB / 6 == 256 MiB` reaches the ample budget
        // ceiling and disables the 4-slot cap.
        let below_1536m = 1536 * 1024 * 1024 - 1;
        let just_below_1536m =
            ZoneMapStatsLimiter::for_limits(Some(1024 * 1024 * 1024), Some(below_1536m));
        assert_eq!(
            just_below_1536m.budget.limit(),
            below_1536m / CONSTRAINED_CGROUP_BUDGET_DIVISOR
        );
        assert!(just_below_1536m.is_constrained());

        let at_1536m = ZoneMapStatsLimiter::for_limits(None, Some(1536 * 1024 * 1024));
        assert_eq!(
            at_1536m.budget.limit(),
            DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES
        );
        assert!(!at_1536m.is_constrained());

        let at_1536m_large_sess =
            ZoneMapStatsLimiter::for_limits(Some(1024 * 1024 * 1024), Some(1536 * 1024 * 1024));
        assert_eq!(
            at_1536m_large_sess.budget.limit(),
            DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES
        );
        assert!(!at_1536m_large_sess.is_constrained());

        let just_below_2g = ZoneMapStatsLimiter::for_limits(
            Some(1024 * 1024 * 1024),
            Some(2 * 1024 * 1024 * 1024 - 1),
        );
        assert_eq!(
            just_below_2g.budget.limit(),
            DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES
        );
        assert!(!just_below_2g.is_constrained());

        let at_2g =
            ZoneMapStatsLimiter::for_limits(Some(1024 * 1024 * 1024), Some(2 * 1024 * 1024 * 1024));
        assert_eq!(
            at_2g.budget.limit(),
            DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES
        );
        assert!(!at_2g.is_constrained());
    }

    #[tokio::test]
    async fn test_cached_zonemap_stats_limiter_reuses_effective_limit_and_session() {
        let cache = CachedZoneMapStatsLimiter::new();
        let pid = std::process::id();
        let session_limit = Some(16 * 1024 * 1024);

        // Changing raw cgroup from 192 MiB (32 MiB cgroup budget) to 96 MiB
        // (16 MiB cgroup budget) leaves effective limit at 16 MiB -> zero transition.
        let lease_a = cache
            .acquire_with(pid, session_limit, || Some(192 * 1024 * 1024))
            .await;
        let lease_b = cache
            .acquire_with(pid, session_limit, || Some(96 * 1024 * 1024))
            .await;
        assert!(Arc::ptr_eq(&lease_a.limiter(), &lease_b.limiter()));
        assert_eq!(lease_a.limiter().budget.limit(), 16 * 1024 * 1024);
        drop(lease_b);
        drop(lease_a);

        // Verify Session::clone() shares the same limiter cache while
        // with_read_memory_budget() installs a fresh one.
        let base_session =
            crate::session::Session::default().with_read_memory_limit(16 * 1024 * 1024);
        let cloned_session = base_session.clone();
        assert!(Arc::ptr_eq(
            &base_session.zonemap_stats_limiter,
            &cloned_session.zonemap_stats_limiter
        ));
        let rebudgeted_session = cloned_session.with_read_memory_limit(32 * 1024 * 1024);
        assert!(!Arc::ptr_eq(
            &base_session.zonemap_stats_limiter,
            &rebudgeted_session.zonemap_stats_limiter
        ));
    }

    async fn wait_for_queued_writer(domain: &StatsLimiterDomain) {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while domain.try_read().is_ok() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("expected resize writer to enter the domain write queue");
    }

    #[tokio::test]
    async fn test_cached_zonemap_stats_limiter_serializes_shrink_growth_and_rejects_stale_sample() {
        let cache = Arc::new(CachedZoneMapStatsLimiter::new());
        let pid = std::process::id();
        let current_cgroup = Arc::new(AtomicU64::new(0)); // 0 => None (uncapped / 256 MiB)
        let read_cgroup = |slot: &AtomicU64| {
            let v = slot.load(Ordering::SeqCst);
            (v > 0).then_some(v)
        };

        // 1. Hold an active generation-1 lease with an oversized overdraft reservation.
        let lease1 = cache
            .acquire_with(pid, None, || read_cgroup(&current_cgroup))
            .await;
        let domain = cache.domain_for_pid(pid);
        let limiter1 = lease1.limiter();
        assert_eq!(
            limiter1.budget.limit(),
            DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES
        );
        let oversized_res = limiter1
            .reader
            .admission()
            .reserve_when(|| Some(DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES + 64 * 1024 * 1024))
            .await;
        assert!(limiter1.budget.reserved_bytes() > DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES);

        // 2. Shrink cgroup to 96 MiB (effective 16 MiB) and launch a resizing caller.
        // It must wait until the oversized reservation and lease1 are dropped.
        current_cgroup.store(96 * 1024 * 1024, Ordering::SeqCst);
        let shrink_task = tokio::spawn({
            let cache = Arc::clone(&cache);
            let current_cgroup = Arc::clone(&current_cgroup);
            async move {
                cache
                    .acquire_with(pid, None, || read_cgroup(&current_cgroup))
                    .await
            }
        });
        wait_for_queued_writer(&domain).await;

        // 3. A subsequent reader arriving while the writer is queued must queue
        // behind the writer (fair write-preferring lock prevents writer starvation).
        let follower_started = Arc::new(tokio::sync::Notify::new());
        let follower_task = tokio::spawn({
            let cache = Arc::clone(&cache);
            let current_cgroup = Arc::clone(&current_cgroup);
            let follower_started = Arc::clone(&follower_started);
            async move {
                follower_started.notify_one();
                cache
                    .acquire_with(pid, None, || read_cgroup(&current_cgroup))
                    .await
            }
        });
        follower_started.notified().await;
        tokio::task::yield_now().await;
        assert!(
            !shrink_task.is_finished(),
            "resize must wait until active oversized reservation and lease release"
        );
        assert!(
            !follower_task.is_finished(),
            "arriving readers must queue behind pending resize writer"
        );

        // Release generation-1 reservation and lease -> generation-2 installs cleanly.
        drop(oversized_res);
        assert_eq!(limiter1.budget.reserved_bytes(), 0);
        drop(lease1);

        let lease2 = tokio::time::timeout(std::time::Duration::from_secs(5), shrink_task)
            .await
            .expect("shrink task must complete once generation 1 drains")
            .unwrap();
        let follower_lease = tokio::time::timeout(std::time::Duration::from_secs(5), follower_task)
            .await
            .expect("follower must complete after writer downgrades")
            .unwrap();
        let limiter2 = lease2.limiter();
        assert_eq!(limiter2.budget.limit(), 16 * 1024 * 1024);
        assert!(limiter2.is_constrained());
        assert!(Arc::ptr_eq(&limiter2, &follower_lease.limiter()));
        drop(follower_lease);

        // 4. Stale sample arriving at write lock must re-sample under the write
        // lock (not before) and must NOT reinstall 256 MiB.
        let calls = Arc::new(AtomicU64::new(0));
        let stale_sample_source = Arc::new(AtomicU64::new(0)); // 0 => stale None (256 MiB)
        let first_sample_done = Arc::new(tokio::sync::Notify::new());
        let stale_task = tokio::spawn({
            let cache = Arc::clone(&cache);
            let calls = Arc::clone(&calls);
            let stale_sample_source = Arc::clone(&stale_sample_source);
            let first_sample_done = Arc::clone(&first_sample_done);
            async move {
                cache
                    .acquire_with(pid, None, || {
                        let call_idx = calls.fetch_add(1, Ordering::SeqCst);
                        let sampled = read_cgroup(&stale_sample_source);
                        if call_idx == 0 {
                            first_sample_done.notify_one();
                        }
                        sampled
                    })
                    .await
            }
        });
        first_sample_done.notified().await;
        wait_for_queued_writer(&domain).await;
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "second sample must not run before write lock acquisition"
        );
        assert!(!stale_task.is_finished());

        // Advance the simulated cgroup reading to the current 96 MiB while the
        // writer is blocked waiting for lease2 to drop.
        stale_sample_source.store(96 * 1024 * 1024, Ordering::SeqCst);
        drop(lease2);
        let stale_lease = tokio::time::timeout(std::time::Duration::from_secs(5), stale_task)
            .await
            .expect("stale task must complete once lease2 drops")
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert!(
            Arc::ptr_eq(&limiter2, &stale_lease.limiter()),
            "re-sampling under write lock must preserve generation 2 instead of reinstalling old limit"
        );

        // 5. Growth back to uncapped (256 MiB) also serializes against active lease.
        current_cgroup.store(0, Ordering::SeqCst);
        let growth_task = tokio::spawn({
            let cache = Arc::clone(&cache);
            let current_cgroup = Arc::clone(&current_cgroup);
            async move {
                cache
                    .acquire_with(pid, None, || read_cgroup(&current_cgroup))
                    .await
            }
        });
        wait_for_queued_writer(&domain).await;
        assert!(!growth_task.is_finished());
        drop(stale_lease);
        let lease3 = tokio::time::timeout(std::time::Duration::from_secs(5), growth_task)
            .await
            .expect("growth task must complete once generation 2 drains")
            .unwrap();
        assert_eq!(
            lease3.limiter().budget.limit(),
            DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES
        );
        assert!(!lease3.limiter().is_constrained());
    }

    #[tokio::test]
    async fn test_cached_zonemap_stats_limiter_cancellation_of_waiter_and_active_lease() {
        let cache = Arc::new(CachedZoneMapStatsLimiter::new());
        let pid = std::process::id();

        // Part A: Cancelling a queued writer wakes readers queued behind it while
        // generation 1 is still active.
        let lease1 = cache.acquire_with(pid, None, || None).await;
        let domain = cache.domain_for_pid(pid);
        let limiter1 = lease1.limiter();

        let cancelled_writer = tokio::spawn({
            let cache = Arc::clone(&cache);
            async move {
                cache
                    .acquire_with(pid, None, || Some(96 * 1024 * 1024))
                    .await
            }
        });
        wait_for_queued_writer(&domain).await;
        assert!(!cancelled_writer.is_finished());

        let reader_started = Arc::new(tokio::sync::Notify::new());
        let queued_reader = tokio::spawn({
            let cache = Arc::clone(&cache);
            let reader_started = Arc::clone(&reader_started);
            async move {
                reader_started.notify_one();
                cache.acquire_with(pid, None, || None).await
            }
        });
        reader_started.notified().await;
        tokio::task::yield_now().await;
        assert!(!queued_reader.is_finished());

        cancelled_writer.abort();
        let _ = cancelled_writer.await;
        let reader_lease = tokio::time::timeout(std::time::Duration::from_secs(5), queued_reader)
            .await
            .expect("cancelling queued writer must wake queued readers")
            .unwrap();
        assert!(Arc::ptr_eq(&limiter1, &reader_lease.limiter()));
        drop(reader_lease);
        drop(lease1);

        // Part B: Cancelling an active lease holder holding a constrained slot
        // and oversized reservation releases both before the queued writer
        // installs and admits on the next generation.
        let (held_tx, held_rx) = tokio::sync::oneshot::channel();
        let active_holder = tokio::spawn({
            let cache = Arc::clone(&cache);
            async move {
                let lease = cache
                    .acquire_with(pid, None, || Some(96 * 1024 * 1024))
                    .await;
                let limiter = lease.limiter();
                let slot = Arc::clone(limiter.constrained_slots.as_ref().unwrap())
                    .acquire_owned()
                    .await
                    .unwrap();
                let reservation = limiter
                    .reader
                    .admission()
                    .reserve_when(|| Some(24 * 1024 * 1024))
                    .await;
                let _ = held_tx.send(Arc::clone(&limiter));
                futures::future::pending::<()>().await;
                drop(reservation);
                drop(slot);
                drop(lease);
            }
        });
        let held_limiter = held_rx.await.unwrap();
        assert_eq!(held_limiter.budget.reserved_bytes(), 24 * 1024 * 1024);
        assert_eq!(
            held_limiter
                .constrained_slots
                .as_ref()
                .unwrap()
                .available_permits(),
            CONSTRAINED_MAX_IN_FLIGHT_OPENS - 1
        );

        let next_gen_writer = tokio::spawn({
            let cache = Arc::clone(&cache);
            async move { cache.acquire_with(pid, None, || None).await }
        });
        wait_for_queued_writer(&domain).await;
        assert!(!next_gen_writer.is_finished());

        active_holder.abort();
        let _ = active_holder.await;
        assert_eq!(held_limiter.budget.reserved_bytes(), 0);
        assert_eq!(
            held_limiter
                .constrained_slots
                .as_ref()
                .unwrap()
                .available_permits(),
            CONSTRAINED_MAX_IN_FLIGHT_OPENS
        );

        let next_lease = tokio::time::timeout(std::time::Duration::from_secs(5), next_gen_writer)
            .await
            .expect("aborting active lease holder must unblock queued resize writer")
            .unwrap();
        assert_eq!(
            next_lease.limiter().budget.limit(),
            DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES
        );
        let admitted = next_lease
            .limiter()
            .reader
            .admission()
            .reserve_when(|| Some(1024 * 1024))
            .await;
        assert_eq!(admitted.bytes(), 1024 * 1024);
        drop(admitted);
        drop(next_lease);
    }

    #[tokio::test]
    async fn test_cached_zonemap_stats_limiter_replaces_domain_on_pid_change_while_locked() {
        let cache = CachedZoneMapStatsLimiter::new();
        let parent_pid = std::process::id().wrapping_add(1);
        let child_pid = std::process::id();
        let parent_domain = cache.domain_for_pid(parent_pid);
        let _parent_write_lock = parent_domain.write().await;

        // Simulating a child forked while a parent thread held the domain lock:
        // the new PID must install a fresh domain and proceed without blocking.
        let child_lease = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            cache.acquire_with(child_pid, None, || Some(96 * 1024 * 1024)),
        )
        .await
        .expect("new PID must not block on parent domain lock");
        assert_eq!(child_lease.limiter().budget.limit(), 16 * 1024 * 1024);
        let child_domain = cache.domain_for_pid(child_pid);
        assert!(!Arc::ptr_eq(&parent_domain, &child_domain));
        drop(child_lease);
        drop(_parent_write_lock);
    }

    #[test]
    fn test_adaptive_zonemap_sizing_monotonic_and_unknown_bounds() {
        let sizing = AdaptiveZoneMapSizing::new();
        let limit = 16 * 1024 * 1024;
        // Constrained unknown-size always estimates >= limit.
        assert_eq!(sizing.estimate_bytes(0, limit, true), limit);
        // Small observation never lowers constrained unknown-size below limit.
        sizing.record_actual(0, 1024);
        assert_eq!(sizing.estimate_bytes(0, limit, true), limit);
        // Large observation raises unknown-size above limit.
        sizing.record_actual(0, 24 * 1024 * 1024);
        assert_eq!(sizing.estimate_bytes(0, limit, true), 24 * 1024 * 1024);

        // Ample unknown-size starts at limit / 5 (51.2 MiB for 256 MiB -> 4 * 51.2 <= 224 MiB).
        let ample_sizing = AdaptiveZoneMapSizing::new();
        let ample_limit = DEFAULT_AMPLE_ZONEMAP_DECODE_BUDGET_BYTES;
        assert_eq!(
            ample_sizing.estimate_bytes(0, ample_limit, false),
            ample_limit / 5
        );
        ample_sizing.record_actual(0, 1024);
        assert_eq!(
            ample_sizing.estimate_bytes(0, ample_limit, false),
            ample_limit / 5
        );

        // Known-size starts at 8x and increases monotonically on two-step compression jumps.
        let known = AdaptiveZoneMapSizing::new();
        assert_eq!(known.estimate_bytes(100_000, limit, true), 800_000);
        // Low expansion (2x) does not reduce below 8x.
        known.record_actual(100_000, 200_000);
        assert_eq!(known.estimate_bytes(100_000, limit, true), 800_000);
        // First jump to 16x.
        known.record_actual(100_000, 1_600_000);
        assert_eq!(known.estimate_bytes(100_000, limit, true), 1_600_000);
        // Second jump to 40x.
        known.record_actual(100_000, 4_000_000);
        assert_eq!(known.estimate_bytes(100_000, limit, true), 4_000_000);
    }

    async fn build_two_segment_int64_zonemap_dataset(dir: &TempStrDir) -> Dataset {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "x",
            DataType::Int64,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(arrow_array::Int64Array::from(vec![10, 20, 30, 40])) as ArrayRef],
        )
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = lance_index::scalar::ScalarIndexParams::for_builtin(
            lance_index::scalar::BuiltinIndexType::ZoneMap,
        );
        let mut segs = Vec::new();
        for frag in 0..2u32 {
            segs.push(
                ds.create_index_builder(&["x"], lance_index::IndexType::Scalar, &params)
                    .name("x_zonemap".to_string())
                    .fragments(vec![frag])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        ds.commit_existing_index_segments("x_zonemap", "x", segs)
            .await
            .unwrap();
        ds
    }

    /// Verify end-to-end `Dataset::statistics().column_value_range` rejects a
    /// real persisted V0 (`index_version = 0`, 7-column) ZoneMap segment whose
    /// `min` column holds `-NaN` with `nan_count == 0`, even when paired with a
    /// finite sibling segment.
    #[tokio::test]
    async fn test_column_value_range_v0_on_disk_negative_nan_min() {
        let dir = TempStrDir::default();
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "f",
            DataType::Float64,
            true,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(arrow_array::Float64Array::from(vec![
                Some(1.0),
                Some(2.0),
                Some(3.0),
                Some(4.0),
            ])) as ArrayRef],
        )
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = lance_index::scalar::ScalarIndexParams::for_builtin(
            lance_index::scalar::BuiltinIndexType::ZoneMap,
        );
        let mut seg0 = ds
            .create_index_builder(&["f"], lance_index::IndexType::Scalar, &params)
            .name("f_zonemap".to_string())
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        let seg1 = ds
            .create_index_builder(&["f"], lance_index::IndexType::Scalar, &params)
            .name("f_zonemap".to_string())
            .fragments(vec![1])
            .execute_uncommitted()
            .await
            .unwrap();

        // Overwrite segment 0 with a real 7-column V0 zonemap.lance holding -NaN
        // in `min` with `nan_count = 0` and mark `index_version = 0`.
        let v0_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("min", DataType::Float64, true),
            ArrowField::new("max", DataType::Float64, true),
            ArrowField::new("null_count", DataType::UInt32, false),
            ArrowField::new("nan_count", DataType::UInt32, false),
            ArrowField::new("fragment_id", DataType::UInt64, false),
            ArrowField::new("zone_start", DataType::UInt64, false),
            ArrowField::new("zone_length", DataType::UInt64, false),
        ]));
        let v0_batch = RecordBatch::try_new(
            v0_schema.clone(),
            vec![
                Arc::new(arrow_array::Float64Array::from(vec![Some(-f64::NAN)])) as ArrayRef,
                Arc::new(arrow_array::Float64Array::from(vec![Some(2.0)])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![0u32])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![0u32])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![0u64])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![0u64])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![2u64])) as ArrayRef,
            ],
        )
        .unwrap();
        let mut file_schema = v0_schema.as_ref().clone();
        file_schema
            .metadata
            .insert("rows_per_zone".to_string(), "2".to_string());
        let store = lance_index::scalar::lance_format::LanceIndexStore::new(
            ds.storage(None).await.unwrap(),
            ds.indices_dir().join(seg0.uuid.to_string()),
            Arc::new(LanceCache::no_cache()),
        );
        let mut writer = lance_index::scalar::IndexStore::new_index_file(
            &store,
            ZONEMAP_INDEX_FILENAME,
            Arc::new(file_schema),
        )
        .await
        .unwrap();
        writer.write_record_batch(v0_batch).await.unwrap();
        writer.finish().await.unwrap();

        seg0.index_version = 0;
        seg0.files = None;
        ds.commit_existing_index_segments("f_zonemap", "f", vec![seg0, seg1])
            .await
            .unwrap();

        let cold = crate::dataset::builder::DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(crate::session::Session::new(
                0,
                0,
                Default::default(),
            )))
            .load()
            .await
            .unwrap();
        assert_eq!(
            cold.statistics().column_value_range("f").await.unwrap(),
            None
        );
    }

    /// `column_value_range`: NaN-poisoned segment 0 followed by a missing
    /// `zonemap.lance` on segment 1 must return the segment 1 `NotFound` error,
    /// never masking it with `Ok(None)`.
    #[tokio::test]
    async fn test_column_value_range_nan_poison_does_not_mask_later_open_error() {
        let dir = TempStrDir::default();
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "f",
            DataType::Float64,
            true,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(arrow_array::Float64Array::from(vec![
                Some(f64::NAN),
                Some(1.0),
                Some(2.0),
                Some(3.0),
            ])) as ArrayRef],
        )
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = lance_index::scalar::ScalarIndexParams::for_builtin(
            lance_index::scalar::BuiltinIndexType::ZoneMap,
        );
        let seg0 = ds
            .create_index_builder(&["f"], lance_index::IndexType::Scalar, &params)
            .name("f_zonemap".to_string())
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        let seg1 = ds
            .create_index_builder(&["f"], lance_index::IndexType::Scalar, &params)
            .name("f_zonemap".to_string())
            .fragments(vec![1])
            .execute_uncommitted()
            .await
            .unwrap();
        let seg1_path = ds
            .indices_dir()
            .join(seg1.uuid.to_string())
            .join(ZONEMAP_INDEX_FILENAME);
        ds.commit_existing_index_segments("f_zonemap", "f", vec![seg0, seg1])
            .await
            .unwrap();

        // Delete segment 1's index file so open fails on segment 1.
        ds.storage(None)
            .await
            .unwrap()
            .delete(&seg1_path)
            .await
            .unwrap();

        let cold = crate::dataset::builder::DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(crate::session::Session::new(
                0,
                0,
                Default::default(),
            )))
            .load()
            .await
            .unwrap();
        let err = cold.statistics().column_value_range("f").await.unwrap_err();
        assert!(err.is_not_found(), "expected NotFound, got {err}");
        assert!(
            err.to_string().contains(seg1_path.as_ref()),
            "expected segment 1 path in error, got {err}"
        );
    }

    /// `try_fold_zonemap_segments` outer-open vs inner-projection precedence:
    /// 1) Projection failure on segment 0 + missing file on segment 1 -> segment 1
    ///    open `NotFound` error wins.
    /// 2) Downcast error vs batch-conversion error in both manifest orders ->
    ///    earlier segment's projection error wins deterministically.
    #[tokio::test]
    async fn test_zone_statistics_error_precedence() {
        let dir = TempStrDir::default();
        let ds = build_two_segment_int64_zonemap_dataset(&dir).await;
        let indices = ds.load_indices_by_name("x_zonemap").await.unwrap();
        assert_eq!(indices.len(), 2);
        let seg_refs: Vec<&IndexMetadata> = indices.iter().collect();

        // (a) Both segments open cleanly: verify earlier projection error wins
        //     in both (downcast -> batch) and (batch -> downcast) orders.
        for (seg0_msg, seg1_msg) in [
            ("segment 0 is not a ZoneMapIndex", "segment 1 batch failure"),
            ("segment 0 batch failure", "segment 1 is not a ZoneMapIndex"),
        ] {
            let first_uuid = seg_refs[0].uuid;
            let first_err = try_fold_zonemap_segments(
                &ds,
                &seg_refs,
                |_| Ok("x".to_string()),
                None::<Error>,
                |idx, _opened| {
                    if idx.uuid == first_uuid {
                        Err::<(), Error>(Error::invalid_input(seg0_msg))
                    } else {
                        Err::<(), Error>(Error::invalid_input(seg1_msg))
                    }
                },
                |mut first_proj_err, projected| {
                    if first_proj_err.is_none()
                        && let Err(e) = projected
                    {
                        first_proj_err = Some(e);
                    }
                    Ok(first_proj_err)
                },
            )
            .await
            .unwrap()
            .unwrap();
            assert!(
                first_err.to_string().contains(seg0_msg),
                "expected '{seg0_msg}', got: {first_err}"
            );
        }

        // (b) Delete segment 1's file: segment 0 projection failure must NOT mask
        //     segment 1's storage NotFound open error.
        let seg1_path = ds
            .indices_dir()
            .join(seg_refs[1].uuid.to_string())
            .join(ZONEMAP_INDEX_FILENAME);
        ds.storage(None)
            .await
            .unwrap()
            .delete(&seg1_path)
            .await
            .unwrap();
        let cold = crate::dataset::builder::DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(crate::session::Session::new(
                0,
                0,
                Default::default(),
            )))
            .load()
            .await
            .unwrap();
        let cold_indices = cold.load_indices_by_name("x_zonemap").await.unwrap();
        let cold_refs: Vec<&IndexMetadata> = cold_indices.iter().collect();
        let open_err = try_fold_zonemap_segments(
            &cold,
            &cold_refs,
            |_| Ok("x".to_string()),
            None::<Error>,
            |_idx, _opened| Err::<(), Error>(Error::invalid_input("projected error on seg 0")),
            |mut first_proj_err, projected| {
                if first_proj_err.is_none()
                    && let Err(e) = projected
                {
                    first_proj_err = Some(e);
                }
                Ok(first_proj_err)
            },
        )
        .await
        .unwrap_err();
        assert!(open_err.is_not_found(), "expected NotFound, got {open_err}");
        assert!(
            open_err.to_string().contains(seg1_path.as_ref()),
            "expected segment 1 path, got {open_err}"
        );
    }

    /// Concurrent calls over the same segments, each through its own store, must
    /// all finish when only one segment fits the limit at a time. With a cache
    /// they also wait for each other's loads.
    #[rstest::rstest]
    #[case::cached(crate::session::Session::default())]
    #[case::uncached(crate::session::Session::new(0, 0, Default::default()))]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_shared_limiter_concurrent_request_stores(
        #[case] session: crate::session::Session,
    ) {
        use std::time::Duration;

        const CALLS: usize = 16;
        const ROWS: usize = 4096;
        let dir = TempStrDir::default();
        build_two_segment_int64_zonemap_dataset_with_counts(&dir, ROWS, ROWS).await;
        let ds = crate::dataset::builder::DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(session))
            .load()
            .await
            .unwrap();
        let segs = ds.load_indices_by_name("x_zonemap").await.unwrap();
        let estimate = AdaptiveZoneMapSizing::new().estimate_bytes(
            zonemap_file_size_bytes(&segs[0]),
            u64::MAX,
            true,
        );
        let limiter = Arc::new(ZoneMapStatsLimiter::for_limits(Some(estimate), None));
        let start = Arc::new(tokio::sync::Barrier::new(CALLS));

        let calls = (0..CALLS).map(|_| {
            let store = Arc::new(lance_io::utils::tracking_store::IOTracker::default());
            let ds = ds.with_backend_wrappers([store as Arc<dyn BackendWrapper>]);
            let (segs, limiter, start) = (segs.clone(), limiter.clone(), start.clone());
            tokio::spawn(async move {
                start.wait().await;
                try_fold_zonemap_segments_with_limiter(
                    &ds,
                    &segs.iter().collect::<Vec<_>>(),
                    |_| Ok("x".to_string()),
                    limiter,
                    0usize,
                    |_, opened| {
                        let index = opened.as_any().downcast_ref::<ZoneMapIndex>().unwrap();
                        Ok(index.zones_as_batch()?.num_rows())
                    },
                    |rows, projected| Ok(rows + projected?),
                )
                .await
            })
        });
        let rows = tokio::time::timeout(
            Duration::from_secs(30),
            futures::future::try_join_all(calls),
        )
        .await
        .expect("concurrent calls must not deadlock")
        .unwrap();
        for rows in rows {
            assert_eq!(rows.unwrap(), 2 * ROWS);
        }
        assert!(limiter.budget.stats().waited > Duration::ZERO);
        assert_eq!(limiter.budget.reserved_bytes(), 0);
    }

    #[derive(Clone, Copy, Debug)]
    enum SharedLimiterExclusionCase {
        UnknownFilesNone,
        UnknownSizeZero,
        KnownOversizedWithin8x,
        KnownBetween78AndLimit,
        MixedBetween78AndLimitThenMedium,
        AmpleOverlapPositiveControl,
    }

    async fn build_two_segment_int64_zonemap_dataset_with_counts(
        dir: &TempStrDir,
        seg0_rows: usize,
        seg1_rows: usize,
    ) -> Dataset {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
        let make_batch = |count: usize, seed: u64| {
            let vals: Vec<i64> = (0..count)
                .map(|i| {
                    (i as u64)
                        .wrapping_add(seed)
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407) as i64
                })
                .collect();
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::Int64Array::from(vals)) as ArrayRef],
            )
            .unwrap()
        };
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(make_batch(seg0_rows, 1))], schema.clone()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        ds.append(
            RecordBatchIterator::new([Ok(make_batch(seg1_rows, 100_000))], schema),
            None,
        )
        .await
        .unwrap();
        assert_eq!(ds.fragments().len(), 2);

        let params = lance_index::scalar::ScalarIndexParams::for_builtin(
            lance_index::scalar::BuiltinIndexType::ZoneMap,
        )
        .with_params(&serde_json::json!({"rows_per_zone": 1}));
        let seg0 = ds
            .create_index_builder(&["x"], lance_index::IndexType::Scalar, &params)
            .name("x_zonemap".to_string())
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        let seg1 = ds
            .create_index_builder(&["x"], lance_index::IndexType::Scalar, &params)
            .name("x_zonemap".to_string())
            .fragments(vec![1])
            .execute_uncommitted()
            .await
            .unwrap();
        ds.commit_existing_index_segments("x_zonemap", "x", vec![seg0, seg1])
            .await
            .unwrap();
        ds
    }

    /// Directly verifies cross-call admitted-open exclusion on a shared
    /// `ZoneMapStatsLimiter` using independently `tokio::spawn`ed tasks on a
    /// multi-thread runtime (with an uncached `Session::new(0, 0, ...)` so cold
    /// decode admission runs on every open, and real on-disk `zonemap.lance`
    /// file sizes):
    /// - unknown-size `files: None`
    /// - unknown-size `size_bytes == 0`
    /// - known-size oversized (`est_bytes > limit`, `<= 8x` expansion)
    /// - known-size non-overdraft `(7/8 * limit, limit]` interval (strict
    ///   handle-lifetime exclusion preserved through `drop(opened)` even when
    ///   `actual_bytes < reserved_bytes`)
    /// - mixed `(7/8 * limit, limit]` seg0 + medium seg1 (seg0 stays exclusive
    ///   while seg1 still fits concurrently under the budget)
    /// - positive control under ample budget proving both spawned calls genuinely
    ///   overlap in `project` (`peak_admitted >= 2`) when admission permits it.
    #[rstest::rstest]
    #[case::unknown_files_none(SharedLimiterExclusionCase::UnknownFilesNone)]
    #[case::unknown_size_zero(SharedLimiterExclusionCase::UnknownSizeZero)]
    #[case::known_oversized_within_8x(SharedLimiterExclusionCase::KnownOversizedWithin8x)]
    #[case::known_between_7_8_and_limit(SharedLimiterExclusionCase::KnownBetween78AndLimit)]
    #[case::mixed_between_7_8_and_limit_then_medium(
        SharedLimiterExclusionCase::MixedBetween78AndLimitThenMedium
    )]
    #[case::ample_overlap_positive_control(SharedLimiterExclusionCase::AmpleOverlapPositiveControl)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_shared_limiter_cross_call_admitted_open_exclusion(
        #[case] case: SharedLimiterExclusionCase,
    ) {
        use std::sync::{Condvar, Mutex, atomic::AtomicUsize};
        use std::time::Duration;

        let (seg0_rows, seg1_rows, expect_seg0_exclusive, expect_all_serialized, expect_overlap) =
            match case {
                SharedLimiterExclusionCase::UnknownFilesNone
                | SharedLimiterExclusionCase::UnknownSizeZero => (16, 16, true, true, false),
                SharedLimiterExclusionCase::KnownOversizedWithin8x
                | SharedLimiterExclusionCase::KnownBetween78AndLimit => {
                    (4096, 4096, true, true, false)
                }
                SharedLimiterExclusionCase::MixedBetween78AndLimitThenMedium => {
                    (4096, 2, true, false, false)
                }
                SharedLimiterExclusionCase::AmpleOverlapPositiveControl => {
                    (16, 16, false, false, true)
                }
            };

        let dir = TempStrDir::default();
        let built =
            build_two_segment_int64_zonemap_dataset_with_counts(&dir, seg0_rows, seg1_rows).await;
        let version = built.version_id();
        drop(built);

        // Reload with an uncached Session so every open is a genuine cold decode
        // gated by `ZoneMapStatsLimiter`.
        let session = Arc::new(crate::session::Session::new(0, 0, Default::default()));
        let ds = crate::dataset::builder::DatasetBuilder::from_uri(dir.as_str())
            .with_version(version)
            .with_session(session)
            .load()
            .await
            .unwrap();

        let mut segs = ds.load_indices_by_name("x_zonemap").await.unwrap();
        assert_eq!(segs.len(), 2);
        let sizing_probe = AdaptiveZoneMapSizing::new();
        let seg0_real_bytes = zonemap_file_size_bytes(&segs[0]);
        let seg1_real_bytes = zonemap_file_size_bytes(&segs[1]);
        assert!(seg0_real_bytes > 0 && seg1_real_bytes > 0);
        let seg0_est = sizing_probe.estimate_bytes(seg0_real_bytes, u64::MAX, true);
        let seg1_est = sizing_probe.estimate_bytes(seg1_real_bytes, u64::MAX, true);

        let limit_bytes = match case {
            SharedLimiterExclusionCase::UnknownFilesNone => {
                for seg in &mut segs {
                    seg.files = None;
                }
                2 * 1024 * 1024
            }
            SharedLimiterExclusionCase::UnknownSizeZero => {
                for seg in &mut segs {
                    seg.files = Some(vec![lance_table::format::IndexFile {
                        path: ZONEMAP_INDEX_FILENAME.to_string(),
                        size_bytes: 0,
                        file_metadata_size_bytes: None,
                    }]);
                }
                2 * 1024 * 1024
            }
            SharedLimiterExclusionCase::KnownOversizedWithin8x => {
                let min_est = seg0_est.min(seg1_est);
                assert!(
                    min_est > MIN_ZONEMAP_ESTIMATE_BYTES,
                    "expected real seg file estimate > 64 KiB, got {min_est}"
                );
                let lim = (min_est * 3) / 4;
                assert!(seg0_est > lim && seg1_est > lim);
                lim
            }
            SharedLimiterExclusionCase::KnownBetween78AndLimit => {
                let min_est = seg0_est.min(seg1_est);
                let max_est = seg0_est.max(seg1_est);
                let lim = (max_est * 16) / 15;
                assert!(
                    min_est > (lim * 7) / 8 && max_est <= lim,
                    "expected both estimates in (7/8*lim, lim]: min={min_est}, max={max_est}, lim={lim}"
                );
                lim
            }
            SharedLimiterExclusionCase::MixedBetween78AndLimitThenMedium => {
                let lim = (seg0_est * 16) / 15;
                assert!(
                    seg0_est > (lim * 7) / 8 && seg0_est <= lim,
                    "expected seg0_est={seg0_est} in (7/8*lim, lim] (lim={lim})"
                );
                assert!(
                    seg1_est * 2 <= lim,
                    "expected two medium seg1 opens (2*{seg1_est}) to fit within lim={lim}"
                );
                lim
            }
            SharedLimiterExclusionCase::AmpleOverlapPositiveControl => 16 * 1024 * 1024,
        };

        let limiter = Arc::new(ZoneMapStatsLimiter::for_limits(Some(limit_bytes), None));
        let start_barrier = Arc::new(tokio::sync::Barrier::new(2));
        let overlap_gate = Arc::new((Mutex::new(0usize), Condvar::new()));
        let peak_admitted = Arc::new(AtomicUsize::new(0));
        let seg0_active = Arc::new(AtomicUsize::new(0));
        let peak_during_seg0 = Arc::new(AtomicUsize::new(0));
        let max_seg0_actual_bytes = Arc::new(AtomicU64::new(0));

        let seg0_uuid = segs[0].uuid;
        let spawn_call = |ds: Dataset,
                          segs: Vec<IndexMetadata>,
                          limiter: Arc<ZoneMapStatsLimiter>,
                          start_barrier: Arc<tokio::sync::Barrier>,
                          overlap_gate: Arc<(Mutex<usize>, Condvar)>,
                          peak_admitted: Arc<AtomicUsize>,
                          seg0_active: Arc<AtomicUsize>,
                          peak_during_seg0: Arc<AtomicUsize>,
                          max_seg0_actual_bytes: Arc<AtomicU64>| {
            tokio::spawn(async move {
                start_barrier.wait().await;
                let refs: Vec<&IndexMetadata> = segs.iter().collect();
                try_fold_zonemap_segments_with_limiter(
                    &ds,
                    &refs,
                    |_| Ok("x".to_string()),
                    limiter,
                    0usize,
                    |idx, opened| {
                        let is_seg0 = idx.uuid == seg0_uuid;
                        if is_seg0 {
                            seg0_active.fetch_add(1, Ordering::SeqCst);
                        }
                        let (lock, cvar) = &*overlap_gate;
                        let mut guard = lock.lock().unwrap();
                        *guard += 1;
                        let cur = *guard;
                        peak_admitted.fetch_max(cur, Ordering::SeqCst);
                        if is_seg0 || seg0_active.load(Ordering::SeqCst) > 0 {
                            peak_during_seg0.fetch_max(cur, Ordering::SeqCst);
                        }
                        cvar.notify_all();
                        // Hold `opened` (and the admission reservation) on this worker
                        // thread while the other independently spawned task runs on a
                        // separate worker thread. Wakes immediately if overlap occurs,
                        // or after 50ms when serialized by the limiter. The other
                        // task may be queued on this worker, waiting for this load,
                        // so hand the queue over while blocking.
                        let (mut guard, _) = tokio::task::block_in_place(|| {
                            cvar.wait_timeout_while(guard, Duration::from_millis(50), |c| *c < 2)
                        })
                        .unwrap();
                        let cur_after = *guard;
                        peak_admitted.fetch_max(cur_after, Ordering::SeqCst);
                        if is_seg0 || seg0_active.load(Ordering::SeqCst) > 0 {
                            peak_during_seg0.fetch_max(cur_after, Ordering::SeqCst);
                        }
                        let actual = opened.deep_size_of() as u64;
                        if is_seg0 {
                            max_seg0_actual_bytes.fetch_max(actual, Ordering::SeqCst);
                        }
                        *guard -= 1;
                        drop(guard);
                        if is_seg0 {
                            seg0_active.fetch_sub(1, Ordering::SeqCst);
                        }
                        Ok(1usize)
                    },
                    |acc, projected| Ok(acc + projected?),
                )
                .await
                .unwrap()
            })
        };

        let h1 = spawn_call(
            ds.clone(),
            segs.clone(),
            Arc::clone(&limiter),
            Arc::clone(&start_barrier),
            Arc::clone(&overlap_gate),
            Arc::clone(&peak_admitted),
            Arc::clone(&seg0_active),
            Arc::clone(&peak_during_seg0),
            Arc::clone(&max_seg0_actual_bytes),
        );
        let h2 = spawn_call(
            ds,
            segs,
            Arc::clone(&limiter),
            Arc::clone(&start_barrier),
            Arc::clone(&overlap_gate),
            Arc::clone(&peak_admitted),
            Arc::clone(&seg0_active),
            Arc::clone(&peak_during_seg0),
            Arc::clone(&max_seg0_actual_bytes),
        );
        let c1 = h1.await.unwrap();
        let c2 = h2.await.unwrap();
        assert_eq!(c1, 2);
        assert_eq!(c2, 2);
        let stats = limiter.budget.stats();
        if matches!(
            case,
            SharedLimiterExclusionCase::KnownBetween78AndLimit
                | SharedLimiterExclusionCase::MixedBetween78AndLimitThenMedium
        ) {
            let actual = max_seg0_actual_bytes.load(Ordering::SeqCst);
            assert!(
                actual < seg0_est,
                "expected actual_bytes ({actual}) < reserved estimate ({seg0_est}) so test exercises non-shrinking reservation"
            );
        }
        if expect_seg0_exclusive {
            assert!(
                stats.waited > Duration::ZERO,
                "expected real cross-call limiter contention (waited > 0), got {:?}",
                stats.waited
            );
            assert_eq!(
                peak_during_seg0.load(Ordering::SeqCst),
                1,
                "expected strict handle-lifetime exclusion while seg0 is admitted (peak_during_seg0 == 1)"
            );
        }
        if expect_all_serialized {
            assert_eq!(
                peak_admitted.load(Ordering::SeqCst),
                1,
                "expected strict cross-call admitted open exclusion (peak == 1)"
            );
        }
        if expect_overlap {
            assert!(
                peak_admitted.load(Ordering::SeqCst) >= 2,
                "positive control: expected concurrent spawned projections to overlap (peak >= 2), got {}",
                peak_admitted.load(Ordering::SeqCst)
            );
        }
        assert_eq!(limiter.budget.reserved_bytes(), 0);
        assert!(stats.peak_reserved_bytes > 0);
    }

    /// Cancelling a statistics call while waiting on the shared limiter must
    /// advance tickets and release all reservations cleanly so subsequent calls
    /// make progress immediately and `reserved_bytes()` returns to 0.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_shared_limiter_cancellation_cleanup() {
        use std::time::Duration;

        let dir = TempStrDir::default();
        let built = build_two_segment_int64_zonemap_dataset(&dir).await;
        let version = built.version_id();
        drop(built);

        let session = Arc::new(crate::session::Session::new(0, 0, Default::default()));
        let ds = crate::dataset::builder::DatasetBuilder::from_uri(dir.as_str())
            .with_version(version)
            .with_session(session)
            .load()
            .await
            .unwrap();
        let segs = ds.load_indices_by_name("x_zonemap").await.unwrap();
        let limiter = Arc::new(ZoneMapStatsLimiter::for_limits(Some(1024 * 1024), None));

        // Hold the full budget via the shared reader so a statistics call blocks in admission.
        let blocker = limiter.reader.admission().reserve(1024 * 1024).await;

        let ds_cancel = ds.clone();
        let segs_cancel = segs.clone();
        let limiter_cancel = Arc::clone(&limiter);
        let handle = tokio::spawn(async move {
            let refs: Vec<&IndexMetadata> = segs_cancel.iter().collect();
            try_fold_zonemap_segments_with_limiter(
                &ds_cancel,
                &refs,
                |_| Ok("x".to_string()),
                limiter_cancel,
                0usize,
                |_idx, _opened| Ok(1usize),
                |acc, p| Ok(acc + p?),
            )
            .await
        });

        // Wait briefly until the spawned call is queued on the limiter, then abort it.
        tokio::time::sleep(Duration::from_millis(50)).await;
        handle.abort();
        let _ = handle.await;
        assert!(
            limiter.budget.stats().waited > Duration::ZERO,
            "expected cancelled call to have waited on the blocked limiter"
        );

        // Release blocker; the limiter must have 0 reserved bytes and immediately serve a new call.
        drop(blocker);
        assert_eq!(limiter.budget.reserved_bytes(), 0);

        let refs: Vec<&IndexMetadata> = segs.iter().collect();
        let count = tokio::time::timeout(
            Duration::from_secs(5),
            try_fold_zonemap_segments_with_limiter(
                &ds,
                &refs,
                |_| Ok("x".to_string()),
                Arc::clone(&limiter),
                0usize,
                |_idx, _opened| Ok(1usize),
                |acc, p| Ok(acc + p?),
            ),
        )
        .await
        .expect("subsequent call must not hang after cancellation")
        .unwrap();
        assert_eq!(count, 2);
        assert_eq!(limiter.budget.reserved_bytes(), 0);
    }
}
