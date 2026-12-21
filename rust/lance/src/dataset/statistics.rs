// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Module for statistics related to the dataset.

mod blob_objects;

use std::{
    collections::{BTreeMap, HashMap, HashSet, hash_map::Entry},
    future::Future,
    sync::Arc,
};

use arrow_array::{RecordBatch, UInt64Array};
use arrow_select::concat::concat_batches;
use datafusion::scalar::ScalarValue;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::{ScalarIndex, zonemap::ZoneMapIndex};
use lance_io::object_store::ObjectStore;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::utils::tracking_store::IoStats;
use lance_select::{RowAddrSelection, RowAddrTreeMap};
use lance_table::format::{Fragment, IndexMetadata};
use roaring::RoaringBitmap;

use super::index::IndexReadSchedulers;
use super::overlay::{collect_overlay_stale_frags, overlaid_fragments};
use super::rowids::load_row_id_sequence;
use super::transaction::Operation;
use super::{Dataset, fragment::FileFragment, versions};
use crate::index::{
    DatasetIndexExt,
    loading::{DatasetIndexInternalExt, load_all_indices},
    scalar::open_scalar_index_for_pruning,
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
        self.io_stats(ObjectStore::io_stats_snapshot)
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
        self.io_stats(ObjectStore::io_stats_incremental)
    }

    fn io_stats(&self, collect: fn(&ObjectStore) -> IoStats) -> IoStats {
        let primary = &self.table_state.object_store;
        let mut total = collect(primary);
        if self.manifest.base_paths.is_empty() {
            return total;
        }
        let storage = self.table_view().storage();
        let mut seen = HashSet::from([primary.io_tracker().counter_id()]);
        for &id in self.manifest.base_paths.keys() {
            if let Some(store) = storage.resolved_object_store(Some(id), &self.manifest.base_paths)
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
    pub id: u32,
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
        let mut field_stats: HashMap<u32, FieldStatistics> =
            HashMap::from_iter(field_ids.iter().map(|id| {
                (
                    *id as u32,
                    FieldStatistics {
                        id: *id as u32,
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
            .map(|id| field_stats.remove(&(id as u32)).unwrap())
            .collect();
        Ok(DataStatistics {
            fields: field_stats,
        })
    }
}

pub(super) async fn collect_current_data_stats(
    dataset: &Arc<Dataset>,
    field_stats: &mut HashMap<u32, FieldStatistics>,
) -> Result<()> {
    let scan_scheduler = ScanScheduler::new(
        dataset.table_state.object_store.clone(),
        SchedulerConfig::max_bandwidth(dataset.table_state.object_store.as_ref()),
    );
    let schema = dataset.schema().clone();
    let fragments = dataset.fragments().as_ref().clone();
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
        .buffer_unordered(dataset.table_state.object_store.io_parallelism())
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
        if !dataset
            .table_state
            .fragment_bitmap
            .as_ref()
            .is_subset(&covered)
        {
            return Ok(None);
        }

        // Soundness: a data overlay committed after a segment was built can move a value
        // outside that segment's summaries without the ZoneMap ever seeing it, so the fold
        // would no longer bound the live values. There is no way to widen the range without
        // reading the overlay, so report "unknown" instead.
        let overlaid = overlaid_fragments(&dataset.manifest.fragments);
        if !overlaid.is_empty() {
            let mut stale = RoaringBitmap::new();
            for idx in &segments {
                collect_overlay_stale_frags(idx, &overlaid, &mut stale, dataset.schema())?;
            }
            if !stale.is_disjoint(dataset.table_state.fragment_bitmap.as_ref()) {
                return Ok(None);
            }
        }

        // Keep the opened indices alive so the `ZoneMapIndex` refs we fold over
        // stay borrowed.
        let opened = open_zonemap_segments(dataset, &segments, |_| Ok(field_path.clone())).await?;
        let Some(zonemaps) = opened
            .iter()
            .map(|index| index.as_any().downcast_ref::<ZoneMapIndex>())
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        Ok(ZoneMapIndex::value_range_over(zonemaps))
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

        let opened = open_zonemap_segments(dataset, &segments, |idx| {
            let Some(field_id) = idx.keyed_field() else {
                return Err(Error::invalid_input(format!(
                    "zone_statistics: index '{index_name}' segment {} has no keyed field",
                    idx.uuid
                )));
            };
            dataset.schema().field_path(field_id)
        })
        .await?;

        let mut batches = Vec::with_capacity(segments.len());
        let mut rows_per_zone = Vec::with_capacity(segments.len());
        for (idx, index) in segments.iter().zip(&opened) {
            let Some(zonemap) = index.as_any().downcast_ref::<ZoneMapIndex>() else {
                return Err(Error::invalid_input(format!(
                    "zone_statistics: index '{index_name}' segment {} is not a ZoneMapIndex",
                    idx.uuid
                )));
            };
            rows_per_zone.push(zonemap.rows_per_zone());
            batches.push(zonemap.zones_as_batch()?);
        }

        if batches.len() == 1 {
            return Ok(batches.remove(0));
        }
        let mut schema = batches[0].schema().as_ref().clone();
        if rows_per_zone.windows(2).any(|pair| pair[0] != pair[1]) {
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
    /// positions. After compaction and version cleanup, stable row ids are
    /// recovered from remaining rewrite metadata when the training snapshot is
    /// gone. If those exact positions cannot be reconstructed, the call returns
    /// an error instead of a partial list.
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
        let mut values = Vec::new();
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
            if stable_row_ids {
                let Some(segment_nulls) = zonemap.persisted_null_rows().await? else {
                    return Ok(None);
                };
                let aliased = apply_local_fragment_aliases(
                    segment_nulls.as_ref(),
                    &idx.local_fragment_aliases,
                );
                let segment_ids = stable_row_ids_for_segment(
                    dataset,
                    zonemap,
                    idx.dataset_version,
                    &aliased,
                    &mut lineage_snapshots,
                    &mut remaining_fragments,
                )
                .await?;
                values.extend(segment_ids);
            } else {
                let Some(segment_nulls) = zonemap.remapped_null_rows().await? else {
                    return Ok(None);
                };
                values.extend(expand_null_row_addrs(dataset, &segment_nulls)?);
            }
        }

        values.sort_unstable();
        values.dedup();
        Ok(Some(UInt64Array::from(values)))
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

fn segment_fragments_present(dataset: &Dataset, null_addrs: &RowAddrTreeMap) -> bool {
    null_addrs
        .iter()
        .all(|(fragment_id, _)| dataset.get_fragment(*fragment_id as usize).is_some())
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
    aliased_nulls: &RowAddrTreeMap,
    lineage_snapshots: &mut HashMap<u64, Dataset>,
    remaining_fragments: &mut Option<HashMap<u32, Fragment>>,
) -> Result<Vec<u64>> {
    // Live fragments still hold the stored addresses, including after cleanup
    // removes the training snapshot. Resolve IDs from the current snapshot and
    // skip retained-history reconstruction.
    if segment_fragments_present(dataset, aliased_nulls) {
        let addresses = expand_null_row_addrs(dataset, aliased_nulls)?;
        return row_addrs_to_stable_row_ids(dataset, &addresses).await;
    }

    // Persisted IDs come from the segment's own lineage: stored addresses,
    // after alias translation, belong to the fragments that existed when the
    // segment was trained or last updated. Compaction removes those fragments
    // from the current snapshot, so looking them up on the live dataset would
    // either miss the fragment or read IDs from an unrelated replacement.
    if let Ok(lineage) = lineage_snapshot(dataset, dataset_version, lineage_snapshots).await
        && segment_fragments_present(lineage, aliased_nulls)
    {
        let addresses = expand_null_row_addrs(lineage, aliased_nulls)?;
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
    let stored_count = count_null_row_addrs(aliased_nulls);
    let Some(remapped) = zonemap.remapped_null_rows().await? else {
        return Err(Error::invalid_input(
            "zone_null_rows: persisted null bitmap disappeared while resolving stable row ids",
        ));
    };
    if stored_count.is_some()
        && count_null_row_addrs(&remapped) == stored_count
        && segment_fragments_present(dataset, &remapped)
    {
        let addresses = expand_null_row_addrs(dataset, &remapped)?;
        return row_addrs_to_stable_row_ids(dataset, &addresses).await;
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

async fn remaining_fragments_for_row_ids<'a>(
    dataset: &Dataset,
    cache: &'a mut Option<HashMap<u32, Fragment>>,
) -> Result<&'a HashMap<u32, Fragment>> {
    if cache.is_none() {
        let mut fragments = HashMap::new();
        for fragment in dataset.fragments().iter() {
            fragments.insert(fragment.id as u32, fragment.clone());
        }
        for version in dataset.versions().await? {
            let Some(transaction) = dataset.read_transaction_by_version(version.version).await?
            else {
                continue;
            };
            let Operation::Rewrite { groups, .. } = transaction.operation else {
                continue;
            };
            for group in groups {
                for fragment in group.old_fragments {
                    fragments.entry(fragment.id as u32).or_insert(fragment);
                }
            }
        }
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
) -> Result<Option<Vec<u64>>> {
    let fragments = remaining_fragments_for_row_ids(dataset, remaining_fragments).await?;
    if !fragment_map_covers_nulls(fragments, aliased_nulls) {
        return Ok(None);
    }
    let mut sequences = HashMap::new();
    let mut row_ids = Vec::new();
    for (fragment_id, selection) in aliased_nulls.iter() {
        let fragment = fragments.get(fragment_id).ok_or_else(|| {
            Error::invalid_input(format!(
                "zone_null_rows: fragment {fragment_id} is missing from remaining dataset metadata"
            ))
        })?;
        if !sequences.contains_key(fragment_id) {
            match load_row_id_sequence(dataset, fragment).await {
                Ok(sequence) => {
                    sequences.insert(*fragment_id, sequence);
                }
                Err(_) => return Ok(None),
            }
        }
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
                    row_ids.push(row_id);
                }
            }
            RowAddrSelection::Partial(offsets) => {
                row_ids.reserve(offsets.len() as usize);
                for offset in offsets {
                    let Some(row_id) = sequence.get(offset as usize) else {
                        return Ok(None);
                    };
                    row_ids.push(row_id);
                }
            }
        }
    }
    Ok(Some(row_ids))
}

fn expand_null_row_addrs(dataset: &Dataset, null_addrs: &RowAddrTreeMap) -> Result<Vec<u64>> {
    let mut values = Vec::new();
    for (fragment_id, selection) in null_addrs.iter() {
        match selection {
            RowAddrSelection::Full => {
                let physical_rows = dataset
                    .get_fragment(*fragment_id as usize)
                    .and_then(|fragment| fragment.metadata().physical_rows)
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

async fn row_addrs_to_stable_row_ids(dataset: &Dataset, row_addrs: &[u64]) -> Result<Vec<u64>> {
    let mut sequences = HashMap::new();
    let mut row_ids = Vec::with_capacity(row_addrs.len());
    for &row_addr in row_addrs {
        let address = RowAddress::from(row_addr);
        let fragment_id = address.fragment_id();
        let sequence = if let Some(sequence) = sequences.get(&fragment_id) {
            sequence
        } else {
            let fragment = dataset.get_fragment(fragment_id as usize).ok_or_else(|| {
                Error::invalid_input(format!(
                    "zone_null_rows: fragment {fragment_id} is missing from the dataset"
                ))
            })?;
            sequences.insert(
                fragment_id,
                load_row_id_sequence(dataset, fragment.metadata()).await?,
            );
            sequences.get(&fragment_id).expect("sequence just inserted")
        };
        let Some(row_id) = sequence.get(address.row_offset() as usize) else {
            return Err(Error::invalid_input(format!(
                "zone_null_rows: fragment {fragment_id} has no row id at offset {}",
                address.row_offset()
            )));
        };
        row_ids.push(row_id);
    }
    Ok(row_ids)
}

/// Compute the tightest `io_parallelism` across the distinct object stores
/// backing `segments`, resolving bases in manifest traversal order.
async fn zonemap_open_concurrency(dataset: &Dataset, segments: &[&IndexMetadata]) -> Result<usize> {
    if segments.len() <= 1 {
        return Ok(1);
    }
    let mut seen_bases = Vec::<Option<u32>>::new();
    let mut min_parallelism = usize::MAX;
    for idx in segments {
        if !seen_bases.contains(&idx.base_id) {
            seen_bases.push(idx.base_id);
            let store = dataset.object_store_for_index(idx).await?;
            min_parallelism = min_parallelism.min(store.io_parallelism().max(1));
        }
    }
    Ok(min_parallelism.min(segments.len()).max(1))
}

/// Open ZoneMap segments using a shared scheduler per resolved object store,
/// bounded by the tightest store `io_parallelism` and yielding in manifest order.
async fn open_zonemap_segments<F>(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    resolve_field_path: F,
) -> Result<Vec<Arc<dyn ScalarIndex>>>
where
    F: Fn(&IndexMetadata) -> Result<String> + Sync,
{
    match segments {
        [] => return Ok(Vec::new()),
        [idx] => {
            let field_path = resolve_field_path(idx)?;
            let opened = dataset
                .open_scalar_index(&field_path, &idx.uuid, &NoOpMetricsCollector)
                .await?;
            return Ok(vec![opened]);
        }
        _ => {}
    }

    // Reuse one manifest index listing across all segments so manifests without
    // an ETag do not re-read storage on every segment open.
    let stored = load_all_indices(dataset).await?;
    let stored = stored.as_slice();
    let concurrency = zonemap_open_concurrency(dataset, segments).await?;
    let schedulers = IndexReadSchedulers::default();
    let schedulers = &schedulers;
    let resolve_field_path = &resolve_field_path;

    stream::iter(0..segments.len())
        .map(|i| async move {
            let idx = segments[i];
            let field_path = resolve_field_path(idx)?;
            open_scalar_index_for_pruning(dataset, &field_path, idx, stored, Some(schedulers)).await
        })
        .buffered(concurrency)
        .try_collect()
        .await
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use arrow_array::{
        Array, ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, UInt64Array, record_batch,
    };
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_core::cache::LanceCache;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_encoding::decoder::DecoderPlugins;
    use lance_file::reader::{FileReader, FileReaderOptions};
    use lance_file::version::LanceFileVersion;
    use lance_table::format::DataFile;

    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::transaction::{Operation, Transaction};
    use crate::dataset::{WriteDestination, WriteParams};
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
            .map(|(field_id, column)| (*field_id, column.size_bytes))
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
        assert_eq!(stats.fields[0].id, 0);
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
        let before_id = field_bytes(&before, 0);
        let before_val = field_bytes(&before, 1);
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
            .write_overlay(&dataset.schema().project_by_ids(&[1], true))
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
            &[1],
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
        let after_id = field_bytes(&after, 0);
        let after_val = field_bytes(&after, 1);
        assert_eq!(after_id, before_id, "untouched id bytes must not change");
        assert_eq!(
            after_val - before_val,
            overlay_bytes,
            "val bytes must grow by exactly the overlay column's page-buffer bytes"
        );
        assert_eq!(after_val, raw_base[&1] + overlay_bytes);
    }

    fn field_bytes(stats: &DataStatistics, id: u32) -> u64 {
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
        }
        let _ = check;
    }
}
