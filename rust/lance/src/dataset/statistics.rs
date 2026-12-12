// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Module for statistics related to the dataset.

mod blob_objects;

use std::{
    collections::{HashMap, HashSet},
    future::Future,
    sync::Arc,
};

use arrow_array::RecordBatch;
use arrow_select::concat::concat_batches;
use datafusion::scalar::ScalarValue;
use futures::{StreamExt, TryStreamExt};
use lance_core::datatypes::FieldId;
use lance_core::{Error, Result};
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::zonemap::ZoneMapIndex;
use lance_io::object_store::ObjectStore;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::utils::tracking_store::IoStats;
use roaring::RoaringBitmap;

use super::overlay::{collect_overlay_stale_frags, overlaid_fragments};
use super::{Dataset, fragment::FileFragment, versions};
use crate::index::{DatasetIndexExt, loading::DatasetIndexInternalExt};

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
        let mut opened = Vec::with_capacity(segments.len());
        for idx in &segments {
            opened.push(
                dataset
                    .open_generic_index(&field_path, &idx.uuid, &NoOpMetricsCollector)
                    .await?,
            );
        }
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

        let mut batches = Vec::with_capacity(segments.len());
        let mut rows_per_zone = Vec::with_capacity(segments.len());
        for idx in &segments {
            let Some(field_id) = idx.keyed_field() else {
                return Err(Error::invalid_input(format!(
                    "zone_statistics: index '{index_name}' segment {} has no keyed field",
                    idx.uuid
                )));
            };
            let field_path = dataset.schema().field_path(field_id)?;
            let opened = dataset
                .open_generic_index(&field_path, &idx.uuid, &NoOpMetricsCollector)
                .await?;
            let Some(zonemap) = opened.as_any().downcast_ref::<ZoneMapIndex>() else {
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
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, record_batch};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_core::cache::LanceCache;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_encoding::decoder::DecoderPlugins;
    use lance_file::reader::{FileReader, FileReaderOptions};
    use lance_file::version::LanceFileVersion;
    use lance_table::format::DataFile;

    use crate::dataset::transaction::Operation;
    use crate::dataset::{WriteDestination, WriteParams};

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
}
