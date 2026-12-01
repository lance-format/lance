// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A fragment opened for a filtered read.

use super::*;

/// A fragment opened for reading. A scan reads its planned ranges either all at
/// once or, under a read memory budget, a unit at a time.
pub(super) struct OpenedFragmentRead {
    pub(super) dataset: Arc<Dataset>,
    pub(super) reader: FragmentReader,
    /// The planned ranges, sorted.
    pub(super) ranges: Vec<Range<u64>>,
    pub(super) batch_size: u32,
    pub(super) batch_size_bytes: Option<u64>,
    pub(super) physical_filter: Option<Arc<dyn PhysicalExpr>>,
    pub(super) schemas: Arc<FragmentReadSchemas>,
    /// Physical offsets selected before coalescing reads across small holes;
    /// other rows in the ranges are dropped from each batch.
    pub(super) selected_offsets: Option<Arc<RoaringBitmap>>,
    /// Whether `_rowaddr` was read only to apply `selected_offsets`.
    pub(super) drop_row_addr: bool,
    pub(super) fragment_id: usize,
    pub(super) fragment_id_column: Option<FragmentIdColumn>,
    pub(super) materialization_context: Arc<BlobMaterializationContext>,
    pub(super) global_metrics: Arc<FilteredReadGlobalMetrics>,
    pub(super) fragment_counted: Arc<AtomicBool>,
    pub(super) range_tracker: Arc<Mutex<RangeMetricsTracker>>,
    /// Stop reading the fragment after this many rows.
    pub(super) soft_limit: Option<u64>,
    /// Rows read so far, across all units.
    pub(super) rows_read: Arc<AtomicUsize>,
}

impl OpenedFragmentRead {
    pub(super) fn reached_soft_limit(&self) -> bool {
        self.soft_limit
            .is_some_and(|limit| self.rows_read.load(Ordering::Relaxed) >= limit as usize)
    }

    pub(super) async fn plan_units(&self, unit_size: &UnitSize) -> Result<Vec<ReadUnit>> {
        read_budget::plan_units(&self.reader, &self.ranges, self.batch_size, unit_size).await
    }

    pub(super) async fn read_ranges(
        &self,
        ranges: Vec<Range<u64>>,
        unit_budget: Option<Arc<UnitBudget>>,
    ) -> Result<BoxStream<'static, Result<MaterializedReadBatchesFut>>> {
        let dataset = self.dataset.clone();
        let global_metrics = self.global_metrics.clone();
        let fragment_counted = self.fragment_counted.clone();
        let range_tracker = self.range_tracker.clone();
        let materialize_blob_v2_binary = self.schemas.materialize_blob_v2_binary;
        let output_read_schema = self.schemas.output_read_schema.clone();
        let materialization_context = self.materialization_context.clone();
        let physical_filter = self.physical_filter.clone();
        let output_schema = self.schemas.output_schema.clone();
        let batch_size_bytes = self.batch_size_bytes;
        let selected_offsets = self.selected_offsets.clone();
        let drop_row_addr = self.drop_row_addr;
        let fragment_id = self.fragment_id;
        let fragment_id_column = self.fragment_id_column.clone();
        let unit_budget_for_output = unit_budget.clone();
        let payload_reader = unit_budget.as_ref().map(|unit| unit.payload_reader());
        // A unit records its requests so its reservation covers what it loads.
        let unit_reader = unit_budget
            .as_ref()
            .map(|unit| self.reader.with_io_stats(unit.clone()));
        let fragment_stream = unit_reader
            .as_ref()
            .unwrap_or(&self.reader)
            .read_ranges(ranges.into(), self.batch_size)
            .await?
            .map(move |batch_fut: ReadBatchFut| {
                let global_metrics = global_metrics.clone();
                let fragment_counted = fragment_counted.clone();
                let range_tracker = range_tracker.clone();
                let decoded_budget = unit_budget.clone();
                let batch_fut = batch_fut
                    .inspect_ok(move |batch| {
                        if let Some(unit_budget) = &decoded_budget {
                            unit_budget.observe_decoded(batch);
                        }
                        let num_rows = batch.num_rows();
                        global_metrics.rows_scanned.add(num_rows);
                        if !fragment_counted.swap(true, Ordering::Relaxed) {
                            global_metrics.fragments_scanned.add(1);
                        }
                        // Note: this is an approximation. Batches may come in out-of-order,
                        // in which case this might be inaccurate.
                        if let Ok(mut range_tracker) = range_tracker.lock() {
                            let additional_ranges =
                                range_tracker.incremental_ranges_scanned(num_rows);
                            global_metrics.ranges_scanned.add(additional_ranges);
                        }
                    })
                    .boxed();
                let batch_fut = if let Some(selected) = selected_offsets.clone() {
                    batch_fut
                        .and_then(move |batch| async move {
                            let addresses = batch[ROW_ADDR].as_primitive::<UInt64Type>();
                            let mask = FilteredReadStream::vector_offset_mask(addresses, &selected);
                            let filtered =
                                arrow_select::filter::filter_record_batch(&batch, &mask)?;
                            if drop_row_addr {
                                Ok(filtered.drop_column(ROW_ADDR)?)
                            } else {
                                Ok(filtered)
                            }
                        })
                        .boxed()
                } else {
                    batch_fut
                };
                if materialize_blob_v2_binary {
                    let dataset = dataset.clone();
                    let output_read_schema = output_read_schema.clone();
                    let materialization_context = materialization_context.clone();
                    let admission = materialization_context
                        .admission(payload_reader.as_ref().map(BudgetReader::admission));
                    let unit_budget = unit_budget.clone();
                    batch_fut
                        .and_then(move |batch| async move {
                            // The descriptors are charged as output; the
                            // payloads are admitted before they are read.
                            let descriptors = unit_budget.map(|unit_budget| {
                                unit_budget.charge_output(batch.get_array_memory_size() as u64)
                            });
                            let materialized =
                                crate::dataset::blob::materialize_blob_v2_binary_batch_with_admission(
                                    &dataset,
                                    output_read_schema.as_ref(),
                                    batch,
                                    &materialization_context,
                                    admission,
                                )
                                .await?;
                            Ok(match descriptors {
                                Some(descriptors) => {
                                    materialized.with_reservation(Arc::new(descriptors))
                                }
                                None => materialized,
                            })
                        })
                        .boxed()
                } else {
                    batch_fut.map_ok(MaterializedBlobBatch::unreserved).boxed()
                }
            })
            .zip(futures::stream::repeat((
                physical_filter.clone(),
                output_schema.clone(),
            )))
            .map(|(batch_fut, args)| {
                FilteredReadStream::wrap_with_filter(batch_fut, args.0, args.1)
            })
            .map(move |batch_fut_result| {
                let batch_fut = batch_fut_result?;
                let unit_budget = unit_budget_for_output.clone();
                let fragment_id_column = fragment_id_column.clone();
                Ok(batch_fut
                    .and_then(move |mut batch| async move {
                        if let Some(column) = fragment_id_column {
                            let tagged = column.add_to_batch(batch.batch(), fragment_id)?;
                            batch = batch.with_batch(tagged);
                        }
                        // Blob batches were charged before materialization.
                        let batch = match unit_budget.filter(|_| !materialize_blob_v2_binary) {
                            Some(unit_budget) => {
                                let bytes = batch.batch().get_array_memory_size() as u64;
                                batch.with_reservation(Arc::new(unit_budget.charge_output(bytes)))
                            }
                            None => batch,
                        };
                        if let Some(budget) = batch_size_bytes {
                            batch.split_by_bytes((budget * 2) as usize)
                        } else {
                            Ok(vec![batch])
                        }
                    })
                    .boxed())
            });

        let result = if let Some(limit) = self.soft_limit {
            FilteredReadStream::apply_soft_limit(fragment_stream, limit, self.rows_read.clone())
                .boxed()
        } else {
            fragment_stream.boxed()
        };
        Ok(result)
    }
}
