// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A fragment opened for a filtered read.

use super::*;

/// What every fragment of one read is opened with.
#[derive(Clone)]
pub(super) struct FragmentOpener {
    pub(super) dataset: Arc<Dataset>,
    pub(super) global_metrics: Arc<FilteredReadGlobalMetrics>,
    /// Stop reading each fragment after this many rows.
    pub(super) soft_limit: Option<u64>,
    pub(super) materialization_context: Arc<BlobMaterializationContext>,
}

impl FragmentOpener {
    #[instrument(name = "open_fragment", level = "debug", skip_all)]
    pub(super) async fn open(
        &self,
        mut fragment_read_task: ScopedFragmentRead,
    ) -> Result<Arc<OpenedFragmentRead>> {
        let batch_size_bytes = fragment_read_task
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let schemas = fragment_read_task.schemas.clone();
        let selected_offsets = fragment_read_task.selected_offsets.take();
        let drop_row_addr =
            !fragment_read_task.read_projection.with_row_addr && !schemas.has_blob_v2_binary;
        let mut frag_read_config = fragment_read_task.frag_read_config();
        if selected_offsets.is_some() {
            frag_read_config = frag_read_config.with_row_address(true);
        }
        let mut reader = fragment_read_task
            .fragment
            .open_with_open_cache(
                schemas.read_schema.as_ref(),
                frag_read_config,
                &schemas.open_cache,
                self.global_metrics.scoped_io_stats.clone(),
            )
            .await?;

        if fragment_read_task.with_deleted_rows {
            reader.with_make_deletions_null();
        }

        // The reader expects sorted ranges and it may be possible to get non-sorted ranges if
        // the row ids are not contiguous
        fragment_read_task.ranges.sort_by_key(|r| r.start);
        if !fragment_read_task.column_predicates.is_empty() {
            fragment_read_task.ranges = FilteredReadStream::prune_ranges_by_page_values(
                &reader,
                &fragment_read_task.column_predicates,
                fragment_read_task.ranges,
            )
            .await?;
        }
        if selected_offsets.is_none() {
            reader.observe_widths_for_full_read(&fragment_read_task.ranges);
        }

        Ok(Arc::new(OpenedFragmentRead {
            dataset: self.dataset.clone(),
            reader,
            range_tracker: Arc::new(Mutex::new(RangeMetricsTracker::new(
                fragment_read_task.ranges.clone(),
            ))),
            ranges: fragment_read_task.ranges,
            batch_size: fragment_read_task.batch_size,
            batch_size_bytes,
            physical_filter: fragment_read_task.physical_filter,
            schemas,
            selected_offsets,
            drop_row_addr,
            fragment_id: fragment_read_task.fragment.id(),
            fragment_id_column: fragment_read_task.fragment_id_column,
            materialization_context: self.materialization_context.clone(),
            global_metrics: self.global_metrics.clone(),
            // We are going to count the fragment as scanned on the first batch we
            // read. This might miss empty fragments, but we assume that wouldn't be
            // used in the scan anyways.
            fragment_counted: Arc::new(AtomicBool::new(false)),
            soft_limit: self.soft_limit,
            rows_read: Arc::new(AtomicUsize::new(0)),
        }))
    }

    /// Reads all of a fragment's planned ranges into a stream of batch tasks.
    #[instrument(name = "read_fragment", level = "debug", skip_all)]
    pub(super) async fn read(
        self,
        fragment_read_task: ScopedFragmentRead,
    ) -> Result<BoxStream<'static, Result<MaterializedReadBatchesFut>>> {
        self.open(fragment_read_task).await?.read_all(None).await
    }
}

/// A fragment opened for reading. A scan reads its planned ranges either all at
/// once or, under a read memory limit, a unit at a time.
pub(super) struct OpenedFragmentRead {
    dataset: Arc<Dataset>,
    reader: FragmentReader,
    /// The planned ranges, sorted.
    ranges: Vec<Range<u64>>,
    batch_size: u32,
    batch_size_bytes: Option<u64>,
    physical_filter: Option<Arc<dyn PhysicalExpr>>,
    schemas: Arc<FragmentReadSchemas>,
    /// Physical offsets selected before coalescing reads across small holes;
    /// other rows in the ranges are dropped from each batch.
    selected_offsets: Option<Arc<RoaringBitmap>>,
    /// Whether `_rowaddr` was read only to apply `selected_offsets`.
    drop_row_addr: bool,
    fragment_id: usize,
    fragment_id_column: Option<FragmentIdColumn>,
    materialization_context: Arc<BlobMaterializationContext>,
    global_metrics: Arc<FilteredReadGlobalMetrics>,
    fragment_counted: Arc<AtomicBool>,
    range_tracker: Arc<Mutex<RangeMetricsTracker>>,
    /// Stop reading the fragment after this many rows.
    soft_limit: Option<u64>,
    /// Rows read so far, across all units.
    rows_read: Arc<AtomicUsize>,
}

impl OpenedFragmentRead {
    pub(super) fn reached_soft_limit(&self) -> bool {
        self.soft_limit
            .is_some_and(|limit| self.rows_read.load(Ordering::Relaxed) >= limit as usize)
    }

    pub(super) async fn plan_units(&self, scan: &ScanBudget) -> Result<Vec<ReadUnit>> {
        // Page pruning can leave nothing to read.
        if self.ranges.is_empty() {
            return Ok(Vec::new());
        }
        read_budget::plan_units(&self.reader, &self.ranges, self.batch_size, scan).await
    }

    pub(super) fn unit_splitter(&self, unit: ReadUnit) -> UnitSplitter {
        UnitSplitter::new(unit, self.batch_size)
    }

    pub(super) async fn next_unit(
        &self,
        splitter: &mut UnitSplitter,
        scan: &ScanBudget,
    ) -> Result<Option<ReadUnit>> {
        splitter.next_unit(&self.reader, scan).await
    }

    /// The rows and estimates of all of the planned ranges.
    pub(super) async fn estimate_all(&self, scan: &ScanBudget) -> Result<(u64, ReadEstimates)> {
        let estimate = scan
            .estimate_read(&self.reader, self.ranges.clone().into())
            .await?;
        Ok((read_budget::range_rows(&self.ranges), estimate))
    }

    pub(super) async fn read_all(
        &self,
        unit_reservation: Option<Arc<UnitReservation>>,
    ) -> Result<BoxStream<'static, Result<MaterializedReadBatchesFut>>> {
        self.read_ranges(self.ranges.clone(), unit_reservation)
            .await
    }

    pub(super) async fn read_ranges(
        &self,
        ranges: Vec<Range<u64>>,
        unit_reservation: Option<Arc<UnitReservation>>,
    ) -> Result<BoxStream<'static, Result<MaterializedReadBatchesFut>>> {
        // Page pruning can leave nothing to read.
        if ranges.is_empty() {
            return Ok(futures::stream::empty().boxed());
        }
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
        let unit_reservation_for_output = unit_reservation.clone();
        let payload_reader = unit_reservation.as_ref().map(|unit| unit.payload_reader());
        // A unit records its requests so its reservation covers what it loads.
        let unit_reader = unit_reservation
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
                let measured_unit = unit_reservation.clone();
                let batch_fut = batch_fut
                    .inspect_ok(move |batch| {
                        if let Some(unit_reservation) = &measured_unit {
                            unit_reservation.observe_decoded(batch);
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
                    let unit_reservation = unit_reservation.clone();
                    batch_fut
                        .and_then(move |batch| async move {
                            // The descriptors are charged as output; the
                            // payloads are admitted before they are read.
                            let descriptors = unit_reservation.map(|unit_reservation| {
                                unit_reservation.charge_output(batch.get_array_memory_size() as u64)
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
                let unit_reservation = unit_reservation_for_output.clone();
                let fragment_id_column = fragment_id_column.clone();
                Ok(batch_fut
                    .and_then(move |mut batch| async move {
                        if let Some(column) = fragment_id_column {
                            let tagged = column.add_to_batch(batch.batch(), fragment_id)?;
                            batch = batch.with_batch(tagged);
                        }
                        // Blob batches were charged before materialization.
                        let batch = match unit_reservation.filter(|_| !materialize_blob_v2_binary) {
                            Some(unit_reservation) => {
                                let bytes = batch.batch().get_array_memory_size() as u64;
                                batch.with_reservation(Arc::new(unit_reservation.charge_output(bytes)))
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
