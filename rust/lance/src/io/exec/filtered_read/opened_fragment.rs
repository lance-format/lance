// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A fragment opened for a filtered read.

use super::*;

/// Scan-wide Blob v2 payload reader paired with a ticket-ordering mutex so
/// concurrent callers always allocate `BudgetReader::admission` and
/// `BlobMaterializationContext::admission` tickets in the same FIFO order.
#[derive(Clone)]
pub(super) struct SharedPayloadReader {
    reader: BudgetReader,
    ticket_order: Arc<Mutex<()>>,
}

impl SharedPayloadReader {
    pub(super) fn new(reader: BudgetReader) -> Self {
        Self {
            reader,
            ticket_order: Arc::new(Mutex::new(())),
        }
    }

    pub(super) fn materialization_admission(
        &self,
        materialization_context: &BlobMaterializationContext,
    ) -> crate::dataset::blob::BlobMaterializationAdmission {
        let _order = self.ticket_order.lock().unwrap();
        materialization_context.admission(Some(self.reader.admission()))
    }
}

/// Maximum disjoint ranges to collect per in-flight fragment before falling back
/// to `PhysicalReadWindows` streaming (`32_768 * 16 B = 512 KiB`, matching the
/// worst-case size of a single `WINDOW_ROWS` window). Keeping typical fragments
/// in one `read_ranges` call avoids splitting column pages across multiple GETs.
const MAX_SINGLE_FRAGMENT_DIRECT_RANGES: usize = 32 * 1024;

/// What every fragment of one read is opened with.
#[derive(Clone)]
pub(super) struct FragmentOpener {
    pub(super) dataset: Arc<Dataset>,
    pub(super) global_metrics: Arc<FilteredReadGlobalMetrics>,
    /// Stop reading each fragment after this many rows.
    pub(super) soft_limit: Option<u64>,
    pub(super) materialization_context: Arc<BlobMaterializationContext>,
    /// Optional per-fragment dynamic filter pruner (present only for `Watching`
    /// dynamic filters; `None` for static or already-completed dynamic filters).
    pub(super) dynamic_pruner: Option<Arc<dynamic_filter::DynamicFragmentPruner>>,
    /// Combined pushed dynamic filter conjunction evaluated post-projection on
    /// `FilteredReadExec::schema()`.
    pub(super) pushed_dynamic_filter: Option<Arc<dyn PhysicalExpr>>,
}

impl FragmentOpener {
    #[instrument(name = "open_fragment", level = "debug", skip_all)]
    pub(super) async fn open(
        &self,
        mut fragment_read_task: ScopedFragmentRead,
    ) -> Result<Option<Arc<OpenedFragmentRead>>> {
        if let Some(pruner) = &self.dynamic_pruner
            && !pruner
                .fragment_may_match(fragment_read_task.fragment.id() as u32)
                .await?
        {
            return Ok(None);
        }
        let batch_size_bytes = fragment_read_task
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let schemas = fragment_read_task.schemas.clone();
        let mut selected_offsets = fragment_read_task.selected_offsets.take();
        let mut physical_windows = if let Some(selection) =
            fragment_read_task.physical_selection.take()
        {
            let deleted = if fragment_read_task.with_deleted_rows {
                None
            } else {
                fragment_read_task.fragment.get_deletion_vector().await?
            };
            fragment_read_task.ignore_deletions = !fragment_read_task.with_deleted_rows;
            let windows = PhysicalReadWindows::new(
                selection,
                fragment_read_task.fragment.id() as u32,
                fragment_read_task.fragment.physical_rows().await? as u64,
                deleted,
            );
            // Only coalesce across gaps when projecting at least one data column.
            // System-column-only scans (`_row_id` / `_row_addr` / `COUNT(*)`) have
            // no data-page I/O to coalesce and rely on bounded `PhysicalReadWindows`
            // (including sparse spilled-lineage admission under a read memory budget).
            let allow_coalesce = selected_offsets.is_none()
                && !fragment_read_task.with_deleted_rows
                && !schemas.read_schema.fields.is_empty();
            match windows.try_materialize_bounded(MAX_SINGLE_FRAGMENT_DIRECT_RANGES, allow_coalesce)
            {
                physical_windows::MaterializedFragmentSelection::Direct(ranges) => {
                    if ranges.is_empty() {
                        return Ok(None);
                    }
                    fragment_read_task.ranges = ranges;
                    None
                }
                physical_windows::MaterializedFragmentSelection::Coalesced {
                    ranges,
                    selected_offsets: live_offsets,
                } => {
                    if ranges.is_empty() {
                        return Ok(None);
                    }
                    fragment_read_task.ranges = ranges;
                    selected_offsets = Some(live_offsets);
                    None
                }
                physical_windows::MaterializedFragmentSelection::Windowed => Some(windows),
            }
        } else {
            None
        };
        let drop_row_addr =
            !fragment_read_task.read_projection.with_row_addr && !schemas.has_blob_v2_binary;
        let mut frag_read_config = fragment_read_task.frag_read_config();
        if selected_offsets.is_some() {
            frag_read_config = frag_read_config.with_row_address(true);
        }
        let fragment = fragment_read_task.fragment.clone();
        let open = fragment.open_with_open_cache(
            schemas.read_schema.as_ref(),
            frag_read_config,
            &schemas.open_cache,
            self.global_metrics.scoped_io_stats.clone(),
        );
        let mut reader = if fragment_read_task.all_live_rows {
            // Load the deletions while the data files are opened, so that they
            // do not add a round trip.
            let (loaded, reader) = futures::try_join!(
                FilteredReadStream::load_fragment(
                    self.dataset.clone(),
                    Arc::new(self.dataset.table_view().to_table()),
                    fragment.metadata().clone(),
                    /*include_deleted_rows=*/ false,
                    /*needs_row_ids=*/ false,
                ),
                open
            )?;
            if loaded
                .deletion_vector
                .as_ref()
                .is_some_and(|dv| dv.len() as u64 > physical_windows::WINDOW_ROWS)
                && loaded.num_physical_rows <= u64::from(u32::MAX)
            {
                let mut selection = RowAddrTreeMap::new();
                selection.insert_fragment(fragment.id() as u32);
                physical_windows = Some(PhysicalReadWindows::new(
                    Arc::new(selection),
                    fragment.id() as u32,
                    loaded.num_physical_rows,
                    loaded.deletion_vector,
                ));
            } else {
                fragment_read_task.ranges = FilteredReadStream::full_frag_range(
                    loaded.num_physical_rows,
                    &loaded.deletion_vector,
                );
            }
            reader
        } else {
            open.await?
        };

        if fragment_read_task.with_deleted_rows {
            reader.with_make_deletions_null();
        }

        // The reader expects sorted ranges and it may be possible to get non-sorted ranges if
        // the row ids are not contiguous
        fragment_read_task.ranges.sort_by_key(|r| r.start);
        if selected_offsets.is_none() && physical_windows.is_none() {
            reader.observe_widths_for_full_read(&fragment_read_task.ranges);
        }

        Ok(Some(Arc::new(OpenedFragmentRead {
            dataset: self.dataset.clone(),
            reader,
            range_tracker: physical_windows.is_none().then(|| {
                Arc::new(Mutex::new(RangeMetricsTracker::new(
                    fragment_read_task.ranges.clone(),
                )))
            }),
            ranges: fragment_read_task.ranges,
            physical_windows,
            batch_size: fragment_read_task.batch_size,
            batch_size_bytes,
            physical_filter: fragment_read_task.physical_filter,
            pushed_dynamic_filter: self.pushed_dynamic_filter.clone(),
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
        })))
    }

    /// Reads all of a fragment's planned ranges into a stream of batch tasks.
    #[instrument(name = "read_fragment", level = "debug", skip_all)]
    pub(super) async fn read(
        self,
        fragment_read_task: ScopedFragmentRead,
    ) -> Result<BoxStream<'static, Result<MaterializedReadBatchesFut>>> {
        let Some(opened) = self.open(fragment_read_task).await? else {
            return Ok(futures::stream::empty().boxed());
        };
        opened.read_all(None).await
    }
}

/// A fragment opened for reading. A scan reads its planned ranges either all at
/// once or, under a read memory limit, a unit at a time.
pub(super) struct OpenedFragmentRead {
    dataset: Arc<Dataset>,
    reader: FragmentReader,
    /// The planned ranges, sorted.
    ranges: Vec<Range<u64>>,
    physical_windows: Option<PhysicalReadWindows>,
    batch_size: u32,
    batch_size_bytes: Option<u64>,
    physical_filter: Option<Arc<dyn PhysicalExpr>>,
    pushed_dynamic_filter: Option<Arc<dyn PhysicalExpr>>,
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
    range_tracker: Option<Arc<Mutex<RangeMetricsTracker>>>,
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
        read_budget::plan_units(&self.reader, &self.ranges, self.batch_size, scan).await
    }

    pub(super) async fn window_units(
        self: &Arc<Self>,
        scan: ScanBudget,
    ) -> Result<Option<budgeted::FragmentUnitStream>> {
        let Some(mut windows) = self.physical_windows.clone() else {
            return Ok(None);
        };
        let Some(first) = windows.next() else {
            return Ok(Some(futures::stream::empty().boxed()));
        };
        // Plan the first bounded window during fragment readahead, just as
        // for an ordinary fragment. Later windows are planned on demand.
        let first = read_budget::plan_units(&self.reader, &first, self.batch_size, &scan).await?;
        let first_fragment = self.clone();
        let first = futures::stream::iter(
            first
                .into_iter()
                .map(move |unit| Ok((first_fragment.clone(), unit))),
        );
        let fragment = self.clone();
        Ok(Some(
            first
                .chain(
                    futures::stream::iter(windows)
                        .then(move |ranges| {
                            let fragment = fragment.clone();
                            let scan = scan.clone();
                            async move {
                                let units = read_budget::plan_units(
                                    &fragment.reader,
                                    &ranges,
                                    fragment.batch_size,
                                    &scan,
                                )
                                .await?;
                                Ok::<_, Error>(futures::stream::iter(
                                    units
                                        .into_iter()
                                        .map(move |unit| Ok((fragment.clone(), unit))),
                                ))
                            }
                        })
                        .try_flatten(),
                )
                .boxed(),
        ))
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
        self: &Arc<Self>,
        unit_reservation: Option<Arc<UnitReservation>>,
    ) -> Result<BoxStream<'static, Result<MaterializedReadBatchesFut>>> {
        if let Some(mut windows) = self.physical_windows.clone() {
            let Some(first) = windows.next() else {
                return Ok(futures::stream::empty().boxed());
            };
            let first = self.read_ranges(first, unit_reservation.clone()).await?;
            let fragment = self.clone();
            return Ok(first
                .chain(
                    futures::stream::iter(windows)
                        .take_while(move |_| futures::future::ready(!fragment.reached_soft_limit()))
                        .then({
                            let fragment = self.clone();
                            move |ranges| {
                                let fragment = fragment.clone();
                                let reservation = unit_reservation.clone();
                                async move { fragment.read_ranges(ranges, reservation).await }
                            }
                        })
                        .try_flatten(),
                )
                .boxed());
        }
        self.read_ranges(self.ranges.clone(), unit_reservation)
            .await
    }

    pub(super) async fn read_ranges(
        &self,
        ranges: Vec<Range<u64>>,
        unit_reservation: Option<Arc<UnitReservation>>,
    ) -> Result<BoxStream<'static, Result<MaterializedReadBatchesFut>>> {
        self.read_ranges_with_payload_reader(ranges, unit_reservation, None)
            .await
    }

    pub(super) async fn read_ranges_with_payload_reader(
        &self,
        ranges: Vec<Range<u64>>,
        unit_reservation: Option<Arc<UnitReservation>>,
        shared_payload_reader: Option<SharedPayloadReader>,
    ) -> Result<BoxStream<'static, Result<MaterializedReadBatchesFut>>> {
        let dataset = self.dataset.clone();
        let global_metrics = self.global_metrics.clone();
        let fragment_counted = self.fragment_counted.clone();
        let range_tracker = self
            .range_tracker
            .clone()
            .unwrap_or_else(|| Arc::new(Mutex::new(RangeMetricsTracker::new(ranges.clone()))));
        let materialize_blob_v2_binary = self.schemas.materialize_blob_v2_binary;
        let output_read_schema = self.schemas.output_read_schema.clone();
        let materialization_context = self.materialization_context.clone();
        let physical_filter = self.physical_filter.clone();
        let pushed_dynamic_filter = self.pushed_dynamic_filter.clone();
        let output_schema = self.schemas.output_schema.clone();
        let batch_size_bytes = self.batch_size_bytes;
        let selected_offsets = self.selected_offsets.clone();
        let drop_row_addr = self.drop_row_addr;
        let fragment_id = self.fragment_id;
        let fragment_id_column = self.fragment_id_column.clone();
        let unit_reservation_for_output = unit_reservation.clone();
        let unit_payload_reader = if shared_payload_reader.is_none() {
            unit_reservation.as_ref().map(|unit| unit.payload_reader())
        } else {
            None
        };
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
                                if filtered.num_columns() == 1 {
                                    Ok(RecordBatch::try_new_with_options(
                                        Arc::new(ArrowSchema::new_with_metadata(
                                            Vec::<arrow_schema::Field>::new(),
                                            filtered.schema().metadata().clone(),
                                        )),
                                        Vec::new(),
                                        &RecordBatchOptions::new()
                                            .with_row_count(Some(filtered.num_rows())),
                                    )?)
                                } else {
                                    Ok(filtered.drop_column(ROW_ADDR)?)
                                }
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
                    let admission = match &shared_payload_reader {
                        Some(shared) => shared.materialization_admission(&materialization_context),
                        None => materialization_context
                            .admission(unit_payload_reader.as_ref().map(BudgetReader::admission)),
                    };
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
                let pushed_dynamic_filter = pushed_dynamic_filter.clone();
                Ok(batch_fut
                    .and_then(move |mut batch| async move {
                        if let Some(column) = fragment_id_column {
                            let tagged = column.add_to_batch(batch.batch(), fragment_id)?;
                            batch = batch.with_batch(tagged);
                        }
                        if let Some(dynamic_filter) = pushed_dynamic_filter
                            && batch.batch().num_rows() > 0
                        {
                            let inner = batch.batch().clone();
                            let filtered = if inner.num_rows() <= INLINE_FILTER_MAX_ROWS {
                                dynamic_filter::apply_dynamic_batch_filter(inner, &dynamic_filter)?
                            } else {
                                lance_core::utils::tokio::spawn_cpu(move || {
                                    dynamic_filter::apply_dynamic_batch_filter(
                                        inner,
                                        &dynamic_filter,
                                    )
                                })
                                .await?
                            };
                            batch = batch.with_batch(filtered);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blob::blob_field;
    use crate::dataset::WriteParams;
    use arrow_array::{Int32Array, RecordBatchIterator};
    use arrow_schema::{DataType, Field};
    use lance_core::datatypes::BlobHandling;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_file::version::LanceFileVersion;
    use lance_io::read_budget::{QueryId, ReadMemoryBudget};
    use std::time::Duration;

    /// Regression test for Blob v2 paired FIFO ticket ordering: concurrent
    /// callers allocating `(payload_reader.admission(), materialization_context.admission())`
    /// through `SharedPayloadReader::materialization_admission` must never
    /// invert ticket order and deadlock under 1-batch materialization capacity
    /// + a tight session read budget, even when callers begin reserving in
    /// reverse order.
    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn test_shared_payload_reader_paired_ticket_ordering_no_inversion() {
        const WORKERS: usize = 8;
        const ROWS_PER_BATCH: usize = 8;
        const PAYLOAD_BYTES: usize = 64 * 1024;
        const ONE_BATCH_BYTES: u64 = (ROWS_PER_BATCH * PAYLOAD_BYTES) as u64;

        let dir = TempStrDir::default();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            blob_field("blobs", true),
        ]));
        let ids = Arc::new(Int32Array::from_iter_values(0..ROWS_PER_BATCH as i32));
        let mut builder = crate::blob::BlobArrayBuilder::new(ROWS_PER_BATCH);
        for r in 0..ROWS_PER_BATCH {
            builder.push_bytes(vec![r as u8; PAYLOAD_BYTES]).unwrap();
        }
        let batch =
            RecordBatch::try_new(schema.clone(), vec![ids, builder.finish().unwrap()]).unwrap();
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &dir,
            Some(WriteParams {
                max_rows_per_file: ROWS_PER_BATCH,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let dataset = Arc::new(Dataset::open(&dir).await.unwrap());
        let projection = dataset
            .empty_projection()
            .union_columns(["id", "blobs"], OnMissing::Error)
            .unwrap()
            .with_blob_handling(BlobHandling::AllBinary);
        let output_schema = Arc::new(projection.to_schema());
        let read_schema =
            crate::dataset::blob::blob_v2_descriptor_schema(&projection.to_bare_schema());
        let reader = dataset.get_fragments()[0]
            .open(
                &read_schema,
                FragReadConfig::default().with_row_address(true),
            )
            .await
            .unwrap();
        let desc_batch = reader
            .read_ranges(vec![0..ROWS_PER_BATCH as u64].into(), ROWS_PER_BATCH as u32)
            .await
            .unwrap()
            .next()
            .await
            .unwrap()
            .await
            .unwrap();

        // Run multiple synchronized rounds where an initial held 1-batch
        // reservation forces all concurrent workers to allocate paired tickets
        // together and queue on both FIFOs before the blocker is released; any
        // ticket-order inversion between the materialization and read-budget
        // FIFOs deadlocks immediately once the blocker drops.
        for _round in 0..8 {
            let budget = Arc::new(ReadMemoryBudget::new(ONE_BATCH_BYTES));
            let shared = SharedPayloadReader::new(budget.reader(QueryId::unique()));
            let mat_ctx = BlobMaterializationContext::new(None, Some(ONE_BATCH_BYTES));
            let blocker_admission = shared.materialization_admission(&mat_ctx);
            let blocker = crate::dataset::blob::materialize_blob_v2_binary_batch_with_admission(
                &dataset,
                output_schema.as_ref(),
                desc_batch.clone(),
                &mat_ctx,
                blocker_admission,
            )
            .await
            .unwrap();
            let alloc_barrier = Arc::new(tokio::sync::Barrier::new(WORKERS));
            let queued_barrier = Arc::new(tokio::sync::Barrier::new(WORKERS + 1));

            let tasks: Vec<_> = (0..WORKERS)
                .map(|_| {
                    let dataset = dataset.clone();
                    let desc_batch = desc_batch.clone();
                    let output_schema = output_schema.clone();
                    let shared = shared.clone();
                    let mat_ctx = mat_ctx.clone();
                    let alloc_barrier = alloc_barrier.clone();
                    let queued_barrier = queued_barrier.clone();
                    tokio::spawn(async move {
                        alloc_barrier.wait().await;
                        let admission = shared.materialization_admission(&mat_ctx);
                        queued_barrier.wait().await;
                        let materialized =
                            crate::dataset::blob::materialize_blob_v2_binary_batch_with_admission(
                                &dataset,
                                output_schema.as_ref(),
                                desc_batch,
                                &mat_ctx,
                                admission,
                            )
                            .await
                            .unwrap();
                        assert_eq!(materialized.batch().num_rows(), ROWS_PER_BATCH);
                        drop(materialized);
                    })
                })
                .collect();

            queued_barrier.wait().await;
            tokio::task::yield_now().await;
            drop(blocker);

            tokio::time::timeout(
                Duration::from_secs(15),
                futures::future::try_join_all(tasks),
            )
            .await
            .expect(
                "paired ticket allocation must not deadlock under 1-batch materialization capacity",
            )
            .unwrap();
            assert_eq!(budget.reserved_bytes(), 0);
        }
    }
}
