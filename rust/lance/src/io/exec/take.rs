// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::task::Poll;

use arrow::array::AsArray;
use arrow::compute::TakeOptions;
use arrow::datatypes::UInt64Type;
use arrow_array::{Array, BooleanArray, UInt32Array};
use arrow_array::{RecordBatch, UInt64Array};
use arrow_schema::{
    DataType as ArrowDataType, FieldRef as ArrowFieldRef, Fields as ArrowFields,
    Schema as ArrowSchema, SchemaRef,
};
use datafusion::common::Statistics;
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::ChildStats;
use datafusion::physical_plan::StatisticsArgs;
use datafusion::physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricValue, MetricsSet,
};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
};
use datafusion_physical_expr::EquivalenceProperties;
use datafusion_physical_expr::projection::ProjectionMapping;
use futures::FutureExt;
use futures::stream::{FuturesOrdered, Stream, StreamExt, TryStreamExt};
use lance_arrow::RecordBatchExt;
use lance_core::datatypes::{Field, OnMissing, Projection};
use lance_core::error::{DataFusionResult, LanceOptionExt};
use lance_core::utils::address::RowAddress;
use lance_core::utils::futures::FinallyStreamExt;
use lance_core::utils::tokio::{capture_compute_concurrency, get_num_compute_intensive_cpus};
use lance_core::{ROW_ADDR, ROW_ID};
use lance_datafusion::utils::{ExecutionPlanMetricsSetExt, READ_BUDGET_WAIT_TIME_METRIC};
use lance_file::reader::ReadEstimates;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_select::bitmap_to_ranges;
use roaring::RoaringBitmap;
use tracing::error;

use crate::dataset::Dataset;
use crate::dataset::blob::{
    BlobMaterializationContext, MaterializedBlobBatch,
    materialize_blob_v2_binary_batch_with_admission,
};
use crate::dataset::fragment::{FragReadConfig, FragmentReader};
use crate::dataset::rowids::get_row_id_index;
use crate::datatypes::Schema;
use crate::index::prefilter::DatasetPreFilter;

use super::column_width::MeasuredWidths;
use super::read_budget::{ScanBudget, UnitAdmission};
use super::utils::{IoMetrics, estimated_bytes_per_row, estimated_total_byte_size};

pub mod batch;

#[derive(Debug, Clone)]
struct TakeStreamMetrics {
    baseline_metrics: BaselineMetrics,
    batches_processed: Count,
    io_metrics: IoMetrics,
}

impl TakeStreamMetrics {
    fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        let batches_processed = Count::new();
        MetricBuilder::new(metrics)
            .with_partition(partition)
            .build(MetricValue::Count {
                name: Cow::Borrowed("batches_processed"),
                count: batches_processed.clone(),
            });
        Self {
            baseline_metrics: BaselineMetrics::new(metrics, partition),
            batches_processed,
            io_metrics: IoMetrics::new(metrics, partition),
        }
    }
}

struct TakeStream {
    /// The dataset to take from
    dataset: Arc<Dataset>,
    /// The fields to take from the input stream
    fields_to_take: Arc<Schema>,
    /// The descriptor-view schema used for storage reads when blob payloads
    /// must be materialized after take.
    read_fields: Arc<Schema>,
    materialize_blob_v2_binary: bool,
    /// Scanner-level byte budget for output batches. Applied after blob v2
    /// payloads are materialized so that the final batch size is capped.
    batch_size_bytes: Option<u64>,
    /// Safety limit applied before concatenation and duplicate expansion. Kept
    /// separate from the scanner's output budget so tests can lower it.
    max_batch_bytes: usize,
    /// The output schema, needed for us to merge the new columns
    /// into the input data in the correct order
    output_schema: SchemaRef,
    /// A cache of opened file readers
    ///
    /// This is a map from fragment id to a reader.
    readers_cache: Arc<Mutex<HashMap<u32, Arc<FragmentReader>>>>,
    /// The scan scheduler to use for reading fragments
    scan_scheduler: Arc<ScanScheduler>,
    /// Bounds the memory of batches being taken, if the session has a budget.
    scan_budget: Option<ScanBudget>,
    /// Retains the caller's DataFusion `MemoryPool` across `SpawnedTask::spawn`
    /// so task-owned admission leases stay held until `map_batch` fully exits
    /// even if the outer stream is cancelled mid-gather.
    _memory_pool: Option<Arc<dyn datafusion::execution::memory_pool::MemoryPool>>,
    /// The metrics for the stream
    metrics: TakeStreamMetrics,
}

impl TakeStream {
    #[allow(clippy::too_many_arguments)]
    fn new(
        dataset: Arc<Dataset>,
        fields_to_take: Arc<Schema>,
        output_schema: SchemaRef,
        scan_scheduler: Arc<ScanScheduler>,
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
        batch_size_bytes: Option<u64>,
        scan_budget: Option<ScanBudget>,
        memory_pool: Option<Arc<dyn datafusion::execution::memory_pool::MemoryPool>>,
    ) -> Self {
        let materialize_blob_v2_binary =
            crate::dataset::blob::schema_has_blob_v2_binary_view(fields_to_take.as_ref());
        let read_fields = if materialize_blob_v2_binary {
            Arc::new(crate::dataset::blob::blob_v2_descriptor_schema(
                fields_to_take.as_ref(),
            ))
        } else {
            fields_to_take.clone()
        };
        Self {
            dataset,
            fields_to_take,
            read_fields,
            materialize_blob_v2_binary,
            batch_size_bytes,
            max_batch_bytes: i32::MAX as usize,
            output_schema,
            readers_cache: Arc::new(Mutex::new(HashMap::new())),
            scan_scheduler,
            scan_budget,
            _memory_pool: memory_pool,
            metrics: TakeStreamMetrics::new(metrics, partition),
        }
    }

    async fn do_open_reader(&self, fragment_id: u32) -> DataFusionResult<Arc<FragmentReader>> {
        let fragment = self
            .dataset
            .load_file_fragment(fragment_id as usize)
            .await?
            .ok_or_else(|| {
                let branch = self
                    .dataset
                    .manifest()
                    .branch
                    .as_deref()
                    .unwrap_or("main");
                error!(
                    fragment_id,
                    dataset_uri = %self.dataset.uri(),
                    manifest_version = self.dataset.manifest().version,
                    manifest_path = %self.dataset.manifest_location().path,
                    branch = ?self.dataset.manifest().branch,
                    "Missing fragment id during take operation",
                );
                DataFusionError::Execution(format!(
                    "The input to a take operation specified fragment id {} but this fragment does not exist in the dataset (uri={}, version={}, manifest={}, branch={})",
                    fragment_id,
                    self.dataset.uri(),
                    self.dataset.manifest().version,
                    self.dataset.manifest_location().path,
                    branch
                ))
            })?;

        let mut read_config =
            FragReadConfig::default().with_scan_scheduler(self.scan_scheduler.clone());
        if self.materialize_blob_v2_binary {
            read_config = read_config.with_row_address(true);
        }
        let reader = Arc::new(fragment.open(&self.read_fields, read_config).await?);

        let mut readers = self.readers_cache.lock().unwrap();
        readers.insert(fragment_id, reader.clone());
        Ok(reader)
    }

    async fn open_reader(&self, fragment_id: u32) -> DataFusionResult<Arc<FragmentReader>> {
        if let Some(reader) = self
            .readers_cache
            .lock()
            .unwrap()
            .get(&fragment_id)
            .cloned()
        {
            return Ok(reader);
        }

        self.do_open_reader(fragment_id).await
    }

    /// Returns the row addresses for the given batch, plus an optional validity
    /// mask. Some row IDs from stale index results (e.g. FTS matches for deleted
    /// rows) may no longer be valid. For stable row IDs, the row ID index detects
    /// these entries. For physical row IDs, the dataset deletion mask detects
    /// deleted rows and removed fragments. Invalid entries are excluded from the
    /// returned addresses, and the mask indicates which input rows are still
    /// valid so the caller can filter the batch to match.
    async fn get_row_addrs(
        &self,
        batch: &RecordBatch,
    ) -> Result<(Arc<dyn Array>, Option<BooleanArray>)> {
        if let Some(row_addr_array) = batch.column_by_name(ROW_ADDR) {
            Ok((row_addr_array.clone(), None))
        } else {
            let row_id_array = batch.column_by_name(ROW_ID).expect_ok()?;

            if let Some(row_id_index) = get_row_id_index(&self.dataset).await? {
                let row_id_array = row_id_array.as_primitive::<UInt64Type>();
                Self::resolve_row_addrs(row_id_array, |id| Ok(row_id_index.get(id)?.map(u64::from)))
            } else {
                let row_id_array = row_id_array.as_primitive::<UInt64Type>();
                let fragments = row_id_array
                    .values()
                    .iter()
                    .map(|id| RowAddress::from(*id).fragment_id())
                    .collect();
                if let Some(mask) =
                    DatasetPreFilter::create_deletion_mask(self.dataset.clone(), fragments)
                {
                    let mask = mask.await?;
                    Self::resolve_row_addrs(row_id_array, |id| Ok(mask.selected(id).then_some(id)))
                } else {
                    Ok((Arc::new(row_id_array.clone()), None))
                }
            }
        }
    }

    fn resolve_row_addrs(
        row_ids: &UInt64Array,
        mut resolve: impl FnMut(u64) -> Result<Option<u64>>,
    ) -> Result<(Arc<dyn Array>, Option<BooleanArray>)> {
        let mut addresses = Vec::with_capacity(row_ids.len());
        let mut valid = Vec::with_capacity(row_ids.len());

        for id in row_ids.values().iter() {
            if let Some(address) = resolve(*id)? {
                addresses.push(address);
                valid.push(true);
            } else {
                valid.push(false);
            }
        }

        let mask = if addresses.len() < row_ids.len() {
            Some(BooleanArray::from(valid))
        } else {
            None
        };
        Ok((Arc::new(UInt64Array::from(addresses)), mask))
    }

    async fn map_batch(
        self: Arc<Self>,
        batch: RecordBatch,
        batch_number: u32,
        admission: Option<UnitAdmission>,
    ) -> DataFusionResult<Vec<MaterializedBlobBatch>> {
        let compute_timer = self.metrics.baseline_metrics.elapsed_compute().timer();
        let (row_addrs_arr, validity_mask) = self.get_row_addrs(&batch).await?;

        // Filter stale index entries before reading so the input batch and taken
        // columns remain aligned. Otherwise, the downstream merge would fail with
        // a row-count mismatch.
        let batch = if let Some(mask) = validity_mask {
            arrow::compute::filter_record_batch(&batch, &mask)?
        } else {
            batch
        };

        let row_addrs = row_addrs_arr.as_primitive::<UInt64Type>();

        debug_assert!(
            row_addrs.null_count() == 0,
            "{} nulls in row addresses",
            row_addrs.null_count()
        );

        // Fast path: check if addresses are already sorted with no duplicates (common case).
        // This avoids all sorting, dedup, and permutation overhead.
        let is_sorted_and_unique = row_addrs.values().windows(2).all(|w| w[0] < w[1]);

        let sorted_addrs: Arc<dyn Array>;
        let (unique_addrs, permutation, sorted_to_unique) = if is_sorted_and_unique {
            (Cow::Borrowed(row_addrs.values().as_ref()), None, None)
        } else {
            // Sort and compute inverse permutation to restore original order later
            let permutation = arrow::compute::sort_to_indices(&row_addrs_arr, None, None).unwrap();
            sorted_addrs = arrow::compute::take(
                &row_addrs_arr,
                &permutation,
                Some(TakeOptions {
                    check_bounds: false,
                }),
            )
            .unwrap();
            let mut inverse_permutation = vec![0; permutation.len()];
            for (i, p) in permutation.values().iter().enumerate() {
                inverse_permutation[*p as usize] = i as u32;
            }
            let sorted_values = sorted_addrs.as_primitive::<UInt64Type>().values();

            // Deduplicate sorted addresses. FTS on List<Utf8> can produce duplicate
            // row addresses when multiple list elements in the same row match. The
            // encoding layer requires strictly increasing indices, so we dedup here
            // and expand the results back afterwards.
            let has_duplicates = sorted_values.windows(2).any(|w| w[0] == w[1]);
            if has_duplicates {
                let mut deduped: Vec<u64> = Vec::with_capacity(sorted_values.len());
                let mut mapping: Vec<usize> = Vec::with_capacity(sorted_values.len());
                for &addr in sorted_values.iter() {
                    if deduped.last() != Some(&addr) {
                        deduped.push(addr);
                    }
                    mapping.push(deduped.len() - 1);
                }
                (
                    Cow::Owned(deduped),
                    Some(UInt32Array::from(inverse_permutation)),
                    Some(mapping),
                )
            } else {
                (
                    Cow::Borrowed(sorted_values.as_ref()),
                    Some(UInt32Array::from(inverse_permutation)),
                    None,
                )
            }
        };

        // Group the addresses by fragment, keeping their (sorted) order.
        let mut groups: Vec<(u32, Vec<u32>)> = Vec::new();
        for row_addr in unique_addrs.iter() {
            let addr = RowAddress::new_from_u64(*row_addr);
            match groups.last_mut() {
                Some((fragment_id, offsets)) if *fragment_id == addr.fragment_id() => {
                    offsets.push(addr.row_offset())
                }
                _ => groups.push((addr.fragment_id(), vec![addr.row_offset()])),
            }
        }
        let io_parallelism = self
            .dataset
            .storage(None)
            .await?
            .io_parallelism()
            .clamp(1, 16);
        let fragment_ids: Vec<u32> = groups.iter().map(|(fid, _)| *fid).collect();
        let readers: Vec<_> = futures::stream::iter(fragment_ids)
            .map(|fragment_id| self.open_reader(fragment_id))
            .buffered(io_parallelism)
            .try_collect()
            .await?;

        // The whole batch is taken and collected at once, so it is one unit of
        // the read budget.
        let unit_reservation = match admission {
            Some(admission) => {
                let mut estimate = ReadEstimates::default();
                for ((_, offsets), reader) in groups.iter().zip(&readers) {
                    let fragment_estimate = reader
                        .estimate_read_for_budget(
                            bitmap_to_ranges(&offsets.iter().copied().collect::<RoaringBitmap>())
                                .into(),
                        )
                        .await?;
                    estimate = estimate.try_add(fragment_estimate)?;
                }
                let rows = unique_addrs.len() as u64;
                Some(admission.reserve(rows, estimate).await)
            }
            None => None,
        };

        let mut futures = FuturesOrdered::new();
        for ((_, offsets), reader) in groups.into_iter().zip(readers) {
            let unit_reservation = unit_reservation.clone();
            // The take records its requests so its reservation covers what it
            // loads.
            let reader = match &unit_reservation {
                Some(unit_reservation) => Arc::new(reader.with_io_stats(unit_reservation.clone())),
                None => reader,
            };
            futures.push_back(
                async move {
                    reader
                        .take(&offsets, u32::MAX, Some(batch_number))
                        .await?
                        .buffered(get_num_compute_intensive_cpus())
                        .inspect_ok(move |batch| {
                            if let Some(unit_reservation) = &unit_reservation {
                                unit_reservation.observe_decoded(batch);
                            }
                        })
                        .try_collect::<Vec<_>>()
                        .await
                }
                .boxed(),
            );
        }

        // Stop the compute timer, don't count I/O time
        drop(compute_timer);

        // Keep decoder batches separate: even a single fragment can return
        // more variable-width data than one Arrow array can represent.
        let batches = futures
            .try_collect::<Vec<_>>()
            .await?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        if batches.is_empty() {
            return Ok(vec![MaterializedBlobBatch::unreserved(
                RecordBatch::new_empty(self.output_schema.clone()),
            )]);
        }

        let _compute_timer = self.metrics.baseline_metrics.elapsed_compute().timer();
        // Expand deduplicated rows and restore original order.
        // When both are needed, combine into a single take to avoid two passes.
        let indices = match (sorted_to_unique, permutation) {
            (Some(expand_map), Some(inv_perm)) => {
                // Compose: for each original position, look up its sorted position
                // via the inverse permutation, then map through the dedup expand.
                Some(UInt32Array::from(
                    inv_perm
                        .values()
                        .iter()
                        .map(|&p| expand_map[p as usize] as u32)
                        .collect::<Vec<_>>(),
                ))
            }
            (None, Some(inv_perm)) => Some(inv_perm),
            (Some(expand_map), None) => {
                // Sorted and unique was false but no permutation — shouldn't happen,
                // but handle defensively.
                Some(UInt32Array::from(
                    expand_map.iter().map(|&i| i as u32).collect::<Vec<_>>(),
                ))
            }
            (None, None) => None,
        };

        let taken = batch::take_batches(&batches, indices.as_ref(), self.max_batch_bytes)?;
        let taken_rows = taken.iter().map(RecordBatch::num_rows).sum::<usize>();
        if taken_rows != batch.num_rows() {
            return Err(DataFusionError::Execution(format!(
                "Take returned {taken_rows} rows for an input batch with {} rows",
                batch.num_rows()
            )));
        }
        // The taken data keeps its share until emitted; the rest is released
        // when this returns. Blob payloads are admitted before they are read.
        let mut reservations: Vec<Arc<dyn Send + Sync>> = Vec::new();
        if let Some(unit_reservation) = &unit_reservation {
            let bytes = taken
                .iter()
                .map(RecordBatch::get_array_memory_size)
                .sum::<usize>();
            reservations.push(Arc::new(unit_reservation.charge_output(bytes as u64)));
        }
        let mut output = Vec::with_capacity(taken.len());
        let mut offset = 0;
        let blob_context = self
            .materialize_blob_v2_binary
            .then(|| BlobMaterializationContext::new(None, None));
        for mut new_data in taken {
            if let Some(context) = &blob_context {
                // Each part's payloads wait on their own reader, so a part never
                // waits for the payloads of an earlier one it still holds.
                let payloads = unit_reservation
                    .as_ref()
                    .map(|unit_reservation| unit_reservation.payload_reader().admission());
                let (materialized, payload_reservations) =
                    materialize_blob_v2_binary_batch_with_admission(
                        &self.dataset,
                        self.fields_to_take.as_ref(),
                        new_data,
                        context,
                        context.admission(payloads),
                    )
                    .await?
                    .into_parts();
                new_data = materialized;
                reservations.extend(payload_reservations);
            }

            let input = batch.slice(offset, new_data.num_rows());
            offset += new_data.num_rows();
            let merged = input.merge_with_schema(&new_data, self.output_schema.as_ref())?;
            if let Some(budget) = self.batch_size_bytes {
                output.extend(crate::dataset::blob::split_batch_by_bytes(
                    merged,
                    (budget * 2) as usize,
                )?);
            } else {
                output.push(merged);
            }
        }
        // Every output batch keeps the input batch's charges, so they are
        // released once the last of them is emitted.
        Ok(output
            .into_iter()
            .map(|batch| {
                reservations.iter().cloned().fold(
                    MaterializedBlobBatch::unreserved(batch),
                    MaterializedBlobBatch::with_reservation,
                )
            })
            .collect())
    }

    fn apply<S: Stream<Item = Result<RecordBatch>> + Send + 'static>(
        self: Arc<Self>,
        input: S,
    ) -> impl Stream<Item = Result<RecordBatch>> {
        let result_scan_scheduler = self.scan_scheduler.clone();
        let final_scan_scheduler = self.scan_scheduler.clone();
        let result_metrics = self.metrics.clone();
        let final_metrics = self.metrics.clone();
        let batches = input
            .enumerate()
            .map(move |(batch_index, batch)| {
                let batch = batch?;
                let this = self.clone();
                // Taken in input order, the order the batches are emitted in.
                let admission = this.scan_budget.as_ref().map(ScanBudget::admission);
                Ok(
                    SpawnedTask::spawn(lance_core::cache::with_current_admission(
                        capture_compute_concurrency(this.map_batch(
                            batch,
                            batch_index as u32,
                            admission,
                        )),
                    ))
                    .map(|res| res.unwrap()),
                )
            })
            .boxed();
        batches
            .try_buffered(get_num_compute_intensive_cpus())
            .map_ok(|taken| futures::stream::iter(taken).map(|batch| Ok(batch.into_batch())))
            .try_flatten()
            .map(move |result| {
                if result.is_ok() {
                    result_metrics.batches_processed.add(1);
                }
                result_metrics.io_metrics.record(&result_scan_scheduler);
                match result_metrics
                    .baseline_metrics
                    .record_poll(Poll::Ready(Some(result)))
                {
                    Poll::Ready(Some(result)) => result,
                    _ => unreachable!("record_poll returned a different poll state"),
                }
            })
            .finally(move || {
                final_metrics.baseline_metrics.done();
                final_metrics.io_metrics.record(&final_scan_scheduler);
            })
    }
}

/// Deprecation: This node is replaced by a FilteredReadExec with a RowSelector.
/// It remains in use for legacy reads and dedicated modern query paths such as
/// MemWAL and top-k late materialization.
///
/// Prefer targeted correctness fixes over general optimization or refactoring.
#[derive(Debug)]
pub struct TakeExec {
    // The dataset to take from
    dataset: Arc<Dataset>,
    // The desired output projection of the relation (input schema + take schema)
    //
    // This is used to re-calculate output_projection and extra_schema when
    // with_new_children is called.
    output_projection: Projection,
    // The schema of the extra columns to take from the dataset
    schema_to_take: Arc<Schema>,
    // The schema of the output
    output_schema: SchemaRef,
    /// Cached from the output schema and dataset blob metadata at construction.
    bytes_per_row: Option<f64>,
    input: Arc<dyn ExecutionPlan>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    /// Scanner-level byte budget for output batches.
    batch_size_bytes: Option<u64>,
    /// Whether the input columns lead the output unchanged. A take that adds
    /// fields to an input struct changes that column, so orderings on it do
    /// not carry across.
    has_unchanged_input: bool,
}

impl DisplayAs for TakeExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let extra_fields = self
            .schema_to_take
            .fields
            .iter()
            .map(|f| f.name.clone())
            .collect::<HashSet<_>>();
        let columns = self
            .output_schema
            .fields
            .iter()
            .map(|f| {
                let name = f.name();
                if extra_fields.contains(name) {
                    format!("({})", name)
                } else {
                    name.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "Take: columns={:?}", columns)
            }
            DisplayFormatType::TreeRender => {
                write!(f, "Take\ncolumns={:?}", columns)
            }
        }
    }
}

impl TakeExec {
    /// Create a [`TakeExec`] node.
    ///
    /// - dataset: the dataset to read from
    /// - input: the upstream [`ExecutionPlan`] to feed data in.
    /// - projection: the desired output projection, can overlap with the input schema if desired
    ///
    /// Returns None if no extra columns are required (everything in the projection exists in the input schema).
    pub fn try_new(
        dataset: Arc<Dataset>,
        input: Arc<dyn ExecutionPlan>,
        projection: Projection,
    ) -> Result<Option<Self>> {
        Self::try_new_with_batch_size(dataset, input, projection, None)
    }

    /// Create a [`TakeExec`] node with an explicit byte budget for output batches.
    pub fn try_new_with_batch_size(
        dataset: Arc<Dataset>,
        input: Arc<dyn ExecutionPlan>,
        projection: Projection,
        batch_size_bytes: Option<u64>,
    ) -> Result<Option<Self>> {
        let original_projection = projection.clone();
        let projection =
            projection.subtract_arrow_schema(input.schema().as_ref(), OnMissing::Ignore)?;
        if !projection.has_data_fields() {
            return Ok(None);
        }

        // We actually need a take so lets make sure we have a row id
        if input.schema().column_with_name(ROW_ADDR).is_none()
            && input.schema().column_with_name(ROW_ID).is_none()
        {
            return Err(DataFusionError::Plan(format!(
                "TakeExec requires the input plan to have a column named '{}' or '{}'",
                ROW_ADDR, ROW_ID
            )));
        }

        // Can't use take if we don't want any fields and we can't use take to add row_id or row_addr
        assert!(
            !projection.with_row_id && !projection.with_row_addr,
            "Take should not be used to insert row_id / row_addr: {:#?}",
            projection
        );

        let output_schema =
            Self::calculate_output_schema(dataset.schema(), &input.schema(), &projection);
        let output_schema = Arc::new(crate::dataset::blob::public_blob_v2_binary_output_schema(
            &output_schema,
        ));
        let output_arrow = Arc::new(Self::output_arrow_schema(
            dataset.schema(),
            &input.schema(),
            &projection,
            output_schema.as_ref(),
        ));
        let has_unchanged_input = input
            .schema()
            .fields()
            .iter()
            .zip(output_arrow.fields())
            .all(|(input_field, output_field)| input_field == output_field);
        let eq_properties = if has_unchanged_input {
            Self::output_equivalences(&input, &output_arrow)?
        } else {
            EquivalenceProperties::new(output_arrow.clone())
        };
        let properties = Arc::new(
            input
                .properties()
                .as_ref()
                .clone()
                .with_eq_properties(eq_properties),
        );

        let schema_to_take = projection.into_schema_ref();
        let bytes_per_row = estimated_bytes_per_row(
            output_arrow.as_ref(),
            dataset.schema(),
            &MeasuredWidths::default(),
        );

        Ok(Some(Self {
            dataset,
            output_projection: original_projection,
            schema_to_take,
            input,
            output_schema: output_arrow,
            bytes_per_row,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            batch_size_bytes,
            has_unchanged_input,
        }))
    }

    /// The input's orderings and equivalences on `output`, whose leading
    /// columns are the input's. Rows keep their input order.
    fn output_equivalences(
        input: &Arc<dyn ExecutionPlan>,
        output: &SchemaRef,
    ) -> Result<EquivalenceProperties> {
        let input_schema = input.schema();
        let indices = (0..input_schema.fields().len()).collect::<Vec<_>>();
        let mapping = ProjectionMapping::from_indices(&indices, &input_schema)?;
        Ok(input
            .properties()
            .eq_properties
            .project(&mapping, output.clone()))
    }

    /// The output of a take operation will be all columns from the input schema followed
    /// by any new columns from the dataset.
    ///
    /// The output fields will always be added in dataset schema order
    ///
    /// Nested columns in the input schema may have new fields inserted into them.
    ///
    /// If this happens the order of the new nested fields will match the order defined in
    /// the dataset schema.
    pub(crate) fn calculate_output_schema(
        dataset_schema: &Schema,
        input_schema: &ArrowSchema,
        projection: &Projection,
    ) -> Schema {
        // TakeExec doesn't reorder top-level fields and so the first thing we need to do is determine the
        // top-level field order.
        let mut top_level_fields_added = HashSet::with_capacity(input_schema.fields.len());
        let projected_schema = projection.to_schema();

        let mut output_fields =
            Vec::with_capacity(input_schema.fields.len() + projected_schema.fields.len());
        // TakeExec always moves the _rowid to the start of the output schema
        output_fields.extend(input_schema.fields.iter().map(|f| {
            let f = Field::try_from(f.as_ref()).unwrap();
            if let Some(ds_field) = dataset_schema.field(&f.name) {
                top_level_fields_added.insert(ds_field.id);
                // Field is in the dataset, it might have new fields added to it
                if let Some(projected_field) = ds_field.apply_projection(projection) {
                    f.merge_with_reference(&projected_field, ds_field)
                } else {
                    // No new fields added, keep as-is
                    f
                }
            } else {
                // Field not in dataset, not possible to add extra fields, use as-is
                f
            }
        }));

        // Now we add to the end any brand new top-level fields.  These will be added
        // dataset schema order.
        output_fields.extend(
            projected_schema
                .fields
                .into_iter()
                .filter(|f| !top_level_fields_added.contains(&f.id)),
        );
        Schema {
            fields: output_fields,
            metadata: dataset_schema.metadata.clone(),
        }
    }

    fn preserve_carried_arrow_field(
        in_field: &ArrowFieldRef,
        out_field: &ArrowFieldRef,
        projected_field: Option<&Field>,
    ) -> ArrowFieldRef {
        let Some(projected_field) = projected_field else {
            return in_field.clone();
        };
        match (in_field.data_type(), out_field.data_type()) {
            (ArrowDataType::Struct(in_children), ArrowDataType::Struct(out_children)) => {
                let preserved_children: Vec<ArrowFieldRef> = out_children
                    .iter()
                    .map(|out_child| {
                        if let Some(in_child) =
                            in_children.iter().find(|c| c.name() == out_child.name())
                        {
                            Self::preserve_carried_arrow_field(
                                in_child,
                                out_child,
                                projected_field.child(out_child.name()),
                            )
                        } else {
                            out_child.clone()
                        }
                    })
                    .collect();
                Arc::new(
                    out_field
                        .as_ref()
                        .clone()
                        .with_data_type(ArrowDataType::Struct(ArrowFields::from(
                            preserved_children,
                        ))),
                )
            }
            (ArrowDataType::List(in_item), ArrowDataType::List(out_item)) => {
                let item = Self::preserve_carried_arrow_field(
                    in_item,
                    out_item,
                    projected_field.children.first(),
                );
                Arc::new(
                    out_field
                        .as_ref()
                        .clone()
                        .with_data_type(ArrowDataType::List(item)),
                )
            }
            (ArrowDataType::LargeList(in_item), ArrowDataType::LargeList(out_item)) => {
                let item = Self::preserve_carried_arrow_field(
                    in_item,
                    out_item,
                    projected_field.children.first(),
                );
                Arc::new(
                    out_field
                        .as_ref()
                        .clone()
                        .with_data_type(ArrowDataType::LargeList(item)),
                )
            }
            (ArrowDataType::ListView(in_item), ArrowDataType::ListView(out_item)) => {
                let item = Self::preserve_carried_arrow_field(
                    in_item,
                    out_item,
                    projected_field.children.first(),
                );
                Arc::new(
                    out_field
                        .as_ref()
                        .clone()
                        .with_data_type(ArrowDataType::ListView(item)),
                )
            }
            (ArrowDataType::LargeListView(in_item), ArrowDataType::LargeListView(out_item)) => {
                let item = Self::preserve_carried_arrow_field(
                    in_item,
                    out_item,
                    projected_field.children.first(),
                );
                Arc::new(
                    out_field
                        .as_ref()
                        .clone()
                        .with_data_type(ArrowDataType::LargeListView(item)),
                )
            }
            (
                ArrowDataType::FixedSizeList(in_item, in_len),
                ArrowDataType::FixedSizeList(out_item, out_len),
            ) if in_len == out_len => {
                let item = Self::preserve_carried_arrow_field(
                    in_item,
                    out_item,
                    projected_field.children.first(),
                );
                Arc::new(
                    out_field
                        .as_ref()
                        .clone()
                        .with_data_type(ArrowDataType::FixedSizeList(item, *out_len)),
                )
            }
            (
                ArrowDataType::Map(in_entries, in_sorted),
                ArrowDataType::Map(out_entries, out_sorted),
            ) if in_sorted == out_sorted => {
                let entries = Self::preserve_carried_arrow_field(
                    in_entries,
                    out_entries,
                    projected_field.children.first(),
                );
                Arc::new(
                    out_field
                        .as_ref()
                        .clone()
                        .with_data_type(ArrowDataType::Map(entries, *out_sorted)),
                )
            }
            _ => out_field.clone(),
        }
    }

    /// Converts a Lance `output_schema` produced by [`Self::calculate_output_schema`]
    /// into an Arrow [`ArrowSchema`], preserving untouched carried fields (and
    /// untouched carried struct subfields) from `input_schema` verbatim so
    /// Arrow-only types such as `Utf8View` / `BinaryView` are not lossily
    /// downgraded to `Utf8` / `Binary` during Lance `Field` round-tripping.
    pub(crate) fn output_arrow_schema(
        dataset_schema: &Schema,
        input_schema: &ArrowSchema,
        projection: &Projection,
        lance_output_schema: &Schema,
    ) -> ArrowSchema {
        let arrow_schema = ArrowSchema::from(lance_output_schema);
        let fields: Vec<ArrowFieldRef> = arrow_schema
            .fields()
            .iter()
            .enumerate()
            .map(|(idx, out_field)| {
                if let Some(in_field) = input_schema.fields().get(idx)
                    && in_field.name() == out_field.name()
                {
                    let projected_field = dataset_schema
                        .field(in_field.name())
                        .and_then(|ds_field| ds_field.apply_projection(projection));
                    Self::preserve_carried_arrow_field(
                        in_field,
                        out_field,
                        projected_field.as_ref(),
                    )
                } else {
                    out_field.clone()
                }
            })
            .collect();
        ArrowSchema::new_with_metadata(fields, arrow_schema.metadata().clone())
    }

    /// Get the dataset.
    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }
}

impl ExecutionPlan for TakeExec {
    fn name(&self) -> &str {
        "TakeExec"
    }

    fn schema(&self) -> SchemaRef {
        self.output_schema.clone()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        // Rows keep their order, but a changed input column must not let a
        // sort above be pushed below the take.
        vec![self.has_unchanged_input]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        // This is an I/O bound operation and wouldn't really benefit from partitioning
        //
        // Plus, if we did that, we would be creating multiple schedulers which could use
        // a lot of RAM.
        vec![false]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    /// This preserves the output schema.
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(DataFusionError::Internal(
                "TakeExec wrong number of children".to_string(),
            ));
        }

        let projection = self.output_projection.clone();

        let plan = Self::try_new_with_batch_size(
            self.dataset.clone(),
            children[0].clone(),
            projection,
            self.batch_size_bytes,
        )?;

        if let Some(plan) = plan {
            Ok(Arc::new(plan))
        } else {
            // Is this legal or do we need to insert a no-op node?
            Ok(children[0].clone())
        }
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::context::TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let scan_budget =
            super::utils::query_read_budget(&self.dataset.session, &context).map(|reader| {
                ScanBudget::new(
                    reader,
                    super::budget_wait_time(
                        self.metrics
                            .new_time(READ_BUDGET_WAIT_TIME_METRIC, partition),
                    ),
                )
            });
        let memory_pool = context.memory_pool().clone();
        let input_stream = self.input.execute(partition, context)?;
        let dataset = self.dataset.clone();
        let schema_to_take = self.schema_to_take.clone();
        let output_schema = self.output_schema.clone();
        let metrics = self.metrics.clone();
        let batch_size_bytes = self.batch_size_bytes;

        // ScanScheduler::new launches the I/O scheduler in the background.
        // We aren't allowed to do work in `execute` and so we defer creation of the
        // TakeStream until the stream is polled.
        let lazy_take_stream = futures::stream::once(async move {
            let obj_store = dataset.table_state.storage.clone();
            let scheduler_config = SchedulerConfig::max_bandwidth(&obj_store);
            // unwrap is safe since SchedulerConfig::max_bandwidth is always valid
            let scan_scheduler = ScanScheduler::new(obj_store, scheduler_config);

            let take_stream = Arc::new(TakeStream::new(
                dataset,
                schema_to_take,
                output_schema,
                scan_scheduler,
                &metrics,
                partition,
                batch_size_bytes,
                scan_budget,
                Some(memory_pool),
            ));
            take_stream.apply(input_stream)
        });
        let output_schema = self.output_schema.clone();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            output_schema,
            lazy_take_stream.flatten(),
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        // Include fetched columns as well as carried columns when costing the
        // output of a late-materialized plan.
        let num_rows = input_stats[0].num_rows;
        Ok(Arc::new(Statistics {
            num_rows,
            total_byte_size: estimated_total_byte_size(num_rows, self.bytes_per_row),
            ..Statistics::new_unknown(self.schema().as_ref())
        }))
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn supports_limit_pushdown(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::physical_plan::ChildrenPropertiesMode;
    use datafusion::physical_plan::ReplaceChildrenOptions;
    use datafusion::physical_plan::StatisticsArgs;
    use datafusion::physical_plan::StatisticsContext;
    use lance_core::datatypes::BlobHandling;

    use arrow_array::{
        ArrayRef, Float32Array, Int32Array, RecordBatchIterator, StringArray, StructArray,
        record_batch,
    };
    use arrow_schema::{DataType, Field, Fields};
    use arrow_select::concat::concat_batches;
    use datafusion::execution::TaskContext;
    use lance_arrow::SchemaExt;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_core::{ROW_ID, datatypes::OnMissing};
    use lance_datafusion::{datagen::DatafusionDatagenExt, exec::OneShotExec, utils::MetricsExt};
    use lance_datagen::{BatchCount, RowCount};
    use lance_file::version::LanceFileVersion;
    use lance_index::IndexType;
    use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
    use rstest::rstest;

    use crate::{
        dataset::{UpdateBuilder, WriteParams},
        index::DatasetIndexExt,
        io::exec::{LanceScanConfig, LanceScanExec},
        utils::test::{NoContextTestFixture, copy_test_data_to_tmp},
    };

    struct TestFixture {
        dataset: Arc<Dataset>,
        _tmp_dir_guard: TempStrDir,
    }

    async fn test_fixture() -> TestFixture {
        let struct_fields = Fields::from(vec![
            Arc::new(Field::new("x", DataType::Int32, false)),
            Arc::new(Field::new("y", DataType::Int32, false)),
        ]);

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("i", DataType::Int32, false),
            Field::new("f", DataType::Float32, false),
            Field::new("s", DataType::Utf8, false),
            Field::new("struct", DataType::Struct(struct_fields.clone()), false),
        ]));

        // Write 3 batches.
        let expected_batches: Vec<RecordBatch> = (0..3)
            .map(|batch_id| {
                let value_range = batch_id * 10..batch_id * 10 + 10;
                let columns: Vec<ArrayRef> = vec![
                    Arc::new(Int32Array::from_iter_values(value_range.clone())),
                    Arc::new(Float32Array::from_iter(
                        value_range.clone().map(|v| v as f32),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        value_range.clone().map(|v| format!("str-{v}")),
                    )),
                    Arc::new(StructArray::new(
                        struct_fields.clone(),
                        vec![
                            Arc::new(Int32Array::from_iter(value_range.clone())),
                            Arc::new(Int32Array::from_iter(value_range)),
                        ],
                        None,
                    )),
                ];
                RecordBatch::try_new(schema.clone(), columns).unwrap()
            })
            .collect();

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let params = WriteParams {
            max_rows_per_file: 10,
            ..Default::default()
        };
        let reader =
            RecordBatchIterator::new(expected_batches.clone().into_iter().map(Ok), schema.clone());
        Dataset::write(reader, test_uri, Some(params))
            .await
            .unwrap();

        TestFixture {
            dataset: Arc::new(Dataset::open(test_uri).await.unwrap()),
            _tmp_dir_guard: test_dir,
        }
    }

    /// The take is where a late-materialized plan gets its width, so the reported
    /// size has to come from the output schema, including newly fetched columns.
    #[tokio::test]
    async fn test_take_statistics_measure_the_output_schema() {
        use datafusion::common::stats::Precision;

        let TestFixture { dataset, .. } = test_fixture().await;

        let scan_arrow_schema = ArrowSchema::new(vec![Field::new("i", DataType::Int32, false)]);
        let scan_schema = Arc::new(Schema::try_from(&scan_arrow_schema).unwrap());
        let config = LanceScanConfig {
            with_row_id: true,
            ..Default::default()
        };
        let input = Arc::new(LanceScanExec::new(
            dataset.clone(),
            dataset.fragments().clone(),
            None,
            scan_schema,
            config,
        ));
        let input_stats = StatisticsContext::new()
            .compute(input.as_ref(), &StatisticsArgs::new())
            .unwrap();
        // 30 rows of a non-null int32 plus the nullable row id: 12.125 bytes a row.
        assert_eq!(input_stats.num_rows, Precision::Exact(30));
        assert_eq!(input_stats.total_byte_size, Precision::Inexact(364));

        // The take passes the row count through and bills the column it adds on top
        // of the key its input reads: four more bytes a row of float32.
        let widened = dataset
            .empty_projection()
            .union_column("f", OnMissing::Error)
            .unwrap();
        let take_exec = TakeExec::try_new(dataset.clone(), input.clone(), widened)
            .unwrap()
            .unwrap();
        let stats = StatisticsContext::new()
            .compute(&take_exec, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, input_stats.num_rows);
        assert_eq!(stats.total_byte_size, Precision::Inexact(484));
        // A variable-width column is seeded from the decoder's estimate rather than
        // withdrawing the row: 64 bytes of string and a 4-byte offset on top.
        let seeded = dataset
            .empty_projection()
            .union_column("s", OnMissing::Error)
            .unwrap();
        let take_exec = TakeExec::try_new(dataset, input, seeded).unwrap().unwrap();
        let stats = StatisticsContext::new()
            .compute(&take_exec, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, input_stats.num_rows);
        assert_eq!(stats.total_byte_size, Precision::Inexact(2404));
    }

    /// A take carries its input's payload columns through, so it must suppress the
    /// estimate whatever blob mode its own projection uses: with descriptions the
    /// projection renders a descriptor while the output still holds the payload.
    #[rstest]
    #[case::take_projects_descriptions(None)]
    #[case::take_projects_binary(Some(BlobHandling::AllBinary))]
    #[test_log::test(tokio::test)]
    async fn test_take_statistics_suppress_a_carried_blob_payload(
        #[case] take_blob_handling: Option<BlobHandling>,
    ) {
        use arrow_array::UInt64Array;
        use datafusion::common::stats::Precision;
        use lance_file::version::LanceFileVersion;

        use crate::blob::{BlobArrayBuilder, blob_field};

        let tmp_dir = TempStrDir::default();
        let mut blobs = BlobArrayBuilder::new(3);
        for payload in [b"foo".as_slice(), b"bar".as_slice(), b"baz".as_slice()] {
            blobs.push_bytes(payload).unwrap();
        }
        let schema = Arc::new(ArrowSchema::new(vec![
            blob_field("blob", true),
            Field::new("idx", DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                blobs.finish().unwrap(),
                Arc::new(UInt64Array::from(vec![0u64, 1, 2])),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let dataset = Arc::new(
            Dataset::write(
                reader,
                &tmp_dir,
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::V2_2),
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );

        // The input materializes the payload, and must not bill it.
        let scan_projection = dataset
            .empty_projection()
            .with_blob_handling(BlobHandling::AllBinary)
            .union_column("blob", OnMissing::Error)
            .unwrap();
        let input = Arc::new(LanceScanExec::new(
            dataset.clone(),
            dataset.fragments().clone(),
            None,
            Arc::new(scan_projection.to_bare_schema()),
            LanceScanConfig {
                with_row_id: true,
                ..Default::default()
            },
        ));
        assert_eq!(
            StatisticsContext::new()
                .compute(input.as_ref(), &StatisticsArgs::new())
                .unwrap()
                .total_byte_size,
            Precision::Absent,
            "the scan must not bill the payload it materialized"
        );

        // The take fetches only `idx`, but carries the payload either way.
        let mut take_projection = dataset.empty_projection();
        if let Some(handling) = take_blob_handling {
            take_projection = take_projection.with_blob_handling(handling);
        }
        let take_projection = take_projection
            .union_column("idx", OnMissing::Error)
            .unwrap();
        let take_exec = TakeExec::try_new(dataset, input, take_projection)
            .unwrap()
            .unwrap();

        let stats = StatisticsContext::new()
            .compute(&take_exec, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Exact(3));
        assert_eq!(
            stats.total_byte_size,
            Precision::Absent,
            "a carried payload must suppress whatever the take projects"
        );
    }

    #[tokio::test]
    async fn test_take_schema() {
        let TestFixture { dataset, .. } = test_fixture().await;

        let scan_arrow_schema = ArrowSchema::new(vec![Field::new("i", DataType::Int32, false)]);
        let scan_schema = Arc::new(Schema::try_from(&scan_arrow_schema).unwrap());

        // With row id
        let config = LanceScanConfig {
            with_row_id: true,
            ..Default::default()
        };
        let input = Arc::new(LanceScanExec::new(
            dataset.clone(),
            dataset.fragments().clone(),
            None,
            scan_schema,
            config,
        ));

        let projection = dataset
            .empty_projection()
            .union_column("s", OnMissing::Error)
            .unwrap();
        let take_exec = TakeExec::try_new(dataset, input, projection)
            .unwrap()
            .unwrap();
        let schema = take_exec.schema();
        assert_eq!(
            schema.fields.iter().map(|f| f.name()).collect::<Vec<_>>(),
            vec!["i", ROW_ID, "s"]
        );
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum TakeInput {
        Ids,
        Addrs,
        IdsAndAddrs,
    }

    #[rstest]
    #[tokio::test]
    async fn test_simple_take(
        #[values(TakeInput::Ids, TakeInput::Addrs, TakeInput::IdsAndAddrs)] take_input: TakeInput,
    ) {
        let TestFixture {
            dataset,
            _tmp_dir_guard,
        } = test_fixture().await;

        let scan_schema = Arc::new(dataset.schema().project(&["i"]).unwrap());
        let config = LanceScanConfig {
            with_row_address: take_input != TakeInput::Ids,
            with_row_id: take_input != TakeInput::Addrs,
            ..Default::default()
        };
        let input = Arc::new(LanceScanExec::new(
            dataset.clone(),
            dataset.fragments().clone(),
            None,
            scan_schema,
            config,
        ));

        let projection = dataset
            .empty_projection()
            .union_column("s", OnMissing::Error)
            .unwrap();
        let take_exec = TakeExec::try_new(dataset, input, projection)
            .unwrap()
            .unwrap();
        let schema = take_exec.schema();

        let mut expected_fields = vec!["i"];
        if take_input != TakeInput::Addrs {
            expected_fields.push(ROW_ID);
        }
        if take_input != TakeInput::Ids {
            expected_fields.push(ROW_ADDR);
        }
        expected_fields.push("s");
        assert_eq!(&schema.field_names(), &expected_fields);

        let mut stream = take_exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap();

        while let Some(batch) = stream.try_next().await.unwrap() {
            assert_eq!(&batch.schema().field_names(), &expected_fields);
        }
    }

    #[tokio::test]
    async fn test_take_filters_stale_physical_row_ids() {
        let TestFixture {
            dataset,
            _tmp_dir_guard,
        } = test_fixture().await;
        let mut dataset = dataset.as_ref().clone();
        dataset.delete("i = 1").await.unwrap();
        let dataset = Arc::new(dataset);

        // Simulate stale index results for a deleted row and a removed fragment.
        let missing_fragment_row_id = u64::from(RowAddress::new_from_parts(99, 0));
        let row_ids = Arc::new(UInt64Array::from(vec![
            0_u64,
            1,
            2,
            missing_fragment_row_id,
        ]));
        let scores = Arc::new(Int32Array::from(vec![10, 11, 12, 13]));
        let input_batch = RecordBatch::try_from_iter(vec![
            (ROW_ID, row_ids as ArrayRef),
            ("score", scores as ArrayRef),
        ])
        .unwrap();
        let schema = input_batch.schema();
        let input_stream = futures::stream::iter(vec![Ok(input_batch)]);
        let input_stream = Box::pin(RecordBatchStreamAdapter::new(schema, input_stream));
        let input = Arc::new(OneShotExec::new(input_stream));

        let projection = dataset
            .empty_projection()
            .union_column("s", OnMissing::Error)
            .unwrap();
        let take_exec = TakeExec::try_new(dataset, input, projection)
            .unwrap()
            .unwrap();
        let result = take_exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        let result = concat_batches(&result[0].schema(), &result).unwrap();
        assert_eq!(
            result[ROW_ID]
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap(),
            &UInt64Array::from(vec![0_u64, 2])
        );
        assert_eq!(
            result["score"]
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap(),
            &Int32Array::from(vec![10, 12])
        );
        assert_eq!(
            result["s"].as_any().downcast_ref::<StringArray>().unwrap(),
            &StringArray::from(vec!["str-0", "str-2"])
        );
    }

    #[tokio::test]
    async fn test_take_byte_limit_preserves_legacy_row_alignment() {
        let directory = copy_test_data_to_tmp("v0.7.5/with_deletions").unwrap();
        let dataset = Arc::new(Dataset::open(&directory.path_str()).await.unwrap());
        assert_eq!(dataset.get_fragments().len(), 1);
        let data = dataset
            .scan()
            .with_row_address()
            .try_into_batch()
            .await
            .unwrap();
        let indices = UInt32Array::from(vec![11, 0, 11, 1]);
        let expected = arrow_select::take::take_record_batch(&data, &indices).unwrap();
        let input = record_batch!(("score", Int32, [10, 11, 12, 13]))
            .unwrap()
            .try_with_column(
                expected.schema().field_with_name(ROW_ADDR).unwrap().clone(),
                expected[ROW_ADDR].clone(),
            )
            .unwrap();
        let input_stream = Box::pin(RecordBatchStreamAdapter::new(
            input.schema(),
            futures::stream::iter([Ok(input.clone())]),
        ));
        let projection = dataset
            .empty_projection()
            .union_column("x", OnMissing::Error)
            .unwrap();
        let plan = TakeExec::try_new(
            dataset.clone(),
            Arc::new(OneShotExec::new(input_stream)),
            projection,
        )
        .unwrap()
        .unwrap();
        let scheduler = ScanScheduler::new(
            dataset.table_state.storage.clone(),
            SchedulerConfig::max_bandwidth(&dataset.table_state.storage),
        );
        let mut stream = TakeStream::new(
            dataset,
            plan.schema_to_take.clone(),
            plan.schema(),
            scheduler,
            &ExecutionPlanMetricsSet::new(),
            0,
            None,
            None,
            None,
        );
        // Exercise the production pre-concat limit without GiB allocations.
        stream.max_batch_bytes = 8;
        let output = Arc::new(stream)
            .map_batch(input.clone(), 0, None)
            .await
            .unwrap()
            .into_iter()
            .map(MaterializedBlobBatch::into_batch)
            .collect::<Vec<_>>();
        assert_eq!(output.len(), 4);
        for (row, batch) in output.iter().enumerate() {
            assert_eq!(batch.num_rows(), 1);
            assert_eq!(
                batch["score"].as_ref(),
                input.slice(row, 1)["score"].as_ref()
            );
            assert_eq!(
                batch[ROW_ADDR].as_ref(),
                expected.slice(row, 1)[ROW_ADDR].as_ref()
            );
            assert_eq!(batch["x"].as_ref(), expected.slice(row, 1)["x"].as_ref());
        }
    }

    #[tokio::test]
    async fn test_legacy_take_row_groups_and_indexed_update() {
        let data = record_batch!(
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
            ("s", Utf8, ["a", "b", "c", "d", "e", "f", "g", "h"])
        )
        .unwrap();
        let params = WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            max_rows_per_file: 4,
            max_rows_per_group: 2,
            ..Default::default()
        };
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(data.clone())], data.schema()),
            "memory://",
            Some(params),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        for fragment in dataset.get_fragments() {
            let reader = fragment
                .open(dataset.schema(), FragReadConfig::default())
                .await
                .unwrap();
            let batches = reader
                .take(&[0, 1, 2, 3], u32::MAX, None)
                .await
                .unwrap()
                .buffered(2)
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert_eq!(
                batches
                    .iter()
                    .map(RecordBatch::num_rows)
                    .collect::<Vec<_>>(),
                [2, 2]
            );
        }
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                true,
            )
            .await
            .unwrap();
        let filter = "id IN (0, 2, 4, 6)";
        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(plan.contains("Take"), "{plan}");
        assert!(plan.contains("MaterializeIndex"), "{plan}");
        assert!(plan.contains("@id_idx(BTree)"), "{plan}");
        let result = UpdateBuilder::new(Arc::new(dataset))
            .update_where(filter)
            .unwrap()
            .set("s", "upper(s)")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 4);
        let actual = result.new_dataset.scan().try_into_batch().await.unwrap();
        let order = arrow::compute::sort_to_indices(&actual["id"], None, None).unwrap();
        let actual = arrow_select::take::take_record_batch(&actual, &order).unwrap();
        let expected = record_batch!(
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
            ("s", Utf8, ["A", "b", "C", "d", "E", "f", "G", "h"])
        )
        .unwrap();
        assert_eq!(actual, expected);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_take_records_output_and_io_metrics() {
        use datafusion::physical_plan::metrics::MetricValue;
        use lance_datafusion::utils::{BYTES_READ_METRIC, IOPS_METRIC, REQUESTS_METRIC};
        let TestFixture {
            dataset,
            _tmp_dir_guard,
        } = test_fixture().await;

        let row_addrs = UInt64Array::from(vec![0_u64, 1, 2, 3, 4]);
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            ROW_ADDR,
            DataType::UInt64,
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(row_addrs)]).unwrap();
        let stream = futures::stream::iter(vec![Ok(batch)]);
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
        let input = Arc::new(OneShotExec::new(stream));

        let projection = dataset
            .empty_projection()
            .union_column("s", OnMissing::Error)
            .unwrap();

        let take_exec = TakeExec::try_new(dataset, input, projection)
            .unwrap()
            .unwrap();

        let stream = take_exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 5);

        let metrics = take_exec.metrics().unwrap();

        let output_batches: usize = metrics
            .iter()
            .filter_map(|m| match m.value() {
                MetricValue::OutputBatches(count) => Some(count.value()),
                _ => None,
            })
            .sum();

        let output_bytes: usize = metrics
            .iter()
            .filter_map(|m| match m.value() {
                MetricValue::OutputBytes(count) => Some(count.value()),
                _ => None,
            })
            .sum();

        let gauge = |name: &str| -> usize {
            metrics
                .iter_gauges()
                .find_map(|(metric_name, gauge)| {
                    (metric_name.as_ref() == name).then(|| gauge.value())
                })
                .unwrap_or(0)
        };

        let bytes_read = gauge(BYTES_READ_METRIC);
        let iops = gauge(IOPS_METRIC);
        let requests = gauge(REQUESTS_METRIC);

        assert_eq!(metrics.output_rows(), Some(5));
        assert_eq!(metrics.find_count("batches_processed").unwrap().value(), 1);
        assert!(
            output_batches > 0 && output_bytes > 0 && bytes_read > 0 && iops > 0 && requests > 0,
            "expected positive TakeExec metrics, got output_batches={output_batches}, output_bytes={output_bytes}, bytes_read={bytes_read}, iops={iops}, requests={requests}"
        );
    }

    #[tokio::test]
    async fn test_take_order() {
        let TestFixture {
            dataset,
            _tmp_dir_guard,
        } = test_fixture().await;

        // Grab all row addresses, shuffle them, and select the first 15 (half of the rows)
        let data = dataset
            .scan()
            .project(&["s"])
            .unwrap()
            .with_row_address()
            .try_into_batch()
            .await
            .unwrap();
        let indices = UInt64Array::from(vec![8, 13, 1, 7, 4, 5, 12, 9, 10, 2, 11, 6, 3, 0, 28]);
        let data = arrow_select::take::take_record_batch(&data, &indices).unwrap();

        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            ROW_ADDR,
            DataType::UInt64,
            true,
        )]));
        let row_addrs = data.project_by_schema(&schema).unwrap();

        // Split into 3 batches of 5
        let batches = (0..3)
            .map(|i| {
                let start = i * 5;
                row_addrs.slice(start, 5)
            })
            .collect::<Vec<_>>();

        let row_addr_stream = futures::stream::iter(batches.clone().into_iter().map(Ok));
        let row_addr_stream = Box::pin(RecordBatchStreamAdapter::new(schema, row_addr_stream));

        let input = Arc::new(OneShotExec::new(row_addr_stream));

        let projection = dataset
            .empty_projection()
            .union_column("s", OnMissing::Error)
            .unwrap();
        let take_exec = TakeExec::try_new(dataset, input, projection)
            .unwrap()
            .unwrap();

        let stream = take_exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap();

        let expected = vec![data.slice(0, 5), data.slice(5, 5), data.slice(10, 5)];

        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        assert_eq!(batches.len(), 3);
        for (batch, expected) in batches.into_iter().zip(expected) {
            assert_eq!(batch.schema().field_names(), vec![ROW_ADDR, "s"]);
            let expected = expected.project_by_schema(&batch.schema()).unwrap();
            assert_eq!(batch, expected);
        }

        let metrics = take_exec.metrics().unwrap();
        assert_eq!(metrics.output_rows(), Some(15));
        assert_eq!(metrics.find_count("batches_processed").unwrap().value(), 3);
    }

    /// Regression test: FTS on List<Utf8> can produce duplicate row addresses when
    /// multiple list elements in the same row match. These duplicates caused
    /// `indices_to_ranges` in the encoding layer to produce overlapping ranges,
    /// panicking in BinaryPageScheduler with "attempt to subtract with overflow".
    #[tokio::test]
    async fn test_take_with_duplicate_row_addrs() {
        let TestFixture {
            dataset,
            _tmp_dir_guard,
        } = test_fixture().await;

        // Simulate duplicate row addresses (same row matched twice),
        // already sorted as they would be within a single fragment.
        let row_addrs = UInt64Array::from(vec![0u64, 0, 1, 2, 2]);
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            ROW_ADDR,
            DataType::UInt64,
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(row_addrs)]).unwrap();

        let row_addr_stream = futures::stream::iter(vec![Ok(batch)]);
        let row_addr_stream = Box::pin(RecordBatchStreamAdapter::new(schema, row_addr_stream));
        let input = Arc::new(OneShotExec::new(row_addr_stream));

        let projection = dataset
            .empty_projection()
            .union_column("s", OnMissing::Error)
            .unwrap();
        let take_exec = TakeExec::try_new(dataset, input, projection)
            .unwrap()
            .unwrap();

        let stream = take_exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 5);

        let all_data = concat_batches(&batches[0].schema(), &batches).unwrap();
        let s_col = all_data
            .column_by_name("s")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        // Duplicated rows should have identical values
        assert_eq!(s_col.value(0), s_col.value(1));
        assert_eq!(s_col.value(3), s_col.value(4));
    }

    /// Same as above but with unsorted duplicates, exercising the sort+dedup path.
    #[tokio::test]
    async fn test_take_with_unsorted_duplicate_row_addrs() {
        let TestFixture {
            dataset,
            _tmp_dir_guard,
        } = test_fixture().await;

        let row_addrs = UInt64Array::from(vec![2u64, 0, 1, 0, 2]);
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            ROW_ADDR,
            DataType::UInt64,
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(row_addrs)]).unwrap();

        let row_addr_stream = futures::stream::iter(vec![Ok(batch)]);
        let row_addr_stream = Box::pin(RecordBatchStreamAdapter::new(schema, row_addr_stream));
        let input = Arc::new(OneShotExec::new(row_addr_stream));

        let projection = dataset
            .empty_projection()
            .union_column("s", OnMissing::Error)
            .unwrap();
        let take_exec = TakeExec::try_new(dataset, input, projection)
            .unwrap()
            .unwrap();

        let stream = take_exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 5);

        let all_data = concat_batches(&batches[0].schema(), &batches).unwrap();
        let s_col = all_data
            .column_by_name("s")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        // Original order was [2, 0, 1, 0, 2] — duplicates should match
        assert_eq!(s_col.value(0), s_col.value(4)); // both row 2
        assert_eq!(s_col.value(1), s_col.value(3)); // both row 0
    }

    #[tokio::test]
    async fn test_take_struct() {
        // When taking fields into an existing struct, the field order should be maintained
        // according to the schema of the struct.
        let TestFixture {
            dataset,
            _tmp_dir_guard,
        } = test_fixture().await;

        let scan_schema = Arc::new(dataset.schema().project(&["struct.y"]).unwrap());

        let config = LanceScanConfig {
            with_row_address: true,
            ..Default::default()
        };
        let input = Arc::new(LanceScanExec::new(
            dataset.clone(),
            dataset.fragments().clone(),
            None,
            scan_schema,
            config,
        ));

        let projection = dataset
            .empty_projection()
            .union_column("struct.x", OnMissing::Error)
            .unwrap();

        let take_exec = TakeExec::try_new(dataset, input, projection)
            .unwrap()
            .unwrap();

        let expected_schema = ArrowSchema::new(vec![
            Field::new(
                "struct",
                DataType::Struct(Fields::from(vec![
                    Arc::new(Field::new("x", DataType::Int32, false)),
                    Arc::new(Field::new("y", DataType::Int32, false)),
                ])),
                false,
            ),
            Field::new(ROW_ADDR, DataType::UInt64, true),
        ]);
        let schema = take_exec.schema();
        assert_eq!(schema.as_ref(), &expected_schema);

        let mut stream = take_exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap();

        while let Some(batch) = stream.try_next().await.unwrap() {
            assert_eq!(batch.schema().as_ref(), &expected_schema);
        }
    }

    #[tokio::test]
    async fn test_take_no_row_addr() {
        let TestFixture { dataset, .. } = test_fixture().await;

        let scan_arrow_schema = ArrowSchema::new(vec![Field::new("i", DataType::Int32, false)]);
        let scan_schema = Arc::new(Schema::try_from(&scan_arrow_schema).unwrap());

        let projection = dataset
            .empty_projection()
            .union_column("s", OnMissing::Error)
            .unwrap();

        // No row address
        let input = Arc::new(LanceScanExec::new(
            dataset.clone(),
            dataset.fragments().clone(),
            None,
            scan_schema,
            LanceScanConfig::default(),
        ));
        assert!(TakeExec::try_new(dataset, input, projection).is_err());
    }

    #[tokio::test]
    async fn test_with_new_children() -> Result<()> {
        let TestFixture { dataset, .. } = test_fixture().await;

        let config = LanceScanConfig {
            with_row_id: true,
            ..Default::default()
        };

        let input_schema = Arc::new(dataset.schema().project(&["i"])?);
        let projection = dataset
            .empty_projection()
            .union_column("s", OnMissing::Error)
            .unwrap();

        let input = Arc::new(LanceScanExec::new(
            dataset.clone(),
            dataset.fragments().clone(),
            None,
            input_schema,
            config,
        ));

        assert_eq!(input.schema().field_names(), vec!["i", ROW_ID],);
        let take_exec = TakeExec::try_new(dataset.clone(), input.clone(), projection)?.unwrap();
        assert_eq!(take_exec.schema().field_names(), vec!["i", ROW_ID, "s"],);

        let projection = dataset
            .empty_projection()
            .union_columns(["s", "f"], OnMissing::Error)
            .unwrap();

        let outer_take =
            Arc::new(TakeExec::try_new(dataset, Arc::new(take_exec), projection)?.unwrap());
        assert_eq!(
            outer_take.schema().field_names(),
            vec!["i", ROW_ID, "s", "f"],
        );

        // Replacing the children should preserve the output schema.
        let edited = outer_take.replace_children(
            vec![input],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?;
        assert_eq!(edited.schema().field_names(), vec!["i", ROW_ID, "f", "s"],);
        Ok(())
    }

    #[test]
    fn no_context_take() {
        // These tests ensure we can create nodes and call execute without a tokio Runtime
        // being active.  This is a requirement for proper implementation of a Datafusion foreign
        // table provider.
        let fixture = NoContextTestFixture::new();
        let arc_dasaset = Arc::new(fixture.dataset);

        let input = lance_datagen::gen_batch()
            .col(ROW_ID, lance_datagen::array::step::<UInt64Type>())
            .into_df_exec(RowCount::from(50), BatchCount::from(2));

        let take = TakeExec::try_new(
            arc_dasaset.clone(),
            input,
            arc_dasaset
                .empty_projection()
                .union_column("text", OnMissing::Error)
                .unwrap(),
        )
        .unwrap()
        .unwrap();

        take.execute(0, Arc::new(TaskContext::default())).unwrap();
    }

    #[tokio::test]
    async fn test_take_cross_fragment_out_of_order_and_duplicates() -> Result<()> {
        // Multi-fragment dataset (4 fragments x 10 rows = 40 rows).
        let dir = lance_core::utils::tempfile::TempStdDir::default();
        let uri = dir.to_str().unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("val", DataType::Utf8, false),
        ]));
        let mut batches = Vec::new();
        for frag in 0..4i32 {
            let ids: Vec<i32> = (0..10).map(|i| frag * 10 + i).collect();
            let vals: Vec<String> = ids.iter().map(|id| format!("row-{id}")).collect();
            batches.push(Ok(RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(arrow_array::StringArray::from(vals)),
                ],
            )?));
        }
        let ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(batches, schema),
                uri,
                Some(WriteParams {
                    max_rows_per_file: 10,
                    ..Default::default()
                }),
            )
            .await?,
        );
        assert_eq!(ds.get_fragments().len(), 4);

        // Construct out-of-order + duplicate row addresses spanning all 4 fragments.
        let requested_pairs: Vec<(u32, u32, i32)> = vec![
            (3, 7, 37),
            (0, 2, 2),
            (2, 9, 29),
            (3, 7, 37), // duplicate
            (1, 0, 10),
            (0, 2, 2), // duplicate
            (2, 1, 21),
            (1, 5, 15),
        ];
        let row_addrs: Vec<u64> = requested_pairs
            .iter()
            .map(|&(fid, off, _)| ((fid as u64) << 32) | (off as u64))
            .collect();
        let input_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            ROW_ADDR,
            DataType::UInt64,
            true,
        )]));
        let input_batch = RecordBatch::try_new(
            input_schema.clone(),
            vec![Arc::new(UInt64Array::from(row_addrs))],
        )?;
        let input_stream = Box::pin(RecordBatchStreamAdapter::new(
            input_schema,
            futures::stream::once(async move { Ok(input_batch) }),
        ));
        let input = Arc::new(OneShotExec::new(input_stream));
        let projection = ds
            .empty_projection()
            .union_columns(["id", "val"], OnMissing::Error)?;
        let take_exec = TakeExec::try_new(ds.clone(), input, projection)?.unwrap();
        let out_batches: Vec<RecordBatch> = take_exec
            .execute(0, Arc::new(TaskContext::default()))?
            .try_collect()
            .await?;
        let combined = arrow_select::concat::concat_batches(&take_exec.schema(), &out_batches)?;
        let got_ids = combined
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let got_vals = combined
            .column_by_name("val")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow_array::StringArray>()
            .unwrap();
        let expected_ids: Vec<i32> = requested_pairs.iter().map(|&(_, _, id)| id).collect();
        assert_eq!(got_ids.values().as_ref(), expected_ids.as_slice());
        for (idx, &expected_id) in expected_ids.iter().enumerate() {
            assert_eq!(got_vals.value(idx), format!("row-{expected_id}"));
        }

        // Open error on a nonexistent fragment ID must propagate cleanly.
        let bad_addr = 999u64 << 32;
        let bad_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            ROW_ADDR,
            DataType::UInt64,
            true,
        )]));
        let bad_batch = RecordBatch::try_new(
            bad_schema.clone(),
            vec![Arc::new(UInt64Array::from(vec![0u64, bad_addr]))],
        )?;
        let bad_stream = Box::pin(RecordBatchStreamAdapter::new(
            bad_schema,
            futures::stream::once(async move { Ok(bad_batch) }),
        ));
        let bad_input = Arc::new(OneShotExec::new(bad_stream));
        let bad_proj = ds.empty_projection().union_column("id", OnMissing::Error)?;
        let bad_take = TakeExec::try_new(ds, bad_input, bad_proj)?.unwrap();
        let err_res: Result<Vec<RecordBatch>> = bad_take
            .execute(0, Arc::new(TaskContext::default()))?
            .try_collect()
            .await;
        assert!(
            err_res.is_err(),
            "nonexistent fragment open must return error"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_take_exec_retains_task_context_memory_pool_until_stream_drops() -> Result<()> {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;

        let dir = tempfile::tempdir()?;
        let uri = dir.path().join("take_pool_hold.lance");
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![10, 20, 30, 40]))],
        )?;
        let ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                uri.to_str().unwrap(),
                None,
            )
            .await?,
        );

        let addr_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            ROW_ADDR,
            DataType::UInt64,
            true,
        )]));
        let addr_batch = RecordBatch::try_new(
            addr_schema.clone(),
            vec![Arc::new(UInt64Array::from(vec![0u64, 1, 2, 3]))],
        )?;
        let input_stream = Box::pin(RecordBatchStreamAdapter::new(
            addr_schema,
            futures::stream::once(async move { Ok(addr_batch) }),
        ));
        let input = Arc::new(OneShotExec::new(input_stream));
        let proj = ds.empty_projection().union_column("id", OnMissing::Error)?;
        let take_exec = TakeExec::try_new(ds, input, proj)?.unwrap();

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool.clone())
            .build_arc()?;
        let task_ctx = Arc::new(TaskContext::default().with_runtime(runtime));
        let stream = take_exec.execute(0, task_ctx)?;
        // After dropping `task_ctx`, `TakeStream` must still hold an `Arc<dyn MemoryPool>`
        // reference so spawned `map_batch` tasks retain admission leases until exit.
        assert!(
            Arc::strong_count(&pool) > 1,
            "TakeExec stream must retain TaskContext MemoryPool after task_ctx drops"
        );
        let batches: Vec<RecordBatch> = stream.try_collect().await?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 4);
        assert_eq!(
            Arc::strong_count(&pool),
            1,
            "TakeExec must release TaskContext MemoryPool once stream and spawned tasks exit"
        );
        Ok(())
    }

    #[test]
    fn test_output_arrow_schema_preserves_carried_view_in_partial_list_struct_projection() {
        let dataset_arrow = ArrowSchema::new(vec![Field::new(
            "items",
            DataType::List(Arc::new(Field::new(
                "item",
                DataType::Struct(Fields::from(vec![
                    Field::new("label", DataType::Utf8, true),
                    Field::new("extra", DataType::Int32, true),
                ])),
                true,
            ))),
            true,
        )]);
        let dataset_schema = Schema::try_from(&dataset_arrow).unwrap();

        let carried_label = Field::new("label", DataType::Utf8View, true).with_metadata(
            HashMap::from([("lance:field_id".to_string(), "2".to_string())]),
        );
        let input_schema = ArrowSchema::new(vec![Field::new(
            "items",
            DataType::List(Arc::new(Field::new(
                "item",
                DataType::Struct(Fields::from(vec![carried_label.clone()])),
                true,
            ))),
            true,
        )]);

        let requested_arrow = ArrowSchema::new(vec![Field::new(
            "items",
            DataType::List(Arc::new(Field::new(
                "item",
                DataType::Struct(Fields::from(vec![Field::new(
                    "extra",
                    DataType::Int32,
                    true,
                )])),
                true,
            ))),
            true,
        )]);
        let requested_schema = Schema::try_from(&requested_arrow).unwrap();
        let projection =
            Projection::from_schema(Arc::new(dataset_schema.clone()), &requested_schema).unwrap();

        let lance_output =
            TakeExec::calculate_output_schema(&dataset_schema, &input_schema, &projection);
        let out_arrow = TakeExec::output_arrow_schema(
            &dataset_schema,
            &input_schema,
            &projection,
            &lance_output,
        );

        let items = out_arrow.field_with_name("items").unwrap();
        let DataType::List(item_field) = items.data_type() else {
            panic!("expected List, got {:?}", items.data_type());
        };
        let DataType::Struct(children) = item_field.data_type() else {
            panic!("expected Struct item, got {:?}", item_field.data_type());
        };
        assert_eq!(children.len(), 2);
        assert_eq!(children[0].as_ref(), &carried_label);
        assert_eq!(children[1].name(), "extra");
        assert_eq!(children[1].data_type(), &DataType::Int32);
    }
}
