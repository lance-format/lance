// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Delivery of selected rows through the terminal projection read.

use std::collections::VecDeque;

use arrow_schema::DataType;

use super::budgeted::PreparedRowBatch;
use super::*;

/// Base per-chunk allocation overhead for trailing offset slots in variable-
/// width and list arrays.
fn field_base_overhead(data_type: &DataType) -> u64 {
    match data_type {
        DataType::Binary | DataType::Utf8 | DataType::List(_) => 4,
        DataType::LargeBinary | DataType::LargeUtf8 | DataType::LargeList(_) => 8,
        DataType::Struct(fields) => fields
            .iter()
            .map(|f| field_base_overhead(f.data_type()))
            .sum(),
        DataType::FixedSizeList(child, _) => field_base_overhead(child.data_type()),
        _ => 0,
    }
}

fn chunk_base_overhead(schema: &ArrowSchema) -> u64 {
    schema
        .fields()
        .iter()
        .map(|f| field_base_overhead(f.data_type()))
        .sum()
}

fn child_bytes_per_elem(child: &dyn Array) -> u64 {
    if let Some(bw) = child.data_type().byte_width_opt() {
        return bw as u64;
    }
    if matches!(child.data_type(), DataType::Boolean) {
        return 1;
    }
    (child.get_array_memory_size() as u64)
        .div_ceil(child.len().max(1) as u64)
        .max(1)
}

fn child_slice_bytes(child: &dyn Array, start: usize, end: usize) -> u64 {
    if start >= end {
        return 0;
    }
    let count = (end - start) as u64;
    if let Some(bw) = child.data_type().byte_width_opt() {
        return count.saturating_mul(bw as u64);
    }
    match child.data_type() {
        DataType::Boolean => count,
        DataType::Binary => {
            let offsets = child.as_binary::<i32>().value_offsets();
            let payload = (offsets[end] - offsets[start]).max(0) as u64;
            payload.saturating_add(count.saturating_mul(4))
        }
        DataType::Utf8 => {
            let offsets = child.as_string::<i32>().value_offsets();
            let payload = (offsets[end] - offsets[start]).max(0) as u64;
            payload.saturating_add(count.saturating_mul(4))
        }
        DataType::LargeBinary => {
            let offsets = child.as_binary::<i64>().value_offsets();
            let payload = (offsets[end] - offsets[start]).max(0) as u64;
            payload.saturating_add(count.saturating_mul(8))
        }
        DataType::LargeUtf8 => {
            let offsets = child.as_string::<i64>().value_offsets();
            let payload = (offsets[end] - offsets[start]).max(0) as u64;
            payload.saturating_add(count.saturating_mul(8))
        }
        _ => (start..end)
            .map(|i| array_row_take_bytes(child, i))
            .fold(0u64, u64::saturating_add),
    }
}

/// Conservative upper bound on the bytes Arrow `take` allocates for one output
/// row drawn from `array` at `row`, including `take_list`'s `MutableArrayData`
/// preallocation (`(child.len() / array.len()) * chunk_rows`).
fn array_row_take_bytes(array: &dyn Array, row: usize) -> u64 {
    match array.data_type() {
        DataType::Binary => (array.as_binary::<i32>().value_length(row) as u64).saturating_add(4),
        DataType::LargeBinary => {
            (array.as_binary::<i64>().value_length(row) as u64).saturating_add(8)
        }
        DataType::Utf8 => (array.as_string::<i32>().value_length(row) as u64).saturating_add(4),
        DataType::LargeUtf8 => {
            (array.as_string::<i64>().value_length(row) as u64).saturating_add(8)
        }
        DataType::BinaryView | DataType::Utf8View => 16,
        DataType::Boolean => 1,
        DataType::FixedSizeBinary(w) => *w as u64,
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let start = offsets[row] as usize;
            let end = offsets[row + 1] as usize;
            let child = list.values();
            let exact_child = child_slice_bytes(child.as_ref(), start, end);
            let prealloc_elems = child.len().checked_div(list.len()).unwrap_or(0) as u64;
            let prealloc_nulls = if child.null_count() > 0 {
                prealloc_elems.div_ceil(8)
            } else {
                0
            };
            let prealloc_child = prealloc_elems
                .saturating_mul(child_bytes_per_elem(child.as_ref()))
                .saturating_add(prealloc_nulls);
            4u64.saturating_add(exact_child.max(prealloc_child))
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let start = offsets[row] as usize;
            let end = offsets[row + 1] as usize;
            let child = list.values();
            let exact_child = child_slice_bytes(child.as_ref(), start, end);
            let prealloc_elems = child.len().checked_div(list.len()).unwrap_or(0) as u64;
            let prealloc_nulls = if child.null_count() > 0 {
                prealloc_elems.div_ceil(8)
            } else {
                0
            };
            let prealloc_child = prealloc_elems
                .saturating_mul(child_bytes_per_elem(child.as_ref()))
                .saturating_add(prealloc_nulls);
            8u64.saturating_add(exact_child.max(prealloc_child))
        }
        DataType::FixedSizeList(_, len) => {
            let fsl = array.as_fixed_size_list();
            let len = *len as usize;
            let start = row * len;
            child_slice_bytes(fsl.values().as_ref(), start, start + len)
        }
        DataType::Struct(_) => array
            .as_struct()
            .columns()
            .iter()
            .map(|c| array_row_take_bytes(c.as_ref(), row))
            .fold(0u64, u64::saturating_add),
        DataType::Dictionary(key_type, _) => key_type.byte_width_opt().unwrap_or(4) as u64,
        dt => dt.byte_width_opt().map_or_else(
            || (array.get_array_memory_size() as u64).div_ceil(array.len().max(1) as u64),
            |bw| bw as u64,
        ),
    }
}

fn record_batch_row_bytes(batch: &RecordBatch, row: usize) -> u64 {
    batch
        .columns()
        .iter()
        .map(|col| array_row_take_bytes(col.as_ref(), row))
        .fold(0u64, u64::saturating_add)
}

struct ChunkGatherState {
    row_stream: Arc<RowStreamRead>,
    scan_budget: ScanBudget,
    read_data: Option<MaterializedBlobBatch>,
    unique_fetched_bytes: u64,
    new_fields_data: Option<RecordBatch>,
    carried_data: Option<RecordBatch>,
    all_indices: Vec<u32>,
    chunks: VecDeque<(Range<usize>, u64)>,
    total_chunks: usize,
    batch_size_bytes: Option<u64>,
    pending_splits: VecDeque<MaterializedBlobBatch>,
}

#[cfg(test)]
impl FilteredReadOptions {
    pub(crate) fn with_gather_probe(mut self, probe: Arc<GatherProbe>) -> Self {
        self.gather_probe = Some(probe);
        self
    }
}

impl RowStreamRead {
    pub(super) async fn execute_batch(
        self: Arc<Self>,
        batch: RecordBatch,
        batch_index: u32,
        admission: crate::dataset::blob::BlobMaterializationAdmission,
        decode_parallelism: usize,
    ) -> DataFusionResult<Vec<MaterializedBlobBatch>> {
        if batch.num_rows() == 0 {
            return Ok(vec![MaterializedBlobBatch::unreserved(
                RecordBatch::new_empty(self.output_schema.clone()),
            )]);
        }
        let (internal_plan, options) = self.plan_batch(self.key_array(&batch, "input")?).await?;
        let read = self.planned_read(internal_plan, options, batch_index)?;
        let output_schema = read.output_schema.clone();
        let read_batches = read.collect_all(decode_parallelism).await?;
        drop(read);
        let read_data = MaterializedBlobBatch::concat(&output_schema, read_batches)?;
        let attached = self.attach_columns(batch, read_data)?;
        let batch_size_bytes = self
            .source
            .read_options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let result = if let Some(output_schema) = &self.source.materialization_output_schema {
            let (batch, reservations) = attached.into_parts();
            reservations.into_iter().fold(
                crate::dataset::blob::materialize_blob_v2_binary_batch_with_admission(
                    &self.dataset,
                    output_schema,
                    batch,
                    &self.materialization_context,
                    admission,
                )
                .await?,
                MaterializedBlobBatch::with_reservation,
            )
        } else {
            drop(admission);
            attached
        };
        if let Some(budget) = batch_size_bytes {
            Ok(result.split_by_bytes((budget * 2) as usize)?)
        } else {
            Ok(vec![result])
        }
    }

    /// Reads a prepared batch under `unit_admission` (and optional parent
    /// `probe`), drops the raw-page reservation immediately once decoded, and
    /// streams gathered output batches lazily (bounded to `unit_bytes` per
    /// gather call when keys repeat).
    async fn execute_prepared_batch(
        self: Arc<Self>,
        prepared: PreparedRowBatch,
        unit_admission: UnitAdmission,
        decode_parallelism: usize,
    ) -> DataFusionResult<BoxStream<'static, DataFusionResult<MaterializedBlobBatch>>> {
        if prepared.batch.num_rows() == 0 || prepared.fragments.is_empty() {
            drop(prepared.probe);
            drop(unit_admission);
            return Ok(
                futures::stream::iter(vec![Ok(MaterializedBlobBatch::unreserved(
                    RecordBatch::new_empty(self.output_schema.clone()),
                ))])
                .boxed(),
            );
        }
        let task_stream = FilteredReadStream::budgeted_prepared_whole_read_stream(
            prepared.fragments,
            prepared.rows,
            prepared.estimate,
            unit_admission,
            prepared.probe,
        );
        #[cfg(test)]
        let task_stream = match prepared.decode_probe {
            Some(probe) => task_stream
                .map_ok(move |task| probe.clone().observe(task))
                .boxed(),
            None => task_stream,
        };
        let read_batches: Vec<MaterializedBlobBatch> = task_stream
            .try_buffered(decode_parallelism)
            .map_err(DataFusionError::from)
            .try_concat()
            .await?;
        let read_data = MaterializedBlobBatch::concat(&prepared.output_schema, read_batches)?;
        self.attach_columns_stream(prepared.batch, read_data, prepared.max_multiplicity)
    }

    async fn finalize_attached_batch(
        &self,
        attached: MaterializedBlobBatch,
        batch_size_bytes: Option<u64>,
    ) -> DataFusionResult<Vec<MaterializedBlobBatch>> {
        let result = if let Some(output_schema) = &self.source.materialization_output_schema {
            let admission = self.materialization_context.admission(
                self.scan_budget
                    .as_ref()
                    .map(|scan_budget| scan_budget.payload_reader().admission()),
            );
            let (batch, reservations) = attached.into_parts();
            reservations.into_iter().fold(
                crate::dataset::blob::materialize_blob_v2_binary_batch_with_admission(
                    &self.dataset,
                    output_schema,
                    batch,
                    &self.materialization_context,
                    admission,
                )
                .await?,
                MaterializedBlobBatch::with_reservation,
            )
        } else {
            attached
        };
        if let Some(budget) = batch_size_bytes {
            Ok(result.split_by_bytes((budget * 2) as usize)?)
        } else {
            Ok(vec![result])
        }
    }

    /// Streams gathered output batches. When keys repeat under a read memory
    /// budget, partitions the gather into contiguous chunks sized from exact
    /// decoded per-row byte widths (`<= unit_bytes`, including Arrow `take`
    /// offset and `take_list` capacity preallocations) and gathers each chunk
    /// lazily only when polled.
    fn attach_columns_stream(
        self: Arc<Self>,
        batch: RecordBatch,
        read_data: MaterializedBlobBatch,
        max_multiplicity: u64,
    ) -> DataFusionResult<BoxStream<'static, DataFusionResult<MaterializedBlobBatch>>> {
        let batch_size_bytes = self
            .source
            .read_options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let Some(scan_budget) = self.scan_budget.clone().filter(|_| max_multiplicity > 1) else {
            let attached = self.attach_columns(batch, read_data)?;
            let this = self;
            return Ok(futures::stream::once(async move {
                let parts = this
                    .finalize_attached_batch(attached, batch_size_bytes)
                    .await?;
                Ok::<_, DataFusionError>(futures::stream::iter(parts.into_iter().map(Ok)))
            })
            .try_flatten()
            .boxed());
        };

        let _compute_timer = self.baseline_metrics.elapsed_compute().timer();
        let keys = self.key_array(&batch, "input")?;
        let read_keys = self.key_array(read_data.batch(), "read")?;
        let key_to_index: HashMap<u64, u32> = read_keys
            .values()
            .iter()
            .enumerate()
            .map(|(index, key)| (*key, index as u32))
            .collect();
        let (batch, keys) = if keys.null_count() > 0
            || keys
                .values()
                .iter()
                .any(|key| !key_to_index.contains_key(key))
        {
            let matched: BooleanArray = keys
                .iter()
                .map(|key| key.map(|key| key_to_index.contains_key(&key)))
                .collect();
            let filtered_keys = arrow::compute::filter(keys, &matched)?
                .as_primitive::<UInt64Type>()
                .clone();
            (
                arrow::compute::filter_record_batch(&batch, &matched)?,
                filtered_keys,
            )
        } else {
            let cloned_keys = keys.clone();
            (batch, cloned_keys)
        };
        if batch.num_rows() == 0 {
            drop(read_data);
            return Ok(
                futures::stream::iter(vec![Ok(MaterializedBlobBatch::unreserved(
                    RecordBatch::new_empty(self.output_schema.clone()),
                ))])
                .boxed(),
            );
        }

        let new_fields_data = read_data
            .batch()
            .project_by_schema(&self.source.new_fields_schema)?;
        let unique_fetched_bytes = new_fields_data.get_array_memory_size() as u64;
        let carried_data = batch.project_by_schema(&self.carried_schema)?;
        let all_indices: Vec<u32> = keys.values().iter().map(|key| key_to_index[key]).collect();

        let unit_bytes = scan_budget.unit_bytes().max(1);
        let base_bytes = chunk_base_overhead(new_fields_data.schema().as_ref());
        let nullable_cols = new_fields_data
            .schema()
            .fields()
            .iter()
            .filter(|f| f.is_nullable())
            .count() as u64;
        let unique_row_bytes: Vec<u64> = (0..new_fields_data.num_rows())
            .map(|row| record_batch_row_bytes(&new_fields_data, row))
            .collect();

        let mut chunks = VecDeque::new();
        let mut start = 0usize;
        while start < all_indices.len() {
            let mut end = start;
            let mut sum_bytes = 0u64;
            let mut chunk_est = base_bytes;
            while end < all_indices.len() {
                let u = all_indices[end] as usize;
                let row_bytes = unique_row_bytes[u];
                let next_len = (end - start + 1) as u64;
                let null_bytes = nullable_cols.saturating_mul(next_len.div_ceil(8));
                let next_total = base_bytes
                    .saturating_add(sum_bytes)
                    .saturating_add(row_bytes)
                    .saturating_add(null_bytes);
                if end > start && next_total > unit_bytes {
                    break;
                }
                sum_bytes = sum_bytes.saturating_add(row_bytes);
                chunk_est = next_total;
                end += 1;
            }
            chunks.push_back((start..end, chunk_est));
            start = end;
        }
        let total_chunks = chunks.len();
        drop(_compute_timer);

        let state = ChunkGatherState {
            row_stream: self,
            scan_budget,
            read_data: Some(read_data),
            unique_fetched_bytes,
            new_fields_data: Some(new_fields_data),
            carried_data: Some(carried_data),
            all_indices,
            chunks,
            total_chunks,
            batch_size_bytes,
            pending_splits: VecDeque::new(),
        };
        Ok(futures::stream::try_unfold(state, |mut st| async move {
            loop {
                if let Some(next_batch) = st.pending_splits.pop_front() {
                    return Ok::<_, DataFusionError>(Some((next_batch, st)));
                }
                let Some((range, est_alloc_bytes)) = st.chunks.pop_front() else {
                    return Ok(None);
                };
                let is_last = st.chunks.is_empty();
                let chunk_indices =
                    UInt32Array::from_iter_values(st.all_indices[range.clone()].iter().copied());
                let taken = {
                    let new_fields_data = st
                        .new_fields_data
                        .as_ref()
                        .expect("chunk gather holds new_fields_data until final chunk");
                    arrow_select::take::take_record_batch(new_fields_data, &chunk_indices)?
                };
                let taken_bytes = taken.get_array_memory_size() as u64;
                #[cfg(test)]
                if let Some(probe) = &st.row_stream.source.read_options.gather_probe {
                    probe.record(chunk_indices.len(), est_alloc_bytes, taken_bytes);
                }
                #[cfg(not(test))]
                let _ = est_alloc_bytes;
                let carried_slice = st
                    .carried_data
                    .as_ref()
                    .expect("chunk gather holds carried_data until final chunk")
                    .slice(range.start, range.len());
                let merged = carried_slice.merge_with_schema(
                    &taken,
                    st.row_stream.source.intermediate_output_schema.as_ref(),
                )?;
                if is_last {
                    // Release decoded source buffers as soon as the final chunk
                    // has been gathered so physical buffer release matches the
                    // budget release below.
                    st.new_fields_data = None;
                    st.carried_data = None;
                }
                let attached = if st.total_chunks == 1 {
                    let read_data = st.read_data.take().expect("single chunk holds read_data");
                    let growth = taken_bytes.saturating_sub(st.unique_fetched_bytes);
                    let copies = (growth > 0).then(|| st.scan_budget.charge(growth));
                    let attached = read_data.with_batch(merged);
                    match copies {
                        Some(copies) => attached.with_reservation(Arc::new(copies)),
                        None => attached,
                    }
                } else {
                    let chunk_reservation = st.scan_budget.charge(taken_bytes);
                    if is_last {
                        // Release unique decoded rows as soon as the final chunk
                        // has been gathered.
                        st.read_data = None;
                    }
                    MaterializedBlobBatch::unreserved(merged)
                        .with_reservation(Arc::new(chunk_reservation))
                };
                let parts = st
                    .row_stream
                    .finalize_attached_batch(attached, st.batch_size_bytes)
                    .await?;
                st.pending_splits.extend(parts);
            }
        })
        .boxed())
    }

    async fn unordered_prepared_batch(
        self: Arc<Self>,
        prepared: PreparedRowBatch,
        unit_admission: UnitAdmission,
        decode_parallelism: usize,
    ) -> DataFusionResult<BoxStream<'static, DataFusionResult<MaterializedBlobBatch>>> {
        if prepared.batch.num_rows() == 0 || prepared.fragments.is_empty() {
            drop(prepared.probe);
            drop(unit_admission);
            return Ok(futures::stream::empty().boxed());
        }
        let keys = self.key_array(&prepared.batch, "input")?;
        let positions: HashMap<u64, u32> = keys
            .iter()
            .enumerate()
            .filter_map(|(i, key)| key.map(|key| (key, i as u32)))
            .collect();
        if prepared.max_multiplicity > 1 || positions.len() != keys.len() - keys.null_count() {
            return self
                .execute_prepared_batch(prepared, unit_admission, decode_parallelism)
                .await;
        }
        let carried = prepared
            .batch
            .project_by_schema(self.carried_schema.as_ref())?;
        let budget = self
            .source
            .read_options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let task_stream = FilteredReadStream::budgeted_prepared_whole_read_stream(
            prepared.fragments,
            prepared.rows,
            prepared.estimate,
            unit_admission,
            prepared.probe,
        );
        #[cfg(test)]
        let task_stream = match prepared.decode_probe {
            Some(probe) => task_stream
                .map_ok(move |task| probe.clone().observe(task))
                .boxed(),
            None => task_stream,
        };
        Ok(task_stream
            .try_buffered(decode_parallelism)
            .map_err(DataFusionError::from)
            .map_ok(|parts| futures::stream::iter(parts.into_iter().map(Ok::<_, DataFusionError>)))
            .try_flatten()
            .and_then(move |part| {
                let result = (|| {
                    let read_keys = self.key_array(part.batch(), "read")?;
                    let indices = read_keys
                        .values()
                        .iter()
                        .map(|key| {
                            positions.get(key).copied().ok_or_else(|| {
                                DataFusionError::Internal(format!(
                                    "row-stream read returned unrequested key {key}"
                                ))
                            })
                        })
                        .collect::<DataFusionResult<Vec<_>>>()?;
                    let payload = part
                        .batch()
                        .project_by_schema(self.source.new_fields_schema.as_ref())?;
                    let merged = if carried.num_columns() == 0 {
                        RecordBatch::try_new_with_options(
                            self.output_schema.clone(),
                            payload.columns().to_vec(),
                            &RecordBatchOptions::new().with_row_count(Some(payload.num_rows())),
                        )?
                    } else {
                        let carried = arrow_select::take::take_record_batch(
                            &carried,
                            &UInt32Array::from(indices),
                        )?;
                        carried.merge_with_schema(&payload, self.output_schema.as_ref())?
                    };
                    let output = part.with_batch(merged);
                    if let Some(budget) = budget {
                        Ok(output.split_by_bytes((budget * 2) as usize)?)
                    } else {
                        Ok(vec![output])
                    }
                })();
                future::ready(result)
            })
            .map_ok(|parts| futures::stream::iter(parts.into_iter().map(Ok)))
            .try_flatten()
            .boxed())
    }

    /// For unique selected keys, gather the carried columns into the storage
    /// batch's order. Each decoded payload batch passes through independently.
    /// Repeated keys (e.g. list-element hits) use occurrence-aware expansion.
    async fn unordered_batch(
        self: Arc<Self>,
        batch: RecordBatch,
        batch_index: u32,
        decode_parallelism: usize,
    ) -> DataFusionResult<BoxStream<'static, DataFusionResult<MaterializedBlobBatch>>> {
        let keys = self.key_array(&batch, "input")?;
        let positions: HashMap<u64, u32> = keys
            .iter()
            .enumerate()
            .filter_map(|(i, key)| key.map(|key| (key, i as u32)))
            .collect();
        if positions.len() != keys.len() - keys.null_count() {
            let admission = self.materialization_context.admission(None);
            let batches = self
                .execute_batch(batch, batch_index, admission, decode_parallelism)
                .await?;
            return Ok(futures::stream::iter(batches.into_iter().map(Ok)).boxed());
        }

        let (plan, options) = self.plan_batch(keys).await?;
        let read = self.planned_read(plan, options, batch_index)?;
        let carried = batch.project_by_schema(self.carried_schema.as_ref())?;
        let budget = self
            .source
            .read_options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let tasks = futures::stream::unfold(read, |read| async move {
            let item = read.task_stream.lock().await.next().await?;
            Some((item, read))
        });
        Ok(tasks
            .try_buffered(decode_parallelism)
            .map_err(DataFusionError::from)
            .map_ok(|parts| futures::stream::iter(parts.into_iter().map(Ok::<_, DataFusionError>)))
            .try_flatten()
            .and_then(move |part| {
                let result = (|| {
                    let read_keys = self.key_array(part.batch(), "read")?;
                    let indices = read_keys
                        .values()
                        .iter()
                        .map(|key| {
                            positions.get(key).copied().ok_or_else(|| {
                                DataFusionError::Internal(format!(
                                    "row-stream read returned unrequested key {key}"
                                ))
                            })
                        })
                        .collect::<DataFusionResult<Vec<_>>>()?;
                    let payload = part
                        .batch()
                        .project_by_schema(self.source.new_fields_schema.as_ref())?;
                    let merged = if carried.num_columns() == 0 {
                        RecordBatch::try_new_with_options(
                            self.output_schema.clone(),
                            payload.columns().to_vec(),
                            &RecordBatchOptions::new().with_row_count(Some(payload.num_rows())),
                        )?
                    } else {
                        let carried = arrow_select::take::take_record_batch(
                            &carried,
                            &UInt32Array::from(indices),
                        )?;
                        carried.merge_with_schema(&payload, self.output_schema.as_ref())?
                    };
                    let output = part.with_batch(merged);
                    if let Some(budget) = budget {
                        Ok(output.split_by_bytes((budget * 2) as usize)?)
                    } else {
                        Ok(vec![output])
                    }
                })();
                future::ready(result)
            })
            .map_ok(|parts| futures::stream::iter(parts.into_iter().map(Ok)))
            .try_flatten()
            .boxed())
    }

    pub(super) fn apply(
        self: Arc<Self>,
        input: SendableRecordBatchStream,
        fixed_row_limit: Option<usize>,
    ) -> impl Stream<Item = DataFusionResult<RecordBatch>> {
        let batch_target_rows = self
            .source
            .read_options
            .batch_size
            .map(|batch_size| batch_size as usize)
            .unwrap_or_else(|| get_default_batch_size().unwrap_or(BATCH_SIZE_FALLBACK));
        let on_result = self.clone();
        let on_done = self.clone();
        // Bound the number of input keys before fetching and concatenating their
        // columns. A row-only coalescer passes large input batches through whole.
        // A large scattered list of narrow winners can keep many wide decoder
        // allocations active. Group only the selected keys by physical address;
        // the join still carries every occurrence's score and metadata.
        let options = &self.source.read_options;
        let storage_key = if self
            .source
            .plan
            .schema()
            .column_with_name(ROW_ADDR)
            .is_some()
        {
            Some(ROW_ADDR)
        } else if !self.dataset.manifest.uses_stable_row_ids() {
            Some(ROW_ID)
        } else {
            None
        };
        let key_window = fixed_row_limit
            .filter(|&rows| {
                rows < batch_target_rows && options.selected_page_rows.is_some_and(|k| k > rows)
            })
            .and_then(|_| {
                let key_schema = input.schema();
                if !key_schema
                    .fields()
                    .iter()
                    .all(|field| schema_fixes_width(field.data_type()))
                {
                    return None;
                }
                let width = estimated_bytes_per_row(
                    key_schema.as_ref(),
                    self.dataset.schema(),
                    &MeasuredWidths::default(),
                )?;
                let budget = options.file_reader_options.as_ref()?.batch_size_bytes?;
                // One input copy, the permutation vector and one permuted copy.
                let per_key = 2.0 * width + std::mem::size_of::<u32>() as f64;
                Some(((budget as f64 / per_key) as usize).clamp(1, u32::MAX as usize))
            });
        let layout = key_window.zip(storage_key);
        let input = if let Some((window, name)) = layout {
            let schema = input.schema();
            let grouped = StrictBatchSizeStream::new(input, window).and_then(move |batch| {
                future::ready((|| {
                    let keys = batch.column_by_name(name).ok_or_else(|| {
                        DataFusionError::Internal(format!("missing physical take key {name}"))
                    })?;
                    let order = arrow::compute::sort_to_indices(keys, None, None)?;
                    Ok(arrow_select::take::take_record_batch(&batch, &order)?)
                })())
            });
            Box::pin(RecordBatchStreamAdapter::new(schema, grouped)) as SendableRecordBatchStream
        } else {
            input
        };
        // The decoder, storage and Arrow output can simultaneously own wide
        // buffers. Spend a fraction of the existing byte target on each
        // physical run, and finish it before allocating for the next.
        let fixed_row_limit = if layout.is_some() {
            fixed_row_limit.map(|n| (n / 8).max(1))
        } else {
            fixed_row_limit
        };
        let batches: BoxStream<'static, DataFusionResult<MaterializedBlobBatch>> =
            if let Some(scan_budget) = self.scan_budget.clone() {
                let effective_target = fixed_row_limit
                    .filter(|&rows| rows < batch_target_rows)
                    .unwrap_or(batch_target_rows);
                let prepared = self.clone().budgeted_prepared_batches(
                    input,
                    effective_target,
                    scan_budget.clone(),
                );
                if self.source.read_options.unordered_row_stream
                    && self.source.materialization_output_schema.is_none()
                {
                    let (active_batches, decode_parallelism) = if layout.is_some() {
                        (1, 1)
                    } else {
                        (ROW_STREAM_CONCURRENT_BATCHES, self.decode_parallelism())
                    };
                    prepared
                        .map(move |prepared| {
                            let this = self.clone();
                            let unit_admission = scan_budget.admission();
                            futures::stream::once(async move {
                                this.unordered_prepared_batch(
                                    prepared?,
                                    unit_admission,
                                    decode_parallelism,
                                )
                                .await
                            })
                            .try_flatten()
                            .boxed()
                        })
                        .flatten_unordered(active_batches)
                        .boxed()
                } else {
                    prepared
                        .map(move |prepared| {
                            let prepared = prepared?;
                            let this = self.clone();
                            let unit_admission = scan_budget.admission();
                            let decode_parallelism = this.decode_parallelism();
                            DataFusionResult::Ok(
                                SpawnedTask::spawn(capture_compute_concurrency(
                                    this.execute_prepared_batch(
                                        prepared,
                                        unit_admission,
                                        decode_parallelism,
                                    )
                                    .in_current_span(),
                                ))
                                .map(|res| match res {
                                    Ok(result) => result,
                                    Err(join_error) => {
                                        Err(DataFusionError::External(Box::new(join_error)))
                                    }
                                }),
                            )
                        })
                        .boxed()
                        .try_buffered(ROW_STREAM_CONCURRENT_BATCHES)
                        .try_flatten()
                        .boxed()
                }
            } else {
                let batches =
                    if let Some(rows) = fixed_row_limit.filter(|&rows| rows < batch_target_rows) {
                        StrictBatchSizeStream::new(input, rows).left_stream()
                    } else {
                        coalesce_batches(input, batch_target_rows).right_stream()
                    };
                if self.source.read_options.unordered_row_stream
                    && self.source.materialization_output_schema.is_none()
                {
                    let (active_batches, decode_parallelism) = if layout.is_some() {
                        (1, 1)
                    } else {
                        (ROW_STREAM_CONCURRENT_BATCHES, self.decode_parallelism())
                    };
                    batches
                        .enumerate()
                        .map(move |(i, batch)| {
                            let this = self.clone();
                            futures::stream::once(async move {
                                this.unordered_batch(batch?, i as u32, decode_parallelism)
                                    .await
                            })
                            .try_flatten()
                            .boxed()
                        })
                        .flatten_unordered(active_batches)
                        .boxed()
                } else {
                    batches
                        .enumerate()
                        .map(move |(batch_index, batch)| {
                            let batch = batch?;
                            let this = self.clone();
                            let admission = this.materialization_context.admission(None);
                            let decode_parallelism = this.decode_parallelism();
                            DataFusionResult::Ok(
                                // SpawnedTask aborts on drop: cancelling the query
                                // cancels in-flight batches
                                SpawnedTask::spawn(capture_compute_concurrency(
                                    this.execute_batch(
                                        batch,
                                        batch_index as u32,
                                        admission,
                                        decode_parallelism,
                                    )
                                    .in_current_span(),
                                ))
                                .map(|res| match res {
                                    Ok(result) => result,
                                    Err(join_error) => {
                                        Err(DataFusionError::External(Box::new(join_error)))
                                    }
                                }),
                            )
                        })
                        .boxed()
                        .try_buffered(ROW_STREAM_CONCURRENT_BATCHES)
                        .map_ok(|batches| futures::stream::iter(batches.into_iter().map(Ok)))
                        .try_flatten()
                        .boxed()
                }
            };
        batches
            .map_ok(MaterializedBlobBatch::into_batch)
            .map(move |result| {
                on_result
                    .global_metrics
                    .io_metrics
                    .record(&on_result.scan_scheduler);
                match on_result
                    .baseline_metrics
                    .record_poll(Poll::Ready(Some(result)))
                {
                    Poll::Ready(Some(result)) => result,
                    _ => unreachable!("record_poll returned a different poll state"),
                }
            })
            .finally(move || {
                on_done.baseline_metrics.done();
                on_done
                    .global_metrics
                    .io_metrics
                    .record(&on_done.scan_scheduler);
            })
    }
}

/// Counts futures actually under poll at the storage/decode boundary. The
/// yield lets eligible sibling tasks start even on an in-memory fixture.
#[cfg(test)]
#[derive(Debug, Default)]
pub(super) struct DecodeProbe {
    active: AtomicUsize,
    peak: AtomicUsize,
    polls: AtomicUsize,
}

#[cfg(test)]
impl DecodeProbe {
    pub(super) fn observe(
        self: Arc<Self>,
        task: MaterializedReadBatchesFut,
    ) -> MaterializedReadBatchesFut {
        async move {
            self.polls.fetch_add(1, Ordering::Relaxed);
            let active = self.active.fetch_add(1, Ordering::Relaxed) + 1;
            self.peak.fetch_max(active, Ordering::Relaxed);
            tokio::task::yield_now().await;
            let result = task.await;
            self.active.fetch_sub(1, Ordering::Relaxed);
            result
        }
        .boxed()
    }
}

/// Records each `take_record_batch` invocation in budgeted chunked gather so
/// tests can verify per-gather row/byte bounds and lazy polling directly.
#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct GatherProbe {
    calls: Mutex<Vec<(usize, u64, u64)>>,
}

#[cfg(test)]
impl GatherProbe {
    pub(super) fn record(&self, rows: usize, estimated_alloc_bytes: u64, actual_bytes: u64) {
        self.calls
            .lock()
            .unwrap()
            .push((rows, estimated_alloc_bytes, actual_bytes));
    }

    pub(crate) fn snapshot(&self) -> Vec<(usize, u64, u64)> {
        self.calls.lock().unwrap().clone()
    }
}

#[cfg(test)]
mod tests;
