// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Delivery of selected rows through the terminal projection read.

use std::collections::VecDeque;
#[cfg(test)]
use std::sync::atomic::AtomicU64;

use arrow_schema::DataType;

use super::budgeted::PreparedRowBatch;
use super::*;

/// Round a byte size up to Arrow's 64-byte `MutableBuffer` alignment boundary.
fn round_up_64(bytes: u64) -> u64 {
    bytes.saturating_add(63) & !63
}

/// Base per-chunk allocation overhead for trailing offset slots in non-list
/// variable-width arrays (List/LargeList/Map are tracked per-column in
/// `ListTakeColumn` to model Arrow `take_list` preallocation and doubling).
fn field_base_overhead(data_type: &DataType) -> u64 {
    match data_type {
        DataType::Binary | DataType::Utf8 => 4,
        DataType::LargeBinary | DataType::LargeUtf8 => 8,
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

/// Summarizes `MutableArrayData::new` preallocation parameters for a list/map
/// child array: `(fixed_bytes_per_elem, base_fixed_bytes, null_bitmap_count, var_buffer_count)`.
fn mutable_child_layout(child: &dyn Array, parent_use_nulls: bool) -> (u64, u64, u64, u64) {
    let use_nulls = parent_use_nulls || child.null_count() > 0;
    let self_null = u64::from(use_nulls);
    if let Some(bw) = child.data_type().byte_width_opt() {
        return (bw as u64, 0, self_null, 0);
    }
    match child.data_type() {
        DataType::Boolean => (1, 0, self_null, 0),
        DataType::Binary | DataType::Utf8 => (4, 4, self_null, 1),
        DataType::LargeBinary | DataType::LargeUtf8 => (8, 8, self_null, 1),
        DataType::BinaryView | DataType::Utf8View => (16, 0, self_null, 1),
        DataType::FixedSizeList(_, len) => {
            let fsl = child.as_fixed_size_list();
            let (cf, cb, cn, cv) = mutable_child_layout(fsl.values().as_ref(), use_nulls);
            (
                cf.saturating_mul(*len as u64),
                cb,
                self_null.saturating_add(cn),
                cv,
            )
        }
        DataType::Struct(_) => {
            let mut fixed = 0u64;
            let mut base = 0u64;
            let mut nulls = self_null;
            let mut vars = 0u64;
            for col in child.as_struct().columns() {
                let (cf, cb, cn, cv) = mutable_child_layout(col.as_ref(), use_nulls);
                fixed = fixed.saturating_add(cf);
                base = base.saturating_add(cb);
                nulls = nulls.saturating_add(cn);
                vars = vars.saturating_add(cv);
            }
            (fixed, base, nulls, vars)
        }
        DataType::List(_) | DataType::Map(_, _) => (4, 4, self_null, 1),
        DataType::LargeList(_) => (8, 8, self_null, 1),
        _ => (
            (child.get_array_memory_size() as u64)
                .div_ceil(child.len().max(1) as u64)
                .max(1),
            0,
            self_null,
            1,
        ),
    }
}

/// Computes `(fixed_or_offset_bytes, var_or_nested_bytes)` copied from
/// `child[start..end]` by `MutableArrayData::try_extend`.
fn mutable_child_slice_bytes(child: &dyn Array, start: usize, end: usize) -> (u64, u64) {
    if start >= end {
        return (0, 0);
    }
    let count = (end - start) as u64;
    if let Some(bw) = child.data_type().byte_width_opt() {
        return (count.saturating_mul(bw as u64), 0);
    }
    match child.data_type() {
        DataType::Boolean => (count, 0),
        DataType::Binary => {
            let offsets = child.as_binary::<i32>().value_offsets();
            let payload = (offsets[end] - offsets[start]).max(0) as u64;
            (count.saturating_mul(4), payload)
        }
        DataType::Utf8 => {
            let offsets = child.as_string::<i32>().value_offsets();
            let payload = (offsets[end] - offsets[start]).max(0) as u64;
            (count.saturating_mul(4), payload)
        }
        DataType::LargeBinary => {
            let offsets = child.as_binary::<i64>().value_offsets();
            let payload = (offsets[end] - offsets[start]).max(0) as u64;
            (count.saturating_mul(8), payload)
        }
        DataType::LargeUtf8 => {
            let offsets = child.as_string::<i64>().value_offsets();
            let payload = (offsets[end] - offsets[start]).max(0) as u64;
            (count.saturating_mul(8), payload)
        }
        DataType::BinaryView | DataType::Utf8View => (count.saturating_mul(16), 0),
        DataType::FixedSizeList(_, len) => {
            let fsl = child.as_fixed_size_list();
            let len = *len as usize;
            mutable_child_slice_bytes(fsl.values().as_ref(), start * len, end * len)
        }
        DataType::Struct(_) => {
            let mut fixed = 0u64;
            let mut var = 0u64;
            for col in child.as_struct().columns() {
                let (cf, cv) = mutable_child_slice_bytes(col.as_ref(), start, end);
                fixed = fixed.saturating_add(cf);
                var = var.saturating_add(cv);
            }
            (fixed, var)
        }
        DataType::List(_) => {
            let list = child.as_list::<i32>();
            let offsets = list.value_offsets();
            let inner_start = offsets[start] as usize;
            let inner_end = offsets[end] as usize;
            let (ifixed, ivar) =
                mutable_child_slice_bytes(list.values().as_ref(), inner_start, inner_end);
            (count.saturating_mul(4), ifixed.saturating_add(ivar))
        }
        DataType::LargeList(_) => {
            let list = child.as_list::<i64>();
            let offsets = list.value_offsets();
            let inner_start = offsets[start] as usize;
            let inner_end = offsets[end] as usize;
            let (ifixed, ivar) =
                mutable_child_slice_bytes(list.values().as_ref(), inner_start, inner_end);
            (count.saturating_mul(8), ifixed.saturating_add(ivar))
        }
        DataType::Map(_, _) => {
            let map = child.as_map();
            let offsets = map.value_offsets();
            let inner_start = offsets[start] as usize;
            let inner_end = offsets[end] as usize;
            let (ifixed, ivar) = mutable_child_slice_bytes(map.entries(), inner_start, inner_end);
            (count.saturating_mul(4), ifixed.saturating_add(ivar))
        }
        _ => {
            let per_row = (child.get_array_memory_size() as u64)
                .div_ceil(child.len().max(1) as u64)
                .max(1);
            (0, count.saturating_mul(per_row))
        }
    }
}

/// Exact chunk-level estimator for one `List`, `LargeList`, or `Map` column
/// (including nested inside a `Struct`) taken via Arrow's `take_list`.
///
/// Models both `MutableArrayData::new`'s initial preallocation
/// (`(child.len() / source_rows) * chunk_rows`) and `MutableBuffer::reserve`'s
/// `2×` capacity doubling when appended child bytes exceed the initial capacity
/// (or when variable-width child buffers start at 0).
struct ListTakeColumn {
    offset_width: u64,
    init_elems_per_row: u64,
    fixed_per_elem: u64,
    base_fixed_bytes: u64,
    null_bitmap_count: u64,
    var_buffer_count: u64,
    row_elems: Vec<u64>,
    row_fixed_bytes: Vec<u64>,
    row_var_bytes: Vec<u64>,
}

impl ListTakeColumn {
    fn from_list_like(
        source_rows: usize,
        offset_width: u64,
        child: &dyn Array,
        mut row_range: impl FnMut(usize) -> Option<(usize, usize)>,
    ) -> Self {
        let init_elems_per_row = child.len().checked_div(source_rows).unwrap_or(0) as u64;
        let (fixed_per_elem, base_fixed_bytes, null_bitmap_count, var_buffer_count) =
            mutable_child_layout(child, child.null_count() > 0);
        let mut row_elems = Vec::with_capacity(source_rows);
        let mut row_fixed_bytes = Vec::with_capacity(source_rows);
        let mut row_var_bytes = Vec::with_capacity(source_rows);
        for row in 0..source_rows {
            if let Some((start, end)) = row_range(row) {
                let elems = end.saturating_sub(start) as u64;
                let (fixed, var) = mutable_child_slice_bytes(child, start, end);
                row_elems.push(elems);
                row_fixed_bytes.push(fixed);
                row_var_bytes.push(var);
            } else {
                row_elems.push(0);
                row_fixed_bytes.push(0);
                row_var_bytes.push(0);
            }
        }
        Self {
            offset_width,
            init_elems_per_row,
            fixed_per_elem,
            base_fixed_bytes,
            null_bitmap_count,
            var_buffer_count,
            row_elems,
            row_fixed_bytes,
            row_var_bytes,
        }
    }

    fn chunk_capacity_bytes(
        &self,
        chunk_rows: u64,
        chunk_elems: u64,
        chunk_fixed_bytes: u64,
        chunk_var_bytes: u64,
    ) -> u64 {
        let offsets_bytes = chunk_rows
            .saturating_add(1)
            .saturating_mul(self.offset_width);
        let init_elems = self.init_elems_per_row.saturating_mul(chunk_rows);
        let init_nulls = self
            .null_bitmap_count
            .saturating_mul(round_up_64(init_elems.div_ceil(8)));
        let init_fixed = round_up_64(
            init_elems
                .saturating_mul(self.fixed_per_elem)
                .saturating_add(self.base_fixed_bytes),
        )
        .saturating_add(init_nulls);
        let fixed_cap = if chunk_elems <= init_elems {
            init_fixed
        } else {
            let actual_nulls = self
                .null_bitmap_count
                .saturating_mul(round_up_64(chunk_elems.div_ceil(8)));
            let actual_fixed = round_up_64(chunk_fixed_bytes.saturating_add(self.base_fixed_bytes))
                .saturating_add(actual_nulls);
            init_fixed.max(actual_fixed.saturating_mul(2))
        };
        let var_cap = if chunk_var_bytes == 0 {
            0
        } else {
            round_up_64(chunk_var_bytes)
                .saturating_add(self.var_buffer_count.saturating_mul(64))
                .saturating_mul(2)
        };
        offsets_bytes
            .saturating_add(fixed_cap)
            .saturating_add(var_cap)
    }
}

fn collect_list_take_columns(array: &dyn Array, out: &mut Vec<ListTakeColumn>) {
    match array.data_type() {
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            out.push(ListTakeColumn::from_list_like(
                list.len(),
                4,
                list.values().as_ref(),
                |row| {
                    (!list.is_null(row)).then(|| (offsets[row] as usize, offsets[row + 1] as usize))
                },
            ));
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            out.push(ListTakeColumn::from_list_like(
                list.len(),
                8,
                list.values().as_ref(),
                |row| {
                    (!list.is_null(row)).then(|| (offsets[row] as usize, offsets[row + 1] as usize))
                },
            ));
        }
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            out.push(ListTakeColumn::from_list_like(
                map.len(),
                4,
                map.entries(),
                |row| {
                    (!map.is_null(row)).then(|| (offsets[row] as usize, offsets[row + 1] as usize))
                },
            ));
        }
        DataType::Struct(_) => {
            for col in array.as_struct().columns() {
                collect_list_take_columns(col.as_ref(), out);
            }
        }
        _ => {}
    }
}

/// Exact additive bytes Arrow `take` allocates for one output row of non-list
/// columns (List/LargeList/Map are handled by [`ListTakeColumn`]).
fn flat_array_row_take_bytes(array: &dyn Array, row: usize) -> u64 {
    match array.data_type() {
        DataType::List(_) | DataType::LargeList(_) | DataType::Map(_, _) => 0,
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
        DataType::FixedSizeList(_, len) => {
            let fsl = array.as_fixed_size_list();
            let len = *len as usize;
            let start = row * len;
            let (fixed, var) = mutable_child_slice_bytes(fsl.values().as_ref(), start, start + len);
            fixed.saturating_add(var)
        }
        DataType::Struct(_) => array
            .as_struct()
            .columns()
            .iter()
            .map(|c| flat_array_row_take_bytes(c.as_ref(), row))
            .fold(0u64, u64::saturating_add),
        DataType::Dictionary(key_type, _) => key_type.byte_width_opt().unwrap_or(4) as u64,
        dt => dt.byte_width_opt().map_or_else(
            || (array.get_array_memory_size() as u64).div_ceil(array.len().max(1) as u64),
            |bw| bw as u64,
        ),
    }
}

fn flat_record_batch_row_bytes(batch: &RecordBatch, row: usize) -> u64 {
    batch
        .columns()
        .iter()
        .map(|col| flat_array_row_take_bytes(col.as_ref(), row))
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
    #[cfg(test)]
    gather_id: u64,
    #[cfg(test)]
    next_chunk_index: usize,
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
        let unique_flat_row_bytes: Vec<u64> = (0..new_fields_data.num_rows())
            .map(|row| flat_record_batch_row_bytes(&new_fields_data, row))
            .collect();
        let mut list_cols = Vec::new();
        for col in new_fields_data.columns() {
            collect_list_take_columns(col.as_ref(), &mut list_cols);
        }

        let mut chunks = VecDeque::new();
        let mut list_acc = vec![(0u64, 0u64, 0u64); list_cols.len()];
        let mut start = 0usize;
        while start < all_indices.len() {
            let mut end = start;
            let mut sum_flat_bytes = 0u64;
            for acc in &mut list_acc {
                *acc = (0, 0, 0);
            }
            let mut chunk_est = base_bytes;
            while end < all_indices.len() {
                let u = all_indices[end] as usize;
                let row_flat_bytes = unique_flat_row_bytes[u];
                let next_len = (end - start + 1) as u64;
                let null_bytes = nullable_cols.saturating_mul(next_len.div_ceil(8));
                let mut list_bytes = 0u64;
                for (col, &(elems, fixed, var)) in list_cols.iter().zip(list_acc.iter()) {
                    let next_elems = elems.saturating_add(col.row_elems[u]);
                    let next_fixed = fixed.saturating_add(col.row_fixed_bytes[u]);
                    let next_var = var.saturating_add(col.row_var_bytes[u]);
                    list_bytes = list_bytes.saturating_add(
                        col.chunk_capacity_bytes(next_len, next_elems, next_fixed, next_var),
                    );
                }
                let next_total = base_bytes
                    .saturating_add(sum_flat_bytes)
                    .saturating_add(row_flat_bytes)
                    .saturating_add(null_bytes)
                    .saturating_add(list_bytes);
                if end > start && next_total > unit_bytes {
                    break;
                }
                sum_flat_bytes = sum_flat_bytes.saturating_add(row_flat_bytes);
                for (col, acc) in list_cols.iter().zip(list_acc.iter_mut()) {
                    acc.0 = acc.0.saturating_add(col.row_elems[u]);
                    acc.1 = acc.1.saturating_add(col.row_fixed_bytes[u]);
                    acc.2 = acc.2.saturating_add(col.row_var_bytes[u]);
                }
                chunk_est = next_total;
                end += 1;
            }
            chunks.push_back((start..end, chunk_est));
            start = end;
        }
        let total_chunks = chunks.len();
        #[cfg(test)]
        let gather_id = self
            .source
            .read_options
            .gather_probe
            .as_ref()
            .map_or(0, |probe| probe.next_gather_id());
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
            #[cfg(test)]
            gather_id,
            #[cfg(test)]
            next_chunk_index: 0,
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
                {
                    let chunk_idx = st.next_chunk_index;
                    st.next_chunk_index += 1;
                    if let Some(probe) = &st.row_stream.source.read_options.gather_probe {
                        probe.record(
                            st.gather_id,
                            chunk_idx,
                            chunk_indices.len(),
                            est_alloc_bytes,
                            taken_bytes,
                        );
                    }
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
/// tests can verify per-gather row/byte bounds, same-gather chunk identity,
/// and lazy polling directly.
#[cfg(test)]
#[derive(Debug, Default)]
pub struct GatherProbe {
    next_id: AtomicU64,
    calls: Mutex<Vec<GatherRecord>>,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatherRecord {
    pub gather_id: u64,
    pub chunk_index: usize,
    pub rows: usize,
    pub estimated_alloc_bytes: u64,
    pub actual_bytes: u64,
}

#[cfg(test)]
impl GatherProbe {
    pub(super) fn next_gather_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    pub(super) fn record(
        &self,
        gather_id: u64,
        chunk_index: usize,
        rows: usize,
        estimated_alloc_bytes: u64,
        actual_bytes: u64,
    ) {
        self.calls.lock().unwrap().push(GatherRecord {
            gather_id,
            chunk_index,
            rows,
            estimated_alloc_bytes,
            actual_bytes,
        });
    }

    pub fn snapshot(&self) -> Vec<GatherRecord> {
        self.calls.lock().unwrap().clone()
    }
}

#[cfg(test)]
mod tests;
