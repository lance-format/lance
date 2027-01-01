// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashSet, sync::Arc};

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{
    Array, ArrayRef, GenericListArray, OffsetSizeTrait, RecordBatch, StructArray,
    builder::LargeBinaryBuilder,
};
use arrow_buffer::{OffsetBuffer, ScalarBuffer};
use arrow_data::ArrayData;
use arrow_schema::{
    DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema, SchemaRef,
};
use bytes::Bytes;
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_arrow::ARROW_EXT_NAME_KEY;
use lance_io::read_budget::{Admission, Reservation};
use tokio::sync::Notify;

use super::execution::{BlobEntry, ReadBlobsExecution, execute_blob_entries_with_execution};
use super::locate::{BlobLocator, ExternalBlobSizes, StoredBlob, blob_version_from_descriptions};
use crate::Table;
use lance_core::datatypes::{BlobVersion, Field as LanceField, Schema};
use lance_core::{Error, ROW_ADDR, Result};

#[derive(Debug)]
pub(super) struct BlobMaterializationBudget {
    limit: u64,
    pub(super) state: std::sync::Mutex<BlobMaterializationBudgetState>,
    notify: Notify,
}

#[derive(Debug, Default)]
pub(super) struct BlobMaterializationBudgetState {
    pub(super) reserved: u64,
    next_ticket: u64,
    serving_ticket: u64,
    cancelled_tickets: HashSet<u64>,
    #[cfg(any(test, feature = "test-util"))]
    peak_reserved: u64,
}

impl BlobMaterializationBudgetState {
    fn skip_cancelled(&mut self) {
        while self.cancelled_tickets.remove(&self.serving_ticket) {
            self.serving_ticket = self.serving_ticket.wrapping_add(1);
        }
    }
}

impl BlobMaterializationBudget {
    fn admission(self: &Arc<Self>) -> BlobMaterializationAdmission {
        let ticket = {
            let mut state = self.state.lock().unwrap();
            let ticket = state.next_ticket;
            state.next_ticket = state.next_ticket.wrapping_add(1);
            ticket
        };
        BlobMaterializationAdmission {
            budget: Some(self.clone()),
            ticket,
            acquired: false,
            read_budget: None,
        }
    }

    #[cfg(test)]
    async fn reserve(self: &Arc<Self>, bytes: u64) -> BlobMaterializationReservation {
        self.admission().reserve_own(bytes).await.unwrap()
    }
}

pub struct BlobMaterializationAdmission {
    budget: Option<Arc<BlobMaterializationBudget>>,
    ticket: u64,
    acquired: bool,
    /// The payloads' place in line for the session's read memory budget,
    /// when the read is under one. The caller has already charged the input
    /// batch, so only the payloads are reserved here.
    read_budget: Option<Admission>,
}

impl BlobMaterializationAdmission {
    /// Waits for a materialized batch of `bytes` under the scan's own
    /// readahead limit, and for its `payload_bytes` under the session's read
    /// memory budget, whichever apply.
    async fn reserve(mut self, bytes: u64, payload_bytes: u64) -> Vec<Arc<dyn Send + Sync>> {
        let read_budget = self.read_budget.take();
        let mut reservations: Vec<Arc<dyn Send + Sync>> = Vec::new();
        if let Some(own) = self.reserve_own(bytes).await {
            reservations.push(Arc::new(own));
        }
        if let Some(admission) = read_budget {
            let reservation: Reservation = admission.reserve(payload_bytes).await;
            reservations.push(Arc::new(reservation));
        }
        reservations
    }

    async fn reserve_own(&mut self, bytes: u64) -> Option<BlobMaterializationReservation> {
        let Some(budget) = self.budget.clone() else {
            self.acquired = true;
            return None;
        };
        loop {
            let notified = budget.notify.notified();
            {
                let mut state = budget.state.lock().unwrap();
                let fits = bytes <= budget.limit.saturating_sub(state.reserved);
                let oversized_and_idle = state.reserved == 0 && bytes > budget.limit;
                if self.ticket == state.serving_ticket && (fits || oversized_and_idle) {
                    state.reserved = state.reserved.saturating_add(bytes);
                    #[cfg(any(test, feature = "test-util"))]
                    {
                        state.peak_reserved = state.peak_reserved.max(state.reserved);
                    }
                    state.serving_ticket = state.serving_ticket.wrapping_add(1);
                    state.skip_cancelled();
                    self.acquired = true;
                    let reservation = BlobMaterializationReservation {
                        budget: budget.clone(),
                        bytes,
                    };
                    drop(state);
                    budget.notify.notify_waiters();
                    return Some(reservation);
                }
            }
            notified.await;
        }
    }
}

impl Drop for BlobMaterializationAdmission {
    fn drop(&mut self) {
        let Some(budget) = &self.budget else {
            return;
        };
        if self.acquired {
            return;
        }
        let mut state = budget.state.lock().unwrap();
        if self.ticket >= state.serving_ticket {
            state.cancelled_tickets.insert(self.ticket);
            state.skip_cancelled();
        }
        drop(state);
        budget.notify.notify_waiters();
    }
}

#[derive(Debug)]
struct BlobMaterializationReservation {
    budget: Arc<BlobMaterializationBudget>,
    bytes: u64,
}

impl Drop for BlobMaterializationReservation {
    fn drop(&mut self) {
        let mut state = self.budget.state.lock().unwrap();
        state.reserved = state.reserved.saturating_sub(self.bytes);
        drop(state);
        self.budget.notify.notify_waiters();
    }
}

/// Shared state for asynchronously materializing blob v2 descriptor batches.
#[derive(Debug)]
pub struct BlobMaterializationContext {
    execution: Arc<ReadBlobsExecution>,
    pub(super) budget: Option<Arc<BlobMaterializationBudget>>,
}

impl BlobMaterializationContext {
    #[doc(hidden)]
    pub fn new(
        io_buffer_size_bytes: Option<u64>,
        materialization_readahead_bytes: Option<u64>,
    ) -> Arc<Self> {
        Arc::new(Self {
            execution: Arc::new(ReadBlobsExecution::new(io_buffer_size_bytes)),
            budget: materialization_readahead_bytes.map(|limit| {
                Arc::new(BlobMaterializationBudget {
                    limit,
                    state: std::sync::Mutex::new(BlobMaterializationBudgetState::default()),
                    notify: Notify::new(),
                })
            }),
        })
    }

    /// The next batch's place in line, under the session's read memory
    /// budget too when `read_budget` is given.
    #[doc(hidden)]
    pub fn admission(&self, read_budget: Option<Admission>) -> BlobMaterializationAdmission {
        let mut admission = match &self.budget {
            Some(budget) => budget.admission(),
            None => BlobMaterializationAdmission {
                budget: None,
                ticket: 0,
                acquired: false,
                read_budget: None,
            },
        };
        admission.read_budget = read_budget;
        admission
    }

    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn peak_reserved_bytes(&self) -> u64 {
        self.budget
            .as_ref()
            .map(|budget| budget.state.lock().unwrap().peak_reserved)
            .unwrap_or(0)
    }
}

/// A materialized batch that retains its byte-budget reservation until yielded.
pub struct MaterializedBlobBatch {
    batch: RecordBatch,
    /// Reservations are reference-counted so that splitting a batch into
    /// multiple chunks keeps the original memory reservation alive until the
    /// last chunk is dropped.
    _reservations: Vec<Arc<dyn Send + Sync>>,
}

impl MaterializedBlobBatch {
    #[doc(hidden)]
    pub fn unreserved(batch: RecordBatch) -> Self {
        Self {
            batch,
            _reservations: Vec::new(),
        }
    }

    #[cfg(test)]
    fn with_reservations(batch: RecordBatch, reservations: Vec<Arc<dyn Send + Sync>>) -> Self {
        Self {
            batch,
            _reservations: reservations,
        }
    }

    /// Keeps `reservation` until every chunk of this batch is dropped.
    #[doc(hidden)]
    pub fn with_reservation(mut self, reservation: Arc<dyn Send + Sync>) -> Self {
        self._reservations.push(reservation);
        self
    }

    /// The batch and the reservations that keep its memory accounted for.
    #[doc(hidden)]
    pub fn into_parts(self) -> (RecordBatch, Vec<Arc<dyn Send + Sync>>) {
        (self.batch, self._reservations)
    }

    #[doc(hidden)]
    pub fn batch(&self) -> &RecordBatch {
        &self.batch
    }

    /// Replaces the batch, keeping its reservations unchanged. They are not
    /// resized, so a caller whose new batch retains more memory charges the
    /// difference.
    #[doc(hidden)]
    pub fn with_batch(self, batch: RecordBatch) -> Self {
        Self {
            batch,
            _reservations: self._reservations,
        }
    }

    #[doc(hidden)]
    pub fn concat(schema: &SchemaRef, batches: Vec<Self>) -> Result<Self> {
        let mut record_batches = Vec::with_capacity(batches.len());
        let mut reservations = Vec::new();
        for batch in batches {
            record_batches.push(batch.batch);
            reservations.extend(batch._reservations);
        }
        Ok(Self {
            batch: arrow_select::concat::concat_batches(schema, record_batches.iter())?,
            _reservations: reservations,
        })
    }

    /// Split the batch into chunks of at most `max_bytes` array memory.
    ///
    /// The original materialization reservation is shared across all chunks so
    /// that the memory remains accounted for until every chunk has been
    /// dropped, preserving the `materialization_readahead_bytes` bound while
    /// the split chunks are queued.
    #[doc(hidden)]
    pub fn split_by_bytes(self, max_bytes: usize) -> Result<Vec<Self>> {
        let Self {
            batch,
            _reservations,
        } = self;
        let chunks = split_batch_by_bytes(batch, max_bytes)?;
        Ok(chunks
            .into_iter()
            .map(|batch| Self {
                batch,
                _reservations: _reservations.clone(),
            })
            .collect())
    }

    /// The batch, releasing its reservations: called when it is emitted.
    #[doc(hidden)]
    pub fn into_batch(self) -> RecordBatch {
        self.batch
    }
}

fn is_blob_v2_binary_view(field: &LanceField) -> bool {
    field.is_blob_v2() && matches!(field.data_type(), ArrowDataType::LargeBinary)
}

fn public_blob_v2_binary_output_field(mut field: LanceField) -> LanceField {
    if is_blob_v2_binary_view(&field) {
        field.metadata.remove(ARROW_EXT_NAME_KEY);
    }
    field.children = field
        .children
        .into_iter()
        .map(public_blob_v2_binary_output_field)
        .collect();
    field
}

/// Return the public Arrow-facing schema for a blob v2 binary scan.
///
/// Scan planning uses a blob v2 extension marker on `LargeBinary` leaves to
/// identify payloads that need descriptor-based materialization. This helper
/// removes that internal marker before the schema is exposed to callers.
pub fn public_blob_v2_binary_output_schema(schema: &Schema) -> Schema {
    Schema {
        fields: schema
            .fields
            .iter()
            .cloned()
            .map(public_blob_v2_binary_output_field)
            .collect(),
        metadata: schema.metadata.clone(),
    }
}

fn field_has_blob_v2_binary_view(field: &LanceField) -> bool {
    is_blob_v2_binary_view(field) || field.children.iter().any(field_has_blob_v2_binary_view)
}

/// Return true if the schema contains a blob v2 leaf in binary payload view.
///
/// This detects the internal `LargeBinary` view created by
/// [`BlobHandling::AllBinary`](lance_core::datatypes::BlobHandling::AllBinary)
/// or selective binary blob handling.
pub fn schema_has_blob_v2_binary_view(schema: &Schema) -> bool {
    schema.fields.iter().any(field_has_blob_v2_binary_view)
}

fn blob_v2_descriptor_field(mut field: LanceField) -> LanceField {
    if is_blob_v2_binary_view(&field) {
        field.unload();
        return field;
    }

    field.children = field
        .children
        .into_iter()
        .map(blob_v2_descriptor_field)
        .collect();
    field
}

/// Convert blob v2 binary-view leaves back to descriptor-view leaves.
///
/// Readers use this schema to fetch stored blob descriptors first. The scan
/// layer then materializes those descriptors into the caller's binary payload
/// view after row addresses are available.
pub fn blob_v2_descriptor_schema(schema: &Schema) -> Schema {
    Schema {
        fields: schema
            .fields
            .iter()
            .cloned()
            .map(blob_v2_descriptor_field)
            .collect(),
        metadata: schema.metadata.clone(),
    }
}

/// Materialize blob v2 descriptor arrays in a decoded batch into binary arrays.
///
/// The input batch must include `_rowaddr`, which is used to resolve packed,
/// dedicated, inline, and external blob payload locations. `output_schema`
/// defines the exact returned columns, including requested system columns, with
/// blob v2 binary leaves exposed as plain `LargeBinary` fields.
pub async fn materialize_blob_v2_binary_batch(
    dataset: &Table,
    output_schema: &Schema,
    batch: RecordBatch,
) -> Result<RecordBatch> {
    let context = BlobMaterializationContext::new(None, None);
    Ok(
        materialize_blob_v2_binary_batch_with_context(dataset, output_schema, batch, &context)
            .await?
            .into_batch(),
    )
}

fn collect_array_data_buffers(data: &ArrayData, seen: &mut HashSet<(usize, usize)>) {
    for buf in data.buffers() {
        let cap = buf.capacity();
        if cap > 0 {
            seen.insert((buf.data_ptr().as_ptr() as usize, cap));
        }
    }
    if let Some(nulls) = data.nulls() {
        let buf = nulls.inner().inner();
        let cap = buf.capacity();
        if cap > 0 {
            seen.insert((buf.data_ptr().as_ptr() as usize, cap));
        }
    }
    for child in data.child_data() {
        collect_array_data_buffers(child, seen);
    }
}

/// Collect distinct nonempty `(data_ptr, capacity)` pairs from the batch's [`ArrayData`].
///
/// Native slices share their parent buffer's pair. Overlapping imported ranges with
/// different pointers or capacities remain separate.
pub fn collect_batch_buffers(batch: &RecordBatch) -> HashSet<(usize, usize)> {
    let mut seen = HashSet::new();
    for column in batch.columns() {
        collect_array_data_buffers(&column.to_data(), &mut seen);
    }
    seen
}

/// Sum the retained allocation capacities of unique Arrow buffers referenced by
/// `batch`.
pub fn unique_batch_memory_size(batch: &RecordBatch) -> usize {
    collect_batch_buffers(batch)
        .into_iter()
        .map(|(_, cap)| cap)
        .sum()
}

fn collect_dictionary_value_buffers(data: &ArrayData, seen: &mut HashSet<(usize, usize)>) {
    if matches!(data.data_type(), ArrowDataType::Dictionary(_, _)) {
        for child in data.child_data() {
            collect_array_data_buffers(child, seen);
        }
    } else {
        for child in data.child_data() {
            collect_dictionary_value_buffers(child, seen);
        }
    }
}

/// Split `batch`'s memory footprint into `(row_proportional_bytes, dictionary_values_bytes)`.
///
/// Shared dictionary values buffers do not scale linearly with row count when
/// `batch` is a partial slice of a fragment, so callers extrapolating fragment
/// decoded memory or deciding whether to split by rows must exclude them from
/// row-proportional scaling.
pub fn split_and_dictionary_memory_size(batch: &RecordBatch) -> (usize, usize) {
    let mut dict_bufs = HashSet::new();
    for column in batch.columns() {
        collect_dictionary_value_buffers(&column.to_data(), &mut dict_bufs);
    }
    let dict_bytes: usize = dict_bufs.into_iter().map(|(_, cap)| cap).sum();
    if dict_bytes == 0 {
        return (batch.get_array_memory_size(), 0);
    }
    // Arrow's `DictionaryArray::get_array_memory_size` can double-count dictionary
    // value buffers, so compute row-proportional bytes from deduplicated allocations.
    let unique_total = unique_batch_memory_size(batch);
    (unique_total.saturating_sub(dict_bytes), dict_bytes)
}

/// Memory attributable to rows that can be reduced by row-slicing `batch`.
///
/// Shared dictionary values buffers remain attached to every sliced piece after
/// `deep_copy_batch_sliced`, so excluding them prevents row-splitting from
/// degenerating into single-row batches when dictionary values exceed `max_bytes`.
fn splittable_batch_memory_size(batch: &RecordBatch) -> usize {
    split_and_dictionary_memory_size(batch).0
}

/// Split `batch` into row-aligned chunks whose splittable array memory size is
/// at most `max_bytes`.
///
/// The split estimates chunk boundaries from average bytes per row and then
/// recursively re-checks each deep-copied slice. Because `RecordBatch::slice`
/// shares backing buffers, each slice is deep-copied so that
/// `get_array_memory_size` reflects the true chunk size. Shared dictionary
/// values buffers cannot be shrunk by row-splitting and are excluded from the
/// split threshold so dictionary-encoded batches do not degenerate into
/// single-row chunks. Splitting stops when a chunk is within budget or
/// contains a single indivisible row.
pub fn split_batch_by_bytes(batch: RecordBatch, max_bytes: usize) -> Result<Vec<RecordBatch>> {
    split_batch_by_bytes_with_observer(batch, max_bytes, &mut |_| {})
}

/// Like [`split_batch_by_bytes`], invoking `on_copied` immediately after each
/// deep-copied slice is allocated while the source batch and prior slices are
/// still alive in memory.
pub fn split_batch_by_bytes_with_observer<F>(
    batch: RecordBatch,
    max_bytes: usize,
    on_copied: &mut F,
) -> Result<Vec<RecordBatch>>
where
    F: FnMut(&RecordBatch),
{
    split_batch_by_bytes_recursive(batch, max_bytes, on_copied)
}

fn split_batch_by_bytes_recursive<F>(
    batch: RecordBatch,
    max_bytes: usize,
    on_copied: &mut F,
) -> Result<Vec<RecordBatch>>
where
    F: FnMut(&RecordBatch),
{
    if batch.num_rows() == 0 {
        return Ok(Vec::new());
    }
    let splittable_bytes = splittable_batch_memory_size(&batch);
    let num_rows = batch.num_rows();
    if splittable_bytes <= max_bytes || num_rows == 1 {
        return Ok(vec![batch]);
    }
    let bytes_per_row = splittable_bytes / num_rows;
    let rows_per_chunk = (max_bytes / bytes_per_row.max(1)).max(1);
    // Make sure we make progress: never take all rows in one slice.
    let rows_per_chunk = rows_per_chunk.min(num_rows - 1).max(1);

    let mut chunks = Vec::new();
    let mut offset = 0;
    while offset < num_rows {
        let rows = (offset + rows_per_chunk).min(num_rows) - offset;
        let sliced = batch.slice(offset, rows);
        // Deep-copy so that `get_array_memory_size()` reports the slice's own
        // size rather than the parent buffer's size, allowing recursion to
        // catch skewed rows that still exceed the budget.
        let copied = lance_arrow::deepcopy::deep_copy_batch_sliced(&sliced)?;
        on_copied(&copied);
        let copied_splittable = splittable_batch_memory_size(&copied);
        if copied_splittable <= max_bytes || copied.num_rows() <= 1 {
            chunks.push(copied);
        } else {
            chunks.extend(split_batch_by_bytes_recursive(
                copied, max_bytes, on_copied,
            )?);
        }
        offset += rows;
    }
    Ok(chunks)
}

pub fn materialize_blob_v2_binary_batch_with_context<'a>(
    dataset: &'a Table,
    output_schema: &'a Schema,
    batch: RecordBatch,
    context: &'a Arc<BlobMaterializationContext>,
) -> BoxFuture<'a, Result<MaterializedBlobBatch>> {
    let admission = context.admission(None);
    materialize_blob_v2_binary_batch_with_admission(
        dataset,
        output_schema,
        batch,
        context,
        admission,
    )
}

pub fn materialize_blob_v2_binary_batch_with_admission<'a>(
    dataset: &'a Table,
    output_schema: &'a Schema,
    batch: RecordBatch,
    context: &'a Arc<BlobMaterializationContext>,
    admission: BlobMaterializationAdmission,
) -> BoxFuture<'a, Result<MaterializedBlobBatch>> {
    async move {
        let mut batches = materialize_blob_v2_binary_batches_with_admission(
            dataset,
            output_schema,
            vec![batch],
            context,
            admission,
        )
        .await?;
        batches
            .pop()
            .ok_or_else(|| Error::internal("blob materialization returned no batch"))
    }
    .boxed()
}

/// Materializes `batches` as one output under a single admission.
///
/// The batches are parts of one logical batch, so their combined size is
/// reserved at once and every part shares that reservation. Reserving them one
/// at a time could wait on a reservation that an earlier, not yet emitted part
/// holds.
#[doc(hidden)]
pub fn materialize_blob_v2_binary_batches_with_admission<'a>(
    dataset: &'a Table,
    output_schema: &'a Schema,
    batches: Vec<RecordBatch>,
    context: &'a Arc<BlobMaterializationContext>,
    admission: BlobMaterializationAdmission,
) -> BoxFuture<'a, Result<Vec<MaterializedBlobBatch>>> {
    async move {
        // The estimate resolves the lengths of External blobs written without a
        // size; carry them into materialization so each object is asked once.
        let mut external_sizes = ExternalBlobSizes::new();
        let mut materialized_bytes = 0u64;
        let mut input_bytes = 0u64;
        for batch in &batches {
            materialized_bytes = materialized_bytes.saturating_add(
                estimate_blob_v2_materialized_batch_bytes(
                    dataset,
                    output_schema,
                    batch,
                    &mut external_sizes,
                )
                .await?,
            );
            input_bytes = input_bytes.saturating_add(batch.get_array_memory_size() as u64);
        }
        let payload_bytes = materialized_bytes.saturating_sub(input_bytes);
        let reservations = admission.reserve(materialized_bytes, payload_bytes).await;
        let mut output = Vec::with_capacity(batches.len());
        for batch in batches {
            output.push(MaterializedBlobBatch {
                batch: materialize_reserved_blob_v2_binary_batch(
                    dataset,
                    output_schema,
                    batch,
                    context,
                    &mut external_sizes,
                )
                .await?,
                _reservations: reservations.clone(),
            });
        }
        Ok(output)
    }
    .boxed()
}

async fn materialize_reserved_blob_v2_binary_batch(
    dataset: &Table,
    output_schema: &Schema,
    batch: RecordBatch,
    context: &Arc<BlobMaterializationContext>,
    external_sizes: &mut ExternalBlobSizes,
) -> Result<RecordBatch> {
    let row_addr_idx = batch
        .schema()
        .column_with_name(ROW_ADDR)
        .ok_or_else(|| {
            Error::internal(format!(
                "_rowaddr column missing from blob v2 binary scan batch, columns: {:?}",
                batch
                    .schema()
                    .fields()
                    .iter()
                    .map(|field| field.name())
                    .collect::<Vec<_>>()
            ))
        })?
        .0;
    let row_addrs = batch
        .column(row_addr_idx)
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .collect::<Vec<_>>();
    let row_addrs: Arc<[u64]> = row_addrs.into();

    let mut columns = Vec::with_capacity(output_schema.fields.len());
    let mut fields = Vec::with_capacity(output_schema.fields.len());

    for field in &output_schema.fields {
        let (col_idx, _) = batch
            .schema()
            .column_with_name(&field.name)
            .ok_or_else(|| {
                Error::internal(format!(
                    "blob v2 binary scan batch missing projected column '{}'",
                    field.name
                ))
            })?;
        let input = batch.column(col_idx).clone();
        if !field_has_blob_v2_binary_view(field) {
            columns.push(input);
            fields.push(batch.schema().field(col_idx).clone());
            continue;
        }
        let materialized = materialize_blob_v2_binary_array(
            dataset,
            field,
            input,
            row_addrs.clone(),
            context,
            external_sizes,
        )
        .await?;
        let materialized_data_type = materialized.data_type().clone();
        columns.push(materialized);
        let output_field = public_blob_v2_binary_output_field(field.clone());
        fields.push(ArrowField::from(&output_field).with_data_type(materialized_data_type));
    }

    Ok(RecordBatch::try_new(
        Arc::new(ArrowSchema::new_with_metadata(
            fields,
            batch.schema().metadata().clone(),
        )),
        columns,
    )?)
}

async fn estimate_blob_v2_materialized_batch_bytes(
    dataset: &Table,
    output_schema: &Schema,
    batch: &RecordBatch,
    external_sizes: &mut ExternalBlobSizes,
) -> Result<u64> {
    let mut bytes = u64::try_from(batch.get_array_memory_size()).unwrap_or(u64::MAX);
    let row_addr_idx = batch
        .schema()
        .column_with_name(ROW_ADDR)
        .ok_or_else(|| Error::internal("_rowaddr missing while estimating blob materialization"))?
        .0;
    let row_addrs = batch
        .column(row_addr_idx)
        .as_primitive::<UInt64Type>()
        .values();
    for field in &output_schema.fields {
        let input = batch.column_by_name(&field.name).ok_or_else(|| {
            Error::internal(format!(
                "blob v2 binary scan batch missing projected column '{}'",
                field.name
            ))
        })?;
        bytes = bytes.saturating_add(
            estimate_blob_v2_materialized_array_bytes(
                dataset,
                field,
                input,
                row_addrs.as_ref(),
                external_sizes,
            )
            .await?,
        );
    }
    Ok(bytes)
}

fn estimate_blob_v2_materialized_array_bytes<'a>(
    dataset: &'a Table,
    field: &'a LanceField,
    array: &'a ArrayRef,
    row_addrs: &'a [u64],
    external_sizes: &'a mut ExternalBlobSizes,
) -> BoxFuture<'a, Result<u64>> {
    async move {
        if !field_has_blob_v2_binary_view(field) {
            return Ok(0);
        }
        if is_blob_v2_binary_view(field) {
            let descriptions = array.as_struct();
            match blob_version_from_descriptions(descriptions)? {
                BlobVersion::V1 => {
                    return Err(Error::not_supported(
                        "Blob v2 binary materialization received a legacy blob descriptor"
                            .to_string(),
                    ));
                }
                BlobVersion::V2 => {}
            }
            if descriptions.len() != row_addrs.len() {
                return Err(Error::internal(format!(
                    "blob v2 descriptor count {} did not match row address count {}",
                    descriptions.len(),
                    row_addrs.len()
                )));
            }
            let table = dataset;
            let mut locator = BlobLocator::new(table, field.id as u32)
                .with_external_sizes(std::mem::take(external_sizes));
            locator.prefetch_external_sizes(descriptions).await?;
            let mut payload_bytes = 0_u64;
            for (idx, row_addr) in row_addrs.iter().copied().enumerate() {
                let blob = match StoredBlob::parse(descriptions, idx)? {
                    None | Some(StoredBlob::Empty) => continue,
                    Some(blob) => blob,
                };
                let file = locator.locate(&blob, row_addr).await?;
                payload_bytes = payload_bytes.saturating_add(file.size());
            }
            *external_sizes = locator.into_external_sizes();
            let offsets_bytes =
                u64::try_from((descriptions.len() + 1).saturating_mul(std::mem::size_of::<i64>()))
                    .unwrap_or(u64::MAX);
            return Ok(payload_bytes.saturating_add(offsets_bytes));
        }

        match field.data_type() {
            ArrowDataType::Struct(_) => {
                let array = array.as_struct();
                let mut total = 0_u64;
                for (child, array) in field.children.iter().zip(array.columns()) {
                    total = total.saturating_add(
                        estimate_blob_v2_materialized_array_bytes(
                            dataset,
                            child,
                            array,
                            row_addrs,
                            external_sizes,
                        )
                        .await?,
                    );
                }
                Ok(total)
            }
            ArrowDataType::List(_) => {
                let array = array.as_list::<i32>();
                let child = field.children.first().ok_or_else(|| {
                    Error::internal(format!(
                        "List field '{}' missing child while estimating blob v2 materialization",
                        field.name
                    ))
                })?;
                let (values_start, child_row_addrs) =
                    list_child_row_addrs(array.value_offsets(), row_addrs)?;
                let values = array.values().slice(values_start, child_row_addrs.len());
                estimate_blob_v2_materialized_array_bytes(
                    dataset,
                    child,
                    &values,
                    &child_row_addrs,
                    external_sizes,
                )
                .await
            }
            ArrowDataType::LargeList(_) => {
                let array = array.as_list::<i64>();
                let child = field.children.first().ok_or_else(|| {
                    Error::internal(format!(
                        "List field '{}' missing child while estimating blob v2 materialization",
                        field.name
                    ))
                })?;
                let (values_start, child_row_addrs) =
                    list_child_row_addrs(array.value_offsets(), row_addrs)?;
                let values = array.values().slice(values_start, child_row_addrs.len());
                estimate_blob_v2_materialized_array_bytes(
                    dataset,
                    child,
                    &values,
                    &child_row_addrs,
                    external_sizes,
                )
                .await
            }
            _ => Ok(0),
        }
    }
    .boxed()
}

fn list_child_row_addrs<O: OffsetSizeTrait>(
    offsets: &[O],
    row_addrs: &[u64],
) -> Result<(usize, Vec<u64>)> {
    if offsets.len() != row_addrs.len() + 1 {
        return Err(Error::internal(
            "list offsets did not match row addresses while estimating blob materialization"
                .to_string(),
        ));
    }
    let values_start = offsets[0].as_usize();
    let values_end = offsets[row_addrs.len()].as_usize();
    let mut child_row_addrs = Vec::with_capacity(values_end.saturating_sub(values_start));
    for (row_idx, row_addr) in row_addrs.iter().copied().enumerate() {
        let start = offsets[row_idx].as_usize();
        let end = offsets[row_idx + 1].as_usize();
        if end < start {
            return Err(Error::internal(
                "list offsets decreased while estimating blob materialization".to_string(),
            ));
        }
        child_row_addrs.extend(std::iter::repeat_n(row_addr, end - start));
    }
    Ok((values_start, child_row_addrs))
}

fn materialize_blob_v2_binary_array<'a>(
    dataset: &'a Table,
    field: &'a LanceField,
    array: ArrayRef,
    row_addrs: Arc<[u64]>,
    context: &'a Arc<BlobMaterializationContext>,
    external_sizes: &'a mut ExternalBlobSizes,
) -> BoxFuture<'a, Result<ArrayRef>> {
    async move {
        if !field_has_blob_v2_binary_view(field) {
            return Ok(array);
        }
        if is_blob_v2_binary_view(field) {
            let descriptions = array.as_struct();
            return materialize_blob_v2_descriptors(
                dataset,
                field.id as u32,
                descriptions,
                row_addrs.as_ref(),
                context,
                external_sizes,
            )
            .await;
        }

        match field.data_type() {
            ArrowDataType::Struct(_) => {
                let struct_array = array.as_struct();
                let mut children = Vec::with_capacity(field.children.len());
                let mut out_fields = Vec::with_capacity(field.children.len());
                for ((child_field, child_arrow_field), child_array) in field
                    .children
                    .iter()
                    .zip(struct_array.fields().iter())
                    .zip(struct_array.columns().iter())
                {
                    if !field_has_blob_v2_binary_view(child_field) {
                        children.push(child_array.clone());
                        out_fields.push(child_arrow_field.clone());
                        continue;
                    }
                    let materialized_child = materialize_blob_v2_binary_array(
                        dataset,
                        child_field,
                        child_array.clone(),
                        row_addrs.clone(),
                        context,
                        external_sizes,
                    )
                    .await?;
                    let child_data_type = materialized_child.data_type().clone();
                    let public_child = public_blob_v2_binary_output_field(child_field.clone());
                    out_fields.push(Arc::new(
                        ArrowField::from(&public_child).with_data_type(child_data_type),
                    ));
                    children.push(materialized_child);
                }
                Ok(Arc::new(StructArray::try_new(
                    out_fields.into(),
                    children,
                    struct_array.nulls().cloned(),
                )?) as ArrayRef)
            }
            ArrowDataType::List(_) => {
                let list_array = array.as_list::<i32>();
                materialize_blob_v2_list_array::<i32>(
                    dataset,
                    field,
                    list_array,
                    row_addrs,
                    context,
                    external_sizes,
                )
                .await
            }
            ArrowDataType::LargeList(_) => {
                let list_array = array.as_list::<i64>();
                materialize_blob_v2_list_array::<i64>(
                    dataset,
                    field,
                    list_array,
                    row_addrs,
                    context,
                    external_sizes,
                )
                .await
            }
            _ => Ok(array),
        }
    }
    .boxed()
}

async fn materialize_blob_v2_list_array<O: OffsetSizeTrait>(
    dataset: &Table,
    field: &LanceField,
    list_array: &GenericListArray<O>,
    row_addrs: Arc<[u64]>,
    context: &Arc<BlobMaterializationContext>,
    external_sizes: &mut ExternalBlobSizes,
) -> Result<ArrayRef> {
    let offsets = list_array.value_offsets();
    let values_start = offsets[0].as_usize();
    let values_end = offsets[list_array.len()].as_usize();
    if values_end < values_start {
        return Err(Error::internal(format!(
            "List field '{}' has invalid offsets while materializing blob v2 binary scan",
            field.name
        )));
    }

    let values_len = values_end - values_start;
    let mut normalized_offsets = Vec::with_capacity(list_array.len() + 1);
    normalized_offsets.push(O::usize_as(0));
    let mut child_row_addrs = Vec::with_capacity(values_len);
    for row_idx in 0..list_array.len() {
        let start = offsets[row_idx].as_usize();
        let end = offsets[row_idx + 1].as_usize();
        if end < start {
            return Err(Error::internal(format!(
                "List field '{}' has decreasing offsets while materializing blob v2 binary scan",
                field.name
            )));
        }
        let row_addr = row_addrs.get(row_idx).copied().ok_or_else(|| {
            Error::internal(format!(
                "List field '{}' row address count {} did not match row count {}",
                field.name,
                row_addrs.len(),
                list_array.len()
            ))
        })?;
        for _ in start..end {
            child_row_addrs.push(row_addr);
        }
        normalized_offsets.push(O::usize_as(end - values_start));
    }
    let child_row_addrs: Arc<[u64]> = child_row_addrs.into();
    let child = field.children.first().ok_or_else(|| {
        Error::internal(format!(
            "List field '{}' missing child while materializing blob v2 binary scan",
            field.name
        ))
    })?;
    let values = list_array.values().slice(values_start, values_len);
    let values = materialize_blob_v2_binary_array(
        dataset,
        child,
        values,
        child_row_addrs,
        context,
        external_sizes,
    )
    .await?;
    let values_data_type = values.data_type().clone();
    let child_field = public_blob_v2_binary_output_field(child.clone());
    let list_array = GenericListArray::<O>::try_new(
        Arc::new(ArrowField::from(&child_field).with_data_type(values_data_type)),
        OffsetBuffer::new(ScalarBuffer::from(normalized_offsets)),
        values,
        list_array.nulls().cloned(),
    )?;
    Ok(Arc::new(list_array))
}

async fn materialize_blob_v2_descriptors(
    dataset: &Table,
    blob_field_id: u32,
    descriptions: &StructArray,
    row_addrs: &[u64],
    context: &Arc<BlobMaterializationContext>,
    external_sizes: &mut ExternalBlobSizes,
) -> Result<ArrayRef> {
    if descriptions.len() != row_addrs.len() {
        return Err(Error::internal(format!(
            "blob v2 descriptor count {} did not match row address count {}",
            descriptions.len(),
            row_addrs.len()
        )));
    }
    match blob_version_from_descriptions(descriptions)? {
        BlobVersion::V1 => {
            return Err(Error::not_supported(
                "Blob v2 binary materialization received a legacy blob descriptor".to_string(),
            ));
        }
        BlobVersion::V2 => {}
    }

    let table = dataset;
    let mut locator =
        BlobLocator::new(table, blob_field_id).with_external_sizes(std::mem::take(external_sizes));
    locator.prefetch_external_sizes(descriptions).await?;
    let mut entries = Vec::with_capacity(descriptions.len());
    let mut payloads = vec![None; descriptions.len()];
    let mut null_blobs = vec![false; descriptions.len()];

    for (idx, row_addr) in row_addrs.iter().copied().enumerate() {
        let blob = match StoredBlob::parse(descriptions, idx)? {
            None => {
                null_blobs[idx] = true;
                continue;
            }
            Some(StoredBlob::Empty) => {
                payloads[idx] = Some(Bytes::new());
                continue;
            }
            Some(blob) => blob,
        };
        let file = locator.locate(&blob, row_addr).await?;
        entries.push(BlobEntry {
            selection_index: idx,
            file,
            requested_range: None,
        });
    }
    *external_sizes = locator.into_external_sizes();

    let blobs = execute_blob_entries_with_execution(
        entries,
        dataset.state.storage.io_parallelism(),
        context.execution.clone(),
    )
    .await?;
    for blob in blobs {
        let payload = payloads.get_mut(blob.selection_index).ok_or_else(|| {
            Error::internal(format!(
                "blob result selection index {} exceeded descriptor count {}",
                blob.selection_index,
                descriptions.len()
            ))
        })?;
        if payload.replace(blob.data).is_some() {
            return Err(Error::internal(format!(
                "blob result selection index {} was produced more than once",
                blob.selection_index
            )));
        }
    }

    let payload_capacity = payloads.iter().flatten().map(Bytes::len).sum::<usize>();
    let mut builder = LargeBinaryBuilder::with_capacity(descriptions.len(), payload_capacity);
    for (idx, (payload, is_null)) in payloads.into_iter().zip(null_blobs).enumerate() {
        if is_null {
            builder.append_null();
        } else {
            let payload = payload.ok_or_else(|| {
                Error::internal(format!(
                    "blob v2 descriptor at index {idx} did not produce a payload"
                ))
            })?;
            builder.append_value(payload);
        }
    }

    Ok(Arc::new(builder.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::RecordBatch;
    use arrow_array::{ArrayRef, LargeBinaryArray};
    use arrow_schema::{DataType, Field, Schema};
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::sync::Notify;

    #[tokio::test]
    async fn test_blob_materialization_budget_blocks_and_admits_oversized_batch() {
        let budget = Arc::new(BlobMaterializationBudget {
            limit: 10,
            state: std::sync::Mutex::new(BlobMaterializationBudgetState::default()),
            notify: Notify::new(),
        });
        let first = budget.reserve(8).await;
        let waiting_budget = budget.clone();
        let waiting = tokio::spawn(async move { waiting_budget.reserve(4).await });
        assert!(
            tokio::time::timeout(Duration::from_millis(20), waiting_budget_wait(&waiting))
                .await
                .is_err()
        );
        drop(first);
        let second = waiting.await.unwrap();
        drop(second);

        let oversized = budget.reserve(11).await;
        assert_eq!(budget.state.lock().unwrap().reserved, 11);
        drop(oversized);
        assert_eq!(budget.state.lock().unwrap().reserved, 0);
    }

    #[tokio::test]
    async fn test_blob_materialization_admission_cannot_invert_output_order() {
        let budget = Arc::new(BlobMaterializationBudget {
            limit: 100,
            state: std::sync::Mutex::new(BlobMaterializationBudgetState::default()),
            notify: Notify::new(),
        });
        let mut first = budget.admission();
        let mut second = budget.admission();
        let later = tokio::spawn(async move { second.reserve_own(60).await.unwrap() });
        assert!(
            tokio::time::timeout(Duration::from_millis(20), waiting_budget_wait(&later))
                .await
                .is_err()
        );
        assert_eq!(budget.state.lock().unwrap().reserved, 0);

        let earlier = first.reserve_own(80).await.unwrap();
        assert_eq!(budget.state.lock().unwrap().reserved, 80);
        drop(earlier);
        let later = later.await.unwrap();
        assert_eq!(budget.state.lock().unwrap().reserved, 60);
        drop(later);
        assert_eq!(budget.state.lock().unwrap().reserved, 0);
    }

    async fn waiting_budget_wait(task: &tokio::task::JoinHandle<BlobMaterializationReservation>) {
        while !task.is_finished() {
            tokio::task::yield_now().await;
        }
    }

    #[test]
    fn test_split_batch_by_bytes_skewed_rows() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "data",
            DataType::LargeBinary,
            false,
        )]));
        let small = vec![0u8; 1];
        let large = vec![0u8; 10_000];
        let values: Vec<Option<&[u8]>> = (0..100)
            .map(|_| Some(small.as_slice()))
            .chain(std::iter::once(Some(large.as_slice())))
            .collect();
        let array = Arc::new(LargeBinaryArray::from_iter(values)) as ArrayRef;
        let batch = RecordBatch::try_new(schema, vec![array]).unwrap();

        let max_bytes = 200;
        let chunks = split_batch_by_bytes(batch.clone(), max_bytes).unwrap();
        let total_rows: usize = chunks.iter().map(|c| c.num_rows()).sum();
        assert_eq!(total_rows, batch.num_rows());

        for chunk in &chunks {
            if chunk.num_rows() > 1 {
                assert!(
                    chunk.get_array_memory_size() <= max_bytes,
                    "chunk with {} rows has {} bytes, max is {}",
                    chunk.num_rows(),
                    chunk.get_array_memory_size(),
                    max_bytes
                );
            }
        }
    }

    // Regression: multiple medium rows that individually fit the budget can
    // still be grouped into a chunk above it by the average-based split; the
    // recursive re-check must split them apart (bot reproducer: 10 rows × 900 B
    // plus 90 rows × 1 B, budget 1024 B).
    #[test]
    fn test_split_batch_by_bytes_grouped_oversized_rows() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "data",
            DataType::LargeBinary,
            false,
        )]));
        let small = vec![0u8; 1];
        let medium = vec![0u8; 900];
        let values: Vec<Option<&[u8]>> = (0..10)
            .map(|_| Some(medium.as_slice()))
            .chain((0..90).map(|_| Some(small.as_slice())))
            .collect();
        let array = Arc::new(LargeBinaryArray::from_iter(values)) as ArrayRef;
        let batch = RecordBatch::try_new(schema, vec![array]).unwrap();

        let max_bytes = 1024;
        let chunks = split_batch_by_bytes(batch.clone(), max_bytes).unwrap();
        let total_rows: usize = chunks.iter().map(|c| c.num_rows()).sum();
        assert_eq!(total_rows, batch.num_rows());

        for chunk in &chunks {
            if chunk.num_rows() > 1 {
                assert!(
                    chunk.get_array_memory_size() <= max_bytes,
                    "chunk with {} rows has {} bytes, max is {}",
                    chunk.num_rows(),
                    chunk.get_array_memory_size(),
                    max_bytes
                );
            }
        }
    }

    #[tokio::test]
    async fn test_split_materialized_batch_retains_reservation_until_chunks_drop() {
        let budget = Arc::new(BlobMaterializationBudget {
            limit: 1024,
            state: std::sync::Mutex::new(BlobMaterializationBudgetState::default()),
            notify: Notify::new(),
        });
        let reservation = budget.reserve(800).await;
        assert_eq!(budget.state.lock().unwrap().reserved, 800);

        let schema = Arc::new(Schema::new(vec![Field::new(
            "data",
            DataType::LargeBinary,
            false,
        )]));
        let value = [0u8; 100];
        let values: Vec<Option<&[u8]>> = (0..10).map(|_| Some(value.as_slice())).collect();
        let array = Arc::new(LargeBinaryArray::from_iter(values)) as ArrayRef;
        let batch = RecordBatch::try_new(schema, vec![array]).unwrap();

        let materialized =
            MaterializedBlobBatch::with_reservations(batch, vec![Arc::new(reservation)]);
        let chunks = materialized.split_by_bytes(200).unwrap();
        assert!(!chunks.is_empty());
        assert_eq!(
            budget.state.lock().unwrap().reserved,
            800,
            "reservation should be held while chunks are alive"
        );

        drop(chunks);
        assert_eq!(
            budget.state.lock().unwrap().reserved,
            0,
            "reservation should be released after chunks drop"
        );
    }

    #[test]
    fn test_split_batch_by_bytes_skewed_mixed_dictionary_splits_all_oversized_multi_row_chunks() {
        use arrow_array::{
            BinaryArray, DictionaryArray, Int32Array, StringArray, types::Int32Type,
        };

        // Two 512 KiB rows at the front plus 98 empty rows alongside a shared 4 MiB
        // dictionary: the first half-slice retains both 512 KiB rows (~1 MiB, matching
        // or exceeding the parent splittable capacity after alignment) and must keep
        // recursing so no multi-row chunk exceeds max_bytes = 600 KiB.
        let dict_values = Arc::new(StringArray::from_iter_values(
            (0..4).map(|i| format!("{i:02}{}", "d".repeat((1 << 20) - 2))),
        ));
        let dict_keys: Int32Array = (0..100).map(|row| row % 4).collect();
        let dict = DictionaryArray::<Int32Type>::try_new(dict_keys, dict_values).unwrap();
        let heavy = vec![0xABu8; 512 * 1024];
        let empty = Vec::<u8>::new();
        let payloads: Vec<&[u8]> = (0..2)
            .map(|_| heavy.as_slice())
            .chain((0..98).map(|_| empty.as_slice()))
            .collect();
        let batch = RecordBatch::try_from_iter([
            ("tag", Arc::new(dict) as ArrayRef),
            ("payload", Arc::new(BinaryArray::from(payloads)) as ArrayRef),
        ])
        .unwrap();

        let max_bytes = 600 * 1024;
        let chunks = split_batch_by_bytes(batch, max_bytes).unwrap();
        let total_rows: usize = chunks.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 100);
        assert!(chunks.len() >= 2);
        for chunk in &chunks {
            if chunk.num_rows() > 1 {
                let splittable = splittable_batch_memory_size(chunk);
                assert!(
                    splittable <= max_bytes,
                    "multi-row chunk ({} rows) exceeded max_bytes ({}): splittable={}",
                    chunk.num_rows(),
                    max_bytes,
                    splittable
                );
            }
        }
    }
}
