// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Rechunking for pipelines that transfer reservations with decoded batches.

use std::sync::Arc;

use arrow_array::{RecordBatch, make_array};
use arrow_schema::{DataType, SchemaRef};
use arrow_select::concat::concat_batches;
use futures::{StreamExt, stream::BoxStream};
use lance_arrow::DataTypeExt;
use lance_arrow::deepcopy::deep_copy_array_sliced;
use lance_core::{
    Error, Result,
    utils::{memory::MemoryReserver, tokio::MemoryOwned},
};

use arrow_array::{ArrayRef, cast::AsArray};

mod sort;
pub use sort::sort_batch_with_resources;

// Consolidate small source batches before queue metadata can grow with input.
const MAX_PIECES: usize = 32;

struct Parent {
    batch: MemoryOwned<RecordBatch>,
    _control: Box<dyn Send + Sync>,
}

struct Piece {
    batch: RecordBatch,
    _parent: Arc<Parent>,
}

/// Sequential, resource-aware rechunking of flat scalar batches.
///
/// Source batches must already own their entire backing allocations, including
/// schema metadata and unsliced parents. `schema` must also be accounted before
/// construction. The source's own queue/control memory is its responsibility.
/// This adapter bounds retained batch descriptors and copies visible values
/// into independently charged outputs, retaining source owners through copying.
/// It neither sorts values nor accounts upstream decoding.
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_array::RecordBatch;
/// # use arrow_schema::SchemaRef;
/// # use futures::stream::BoxStream;
/// # use lance_core::{Result, utils::{memory::MemoryReserver, tokio::MemoryOwned}};
/// # use lance_encoding::utils::batch::ResourceBatchStream;
/// # async fn example(source: BoxStream<'static, Result<MemoryOwned<RecordBatch>>>,
/// # schema: Arc<MemoryOwned<SchemaRef>>, pool: Arc<dyn MemoryReserver>) -> Result<()> {
/// let mut batches = ResourceBatchStream::try_new(source, schema, pool, 1024)?;
/// while let Some(batch) = batches.next_batch().await? {
///     // Keep `batch` intact while consuming or writing its values.
///     assert!(batch.value().num_rows() <= 1024);
/// }
/// # Ok(())
/// # }
/// ```
pub struct ResourceBatchStream {
    source: BoxStream<'static, Result<MemoryOwned<RecordBatch>>>,
    pending: Option<(Arc<Parent>, usize)>,
    pieces: Option<MemoryOwned<Vec<Piece>>>,
    schema: Arc<MemoryOwned<SchemaRef>>,
    pool: Arc<dyn MemoryReserver>,
    target_rows: usize,
    queued_rows: usize,
    queued_bytes: usize,
    target_bytes: Option<usize>,
    preserve_input_boundaries: bool,
    has_started: bool,
    is_finished: bool,
    is_failed: bool,
    _control: Box<dyn Send + Sync>,
}

fn resident_batch_bytes(batch: &RecordBatch) -> Result<usize> {
    let metadata = batch
        .num_columns()
        .checked_mul(1024)
        .and_then(|bytes| bytes.checked_add(4096))
        .ok_or_else(|| Error::invalid_input("resident batch metadata size overflow"))?;
    batch.columns().iter().try_fold(metadata, |bytes, array| {
        bytes
            .checked_add(array.get_array_memory_size())
            .ok_or_else(|| Error::invalid_input("resident batch backing size overflow"))
    })
}

fn flat_copy_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Null
            | DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float16
            | DataType::Float32
            | DataType::Float64
            | DataType::Date32
            | DataType::Date64
            | DataType::Time32(_)
            | DataType::Time64(_)
            | DataType::Timestamp(_, _)
            | DataType::Duration(_)
            | DataType::Interval(_)
            | DataType::Decimal128(_, _)
            | DataType::Decimal256(_, _)
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Binary
            | DataType::LargeBinary
    )
}

pub(crate) fn validate_copy_schema(schema: &SchemaRef) -> Result<()> {
    if schema.fields().is_empty() {
        return Err(Error::not_supported(
            "resource batch rechunking requires at least one column",
        ));
    }
    for field in schema.fields() {
        let supported = match field.data_type() {
            DataType::List(child) | DataType::LargeList(child) => flat_copy_type(child.data_type()),
            DataType::FixedSizeList(child, dimension) => {
                *dimension > 0
                    && flat_copy_type(child.data_type())
                    && child.data_type().byte_width_opt().is_some()
            }
            other => flat_copy_type(other),
        };
        if !supported {
            return Err(Error::not_supported(format!(
                "resource batch rechunking has no workspace bound for field={}, data_type={}",
                field.name(),
                field.data_type()
            )));
        }
    }
    Ok(())
}

impl ResourceBatchStream {
    /// The independently accounted schema retained by every copied output.
    pub fn schema_owner(&self) -> &Arc<MemoryOwned<SchemaRef>> {
        &self.schema
    }

    /// Maximum rows per output batch. A byte target can flush smaller batches.
    pub fn target_rows(&self) -> usize {
        self.target_rows
    }

    /// Exact output row count except for the final partial batch.
    ///
    /// Byte targets and input boundaries can flush earlier. Fixed-page formats
    /// must rechunk such streams instead of treating the row target as a stride.
    ///
    /// ```
    /// # use lance_encoding::utils::batch::ResourceBatchStream;
    /// fn page_rows(stream: &ResourceBatchStream) -> Option<usize> {
    ///     stream.fixed_rows()
    /// }
    /// ```
    pub fn fixed_rows(&self) -> Option<usize> {
        (self.target_bytes.is_none() && !self.preserve_input_boundaries).then_some(self.target_rows)
    }

    /// Shared pool used for rechunking. Downstream stages must use this same
    /// operation pool instead of opening an independent allowance.
    pub fn memory_reserver(&self) -> &Arc<dyn MemoryReserver> {
        &self.pool
    }

    /// Validate the row target and supported types before polling the source.
    /// Flat arrays, primitive fixed-size vectors, and one list layer with flat
    /// children are supported. Other nested, dictionary, and view arrays require
    /// separate workspace audits.
    pub fn try_new(
        source: BoxStream<'static, Result<MemoryOwned<RecordBatch>>>,
        schema: Arc<MemoryOwned<SchemaRef>>,
        pool: Arc<dyn MemoryReserver>,
        target_rows: usize,
    ) -> Result<Self> {
        if target_rows == 0 {
            return Err(Error::invalid_input(
                "resource batch target_rows=0 must be positive",
            ));
        }
        validate_copy_schema(schema.value())?;
        let control = pool.reserve("batch rechunk stream", 8192)?;
        Ok(Self {
            source,
            pending: None,
            pieces: None,
            schema,
            pool,
            target_rows,
            queued_rows: 0,
            queued_bytes: 0,
            target_bytes: None,
            preserve_input_boundaries: false,
            has_started: false,
            is_finished: false,
            is_failed: false,
            _control: control,
        })
    }

    /// Flush before the visible values exceed this positive byte target.
    ///
    /// Configure once before polling. One row may exceed this batching target;
    /// its full allocation and copy workspace must still fit the shared pool.
    /// Parent backing allocations remain charged independently of visible bytes.
    ///
    /// ```
    /// # use lance_core::Result;
    /// # use lance_encoding::utils::batch::ResourceBatchStream;
    /// fn configure(stream: ResourceBatchStream) -> Result<ResourceBatchStream> {
    ///     stream.with_byte_target(64 * 1024)
    /// }
    /// ```
    pub fn with_byte_target(mut self, target_bytes: usize) -> Result<Self> {
        if target_bytes == 0 || self.target_bytes.is_some() || self.has_started {
            return Err(Error::invalid_input(format!(
                "batch target_bytes={target_bytes} must be positive and configured once before polling",
            )));
        }
        self.target_bytes = Some(target_bytes);
        Ok(self)
    }

    /// Copy and flush each input batch before polling the next input.
    ///
    /// Decoded inputs may retain entire pages even when their visible values
    /// are small. Use this mode to release that backing before another decode
    /// starts. Outputs can contain fewer than [`Self::target_rows`] rows.
    /// Configure once before polling.
    ///
    /// ```
    /// # use lance_core::Result;
    /// # use lance_encoding::utils::batch::ResourceBatchStream;
    /// fn configure(stream: ResourceBatchStream) -> Result<ResourceBatchStream> {
    ///     stream.with_input_boundaries()
    /// }
    /// ```
    pub fn with_input_boundaries(mut self) -> Result<Self> {
        if self.has_started || self.preserve_input_boundaries {
            return Err(Error::invalid_input(
                "batch input boundaries must be configured once before polling",
            ));
        }
        self.preserve_input_boundaries = true;
        Ok(self)
    }

    fn new_pieces(&self) -> Result<MemoryOwned<Vec<Piece>>> {
        let bytes = self
            .schema
            .value()
            .fields()
            .len()
            .checked_mul(512)
            .and_then(|bytes| bytes.checked_add(2048))
            .and_then(|bytes| bytes.checked_mul(MAX_PIECES))
            .ok_or_else(|| Error::invalid_input("batch rechunk queue metadata size overflow"))?;
        MemoryOwned::try_new(self.pool.as_ref(), "batch rechunk queue", bytes, || {
            Ok(Vec::with_capacity(MAX_PIECES))
        })
    }

    fn parent(&self, batch: MemoryOwned<RecordBatch>) -> Result<Arc<Parent>> {
        let control = self.pool.reserve("batch rechunk parent", 1024)?;
        Ok(Arc::new(Parent {
            batch,
            _control: control,
        }))
    }

    async fn copy_pieces(&mut self) -> Result<MemoryOwned<RecordBatch>> {
        let pieces = self
            .pieces
            .take()
            .ok_or_else(|| Error::internal("missing batch rechunk inputs"))?;
        let mut visible_bytes = 0_usize;
        for piece in pieces.value() {
            for array in piece.batch.columns() {
                let bytes = visible_array_bytes(array, 0, array.len())?;
                visible_bytes = visible_bytes
                    .checked_add(bytes)
                    .ok_or_else(|| Error::invalid_input("batch rechunk visible size overflow"))?;
            }
        }
        // MutableArrayData may grow value/offset buffers geometrically. Cover
        // both the copy's peak scratch and final backing, including alignment,
        // per-column ArrayData, pointer vectors, and null-bit rounding.
        let output_bytes = visible_bytes
            .checked_mul(4)
            .and_then(|bytes| {
                self.schema
                    .value()
                    .fields()
                    .len()
                    .checked_mul(4096)
                    .and_then(|metadata| bytes.checked_add(metadata))
            })
            .and_then(|bytes| bytes.checked_add(4096))
            .ok_or_else(|| Error::invalid_input("batch rechunk output workspace size overflow"))?;
        let output = MemoryOwned::<Option<Result<RecordBatch>>>::try_new(
            self.pool.as_ref(),
            "batch rechunk copied output",
            output_bytes,
            || Ok(None),
        )?
        .with_owner(self.schema.clone())?;
        let inputs = Arc::new(pieces);
        let schema = self.schema.clone();
        let task = output.into_cpu_task(
            self.pool.clone(),
            "batch rechunk copy",
            4096,
            inputs.clone(),
            move |_| Ok(copy_batches(&schema, inputs.value())),
        )?;
        let output = task.await?;
        let mut output = output.try_map(|result| result)?;
        let resident = resident_batch_bytes(output.value())?;
        output.try_shrink_workspace(resident)?;
        Ok(output)
    }

    /// Return up to the row target, flushing earlier for a configured byte target.
    /// An error or cancelled call poisons this adapter, preventing retry after
    /// partially consumed input. Dropping it releases its pending source state;
    /// already-dispatched CPU work retains its own owners until it finishes.
    pub async fn next_batch(&mut self) -> Result<Option<MemoryOwned<RecordBatch>>> {
        if self.is_failed {
            return Err(Error::invalid_input(
                "resource batch stream cannot resume after failure or cancellation",
            ));
        }
        self.is_failed = true;
        self.has_started = true;
        let output = self.next_inner().await?;
        self.is_failed = false;
        Ok(output)
    }

    async fn next_inner(&mut self) -> Result<Option<MemoryOwned<RecordBatch>>> {
        while self.queued_rows < self.target_rows
            && self
                .target_bytes
                .is_none_or(|target| self.queued_bytes < target)
        {
            if self.pieces.is_none() {
                self.pieces = Some(self.new_pieces()?);
            }
            if self
                .pieces
                .as_ref()
                .is_some_and(|pieces| pieces.value().len() == MAX_PIECES)
            {
                let consolidated = self.copy_pieces().await?;
                let parent = self.parent(consolidated)?;
                let pieces = self.new_pieces()?;
                self.pieces = Some(pieces.try_map(|mut pieces| {
                    pieces.push(Piece {
                        batch: parent.batch.value().clone(),
                        _parent: parent,
                    });
                    Ok(pieces)
                })?);
            }
            if self.pending.is_none() && !self.is_finished {
                if self.preserve_input_boundaries && self.queued_rows > 0 {
                    break;
                }
                match self.source.next().await {
                    Some(batch) => {
                        let batch = batch?;
                        if batch.value().schema().as_ref() != self.schema.value().as_ref() {
                            return Err(Error::invalid_input(
                                "resource batch input schema differs from declared schema",
                            ));
                        }
                        if batch.value().num_rows() == 0 {
                            continue;
                        }
                        self.pending = Some((self.parent(batch)?, 0));
                    }
                    None => self.is_finished = true,
                }
            }
            let Some((parent, offset)) = self.pending.take() else {
                break;
            };
            let mut rows =
                (self.target_rows - self.queued_rows).min(parent.batch.value().num_rows() - offset);
            if let Some(target) = self.target_bytes {
                let remaining = target - self.queued_bytes;
                if self.queued_rows > 0
                    && visible_batch_bytes(parent.batch.value(), offset, 1)? > remaining
                {
                    self.pending = Some((parent, offset));
                    break;
                }
                let mut low = 1;
                let mut high = rows;
                while low < high {
                    let middle = low + (high - low).div_ceil(2);
                    if visible_batch_bytes(parent.batch.value(), offset, middle)? <= remaining {
                        low = middle;
                    } else {
                        high = middle - 1;
                    }
                }
                rows = low;
            }
            let piece_bytes = visible_batch_bytes(parent.batch.value(), offset, rows)?;
            let batch = parent.batch.value().slice(offset, rows);
            let next_offset = offset
                .checked_add(rows)
                .ok_or_else(|| Error::invalid_input("batch rechunk source offset overflow"))?;
            if next_offset < parent.batch.value().num_rows() {
                self.pending = Some((parent.clone(), next_offset));
            }
            let pieces = self
                .pieces
                .take()
                .ok_or_else(|| Error::internal("missing batch rechunk queue"))?;
            self.pieces = Some(pieces.try_map(|mut pieces| {
                pieces.push(Piece {
                    batch,
                    _parent: parent,
                });
                Ok(pieces)
            })?);
            self.queued_bytes = self
                .queued_bytes
                .checked_add(piece_bytes)
                .ok_or_else(|| Error::invalid_input("batch rechunk queued byte count overflow"))?;
            self.queued_rows = self
                .queued_rows
                .checked_add(rows)
                .ok_or_else(|| Error::invalid_input("batch rechunk queued row count overflow"))?;
        }
        if self.queued_rows == 0 {
            self.pieces = None;
            return Ok(None);
        }
        let output = self.copy_pieces().await?;
        self.queued_rows = 0;
        self.queued_bytes = 0;
        Ok(Some(output))
    }
}

/// Visible flat-array bytes in a checked row range, excluding parent backing,
/// descriptors, and copy workspace. This estimate is for batching decisions;
/// reservations must account the actual retained allocations separately.
///
/// ```
/// # use arrow_array::RecordBatch;
/// # use lance_core::Result;
/// # use lance_encoding::utils::batch::visible_batch_bytes;
/// fn size(batch: &RecordBatch) -> Result<usize> {
///     visible_batch_bytes(batch, 0, batch.num_rows())
/// }
/// ```
pub fn visible_batch_bytes(batch: &RecordBatch, offset: usize, length: usize) -> Result<usize> {
    if offset
        .checked_add(length)
        .is_none_or(|end| end > batch.num_rows())
    {
        return Err(Error::invalid_input(format!(
            "batch byte range offset={offset}, length={length} exceeds rows={}",
            batch.num_rows(),
        )));
    }
    validate_copy_schema(&batch.schema())?;
    batch.columns().iter().try_fold(0_usize, |bytes, array| {
        bytes
            .checked_add(visible_array_bytes(array, offset, length)?)
            .ok_or_else(|| Error::invalid_input("visible batch byte count overflow"))
    })
}

fn copy_batches(schema: &MemoryOwned<SchemaRef>, pieces: &[Piece]) -> Result<RecordBatch> {
    let arrays = if pieces.len() == 1 {
        // Arrow concat may return a zero-copy clone for one input. A deep copy
        // prevents a small output from retaining an arbitrarily large parent.
        pieces[0]
            .batch
            .columns()
            .iter()
            .map(|array| deep_copy_array_sliced(array.as_ref()))
            .collect::<Vec<_>>()
    } else {
        concat_batches(schema.value(), pieces.iter().map(|piece| &piece.batch))?
            .columns()
            .to_vec()
    };
    // Timestamp timezones and other datatype metadata can be shared by an
    // input array. Canonicalize to the independently retained declared schema.
    let arrays = arrays
        .into_iter()
        .zip(schema.value().fields())
        .map(|(array, field)| {
            let data = array
                .to_data()
                .into_builder()
                .data_type(field.data_type().clone())
                .build()?;
            Ok(make_array(data))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new(schema.value().clone(), arrays)?)
}

/// Bound the visible value, offset and validity bytes of an array range.
///
/// Flat values and one list layer with flat children are supported. This does
/// not count retained parent capacity or copying/codec temporary allocations;
/// their owners and workspace must be admitted separately.
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_array::{ArrayRef, Int32Array};
/// # use lance_core::Result;
/// # use lance_encoding::utils::batch::visible_array_bytes;
/// # fn example() -> Result<()> {
/// let values: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
/// assert!(visible_array_bytes(&values, 1, 2)? >= 8);
/// # Ok(())
/// # }
/// ```
pub fn visible_array_bytes(array: &ArrayRef, offset: usize, length: usize) -> Result<usize> {
    if offset
        .checked_add(length)
        .is_none_or(|end| end > array.len())
    {
        return Err(Error::invalid_input(format!(
            "visible array range offset={offset}, length={length} exceeds array_length={}",
            array.len()
        )));
    }
    let data_bytes = match array.data_type() {
        DataType::Null => 0,
        DataType::Boolean => length.div_ceil(8),
        DataType::Utf8 => {
            variable_array_bytes(array.as_string::<i32>().value_offsets(), offset, length)?
        }
        DataType::LargeUtf8 => {
            variable_array_bytes(array.as_string::<i64>().value_offsets(), offset, length)?
        }
        DataType::Binary => {
            variable_array_bytes(array.as_binary::<i32>().value_offsets(), offset, length)?
        }
        DataType::LargeBinary => {
            variable_array_bytes(array.as_binary::<i64>().value_offsets(), offset, length)?
        }
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            list_array_bytes(list.values(), list.value_offsets(), offset, length)?
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            list_array_bytes(list.values(), list.value_offsets(), offset, length)?
        }
        DataType::FixedSizeList(_, dimension) if *dimension > 0 => {
            let dimension = *dimension as usize;
            let values = array.as_fixed_size_list().values();
            if values.data_type().byte_width_opt().is_none() {
                return Err(Error::not_supported(format!(
                    "primitive fixed-size-list encoder requires fixed-width items, got {}",
                    values.data_type()
                )));
            }
            let offset = offset.checked_mul(dimension).ok_or_else(|| {
                Error::invalid_input("encoder visible fixed-size-list offset overflow")
            })?;
            let length = length.checked_mul(dimension).ok_or_else(|| {
                Error::invalid_input("encoder visible fixed-size-list length overflow")
            })?;
            visible_array_bytes(values, offset, length)?
        }
        data_type => {
            let width = data_type.byte_width_opt().ok_or_else(|| {
                Error::not_supported(format!(
                    "primitive encoder has no visible workspace bound for {data_type}"
                ))
            })?;
            width.checked_mul(length).ok_or_else(|| {
                Error::invalid_input(format!(
                    "primitive encoder visible value size overflow: width={width}, length={length}"
                ))
            })?
        }
    };
    data_bytes
        .checked_add(length.div_ceil(8))
        .ok_or_else(|| Error::invalid_input("primitive encoder visible validity size overflow"))
}

fn list_array_bytes<T: arrow_buffer::ArrowNativeType>(
    values: &ArrayRef,
    offsets: &[T],
    offset: usize,
    length: usize,
) -> Result<usize> {
    if values.data_type().is_nested() {
        return Err(Error::not_supported(
            "resource list copies require flat child values",
        ));
    }
    let end = offset
        .checked_add(length)
        .ok_or_else(|| Error::invalid_input("visible list row range overflow"))?;
    let first = offsets
        .get(offset)
        .and_then(|value| value.to_usize())
        .ok_or_else(|| Error::invalid_input("first list offset is absent or negative"))?;
    let last = offsets
        .get(end)
        .and_then(|value| value.to_usize())
        .ok_or_else(|| Error::invalid_input("last list offset is absent or negative"))?;
    let count = last
        .checked_sub(first)
        .ok_or_else(|| Error::invalid_input("visible list offsets are reversed"))?;
    let offsets = length
        .checked_add(1)
        .and_then(|rows| rows.checked_mul(size_of::<T>()))
        .ok_or_else(|| Error::invalid_input("visible list offset size overflow"))?;
    visible_array_bytes(values, first, count)?
        .checked_add(offsets)
        .ok_or_else(|| Error::invalid_input("visible list child size overflow"))
}

fn variable_array_bytes<T: arrow_buffer::ArrowNativeType>(
    offsets: &[T],
    offset: usize,
    length: usize,
) -> Result<usize> {
    let end = offset
        .checked_add(length)
        .ok_or_else(|| Error::invalid_input("encoder visible row range overflow"))?;
    let start_byte = offsets
        .get(offset)
        .and_then(|value| value.to_usize())
        .ok_or_else(|| {
            Error::invalid_input("encoder first variable offset is absent or negative")
        })?;
    let end_byte = offsets
        .get(end)
        .and_then(|value| value.to_usize())
        .ok_or_else(|| {
            Error::invalid_input("encoder last variable offset is absent or negative")
        })?;
    let data_bytes = end_byte
        .checked_sub(start_byte)
        .ok_or_else(|| Error::invalid_input("encoder variable offsets are reversed"))?;
    let offset_bytes = length
        .checked_add(1)
        .and_then(|items| items.checked_mul(size_of::<T>()))
        .ok_or_else(|| Error::invalid_input("encoder variable offset size overflow"))?;
    data_bytes
        .checked_add(offset_bytes)
        .ok_or_else(|| Error::invalid_input("encoder visible variable size overflow"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::{Int32Array, StringArray, cast::AsArray};
    use arrow_schema::{Field, Schema};
    use futures::{FutureExt, stream};
    use rstest::rstest;

    #[derive(Debug)]
    struct Pool {
        used: Arc<AtomicUsize>,
        peak: AtomicUsize,
        input_used: Arc<AtomicUsize>,
        limit: usize,
        // CPU task control and workspace reservations share the same stage.
        denied_reservation: Option<(&'static str, usize)>,
        matching_reservations: AtomicUsize,
    }

    struct Charge(Arc<AtomicUsize>, usize, Option<Arc<AtomicUsize>>);

    impl Drop for Charge {
        #[cfg_attr(coverage, coverage(off))]
        fn drop(&mut self) {
            self.0.fetch_sub(self.1, Ordering::Relaxed);
            if let Some(input) = &self.2 {
                input.fetch_sub(self.1, Ordering::Relaxed);
            }
        }
    }

    impl MemoryReserver for Pool {
        #[cfg_attr(coverage, coverage(off))]
        fn reserve(&self, stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>> {
            if self
                .denied_reservation
                .is_some_and(|(denied_stage, deny_at)| {
                    stage == denied_stage
                        && self.matching_reservations.fetch_add(1, Ordering::Relaxed) + 1 == deny_at
                })
            {
                return Err(Error::execution(format!(
                    "{stage}: requested_bytes={bytes}, injected denial"
                )));
            }
            let previous = self
                .used
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                    used.checked_add(bytes).filter(|sum| *sum <= self.limit)
                })
                .map_err(|used| {
                    Error::execution(format!(
                        "{stage}: requested_bytes={bytes}, budget_bytes={}, used_bytes={used}",
                        self.limit
                    ))
                })?;
            self.peak.fetch_max(previous + bytes, Ordering::Relaxed);
            let input = (stage == "test input").then(|| {
                self.input_used.fetch_add(bytes, Ordering::Relaxed);
                self.input_used.clone()
            });
            Ok(Box::new(Charge(self.used.clone(), bytes, input)))
        }
    }

    #[cfg_attr(coverage, coverage(off))]
    fn pool(denied_reservation: Option<(&'static str, usize)>) -> Arc<Pool> {
        Arc::new(Pool {
            used: Arc::default(),
            peak: AtomicUsize::new(0),
            input_used: Arc::default(),
            limit: 2 * 1024 * 1024,
            denied_reservation,
            matching_reservations: AtomicUsize::new(0),
        })
    }

    #[cfg_attr(coverage, coverage(off))]
    fn schema(pool: &Pool) -> Arc<MemoryOwned<SchemaRef>> {
        Arc::new(
            MemoryOwned::try_new(pool, "test schema", 4096, || {
                Ok(Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int32, false),
                    Field::new("text", DataType::Utf8, true),
                ])))
            })
            .unwrap(),
        )
    }

    #[cfg_attr(coverage, coverage(off))]
    fn source(
        pool: Arc<Pool>,
        schema: Arc<MemoryOwned<SchemaRef>>,
        rows: usize,
        batch_rows: usize,
    ) -> BoxStream<'static, Result<MemoryOwned<RecordBatch>>> {
        stream::iter((0..rows).step_by(batch_rows))
            .map(move |start| {
                MemoryOwned::try_new(pool.as_ref(), "test input", 4096 + batch_rows * 128, || {
                    let end = (start + batch_rows).min(rows);
                    let values = (start..end)
                        .map(|i| (i % 3 != 0).then(|| format!("value-{i}")))
                        .collect::<Vec<_>>();
                    Ok(RecordBatch::try_new(
                        schema.value().clone(),
                        vec![
                            Arc::new(Int32Array::from(
                                (start..end).map(|i| i as i32).collect::<Vec<_>>(),
                            )),
                            Arc::new(StringArray::from(values)),
                        ],
                    )?)
                })
                .and_then(|batch| batch.with_owner(schema.clone()))
            })
            .boxed()
    }

    #[rstest]
    #[case::empty(0, 1, 8)]
    #[case::one(1, 1, 8)]
    #[case::exact(64, 8, 16)]
    #[case::split_parent(67, 67, 3)]
    #[case::consolidate(97, 1, 64)]
    #[case::multiple_consolidations(129, 1, 128)]
    #[tokio::test]
    async fn resource_batch_rechunk_exact_values(
        #[case] rows: usize,
        #[case] batch_rows: usize,
        #[case] target: usize,
    ) {
        let pool = pool(None);
        let schema = schema(&pool);
        let source = source(pool.clone(), schema.clone(), rows, batch_rows);
        let mut batches =
            ResourceBatchStream::try_new(source, schema.clone(), pool.clone(), target).unwrap();
        drop(schema);
        let mut offset = 0;
        while let Some(batch) = batches.next_batch().await.unwrap() {
            assert_eq!(batch.value().num_rows(), target.min(rows - offset));
            let ids = batch.value()["id"].as_primitive::<arrow_array::types::Int32Type>();
            let text = batch.value()["text"].as_string::<i32>();
            for row in 0..batch.value().num_rows() {
                let value = row + offset;
                assert_eq!(ids.value(row), value as i32);
                if value % 3 == 0 {
                    assert!(arrow_array::Array::is_null(text, row));
                } else {
                    assert_eq!(text.value(row), format!("value-{value}"));
                }
            }
            offset += batch.value().num_rows();
        }
        assert_eq!(offset, rows);
        assert!(batches.next_batch().await.unwrap().is_none());
        assert!(pool.peak.load(Ordering::Relaxed) <= pool.limit);
        drop(batches);
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[rstest]
    #[case::tiny(1)]
    #[case::small(48)]
    #[case::large(4096)]
    #[tokio::test]
    async fn resource_batch_rechunk_byte_target(#[case] target: usize) {
        let pool = pool(None);
        let schema = schema(&pool);
        let input = source(pool.clone(), schema.clone(), 67, 17);
        let mut batches = ResourceBatchStream::try_new(input, schema, pool.clone(), 64)
            .unwrap()
            .with_byte_target(target)
            .unwrap();
        let mut offset = 0;
        while let Some(batch) = batches.next_batch().await.unwrap() {
            let batch = batch.value();
            assert!(batch.num_rows() > 0 && batch.num_rows() <= 64);
            assert!(
                batch.num_rows() == 1
                    || visible_batch_bytes(batch, 0, batch.num_rows()).unwrap() <= target
            );
            let ids = batch["id"].as_primitive::<arrow_array::types::Int32Type>();
            for row in 0..batch.num_rows() {
                assert_eq!(ids.value(row), (offset + row) as i32);
            }
            offset += batch.num_rows();
            let error = visible_batch_bytes(batch, batch.num_rows(), 1).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("exceeds rows"));
        }
        assert_eq!(offset, 67);
        drop(batches);
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[rstest]
    #[case::list(false, false)]
    #[case::large_list(true, false)]
    #[case::vector(false, true)]
    #[tokio::test]
    async fn resource_batch_nested_arrays(
        #[case] large: bool,
        #[case] vector: bool,
        #[values(false, true)] sliced: bool,
    ) {
        let values: arrow_array::ArrayRef = if vector {
            Arc::new(arrow_array::FixedSizeListArray::from_iter_primitive::<
                arrow_array::types::Int32Type,
                _,
                _,
            >(
                [
                    None,
                    Some(vec![Some(1), None, Some(2)]),
                    Some(vec![None, None, None]),
                    Some(vec![Some(3), Some(4), Some(5)]),
                ],
                3,
            ))
        } else {
            let array =
                arrow_array::ListArray::from_iter_primitive::<arrow_array::types::Int32Type, _, _>(
                    [
                        None,
                        Some(vec![]),
                        Some(vec![Some(1), None, Some(2)]),
                        Some(vec![None]),
                        Some(vec![]),
                    ],
                );
            if large {
                let data_type =
                    DataType::LargeList(Arc::new(Field::new("item", DataType::Int32, true)));
                arrow_cast::cast(&array, &data_type).unwrap()
            } else {
                Arc::new(array)
            }
        };
        let values = if sliced {
            values.slice(1, values.len() - 1)
        } else {
            values
        };
        let pool = pool(None);
        let schema = Arc::new(
            MemoryOwned::try_new(pool.as_ref(), "test schema", 8192, || {
                Ok(Arc::new(Schema::new(vec![Field::new(
                    "value",
                    values.data_type().clone(),
                    true,
                )])))
            })
            .unwrap(),
        );
        let raw = RecordBatch::try_new(schema.value().clone(), vec![values.clone()]).unwrap();
        let input = MemoryOwned::try_new(
            pool.as_ref(),
            "test input",
            raw.get_array_memory_size() * 4 + 8192,
            || Ok(raw),
        )
        .unwrap()
        .with_owner(schema.clone())
        .unwrap();
        let input = stream::iter([Ok(input)]).boxed();
        let mut batches = ResourceBatchStream::try_new(input, schema, pool.clone(), 2)
            .unwrap()
            .with_byte_target(24)
            .unwrap();
        let mut offset = 0;
        while let Some(batch) = batches.next_batch().await.unwrap() {
            assert_eq!(
                batch.value().column(0).to_data(),
                values.slice(offset, batch.value().num_rows()).to_data()
            );
            offset += batch.value().num_rows();
        }
        assert_eq!(offset, values.len());
        assert_eq!(pool.input_used.load(Ordering::Relaxed), 0);
        drop(batches);
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[rstest]
    #[case::zero(0, false)]
    #[case::duplicate(1, true)]
    #[case::polled(1, false)]
    #[tokio::test]
    async fn resource_batch_rechunk_byte_configuration(
        #[case] target: usize,
        #[case] duplicate: bool,
    ) {
        let pool = pool(None);
        let schema = schema(&pool);
        let mut batches =
            ResourceBatchStream::try_new(stream::empty().boxed(), schema, pool.clone(), 8).unwrap();
        if duplicate {
            batches = batches.with_byte_target(1).unwrap();
        } else if target != 0 {
            assert!(batches.next_batch().await.unwrap().is_none());
        }
        let error = batches.with_byte_target(target).err().unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("before polling"));
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn resource_batch_rechunk_input_boundaries_release_before_next_poll() {
        let pool = pool(None);
        let schema = schema(&pool);
        let source_pool = pool.clone();
        let input = source(pool.clone(), schema.clone(), 6, 2)
            .inspect(move |_| {
                // Only the newly produced input is still charged: the previous
                // parent's pages must disappear before this source is polled.
                assert!(source_pool.input_used.load(Ordering::Relaxed) < 8192);
            })
            .boxed();
        let mut batches = ResourceBatchStream::try_new(input, schema, pool.clone(), 128)
            .unwrap()
            .with_input_boundaries()
            .unwrap();
        for start in [0, 2, 4] {
            let batch = batches.next_batch().await.unwrap().unwrap();
            assert_eq!(batch.value().num_rows(), 2);
            assert_eq!(
                batch.value()["id"]
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .value(0),
                start
            );
            assert_eq!(pool.input_used.load(Ordering::Relaxed), 0);
        }
        assert!(batches.next_batch().await.unwrap().is_none());
        drop(batches);
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[rstest]
    #[case::duplicate(true)]
    #[case::polled(false)]
    #[tokio::test]
    async fn resource_batch_rechunk_input_boundary_configuration(#[case] duplicate: bool) {
        let pool = pool(None);
        let schema = schema(&pool);
        let mut batches =
            ResourceBatchStream::try_new(stream::empty().boxed(), schema, pool.clone(), 8).unwrap();
        if duplicate {
            batches = batches.with_input_boundaries().unwrap();
        } else {
            assert!(batches.next_batch().await.unwrap().is_none());
        }
        let error = batches.with_input_boundaries().err().unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("once before polling"));
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn resource_batch_rechunk_copied_output_releases_parent() {
        let pool = pool(None);
        let schema = schema(&pool);
        let source = source(pool.clone(), schema.clone(), 4096, 4096);
        let mut batches =
            ResourceBatchStream::try_new(source, schema.clone(), pool.clone(), 4096).unwrap();
        drop(schema);
        let output = batches.next_batch().await.unwrap().unwrap();
        // Source and its schema references can disappear while the independently
        // copied output, including its declared schema, remains valid.
        drop(batches);
        assert_eq!(pool.input_used.load(Ordering::Relaxed), 0);
        let output_bytes = pool.used.load(Ordering::Relaxed);
        assert!(output_bytes > 0);
        assert_eq!(output.value().num_rows(), 4096);
        assert!(output.value()["id"].get_array_memory_size() < 32 * 1024);
        drop(output);
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[rstest]
    #[case::queue("batch rechunk queue", 1)]
    #[case::parent("batch rechunk parent", 1)]
    #[case::output("batch rechunk copied output", 1)]
    #[case::cpu_control("batch rechunk copy", 1)]
    #[case::cpu_workspace("batch rechunk copy", 2)]
    #[tokio::test]
    async fn resource_batch_rechunk_denial_and_retry(
        #[case] stage: &'static str,
        #[case] deny_at: usize,
    ) {
        let pool = pool(Some((stage, deny_at)));
        let schema = schema(&pool);
        let source = source(pool.clone(), schema.clone(), 3, 1);
        let mut batches = ResourceBatchStream::try_new(source, schema, pool.clone(), 3).unwrap();
        let error = batches.next_batch().await.err().unwrap();
        assert!(matches!(error, Error::Execution { .. }));
        assert!(error.to_string().contains(stage));
        assert!(error.to_string().contains("injected denial"));
        let error = batches.next_batch().await.err().unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("cannot resume"));
        drop(batches);
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn resource_batch_rechunk_cancel_pending_source() {
        let pool = pool(None);
        let schema = schema(&pool);
        let mut batches =
            ResourceBatchStream::try_new(stream::pending().boxed(), schema, pool.clone(), 8)
                .unwrap();
        assert!(batches.next_batch().now_or_never().is_none());
        let error = batches.next_batch().await.err().unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("cancellation"));
        drop(batches);
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn resource_batch_rechunk_zero_target_does_not_poll() {
        let pool = pool(None);
        let schema = schema(&pool);
        let source = stream::poll_fn(
            |_| -> std::task::Poll<Option<Result<MemoryOwned<RecordBatch>>>> {
                panic!("invalid target must not poll the source")
            },
        )
        .boxed();
        let error = ResourceBatchStream::try_new(source, schema, pool.clone(), 0)
            .err()
            .unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("target_rows=0"));
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn resource_batch_rechunk_source_error_is_terminal() {
        let pool = pool(None);
        let schema = schema(&pool);
        let source = source(pool.clone(), schema.clone(), 1, 1)
            .chain(stream::once(async {
                Err(Error::execution("injected source failure"))
            }))
            .chain(stream::poll_fn(
                |_| -> std::task::Poll<Option<Result<MemoryOwned<RecordBatch>>>> {
                    panic!("failed source must never be polled again")
                },
            ))
            .boxed();
        let mut batches = ResourceBatchStream::try_new(source, schema, pool.clone(), 8).unwrap();
        let error = batches.next_batch().await.err().unwrap();
        assert!(matches!(error, Error::Execution { .. }));
        assert!(error.to_string().contains("injected source failure"));
        let error = batches.next_batch().await.err().unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("cannot resume"));
        drop(batches);
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn resource_batch_rechunk_unsupported_schema_does_not_poll() {
        let pool = pool(None);
        let schema = Arc::new(
            MemoryOwned::try_new(pool.as_ref(), "test schema", 4096, || {
                Ok(Arc::new(Schema::new(vec![Field::new(
                    "view",
                    DataType::Utf8View,
                    true,
                )])))
            })
            .unwrap(),
        );
        let source = stream::poll_fn(
            |_| -> std::task::Poll<Option<Result<MemoryOwned<RecordBatch>>>> {
                panic!("unsupported schema must not poll input")
            },
        )
        .boxed();
        let error = ResourceBatchStream::try_new(source, schema, pool.clone(), 8)
            .err()
            .unwrap();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("Utf8View"));
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[rstest]
    #[case::empty(0, false, false, true)]
    #[case::ascending(8, false, false, true)]
    #[case::descending(8, false, true, true)]
    #[case::nulls_last(8, false, false, false)]
    #[case::descending_nulls_last(8, false, true, false)]
    #[case::all_null(8, true, false, true)]
    #[tokio::test]
    async fn resource_batch_sort_copied_values(
        #[case] rows: usize,
        #[case] all_null: bool,
        #[case] descending: bool,
        #[case] nulls_first: bool,
    ) {
        let pool = pool(None);
        let schema = schema(&pool);
        let input = MemoryOwned::try_new(pool.as_ref(), "test input", 8192, || {
            Ok(RecordBatch::try_new(
                schema.value().clone(),
                vec![
                    Arc::new(Int32Array::from((0..rows as i32).rev().collect::<Vec<_>>())),
                    Arc::new(StringArray::from(
                        (0..rows)
                            .rev()
                            .map(|id| (!all_null && id >= 2).then(|| format!("value-{id:04}")))
                            .collect::<Vec<_>>(),
                    )),
                ],
            )?)
        })
        .unwrap()
        .with_owner(schema.clone())
        .unwrap();
        let output = sort_batch_with_resources(
            pool.clone(),
            schema.clone(),
            input,
            "text",
            arrow_schema::SortOptions {
                descending,
                nulls_first,
            },
        )
        .unwrap()
        .await
        .unwrap();
        assert_eq!(pool.input_used.load(Ordering::Relaxed), 0);
        let ids = output.value()["id"].as_primitive::<arrow_array::types::Int32Type>();
        let text = output.value()["text"].as_string::<i32>();
        let null_count = if all_null { rows } else { rows.min(2) };
        let mut seen = vec![false; rows];
        let mut non_null_ids = Vec::with_capacity(rows - null_count);
        for row in 0..rows {
            let id = ids.value(row) as usize;
            assert!(!seen[id]);
            seen[id] = true;
            assert_eq!(
                arrow_array::Array::is_null(text, row),
                if nulls_first {
                    row < null_count
                } else {
                    row >= rows - null_count
                }
            );
            if !arrow_array::Array::is_null(text, row) {
                assert_eq!(text.value(row), format!("value-{id:04}"));
                non_null_ids.push(id);
            }
        }
        assert!(seen.into_iter().all(|value| value));
        let mut expected_ids = (null_count..rows).collect::<Vec<_>>();
        if descending {
            expected_ids.reverse();
        }
        assert_eq!(non_null_ids, expected_ids);
        drop(schema);
        assert_eq!(output.value().num_rows(), rows);
        drop(output);
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[rstest]
    #[case::output("sorted batch output", 1)]
    #[case::control("sort batch", 1)]
    #[case::workspace("sort batch", 2)]
    #[tokio::test]
    async fn resource_batch_sort_denies_before_kernel(
        #[case] stage: &'static str,
        #[case] deny_at: usize,
    ) {
        let pool = pool(Some((stage, deny_at)));
        let schema = schema(&pool);
        let input = source(pool.clone(), schema.clone(), 3, 3)
            .next()
            .await
            .unwrap()
            .unwrap();
        let result = match sort_batch_with_resources(
            pool.clone(),
            schema.clone(),
            input,
            "text",
            Default::default(),
        ) {
            Ok(task) => task.await,
            Err(error) => Err(error),
        };
        let error = result.err().unwrap();
        assert!(matches!(error, Error::Execution { .. }));
        assert!(error.to_string().contains(stage));
        assert!(error.to_string().contains("injected denial"));
        drop(schema);
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn resource_batch_sort_slice_releases_full_parent() {
        let pool = pool(None);
        let schema = schema(&pool);
        let parent = Arc::new(
            source(pool.clone(), schema.clone(), 4096, 4096)
                .next()
                .await
                .unwrap()
                .unwrap(),
        );
        let input = MemoryOwned::try_new(pool.as_ref(), "test sort slice", 4096, || {
            Ok(parent.value().slice(1024, 3))
        })
        .unwrap()
        .with_owner(parent)
        .unwrap();
        let output = sort_batch_with_resources(
            pool.clone(),
            schema.clone(),
            input,
            "id",
            Default::default(),
        )
        .unwrap()
        .await
        .unwrap();
        assert_eq!(pool.input_used.load(Ordering::Relaxed), 0);
        assert_eq!(output.value().num_rows(), 3);
        assert_eq!(
            output.value()["id"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .values(),
            &[1024, 1025, 1026]
        );
        assert!(output.value()["text"].get_array_memory_size() < 4096);
        drop(schema);
        drop(output);
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn resource_batch_sort_float_total_order() {
        let pool = pool(None);
        let schema = Arc::new(
            MemoryOwned::try_new(pool.as_ref(), "test schema", 4096, || {
                Ok(Arc::new(Schema::new(vec![Field::new(
                    "value",
                    DataType::Float64,
                    false,
                )])))
            })
            .unwrap(),
        );
        let values = [
            f64::NAN,
            -0.0,
            0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -f64::NAN,
        ];
        let mut expected = values;
        expected.sort_by(f64::total_cmp);
        let input = MemoryOwned::try_new(pool.as_ref(), "test input", 8192, || {
            Ok(RecordBatch::try_new(
                schema.value().clone(),
                vec![Arc::new(arrow_array::Float64Array::from(values.to_vec()))],
            )?)
        })
        .unwrap()
        .with_owner(schema.clone())
        .unwrap();
        let output = sort_batch_with_resources(
            pool.clone(),
            schema.clone(),
            input,
            "value",
            Default::default(),
        )
        .unwrap()
        .await
        .unwrap();
        let actual = output.value()["value"].as_primitive::<arrow_array::types::Float64Type>();
        for (actual, expected) in actual.values().iter().zip(expected) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
        drop(schema);
        drop(output);
        assert_eq!(pool.used.load(Ordering::Relaxed), 0);
    }
}
