// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded input buffering for a single atomic write.

use arrow::array::ArrayData;
use arrow_array::{Array, ArrayRef, RecordBatch, make_array};
use arrow_schema::DataType;
use lance_arrow::deepcopy::{
    deep_copy_array_data, deep_copy_array_sliced, deep_copy_buffer, deep_copy_nulls,
};
use lance_core::{Error, Result};

use super::ShardWriterConfig;

fn is_byte_array(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary
    )
}

// Match the copy below. Only byte arrays rebase their offsets. Other buffers
// (including view data and validity bitmaps) are copied at their full length.
fn copy_payload_bytes(data: &ArrayData) -> Result<usize> {
    if is_byte_array(data.data_type()) {
        return Ok(data.get_slice_memory_size()?);
    }
    let mut bytes = data.nulls().map_or(0, |nulls| nulls.buffer().len());
    for buffer in data.buffers() {
        bytes = bytes.saturating_add(buffer.len());
    }
    for child in data.child_data() {
        bytes = bytes.saturating_add(copy_payload_bytes(child)?);
    }
    Ok(bytes)
}

fn copy_input_array(array: &dyn Array) -> Result<ArrayRef> {
    if is_byte_array(array.data_type()) {
        return Ok(deep_copy_array_sliced(array));
    }
    let data = array.to_data();
    if data.child_data().is_empty() {
        return Ok(make_array(deep_copy_array_data(&data)));
    }
    // A generic slice copy can share dictionary values with the reader.
    // Preserve the keys and recursively detach every child, including byte slices.
    let (data_type, len, nulls, offset, buffers, children) = data.into_parts();
    let children = children
        .into_iter()
        .map(|child| Ok(copy_input_array(make_array(child).as_ref())?.to_data()))
        .collect::<Result<Vec<_>>>()?;
    let copy = ArrayData::builder(data_type)
        .len(len)
        .offset(offset)
        .nulls(deep_copy_nulls(nulls.as_ref()))
        .buffers(buffers.iter().map(deep_copy_buffer).collect())
        .child_data(children)
        .build()?;
    Ok(make_array(copy))
}

/// Buffers an atomic put or delete while enforcing input byte, row, and batch limits.
///
/// This bounds conversion of a reader before handing its batches to
/// [`super::ShardWriter`]. It does not write anything itself.
#[derive(Debug)]
pub struct WriteBatchBuffer {
    batches: Vec<RecordBatch>,
    rows: usize,
    bytes: usize,
    max_bytes: usize,
    max_rows: Option<usize>,
    max_batches: Option<usize>,
}

impl WriteBatchBuffer {
    /// Create an empty buffer with a positive byte budget and the writer's MemTable limits.
    ///
    /// WAL-only writers have no row or batch cap. Bytes count Arrow array memory and
    /// batch structures, conservatively counting shared buffers more than once.
    /// The producer must allocate each batch before it can be checked, so peak
    /// input memory can exceed `max_bytes` by one incoming batch and its
    /// temporary copy when using [`Self::push_copy`].
    ///
    /// ```
    /// # use lance::Result;
    /// # use lance::dataset::mem_wal::write::{ShardWriterConfig, WriteBatchBuffer};
    /// # use arrow_array::RecordBatch;
    /// # fn example(config: &ShardWriterConfig, batch: RecordBatch) -> Result<()> {
    /// let mut buffer = WriteBatchBuffer::new(config, 64 * 1024 * 1024)?;
    /// buffer.push(batch)?;
    /// let batches = buffer.into_batches();
    /// # Ok(())
    /// # }
    /// ```
    pub fn new(config: &ShardWriterConfig, max_bytes: usize) -> Result<Self> {
        if max_bytes == 0 {
            return Err(Error::invalid_input("max_bytes must be positive, got 0"));
        }
        Ok(Self {
            batches: Vec::new(),
            rows: 0,
            bytes: 0,
            max_bytes,
            max_rows: config.enable_memtable.then_some(config.max_memtable_rows),
            max_batches: config
                .enable_memtable
                .then_some(config.max_memtable_batches),
        })
    }

    /// Retain a batch only if the resulting input fits all limits.
    ///
    /// A single oversized batch is rejected without splitting it. On error,
    /// the batch is dropped and the previously buffered input is unchanged.
    pub fn push(&mut self, batch: RecordBatch) -> Result<()> {
        let rows = self.check_counts(batch.num_rows())?;
        self.retain(batch, rows)
    }

    /// Copy a batch from a reader that may reuse its buffers or retain foreign allocations.
    ///
    /// Check the row and batch limits and reject buffer contents that cannot fit
    /// before copying. The final check includes Arrow allocation and array overhead.
    ///
    /// ```
    /// # use lance::dataset::mem_wal::write::WriteBatchBuffer;
    /// # use arrow_array::RecordBatch;
    /// # fn example(buffer: &mut WriteBatchBuffer, batch: &RecordBatch) -> lance::Result<()> {
    /// buffer.push_copy(batch)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn push_copy(&mut self, batch: &RecordBatch) -> Result<()> {
        let rows = self.check_counts(batch.num_rows())?;
        // Only inspect individual buffers if the source allocation exceeds the budget.
        if batch.get_array_memory_size() > self.max_bytes - self.bytes {
            let mut payload = 0usize;
            for column in batch.columns() {
                payload = payload.saturating_add(copy_payload_bytes(&column.to_data())?);
            }
            self.checked_bytes(payload)?;
        }
        let columns = batch
            .columns()
            .iter()
            .map(|column| copy_input_array(column.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        self.retain(RecordBatch::try_new(batch.schema(), columns)?, rows)
    }

    fn check_counts(&self, batch_rows: usize) -> Result<usize> {
        if let Some(max_batches) = self.max_batches
            && self.batches.len() >= max_batches
        {
            return Err(Error::invalid_input(format!(
                "write buffer of {} batches exceeds max_memtable_batches={max_batches}: \
                 combine batches or raise max_memtable_batches",
                self.batches.len() + 1
            )));
        }
        let rows = self
            .rows
            .checked_add(batch_rows)
            .ok_or_else(|| Error::invalid_input("write buffer row count exceeds usize::MAX"))?;
        if let Some(max_rows) = self.max_rows
            && rows > max_rows
        {
            return Err(Error::invalid_input(format!(
                "write buffer of {rows} rows exceeds max_memtable_rows={max_rows}: \
                 split the write, or raise max_memtable_rows"
            )));
        }
        Ok(rows)
    }

    fn checked_bytes(&self, batch_bytes: usize) -> Result<usize> {
        let bytes = self
            .bytes
            .checked_add(batch_bytes)
            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<RecordBatch>()))
            .ok_or_else(|| Error::invalid_input("write buffer byte count exceeds usize::MAX"))?;
        if bytes > self.max_bytes {
            return Err(Error::invalid_input(format!(
                "write buffer of {bytes} bytes exceeds max_bytes={}: \
                 split the write, or raise max_bytes",
                self.max_bytes
            )));
        }
        Ok(bytes)
    }

    fn retain(&mut self, batch: RecordBatch, rows: usize) -> Result<()> {
        self.bytes = self.checked_bytes(batch.get_array_memory_size())?;
        self.rows = rows;
        self.batches.push(batch);
        Ok(())
    }

    /// Finish buffering without writing; pass these batches to put or delete.
    pub fn into_batches(self) -> Vec<RecordBatch> {
        self.batches
    }
}
