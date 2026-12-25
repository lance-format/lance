// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Private, disposable IPC frames under the operation's shared scratch quota.

use std::sync::Arc;

use arrow::buffer::Buffer;
use arrow_array::{RecordBatch, make_array};
use arrow_ipc::{
    reader::StreamDecoder,
    writer::{IpcWriteOptions, StreamWriter},
};
use arrow_schema::{DataType, Schema, SchemaRef};
use lance_arrow::DataTypeExt;
use lance_core::{
    Error, Result,
    utils::tokio::{MemoryOwned, cpu_task_with_resources},
};
use lance_io::{
    spill::Spill,
    traits::{Reader, Writer},
};
use tokio::io::AsyncWriteExt;

use super::batch_backing_bytes;
use crate::resources::IndexBuildResources;

const HEADER_BYTES: usize = 32;
const FRAME_MAGIC: u64 = u64::from_le_bytes(*b"LNSORT01");

fn schema_workspace(schema: &Schema) -> Result<usize> {
    if schema.fields().is_empty() {
        return Err(Error::not_supported(
            "batch spill requires at least one flat column",
        ));
    }
    let mut bytes = 8192_usize;
    for field in schema.fields() {
        let data_type = field.data_type();
        let is_variable = matches!(
            data_type,
            DataType::Null
                | DataType::Boolean
                | DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Binary
                | DataType::LargeBinary
        );
        if !is_variable
            && (data_type.is_nested()
                || matches!(data_type, DataType::FixedSizeBinary(_))
                || !data_type.byte_width_opt().is_some_and(|width| width <= 32))
        {
            return Err(Error::not_supported(format!(
                "batch spill has no flat workspace bound for field={}, data_type={data_type}",
                field.name(),
            )));
        }
        let mut text_bytes = field.name().len();
        if let DataType::Timestamp(_, Some(timezone)) = data_type {
            text_bytes = text_bytes
                .checked_add(timezone.len())
                .ok_or_else(|| Error::invalid_input("spill schema timezone size overflow"))?;
        }
        for (key, value) in field.metadata() {
            text_bytes = text_bytes
                .checked_add(key.len())
                .and_then(|bytes| bytes.checked_add(value.len()))
                .ok_or_else(|| Error::invalid_input("spill field metadata size overflow"))?;
            bytes = bytes
                .checked_add(1024)
                .ok_or_else(|| Error::invalid_input("spill field metadata descriptors overflow"))?;
        }
        bytes = text_bytes
            .checked_mul(8)
            .and_then(|text| text.checked_add(4096))
            .and_then(|field| bytes.checked_add(field))
            .ok_or_else(|| Error::invalid_input("spill schema workspace overflow"))?;
    }
    for (key, value) in schema.metadata() {
        bytes = key
            .len()
            .checked_add(value.len())
            .and_then(|text| text.checked_mul(8))
            .and_then(|text| text.checked_add(1024))
            .and_then(|metadata| bytes.checked_add(metadata))
            .ok_or_else(|| Error::invalid_input("spill schema metadata size overflow"))?;
    }
    Ok(bytes)
}

fn decode_workspace(payload_bytes: usize, schema_bytes: usize) -> Result<usize> {
    payload_bytes
        .checked_mul(4)
        .and_then(|bytes| {
            schema_bytes
                .checked_mul(4)
                .and_then(|schema| bytes.checked_add(schema))
        })
        .and_then(|bytes| bytes.checked_add(65536))
        .ok_or_else(|| Error::invalid_input("spill frame decode workspace overflow"))
}

/// Append accounted flat batches to one shared-quota intermediate run.
///
/// Each frame is an uncompressed IPC stream with a fixed-size allocation
/// header. This is disposable execution scratch, not a stored index format.
/// The writer preserves batch/row order; callers sort before appending.
/// A failed or cancelled append poisons the writer, preventing partial reuse.
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_schema::SchemaRef;
/// # use lance_core::{Result, utils::tokio::MemoryOwned};
/// # use lance_index::{resources::IndexBuildResources, scalar::sort::BatchSpillWriter};
/// # async fn example(schema: Arc<MemoryOwned<SchemaRef>>, resources: Arc<IndexBuildResources>) -> Result<()> {
/// let writer = BatchSpillWriter::try_new(schema, resources).await?;
/// let run = Arc::new(writer.finish().await?);
/// assert_eq!(run.num_rows(), 0);
/// let mut reader = run.reader().await?;
/// assert!(reader.next_batch().await?.is_none());
/// # Ok(())
/// # }
/// ```
pub struct BatchSpillWriter {
    writer: Box<dyn Writer>,
    spill: Box<dyn Spill>,
    schema: Arc<MemoryOwned<SchemaRef>>,
    resources: Arc<IndexBuildResources>,
    schema_bytes: usize,
    frames: u64,
    rows: u64,
    is_pending: bool,
    control: Box<dyn Send + Sync>,
}

impl BatchSpillWriter {
    /// Validate the flat schema and reserve state before creating scratch.
    pub async fn try_new(
        schema: Arc<MemoryOwned<SchemaRef>>,
        resources: Arc<IndexBuildResources>,
    ) -> Result<Self> {
        let schema_bytes = schema_workspace(schema.value())?;
        let pool = resources.scratch_memory_pool();
        let control = pool.reserve("batch spill writer state", 16384)?;
        let store = resources.spill_store();
        let (writer, spill) = store.new_spill().await?;
        Ok(Self {
            writer,
            spill,
            schema,
            resources,
            schema_bytes,
            frames: 0,
            rows: 0,
            is_pending: false,
            control,
        })
    }

    /// Serialize and append a complete batch, retaining input and encoded
    /// workspace through actual CPU/I/O completion. Empty batches are allowed.
    pub async fn append(&mut self, batch: MemoryOwned<RecordBatch>) -> Result<()> {
        if self.is_pending {
            return Err(Error::invalid_input(
                "batch spill cannot resume after failed or cancelled append",
            ));
        }
        self.is_pending = true;
        if batch.value().schema().as_ref() != self.schema.value().as_ref() {
            return Err(Error::invalid_input(
                "batch spill input schema differs from declared schema",
            ));
        }
        let num_rows = u64::try_from(batch.value().num_rows())
            .map_err(|_| Error::invalid_input("batch spill row count does not fit u64"))?;
        let next_frames = self
            .frames
            .checked_add(1)
            .ok_or_else(|| Error::invalid_input("batch spill frame count overflow"))?;
        let next_rows = self
            .rows
            .checked_add(num_rows)
            .ok_or_else(|| Error::invalid_input("batch spill total row count overflow"))?;
        let workspace = batch_backing_bytes(batch.value())?
            .checked_mul(8)
            .and_then(|bytes| {
                self.schema_bytes
                    .checked_mul(4)
                    .and_then(|schema| bytes.checked_add(schema))
            })
            .and_then(|bytes| {
                batch
                    .value()
                    .num_rows()
                    .checked_mul(128)
                    .and_then(|rows| bytes.checked_add(rows))
            })
            .and_then(|bytes| bytes.checked_add(65536))
            .ok_or_else(|| Error::invalid_input("spill frame serialization workspace overflow"))?;
        let pool = self.resources.scratch_memory_pool();
        let output = MemoryOwned::<Option<Result<Vec<u8>>>>::try_new(
            pool.as_ref(),
            "spill frame serialization",
            workspace,
            || Ok(None),
        )?
        .with_owner(self.schema.clone())?;
        let input = Arc::new(batch);
        let serialize_input = input.clone();
        let output = output
            .into_cpu_task(pool, "spill frame encode", 4096, input, move |_| {
                Ok(encode_batch(serialize_input.value()))
            })?
            .await?;
        let mut output = output.try_map(|result| result)?;
        output.try_shrink_workspace(output.value().capacity())?;
        let payload_len = u64::try_from(output.value().len())
            .map_err(|_| Error::invalid_input("spill frame payload size does not fit u64"))?;
        let decode_bytes =
            u64::try_from(decode_workspace(output.value().len(), self.schema_bytes)?).map_err(
                |_| Error::invalid_input("spill frame decode allowance does not fit u64"),
            )?;
        let mut header = [0_u8; HEADER_BYTES];
        for (slot, value) in header.as_chunks_mut::<8>().0.iter_mut().zip([
            FRAME_MAGIC,
            payload_len,
            decode_bytes,
            num_rows,
        ]) {
            *slot = value.to_le_bytes();
        }
        self.writer.write_all(&header).await?;
        self.writer.write_all(output.value()).await?;
        self.frames = next_frames;
        self.rows = next_rows;
        self.is_pending = false;
        Ok(())
    }

    /// Finalize scratch for reading. The returned run retains its disk quota
    /// and operation resources until all readers and raw buffer slices finish.
    pub async fn finish(mut self) -> Result<BatchSpill> {
        if self.is_pending {
            return Err(Error::invalid_input(
                "cannot finish a failed or cancelled batch spill",
            ));
        }
        let result = Writer::shutdown(&mut self.writer).await?;
        let Self {
            writer,
            spill,
            schema,
            resources,
            schema_bytes,
            frames,
            rows,
            control,
            ..
        } = self;
        drop(writer);
        Ok(BatchSpill {
            spill,
            schema,
            resources,
            schema_bytes,
            size: result.size,
            frames,
            rows,
            _control: control,
        })
    }
}

fn encode_batch(batch: &RecordBatch) -> Result<Vec<u8>> {
    let options = IpcWriteOptions::default().try_with_compression(None)?;
    let mut writer =
        StreamWriter::try_new_with_options(Vec::new(), batch.schema().as_ref(), options)?;
    writer.write(batch)?;
    writer.finish()?;
    Ok(writer.into_inner()?)
}

/// Complete, owned intermediate batch run. Dropping the final reader/handle
/// reclaims scratch through the configured store's normal ownership contract.
pub struct BatchSpill {
    spill: Box<dyn Spill>,
    pub(super) schema: Arc<MemoryOwned<SchemaRef>>,
    pub(super) resources: Arc<IndexBuildResources>,
    schema_bytes: usize,
    size: usize,
    frames: u64,
    rows: u64,
    _control: Box<dyn Send + Sync>,
}

impl BatchSpill {
    /// Total logical rows across all frames, including duplicates.
    pub fn num_rows(&self) -> u64 {
        self.rows
    }

    /// Open an independent sequential reader without losing the run's quota
    /// or operation owner. Frame buffers remain owned after the reader drops.
    pub async fn reader(self: Arc<Self>) -> Result<BatchSpillReader> {
        let control = self
            .resources
            .scratch_memory_pool()
            .reserve("batch spill reader state", 4096)?;
        let reader = self.spill.reader().await?;
        Ok(BatchSpillReader {
            reader: Arc::from(reader),
            run: self,
            position: 0,
            frames: 0,
            rows: 0,
            is_pending: false,
            _control: control,
        })
    }
}

/// Sequential reader for an owned intermediate run. Each returned batch
/// carries raw backing, schema and decode reservations independently.
pub struct BatchSpillReader {
    reader: Arc<dyn Reader>,
    run: Arc<BatchSpill>,
    position: usize,
    frames: u64,
    rows: u64,
    is_pending: bool,
    _control: Box<dyn Send + Sync>,
}

impl BatchSpillReader {
    /// Decode the next complete frame. Failure or cancellation is terminal;
    /// retry cannot expose a partially read frame or skip input rows.
    pub async fn next_batch(&mut self) -> Result<Option<MemoryOwned<RecordBatch>>> {
        if self.is_pending {
            return Err(Error::invalid_input(
                "batch spill reader cannot resume after failure or cancellation",
            ));
        }
        self.is_pending = true;
        let output = self.next_inner().await?;
        self.is_pending = false;
        Ok(output)
    }

    async fn next_inner(&mut self) -> Result<Option<MemoryOwned<RecordBatch>>> {
        if self.position == self.run.size {
            if self.frames != self.run.frames || self.rows != self.run.rows {
                return Err(Error::invalid_input(
                    "batch spill frame/row totals differ from the completed run",
                ));
            }
            return Ok(None);
        }
        let header_end = self
            .position
            .checked_add(HEADER_BYTES)
            .filter(|end| *end <= self.run.size)
            .ok_or_else(|| Error::invalid_input("batch spill has a truncated frame header"))?;
        let header = self
            .reader
            .get_range_u64(self.position as u64..header_end as u64)
            .await?;
        if header.len() != HEADER_BYTES {
            return Err(Error::invalid_input(
                "batch spill returned an incomplete frame header",
            ));
        }
        let words = header.as_ref().as_chunks::<8>().0;
        if words.len() != 4 {
            return Err(Error::invalid_input(
                "batch spill returned an incomplete frame header",
            ));
        }
        let magic = u64::from_le_bytes(words[0]);
        let payload = usize::try_from(u64::from_le_bytes(words[1]))
            .map_err(|_| Error::invalid_input("spill frame payload size does not fit usize"))?;
        let allowance = usize::try_from(u64::from_le_bytes(words[2]))
            .map_err(|_| Error::invalid_input("spill frame decode allowance does not fit usize"))?;
        let rows = u64::from_le_bytes(words[3]);
        let end = header_end
            .checked_add(payload)
            .filter(|end| *end <= self.run.size)
            .ok_or_else(|| Error::invalid_input("spill frame payload exceeds its completed run"))?;
        if magic != FRAME_MAGIC || allowance != decode_workspace(payload, self.run.schema_bytes)? {
            return Err(Error::invalid_input(
                "spill frame has an invalid allocation header",
            ));
        }
        drop(header);
        let pool = self.run.resources.scratch_memory_pool();
        let bytes = self
            .reader
            .get_range_u64(header_end as u64..end as u64)
            .await?;
        let input = Arc::new(
            MemoryOwned::try_new(pool.as_ref(), "spill frame input control", 4096, || {
                Ok(bytes)
            })?
            .with_owner(self.run.schema.clone())?,
        );
        let decode_input = input.clone();
        let schema = self.run.schema.clone();
        let decoded =
            cpu_task_with_resources(pool, "spill frame decode", allowance, input, move || {
                decode_batch(&schema, decode_input.value(), rows)
            })?
            .await?;
        self.frames = self
            .frames
            .checked_add(1)
            .ok_or_else(|| Error::invalid_input("batch spill read frame count overflow"))?;
        self.rows = self
            .rows
            .checked_add(rows)
            .ok_or_else(|| Error::invalid_input("batch spill read row count overflow"))?;
        self.position = end;
        Ok(Some(decoded))
    }
}

fn decode_batch(
    schema: &MemoryOwned<SchemaRef>,
    bytes: &bytes::Bytes,
    rows: u64,
) -> Result<RecordBatch> {
    validate_ipc_frame(schema.value(), bytes, rows)?;
    let mut decoder = StreamDecoder::new();
    let mut buffer = Buffer::from(bytes.clone());
    let batch = decoder
        .decode(&mut buffer)?
        .ok_or_else(|| Error::invalid_input("spill frame contains no record batch"))?;
    if decoder.decode(&mut buffer)?.is_some() || !buffer.is_empty() {
        return Err(Error::invalid_input(
            "spill frame contains multiple record batches or trailing bytes",
        ));
    }
    decoder.finish()?;
    if batch.num_rows() as u64 != rows || batch.schema().as_ref() != schema.value().as_ref() {
        return Err(Error::invalid_input(
            "spill frame row count or schema differs from its allocation header",
        ));
    }
    let arrays = batch
        .columns()
        .iter()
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

fn validate_ipc_frame(schema: &Schema, bytes: &[u8], rows: u64) -> Result<()> {
    // Scratch frames are emitted by this writer alone. Compare the canonical
    // schema prefix before asking Arrow to materialize field/metadata objects;
    // a corrupted schema cannot expand beyond the declared schema allowance.
    let mut prefix = Vec::new();
    let options = IpcWriteOptions::default().try_with_compression(None)?;
    {
        let _writer = StreamWriter::try_new_with_options(&mut prefix, schema, options)?;
    }
    let remaining = bytes.strip_prefix(prefix.as_slice()).ok_or_else(|| {
        Error::invalid_input("spill frame does not contain its declared IPC schema")
    })?;
    let (header, remaining) = remaining
        .split_first_chunk::<8>()
        .ok_or_else(|| Error::invalid_input("spill frame is missing its record-batch header"))?;
    if header[..4] != [0xff; 4] {
        return Err(Error::invalid_input(
            "spill frame has an invalid IPC continuation marker",
        ));
    }
    let metadata_len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    let (metadata, remaining) = remaining
        .split_at_checked(metadata_len)
        .ok_or_else(|| Error::invalid_input("spill frame has truncated IPC metadata"))?;
    let message = arrow_ipc::root_as_message(metadata).map_err(|error| {
        Error::invalid_input(format!("spill frame has invalid IPC metadata: {error}"))
    })?;
    if message.header_type() != arrow_ipc::MessageHeader::RecordBatch {
        return Err(Error::invalid_input(
            "spill frame must contain exactly one IPC record batch",
        ));
    }
    let record = message
        .header_as_record_batch()
        .ok_or_else(|| Error::invalid_input("spill frame is missing its IPC record batch"))?;
    if record.compression().is_some() {
        return Err(Error::invalid_input(
            "spill frame must use uncompressed IPC buffers",
        ));
    }
    if u64::try_from(record.length()).ok() != Some(rows) {
        return Err(Error::invalid_input(
            "spill frame IPC row count differs from its allocation header",
        ));
    }
    let body_len = usize::try_from(message.bodyLength()).map_err(|_| {
        Error::invalid_input("spill frame has a negative or oversized IPC body length")
    })?;
    let (_body, end) = remaining
        .split_at_checked(body_len)
        .ok_or_else(|| Error::invalid_input("spill frame has a truncated IPC body"))?;
    if end != [0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0] {
        return Err(Error::invalid_input(
            "spill frame has an invalid IPC end marker or trailing data",
        ));
    }
    let nodes = record
        .nodes()
        .ok_or_else(|| Error::invalid_input("spill frame is missing IPC array nodes"))?;
    if nodes.len() != schema.fields().len()
        || nodes.iter().any(|node| {
            u64::try_from(node.length()).ok() != Some(rows)
                || u64::try_from(node.null_count())
                    .ok()
                    .is_none_or(|count| count > rows)
        })
    {
        return Err(Error::invalid_input(
            "spill frame IPC array nodes differ from its flat schema/row count",
        ));
    }
    if record
        .variadicBufferCounts()
        .is_some_and(|counts| !counts.is_empty())
    {
        return Err(Error::invalid_input(
            "spill frame cannot contain IPC view buffers",
        ));
    }
    let buffers = record
        .buffers()
        .ok_or_else(|| Error::invalid_input("spill frame is missing IPC buffer descriptors"))?;
    let max_buffers = schema
        .fields()
        .len()
        .checked_mul(3)
        .ok_or_else(|| Error::invalid_input("spill frame IPC buffer count overflow"))?;
    if buffers.len() > max_buffers {
        return Err(Error::invalid_input(
            "spill frame has too many IPC buffers for its flat schema",
        ));
    }
    let mut total_bytes = 0_usize;
    for buffer in buffers {
        let offset = usize::try_from(buffer.offset()).map_err(|_| {
            Error::invalid_input("spill frame IPC buffer offset is negative or oversized")
        })?;
        let length = usize::try_from(buffer.length()).map_err(|_| {
            Error::invalid_input("spill frame IPC buffer length is negative or oversized")
        })?;
        if offset.checked_add(length).is_none_or(|end| end > body_len) {
            return Err(Error::invalid_input(
                "spill frame IPC buffer exceeds its body",
            ));
        }
        total_bytes = total_bytes
            .checked_add(length)
            .ok_or_else(|| Error::invalid_input("spill frame IPC buffer total overflow"))?;
    }
    if total_bytes > body_len {
        return Err(Error::invalid_input(
            "spill frame IPC buffers exceed their admitted body size",
        ));
    }
    Ok(())
}
