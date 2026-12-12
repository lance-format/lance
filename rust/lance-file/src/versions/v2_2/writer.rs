// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::VecDeque, sync::Arc};

use arrow_array::{ArrayRef, RecordBatch};
use bytes::{BufMut, Bytes};
use lance_core::{
    Error, Result,
    datatypes::{FieldId, Schema},
};
use lance_encoding::{
    compression_config::CompressionParams,
    encoder::{BatchEncoder, EncodedBatch},
};
use lance_io::spill::SpillStore;
use lance_io::storage::Path;
use lance_io::{storage::Storage, traits::Writer as ObjectWriter};

use crate::{
    format::{MAGIC, pbfile},
    writer::{
        FileWriteResult, FileWriteSummary, FileWriterOptions,
        structural::{
            EncodedBatchBody, EncodedPages, EncodingPipeline, StructuralFileSink,
            drain_pending_encodes, encode_batch_body, unusable_writer_error,
        },
    },
};

use super::{compose_encoding_strategy, compression, encoding_strategy};

/// A writer for the Lance v2.2 file grammar.
///
/// The concrete writer owns the v2.2 encoding composition, finish ordering,
/// and exact footer identity. Shared components only execute the structural
/// encoding and I/O mechanisms selected here.
pub struct Writer {
    sink: StructuralFileSink,
    encoding: EncodingPipeline,
    compression: CompressionParams,
    /// Batches whose pages are being encoded but are not yet written.
    pending: VecDeque<EncodedPages>,
    /// Set when pending pages were discarded after a failed write.
    failed: bool,
}

impl Writer {
    /// Create a v2.2 writer with an explicit schema.
    pub fn try_new(
        object_writer: Box<dyn ObjectWriter>,
        schema: Schema,
        options: FileWriterOptions,
    ) -> Result<Self> {
        Self::try_new_with_compression(object_writer, schema, options, Default::default())
    }

    /// Create a v2.2 writer with explicit compression tuning.
    pub fn try_new_with_compression(
        object_writer: Box<dyn ObjectWriter>,
        schema: Schema,
        options: FileWriterOptions,
        compression: CompressionParams,
    ) -> Result<Self> {
        let mut writer = Self::new_lazy_with_compression(object_writer, options, compression);
        writer.initialize(schema)?;
        Ok(writer)
    }

    /// Create a v2.2 writer whose schema is inferred from the first batch.
    pub fn new_lazy(object_writer: Box<dyn ObjectWriter>, options: FileWriterOptions) -> Self {
        Self::new_lazy_with_compression(object_writer, options, Default::default())
    }

    /// Create a lazy v2.2 writer with explicit compression tuning.
    pub fn new_lazy_with_compression(
        object_writer: Box<dyn ObjectWriter>,
        options: FileWriterOptions,
        compression: CompressionParams,
    ) -> Self {
        Self {
            sink: StructuralFileSink::new(object_writer),
            encoding: EncodingPipeline::new(options),
            compression,
            pending: VecDeque::new(),
            failed: false,
        }
    }

    pub(crate) fn try_new_with_resources(
        object_writer: Box<dyn ObjectWriter>,
        schema: Schema,
        options: FileWriterOptions,
        resources: Arc<dyn lance_io::spill::SpillResources>,
        scratch: Option<Arc<dyn lance_io::spill::SpillStore>>,
    ) -> Result<Self> {
        let mut writer = Self::new_lazy(object_writer, options);
        writer.sink.set_resources(resources, scratch);
        writer.initialize(schema)?;
        Ok(writer)
    }

    fn initialize(&mut self, schema: Schema) -> Result<()> {
        self.encoding.validate_options()?;
        let encoding_options = self.encoding.encoding_options(&schema);
        schema.validate()?;
        let strategy = if self.sink.has_resources() {
            compose_encoding_strategy(compression::Strategy::bounded())
        } else {
            encoding_strategy(self.compression.clone())
        };
        let encoder = BatchEncoder::try_new(&schema, strategy.as_ref(), &encoding_options)?;
        self.encoding.initialize(schema, encoder, &mut self.sink);
        Ok(())
    }

    fn ensure_initialized(&mut self, batch: &RecordBatch) -> Result<()> {
        if !self.encoding.is_initialized() {
            self.initialize(Schema::try_from(batch.schema().as_ref())?)?;
        }
        Ok(())
    }

    /// Spill page metadata to a sidecar file instead of retaining it in memory.
    pub fn with_page_metadata_spill(mut self, storage: Arc<Storage>, path: Path) -> Self {
        self.sink.with_page_metadata_spill(storage, path);
        self
    }

    /// Flush buffered page metadata into `spill_store` once in-memory page
    /// metadata reaches the spill threshold (256 KiB).
    #[doc(hidden)]
    pub async fn spill_page_metadata_if_needed(
        &mut self,
        spill_store: &dyn SpillStore,
    ) -> Result<()> {
        self.flush_pending().await?;
        self.sink.spill_page_metadata_if_needed(spill_store).await
    }

    /// Schedule batches to be written in iteration order.
    pub async fn write_batches(
        &mut self,
        batches: impl Iterator<Item = &RecordBatch>,
    ) -> Result<()> {
        for batch in batches {
            self.write_batch(batch).await?;
        }
        Ok(())
    }

    /// Schedule one record batch for writing.
    pub async fn write_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        self.flush_pending().await?;
        self.ensure_initialized(batch)?;
        self.encoding.write_batch(batch, &mut self.sink).await
    }

    /// Schedule one record batch and defer writing its pages.
    ///
    /// The batch's page encodes are spawned now and run in the background while up to
    /// `max_pending` earlier batches wait to be written, always in the order the batches
    /// were given. The output is identical to [`Self::write_batch`].
    ///
    /// A batch whose encoding needs out-of-line buffers is rejected while any earlier
    /// batch is unwritten; the writer cannot be used afterwards. Any other operation on the
    /// writer first writes all pending batches.
    ///
    /// A batch rejected by validation (for example a type mismatch) leaves the writer and
    /// its pending batches untouched, so the caller may skip it and continue. If writing a
    /// pending batch fails, the remaining pending encodes are run to completion and
    /// discarded, and the writer is unusable: every later write and `finish` returns an
    /// error rather than producing a file that lacks the discarded rows.
    pub async fn write_batch_deferred(
        &mut self,
        batch: &RecordBatch,
        max_pending: usize,
    ) -> Result<()> {
        self.ensure_usable()?;
        self.ensure_initialized(batch)?;
        let pages_pending = !self.pending.is_empty();
        let scheduled = match self
            .encoding
            .schedule_batch(batch, &mut self.sink, pages_pending, true)
            .await
        {
            Ok(scheduled) => scheduled,
            Err(err) => {
                if self.encoding.is_unusable() {
                    drain_pending_encodes(&mut self.pending).await;
                }
                return Err(err);
            }
        };
        if let Some(tasks) = scheduled {
            self.pending.push_back(tasks);
        }
        self.write_pending_beyond(max_pending).await
    }

    /// Write any pending batches before another writer operation.
    ///
    /// This is the entry point for operations other than the deferred write path. It
    /// returns at once when nothing is pending and keeps the pending-write future on the
    /// heap, so that the state machines of `tell`, `finish` and the other callers do not
    /// grow by the size of the page-writing future.
    async fn flush_pending(&mut self) -> Result<()> {
        self.ensure_usable()?;
        if self.pending.is_empty() {
            return Ok(());
        }
        Box::pin(self.write_pending_beyond(0)).await
    }

    /// Write every batch scheduled by [`Self::write_batch_deferred`].
    ///
    /// If writing fails, the remaining pending encodes are run to completion and
    /// discarded and the writer is unusable afterwards (see [`Self::write_batch_deferred`]).
    pub async fn write_pending(&mut self) -> Result<()> {
        self.ensure_usable()?;
        self.write_pending_beyond(0).await
    }

    /// Write the oldest pending batches until at most `keep` remain.
    async fn write_pending_beyond(&mut self, keep: usize) -> Result<()> {
        while self.pending.len() > keep {
            let Some(tasks) = self.pending.pop_front() else {
                break;
            };
            if let Err(err) = self.sink.write_pages(tasks).await {
                // The file now lacks these pages and the ones still pending.
                self.failed = true;
                drain_pending_encodes(&mut self.pending).await;
                return Err(err);
            }
        }
        Ok(())
    }

    fn ensure_writer_healthy(&self) -> Result<()> {
        if self.failed || self.encoding.is_unusable() {
            return Err(unusable_writer_error());
        }
        self.sink.check_not_poisoned()
    }

    fn ensure_usable(&self) -> Result<()> {
        self.ensure_writer_healthy()?;
        self.sink.check_no_active_gbo_stream()
    }

    pub fn prepare_for_flush(&mut self) {
        self.encoding.prepare_for_flush();
    }

    /// Write one top-level field, advancing only that field's row count.
    pub async fn write_column(&mut self, column_index: usize, array: ArrayRef) -> Result<()> {
        self.flush_pending().await?;
        self.encoding
            .write_column(column_index, array, &mut self.sink)
            .await
    }

    /// Append a buffer whose page or column metadata is supplied externally.
    pub async fn write_external_buffer(&mut self, bytes: &[u8]) -> Result<(u64, u64)> {
        self.flush_pending().await?;
        self.sink.write_external_buffer(bytes).await
    }

    /// Add an entry to the schema metadata written in the file descriptor.
    pub fn add_schema_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.encoding.add_schema_metadata(key, value);
    }

    pub(crate) fn set_blob_ref_summary_index(&mut self, index: u32) {
        self.encoding.set_blob_ref_summary_index(index);
    }

    /// Prepare the writer for encoded column data produced externally.
    pub fn initialize_with_external_metadata(
        &mut self,
        schema: Schema,
        column_metadata: Vec<pbfile::ColumnMetadata>,
        rows_written: u64,
    ) {
        self.encoding
            .initialize_with_external_metadata(schema, rows_written);
        self.sink.initialize_with_external_metadata(column_metadata);
    }

    /// Add an arbitrary global buffer and return its one-based index.
    pub async fn add_global_buffer(&mut self, buffer: Bytes) -> Result<u32> {
        self.flush_pending().await?;
        self.sink.add_global_buffer(buffer).await
    }

    /// Queue a global buffer to be written 64B-aligned inside the metadata tail
    /// (after `FileDescriptor` `GBO[0]` and before column metadata) and return its
    /// deterministic one-based index.
    pub fn add_tail_global_buffer(&mut self, buffer: Bytes) -> Result<u32> {
        self.ensure_usable()?;
        self.sink.add_tail_global_buffer(buffer)
    }

    /// Begin streaming a 64B-aligned global buffer directly to the underlying writer.
    pub async fn begin_global_buffer_stream(&mut self) -> Result<u64> {
        self.flush_pending().await?;
        self.sink.begin_global_buffer_stream().await
    }

    /// Append raw bytes to the currently open streamed global buffer.
    pub async fn write_global_buffer_chunk(&mut self, bytes: &[u8]) -> Result<()> {
        self.ensure_writer_healthy()?;
        self.sink.write_global_buffer_chunk(bytes).await
    }

    /// Finish the currently open streamed global buffer and return its one-based index.
    pub async fn finish_global_buffer_stream(&mut self) -> Result<u32> {
        self.ensure_writer_healthy()?;
        self.sink.finish_global_buffer_stream().await
    }

    /// Finish the v2.2 file and close its object writer.
    pub async fn finish(&mut self) -> Result<FileWriteSummary> {
        Ok(self.finish_with_metadata_size().await?.summary())
    }

    pub(crate) async fn finish_with_metadata_size(&mut self) -> Result<FileWriteResult> {
        self.flush_pending().await?;
        // The order below is the v2.2 wire contract.
        self.encoding.flush(&mut self.sink).await?;
        self.encoding.finish_encoders(&mut self.sink).await?;

        let descriptor = self.encoding.make_file_descriptor()?;
        let global_buffer_offsets = self.sink.write_global_buffers(descriptor).await?;
        let metadata_start = global_buffer_offsets
            .first()
            .map(|(position, _)| *position)
            .ok_or_else(|| Error::internal("schema descriptor was not written"))?;
        let num_global_buffers = global_buffer_offsets.len() as u32;

        let column_metadata_start = self.sink.tell().await?;
        let column_metadata_offsets = self.sink.write_column_metadatas().await?;
        let column_metadata_offsets_start = self
            .sink
            .write_offset_table(&column_metadata_offsets)
            .await?;
        let global_buffer_offsets_start =
            self.sink.write_offset_table(&global_buffer_offsets).await?;
        self.sink
            .write_footer(
                column_metadata_start,
                column_metadata_offsets_start,
                global_buffer_offsets_start,
                num_global_buffers,
                2,
                2,
            )
            .await?;

        let summary = FileWriteSummary {
            num_rows: self.encoding.rows_written(),
            size_bytes: self.sink.shutdown().await?,
        };
        FileWriteResult::try_new(summary, metadata_start)
    }

    /// Abandon this write.
    pub async fn abort(&mut self) {
        // Dropping a multipart ObjectWriter aborts the upload.
    }

    /// Return the current object-writer position.
    pub async fn tell(&mut self) -> Result<u64> {
        self.flush_pending().await?;
        self.sink.tell().await
    }

    /// Return the field-id to physical-column mapping selected by v2.2.
    pub fn field_id_to_column_indices(&self) -> &[(FieldId, u32)] {
        self.encoding.field_id_to_column_indices()
    }
}

/// Append a self-described or mini-lance v2.2 footer to an encoded batch.
pub fn concat_lance_footer(batch: &EncodedBatch, write_schema: bool) -> Result<Bytes> {
    let EncodedBatchBody {
        mut data,
        column_metadata_start,
        column_metadata_offsets_start,
        global_buffer_offsets_start,
        num_global_buffers,
        num_columns,
    } = encode_batch_body(batch, write_schema)?;

    data.put_u64_le(column_metadata_start);
    data.put_u64_le(column_metadata_offsets_start);
    data.put_u64_le(global_buffer_offsets_start);
    data.put_u32_le(num_global_buffers);
    data.put_u32_le(num_columns);
    data.put_u16_le(2);
    data.put_u16_le(2);
    data.extend_from_slice(MAGIC);
    Ok(data.freeze())
}
