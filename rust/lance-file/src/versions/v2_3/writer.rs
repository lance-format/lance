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

// Bound both the owned page-buffer bytes and their relocation entries per file.
const PAGE_BUFFER_TAIL_BUDGET: usize = 1024 * 1024;

/// A writer for the Lance v2.3 file grammar.
///
/// The concrete writer owns the v2.3 encoding composition, finish ordering,
/// and exact footer identity. Shared components only execute the structural
/// encoding and I/O mechanisms selected here.
pub struct Writer {
    sink: StructuralFileSink,
    encoding: EncodingPipeline,
    compression: CompressionParams,
    /// Batches whose pages are being encoded but are not yet written.
    pending: VecDeque<EncodedPages>,
    /// Parallel flags indicating whether each pending batch ended a
    /// `prepare_for_flush()` boundary.
    pending_tail_flushes: VecDeque<bool>,
    /// Set by `prepare_for_flush()` and consumed by the next non-empty batch.
    pending_tail_flush: bool,
    /// Set once a `prepare_for_flush()` batch's pages are written to `sink`.
    /// When a subsequent non-empty batch arrives (multi-partition colocation),
    /// flush the staged tail inline and disable further tail deferral before
    /// writing the next batch. If `finish()` arrives instead (e.g. a normal
    /// table fragment calling `prepare_for_flush()` on its final batch before
    /// writing index seeds), the tail remains clustered at `finish()`.
    flush_tail_before_next_batch: bool,
    /// Set when pending pages were discarded after a failed write.
    failed: bool,
}

impl Writer {
    /// Create a v2.3 writer with an explicit schema.
    pub fn try_new(
        object_writer: Box<dyn ObjectWriter>,
        schema: Schema,
        options: FileWriterOptions,
    ) -> Result<Self> {
        Self::try_new_with_compression(object_writer, schema, options, Default::default())
    }

    /// Create a v2.3 writer with explicit compression tuning.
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

    /// Create a v2.3 writer whose schema is inferred from the first batch.
    pub fn new_lazy(object_writer: Box<dyn ObjectWriter>, options: FileWriterOptions) -> Self {
        Self::new_lazy_with_compression(object_writer, options, Default::default())
    }

    /// Create a lazy v2.3 writer with explicit compression tuning.
    pub fn new_lazy_with_compression(
        object_writer: Box<dyn ObjectWriter>,
        options: FileWriterOptions,
        compression: CompressionParams,
    ) -> Self {
        Self {
            sink: StructuralFileSink::new(object_writer)
                .with_page_buffer_tail(PAGE_BUFFER_TAIL_BUDGET),
            encoding: EncodingPipeline::new(options),
            compression,
            pending: VecDeque::new(),
            pending_tail_flushes: VecDeque::new(),
            pending_tail_flush: false,
            flush_tail_before_next_batch: false,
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
        let flush_tail_before = self.flush_tail_before_next_batch;
        let Some(tasks) = self
            .encoding
            .schedule_batch_flushing_tail(batch, &mut self.sink, false, false, flush_tail_before)
            .await?
        else {
            return Ok(());
        };
        if flush_tail_before {
            self.flush_tail_before_next_batch = false;
        }
        let flush_after = std::mem::take(&mut self.pending_tail_flush);
        self.sink.write_pages(tasks).await?;
        if flush_after {
            self.flush_tail_before_next_batch = true;
        }
        Ok(())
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
        let flush_tail_before = !pages_pending && self.flush_tail_before_next_batch;
        let scheduled = match self
            .encoding
            .schedule_batch_flushing_tail(
                batch,
                &mut self.sink,
                pages_pending,
                true,
                flush_tail_before,
            )
            .await
        {
            Ok(scheduled) => scheduled,
            Err(err) => {
                if self.encoding.is_unusable() {
                    self.pending_tail_flushes.clear();
                    drain_pending_encodes(&mut self.pending).await;
                }
                return Err(err);
            }
        };
        if let Some(tasks) = scheduled {
            if flush_tail_before {
                self.flush_tail_before_next_batch = false;
            }
            let flush_after = std::mem::take(&mut self.pending_tail_flush);
            self.pending.push_back(tasks);
            self.pending_tail_flushes.push_back(flush_after);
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
            if self.flush_tail_before_next_batch {
                if let Err(err) = self.sink.flush_page_buffer_tail().await {
                    self.failed = true;
                    self.pending_tail_flushes.clear();
                    drain_pending_encodes(&mut self.pending).await;
                    return Err(err);
                }
                self.sink.disable_page_buffer_tail_deferral();
                self.flush_tail_before_next_batch = false;
            }
            let Some(tasks) = self.pending.pop_front() else {
                break;
            };
            let flush_after = self.pending_tail_flushes.pop_front().unwrap_or(false);
            if let Err(err) = self.sink.write_pages(tasks).await {
                // The file now lacks these pages and the ones still pending.
                self.failed = true;
                self.pending_tail_flushes.clear();
                drain_pending_encodes(&mut self.pending).await;
                return Err(err);
            }
            if flush_after {
                self.flush_tail_before_next_batch = true;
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
        self.pending_tail_flush = true;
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

    /// Finish the v2.3 file and close its object writer.
    pub async fn finish(&mut self) -> Result<FileWriteSummary> {
        Ok(self.finish_with_metadata_size().await?.summary())
    }

    pub(crate) async fn finish_with_metadata_size(&mut self) -> Result<FileWriteResult> {
        self.flush_pending().await?;
        // The order below is the v2.3 wire contract.
        self.encoding.flush(&mut self.sink).await?;
        self.encoding.finish_encoders(&mut self.sink).await?;

        let descriptor = self.encoding.make_file_descriptor()?;
        self.sink.flush_page_buffer_tail().await?;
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
                3,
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

    pub(crate) fn pending_encoded_bytes(&self, position: u64) -> u64 {
        self.sink.pending_encoded_bytes(position)
    }

    /// Return the field-id to physical-column mapping selected by v2.3.
    pub fn field_id_to_column_indices(&self) -> &[(FieldId, u32)] {
        self.encoding.field_id_to_column_indices()
    }
}

/// Append a self-described or mini-lance v2.3 footer to an encoded batch.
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
    data.put_u16_le(3);
    data.extend_from_slice(MAGIC);
    Ok(data.freeze())
}

#[cfg(test)]
mod tests {
    mod zipped_takes;

    use std::collections::HashMap;

    use arrow_array::{Array, Int32Array, ListArray, StringArray, types::Int32Type};
    use arrow_schema::{Field, Schema as ArrowSchema};
    use futures::TryStreamExt;
    use lance_core::cache::LanceCache;
    use lance_encoding::{
        constants::{
            COMPRESSION_META_KEY, MINICHUNK_SIZE_META_KEY, STRUCTURAL_ENCODING_FULLZIP,
            STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_MINIBLOCK,
            STRUCTURAL_ENCODING_SPARSE,
        },
        decoder::{DecoderPlugins, FilterExpression, PageEncoding},
        format::{metadata::compressive_encoding::Compression, pb23::value_plane::Codec},
    };
    use lance_io::{
        ReadBatchParams,
        scheduler::{ScanScheduler, SchedulerConfig},
        utils::CachedFileSize,
    };
    use rstest::rstest;

    use crate::{
        concat::{
            EncodedFileInput, FileConcatOptions, FileConcatResult, FileConcatTarget, concat_files,
        },
        reader::FileReader,
        version::ConcreteFileVersion,
        writer::PAGE_BUFFER_ALIGNMENT,
    };

    use super::*;

    #[rstest]
    #[case::resident(false, None)]
    #[case::spilled_deferred(true, None)]
    #[case::budget_exhausted(true, Some(128))]
    #[tokio::test]
    async fn clusters_page_initialization_buffers(
        #[case] spill: bool,
        #[case] tail_budget_override: Option<usize>,
    ) {
        const ROWS_PER_PAGE: usize = 128;
        let rows = 2 * ROWS_PER_PAGE;
        // Sixteen raw i32 values fit in a chunk. The first page's varying
        // list lengths require index payload bytes. The second page has
        // exactly eight two-value lists per chunk, so its index is constant.
        let lists = ListArray::from_iter_primitive::<Int32Type, _, _>((0..rows).map(|row| {
            let list_len = if row < ROWS_PER_PAGE { 1 + row % 3 } else { 2 };
            Some((0..list_len).map(move |item| Some((row * 4 + item) as i32)))
        }));
        let (item, offsets, values, nulls) = lists.into_parts();
        let item = item.as_ref().clone().with_metadata(HashMap::from([
            (COMPRESSION_META_KEY.into(), "none".into()),
            (MINICHUNK_SIZE_META_KEY.into(), "64".into()),
        ]));
        let zipped_lists = ListArray::new(
            Arc::new(item.clone()),
            offsets.clone(),
            values.clone(),
            nulls.clone(),
        );
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(ListArray::new(Arc::new(item), offsets, values, nulls)),
            Arc::new(Int32Array::from_iter(
                (0..rows).map(|row| (row % 5 == 1 || row % 7 == 0).then_some(row as i32)),
            )),
            Arc::new(StringArray::from_iter_values((0..rows).map(|row| {
                ["one dictionary entry", "another dictionary entry"][row % 2]
            }))),
            Arc::new(Int32Array::from_iter(
                (0..rows).map(|row| (row % 3 != 0).then_some(row as i32)),
            )),
            Arc::new(zipped_lists),
            Arc::new(StringArray::from_iter((0..rows).map(|row| {
                (row % 3 != 0).then(|| format!("{row:04}{}", "x".repeat(512)))
            }))),
        ];
        let fields = [
            ("list", STRUCTURAL_ENCODING_MINIBLOCK),
            ("sparse", STRUCTURAL_ENCODING_SPARSE),
            ("dictionary", STRUCTURAL_ENCODING_MINIBLOCK),
            ("zipped_nullable", STRUCTURAL_ENCODING_FULLZIP),
            ("zipped_list", STRUCTURAL_ENCODING_FULLZIP),
            ("sparse_zipped", STRUCTURAL_ENCODING_SPARSE),
        ]
        .into_iter()
        .zip(&arrays)
        .map(|((name, encoding), array)| {
            Field::new(name, array.data_type().clone(), array.null_count() != 0).with_metadata(
                HashMap::from([(
                    STRUCTURAL_ENCODING_META_KEY.to_string(),
                    encoding.to_string(),
                )]),
            )
        })
        .collect::<Vec<_>>();
        let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), arrays).unwrap();
        let store = Arc::new(Storage::memory());
        let path = Path::from("clustered.lance");
        let mut writer = Writer::new_lazy(
            store.create(&path).await.unwrap(),
            FileWriterOptions {
                data_cache_bytes: Some(batch.num_columns() as u64),
                ..Default::default()
            },
        );
        if let Some(byte_budget) = tail_budget_override {
            writer.sink = writer.sink.with_page_buffer_tail(byte_budget);
        }
        if spill {
            writer = writer.with_page_metadata_spill(store.clone(), Path::from("pages.spill"));
        }
        let first_batch = batch.slice(0, ROWS_PER_PAGE);
        if spill {
            writer.write_batch_deferred(&first_batch, 1).await.unwrap();
            assert_eq!(writer.sink.tell().await.unwrap(), 0);
            assert_eq!(writer.pending_encoded_bytes(0), 0);
        } else {
            writer.write_batch(&first_batch).await.unwrap();
        }
        // Draining the queued page writes leaves their staged tail bytes pending.
        let first_page_end = writer.tell().await.unwrap();
        let pending_after_drain = writer.pending_encoded_bytes(first_page_end);
        assert!(pending_after_drain > 0);
        let global = Bytes::from_static(b"user global buffer");
        // An extra global buffer is legal in a file but would make it
        // ineligible for concat, so exercise it in the spill cases.
        if spill {
            assert_eq!(writer.add_global_buffer(global.clone()).await.unwrap(), 1);
            let after_global = writer.tell().await.unwrap();
            assert_eq!(after_global, first_page_end + PAGE_BUFFER_ALIGNMENT as u64);
            assert_eq!(
                writer.pending_encoded_bytes(after_global),
                pending_after_drain
            );
        }
        writer
            .write_batch(&batch.slice(ROWS_PER_PAGE, ROWS_PER_PAGE))
            .await
            .unwrap();

        // The external buffer starts at the physical cursor. Its short payload
        // leaves the writer unaligned when the deferred page buffers are flushed.
        let external = b"external bytes";
        let external_position = writer.tell().await.unwrap();
        assert_eq!(
            writer.write_external_buffer(external).await.unwrap(),
            (external_position, external.len() as u64)
        );
        let data_end = writer.tell().await.unwrap();
        assert_eq!(data_end, external_position + external.len() as u64);
        let pending_bytes = writer.pending_encoded_bytes(data_end);
        writer.finish().await.unwrap();

        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::default_for_testing());
        let file = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let external_data = file
            .submit_single(external_position..data_end, 0)
            .await
            .unwrap();
        assert_eq!(external_data.as_ref(), external);
        let reader = FileReader::try_open(
            file.clone(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            Default::default(),
        )
        .await
        .unwrap();
        let metadata = reader.metadata();
        assert_eq!(metadata.version(), ConcreteFileVersion::V2_3);
        if spill {
            assert_eq!(metadata.file_buffers[1].position, first_page_end);
            assert_eq!(reader.read_global_buffer(1).await.unwrap(), global);
        }
        let mut tail_position = data_end.next_multiple_of(PAGE_BUFFER_ALIGNMENT as u64);
        for (column_index, column) in metadata.column_infos.iter().enumerate() {
            assert_eq!(column.page_infos.len(), 2);
            for (page_index, page) in column.page_infos.iter().enumerate() {
                let PageEncoding::Planar(layout) = &page.encoding else {
                    panic!("expected a planar page");
                };
                assert_eq!(layout.sparse().is_some(), matches!(column_index, 1 | 5));
                match (
                    column_index,
                    layout.values.as_ref().unwrap().codec.as_ref().unwrap(),
                ) {
                    (0, Codec::Chunked(chunked)) => {
                        let levels = chunked.levels.as_ref().unwrap();
                        assert_eq!(levels.repetition_index_depth, 1);
                        let encoding = levels.repetition_index.as_ref().unwrap();
                        let [_, (data_position, data_size), (index_position, index_size)] =
                            page.buffer_offsets_and_sizes.as_ref()
                        else {
                            panic!("expected an index at buffer ordinal 2");
                        };
                        if page_index == 0 {
                            assert!(*index_size > 0);
                        } else {
                            assert!(matches!(
                                encoding.compression.as_ref(),
                                Some(Compression::Constant(_))
                            ));
                            assert_eq!(*index_size, 0);
                            assert_eq!(
                                *index_position,
                                *data_position
                                    + data_size.next_multiple_of(PAGE_BUFFER_ALIGNMENT as u64)
                            );
                        }
                    }
                    (1, Codec::Chunked(chunked)) => assert!(chunked.levels.is_none()),
                    (2, Codec::Chunked(chunked)) => {
                        assert!(chunked.dictionary.is_some());
                        assert_eq!(page.buffer_offsets_and_sizes.len(), 3);
                        assert!(page.buffer_offsets_and_sizes[2].1 > 0);
                    }
                    (3, Codec::Zipped(_)) => assert_eq!(page.buffer_offsets_and_sizes.len(), 1),
                    (4 | 5, Codec::Zipped(_)) => assert!(page.buffer_offsets_and_sizes[1].1 > 0),
                    _ => panic!("unexpected codec for column {column_index}"),
                }
                for (buffer_index, &(position, size)) in
                    page.buffer_offsets_and_sizes.iter().enumerate()
                {
                    let clustered = if tail_budget_override.is_none() {
                        (column_index < 3 && buffer_index == 0)
                            || (column_index == 0 && page_index == 0 && buffer_index == 2)
                            || (matches!(column_index, 4 | 5) && buffer_index == 1)
                    } else {
                        (column_index, page_index, buffer_index) == (0, 0, 0)
                    };
                    if clustered {
                        assert!(size > 0);
                        assert_eq!(
                            position, tail_position,
                            "column {column_index} page {page_index} buffer {buffer_index}"
                        );
                        tail_position += size.next_multiple_of(PAGE_BUFFER_ALIGNMENT as u64);
                    } else {
                        assert!(position + size <= data_end);
                    }
                }
            }
        }
        assert_eq!(tail_position, metadata.file_buffers[0].position);
        assert_eq!(data_end + pending_bytes, tail_position);

        let take = vec![
            2_u32,
            ROWS_PER_PAGE as u32 - 1,
            ROWS_PER_PAGE as u32,
            rows as u32 - 1,
        ]
        .into();
        let taken = arrow_select::take::take_record_batch(&batch, &take).unwrap();
        for (selection, expected) in [
            (
                ReadBatchParams::Range(ROWS_PER_PAGE - 1..ROWS_PER_PAGE + 2),
                batch.slice(ROWS_PER_PAGE - 1, 3),
            ),
            (ReadBatchParams::Indices(take), taken),
            (ReadBatchParams::RangeFull, batch.clone()),
        ] {
            let batches = reader
                .read_stream(selection, 64, 1, FilterExpression::no_filter())
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            let actual =
                arrow_select::concat::concat_batches(&expected.schema(), &batches).unwrap();
            assert_eq!(actual, expected);
        }

        if !spill {
            let concat_path = Path::from("concatenated.lance");
            let input = EncodedFileInput::new(file);
            let result = concat_files(
                &FileConcatTarget::new(ConcreteFileVersion::V2_3, metadata.file_schema.clone()),
                &[input.clone(), input],
                || async { Ok(store.create(&concat_path).await?) },
                FileConcatOptions {
                    read_batch_bytes: 1,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
            assert!(matches!(result, FileConcatResult::Written(_)));
            let file = scheduler
                .open_file(&concat_path, &CachedFileSize::unknown())
                .await
                .unwrap();
            let reader = FileReader::try_open(
                file,
                None,
                Arc::<DecoderPlugins>::default(),
                &LanceCache::no_cache(),
                Default::default(),
            )
            .await
            .unwrap();
            // Read across the source-file boundary, including both relocated
            // zipped offsets and the chunked metadata-only and packed indices.
            let batches = reader
                .read_stream(
                    ReadBatchParams::Range(rows - 1..rows + 1),
                    2,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            let actual = arrow_select::concat::concat_batches(&batch.schema(), &batches).unwrap();
            let expected = arrow_select::concat::concat_batches(
                &batch.schema(),
                &[batch.slice(rows - 1, 1), batch.slice(0, 1)],
            )
            .unwrap();
            assert_eq!(actual, expected);
        }
    }

    #[rstest]
    #[case::sync_resident(false, false)]
    #[case::deferred_spilled(true, true)]
    #[tokio::test]
    async fn prepare_for_flush_colocates_page_buffer_tail(
        #[case] deferred: bool,
        #[case] spill: bool,
    ) {
        use arrow_array::UInt64Array;
        use arrow_schema::DataType;

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("_rowid", DataType::UInt64, false),
            Field::new("val", DataType::Int32, false),
        ]));
        let make_batch = |base: u64, n: usize| -> RecordBatch {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(UInt64Array::from_iter_values(base..base + n as u64)) as ArrayRef,
                    Arc::new(Int32Array::from_iter_values(
                        (0..n).map(|i| (base as i32 + i as i32) * 7),
                    )) as ArrayRef,
                ],
            )
            .unwrap()
        };

        let store = Arc::new(Storage::memory());
        let path = Path::from("colocated_tail.lance");
        let mut writer = Writer::new_lazy(
            store.create(&path).await.unwrap(),
            FileWriterOptions {
                data_cache_bytes: Some(2048),
                ..Default::default()
            },
        );
        if spill {
            writer = writer.with_page_metadata_spill(store.clone(), Path::from("pages.spill"));
        }

        // Partition 0: two batches (first triggers deferral, second has prepare_for_flush
        // with an interleaved 0-row batch that must not consume pending_tail_flush).
        let b0 = make_batch(0, 64);
        let empty = make_batch(64, 0);
        let b1 = make_batch(64, 64);
        let b2 = make_batch(128, 64);
        if deferred {
            writer.write_batch_deferred(&b0, 2).await.unwrap();
            writer.prepare_for_flush();
            writer.write_batch_deferred(&empty, 2).await.unwrap();
            writer.write_batch_deferred(&b1, 2).await.unwrap();
            writer.prepare_for_flush();
            writer.write_batch_deferred(&b2, 2).await.unwrap();
            writer.write_pending().await.unwrap();
        } else {
            writer.write_batch(&b0).await.unwrap();
            writer.prepare_for_flush();
            writer.write_batch(&empty).await.unwrap();
            writer.write_batch(&b1).await.unwrap();
            writer.prepare_for_flush();
            writer.write_batch(&b2).await.unwrap();
        }
        writer.finish().await.unwrap();

        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::default_for_testing());
        let file = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            Default::default(),
        )
        .await
        .unwrap();

        // Partition 0 (rows 0..128) must end physically BEFORE Partition 1 (rows 128..192) begins.
        let mut p0_max_end = 0u64;
        let mut p1_min_start = u64::MAX;
        for col in &reader.metadata().column_infos {
            let mut row = 0u64;
            for page in col.page_infos.iter() {
                let page_end = row + page.num_rows;
                for &(off, sz) in page.buffer_offsets_and_sizes.iter() {
                    if sz == 0 {
                        continue;
                    }
                    if page_end <= 128 {
                        p0_max_end = p0_max_end.max(off + sz);
                    } else if row >= 128 {
                        p1_min_start = p1_min_start.min(off);
                    }
                }
                row = page_end;
            }
        }
        assert!(
            p0_max_end <= p1_min_start,
            "partition 0 buffers (end={p0_max_end}) must not trail past partition 1 start ({p1_min_start})"
        );

        let batches: Vec<RecordBatch> = reader
            .read_stream(
                ReadBatchParams::RangeFull,
                192,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let got = arrow_select::concat::concat_batches(&schema, &batches).unwrap();
        let expected = arrow_select::concat::concat_batches(&schema, &[b0, b1, b2]).unwrap();
        assert_eq!(got, expected);
    }

    /// Regression for normal table fragments (`fragments.rs` + `seeds.rs`):
    /// when `prepare_for_flush()` is called on the final batch before writing a
    /// large global buffer (e.g. a 128 KiB index seed) and calling `finish()`,
    /// `PageBufferTail` must remain clustered right before `FileDescriptor`
    /// (after the seed global buffer), NOT flushed prematurely before the seed.
    #[tokio::test]
    async fn prepare_for_flush_final_batch_keeps_seeded_tail_at_finish() {
        use arrow_schema::DataType;

        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..2048)) as ArrayRef],
        )
        .unwrap();

        let lance_schema = Schema::try_from(schema.as_ref()).unwrap();
        let store = Arc::new(Storage::memory());
        let path = Path::from("seeded_rollover.lance");
        let mut writer = Writer::try_new(
            store.create(&path).await.unwrap(),
            lance_schema,
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.prepare_for_flush();
        writer.write_batch(&batch).await.unwrap();

        let after_batch = writer.tell().await.unwrap();
        assert!(
            writer.pending_encoded_bytes(after_batch) > 0,
            "tail init buffers must remain pending after a single final prepare_for_flush() batch"
        );

        let seed = Bytes::from(vec![0x5Au8; 128 * 1024]);
        let seed_idx = writer.add_global_buffer(seed.clone()).await.unwrap();
        assert_eq!(seed_idx, 1);
        let after_seed = writer.tell().await.unwrap();
        assert!(after_seed >= after_batch + 128 * 1024);
        writer.finish().await.unwrap();

        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::default_for_testing());
        let file = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            Default::default(),
        )
        .await
        .unwrap();

        let meta = reader.metadata();
        let seed_buf = &meta.file_buffers[1];
        let seed_end = seed_buf.position + seed_buf.size;
        let descriptor_pos = meta.file_buffers[0].position;
        let init_buf_pos = meta.column_infos[0].page_infos[0].buffer_offsets_and_sizes[0].0;
        assert!(
            init_buf_pos >= seed_end && init_buf_pos < descriptor_pos,
            "expected clustered init buffer ({init_buf_pos}) after seed global buffer ({seed_end}) and immediately before FileDescriptor ({descriptor_pos})"
        );
        assert_eq!(reader.read_global_buffer(1).await.unwrap(), seed);
    }

    /// Regression for deferred tail-flush failure: if flushing batch A's
    /// staged `PageBufferTail` fails before popping queued batch B, batch B's
    /// encode tasks must still be drained to completion before the error
    /// returns and subsequent writes/finish must be rejected.
    #[tokio::test]
    async fn deferred_tail_flush_failure_drains_head_pending_batch() {
        use std::pin::Pin;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::task::{Context, Poll};

        use arrow_schema::DataType;
        use futures::{FutureExt, StreamExt};
        use lance_derive::async_trait;
        use lance_io::object_writer::WriteResult;
        use tokio::io::AsyncWrite;
        use tokio::sync::Notify;

        struct FailOnceTailWriter {
            inner: Box<dyn ObjectWriter>,
            fail_next_write: Arc<AtomicBool>,
            error_injected: Arc<Notify>,
        }

        impl AsyncWrite for FailOnceTailWriter {
            fn poll_write(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
                buf: &[u8],
            ) -> Poll<std::io::Result<usize>> {
                if self.fail_next_write.swap(false, Ordering::AcqRel) {
                    self.error_injected.notify_one();
                    return Poll::Ready(Err(std::io::Error::other(
                        "injected deferred tail flush failure",
                    )));
                }
                Pin::new(self.inner.as_mut()).poll_write(cx, buf)
            }

            fn poll_flush(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
            ) -> Poll<std::io::Result<()>> {
                Pin::new(self.inner.as_mut()).poll_flush(cx)
            }

            fn poll_shutdown(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
            ) -> Poll<std::io::Result<()>> {
                Pin::new(self.inner.as_mut()).poll_shutdown(cx)
            }
        }

        #[async_trait]
        impl ObjectWriter for FailOnceTailWriter {
            async fn tell(&mut self) -> Result<usize> {
                self.inner.tell().await
            }

            async fn shutdown(&mut self) -> Result<WriteResult> {
                self.inner.shutdown().await
            }
        }

        let store = Arc::new(Storage::memory());
        let inner = store
            .create(&Path::from("deferred_tail_fail.lance"))
            .await
            .unwrap();
        let fail_next_write = Arc::new(AtomicBool::new(false));
        let error_injected = Arc::new(Notify::new());
        let wrapped: Box<dyn ObjectWriter> = Box::new(FailOnceTailWriter {
            inner,
            fail_next_write: fail_next_write.clone(),
            error_injected: error_injected.clone(),
        });

        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let lance_schema = Schema::try_from(schema.as_ref()).unwrap();
        let mut writer =
            Writer::try_new(wrapped, lance_schema, FileWriterOptions::default()).unwrap();

        let batch_a = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..1024)) as ArrayRef],
        )
        .unwrap();
        let batch_b = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from_iter_values(1024..2048)) as ArrayRef],
        )
        .unwrap();

        // Pipeline depth 1: submitting B writes A (staging A's tail and setting
        // `flush_tail_before_next_batch = true`) while leaving B queued in `pending`.
        writer.prepare_for_flush();
        writer.write_batch_deferred(&batch_a, 1).await.unwrap();
        writer.prepare_for_flush();
        writer.write_batch_deferred(&batch_b, 1).await.unwrap();

        assert_eq!(writer.pending.len(), 1);
        assert!(writer.flush_tail_before_next_batch);
        let pos = writer.sink.tell().await.unwrap();
        assert!(writer.pending_encoded_bytes(pos) > 0);

        // Attach a gated encode task to queued batch B that can only complete
        // after the tail-flush I/O error fires, proving B stays in `pending`
        // and is drained before `write_pending()` returns the error.
        let b_drained = Arc::new(AtomicBool::new(false));
        let b_drained_task = b_drained.clone();
        let error_injected_task = error_injected.clone();
        let gated = async move {
            error_injected_task.notified().await;
            b_drained_task.store(true, Ordering::SeqCst);
            Err(Error::internal("synthetic drained encode"))
        };
        let batch_b = writer.pending.pop_front().unwrap();
        writer
            .pending
            .push_front(batch_b.chain(gated.into_stream()).boxed());

        fail_next_write.store(true, Ordering::Release);
        let err = writer.write_pending().await.unwrap_err();
        assert!(
            err.to_string()
                .contains("injected deferred tail flush failure"),
            "unexpected error: {err}"
        );
        assert!(
            b_drained.load(Ordering::SeqCst),
            "queued batch B encode must be drained to completion before write_pending returns Err"
        );
        assert!(writer.pending.is_empty());
        assert!(writer.pending_tail_flushes.is_empty());

        // Subsequent writes and finish() must be rejected.
        assert!(writer.finish().await.is_err());
    }
}
