// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::VecDeque, sync::Arc};

use arrow_array::{ArrayRef, RecordBatch};
use bytes::{BufMut, Bytes};
use futures::stream::FuturesOrdered;
use lance_core::{Error, Result, datatypes::Schema};
use lance_encoding::{
    compression_config::CompressionParams,
    encoder::{BatchEncoder, EncodeTask, EncodedBatch},
};
use lance_io::{object_store::ObjectStore, traits::Writer as ObjectWriter};
use object_store::path::Path;

use crate::{
    format::{MAGIC, pbfile},
    writer::{
        FileWriteResult, FileWriteSummary, FileWriterOptions,
        structural::{
            EncodedBatchBody, EncodingPipeline, StructuralFileSink, drain_pending_encodes,
            encode_batch_body, unusable_writer_error,
        },
    },
};

use super::encoding_strategy;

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
    pending: VecDeque<FuturesOrdered<EncodeTask>>,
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
            failed: false,
        }
    }

    fn initialize(&mut self, schema: Schema) -> Result<()> {
        self.encoding.validate_options()?;
        let encoding_options = self.encoding.encoding_options(&schema);
        schema.validate()?;
        let strategy = encoding_strategy(self.compression.clone());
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
    pub fn with_page_metadata_spill(mut self, object_store: Arc<ObjectStore>, path: Path) -> Self {
        self.sink.with_page_metadata_spill(object_store, path);
        self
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
    pub fn field_id_to_column_indices(&self) -> &[(u32, u32)] {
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
        let store = Arc::new(ObjectStore::memory());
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
                || store.create(&concat_path),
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
}
