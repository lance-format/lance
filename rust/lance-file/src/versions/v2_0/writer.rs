// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use core::panic;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch};
use bytes::{Buf, BufMut, Bytes, BytesMut};
use futures::StreamExt;
use futures::stream::FuturesOrdered;
use lance_core::datatypes::{FieldId, Schema as LanceSchema};
use lance_core::utils::bit::pad_bytes;
use lance_core::{Error, Result};
use lance_encoding::encoder::{
    ArrayFieldEncodingStrategy, BatchEncoder, EncodeTask, EncodedBatch, EncodedPage,
    EncodingOptions, FieldEncoder, FieldEncodingStrategy, OutOfLineBuffers,
};
use lance_encoding::repdef::RepDefBuilder;
use lance_io::spill::{Spill, SpillStore};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_io::traits::Writer as ObjectWriter;
use log::debug;
use prost::Message;
use prost_types::Any;
use tokio::io::AsyncWrite;
use tokio::io::AsyncWriteExt;
use tracing::instrument;

use crate::datatypes::FieldsWithMeta;
use crate::format::MAGIC;
use crate::format::pb;
use crate::format::pbfile;
use crate::format::pbfile::DirectEncoding;
use crate::writer::structural::{drain_pending_encodes, unusable_writer_error};
use crate::writer::{
    ExpectedTypes, FileWriteResult, FileWriteSummary, FileWriterOptions, PAGE_BUFFER_ALIGNMENT,
    read_env_max_page_bytes,
};

const PAD_BUFFER: [u8; PAGE_BUFFER_ALIGNMENT] = [72; PAGE_BUFFER_ALIGNMENT];
// Total in-memory budget for buffering serialized page metadata before flushing
// to the spill file. Divided evenly across columns (with a floor of 64 bytes).
const DEFAULT_SPILL_BUFFER_LIMIT: usize = 256 * 1024;

/// Spills serialized page metadata to a temporary file to bound memory usage.
///
/// The spill file is an unstructured sequence of "chunks". Each chunk is a
/// contiguous run of length-delimited protobuf `Page` messages belonging to a
/// single column. Chunks from different columns are interleaved in the order
/// they are flushed (i.e. whenever a column's in-memory buffer exceeds
/// `per_column_limit`). The `column_chunks` index records the (offset, length)
/// of every chunk so each column's pages can be read back and reassembled in
/// order.
enum PageSpillBacking {
    Path { storage: Arc<Storage>, path: Path },
    Spill(Box<dyn Spill>),
}

struct PageMetadataSpill {
    writer: Box<dyn ObjectWriter>,
    backing: PageSpillBacking,
    /// Current write position in the spill file.
    position: u64,
    /// Per-column buffer of serialized (length-delimited protobuf) page metadata
    /// that has not yet been flushed to the spill file.
    column_buffers: Vec<Vec<u8>>,
    /// Per-column list of chunks that have been flushed to the spill file.
    /// Each entry is (offset, length) pointing into the spill file.
    column_chunks: Vec<Vec<(u64, u32)>>,
    /// Maximum bytes to buffer per column before flushing to the spill file.
    per_column_limit: usize,
}

impl PageMetadataSpill {
    async fn new(storage: Arc<Storage>, path: Path, num_columns: usize) -> Result<Self> {
        let writer = storage.create(&path).await?;
        Ok(Self::from_backing(
            writer,
            PageSpillBacking::Path { storage, path },
            num_columns,
        ))
    }

    fn from_spill(
        writer: Box<dyn ObjectWriter>,
        spill: Box<dyn Spill>,
        num_columns: usize,
    ) -> Self {
        Self::from_backing(writer, PageSpillBacking::Spill(spill), num_columns)
    }

    fn from_backing(
        writer: Box<dyn ObjectWriter>,
        backing: PageSpillBacking,
        num_columns: usize,
    ) -> Self {
        let per_column_limit = (DEFAULT_SPILL_BUFFER_LIMIT / num_columns.max(1)).max(64);
        Self {
            writer,
            backing,
            position: 0,
            column_buffers: vec![Vec::new(); num_columns],
            column_chunks: vec![Vec::new(); num_columns],
            per_column_limit,
        }
    }

    async fn append_page(
        &mut self,
        column_idx: usize,
        page: &pbfile::column_metadata::Page,
    ) -> Result<()> {
        page.encode_length_delimited(&mut self.column_buffers[column_idx])
            .map_err(|e| {
                Error::io_source(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    e,
                )))
            })?;
        if self.column_buffers[column_idx].len() >= self.per_column_limit {
            self.flush_column(column_idx).await?;
        }
        Ok(())
    }

    async fn flush_column(&mut self, column_idx: usize) -> Result<()> {
        let buf = &self.column_buffers[column_idx];
        if buf.is_empty() {
            return Ok(());
        }
        let len = buf.len();
        self.writer.write_all(buf).await?;
        self.column_chunks[column_idx].push((self.position, len as u32));
        self.position += len as u64;
        self.column_buffers[column_idx].clear();
        Ok(())
    }

    async fn shutdown_writer(&mut self) -> Result<()> {
        for col_idx in 0..self.column_buffers.len() {
            self.flush_column(col_idx).await?;
        }
        ObjectWriter::shutdown(self.writer.as_mut()).await?;
        Ok(())
    }

    async fn into_reader(
        mut self,
    ) -> Result<(
        Vec<Vec<(u64, u32)>>,
        Box<dyn lance_io::traits::Reader>,
        Option<Box<dyn Spill>>,
    )> {
        self.shutdown_writer().await?;
        let Self {
            writer,
            backing,
            column_chunks,
            ..
        } = self;
        // Drop the writer before opening a reader to uphold Spill's
        // write-before-read contract.
        drop(writer);
        match backing {
            PageSpillBacking::Path { storage, path } => {
                let reader = storage.open(&path).await?;
                Ok((column_chunks, reader, None))
            }
            PageSpillBacking::Spill(spill) => {
                let reader = spill.reader().await?;
                Ok((column_chunks, reader, Some(spill)))
            }
        }
    }
}

fn decode_spilled_chunk(data: &Bytes) -> Result<Vec<pbfile::column_metadata::Page>> {
    let mut pages = Vec::new();
    let mut cursor = data.clone();
    while cursor.has_remaining() {
        let page =
            pbfile::column_metadata::Page::decode_length_delimited(&mut cursor).map_err(|e| {
                Error::io_source(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    e,
                )))
            })?;
        pages.push(page);
    }
    Ok(pages)
}

enum PageSpillState {
    Pending(Arc<Storage>, Path),
    Active(PageMetadataSpill),
}

/// A writer for the Lance v2.0 file grammar.
pub struct Writer {
    writer: Box<dyn ObjectWriter>,
    schema: Option<LanceSchema>,
    expected_types: Option<ExpectedTypes>,
    column_writers: Vec<Box<dyn FieldEncoder>>,
    column_metadata: Vec<pbfile::ColumnMetadata>,
    field_id_to_column_indices: Vec<(FieldId, u32)>,
    num_columns: u32,
    rows_written: u64,
    // The number of rows written for each top-level field (i.e. each entry in
    // `column_writers`). With `write_batch` every field advances together and
    // these are all equal, but `write_column` advances one field at a time, so
    // a single file may end up with columns of differing item counts.
    field_rows_written: Vec<u64>,
    global_buffers: Vec<(u64, u64)>,
    schema_metadata: HashMap<String, String>,
    encoding_strategy: Box<dyn FieldEncodingStrategy>,
    options: FileWriterOptions,
    page_spill: Option<PageSpillState>,
    in_memory_page_metadata_bytes: usize,
    /// Batches whose pages are being encoded but are not yet written.
    pending: VecDeque<FuturesOrdered<EncodeTask>>,
    /// Set when a destructive write/spill/finish transition failed or was cancelled.
    failed: bool,
}

fn initial_column_metadata() -> pbfile::ColumnMetadata {
    pbfile::ColumnMetadata {
        pages: Vec::new(),
        buffer_offsets: Vec::new(),
        buffer_sizes: Vec::new(),
        encoding: None,
    }
}

impl Writer {
    /// Create a new v2.0 writer with a desired output schema.
    pub fn try_new(
        object_writer: Box<dyn ObjectWriter>,
        schema: LanceSchema,
        options: FileWriterOptions,
    ) -> Result<Self> {
        let mut writer = Self::new_lazy(object_writer, options);
        writer.initialize(schema)?;
        Ok(writer)
    }

    /// Create a new v2.0 writer without a desired output schema.
    ///
    /// The output schema will be set based on the first batch of data to arrive.
    /// If no data arrives and the writer is finished then the write will fail.
    pub fn new_lazy(object_writer: Box<dyn ObjectWriter>, options: FileWriterOptions) -> Self {
        Self {
            writer: object_writer,
            schema: None,
            expected_types: None,
            column_writers: Vec::new(),
            column_metadata: Vec::new(),
            num_columns: 0,
            rows_written: 0,
            field_rows_written: Vec::new(),
            field_id_to_column_indices: Vec::new(),
            global_buffers: Vec::new(),
            schema_metadata: HashMap::new(),
            page_spill: None,
            in_memory_page_metadata_bytes: 0,
            encoding_strategy: Box::new(ArrayFieldEncodingStrategy::new()),
            pending: VecDeque::new(),
            failed: false,
            options,
        }
    }

    /// Spill page metadata to a sidecar file instead of accumulating in memory.
    ///
    /// This can dramatically reduce memory usage when many writers are open
    /// concurrently (e.g. IVF shuffle with thousands of partition writers).
    /// The sidecar file is created lazily on the first page write. The caller
    /// is responsible for cleaning up `path` (e.g. by placing it in a temp
    /// directory that is removed via RAII).
    pub fn with_page_metadata_spill(mut self, storage: Arc<Storage>, path: Path) -> Self {
        self.page_spill = Some(PageSpillState::Pending(storage, path));
        self
    }

    /// Flush buffered page metadata into `spill_store` once in-memory page
    /// metadata reaches the spill threshold (256 KiB).
    #[doc(hidden)]
    pub async fn spill_page_metadata_if_needed(
        &mut self,
        spill_store: &dyn SpillStore,
    ) -> Result<()> {
        self.spill_page_metadata_if_needed_with_limit(spill_store, DEFAULT_SPILL_BUFFER_LIMIT)
            .await
    }

    pub(crate) async fn spill_page_metadata_if_needed_with_limit(
        &mut self,
        spill_store: &dyn SpillStore,
        limit_bytes: usize,
    ) -> Result<()> {
        self.ensure_usable()?;
        self.flush_pending().await?;
        if self.page_spill.is_some() || self.in_memory_page_metadata_bytes < limit_bytes {
            return Ok(());
        }
        // Guard before allocating or mutating resident metadata so errors or
        // future cancellation leave the writer unusable.
        self.failed = true;
        let (writer, spill) = spill_store.new_spill().await?;
        let mut active = PageMetadataSpill::from_spill(writer, spill, self.num_columns as usize);
        for (col_idx, column) in self.column_metadata.iter_mut().enumerate() {
            for page in std::mem::take(&mut column.pages) {
                active.append_page(col_idx, &page).await?;
            }
            active.flush_column(col_idx).await?;
        }
        self.in_memory_page_metadata_bytes = 0;
        self.page_spill = Some(PageSpillState::Active(active));
        self.failed = false;
        Ok(())
    }

    async fn do_write_buffer(writer: &mut (impl AsyncWrite + Unpin), buf: &[u8]) -> Result<()> {
        writer.write_all(buf).await?;
        let pad_bytes = pad_bytes::<PAGE_BUFFER_ALIGNMENT>(buf.len());
        writer.write_all(&PAD_BUFFER[..pad_bytes]).await?;
        Ok(())
    }

    async fn write_page(&mut self, encoded_page: EncodedPage) -> Result<()> {
        let buffers = encoded_page.data;
        let mut buffer_offsets = Vec::with_capacity(buffers.len());
        let mut buffer_sizes = Vec::with_capacity(buffers.len());
        for buffer in buffers {
            buffer_offsets.push(self.writer.tell().await? as u64);
            buffer_sizes.push(buffer.len() as u64);
            Self::do_write_buffer(&mut self.writer, &buffer).await?;
        }
        let encoded_encoding = crate::writer::encode_page_encoding(&encoded_page.description)?;
        let page = pbfile::column_metadata::Page {
            buffer_offsets,
            buffer_sizes,
            encoding: Some(pbfile::Encoding {
                location: Some(pbfile::encoding::Location::Direct(DirectEncoding {
                    encoding: encoded_encoding,
                })),
            }),
            length: encoded_page.num_rows,
            priority: encoded_page.row_number,
        };
        let col_idx = encoded_page.column_idx as usize;
        if matches!(&self.page_spill, Some(PageSpillState::Pending(..))) {
            let Some(PageSpillState::Pending(store, path)) = self.page_spill.take() else {
                unreachable!()
            };
            self.page_spill = Some(PageSpillState::Active(
                PageMetadataSpill::new(store, path, self.num_columns as usize).await?,
            ));
        }
        match &mut self.page_spill {
            Some(PageSpillState::Active(spill)) => spill.append_page(col_idx, &page).await?,
            None => {
                self.in_memory_page_metadata_bytes = self
                    .in_memory_page_metadata_bytes
                    .saturating_add(page.encoded_len());
                self.column_metadata[col_idx].pages.push(page);
            }
            Some(PageSpillState::Pending(..)) => unreachable!(),
        }
        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    async fn write_pages(&mut self, mut encoding_tasks: FuturesOrdered<EncodeTask>) -> Result<()> {
        // As soon as an encoding task is done we write it.  There is no parallelism
        // needed here because "writing" is really just submitting the buffer to the
        // underlying write scheduler (either the OS or object_store's scheduler for
        // cloud writes).  The only time we might truly await on write_page is if the
        // scheduler's write queue is full.
        //
        // Also, there is no point in trying to make write_page parallel anyways
        // because we wouldn't want buffers getting mixed up across pages.
        // Encoding futures can already own work in the shared CPU pool.
        // Dropping them on the first error would detach that work. Stop writes
        // after failure but retain and drain every accepted encoder join.
        let mut first_error = None;
        while let Some(encoding_task) = encoding_tasks.next().await {
            if first_error.is_some() {
                continue;
            }
            let result = match encoding_task {
                Ok(page) => self.write_page(page).await,
                Err(error) => Err(error),
            };
            if let Err(error) = result {
                first_error = Some(error);
            }
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        // Flushing here reaps any upload that has already failed, so the error
        // is attributed to this batch rather than to whichever later batch or
        // the shutdown happens to poll the writer next. It does not wait for
        // in-flight uploads: those are spawned tasks the runtime drives on its
        // own, and blocking on them would stall the next batch behind them.
        self.writer.flush().await?;
        Ok(())
    }

    /// Schedule batches of data to be written to the file
    pub async fn write_batches(
        &mut self,
        batches: impl Iterator<Item = &RecordBatch>,
    ) -> Result<()> {
        for batch in batches {
            self.write_batch(batch).await?;
        }
        Ok(())
    }

    fn prepare_field_arrays(
        &mut self,
        field_arrays: Vec<(usize, ArrayRef)>,
    ) -> Result<Vec<(usize, ArrayRef)>> {
        field_arrays
            .into_iter()
            .map(|(field_idx, array)| {
                let array = self.column_writers[field_idx].prepare_array(array)?;
                Ok((field_idx, array))
            })
            .collect()
    }

    fn initialize(&mut self, mut schema: LanceSchema) -> Result<()> {
        self.options.validate()?;
        let cache_bytes_per_column = if let Some(data_cache_bytes) = self.options.data_cache_bytes {
            let cache_owners = schema
                .fields
                .iter()
                .map(super::cache_owner_count)
                .sum::<usize>()
                .max(1);
            data_cache_bytes / cache_owners as u64
        } else {
            8 * 1024 * 1024
        };

        let max_page_bytes = self
            .options
            .max_page_bytes
            .unwrap_or_else(read_env_max_page_bytes);

        schema.validate()?;

        let keep_original_array = self.options.keep_original_array.unwrap_or(false);
        let encoding_options = EncodingOptions {
            cache_bytes_per_column,
            max_page_bytes,
            keep_original_array,
            buffer_alignment: PAGE_BUFFER_ALIGNMENT as u64,
        };
        let encoder =
            BatchEncoder::try_new(&schema, self.encoding_strategy.as_ref(), &encoding_options)?;
        self.num_columns = encoder.num_columns();

        self.field_rows_written = vec![0; encoder.field_encoders.len()];
        self.column_writers = encoder.field_encoders;
        self.column_metadata = vec![initial_column_metadata(); self.num_columns as usize];
        self.field_id_to_column_indices = encoder.field_id_to_column_index;
        crate::blob_ref_summary::strip(&mut schema);
        self.schema_metadata
            .extend(std::mem::take(&mut schema.metadata));
        self.schema = Some(schema);
        Ok(())
    }

    fn ensure_initialized(&mut self, batch: &RecordBatch) -> Result<&LanceSchema> {
        if self.schema.is_none() {
            let schema = LanceSchema::try_from(batch.schema().as_ref())?;
            self.initialize(schema)?;
        }
        Ok(self.schema.as_ref().unwrap())
    }

    fn field_arrays(&self, batch: &RecordBatch) -> Result<Vec<(usize, ArrayRef)>> {
        self.schema
            .as_ref()
            .unwrap()
            .fields
            .iter()
            .enumerate()
            .map(|(field_idx, field)| {
                let array =
                    batch
                        .column_by_name(&field.name)
                        .ok_or(Error::invalid_input_source(
                            format!(
                                "Cannot write batch.  The batch was missing the column `{}`",
                                field.name
                            )
                            .into(),
                        ))?;
                Ok((field_idx, array.clone()))
            })
            .collect()
    }

    // Encode a set of `(field index, array)` pairs, each advancing only its own
    // column. Each task captures its field's current row offset at encode time,
    // so `advance_columns` must run after this call (never before); the order of
    // the returned tasks relative to `write_pages` does not matter.
    fn encode_columns(
        &mut self,
        field_arrays: &[(usize, ArrayRef)],
        external_buffers: &mut OutOfLineBuffers,
    ) -> Result<Vec<Vec<EncodeTask>>> {
        // Snapshot the starting row number of each field before borrowing the
        // column writers mutably below.
        let row_numbers = field_arrays
            .iter()
            .map(|(field_idx, _)| self.field_rows_written[*field_idx])
            .collect::<Vec<_>>();
        field_arrays
            .iter()
            .zip(row_numbers)
            .map(|((field_idx, array), row_number)| {
                let repdef = RepDefBuilder::default();
                let num_rows = array.len() as u64;
                self.column_writers[*field_idx].maybe_encode(
                    array.clone(),
                    external_buffers,
                    repdef,
                    row_number,
                    num_rows,
                )
            })
            .collect::<Result<Vec<_>>>()
    }

    // Advance the per-field row counters after a set of columns has been
    // written, keeping `rows_written` (the file's logical length) in sync as the
    // longest column. Only the written fields move, so their new totals fold into
    // `rows_written` directly without rescanning every field. (`write_batch`
    // advances every field uniformly and tracks this inline instead.)
    fn advance_columns(&mut self, field_arrays: &[(usize, ArrayRef)]) {
        for (field_idx, array) in field_arrays {
            let new_total = self.field_rows_written[*field_idx] + array.len() as u64;
            self.field_rows_written[*field_idx] = new_total;
            self.rows_written = self.rows_written.max(new_total);
        }
    }

    /// Schedule a batch of data to be written to the file
    ///
    /// Note: the future returned by this method may complete before the data has been fully
    /// flushed to the file (some data may be in the data cache or the I/O cache)
    pub async fn write_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        self.flush_pending().await?;
        if let Some(encoding_tasks) = self.schedule_batch(batch, false).await? {
            self.failed = true;
            self.write_pages(encoding_tasks).await?;
            self.failed = false;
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
        let scheduled = match self.schedule_batch(batch, pages_pending).await {
            Ok(scheduled) => scheduled,
            Err(err) => {
                if self.failed {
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
        self.ensure_usable()?;
        while self.pending.len() > keep {
            // Mark failed before popping pending work so future cancellation
            // mid-write leaves the writer unusable instead of dropping rows silently.
            self.failed = true;
            let Some(tasks) = self.pending.pop_front() else {
                self.failed = false;
                break;
            };
            if let Err(err) = self.write_pages(tasks).await {
                // The file now lacks these pages and the ones still pending.
                drain_pending_encodes(&mut self.pending).await;
                return Err(err);
            }
            self.failed = false;
        }
        Ok(())
    }

    fn ensure_usable(&self) -> Result<()> {
        if self.failed {
            return Err(unusable_writer_error());
        }
        Ok(())
    }

    async fn schedule_batch(
        &mut self,
        batch: &RecordBatch,
        pages_pending: bool,
    ) -> Result<Option<FuturesOrdered<EncodeTask>>> {
        debug!(
            "write_batch called with {} rows, {} columns, and {} bytes of data",
            batch.num_rows(),
            batch.num_columns(),
            batch.get_array_memory_size()
        );
        self.ensure_initialized(batch)?;
        let schema = self
            .schema
            .as_ref()
            .expect("ensure_initialized sets the schema");
        self.expected_types
            .get_or_insert_with(|| ExpectedTypes::new(schema))
            .check_batch(batch)?;
        let field_arrays = self.field_arrays(batch)?;
        let field_arrays = self.prepare_field_arrays(field_arrays)?;
        let num_rows = batch.num_rows() as u64;
        if num_rows == 0 {
            return Ok(None);
        }
        if num_rows > u32::MAX as u64 {
            return Err(Error::invalid_input_source(
                "cannot write Lance files with more than 2^32 rows".into(),
            ));
        }
        // Validate row-counter overflow before mutating column encoders.
        if self.rows_written.checked_add(num_rows).is_none() {
            return Err(Error::invalid_input_source(format!("cannot write batch with {} rows because {} rows have already been written and Lance files cannot contain more than 2^64 rows", num_rows, self.rows_written).into()));
        }
        // First we push each array into its column writer.  This may or may not generate enough
        // data to trigger an encoding task.  We collect any encoding tasks into a queue.
        let mut external_buffers = OutOfLineBuffers::new(
            self.writer.tell().await? as u64,
            PAGE_BUFFER_ALIGNMENT as u64,
        );
        // Guard from destructive encoder mutation / out-of-line buffer writes onward so
        // errors or cancellation cannot leave the writer with partial encoder state.
        self.failed = true;
        let encoding_tasks = self.encode_columns(&field_arrays, &mut external_buffers)?;
        let external_buffers = external_buffers.take_buffers();
        if pages_pending && !external_buffers.is_empty() {
            return Err(Error::invalid_input(
                "a deferred batch needs out-of-line buffers while earlier batches are unwritten; \
                 write it with write_batch instead",
            ));
        }
        // Next, write external buffers
        for external_buffer in external_buffers {
            Self::do_write_buffer(&mut self.writer, &external_buffer).await?;
        }

        let encoding_tasks = encoding_tasks
            .into_iter()
            .flatten()
            .collect::<FuturesOrdered<_>>();

        // `write_batch` advances every field by the same amount, so the longest
        // column simply grows by `num_rows`.
        for field_rows in self.field_rows_written.iter_mut() {
            *field_rows += num_rows;
        }
        self.rows_written += num_rows;
        self.failed = false;

        Ok(Some(encoding_tasks))
    }

    pub fn prepare_for_flush(&mut self) {
        for encoder in &mut self.column_writers {
            encoder.prepare_for_flush();
        }
    }

    /// Write a single column, advancing only that column's row counter.
    ///
    /// Unlike [`write_batch`](Self::write_batch), which advances every column
    /// from a single shared row counter, this method advances one column
    /// independently. Used across calls it produces a single file whose columns
    /// may have different item counts.
    ///
    /// `column_index` refers to a top-level field in the writer's schema (the
    /// same order as the schema's fields); a nested child cannot be targeted on
    /// its own. Because each call writes the whole field from a single array, the
    /// children of a struct field always advance together and stay equal-length;
    /// only different top-level fields can diverge in length. A column may be
    /// written across multiple calls; its values are appended. A field that is
    /// never written ends up as a zero-length column. The writer must have been
    /// created with an explicit schema (via [`try_new`](Self::try_new)); a lazy
    /// schema cannot be inferred here because individual calls need not cover
    /// every field.
    ///
    /// ```
    /// # use arrow_array::{ArrayRef, Int32Array};
    /// # use std::sync::Arc;
    /// # use lance_file::writer::FileWriter;
    /// # async fn example(writer: &mut FileWriter) -> lance_core::Result<()> {
    /// // Field 0 gets three values, field 1 gets one — a non-rectangular file.
    /// writer.write_column(0, Arc::new(Int32Array::from(vec![1, 2, 3]))).await?;
    /// writer.write_column(1, Arc::new(Int32Array::from(vec![10]))).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn write_column(&mut self, column_index: usize, array: ArrayRef) -> Result<()> {
        self.flush_pending().await?;
        let schema = self.schema.as_ref().ok_or_else(|| {
            Error::invalid_input_source(
                "write_column requires the writer to be created with an explicit schema".into(),
            )
        })?;
        if column_index >= schema.fields.len() {
            return Err(Error::invalid_input_source(
                format!(
                    "write_column: field index {} is out of bounds (schema has {} fields)",
                    column_index,
                    schema.fields.len()
                )
                .into(),
            ));
        }
        if array.len() as u64 > u32::MAX as u64 {
            return Err(Error::invalid_input_source(
                "cannot write Lance files with more than 2^32 rows".into(),
            ));
        }
        self.expected_types
            .get_or_insert_with(|| ExpectedTypes::new(schema))
            .check_column(column_index, &array)?;
        let array = self.column_writers[column_index].prepare_array(array)?;

        // A never-advanced field simply remains a zero-length column, which the
        // encoders handle at `finish` time.
        if array.is_empty() {
            return Ok(());
        }

        let columns = [(column_index, array)];
        let mut external_buffers =
            OutOfLineBuffers::new(self.tell().await?, PAGE_BUFFER_ALIGNMENT as u64);
        self.failed = true;
        let encoding_tasks = self.encode_columns(&columns, &mut external_buffers)?;
        for external_buffer in external_buffers.take_buffers() {
            Self::do_write_buffer(&mut self.writer, &external_buffer).await?;
        }
        let encoding_tasks = encoding_tasks
            .into_iter()
            .flatten()
            .collect::<FuturesOrdered<_>>();

        self.advance_columns(&columns);
        self.write_pages(encoding_tasks).await?;
        self.failed = false;
        Ok(())
    }

    async fn write_column_metadata(
        &mut self,
        metadata: pbfile::ColumnMetadata,
    ) -> Result<(u64, u64)> {
        let metadata_bytes = metadata.encode_to_vec();
        let position = self.writer.tell().await? as u64;
        let len = metadata_bytes.len() as u64;
        self.writer.write_all(&metadata_bytes).await?;
        Ok((position, len))
    }

    async fn write_column_metadatas(&mut self) -> Result<Vec<(u64, u64)>> {
        self.failed = true;
        let metadatas = std::mem::take(&mut self.column_metadata);

        // If spilling, finalize the spill writer and reopen for reading.
        let spill_state = self.page_spill.take();
        let (spill_chunks, spill_reader, _spill_guard) =
            if let Some(PageSpillState::Active(spill)) = spill_state {
                let (chunks, reader, spill_guard) = spill.into_reader().await?;
                (chunks, Some(reader), spill_guard)
            } else {
                (Vec::new(), None, None)
            };

        let mut metadata_positions = Vec::with_capacity(metadatas.len());
        for (col_idx, mut metadata) in metadatas.into_iter().enumerate() {
            if let Some(reader) = &spill_reader {
                let mut pages = Vec::new();
                for &(offset, len) in &spill_chunks[col_idx] {
                    let expected_len = len as usize;
                    let data = reader
                        .get_range_u64(offset..offset + u64::from(len))
                        .await
                        .map_err(|e| Error::io_source(Box::new(e)))?;
                    if data.len() != expected_len {
                        return Err(Error::io(format!(
                            "short read from page metadata spill: expected {expected_len} bytes, got {}",
                            data.len()
                        )));
                    }
                    pages.extend(decode_spilled_chunk(&data)?);
                }
                metadata.pages = pages;
            }
            metadata_positions.push(self.write_column_metadata(metadata).await?);
        }

        Ok(metadata_positions)
    }

    fn make_file_descriptor(
        schema: &lance_core::datatypes::Schema,
        num_rows: u64,
    ) -> Result<pb::FileDescriptor> {
        let fields_with_meta = FieldsWithMeta::from(schema);
        Ok(pb::FileDescriptor {
            schema: Some(pb::Schema {
                fields: fields_with_meta.fields.0,
                metadata: fields_with_meta.metadata,
            }),
            length: num_rows,
        })
    }

    async fn write_global_buffers(&mut self) -> Result<Vec<(u64, u64)>> {
        let schema = self.schema.as_mut().ok_or(Error::invalid_input("No schema provided on writer open and no data provided.  Schema is unknown and file cannot be created"))?;
        schema.metadata = std::mem::take(&mut self.schema_metadata);
        // Use descriptor layout for blob v2 fields in the footer to avoid exposing logical child fields.
        schema
            .fields
            .iter_mut()
            .for_each(|f| f.unload_blobs_recursive());

        let file_descriptor = Self::make_file_descriptor(schema, self.rows_written)?;
        let file_descriptor_bytes = file_descriptor.encode_to_vec();
        let file_descriptor_len = file_descriptor_bytes.len() as u64;
        let file_descriptor_position = self.writer.tell().await? as u64;
        self.writer.write_all(&file_descriptor_bytes).await?;
        let mut gbo_table = Vec::with_capacity(1 + self.global_buffers.len());
        gbo_table.push((file_descriptor_position, file_descriptor_len));
        gbo_table.append(&mut self.global_buffers);
        Ok(gbo_table)
    }

    /// Add a metadata entry to the schema
    ///
    /// This method is useful because sometimes the metadata is not known until after the
    /// data has been written.  This method allows you to alter the schema metadata.  It
    /// must be called before `finish` is called.
    pub fn add_schema_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {
        let key = key.into();
        if !key.starts_with(crate::blob_ref_summary::PREFIX) {
            self.schema_metadata.insert(key, value.into());
        }
    }

    /// Prepare the writer when column data and metadata were produced externally.
    ///
    /// This is useful for flows that copy already-encoded pages (e.g., binary copy
    /// during compaction) where the column buffers have been written directly and we
    /// only need to write the footer and schema metadata. The provided
    /// `column_metadata` must describe the buffers already persisted by the
    /// underlying `ObjectWriter`, and `rows_written` should reflect the total number
    /// of rows in those buffers.
    pub fn initialize_with_external_metadata(
        &mut self,
        mut schema: lance_core::datatypes::Schema,
        column_metadata: Vec<pbfile::ColumnMetadata>,
        rows_written: u64,
    ) {
        crate::blob_ref_summary::strip(&mut schema);
        self.schema_metadata
            .extend(std::mem::take(&mut schema.metadata));
        self.schema = Some(schema);
        self.num_columns = column_metadata.len() as u32;
        self.column_metadata = column_metadata;
        self.rows_written = rows_written;
    }

    /// Adds a global buffer to the file
    ///
    /// The global buffer can contain any arbitrary bytes.  It will be written to the disk
    /// immediately.  This method returns the index of the global buffer (this will always
    /// start at 1 and increment by 1 each time this method is called)
    pub async fn add_global_buffer(&mut self, buffer: Bytes) -> Result<u32> {
        self.flush_pending().await?;
        let position = self.writer.tell().await? as u64;
        let len = buffer.len() as u64;
        Self::do_write_buffer(&mut self.writer, &buffer).await?;
        self.global_buffers.push((position, len));
        Ok(self.global_buffers.len() as u32)
    }

    async fn finish_writers(&mut self) -> Result<()> {
        let mut col_idx = 0;
        for mut writer in std::mem::take(&mut self.column_writers) {
            let mut external_buffers = OutOfLineBuffers::new(
                self.writer.tell().await? as u64,
                PAGE_BUFFER_ALIGNMENT as u64,
            );
            let columns = writer.finish(&mut external_buffers).await?;
            for buffer in external_buffers.take_buffers() {
                self.writer.write_all(&buffer).await?;
            }
            debug_assert_eq!(
                columns.len(),
                writer.num_columns() as usize,
                "Expected {} columns from column at index {} and got {}",
                writer.num_columns(),
                col_idx,
                columns.len()
            );
            for column in columns {
                for page in column.final_pages {
                    self.write_page(page).await?;
                }
                let column_metadata = &mut self.column_metadata[col_idx];
                let mut buffer_pos = self.writer.tell().await? as u64;
                for buffer in column.column_buffers {
                    column_metadata.buffer_offsets.push(buffer_pos);
                    let mut size = 0;
                    Self::do_write_buffer(&mut self.writer, &buffer).await?;
                    size += buffer.len() as u64;
                    buffer_pos += size;
                    column_metadata.buffer_sizes.push(size);
                }
                let encoded_encoding = Any::from_msg(&column.encoding)?.encode_to_vec();
                column_metadata.encoding = Some(pbfile::Encoding {
                    location: Some(pbfile::encoding::Location::Direct(pbfile::DirectEncoding {
                        encoding: encoded_encoding,
                    })),
                });
                col_idx += 1;
            }
        }
        if col_idx != self.column_metadata.len() {
            panic!(
                "Column writers finished with {} columns but we expected {}",
                col_idx,
                self.column_metadata.len()
            );
        }
        Ok(())
    }

    /// Finishes writing the file
    ///
    /// This method will wait until all data has been flushed to the file.  Then it
    /// will write the file metadata and the footer.  It will not return until all
    /// data has been flushed and the file has been closed.
    ///
    /// Returns a summary of the completed file write.
    pub async fn finish(&mut self) -> Result<FileWriteSummary> {
        Ok(self.finish_with_metadata_size().await?.summary())
    }

    pub(crate) async fn finish_with_metadata_size(&mut self) -> Result<FileWriteResult> {
        // 1. flush any remaining data and write out those pages
        self.flush_pending().await?;
        // Finalization destructively consumes writers, metadata and active spill
        // state, so keep `failed` armed from this point forward to prevent any
        // retry after error or cancellation from emitting an incomplete footer.
        self.failed = true;
        let mut external_buffers = OutOfLineBuffers::new(
            self.writer.tell().await? as u64,
            PAGE_BUFFER_ALIGNMENT as u64,
        );
        let encoding_tasks = self
            .column_writers
            .iter_mut()
            .map(|writer| writer.flush(&mut external_buffers))
            .collect::<Result<Vec<_>>>()?;
        for external_buffer in external_buffers.take_buffers() {
            Self::do_write_buffer(&mut self.writer, &external_buffer).await?;
        }
        let encoding_tasks = encoding_tasks
            .into_iter()
            .flatten()
            .collect::<FuturesOrdered<_>>();
        self.write_pages(encoding_tasks).await?;

        if !self.column_writers.is_empty() {
            self.finish_writers().await?;
        }

        // 3. write global buffers (we write the schema here)
        let global_buffer_offsets = self.write_global_buffers().await?;
        let metadata_start = global_buffer_offsets
            .first()
            .map(|(position, _)| *position)
            .ok_or_else(|| Error::internal("schema descriptor was not written"))?;
        let num_global_buffers = global_buffer_offsets.len() as u32;

        // 4. write the column metadatas
        let column_metadata_start = self.writer.tell().await? as u64;
        let metadata_positions = self.write_column_metadatas().await?;

        // 5. write the column metadata offset table
        let cmo_table_start = self.writer.tell().await? as u64;
        for (meta_pos, meta_len) in metadata_positions {
            self.writer.write_u64_le(meta_pos).await?;
            self.writer.write_u64_le(meta_len).await?;
        }

        // 6. write global buffers offset table
        let gbo_table_start = self.writer.tell().await? as u64;
        for (gbo_pos, gbo_len) in global_buffer_offsets {
            self.writer.write_u64_le(gbo_pos).await?;
            self.writer.write_u64_le(gbo_len).await?;
        }

        // 7. write the footer
        self.writer.write_u64_le(column_metadata_start).await?;
        self.writer.write_u64_le(cmo_table_start).await?;
        self.writer.write_u64_le(gbo_table_start).await?;
        self.writer.write_u32_le(num_global_buffers).await?;
        self.writer.write_u32_le(self.num_columns).await?;
        self.writer.write_u16_le(0).await?;
        self.writer.write_u16_le(3).await?;
        self.writer.write_all(MAGIC).await?;

        // 7. close the writer
        let write_result = ObjectWriter::shutdown(self.writer.as_mut()).await?;

        let summary = FileWriteSummary {
            num_rows: self.rows_written,
            size_bytes: write_result.size as u64,
        };
        FileWriteResult::try_new(summary, metadata_start)
    }

    pub async fn abort(&mut self) {
        // For multipart uploads, ObjectWriter's Drop impl will abort
        // the upload when the writer is dropped.
    }

    pub async fn tell(&mut self) -> Result<u64> {
        self.flush_pending().await?;
        Ok(self.writer.tell().await? as u64)
    }

    /// Append a buffer whose metadata is supplied by the caller.
    pub async fn write_external_buffer(&mut self, bytes: &[u8]) -> Result<(u64, u64)> {
        self.flush_pending().await?;
        let start = self.tell().await?;
        self.writer.write_all(bytes).await?;
        Ok((start, bytes.len() as u64))
    }

    pub fn field_id_to_column_indices(&self) -> &[(FieldId, u32)] {
        &self.field_id_to_column_indices
    }
}

// Creates a lance footer and appends it to the encoded data
//
// The logic here is very similar to logic in the FileWriter except we
// are using BufMut (put_xyz) instead of AsyncWrite (write_xyz).
pub fn concat_lance_footer(batch: &EncodedBatch, write_schema: bool) -> Result<Bytes> {
    // Estimating 1MiB for file footer
    let mut data = BytesMut::with_capacity(batch.data.len() + 1024 * 1024);
    data.put(batch.data.clone());
    // write global buffers (we write the schema here)
    let global_buffers = if write_schema {
        let schema_start = data.len() as u64;
        let mut lance_schema = lance_core::datatypes::Schema::try_from(batch.schema.as_ref())?;
        crate::blob_ref_summary::strip(&mut lance_schema);
        let descriptor = Writer::make_file_descriptor(&lance_schema, batch.num_rows)?;
        let descriptor_bytes = descriptor.encode_to_vec();
        let descriptor_len = descriptor_bytes.len() as u64;
        data.put(descriptor_bytes.as_slice());

        vec![(schema_start, descriptor_len)]
    } else {
        vec![]
    };
    let col_metadata_start = data.len() as u64;

    let mut col_metadata_positions = Vec::new();
    // Write column metadata
    for col in &batch.page_table {
        let position = data.len() as u64;
        let pages = col
            .page_infos
            .iter()
            .map(|page_info| {
                let encoded_encoding = crate::writer::encode_page_encoding(&page_info.encoding)?;
                let (buffer_offsets, buffer_sizes): (Vec<_>, Vec<_>) = page_info
                    .buffer_offsets_and_sizes
                    .as_ref()
                    .iter()
                    .copied()
                    .unzip();
                Ok(pbfile::column_metadata::Page {
                    buffer_offsets,
                    buffer_sizes,
                    encoding: Some(pbfile::Encoding {
                        location: Some(pbfile::encoding::Location::Direct(DirectEncoding {
                            encoding: encoded_encoding,
                        })),
                    }),
                    length: page_info.num_rows,
                    priority: page_info.priority,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let (buffer_offsets, buffer_sizes): (Vec<_>, Vec<_>) =
            col.buffer_offsets_and_sizes.iter().copied().unzip();
        let encoded_col_encoding = Any::from_msg(&col.encoding)?.encode_to_vec();
        let column = pbfile::ColumnMetadata {
            pages,
            buffer_offsets,
            buffer_sizes,
            encoding: Some(pbfile::Encoding {
                location: Some(pbfile::encoding::Location::Direct(pbfile::DirectEncoding {
                    encoding: encoded_col_encoding,
                })),
            }),
        };
        let column_bytes = column.encode_to_vec();
        col_metadata_positions.push((position, column_bytes.len() as u64));
        data.put(column_bytes.as_slice());
    }
    // Write column metadata offsets table
    let cmo_table_start = data.len() as u64;
    for (meta_pos, meta_len) in col_metadata_positions {
        data.put_u64_le(meta_pos);
        data.put_u64_le(meta_len);
    }
    // Write global buffers offsets table
    let gbo_table_start = data.len() as u64;
    let num_global_buffers = global_buffers.len() as u32;
    for (gbo_pos, gbo_len) in global_buffers {
        data.put_u64_le(gbo_pos);
        data.put_u64_le(gbo_len);
    }

    // write the footer
    data.put_u64_le(col_metadata_start);
    data.put_u64_le(cmo_table_start);
    data.put_u64_le(gbo_table_start);
    data.put_u32_le(num_global_buffers);
    data.put_u32_le(batch.page_table.len() as u32);
    data.put_u16_le(2);
    data.put_u16_le(0);
    data.put(MAGIC.as_slice());

    Ok(data.freeze())
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn page_encoder_failure_drains_remaining_work() {
        let store = lance_io::storage::Storage::memory();
        let writer = store
            .create(&lance_io::storage::Path::from("failure.lance"))
            .await
            .unwrap();
        let mut writer =
            super::Writer::new_lazy(writer, crate::writer::FileWriterOptions::default());
        crate::writer::writer_tests::assert_page_encoder_failure_drains(move |tasks| async move {
            writer.write_pages(tasks).await
        })
        .await;
    }

    #[tokio::test]
    async fn v2_0_spill_page_metadata_parity_disk_cap_and_cancellation() {
        use std::pin::Pin;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::task::{Context, Poll};

        use arrow_array::{Int32Array, RecordBatch};
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use futures::TryStreamExt;
        use lance_core::cache::LanceCache;
        use lance_core::datatypes::Schema as LanceSchema;
        use lance_core::{Error, Result};
        use lance_derive::async_trait;
        use lance_io::object_writer::WriteResult;
        use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
        use lance_io::spill::{LocalSpillStore, Spill, SpillStore};
        use lance_io::storage::{Path, Storage};
        use lance_io::traits::{Reader as ObjectReader, Writer as ObjectWriterTrait};
        use lance_io::utils::CachedFileSize;
        use tokio::io::AsyncWrite;

        use crate::reader::{FileReader, FileReaderOptions};
        use crate::writer::FileWriterOptions;

        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "x",
            DataType::Int32,
            false,
        )]));
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
        let make_batch = |start: i32, len: i32| {
            RecordBatch::try_new(
                arrow_schema.clone(),
                vec![Arc::new(Int32Array::from_iter_values(start..start + len))],
            )
            .unwrap()
        };

        // 1) Lazy threshold + exact FileReader parity + spill cleanup.
        let spill_store = LocalSpillStore::new().unwrap();
        let metrics = spill_store.metrics();
        let storage = Arc::new(Storage::memory());
        let path = Path::from("v2_0_meta_spill.lance");
        let mut writer = super::Writer::try_new(
            storage.create(&path).await.unwrap(),
            lance_schema.clone(),
            FileWriterOptions {
                data_cache_bytes: Some(512),
                max_page_bytes: Some(512),
                keep_original_array: None,
            },
        )
        .unwrap();

        let mut expected = Vec::new();
        for i in 0..8 {
            let batch = make_batch(i * 256, 256);
            expected.extend(i * 256..(i + 1) * 256);
            writer.write_batch(&batch).await.unwrap();
            if i == 0 {
                writer
                    .spill_page_metadata_if_needed_with_limit(&spill_store, 1024 * 1024)
                    .await
                    .unwrap();
                assert_eq!(metrics.snapshot().files_created, 0);
            } else {
                writer
                    .spill_page_metadata_if_needed_with_limit(&spill_store, 64)
                    .await
                    .unwrap();
            }
        }
        assert_eq!(metrics.snapshot().files_created, 1);
        assert_eq!(metrics.snapshot().live_files, 1);
        let summary = writer.finish().await.unwrap();
        assert_eq!(summary.num_rows, expected.len() as u64);
        let usage = metrics.snapshot();
        assert_eq!(usage.live_files, 0, "{usage:?}");
        assert_eq!(usage.charged_bytes, 0, "{usage:?}");
        assert!(usage.bytes_written > 0 && usage.bytes_read > 0);

        let scheduler =
            ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(&storage));
        let fh = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            fh,
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let batches: Vec<RecordBatch> = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                1024,
                1,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let actual: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(actual, expected);

        // 2) DiskCapExceeded during spill activation poisons writer and cleans up.
        let capped_store = LocalSpillStore::with_cap(0).unwrap();
        let capped_metrics = capped_store.metrics();
        let mut writer = super::Writer::try_new(
            storage
                .create(&Path::from("v2_0_meta_cap.lance"))
                .await
                .unwrap(),
            lance_schema.clone(),
            FileWriterOptions {
                data_cache_bytes: Some(512),
                max_page_bytes: Some(512),
                keep_original_array: None,
            },
        )
        .unwrap();
        writer.write_batch(&make_batch(0, 512)).await.unwrap();
        let err = writer
            .spill_page_metadata_if_needed_with_limit(&capped_store, 1)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::DiskCapExceeded { cap_bytes: 0, .. }));
        assert!(writer.write_batch(&make_batch(512, 64)).await.is_err());
        assert!(writer.finish().await.is_err());
        assert_eq!(capped_metrics.snapshot().live_files, 0);
        assert_eq!(capped_metrics.snapshot().charged_bytes, 0);

        // 3) Cancellation mid-spill_page_metadata_if_needed poisons writer.
        struct PendingSpillWriter;
        impl AsyncWrite for PendingSpillWriter {
            fn poll_write(
                self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
                _buf: &[u8],
            ) -> Poll<std::io::Result<usize>> {
                Poll::Pending
            }
            fn poll_flush(
                self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
            ) -> Poll<std::io::Result<()>> {
                Poll::Pending
            }
            fn poll_shutdown(
                self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
            ) -> Poll<std::io::Result<()>> {
                Poll::Pending
            }
        }
        #[async_trait]
        impl ObjectWriterTrait for PendingSpillWriter {
            async fn tell(&mut self) -> Result<usize> {
                Ok(0)
            }
            async fn shutdown(&mut self) -> Result<WriteResult> {
                Ok(WriteResult {
                    size: 0,
                    e_tag: None,
                })
            }
        }
        struct DummySpill;
        #[async_trait]
        impl Spill for DummySpill {
            async fn reader(&self) -> Result<Box<dyn ObjectReader>> {
                unreachable!()
            }
        }
        struct PendingSpillStore;
        #[async_trait]
        impl SpillStore for PendingSpillStore {
            async fn new_spill(&self) -> Result<(Box<dyn ObjectWriterTrait>, Box<dyn Spill>)> {
                Ok((Box::new(PendingSpillWriter), Box::new(DummySpill)))
            }
        }

        let mut writer = super::Writer::try_new(
            storage
                .create(&Path::from("v2_0_meta_cancel.lance"))
                .await
                .unwrap(),
            lance_schema.clone(),
            FileWriterOptions {
                data_cache_bytes: Some(512),
                max_page_bytes: Some(512),
                keep_original_array: None,
            },
        )
        .unwrap();
        writer.write_batch(&make_batch(0, 512)).await.unwrap();
        {
            let mut fut =
                Box::pin(writer.spill_page_metadata_if_needed_with_limit(&PendingSpillStore, 1));
            let waker = futures::task::noop_waker();
            let mut cx = Context::from_waker(&waker);
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        }
        assert!(writer.write_batch(&make_batch(512, 64)).await.is_err());
        assert!(writer.finish().await.is_err());

        // 4) Cancellation during write_pending_beyond poisons writer.
        struct PendingOnceWriter {
            inner: Box<dyn ObjectWriterTrait>,
            block: Arc<AtomicBool>,
        }
        impl AsyncWrite for PendingOnceWriter {
            fn poll_write(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
                buf: &[u8],
            ) -> Poll<std::io::Result<usize>> {
                if self.block.load(Ordering::Acquire) {
                    return Poll::Pending;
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
        impl ObjectWriterTrait for PendingOnceWriter {
            async fn tell(&mut self) -> Result<usize> {
                self.inner.tell().await
            }
            async fn shutdown(&mut self) -> Result<WriteResult> {
                self.inner.shutdown().await
            }
        }

        let block = Arc::new(AtomicBool::new(false));
        let inner = storage
            .create(&Path::from("v2_0_pending_cancel.lance"))
            .await
            .unwrap();
        let mut writer = super::Writer::try_new(
            Box::new(PendingOnceWriter {
                inner,
                block: block.clone(),
            }),
            lance_schema.clone(),
            FileWriterOptions {
                data_cache_bytes: Some(512),
                max_page_bytes: Some(512),
                keep_original_array: None,
            },
        )
        .unwrap();
        writer
            .write_batch_deferred(&make_batch(0, 512), 4)
            .await
            .unwrap();
        // Wait briefly so background encode task completes before we poll write_pending.
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        block.store(true, Ordering::Release);
        {
            let mut fut = Box::pin(writer.write_pending());
            let waker = futures::task::noop_waker();
            let mut cx = Context::from_waker(&waker);
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        }
        block.store(false, Ordering::Release);
        assert!(writer.write_batch(&make_batch(512, 64)).await.is_err());
        assert!(writer.finish().await.is_err());

        // 5) Error during active-spill finalization poisons retry of finish().
        struct FailOnArmWriter {
            inner: Box<dyn ObjectWriterTrait>,
            fail_next: Arc<AtomicBool>,
        }
        impl AsyncWrite for FailOnArmWriter {
            fn poll_write(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
                buf: &[u8],
            ) -> Poll<std::io::Result<usize>> {
                if self.fail_next.swap(false, Ordering::AcqRel) {
                    return Poll::Ready(Err(std::io::Error::other("injected finalize error")));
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
        impl ObjectWriterTrait for FailOnArmWriter {
            async fn tell(&mut self) -> Result<usize> {
                self.inner.tell().await
            }
            async fn shutdown(&mut self) -> Result<WriteResult> {
                self.inner.shutdown().await
            }
        }

        let fail_next = Arc::new(AtomicBool::new(false));
        let inner = storage
            .create(&Path::from("v2_0_finalize_fail.lance"))
            .await
            .unwrap();
        let mut writer = super::Writer::try_new(
            Box::new(FailOnArmWriter {
                inner,
                fail_next: fail_next.clone(),
            }),
            lance_schema,
            FileWriterOptions {
                data_cache_bytes: Some(512),
                max_page_bytes: Some(512),
                keep_original_array: None,
            },
        )
        .unwrap();
        let spill_store2 = LocalSpillStore::new().unwrap();
        writer.write_batch(&make_batch(0, 512)).await.unwrap();
        writer
            .spill_page_metadata_if_needed_with_limit(&spill_store2, 1)
            .await
            .unwrap();
        fail_next.store(true, Ordering::Release);
        assert!(writer.finish().await.is_err());
        // Retry must fail rather than emitting an incomplete footer.
        assert!(writer.finish().await.is_err());
        drop(writer);
        assert_eq!(spill_store2.metrics().snapshot().live_files, 0);
    }
}
