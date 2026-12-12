// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use core::panic;
use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, LargeListArray, ListArray, MapArray, OffsetSizeTrait,
    RecordBatch, StructArray, make_array,
};
use arrow_buffer::{BooleanBuffer, BooleanBufferBuilder, NullBuffer};
use bytes::{Buf, Bytes, BytesMut};
use futures::{
    FutureExt, Stream, StreamExt,
    stream::{self, BoxStream, FuturesOrdered},
};
use lance_core::{
    Error, Result,
    datatypes::{Field, FieldId, Schema},
    utils::{
        bit::pad_bytes,
        tokio::{cpu_work_owner, get_num_compute_intensive_cpus, with_cpu_work_owner},
    },
};
use lance_encoding::{
    decoder::PageEncoding,
    encoder::{
        BatchEncoder, EncodeTask, EncodedBatch, EncodedPage, EncodingOptions, FieldEncoder,
        OutOfLineBuffers,
    },
    format::pb23::value_plane::Codec,
    repdef::RepDefBuilder,
};
use lance_io::storage::Path;
use lance_io::{
    spill::{Spill, SpillResources, SpillStore},
    storage::Storage,
    traits::Writer as ObjectWriter,
};
use log::debug;
use prost::Message;
use prost_types::Any;
use tokio::io::{AsyncWrite, AsyncWriteExt};
use tracing::instrument;

use crate::{
    datatypes::FieldsWithMeta,
    format::{pb, pbfile},
    writer::{ExpectedTypes, FileWriterOptions, PAGE_BUFFER_ALIGNMENT, read_env_max_page_bytes},
};

use super::{
    page_metadata::{MetadataSpill, ResourceMetadata, resident_page_bytes},
    resources::DEFERRED_BATCH_RESERVATION,
};

mod page_buffer_tail;

use page_buffer_tail::{DEFERRED_BUFFER_OFFSET, PageBufferTail};

const PAD_BUFFER: [u8; PAGE_BUFFER_ALIGNMENT] = [72; PAGE_BUFFER_ALIGNMENT];

// Pages encoded ahead of the writer, about 512 MiB at the default page size. Large
// pages also split their compression across the CPU pool, so more slots add memory
// faster than throughput on large hosts.
const MAX_IN_FLIGHT_PAGES: usize = 16;

// Total in-memory budget for serialized page metadata before spill.
const DEFAULT_SPILL_BUFFER_LIMIT: usize = 256 * 1024;

// Upper bounds on concurrently prefetched spilled metadata chunks and their
// combined in-flight byte size.
const MAX_SPILL_PREFETCH_CHUNKS: usize = 64;
const MAX_SPILL_PREFETCH_BYTES: usize = 16 * 1024 * 1024;

struct SpillChunkPrefetcher<'a> {
    reader: &'a dyn lance_io::traits::Reader,
    chunks: &'a [Vec<(u64, usize)>],
    next_col: usize,
    next_chunk: usize,
    in_flight: FuturesOrdered<futures::future::BoxFuture<'static, (usize, Result<Bytes>)>>,
    in_flight_bytes: usize,
    max_concurrency: usize,
    max_bytes: usize,
}

impl<'a> SpillChunkPrefetcher<'a> {
    fn new(
        reader: &'a dyn lance_io::traits::Reader,
        chunks: &'a [Vec<(u64, usize)>],
        io_parallelism: usize,
    ) -> Self {
        Self::with_limits(
            reader,
            chunks,
            io_parallelism.clamp(1, MAX_SPILL_PREFETCH_CHUNKS),
            MAX_SPILL_PREFETCH_BYTES,
        )
    }

    fn with_limits(
        reader: &'a dyn lance_io::traits::Reader,
        chunks: &'a [Vec<(u64, usize)>],
        max_concurrency: usize,
        max_bytes: usize,
    ) -> Self {
        Self {
            reader,
            chunks,
            next_col: 0,
            next_chunk: 0,
            in_flight: FuturesOrdered::new(),
            in_flight_bytes: 0,
            max_concurrency: max_concurrency.max(1),
            max_bytes,
        }
    }

    fn fill(&mut self) {
        while self.in_flight.len() < self.max_concurrency {
            let Some((offset, len)) = self.peek_next() else {
                break;
            };
            if !self.in_flight.is_empty()
                && self.in_flight_bytes.saturating_add(len) > self.max_bytes
            {
                break;
            }
            self.advance();
            self.in_flight_bytes = self.in_flight_bytes.saturating_add(len);
            let fut = self.reader.get_range_u64(offset..offset + len as u64);
            self.in_flight.push_back(
                async move {
                    let result = fut.await.map_err(|error| Error::io_source(Box::new(error)));
                    (len, result)
                }
                .boxed(),
            );
        }
    }

    fn peek_next(&mut self) -> Option<(u64, usize)> {
        while self.next_col < self.chunks.len() {
            if let Some(&entry) = self.chunks[self.next_col].get(self.next_chunk) {
                return Some(entry);
            }
            self.next_col += 1;
            self.next_chunk = 0;
        }
        None
    }

    fn advance(&mut self) {
        self.next_chunk += 1;
        if self.next_chunk >= self.chunks[self.next_col].len() {
            self.next_col += 1;
            self.next_chunk = 0;
        }
    }

    async fn next_column_pages(
        &mut self,
        num_chunks: usize,
    ) -> Result<Vec<pbfile::column_metadata::Page>> {
        let mut pages = Vec::new();
        for _ in 0..num_chunks {
            self.fill();
            let (len, result) = self
                .in_flight
                .next()
                .await
                .ok_or_else(|| Error::internal("spill chunk prefetcher exhausted early"))?;
            self.in_flight_bytes = self.in_flight_bytes.saturating_sub(len);
            let data = result?;
            if data.len() != len {
                return Err(Error::io(format!(
                    "short read from page metadata spill: expected {len} bytes, got {}",
                    data.len()
                )));
            }
            pages.extend(decode_spilled_chunk(&data)?);
        }
        Ok(pages)
    }
}

enum PageSpillBacking {
    Path { storage: Arc<Storage>, path: Path },
    Spill(Box<dyn Spill>),
}

struct PageMetadataSpill {
    writer: Box<dyn ObjectWriter>,
    backing: PageSpillBacking,
    position: u64,
    column_buffers: Vec<Vec<u8>>,
    column_chunks: Vec<Vec<(u64, usize)>>,
    buffered_bytes: usize,
    buffered_columns: Vec<usize>,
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
        Self {
            writer,
            backing,
            position: 0,
            column_buffers: vec![Vec::new(); num_columns],
            column_chunks: vec![Vec::new(); num_columns],
            buffered_bytes: 0,
            buffered_columns: Vec::new(),
        }
    }

    async fn append_page(
        &mut self,
        column_index: usize,
        page: &pbfile::column_metadata::Page,
    ) -> Result<()> {
        let column = &mut self.column_buffers[column_index];
        let previous_len = column.len();
        page.encode_length_delimited(&mut *column)
            .map_err(|error| {
                Error::io_source(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    error,
                )))
            })?;
        if previous_len == 0 {
            self.buffered_columns.push(column_index);
        }
        self.buffered_bytes += column.len() - previous_len;
        if self.buffered_bytes >= DEFAULT_SPILL_BUFFER_LIMIT {
            self.flush().await?;
        }
        Ok(())
    }

    async fn flush(&mut self) -> Result<()> {
        if self.buffered_bytes == 0 {
            return Ok(());
        }
        // A wide schema can have just a few bytes for each column. Pack them
        // into one write, keeping each column's range independently readable.
        let mut block = tokio::io::BufWriter::with_capacity(
            self.buffered_bytes.min(DEFAULT_SPILL_BUFFER_LIMIT),
            &mut self.writer,
        );
        for &index in &self.buffered_columns {
            block.write_all(&self.column_buffers[index]).await?;
        }
        block.flush().await?;
        for index in self.buffered_columns.drain(..) {
            let column = std::mem::take(&mut self.column_buffers[index]);
            self.column_chunks[index].push((self.position, column.len()));
            self.position += column.len() as u64;
        }
        self.buffered_bytes = 0;
        Ok(())
    }

    async fn shutdown_writer(&mut self) -> Result<()> {
        self.flush().await?;
        ObjectWriter::shutdown(self.writer.as_mut()).await?;
        Ok(())
    }

    async fn into_reader(
        mut self,
    ) -> Result<(
        Vec<Vec<(u64, usize)>>,
        Box<dyn lance_io::traits::Reader>,
        Option<Box<dyn Spill>>,
        usize,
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
                let io_parallelism = storage.io_parallelism();
                Ok((column_chunks, reader, None, io_parallelism))
            }
            PageSpillBacking::Spill(spill) => {
                let reader = spill.reader().await?;
                let io_parallelism =
                    get_num_compute_intensive_cpus().clamp(1, MAX_SPILL_PREFETCH_CHUNKS);
                Ok((column_chunks, reader, Some(spill), io_parallelism))
            }
        }
    }
}

fn decode_spilled_chunk(data: &Bytes) -> Result<Vec<pbfile::column_metadata::Page>> {
    let mut pages = Vec::new();
    let mut cursor = data.clone();
    while cursor.has_remaining() {
        let page = pbfile::column_metadata::Page::decode_length_delimited(&mut cursor).map_err(
            |error| {
                Error::io_source(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    error,
                )))
            },
        )?;
        pages.push(page);
    }
    Ok(pages)
}

enum PageSpillState {
    Pending(Arc<Storage>, Path),
    Active(PageMetadataSpill),
}

fn initial_column_metadata() -> pbfile::ColumnMetadata {
    pbfile::ColumnMetadata {
        pages: Vec::new(),
        buffer_offsets: Vec::new(),
        buffer_sizes: Vec::new(),
        encoding: None,
    }
}

/// Marks a [`StructuralFileSink`] as poisoned if dropped before [`Self::disarm`],
/// guaranteeing both error returns and future cancellation poison the sink.
struct PoisonOnDrop {
    flag: Arc<AtomicBool>,
    armed: bool,
}

impl PoisonOnDrop {
    fn arm(flag: Arc<AtomicBool>) -> Self {
        Self { flag, armed: true }
    }

    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for PoisonOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::Release);
        }
    }
}

#[derive(Debug)]
enum GlobalBufferPlacement {
    Written { position: u64, len: u64 },
    TailPending(Bytes),
}

#[derive(Debug, Clone, Copy)]
struct ActiveGboStream {
    start: u64,
    len: u64,
}

/// Writes the structural page and metadata representation used by v2.1+.
///
/// This component does not choose a file version, field encoding strategy, or
/// footer identity. Exact version writers opt into this representation and own
/// the order in which its operations are invoked.
pub struct StructuralFileSink {
    writer: Box<dyn ObjectWriter>,
    position: Option<u64>,
    poisoned: Arc<AtomicBool>,
    column_metadata: Vec<pbfile::ColumnMetadata>,
    num_columns: u32,
    global_buffers: Vec<GlobalBufferPlacement>,
    active_gbo_stream: Option<ActiveGboStream>,
    page_spill: Option<PageSpillState>,
    in_memory_page_metadata_bytes: usize,
    page_buffer_tail: Option<PageBufferTail>,
    resource_metadata: Option<ResourceMetadata>,
}

impl StructuralFileSink {
    pub fn new(writer: Box<dyn ObjectWriter>) -> Self {
        Self {
            writer,
            position: None,
            poisoned: Arc::new(AtomicBool::new(false)),
            column_metadata: Vec::new(),
            num_columns: 0,
            global_buffers: Vec::new(),
            active_gbo_stream: None,
            page_spill: None,
            in_memory_page_metadata_bytes: 0,
            page_buffer_tail: None,
            resource_metadata: None,
        }
    }

    pub fn set_resources(
        &mut self,
        resources: Arc<dyn SpillResources>,
        scratch: Option<Arc<dyn SpillStore>>,
    ) {
        self.page_buffer_tail = None;
        self.resource_metadata = Some(ResourceMetadata {
            resources,
            leases: Vec::new(),
            spill: scratch.map(MetadataSpill::new),
        });
    }

    pub fn has_resources(&self) -> bool {
        self.resource_metadata.is_some()
    }

    fn reserve_global_buffer_entry(&mut self) -> Result<()> {
        if let Some(metadata) = &mut self.resource_metadata {
            // Placement, Vec capacity growth and both final offset tables.
            metadata.retain("global buffer metadata", 256)?;
        }
        Ok(())
    }

    pub fn check_no_active_gbo_stream(&self) -> Result<()> {
        if self.active_gbo_stream.is_some() {
            return Err(Error::invalid_input(
                "cannot perform writer operation while a streamed global buffer is still open"
                    .to_string(),
            ));
        }
        Ok(())
    }

    async fn align_to_64(&mut self) -> Result<u64> {
        const ZERO_PADDING: [u8; PAGE_BUFFER_ALIGNMENT] = [0; PAGE_BUFFER_ALIGNMENT];
        let position = self.current_position().await?;
        let padding = (PAGE_BUFFER_ALIGNMENT - position as usize % PAGE_BUFFER_ALIGNMENT)
            % PAGE_BUFFER_ALIGNMENT;
        if padding > 0 {
            self.write_raw(&ZERO_PADDING[..padding]).await?;
        }
        self.current_position().await
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    pub fn check_not_poisoned(&self) -> Result<()> {
        if self.is_poisoned() {
            return Err(Error::io(
                "StructuralFileSink cannot continue after an incomplete or failed write"
                    .to_string(),
            ));
        }
        Ok(())
    }

    fn arm_poison_guard(&self) -> Result<PoisonOnDrop> {
        self.check_not_poisoned()?;
        Ok(PoisonOnDrop::arm(self.poisoned.clone()))
    }

    async fn current_position(&mut self) -> Result<u64> {
        self.check_not_poisoned()?;
        match self.position {
            Some(pos) => Ok(pos),
            None => {
                let pos = self.writer.tell().await? as u64;
                self.position = Some(pos);
                Ok(pos)
            }
        }
    }

    pub(crate) fn with_page_buffer_tail(mut self, byte_budget: usize) -> Self {
        self.page_buffer_tail = Some(PageBufferTail::new(byte_budget));
        self
    }

    pub fn with_page_metadata_spill(&mut self, storage: Arc<Storage>, path: Path) {
        self.page_spill = Some(PageSpillState::Pending(storage, path));
    }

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
        self.check_not_poisoned()?;
        if self.has_resources()
            || self.page_spill.is_some()
            || self.in_memory_page_metadata_bytes < limit_bytes
        {
            return Ok(());
        }
        // Arm the poison guard before allocating or draining resident pages so
        // any error (e.g. DiskCapExceeded) or future cancellation fails closed.
        let guard = self.arm_poison_guard()?;
        let (writer, spill) = spill_store.new_spill().await?;
        let mut active = PageMetadataSpill::from_spill(writer, spill, self.num_columns as usize);
        for (column_index, column) in self.column_metadata.iter_mut().enumerate() {
            for page in std::mem::take(&mut column.pages) {
                active.append_page(column_index, &page).await?;
            }
        }
        active.flush().await?;
        self.in_memory_page_metadata_bytes = 0;
        self.page_spill = Some(PageSpillState::Active(active));
        guard.disarm();
        Ok(())
    }

    pub fn initialize_columns(&mut self, num_columns: u32) {
        self.num_columns = num_columns;
        self.column_metadata = vec![initial_column_metadata(); num_columns as usize];
        if let Some(spill) = self
            .resource_metadata
            .as_mut()
            .and_then(|m| m.spill.as_mut())
        {
            spill.initialize(num_columns as usize);
        }
    }

    pub fn initialize_with_external_metadata(
        &mut self,
        column_metadata: Vec<pbfile::ColumnMetadata>,
    ) {
        self.num_columns = column_metadata.len() as u32;
        self.column_metadata = column_metadata;
    }

    async fn write_aligned_buffer_to(
        writer: &mut (impl AsyncWrite + Unpin),
        buffer: &[u8],
    ) -> Result<u64> {
        writer.write_all(buffer).await?;
        let padding = pad_bytes::<PAGE_BUFFER_ALIGNMENT>(buffer.len());
        if padding > 0 {
            writer.write_all(&PAD_BUFFER[..padding]).await?;
        }
        Ok((buffer.len() + padding) as u64)
    }

    pub async fn write_aligned_buffer(&mut self, buffer: &[u8]) -> Result<()> {
        let pos = self.current_position().await?;
        let guard = self.arm_poison_guard()?;
        let written = Self::write_aligned_buffer_to(&mut self.writer, buffer).await?;
        self.position = Some(pos + written);
        guard.disarm();
        Ok(())
    }

    pub async fn write_raw(&mut self, buffer: &[u8]) -> Result<()> {
        let pos = self.current_position().await?;
        let guard = self.arm_poison_guard()?;
        self.writer.write_all(buffer).await?;
        self.position = Some(pos + buffer.len() as u64);
        guard.disarm();
        Ok(())
    }

    pub async fn write_footer(
        &mut self,
        column_metadata_start: u64,
        column_metadata_offsets_start: u64,
        global_buffer_offsets_start: u64,
        num_global_buffers: u32,
        major_version: u16,
        minor_version: u16,
    ) -> Result<()> {
        let mut footer = [0u8; 40];
        footer[0..8].copy_from_slice(&column_metadata_start.to_le_bytes());
        footer[8..16].copy_from_slice(&column_metadata_offsets_start.to_le_bytes());
        footer[16..24].copy_from_slice(&global_buffer_offsets_start.to_le_bytes());
        footer[24..28].copy_from_slice(&num_global_buffers.to_le_bytes());
        footer[28..32].copy_from_slice(&self.num_columns.to_le_bytes());
        footer[32..34].copy_from_slice(&major_version.to_le_bytes());
        footer[34..36].copy_from_slice(&minor_version.to_le_bytes());
        footer[36..40].copy_from_slice(crate::format::MAGIC);
        self.write_raw(&footer).await
    }

    pub async fn write_page(&mut self, encoded_page: EncodedPage) -> Result<()> {
        self.check_no_active_gbo_stream()?;
        let codec = match &encoded_page.description {
            PageEncoding::Planar(layout) => layout
                .values
                .as_ref()
                .and_then(|plane| plane.codec.as_ref()),
            _ => None,
        };
        let (initialization_buffer, repetition_index) = match codec {
            Some(Codec::Chunked(chunked)) => {
                // Chunked metadata comes first. Dense lists may put a repetition index
                // after the values and optional dictionary.
                let rep_index = chunked
                    .levels
                    .as_ref()
                    .filter(|levels| levels.repetition_index_depth != 0)
                    .map(|_| 2 + usize::from(chunked.dictionary.is_some()));
                (Some(0), rep_index)
            }
            Some(Codec::Zipped(zipped)) => (None, zipped.has_repetition_index().then_some(1)),
            _ => (None, None),
        };
        let buffers = encoded_page.data;
        let mut buffer_offsets = Vec::with_capacity(buffers.len());
        let mut buffer_sizes = Vec::with_capacity(buffers.len());
        for (buffer_index, buffer) in buffers.into_iter().enumerate() {
            buffer_sizes.push(buffer.len() as u64);
            if (Some(buffer_index) == initialization_buffer
                || Some(buffer_index) == repetition_index)
                && self
                    .page_buffer_tail
                    .as_mut()
                    .is_some_and(|tail| tail.defer(encoded_page.column_idx, &buffer))
            {
                buffer_offsets.push(DEFERRED_BUFFER_OFFSET);
            } else {
                let pos = self.current_position().await?;
                buffer_offsets.push(pos);
                self.write_aligned_buffer(&buffer).await?;
            }
        }
        let encoded_encoding = crate::writer::encode_page_encoding(&encoded_page.description)?;
        let page = pbfile::column_metadata::Page {
            buffer_offsets,
            buffer_sizes,
            encoding: Some(pbfile::Encoding {
                location: Some(pbfile::encoding::Location::Direct(pbfile::DirectEncoding {
                    encoding: encoded_encoding,
                })),
            }),
            length: encoded_page.num_rows,
            priority: encoded_page.row_number,
        };
        let column_index = encoded_page.column_idx as usize;
        if let Some(metadata) = &mut self.resource_metadata {
            if let Some(spill) = &mut metadata.spill {
                return spill
                    .append(
                        column_index,
                        &page,
                        &metadata.resources,
                        &mut metadata.leases,
                    )
                    .await;
            }
            metadata.retain("resident page metadata", resident_page_bytes(&page)?)?;
        }
        if matches!(&self.page_spill, Some(PageSpillState::Pending(..))) {
            let Some(PageSpillState::Pending(store, path)) = self.page_spill.take() else {
                unreachable!()
            };
            self.page_spill = Some(PageSpillState::Active(
                PageMetadataSpill::new(store, path, self.num_columns as usize).await?,
            ));
        }
        match &mut self.page_spill {
            Some(PageSpillState::Active(spill)) => spill.append_page(column_index, &page).await?,
            None => {
                self.in_memory_page_metadata_bytes = self
                    .in_memory_page_metadata_bytes
                    .saturating_add(page.encoded_len());
                self.column_metadata[column_index].pages.push(page);
            }
            Some(PageSpillState::Pending(..)) => unreachable!(),
        }
        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    pub async fn write_pages(
        &mut self,
        mut encoded_pages: impl Stream<Item = Result<EncodedPage>> + Unpin,
    ) -> Result<()> {
        self.check_no_active_gbo_stream()?;
        let guard = self.arm_poison_guard()?;
        // Encoding futures can already own work in the shared CPU pool.
        // Dropping them on the first error would detach that work. Stop writes
        // after failure but retain and drain every accepted encoder join.
        let mut first_error = None;
        while let Some(encoded_page) = encoded_pages.next().await {
            if first_error.is_some() {
                continue;
            }
            let result = match encoded_page {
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
        // Reaps any upload that has already failed so the error is attributed to
        // this batch. Local buffered writers skip per-batch flushes to avoid
        // issuing a blocking write(2) syscall on every small batch.
        if self.writer.needs_batch_flush() {
            self.writer.flush().await?;
        }
        guard.disarm();
        Ok(())
    }

    pub async fn write_column_buffer_at(
        &mut self,
        column_index: usize,
        position: u64,
        buffer: &[u8],
    ) -> Result<()> {
        self.check_no_active_gbo_stream()?;
        self.write_aligned_buffer(buffer).await?;
        let metadata = &mut self.column_metadata[column_index];
        metadata.buffer_offsets.push(position);
        metadata.buffer_sizes.push(buffer.len() as u64);
        Ok(())
    }

    pub fn set_column_encoding(&mut self, column_index: usize, encoding: pbfile::Encoding) {
        self.column_metadata[column_index].encoding = Some(encoding);
    }

    pub async fn add_global_buffer(&mut self, buffer: Bytes) -> Result<u32> {
        self.check_no_active_gbo_stream()?;
        self.reserve_global_buffer_entry()?;
        let position = self.align_to_64().await?;
        let len = buffer.len() as u64;
        self.write_aligned_buffer(&buffer).await?;
        self.global_buffers
            .push(GlobalBufferPlacement::Written { position, len });
        Ok(self.global_buffers.len() as u32)
    }

    pub fn add_tail_global_buffer(&mut self, buffer: Bytes) -> Result<u32> {
        self.check_not_poisoned()?;
        self.check_no_active_gbo_stream()?;
        self.reserve_global_buffer_entry()?;
        self.global_buffers
            .push(GlobalBufferPlacement::TailPending(buffer));
        Ok(self.global_buffers.len() as u32)
    }

    pub async fn begin_global_buffer_stream(&mut self) -> Result<u64> {
        self.check_not_poisoned()?;
        self.check_no_active_gbo_stream()?;
        self.reserve_global_buffer_entry()?;
        let start = self.align_to_64().await?;
        self.active_gbo_stream = Some(ActiveGboStream { start, len: 0 });
        Ok(start)
    }

    pub async fn write_global_buffer_chunk(&mut self, bytes: &[u8]) -> Result<()> {
        self.check_not_poisoned()?;
        if self.active_gbo_stream.is_none() {
            return Err(Error::invalid_input(
                "write_global_buffer_chunk called without an active global buffer stream"
                    .to_string(),
            ));
        }
        if bytes.is_empty() {
            return Ok(());
        }
        self.write_raw(bytes).await?;
        if let Some(stream) = &mut self.active_gbo_stream {
            stream.len = stream.len.checked_add(bytes.len() as u64).ok_or_else(|| {
                Error::invalid_input("streamed global buffer length overflows u64".to_string())
            })?;
        }
        Ok(())
    }

    pub async fn finish_global_buffer_stream(&mut self) -> Result<u32> {
        self.check_not_poisoned()?;
        let stream = self.active_gbo_stream.take().ok_or_else(|| {
            Error::invalid_input(
                "finish_global_buffer_stream called without an active global buffer stream"
                    .to_string(),
            )
        })?;
        self.align_to_64().await?;
        self.global_buffers.push(GlobalBufferPlacement::Written {
            position: stream.start,
            len: stream.len,
        });
        Ok(self.global_buffers.len() as u32)
    }

    pub(crate) fn pending_encoded_bytes(&self, position: u64) -> u64 {
        self.page_buffer_tail
            .as_ref()
            .map_or(0, |tail| tail.pending_bytes(position))
    }

    pub(crate) async fn flush_page_buffer_tail(&mut self) -> Result<()> {
        self.check_no_active_gbo_stream()?;
        let mut pos = self.current_position().await?;
        let guard = self.arm_poison_guard()?;
        if let Some(tail) = &mut self.page_buffer_tail {
            tail.flush(&mut self.writer, &mut pos).await?;
            self.position = Some(pos);
        }
        guard.disarm();
        Ok(())
    }

    pub(crate) fn disable_page_buffer_tail_deferral(&mut self) {
        if let Some(tail) = &mut self.page_buffer_tail {
            tail.disable_deferral();
        }
    }

    pub async fn write_global_buffers(
        &mut self,
        descriptor: pb::FileDescriptor,
    ) -> Result<Vec<(u64, u64)>> {
        self.check_not_poisoned()?;
        self.check_no_active_gbo_stream()?;
        let descriptor_bytes = descriptor.encode_to_vec();
        let descriptor_len = descriptor_bytes.len() as u64;
        let descriptor_position = self.align_to_64().await?;
        self.write_raw(&descriptor_bytes).await?;
        let entries = std::mem::take(&mut self.global_buffers);
        let mut offsets = Vec::with_capacity(1 + entries.len());
        offsets.push((descriptor_position, descriptor_len));
        for entry in entries {
            match entry {
                GlobalBufferPlacement::Written { position, len } => {
                    offsets.push((position, len));
                }
                GlobalBufferPlacement::TailPending(buffer) => {
                    let position = self.align_to_64().await?;
                    let len = buffer.len() as u64;
                    self.write_raw(&buffer).await?;
                    offsets.push((position, len));
                }
            }
        }
        Ok(offsets)
    }

    pub async fn write_column_metadatas(&mut self) -> Result<Vec<(u64, u64)>> {
        if self.has_resources() {
            return self.write_charged_column_metadatas().await;
        }
        const METADATA_FLUSH_THRESHOLD: usize = 256 * 1024;
        let guard = self.arm_poison_guard()?;
        let metadatas = std::mem::take(&mut self.column_metadata);
        let spill_state = self.page_spill.take();
        let (spill_chunks, spill_reader, _spill_guard, spill_io_parallelism) =
            if let Some(PageSpillState::Active(spill)) = spill_state {
                let (chunks, reader, spill_guard, io_parallelism) = spill.into_reader().await?;
                (chunks, Some(reader), spill_guard, io_parallelism)
            } else {
                (Vec::new(), None, None, 1)
            };

        let mut prefetcher = spill_reader
            .as_deref()
            .map(|reader| SpillChunkPrefetcher::new(reader, &spill_chunks, spill_io_parallelism));

        let mut metadata_positions = Vec::with_capacity(metadatas.len());
        let mut staged = Vec::with_capacity(METADATA_FLUSH_THRESHOLD.min(metadatas.len() * 256));
        for (column_index, mut metadata) in metadatas.into_iter().enumerate() {
            if let Some(prefetcher) = prefetcher.as_mut() {
                metadata.pages = prefetcher
                    .next_column_pages(spill_chunks[column_index].len())
                    .await?;
            }
            if let Some(tail) = &self.page_buffer_tail {
                tail.relocate(column_index as u32, &mut metadata.pages)?;
            }
            let position = self.current_position().await? + staged.len() as u64;
            let before = staged.len();
            metadata.encode(&mut staged).map_err(|error| {
                Error::internal(format!("failed to encode column metadata: {error}"))
            })?;
            let len = (staged.len() - before) as u64;
            metadata_positions.push((position, len));
            if staged.len() >= METADATA_FLUSH_THRESHOLD {
                self.write_raw(&staged).await?;
                staged.clear();
            }
        }
        if !staged.is_empty() {
            self.write_raw(&staged).await?;
        }
        self.page_buffer_tail = None;
        guard.disarm();
        Ok(metadata_positions)
    }

    async fn write_charged_column_metadatas(&mut self) -> Result<Vec<(u64, u64)>> {
        let guard = self.arm_poison_guard()?;
        let mut position = self.current_position().await?;
        let pages = match self
            .resource_metadata
            .as_mut()
            .and_then(|metadata| metadata.spill.as_mut())
        {
            Some(spill) => spill.seal().await?,
            None => None,
        };
        let columns = std::mem::take(&mut self.column_metadata);
        let mut offsets = Vec::with_capacity(columns.len());
        for (index, column) in columns.into_iter().enumerate() {
            let header = column.encode_to_vec();
            self.writer.write_all(&header).await?;
            let mut len = header.len() as u64;
            drop(header);
            if let Some(pages) = &pages {
                len += pages.copy_column(index, self.writer.as_mut()).await?;
            }
            offsets.push((position, len));
            position += len;
        }
        self.position = Some(position);
        guard.disarm();
        Ok(offsets)
    }

    pub async fn write_offset_table(&mut self, offsets: &[(u64, u64)]) -> Result<u64> {
        let start = self.current_position().await?;
        if offsets.is_empty() {
            return Ok(start);
        }
        let mut packed = Vec::with_capacity(offsets.len() * 16);
        for &(position, len) in offsets {
            packed.extend_from_slice(&position.to_le_bytes());
            packed.extend_from_slice(&len.to_le_bytes());
        }
        self.write_raw(&packed).await?;
        Ok(start)
    }

    pub async fn write_external_buffer(&mut self, bytes: &[u8]) -> Result<(u64, u64)> {
        self.check_no_active_gbo_stream()?;
        let start = self.align_to_64().await?;
        self.write_raw(bytes).await?;
        Ok((start, bytes.len() as u64))
    }

    pub async fn tell(&mut self) -> Result<u64> {
        self.current_position().await
    }

    pub fn num_columns(&self) -> u32 {
        self.num_columns
    }

    pub async fn shutdown(&mut self) -> Result<u64> {
        let guard = self.arm_poison_guard()?;
        let result = ObjectWriter::shutdown(self.writer.as_mut()).await?;
        guard.disarm();
        Ok(result.size as u64)
    }
}

fn field_has_non_nullable(field: &Field) -> bool {
    !field.nullable || field.children.iter().any(field_has_non_nullable)
}

fn default_max_page_bytes() -> u64 {
    static MAX_PAGE: OnceLock<u64> = OnceLock::new();
    *MAX_PAGE.get_or_init(read_env_max_page_bytes)
}

/// Runs field encoders and row accounting without selecting a file grammar.
///
/// The exact version writer constructs a [`BatchEncoder`] and supplies it when
/// a schema is initialized. This component only executes that decision.
pub struct EncodingPipeline {
    schema: Option<Schema>,
    expected_types: Option<ExpectedTypes>,
    field_encoders: Vec<Box<dyn FieldEncoder>>,
    field_has_non_nullable: Vec<bool>,
    field_id_to_column_indices: Vec<(FieldId, u32)>,
    rows_written: u64,
    field_rows_written: Vec<u64>,
    schema_metadata: HashMap<String, String>,
    options: FileWriterOptions,
    /// Set when a deferred batch was rejected after the encoders consumed it.
    unusable: bool,
}

impl EncodingPipeline {
    pub fn new(options: FileWriterOptions) -> Self {
        Self {
            schema: None,
            expected_types: None,
            field_encoders: Vec::new(),
            field_has_non_nullable: Vec::new(),
            field_id_to_column_indices: Vec::new(),
            rows_written: 0,
            field_rows_written: Vec::new(),
            schema_metadata: HashMap::new(),
            options,
            unusable: false,
        }
    }

    pub(crate) fn validate_options(&self) -> Result<()> {
        self.options.validate()
    }

    pub fn encoding_options(&self, schema: &Schema) -> EncodingOptions {
        let cache_bytes_per_column = if let Some(data_cache_bytes) = self.options.data_cache_bytes {
            let cache_owners = schema
                .fields
                .iter()
                .map(crate::reader::structural::physical_column_count)
                .sum::<usize>()
                .max(1);
            data_cache_bytes / cache_owners as u64
        } else {
            8 * 1024 * 1024
        };
        let max_page_bytes = self
            .options
            .max_page_bytes
            .unwrap_or_else(default_max_page_bytes);

        EncodingOptions {
            cache_bytes_per_column,
            max_page_bytes,
            keep_original_array: self.options.keep_original_array.unwrap_or(false),
            buffer_alignment: PAGE_BUFFER_ALIGNMENT as u64,
        }
    }

    pub fn initialize(
        &mut self,
        mut schema: Schema,
        encoder: BatchEncoder,
        sink: &mut StructuralFileSink,
    ) {
        sink.initialize_columns(encoder.num_columns());
        self.field_rows_written = vec![0; encoder.field_encoders.len()];
        self.field_encoders = encoder.field_encoders;
        self.field_has_non_nullable = schema.fields.iter().map(field_has_non_nullable).collect();
        self.field_id_to_column_indices = encoder.field_id_to_column_index;
        crate::blob_ref_summary::strip(&mut schema);
        self.schema_metadata
            .extend(std::mem::take(&mut schema.metadata));
        self.schema = Some(schema);
    }

    pub fn is_initialized(&self) -> bool {
        self.schema.is_some()
    }

    pub fn prepare_for_flush(&mut self) {
        for encoder in &mut self.field_encoders {
            encoder.prepare_for_flush();
        }
    }

    fn verify_field_nullability(array: &dyn Array, field: &Field) -> Result<()> {
        Self::verify_field_nullability_where_reachable(array, field, None)
    }

    /// `reachable` marks the slots a valid parent can actually see, or `None`
    /// at the top level where every slot is reachable.
    ///
    /// A null struct, fixed-size-list, variable-size-list, or map slot leaves
    /// its children undefined, and slicing a variable-size list or map leaves
    /// unreferenced entries in the backing child array. Arrow draws the line
    /// the same way -- `StructArray::try_new` rejects only nulls in a
    /// non-nullable child that the parent's null mask does not cover -- and a
    /// reader is free to hand back nulls under a null parent for a column this
    /// writer produced with values there. Judging unreachable children would
    /// make a column unwritable after slicing or a round trip.
    ///
    /// Nulls are read through `logical_nulls`, which is what Arrow validates
    /// against. A dictionary key pointing at a null value is a null the
    /// physical validity buffer does not carry, and masking physical validity
    /// alone would let one through into a file Arrow refuses on readback.
    fn verify_field_nullability_where_reachable(
        array: &dyn Array,
        field: &Field,
        reachable: Option<&BooleanBuffer>,
    ) -> Result<()> {
        let nulls = array.logical_nulls();
        let offending = match (nulls.as_ref(), reachable) {
            (None, _) => 0,
            (Some(nulls), None) => nulls.null_count(),
            (Some(nulls), Some(reachable)) => (&!nulls.inner() & reachable).count_set_bits(),
        };
        if !field.nullable && offending > 0 {
            return Err(Error::invalid_input(format!(
                "The field `{}` contained null values even though the field is marked non-null in the schema",
                field.name
            )));
        }
        if field.children.is_empty() {
            return Ok(());
        }
        if let Some(parent) = array.as_any().downcast_ref::<FixedSizeListArray>() {
            // Each list slot covers a fixed number of child slots, including
            // the undefined children under a null list or ancestor struct.
            let ancestor_nulls = reachable.map(|reachable| NullBuffer::new(reachable.clone()));
            let child_nulls = NullBuffer::union(nulls.as_ref(), ancestor_nulls.as_ref())
                .map(|nulls| nulls.expand(parent.value_length() as usize));
            return Self::verify_field_nullability_where_reachable(
                parent.values().as_ref(),
                &field.children[0],
                child_nulls.as_ref().map(NullBuffer::inner),
            );
        }
        if let Some(parent) = array.as_any().downcast_ref::<ListArray>() {
            return Self::verify_offset_list_nullability(
                parent.offsets(),
                parent.values().as_ref(),
                &field.children[0],
                nulls.as_ref(),
                reachable,
            );
        }
        if let Some(parent) = array.as_any().downcast_ref::<LargeListArray>() {
            return Self::verify_offset_list_nullability(
                parent.offsets(),
                parent.values().as_ref(),
                &field.children[0],
                nulls.as_ref(),
                reachable,
            );
        }
        if let Some(parent) = array.as_any().downcast_ref::<MapArray>() {
            return Self::verify_offset_list_nullability(
                parent.offsets(),
                parent.entries(),
                &field.children[0],
                nulls.as_ref(),
                reachable,
            );
        }
        let Some(parent) = array.as_any().downcast_ref::<StructArray>() else {
            for (child_field, child_array) in
                field.children.iter().zip(array.to_data().child_data())
            {
                Self::verify_field_nullability_where_reachable(
                    make_array(child_array.clone()).as_ref(),
                    child_field,
                    None,
                )?;
            }
            return Ok(());
        };
        let own = nulls
            .as_ref()
            .map(|nulls| nulls.inner().clone())
            .unwrap_or_else(|| BooleanBuffer::new_set(array.len()));
        let child_reachable = match reachable {
            Some(reachable) => &own & reachable,
            None => own,
        };
        // `StructArray::columns` are already cut to the parent's window, so
        // they line up with a mask built from the parent's slots.
        for (child_field, child_array) in field.children.iter().zip(parent.columns()) {
            Self::verify_field_nullability_where_reachable(
                child_array.as_ref(),
                child_field,
                Some(&child_reachable),
            )?;
        }
        Ok(())
    }

    fn verify_offset_list_nullability<O: OffsetSizeTrait>(
        offsets: &[O],
        values: &dyn Array,
        child_field: &Field,
        nulls: Option<&NullBuffer>,
        reachable: Option<&BooleanBuffer>,
    ) -> Result<()> {
        if offsets.len() <= 1 {
            return Ok(());
        }
        let start = offsets[0].as_usize();
        let end = offsets[offsets.len() - 1].as_usize();
        if start == end {
            return Ok(());
        }
        let trimmed = values.slice(start, end - start);
        if nulls.is_none_or(|n| n.null_count() == 0) && reachable.is_none() {
            return Self::verify_field_nullability_where_reachable(
                trimmed.as_ref(),
                child_field,
                None,
            );
        }
        let mut child_reachable = BooleanBufferBuilder::new(end - start);
        let mut any_reachable = false;
        for (i, window) in offsets.windows(2).enumerate() {
            let slot_len = window[1].as_usize() - window[0].as_usize();
            if slot_len > 0 {
                let slot_valid =
                    nulls.is_none_or(|n| n.is_valid(i)) && reachable.is_none_or(|r| r.value(i));
                any_reachable |= slot_valid;
                child_reachable.append_n(slot_len, slot_valid);
            }
        }
        if !any_reachable {
            return Ok(());
        }
        let child_reachable = child_reachable.finish();
        Self::verify_field_nullability_where_reachable(
            trimmed.as_ref(),
            child_field,
            Some(&child_reachable),
        )
    }

    /// Resolve each schema field's array from `batch` using the column indices
    /// cached by [`ExpectedTypes::check_and_resolve_batch`], avoiding O(C^2)
    /// linear name scans on wide batches.
    fn field_arrays_from_indices(
        schema: &Schema,
        batch: &RecordBatch,
        resolved_indices: &[Option<usize>],
    ) -> Result<Vec<(usize, ArrayRef)>> {
        schema
            .fields
            .iter()
            .zip(resolved_indices)
            .enumerate()
            .map(|(field_index, (field, batch_col_idx))| {
                let Some(batch_col_idx) = *batch_col_idx else {
                    return Err(Error::invalid_input_source(
                        format!(
                            "Cannot write batch.  The batch was missing the column `{}`",
                            field.name
                        )
                        .into(),
                    ));
                };
                Ok((field_index, batch.column(batch_col_idx).clone()))
            })
            .collect()
    }

    /// Verify each selected array against its field's nullability, on the same
    /// `(field_index, array)` pairs the encoder writes, so the check and the
    /// encoder never disagree about which array belongs to a field.
    fn verify_nullability(&self, field_arrays: &[(usize, ArrayRef)]) -> Result<()> {
        let fields = &self.schema.as_ref().unwrap().fields;
        for (field_index, array) in field_arrays {
            if self.field_has_non_nullable[*field_index] {
                Self::verify_field_nullability(array.as_ref(), &fields[*field_index])?;
            }
        }
        Ok(())
    }

    fn encode_columns(
        &mut self,
        fields: &[(usize, ArrayRef)],
        external_buffers: &mut OutOfLineBuffers,
    ) -> Result<Vec<Vec<EncodeTask>>> {
        let row_numbers = fields
            .iter()
            .map(|(field_index, _)| self.field_rows_written[*field_index])
            .collect::<Vec<_>>();
        fields
            .iter()
            .zip(row_numbers)
            .map(|((field_index, array), row_number)| {
                self.field_encoders[*field_index].maybe_encode(
                    array.clone(),
                    external_buffers,
                    RepDefBuilder::default(),
                    row_number,
                    array.len() as u64,
                )
            })
            .collect()
    }

    #[instrument(skip_all, level = "debug")]
    pub async fn write_batch(
        &mut self,
        batch: &RecordBatch,
        sink: &mut StructuralFileSink,
    ) -> Result<()> {
        match self.schedule_batch(batch, sink, false, false).await? {
            Some(encoded_pages) => sink.write_pages(encoded_pages).await,
            None => Ok(()),
        }
    }

    /// Whether a rejected batch left the encoders holding rows that were never counted.
    pub fn is_unusable(&self) -> bool {
        self.unusable
    }

    /// Start encoding `batch` and return its pending page encodes, in order.
    ///
    /// The pages are not written until the caller hands the tasks to
    /// [`StructuralFileSink::write_pages`], and the caller must do so in the
    /// order the batches were scheduled. Out-of-line buffers are positioned
    /// from the sink's current offset, so when earlier batches are still
    /// unwritten (`pages_pending`) a batch that needs one is rejected instead
    /// of being written at a stale offset.
    ///
    /// Page encodes may be lazy: some encoders return futures that start their
    /// work only when first polled. With `eager`, each encode is spawned now so it
    /// runs while earlier batches are written, which is what deferring writes
    /// needs; without it the encode starts when the pages are written.
    #[instrument(skip_all, level = "debug")]
    pub async fn schedule_batch(
        &mut self,
        batch: &RecordBatch,
        sink: &mut StructuralFileSink,
        pages_pending: bool,
        eager: bool,
    ) -> Result<Option<EncodedPages>> {
        self.schedule_batch_inner(batch, sink, pages_pending, eager, false)
            .await
    }

    pub(crate) async fn schedule_batch_flushing_tail(
        &mut self,
        batch: &RecordBatch,
        sink: &mut StructuralFileSink,
        pages_pending: bool,
        eager: bool,
        flush_tail_before_write: bool,
    ) -> Result<Option<EncodedPages>> {
        self.schedule_batch_inner(batch, sink, pages_pending, eager, flush_tail_before_write)
            .await
    }

    async fn schedule_batch_inner(
        &mut self,
        batch: &RecordBatch,
        sink: &mut StructuralFileSink,
        pages_pending: bool,
        eager: bool,
        flush_tail_before_write: bool,
    ) -> Result<Option<EncodedPages>> {
        sink.check_no_active_gbo_stream()?;
        debug!(
            "write_batch called with {} rows, {} columns, and {} bytes of data",
            batch.num_rows(),
            batch.num_columns(),
            batch.get_array_memory_size()
        );
        let schema = self
            .schema
            .as_ref()
            .expect("the pipeline is initialized before writing");
        let resolved_indices = self
            .expected_types
            .get_or_insert_with(|| ExpectedTypes::new(schema))
            .check_and_resolve_batch(batch)?;
        let num_rows = batch.num_rows() as u64;
        if num_rows == 0 {
            if sink.has_resources()
                && let Some(expected_types) = &mut self.expected_types
            {
                expected_types.clear_batch();
            }
            return Ok(None);
        }
        if num_rows > u32::MAX as u64 {
            return Err(Error::invalid_input_source(
                "cannot write Lance files with more than 2^32 rows".into(),
            ));
        }

        // Resolve each field's array using the indices cached for this batch
        // schema, then both check nullability and encode from the same arrays:
        // a batch may reorder or duplicate columns, so the check must see
        // exactly what the encoder writes.
        let field_arrays = Self::field_arrays_from_indices(schema, batch, resolved_indices)?;
        self.verify_nullability(&field_arrays)?;
        if sink.has_resources() {
            if let Some(expected_types) = &mut self.expected_types {
                expected_types.clear_batch();
            }
            self.prepare_for_flush();
        }

        if flush_tail_before_write {
            sink.flush_page_buffer_tail().await?;
            sink.disable_page_buffer_tail_deferral();
        }

        let mut external_buffers =
            OutOfLineBuffers::new(sink.tell().await?, PAGE_BUFFER_ALIGNMENT as u64);
        let encoding_tasks = self.encode_columns(&field_arrays, &mut external_buffers)?;
        let external_buffers = external_buffers.take_buffers();
        if pages_pending && !external_buffers.is_empty() {
            // The encoders already hold this batch's rows, which are not counted as written.
            self.unusable = true;
            return Err(Error::invalid_input(
                "a deferred batch needs out-of-line buffers while earlier batches are unwritten; \
                 write it with write_batch instead",
            ));
        }
        for external_buffer in external_buffers {
            sink.write_aligned_buffer(&external_buffer).await?;
        }
        let encoded_pages = if eager {
            let owner = cpu_work_owner();
            let tasks = encoding_tasks
                .into_iter()
                .flatten()
                .map(|task| {
                    let task = match &owner {
                        Some(owner) => with_cpu_work_owner(owner.clone(), task).boxed(),
                        None => task,
                    };
                    spawn_eagerly(task)
                })
                .collect::<FuturesOrdered<_>>();
            // Keep the reservation with queued output after encoding. The
            // invocation waits only for active work and can return before the
            // caller drains or drops the writer.
            let workspace = DEFERRED_BATCH_RESERVATION.try_with(Arc::clone).ok();
            tasks
                .inspect(move |_| {
                    let _workspace = &workspace;
                })
                .boxed()
        } else {
            encode_in_order(encoding_tasks)
        };

        if self.rows_written.checked_add(num_rows).is_none() {
            return Err(Error::invalid_input_source(format!(
                "cannot write batch with {} rows because {} rows have already been written and Lance files cannot contain more than 2^64 rows",
                num_rows, self.rows_written
            ).into()));
        }
        for field_rows in &mut self.field_rows_written {
            *field_rows += num_rows;
        }
        self.rows_written += num_rows;
        Ok(Some(encoded_pages))
    }

    pub async fn write_column(
        &mut self,
        column_index: usize,
        array: ArrayRef,
        sink: &mut StructuralFileSink,
    ) -> Result<()> {
        sink.check_no_active_gbo_stream()?;
        let schema = self.schema.as_ref().ok_or_else(|| {
            Error::invalid_input_source(
                "write_column requires the writer to be created with an explicit schema".into(),
            )
        })?;
        let field = schema.fields.get(column_index).ok_or_else(|| {
            Error::invalid_input_source(
                format!(
                    "write_column: field index {} is out of bounds (schema has {} fields)",
                    column_index,
                    schema.fields.len()
                )
                .into(),
            )
        })?;
        if array.len() as u64 > u32::MAX as u64 {
            return Err(Error::invalid_input_source(
                "cannot write Lance files with more than 2^32 rows".into(),
            ));
        }
        self.expected_types
            .get_or_insert_with(|| ExpectedTypes::new(schema))
            .check_column(column_index, &array)?;
        Self::verify_field_nullability(array.as_ref(), field)?;
        if array.is_empty() {
            return Ok(());
        }

        let fields = [(column_index, array)];
        let mut external_buffers =
            OutOfLineBuffers::new(sink.tell().await?, PAGE_BUFFER_ALIGNMENT as u64);
        let encoding_tasks = self.encode_columns(&fields, &mut external_buffers)?;
        for external_buffer in external_buffers.take_buffers() {
            sink.write_aligned_buffer(&external_buffer).await?;
        }
        for (field_index, array) in &fields {
            let new_total = self.field_rows_written[*field_index] + array.len() as u64;
            self.field_rows_written[*field_index] = new_total;
            self.rows_written = self.rows_written.max(new_total);
        }
        sink.write_pages(encode_in_order(encoding_tasks)).await
    }

    pub async fn flush(&mut self, sink: &mut StructuralFileSink) -> Result<()> {
        sink.check_no_active_gbo_stream()?;
        let mut external_buffers =
            OutOfLineBuffers::new(sink.tell().await?, PAGE_BUFFER_ALIGNMENT as u64);
        let encoding_tasks = self
            .field_encoders
            .iter_mut()
            .map(|writer| writer.flush(&mut external_buffers))
            .collect::<Result<Vec<_>>>()?;
        for external_buffer in external_buffers.take_buffers() {
            sink.write_aligned_buffer(&external_buffer).await?;
        }
        sink.write_pages(encode_in_order(encoding_tasks)).await
    }

    pub async fn finish_encoders(&mut self, sink: &mut StructuralFileSink) -> Result<()> {
        sink.check_no_active_gbo_stream()?;
        if self.field_encoders.is_empty() {
            return Ok(());
        }
        let mut column_index = 0;
        for mut writer in std::mem::take(&mut self.field_encoders) {
            let mut external_buffers =
                OutOfLineBuffers::new(sink.tell().await?, PAGE_BUFFER_ALIGNMENT as u64);
            let columns = writer.finish(&mut external_buffers).await?;
            for buffer in external_buffers.take_buffers() {
                sink.write_raw(&buffer).await?;
            }
            debug_assert_eq!(
                columns.len(),
                writer.num_columns() as usize,
                "Expected {} columns from column at index {} and got {}",
                writer.num_columns(),
                column_index,
                columns.len()
            );
            for column in columns {
                for page in column.final_pages {
                    sink.write_page(page).await?;
                }
                let mut buffer_position = sink.tell().await?;
                for buffer in column.column_buffers {
                    sink.write_column_buffer_at(column_index, buffer_position, &buffer)
                        .await?;
                    buffer_position += buffer.len() as u64;
                }
                let encoded_encoding = Any::from_msg(&column.encoding)?.encode_to_vec();
                sink.set_column_encoding(
                    column_index,
                    pbfile::Encoding {
                        location: Some(pbfile::encoding::Location::Direct(
                            pbfile::DirectEncoding {
                                encoding: encoded_encoding,
                            },
                        )),
                    },
                );
                column_index += 1;
            }
        }
        if column_index != sink.num_columns() as usize {
            panic!(
                "Column writers finished with {} columns but we expected {}",
                column_index,
                sink.num_columns()
            );
        }
        Ok(())
    }

    pub fn add_schema_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {
        let key = key.into();
        if !key.starts_with(crate::blob_ref_summary::PREFIX) {
            self.schema_metadata.insert(key, value.into());
        }
    }

    pub(crate) fn set_blob_ref_summary_index(&mut self, index: u32) {
        self.schema_metadata
            .insert(crate::blob_ref_summary::KEY.into(), index.to_string());
    }

    pub fn initialize_with_external_metadata(&mut self, mut schema: Schema, rows_written: u64) {
        crate::blob_ref_summary::strip(&mut schema);
        self.schema_metadata
            .extend(std::mem::take(&mut schema.metadata));
        self.schema = Some(schema);
        self.rows_written = rows_written;
    }

    pub fn make_file_descriptor(&mut self) -> Result<pb::FileDescriptor> {
        let schema = self.schema.as_mut().ok_or_else(|| {
            Error::invalid_input(
                "No schema provided on writer open and no data provided.  Schema is unknown and file cannot be created",
            )
        })?;
        schema.metadata = std::mem::take(&mut self.schema_metadata);
        schema
            .fields
            .iter_mut()
            .for_each(|field| field.unload_blobs_recursive());
        make_file_descriptor(schema, self.rows_written)
    }

    pub fn rows_written(&self) -> u64 {
        self.rows_written
    }

    pub fn field_id_to_column_indices(&self) -> &[(FieldId, u32)] {
        &self.field_id_to_column_indices
    }
}

fn make_file_descriptor(schema: &Schema, num_rows: u64) -> Result<pb::FileDescriptor> {
    let fields_with_meta = FieldsWithMeta::from(schema);
    Ok(pb::FileDescriptor {
        schema: Some(pb::Schema {
            fields: fields_with_meta.fields.0,
            metadata: fields_with_meta.metadata,
        }),
        length: num_rows,
    })
}

/// Structural file body produced before an exact version appends its footer.
pub struct EncodedBatchBody {
    pub data: BytesMut,
    pub column_metadata_start: u64,
    pub column_metadata_offsets_start: u64,
    pub global_buffer_offsets_start: u64,
    pub num_global_buffers: u32,
    pub num_columns: u32,
}

pub fn encode_batch_body(batch: &EncodedBatch, write_schema: bool) -> Result<EncodedBatchBody> {
    use bytes::BufMut;

    let mut data = BytesMut::with_capacity(batch.data.len() + 1024 * 1024);
    data.extend_from_slice(&batch.data);
    let global_buffers = if write_schema {
        let schema_start = data.len() as u64;
        let mut schema = Schema::try_from(batch.schema.as_ref())?;
        crate::blob_ref_summary::strip(&mut schema);
        let descriptor = make_file_descriptor(&schema, batch.num_rows)?;
        let descriptor_bytes = descriptor.encode_to_vec();
        let descriptor_len = descriptor_bytes.len() as u64;
        data.extend_from_slice(&descriptor_bytes);
        vec![(schema_start, descriptor_len)]
    } else {
        Vec::new()
    };
    let column_metadata_start = data.len() as u64;

    let mut column_metadata_positions = Vec::with_capacity(batch.page_table.len());
    for column in &batch.page_table {
        let position = data.len() as u64;
        let pages = column
            .page_infos
            .iter()
            .map(|page_info| {
                let encoded_encoding = crate::writer::encode_page_encoding(&page_info.encoding)?;
                let (buffer_offsets, buffer_sizes): (Vec<_>, Vec<_>) =
                    page_info.buffer_offsets_and_sizes.iter().copied().unzip();
                Ok(pbfile::column_metadata::Page {
                    buffer_offsets,
                    buffer_sizes,
                    encoding: Some(pbfile::Encoding {
                        location: Some(pbfile::encoding::Location::Direct(
                            pbfile::DirectEncoding {
                                encoding: encoded_encoding,
                            },
                        )),
                    }),
                    length: page_info.num_rows,
                    priority: page_info.priority,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let (buffer_offsets, buffer_sizes): (Vec<_>, Vec<_>) =
            column.buffer_offsets_and_sizes.iter().copied().unzip();
        let encoded_column_encoding = Any::from_msg(&column.encoding)?.encode_to_vec();
        let metadata = pbfile::ColumnMetadata {
            pages,
            buffer_offsets,
            buffer_sizes,
            encoding: Some(pbfile::Encoding {
                location: Some(pbfile::encoding::Location::Direct(pbfile::DirectEncoding {
                    encoding: encoded_column_encoding,
                })),
            }),
        };
        let metadata_bytes = metadata.encode_to_vec();
        column_metadata_positions.push((position, metadata_bytes.len() as u64));
        data.extend_from_slice(&metadata_bytes);
    }

    let column_metadata_offsets_start = data.len() as u64;
    for (position, len) in column_metadata_positions {
        data.put_u64_le(position);
        data.put_u64_le(len);
    }
    let global_buffer_offsets_start = data.len() as u64;
    let num_global_buffers = global_buffers.len() as u32;
    for (position, len) in global_buffers {
        data.put_u64_le(position);
        data.put_u64_le(len);
    }

    Ok(EncodedBatchBody {
        data,
        column_metadata_start,
        column_metadata_offsets_start,
        global_buffer_offsets_start,
        num_global_buffers,
        num_columns: batch.page_table.len() as u32,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, BooleanArray, StructArray};
    use arrow_buffer::NullBuffer;
    use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
    use lance_core::datatypes::Schema;
    use tokio::io::AsyncWriteExt;

    use super::{EncodingPipeline, FileWriterOptions, PageBufferTail};

    #[tokio::test]
    async fn flushed_page_buffers_are_no_longer_pending() {
        let store = lance_io::storage::Storage::memory();
        let path = lance_io::storage::Path::from("page-buffer-tail.lance");
        let mut writer = store.create(&path).await.unwrap();
        let mut tail = PageBufferTail::new(1024);
        writer.write_all(&[1]).await.unwrap();
        assert_eq!(tail.pending_bytes(1), 0);

        assert!(tail.defer(0, &[2; 65]));
        assert_eq!(tail.pending_bytes(1), 63 + 128);
        let mut position = writer.tell().await.unwrap() as u64;
        tail.flush(&mut writer, &mut position).await.unwrap();
        assert_eq!(position, 192);
        assert_eq!(writer.tell().await.unwrap() as u64, 192);
        assert_eq!(tail.pending_bytes(position), 0);

        writer.write_all(&[3]).await.unwrap();
        position += 1;
        assert_eq!(tail.pending_bytes(193), 0);
        tail.flush(&mut writer, &mut position).await.unwrap();
        assert_eq!(writer.tell().await.unwrap(), 193);
    }

    #[tokio::test]
    async fn page_encoder_failure_drains_remaining_work() {
        let store = lance_io::storage::Storage::memory();
        let writer = store
            .create(&lance_io::storage::Path::from("failure.lance"))
            .await
            .unwrap();
        let mut sink = super::StructuralFileSink::new(writer);
        crate::writer::writer_tests::assert_page_encoder_failure_drains(move |tasks| async move {
            sink.write_pages(tasks).await
        })
        .await;
    }

    /// `analysis: struct<changed: bool>` where the child is declared
    /// non-nullable, built with a nullable child so the array can carry the
    /// nulls a reader hands back.
    fn analysis(parent_valid: Vec<bool>, changed: Vec<Option<bool>>) -> (ArrayRef, Schema) {
        let child = Arc::new(BooleanArray::from(changed)) as ArrayRef;
        let array = Arc::new(StructArray::new(
            Fields::from(vec![ArrowField::new("changed", DataType::Boolean, true)]),
            vec![child],
            Some(NullBuffer::from(parent_valid)),
        )) as ArrayRef;
        let declared = ArrowSchema::new(vec![ArrowField::new(
            "analysis",
            DataType::Struct(Fields::from(vec![ArrowField::new(
                "changed",
                DataType::Boolean,
                false,
            )])),
            true,
        )]);
        (array, Schema::try_from(&declared).unwrap())
    }

    #[tokio::test]
    async fn sparse_columns_share_the_metadata_spill_budget() {
        let store = Arc::new(lance_io::storage::Storage::memory());
        let path = lance_io::storage::Path::from("columns.spill");
        let mut spill = super::PageMetadataSpill::new(store.clone(), path.clone(), 4096)
            .await
            .unwrap();
        let mut page = crate::format::pbfile::column_metadata::Page {
            buffer_sizes: vec![1024; 128],
            ..Default::default()
        };
        for column in [17, 4095] {
            spill.append_page(column, &page).await.unwrap();
        }
        assert_eq!(spill.position, 0);
        page.buffer_sizes
            .resize(super::DEFAULT_SPILL_BUFFER_LIMIT, 1);
        spill.append_page(17, &page).await.unwrap();
        assert!(spill.position > 0);
        spill.append_page(4095, &page).await.unwrap();
        spill.shutdown_writer().await.unwrap();
        let reader = store.open(&path).await.unwrap();
        for column in [17, 4095] {
            let mut pages = Vec::new();
            for &(start, len) in &spill.column_chunks[column] {
                let bytes = reader
                    .get_range_u64(start..start + len as u64)
                    .await
                    .unwrap();
                pages.extend(super::decode_spilled_chunk(&bytes).unwrap());
            }
            assert_eq!(pages.len(), 2);
            assert_eq!(pages[0].buffer_sizes, vec![1024; 128]);
            assert_eq!(pages[1], page);
        }
    }

    #[test]
    fn child_nulls_under_a_null_parent_are_writable() {
        // A null struct slot leaves its child undefined, and a reader returns
        // null there for a column this writer stored a value in. Rejecting it
        // would make the column unwritable after a round trip.
        let (array, schema) = analysis(
            vec![true, false, true, false],
            vec![Some(true), None, Some(false), None],
        );
        EncodingPipeline::verify_field_nullability(array.as_ref(), &schema.fields[0]).unwrap();
    }

    #[test]
    fn child_nulls_under_a_valid_parent_are_still_rejected() {
        let (array, schema) = analysis(
            vec![true, true, true, false],
            vec![Some(true), None, Some(false), None],
        );
        let error = EncodingPipeline::verify_field_nullability(array.as_ref(), &schema.fields[0])
            .expect_err("a null the parent does not mask violates the schema");
        assert!(
            error.to_string().contains("`changed`"),
            "should name the offending child: {error}"
        );
    }

    #[test]
    fn explicit_cache_budget_is_aggregate_across_nested_physical_columns() {
        let nested = DataType::Struct(Fields::from(vec![
            ArrowField::new("changed", DataType::Boolean, true),
            ArrowField::new("code", DataType::Int32, true),
        ]));
        let scores = DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            4,
        );
        let schema = Schema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("nested", nested, true),
            ArrowField::new("scores", scores, true),
        ]))
        .unwrap();
        let pipeline = EncodingPipeline::new(FileWriterOptions {
            data_cache_bytes: Some(3 * 1024 * 1024),
            ..Default::default()
        });

        let options = pipeline.encoding_options(&schema);

        assert_eq!(options.cache_bytes_per_column, 1024 * 1024);
    }

    /// A dictionary key can point at a null value, which the physical
    /// validity buffer does not record. Masking physical validity alone would
    /// admit that null and produce a file Arrow rejects on readback.
    #[test]
    fn a_logical_null_in_a_dictionary_child_is_rejected() {
        use arrow_array::{DictionaryArray, Int32Array};

        let values = Arc::new(Int32Array::from(vec![Some(10), None])) as ArrayRef;
        let keys = Int32Array::from(vec![Some(0), Some(1), None]);
        let child = Arc::new(DictionaryArray::new(keys, values)) as ArrayRef;
        let child_type = child.data_type().clone();
        // Row 2's key is physically null but the parent masks it; row 1 is a
        // logical null the parent does not mask.
        let array = Arc::new(StructArray::new(
            Fields::from(vec![ArrowField::new("code", child_type.clone(), true)]),
            vec![child],
            Some(NullBuffer::from(vec![true, true, false])),
        )) as ArrayRef;
        let declared = ArrowSchema::new(vec![ArrowField::new(
            "wrapper",
            DataType::Struct(Fields::from(vec![ArrowField::new(
                "code", child_type, false,
            )])),
            true,
        )]);
        let schema = Schema::try_from(&declared).unwrap();

        let error = EncodingPipeline::verify_field_nullability(array.as_ref(), &schema.fields[0])
            .expect_err("the visible logical null at row 1 must be rejected");
        assert!(error.to_string().contains("`code`"), "{error}");
    }

    #[test]
    fn a_sliced_parent_lines_up_with_its_children() {
        let (array, schema) = analysis(
            vec![true, false, true, true],
            vec![Some(true), None, Some(false), Some(true)],
        );
        // Dropping the first row leaves the null parent at slot 0.
        let sliced = array.slice(1, 3);
        EncodingPipeline::verify_field_nullability(sliced.as_ref(), &schema.fields[0]).unwrap();
    }
    #[rstest::rstest]
    #[case::list_mask(vec![true, false], None, true)]
    #[case::ancestor_mask(vec![true, true], Some(vec![true, false]), true)]
    #[case::visible_null(vec![true, true], None, false)]
    #[case::different_ancestor_slot(vec![true, true], Some(vec![false, true]), false)]
    fn fixed_size_list_child_nulls_follow_reachability(
        #[case] valid: Vec<bool>,
        #[case] reachable: Option<Vec<bool>>,
        #[case] accepted: bool,
    ) {
        let (entries, _) = analysis(
            vec![true, true, false, false],
            vec![Some(true), Some(false), None, None],
        );
        let lists = arrow_array::FixedSizeListArray::new(
            Arc::new(ArrowField::new("item", entries.data_type().clone(), true)),
            2,
            entries,
            Some(NullBuffer::from(valid)),
        );
        let declared = ArrowSchema::new(vec![ArrowField::new(
            "lists",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new(
                    "item",
                    DataType::Struct(
                        vec![ArrowField::new("changed", DataType::Boolean, false)].into(),
                    ),
                    false,
                )),
                2,
            ),
            true,
        )]);
        let schema = Schema::try_from(&declared).unwrap();
        let reachable = reachable.map(arrow_buffer::BooleanBuffer::from);
        let result = EncodingPipeline::verify_field_nullability_where_reachable(
            &lists,
            &schema.fields[0],
            reachable.as_ref(),
        );
        if accepted {
            result.unwrap();
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
            assert!(
                error
                    .to_string()
                    .contains("field `item` contained null values")
            );
        }
    }

    #[test]
    fn list_and_large_list_child_nulls_follow_slice_and_reachability() {
        use arrow_array::{Int32Array, LargeListArray, ListArray};
        use arrow_buffer::OffsetBuffer;

        let nullable_item = Arc::new(ArrowField::new("item", DataType::Int32, true));
        let non_null_item = Arc::new(ArrowField::new("item", DataType::Int32, false));

        // 1. Sliced ListArray: row 0 is [1, 2], row 1 (outside slice) is [None].
        let list = ListArray::new(
            nullable_item.clone(),
            OffsetBuffer::new(vec![0i32, 2, 3].into()),
            Arc::new(Int32Array::from(vec![Some(1), Some(2), None])),
            None,
        );
        let list_schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "xs",
            DataType::List(non_null_item.clone()),
            true,
        )]))
        .unwrap();
        EncodingPipeline::verify_field_nullability(&list.slice(0, 1), &list_schema.fields[0])
            .unwrap();
        // Empty slice of a list whose backing values contain nulls is valid.
        EncodingPipeline::verify_field_nullability(&list.slice(0, 0), &list_schema.fields[0])
            .unwrap();
        // Slicing onto the row containing None must still fail.
        let err =
            EncodingPipeline::verify_field_nullability(&list.slice(1, 1), &list_schema.fields[0])
                .unwrap_err();
        assert!(err.to_string().contains("`item`"), "{err}");

        // 2. NULL list slot masking underlying [None] element; valid slot is [1, 2].
        let list_with_null_slot = ListArray::new(
            nullable_item.clone(),
            OffsetBuffer::new(vec![0i32, 1, 3].into()),
            Arc::new(Int32Array::from(vec![None, Some(1), Some(2)])),
            Some(NullBuffer::from(vec![false, true])),
        );
        EncodingPipeline::verify_field_nullability(&list_with_null_slot, &list_schema.fields[0])
            .unwrap();
        // Visible null in the non-null slot must still be rejected.
        let list_with_visible_null = ListArray::new(
            nullable_item.clone(),
            OffsetBuffer::new(vec![0i32, 1, 3].into()),
            Arc::new(Int32Array::from(vec![None, Some(1), None])),
            Some(NullBuffer::from(vec![false, true])),
        );
        let err = EncodingPipeline::verify_field_nullability(
            &list_with_visible_null,
            &list_schema.fields[0],
        )
        .unwrap_err();
        assert!(err.to_string().contains("`item`"), "{err}");

        // 3. NULL parent struct masking a non-null list slot containing [None].
        let struct_with_list = StructArray::new(
            Fields::from(vec![ArrowField::new(
                "xs",
                DataType::List(nullable_item.clone()),
                true,
            )]),
            vec![Arc::new(ListArray::new(
                nullable_item.clone(),
                OffsetBuffer::new(vec![0i32, 1, 3].into()),
                Arc::new(Int32Array::from(vec![None, Some(1), Some(2)])),
                None,
            ))],
            Some(NullBuffer::from(vec![false, true])),
        );
        let struct_schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "s",
            DataType::Struct(Fields::from(vec![ArrowField::new(
                "xs",
                DataType::List(non_null_item.clone()),
                true,
            )])),
            true,
        )]))
        .unwrap();
        EncodingPipeline::verify_field_nullability(&struct_with_list, &struct_schema.fields[0])
            .unwrap();

        // 4. LargeListArray: sliced and NULL-masked cases.
        let large_list = LargeListArray::new(
            nullable_item,
            OffsetBuffer::new(vec![0i64, 1, 3, 4].into()),
            Arc::new(Int32Array::from(vec![None, Some(10), Some(20), None])),
            Some(NullBuffer::from(vec![false, true, true])),
        );
        let large_schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "xs",
            DataType::LargeList(non_null_item),
            true,
        )]))
        .unwrap();
        EncodingPipeline::verify_field_nullability(
            &large_list.slice(0, 2),
            &large_schema.fields[0],
        )
        .unwrap();
        let err = EncodingPipeline::verify_field_nullability(
            &large_list.slice(1, 2),
            &large_schema.fields[0],
        )
        .unwrap_err();
        assert!(err.to_string().contains("`item`"), "{err}");
    }

    #[test]
    fn map_and_nested_list_child_nulls_follow_slice_and_reachability() {
        use arrow_array::{Int32Array, ListArray, MapArray, StringArray};
        use arrow_buffer::OffsetBuffer;

        // 1. MapArray: row 0 is NULL map masking a null value; row 1 is {"a": 1};
        //    row 2 (outside slice) has a null value.
        let entry_fields_nullable = Fields::from(vec![
            ArrowField::new("key", DataType::Utf8, false),
            ArrowField::new("value", DataType::Int32, true),
        ]);
        let entries = StructArray::new(
            entry_fields_nullable.clone(),
            vec![
                Arc::new(StringArray::from(vec!["k0", "a", "k2"])) as ArrayRef,
                Arc::new(Int32Array::from(vec![None, Some(1), None])) as ArrayRef,
            ],
            None,
        );
        let map = MapArray::new(
            Arc::new(ArrowField::new(
                "entries",
                DataType::Struct(entry_fields_nullable),
                false,
            )),
            OffsetBuffer::new(vec![0i32, 1, 2, 3].into()),
            entries,
            Some(NullBuffer::from(vec![false, true, true])),
            false,
        );
        let map_schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "m",
            DataType::Map(
                Arc::new(ArrowField::new(
                    "entries",
                    DataType::Struct(Fields::from(vec![
                        ArrowField::new("key", DataType::Utf8, false),
                        ArrowField::new("value", DataType::Int32, false),
                    ])),
                    false,
                )),
                false,
            ),
            true,
        )]))
        .unwrap();
        EncodingPipeline::verify_field_nullability(&map.slice(0, 2), &map_schema.fields[0])
            .unwrap();
        let err =
            EncodingPipeline::verify_field_nullability(&map.slice(1, 2), &map_schema.fields[0])
                .unwrap_err();
        assert!(err.to_string().contains("`value`"), "{err}");

        // 2. Nested List<List<Int32 NOT NULL>> where outer row 0 is NULL masking an
        //    inner list [None], and outer row 1 is [[1, 2]].
        let inner_nullable = Arc::new(ArrowField::new("item", DataType::Int32, true));
        let inner = ListArray::new(
            inner_nullable.clone(),
            OffsetBuffer::new(vec![0i32, 1, 3].into()),
            Arc::new(Int32Array::from(vec![None, Some(1), Some(2)])),
            None,
        );
        let outer = ListArray::new(
            Arc::new(ArrowField::new(
                "item",
                DataType::List(inner_nullable),
                true,
            )),
            OffsetBuffer::new(vec![0i32, 1, 2].into()),
            Arc::new(inner),
            Some(NullBuffer::from(vec![false, true])),
        );
        let nested_schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "nested",
            DataType::List(Arc::new(ArrowField::new(
                "item",
                DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, false))),
                false,
            ))),
            true,
        )]))
        .unwrap();
        EncodingPipeline::verify_field_nullability(&outer, &nested_schema.fields[0]).unwrap();
    }

    #[tokio::test]
    async fn v2_2_writer_accepts_sliced_and_null_masked_non_null_lists_and_maps() {
        use arrow_array::{Array, Int32Array, ListArray, MapArray, RecordBatch, StringArray};
        use arrow_buffer::OffsetBuffer;
        use lance_io::storage::{Path, Storage};

        let storage = Storage::memory();
        let target_arrow = ArrowSchema::new(vec![
            ArrowField::new(
                "xs",
                DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, false))),
                true,
            ),
            ArrowField::new(
                "m",
                DataType::Map(
                    Arc::new(ArrowField::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            ArrowField::new("key", DataType::Utf8, false),
                            ArrowField::new("value", DataType::Int32, false),
                        ])),
                        false,
                    )),
                    false,
                ),
                true,
            ),
        ]);
        let lance_schema = Schema::try_from(&target_arrow).unwrap();

        let list = ListArray::new(
            Arc::new(ArrowField::new("item", DataType::Int32, true)),
            OffsetBuffer::new(vec![0i32, 1, 3, 4].into()),
            Arc::new(Int32Array::from(vec![None, Some(1), Some(2), None])),
            Some(NullBuffer::from(vec![false, true, true])),
        );
        let entry_fields = Fields::from(vec![
            ArrowField::new("key", DataType::Utf8, false),
            ArrowField::new("value", DataType::Int32, true),
        ]);
        let map = MapArray::new(
            Arc::new(ArrowField::new(
                "entries",
                DataType::Struct(entry_fields.clone()),
                false,
            )),
            OffsetBuffer::new(vec![0i32, 1, 2, 3].into()),
            StructArray::new(
                entry_fields,
                vec![
                    Arc::new(StringArray::from(vec!["k0", "k1", "k2"])) as ArrayRef,
                    Arc::new(Int32Array::from(vec![None, Some(42), None])) as ArrayRef,
                ],
                None,
            ),
            Some(NullBuffer::from(vec![false, true, true])),
            false,
        );
        let full_batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                ArrowField::new("xs", list.data_type().clone(), true),
                ArrowField::new("m", map.data_type().clone(), true),
            ])),
            vec![Arc::new(list) as ArrayRef, Arc::new(map) as ArrayRef],
        )
        .unwrap();

        // Slice to rows [0, 1]: row 0 has NULL list & NULL map masking underlying nulls;
        // row 1 has valid [1, 2] & {"k1": 42}; row 2 (containing visible nulls) is outside the slice.
        let valid_slice = full_batch.slice(0, 2);
        let obj_writer = storage
            .create(&Path::from("sliced_non_null_lists.lance"))
            .await
            .unwrap();
        let mut writer = crate::versions::v2_2::Writer::try_new(
            obj_writer,
            lance_schema,
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.write_batch(&valid_slice).await.unwrap();
        let summary = writer.finish().await.unwrap();
        assert_eq!(summary.num_rows, 2);
    }
}

/// Encoded pages in write order.
pub type EncodedPages = BoxStream<'static, Result<EncodedPage>>;

/// Encodes pages in write order. Finished pages waiting for an earlier page count
/// towards the window, so a large batch cannot hold all of its pages in memory.
fn encode_in_order(tasks: Vec<Vec<EncodeTask>>) -> EncodedPages {
    let window = get_num_compute_intensive_cpus().clamp(1, MAX_IN_FLIGHT_PAGES);
    stream::iter(tasks.into_iter().flatten())
        .buffered(window)
        .boxed()
}

/// Starts `task` on the runtime now and returns a task that waits for its result.
///
/// Dropping the returned task does not cancel the encode.
fn spawn_eagerly(task: EncodeTask) -> EncodeTask {
    let handle = lance_core::utils::tokio::spawn(task);
    async move {
        handle
            .await
            .unwrap_or_else(|err| Err(Error::internal(format!("page encode task failed: {err}"))))
    }
    .boxed()
}

/// The error returned by a writer that discarded accepted rows and so cannot be finished.
pub fn unusable_writer_error() -> Error {
    Error::invalid_input(
        "the file writer is unusable because a failed deferred write discarded accepted rows; \
         abandon this writer and write the file again",
    )
}

/// Runs every pending encode to completion and discards the results.
///
/// Called after a failed write so that no spawned encode outlives the call that
/// failed (matching the care `write_pages` takes for the batch it was writing).
/// Errors from the drained encodes are ignored; the caller returns the first error.
pub async fn drain_pending_encodes(
    pending: &mut VecDeque<impl Stream<Item = Result<EncodedPage>> + Unpin>,
) {
    while let Some(mut tasks) = pending.pop_front() {
        while tasks.next().await.is_some() {}
    }
}

#[cfg(test)]
mod eager_tests {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    use super::*;

    #[tokio::test]
    async fn encode_in_order_bounds_started_pages() {
        let started = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let release = Arc::new(tokio::sync::Notify::new());
        let tasks = (0..5)
            .map(|page| {
                let (started, release) = (started.clone(), release.clone());
                async move {
                    started.fetch_add(1, Ordering::SeqCst);
                    if page == 0 {
                        release.notified().await;
                    }
                    Err(Error::execution(page.to_string()))
                }
                .boxed()
            })
            .collect();
        let limit = std::num::NonZeroUsize::new(2).unwrap();
        let (mut pages, window) =
            lance_core::utils::tokio::with_compute_concurrency(limit, async {
                (
                    encode_in_order(vec![tasks]),
                    get_num_compute_intensive_cpus(),
                )
            })
            .await;
        assert!(futures::poll!(pages.next()).is_pending());
        assert!(futures::poll!(pages.next()).is_pending());
        assert_eq!(started.load(Ordering::SeqCst), window);
        release.notify_one();
        for page in 0..5 {
            let error = pages.next().await.unwrap().err().unwrap();
            assert!(error.to_string().contains(&page.to_string()));
        }
    }

    /// A lazy encode task starts only when polled; `spawn_eagerly` starts it at once.
    #[tokio::test]
    async fn test_spawn_eagerly_starts_before_the_task_is_awaited() {
        let started = Arc::new(AtomicBool::new(false));
        let flag = started.clone();
        let lazy: EncodeTask = async move {
            flag.store(true, Ordering::SeqCst);
            Err(Error::internal("not a real page"))
        }
        .boxed();

        let task = spawn_eagerly(lazy);
        for _ in 0..100 {
            if started.load(Ordering::SeqCst) {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(
            started.load(Ordering::SeqCst),
            "encode did not start eagerly"
        );
        assert!(task.await.is_err());
    }

    /// Draining runs every pending encode to completion, even failing ones.
    #[tokio::test]
    async fn test_drain_pending_encodes_runs_all_tasks() {
        let finished = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut pending = VecDeque::new();
        for batch in 0..3 {
            let mut tasks = FuturesOrdered::new();
            for i in 0..3 {
                let finished = finished.clone();
                let task: EncodeTask = async move {
                    tokio::task::yield_now().await;
                    finished.fetch_add(1, Ordering::SeqCst);
                    if batch == 0 && i == 0 {
                        Err(Error::internal("failing encode"))
                    } else {
                        Err(Error::internal("not a real page"))
                    }
                }
                .boxed();
                tasks.push_back(task);
            }
            pending.push_back(tasks);
        }
        drain_pending_encodes(&mut pending).await;
        assert!(pending.is_empty());
        assert_eq!(finished.load(Ordering::SeqCst), 9);
    }

    #[rstest::rstest]
    #[case::v2_2(crate::version::LanceFileVersion::V2_2)]
    #[case::v2_3(crate::version::LanceFileVersion::V2_3)]
    #[tokio::test]
    async fn test_structural_writer_with_prefixed_writer_preserves_offsets(
        #[case] version: crate::version::LanceFileVersion,
    ) {
        use arrow_array::{Int32Array, RecordBatch};
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use futures::TryStreamExt;
        use lance_core::cache::LanceCache;
        use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
        use lance_io::utils::CachedFileSize;

        use crate::reader::{FileReader, FileReaderOptions};
        use crate::writer::{FileWriter, FileWriterOptions};

        let store = Arc::new(Storage::memory());
        let path = Path::from("prefixed.lance");
        let mut raw_writer = store.create(&path).await.unwrap();
        // Write a 64-byte prefix before handing the writer to FileWriter.
        raw_writer.write_all(&[0xABu8; 64]).await.unwrap();
        assert_eq!(raw_writer.tell().await.unwrap(), 64);

        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let lance_schema = lance_core::datatypes::Schema::try_from(arrow_schema.as_ref()).unwrap();
        let mut writer: FileWriter = match version {
            crate::version::LanceFileVersion::V2_2 => crate::versions::v2_2::Writer::try_new(
                raw_writer,
                lance_schema,
                FileWriterOptions::default(),
            )
            .unwrap()
            .into(),
            crate::version::LanceFileVersion::V2_3 => crate::versions::v2_3::Writer::try_new(
                raw_writer,
                lance_schema,
                FileWriterOptions::default(),
            )
            .unwrap()
            .into(),
            other => std::panic!("unexpected version {other:?}"),
        };

        let expected: Vec<i32> = (0..128).collect();
        let batch = RecordBatch::try_new(
            arrow_schema,
            vec![Arc::new(Int32Array::from(expected.clone()))],
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();

        let scheduler =
            ScanScheduler::new(store, SchedulerConfig::max_bandwidth(&Storage::memory()));
        let file_scheduler = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<lance_encoding::decoder::DecoderPlugins>::default(),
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
        let read_vals: Vec<i32> = batches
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
        assert_eq!(read_vals, expected);
    }

    #[tokio::test]
    async fn test_v2_3_finish_failure_during_tail_flush_poisons_retry() {
        use std::pin::Pin;
        use std::task::{Context, Poll};

        use arrow_array::{Int32Array, RecordBatch};
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_derive::async_trait;
        use lance_io::object_writer::WriteResult;
        use lance_io::traits::Writer as ObjectWriterTrait;
        use tokio::io::AsyncWrite;

        use crate::writer::FileWriterOptions;

        struct FailOnceOnArmWriter {
            inner: Box<dyn ObjectWriterTrait>,
            fail_next_write: Arc<AtomicBool>,
        }

        impl AsyncWrite for FailOnceOnArmWriter {
            fn poll_write(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
                buf: &[u8],
            ) -> Poll<std::io::Result<usize>> {
                if self.fail_next_write.swap(false, Ordering::AcqRel) {
                    return Poll::Ready(Err(std::io::Error::other("injected tail write failure")));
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
        impl ObjectWriterTrait for FailOnceOnArmWriter {
            async fn tell(&mut self) -> Result<usize> {
                self.inner.tell().await
            }

            async fn shutdown(&mut self) -> Result<WriteResult> {
                ObjectWriterTrait::shutdown(self.inner.as_mut()).await
            }
        }

        let store = Arc::new(Storage::memory());
        let path = Path::from("tail_fail.lance");
        let inner = store.create(&path).await.unwrap();
        let fail_next_write = Arc::new(AtomicBool::new(false));
        let wrapped: Box<dyn ObjectWriterTrait> = Box::new(FailOnceOnArmWriter {
            inner,
            fail_next_write: fail_next_write.clone(),
        });

        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let lance_schema = lance_core::datatypes::Schema::try_from(arrow_schema.as_ref()).unwrap();
        let mut writer = crate::versions::v2_3::Writer::try_new(
            wrapped,
            lance_schema,
            FileWriterOptions::default(),
        )
        .unwrap();

        let batch = RecordBatch::try_new(
            arrow_schema,
            vec![Arc::new(Int32Array::from_iter_values(0..2048))],
        )
        .unwrap();
        writer.prepare_for_flush();
        writer.write_batch(&batch).await.unwrap();
        let pos_before_finish = writer.tell().await.unwrap();
        assert!(pos_before_finish > 0);
        assert!(
            writer.pending_encoded_bytes(pos_before_finish) > 0,
            "final-batch prepare_for_flush() must leave page-buffer tail pending until finish()"
        );

        // Fail once during finish()'s page-buffer tail flush.
        fail_next_write.store(true, Ordering::Release);
        let first_err = writer.finish().await.unwrap_err();
        assert!(
            first_err
                .to_string()
                .contains("injected tail write failure"),
            "unexpected first error: {first_err}"
        );

        // Retrying finish() must fail rather than producing a file with missing tail data.
        let second_err = writer.finish().await.unwrap_err();
        assert!(
            second_err.to_string().contains("cannot continue"),
            "unexpected second error: {second_err}"
        );
    }

    #[tokio::test]
    async fn test_cancelled_write_pages_and_failed_flush_poison_sink() {
        use std::pin::Pin;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::task::{Context, Poll};

        use lance_derive::async_trait;
        use lance_io::object_writer::WriteResult;
        use lance_io::storage::Path;
        use lance_io::storage::Storage;
        use lance_io::traits::Writer as ObjectWriterTrait;

        // 1) Dropping/cancelling `write_pages` while awaiting a pending encode task
        // must poison the sink so subsequent metadata writes / finish fail.
        let store = Arc::new(Storage::memory());
        let writer = store
            .create(&Path::from("cancel_pages.lance"))
            .await
            .unwrap();
        let mut sink = super::StructuralFileSink::new(writer);
        sink.initialize_columns(1);

        let mut tasks = FuturesOrdered::new();
        tasks.push_back(futures::future::pending::<Result<EncodedPage>>().boxed());
        {
            let mut fut = Box::pin(sink.write_pages(tasks));
            let waker = futures::task::noop_waker();
            let mut cx = Context::from_waker(&waker);
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
            // Drop `fut` mid-flight to simulate cancellation.
        }
        let err = sink.write_column_metadatas().await.unwrap_err();
        assert!(
            err.to_string().contains("cannot continue"),
            "cancelled write_pages must poison sink: {err}"
        );

        // 2) A flush error at the end of `write_pages` must also poison the sink.
        struct FailFlushWriter {
            inner: Box<dyn ObjectWriterTrait>,
            fail_flush: Arc<AtomicBool>,
        }

        impl AsyncWrite for FailFlushWriter {
            fn poll_write(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
                buf: &[u8],
            ) -> Poll<std::io::Result<usize>> {
                Pin::new(self.inner.as_mut()).poll_write(cx, buf)
            }

            fn poll_flush(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
            ) -> Poll<std::io::Result<()>> {
                if self.fail_flush.swap(false, Ordering::AcqRel) {
                    return Poll::Ready(Err(std::io::Error::other("injected batch flush failure")));
                }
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
        impl ObjectWriterTrait for FailFlushWriter {
            async fn tell(&mut self) -> Result<usize> {
                self.inner.tell().await
            }

            async fn shutdown(&mut self) -> Result<WriteResult> {
                ObjectWriterTrait::shutdown(self.inner.as_mut()).await
            }
        }

        let inner = store.create(&Path::from("flush_fail.lance")).await.unwrap();
        let fail_flush = Arc::new(AtomicBool::new(true));
        let mut sink =
            super::StructuralFileSink::new(Box::new(FailFlushWriter { inner, fail_flush }));
        sink.initialize_columns(1);
        let flush_err = sink.write_pages(stream::empty()).await.unwrap_err();
        assert!(
            flush_err
                .to_string()
                .contains("injected batch flush failure"),
            "unexpected error: {flush_err}"
        );
        let retry_err = sink.write_column_metadatas().await.unwrap_err();
        assert!(
            retry_err.to_string().contains("cannot continue"),
            "failed flush must poison sink: {retry_err}"
        );
    }

    #[tokio::test]
    async fn test_metadata_spill_failure_poisons_sink_against_retry() {
        use lance_encoding::buffer::LanceBuffer;
        use lance_io::storage::Path;
        use lance_io::storage::Storage;

        let store = Arc::new(Storage::memory());
        let file_path = Path::from("spill_fail.lance");
        let spill_path = Path::from("spill_sidecar.tmp");
        let writer = store.create(&file_path).await.unwrap();
        let mut sink = super::StructuralFileSink::new(writer);
        sink.initialize_columns(1);
        sink.with_page_metadata_spill(store.clone(), spill_path);

        let page = EncodedPage {
            data: vec![LanceBuffer::from(vec![1u8; 64])],
            description: PageEncoding::Structural(Box::default()),
            num_rows: 16,
            column_idx: 0,
            row_number: 0,
        };
        sink.write_page(page).await.unwrap();

        // Point active spill state at a missing sidecar path so `open()` fails
        // after `write_column_metadatas` takes `column_metadata` and `page_spill`.
        match sink.page_spill.as_mut() {
            Some(super::PageSpillState::Active(spill)) => match &mut spill.backing {
                super::PageSpillBacking::Path { path, .. } => {
                    *path = Path::from("missing_spill_sidecar.tmp");
                }
                super::PageSpillBacking::Spill(_) => {
                    std::panic!("expected Path spill backing");
                }
            },
            other => std::panic!("expected Active spill state, got {}", other.is_some()),
        }

        let first_err = sink.write_column_metadatas().await.unwrap_err();
        assert!(
            !first_err.to_string().contains("cannot continue"),
            "first error should come from missing spill sidecar, got: {first_err}"
        );
        let retry_err = sink.write_column_metadatas().await.unwrap_err();
        assert!(
            retry_err.to_string().contains("cannot continue"),
            "retry after spill metadata failure must be rejected, got: {retry_err}"
        );
    }

    #[tokio::test]
    async fn test_cancelled_write_pending_rejects_retry() {
        use std::pin::Pin;
        use std::task::{Context, Poll};

        use arrow_array::Int32Array;
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_derive::async_trait;
        use lance_io::object_writer::WriteResult;
        use lance_io::storage::Path;
        use lance_io::storage::Storage;
        use lance_io::traits::Writer as ObjectWriterTrait;

        struct PendingFlushWriter {
            inner: Box<dyn ObjectWriterTrait>,
            block_flush: bool,
        }

        impl AsyncWrite for PendingFlushWriter {
            fn poll_write(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
                buf: &[u8],
            ) -> Poll<std::io::Result<usize>> {
                Pin::new(self.inner.as_mut()).poll_write(cx, buf)
            }

            fn poll_flush(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
            ) -> Poll<std::io::Result<()>> {
                if self.block_flush {
                    return Poll::Pending;
                }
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
        impl ObjectWriterTrait for PendingFlushWriter {
            async fn tell(&mut self) -> Result<usize> {
                self.inner.tell().await
            }

            async fn shutdown(&mut self) -> Result<WriteResult> {
                ObjectWriterTrait::shutdown(self.inner.as_mut()).await
            }
        }

        let store = Arc::new(Storage::memory());
        let inner = store
            .create(&Path::from("cancel_write_pending.lance"))
            .await
            .unwrap();
        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let lance_schema = lance_core::datatypes::Schema::try_from(arrow_schema.as_ref()).unwrap();
        let mut writer = crate::versions::v2_3::Writer::try_new(
            Box::new(PendingFlushWriter {
                inner,
                block_flush: true,
            }),
            lance_schema,
            crate::writer::FileWriterOptions::default(),
        )
        .unwrap();

        let batch = RecordBatch::try_new(
            arrow_schema,
            vec![Arc::new(Int32Array::from_iter_values(0..1024))],
        )
        .unwrap();
        writer.prepare_for_flush();
        writer.write_batch_deferred(&batch, 1).await.unwrap();

        {
            let mut fut = Box::pin(writer.write_pending());
            let waker = futures::task::noop_waker();
            let mut cx = Context::from_waker(&waker);
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
            // Drop `fut` mid-flight after popping the sole pending batch.
        }

        // Retrying `write_pending()` must fail rather than returning Ok(()).
        assert!(writer.write_pending().await.is_err());
    }

    #[tokio::test]
    async fn test_spill_chunk_prefetcher_order_bounds_and_errors() {
        use std::ops::Range;
        use std::sync::atomic::AtomicUsize;

        use bytes::Bytes;
        use futures::future::BoxFuture;
        use lance_core::deepsize::{Context as DeepSizeContext, DeepSizeOf};
        use lance_io::storage::{Error as StorageError, Path, Result as StorageResult};
        use lance_io::traits::Reader;

        #[derive(Debug)]
        struct FakeSpillReader {
            data: Bytes,
            in_flight: Arc<AtomicUsize>,
            max_in_flight: Arc<AtomicUsize>,
            fail_offset: Option<u64>,
            delay: std::time::Duration,
        }

        impl DeepSizeOf for FakeSpillReader {
            fn deep_size_of_children(&self, _ctx: &mut DeepSizeContext) -> usize {
                0
            }
        }

        impl Reader for FakeSpillReader {
            fn path(&self) -> &Path {
                unreachable!()
            }

            fn block_size(&self) -> usize {
                1024
            }

            fn io_parallelism(&self) -> usize {
                8
            }

            fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
                let len = self.data.len();
                async move { Ok(len) }.boxed()
            }

            fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
                self.get_range_u64(range.start as u64..range.end as u64)
            }

            fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, StorageResult<Bytes>> {
                let data = self.data.clone();
                let in_flight = self.in_flight.clone();
                let max_in_flight = self.max_in_flight.clone();
                let fail_offset = self.fail_offset;
                let delay = self.delay;
                async move {
                    let cur = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
                    max_in_flight.fetch_max(cur, Ordering::AcqRel);
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    in_flight.fetch_sub(1, Ordering::AcqRel);
                    if fail_offset == Some(range.start) {
                        return Err(StorageError::Generic {
                            store: "fake",
                            source: Box::new(std::io::Error::other("injected chunk read error")),
                        });
                    }
                    Ok(data.slice(range.start as usize..range.end as usize))
                }
                .boxed()
            }

            fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
                unreachable!()
            }
        }

        fn assert_send<F: std::future::Future + Send>(_f: &F) {}

        // Build 3 columns with empty column in the middle and interleaved chunks.
        let mut raw = Vec::new();
        let mut chunks: Vec<Vec<(u64, usize)>> = vec![Vec::new(); 4];
        let encode_page = |buf: &mut Vec<u8>, row_offset: u64| {
            let page = pbfile::column_metadata::Page {
                buffer_offsets: vec![row_offset],
                buffer_sizes: vec![16],
                length: 1,
                encoding: None,
                priority: row_offset,
            };
            page.encode_length_delimited(buf).unwrap();
        };

        let mut push_chunk = |col: usize, priorities: &[u64]| {
            let start = raw.len() as u64;
            for &p in priorities {
                encode_page(&mut raw, p);
            }
            let len = raw.len() - start as usize;
            chunks[col].push((start, len));
        };

        // col 0: 3 chunks, col 1: empty, col 2: 2 chunks, col 3: 1 chunk
        push_chunk(0, &[1, 2]);
        push_chunk(2, &[10]);
        push_chunk(0, &[3]);
        push_chunk(3, &[100, 101]);
        push_chunk(2, &[11, 12]);
        push_chunk(0, &[4, 5]);
        let data = Bytes::from(raw);

        // 1) Normal bounded concurrency across columns + exact ordering + Send check.
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let reader = FakeSpillReader {
            data: data.clone(),
            in_flight: in_flight.clone(),
            max_in_flight: max_in_flight.clone(),
            fail_offset: None,
            delay: std::time::Duration::from_millis(5),
        };
        let mut prefetcher = super::SpillChunkPrefetcher::with_limits(&reader, &chunks, 4, 1024);
        {
            let fut = prefetcher.next_column_pages(chunks[0].len());
            assert_send(&fut);
            let col0 = fut.await.unwrap();
            assert_eq!(
                col0.iter().map(|p| p.priority).collect::<Vec<_>>(),
                vec![1, 2, 3, 4, 5]
            );
        }
        assert!(
            prefetcher
                .next_column_pages(chunks[1].len())
                .await
                .unwrap()
                .is_empty()
        );
        let col2 = prefetcher.next_column_pages(chunks[2].len()).await.unwrap();
        assert_eq!(
            col2.iter().map(|p| p.priority).collect::<Vec<_>>(),
            vec![10, 11, 12]
        );
        let col3 = prefetcher.next_column_pages(chunks[3].len()).await.unwrap();
        assert_eq!(
            col3.iter().map(|p| p.priority).collect::<Vec<_>>(),
            vec![100, 101]
        );
        assert!(
            max_in_flight.load(Ordering::Acquire) >= 2
                && max_in_flight.load(Ordering::Acquire) <= 4,
            "expected bounded concurrent prefetch, got max_in_flight={}",
            max_in_flight.load(Ordering::Acquire)
        );

        // 2) Byte budget = 1 throttles concurrency to 1 while still admitting oversized chunks.
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let reader = FakeSpillReader {
            data: data.clone(),
            in_flight: Arc::new(AtomicUsize::new(0)),
            max_in_flight: max_in_flight.clone(),
            fail_offset: None,
            delay: std::time::Duration::from_millis(2),
        };
        let mut prefetcher = super::SpillChunkPrefetcher::with_limits(&reader, &chunks, 8, 1);
        let col0 = prefetcher.next_column_pages(chunks[0].len()).await.unwrap();
        assert_eq!(col0.len(), 5);
        assert_eq!(max_in_flight.load(Ordering::Acquire), 1);

        // 3) Chunk read error propagates and fails cleanly.
        let fail_offset = chunks[2][0].0;
        let reader = FakeSpillReader {
            data: data.clone(),
            in_flight: Arc::new(AtomicUsize::new(0)),
            max_in_flight: Arc::new(AtomicUsize::new(0)),
            fail_offset: Some(fail_offset),
            delay: std::time::Duration::from_millis(1),
        };
        let mut prefetcher = super::SpillChunkPrefetcher::with_limits(&reader, &chunks, 4, 1024);
        assert!(prefetcher.next_column_pages(chunks[0].len()).await.is_ok());
        assert!(prefetcher.next_column_pages(chunks[1].len()).await.is_ok());
        let err = prefetcher
            .next_column_pages(chunks[2].len())
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("injected chunk read error"),
            "unexpected: {err}"
        );

        // 4) Truncated/short chunk read must be rejected explicitly rather than silently decoded.
        #[derive(Debug)]
        struct ShortReadSpillReader {
            data: Bytes,
        }

        impl DeepSizeOf for ShortReadSpillReader {
            fn deep_size_of_children(&self, _ctx: &mut DeepSizeContext) -> usize {
                0
            }
        }

        impl Reader for ShortReadSpillReader {
            fn path(&self) -> &Path {
                unreachable!()
            }

            fn block_size(&self) -> usize {
                1024
            }

            fn io_parallelism(&self) -> usize {
                4
            }

            fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
                let len = self.data.len();
                async move { Ok(len) }.boxed()
            }

            fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
                self.get_range_u64(range.start as u64..range.end as u64)
            }

            fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, StorageResult<Bytes>> {
                let data = self.data.clone();
                async move {
                    let start = range.start as usize;
                    let end = (range.end as usize).saturating_sub(1).max(start);
                    Ok(data.slice(start..end))
                }
                .boxed()
            }

            fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
                let data = self.data.clone();
                async move { Ok(data) }.boxed()
            }
        }

        let short_reader = ShortReadSpillReader { data };
        let mut prefetcher =
            super::SpillChunkPrefetcher::with_limits(&short_reader, &chunks, 4, 1024);
        let err = prefetcher
            .next_column_pages(chunks[0].len())
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("short read from page metadata spill"),
            "expected short-read error, got: {err}"
        );
    }

    #[tokio::test]
    async fn test_spill_page_metadata_if_needed_lazy_disk_cap_cancellation_and_resources_noop() {
        use std::pin::Pin;
        use std::task::{Context, Poll};

        use lance_derive::async_trait;
        use lance_encoding::buffer::LanceBuffer;
        use lance_io::object_writer::WriteResult;
        use lance_io::spill::{
            LocalSpillStore, PreparedSpillIo, Spill, SpillResources, SpillStore,
        };
        use lance_io::storage::{Path, Storage};
        use lance_io::traits::{Reader as ObjectReader, Writer as ObjectWriterTrait};

        fn make_page(priority: u64) -> pbfile::column_metadata::Page {
            pbfile::column_metadata::Page {
                buffer_offsets: vec![priority * 64],
                buffer_sizes: vec![64],
                length: 100,
                encoding: None,
                priority,
            }
        }

        fn make_encoded_page(
            column_idx: u32,
            row_number: u64,
            num_rows: u64,
            fill: u8,
        ) -> EncodedPage {
            EncodedPage {
                data: vec![LanceBuffer::from(vec![fill; 64])],
                description: PageEncoding::Structural(Box::default()),
                num_rows,
                column_idx,
                row_number,
            }
        }

        async fn decode_column_metadatas(
            storage: &Storage,
            path: &Path,
            positions: &[(u64, u64)],
        ) -> (bytes::Bytes, Vec<pbfile::ColumnMetadata>) {
            let reader = storage.open(path).await.unwrap();
            let raw = reader.get_all().await.unwrap();
            let mut decoded = Vec::with_capacity(positions.len());
            for &(pos, len) in positions {
                let start = pos as usize;
                let end = start + len as usize;
                let meta = pbfile::ColumnMetadata::decode(&raw[start..end]).unwrap();
                decoded.push(meta);
            }
            (raw, decoded)
        }

        // 1) Lazy threshold & pre-/post-activation write_page rollover parity:
        //    below limit creates 0 spill files; above limit spills pre-activation
        //    pages to SpillStore, appends post-activation write_page() calls to
        //    the same spill file, writes exact decoded ColumnMetadata parity
        //    against an unspilled control sink, and reclaims spill on completion.
        let spill_store = LocalSpillStore::new().unwrap();
        let metrics = spill_store.metrics();
        let storage = Storage::memory();
        let spilled_path = Path::from("structural_spill_meta.lance");
        let ref_path = Path::from("structural_ref_meta.lance");
        let mut sink = super::StructuralFileSink::new(storage.create(&spilled_path).await.unwrap());
        let mut ref_sink = super::StructuralFileSink::new(storage.create(&ref_path).await.unwrap());
        sink.initialize_columns(2);
        ref_sink.initialize_columns(2);

        // Pre-activation page writes through the real `write_page` path.
        for i in 0..8u64 {
            let fill = (i + 1) as u8;
            sink.write_page(make_encoded_page(0, i * 100, 100, fill))
                .await
                .unwrap();
            ref_sink
                .write_page(make_encoded_page(0, i * 100, 100, fill))
                .await
                .unwrap();
        }
        for i in 0..4u64 {
            let fill = (i + 40) as u8;
            sink.write_page(make_encoded_page(1, i * 50, 50, fill))
                .await
                .unwrap();
            ref_sink
                .write_page(make_encoded_page(1, i * 50, 50, fill))
                .await
                .unwrap();
        }

        // High limit -> no spill created.
        sink.spill_page_metadata_if_needed_with_limit(&spill_store, 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(metrics.snapshot().files_created, 0);

        // Low limit -> activates spill and drains pre-activation pages.
        sink.spill_page_metadata_if_needed_with_limit(&spill_store, 128)
            .await
            .unwrap();
        assert_eq!(metrics.snapshot().files_created, 1);
        assert_eq!(metrics.snapshot().live_files, 1);
        assert!(sink.column_metadata[0].pages.is_empty());
        assert!(sink.column_metadata[1].pages.is_empty());
        assert_eq!(sink.in_memory_page_metadata_bytes, 0);

        // Post-activation page writes through real `write_page` (must append into active spill).
        for i in 8..11u64 {
            let fill = (i + 1) as u8;
            sink.write_page(make_encoded_page(0, i * 100, 75, fill))
                .await
                .unwrap();
            ref_sink
                .write_page(make_encoded_page(0, i * 100, 75, fill))
                .await
                .unwrap();
        }
        for i in 4..6u64 {
            let fill = (i + 40) as u8;
            sink.write_page(make_encoded_page(1, i * 50, 25, fill))
                .await
                .unwrap();
            ref_sink
                .write_page(make_encoded_page(1, i * 50, 25, fill))
                .await
                .unwrap();
        }
        sink.spill_page_metadata_if_needed_with_limit(&spill_store, 128)
            .await
            .unwrap();
        assert_eq!(
            metrics.snapshot().files_created,
            1,
            "post-activation pages must reuse the active spill file"
        );

        let positions = sink.write_column_metadatas().await.unwrap();
        sink.shutdown().await.unwrap();
        let ref_positions = ref_sink.write_column_metadatas().await.unwrap();
        ref_sink.shutdown().await.unwrap();

        assert_eq!(positions, ref_positions);
        let (spilled_raw, spilled_metas) =
            decode_column_metadatas(&storage, &spilled_path, &positions).await;
        let (ref_raw, ref_metas) =
            decode_column_metadatas(&storage, &ref_path, &ref_positions).await;
        assert_eq!(
            spilled_metas, ref_metas,
            "spilled pre+post-activation column metadata must match unspilled reference bit-for-bit"
        );
        assert_eq!(spilled_metas[0].pages.len(), 11);
        assert_eq!(spilled_metas[1].pages.len(), 6);
        assert_eq!(spilled_metas[0].pages[10].priority, 1000);
        assert_eq!(spilled_metas[0].pages[10].length, 75);
        assert_eq!(spilled_metas[1].pages[5].priority, 250);
        assert_eq!(spilled_metas[1].pages[5].length, 25);
        // Verify page data buffers written both before and after activation.
        for (col_idx, meta) in spilled_metas.iter().enumerate() {
            for (page_idx, page) in meta.pages.iter().enumerate() {
                let expected_fill = if col_idx == 0 {
                    (page_idx + 1) as u8
                } else {
                    (page_idx + 40) as u8
                };
                let off = page.buffer_offsets[0] as usize;
                let sz = page.buffer_sizes[0] as usize;
                assert_eq!(&spilled_raw[off..off + sz], &vec![expected_fill; 64][..]);
                assert_eq!(&ref_raw[off..off + sz], &vec![expected_fill; 64][..]);
            }
        }
        let usage = metrics.snapshot();
        assert_eq!(usage.live_files, 0, "spill must be reclaimed: {usage:?}");
        assert_eq!(
            usage.charged_bytes, 0,
            "charged bytes must drop to 0: {usage:?}"
        );
        assert!(usage.bytes_written > 0 && usage.bytes_read > 0);

        // 2) DiskCapExceeded poisons the sink and cleans up live_files/charged_bytes.
        let capped_store = LocalSpillStore::with_cap(0).unwrap();
        let capped_metrics = capped_store.metrics();
        let writer = storage
            .create(&Path::from("structural_spill_cap.lance"))
            .await
            .unwrap();
        let mut sink = super::StructuralFileSink::new(writer);
        sink.initialize_columns(1);
        sink.column_metadata[0].pages.push(make_page(1));
        sink.in_memory_page_metadata_bytes = 512;
        let err = sink
            .spill_page_metadata_if_needed_with_limit(&capped_store, 128)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::DiskCapExceeded { cap_bytes: 0, .. }),
            "expected DiskCapExceeded, got: {err:?}"
        );
        let retry_err = sink.write_column_metadatas().await.unwrap_err();
        assert!(
            retry_err.to_string().contains("cannot continue"),
            "sink must be poisoned after DiskCapExceeded: {retry_err}"
        );
        let capped_usage = capped_metrics.snapshot();
        assert_eq!(capped_usage.live_files, 0);
        assert_eq!(capped_usage.charged_bytes, 0);

        // 3) Cancellation mid-spill poisons the sink.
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

        let writer = storage
            .create(&Path::from("structural_spill_cancel.lance"))
            .await
            .unwrap();
        let mut sink = super::StructuralFileSink::new(writer);
        sink.initialize_columns(1);
        sink.column_metadata[0].pages.push(make_page(7));
        sink.in_memory_page_metadata_bytes = 512;
        {
            let mut fut =
                Box::pin(sink.spill_page_metadata_if_needed_with_limit(&PendingSpillStore, 128));
            let waker = futures::task::noop_waker();
            let mut cx = Context::from_waker(&waker);
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
            // Drop future mid-flight to simulate cancellation after column_metadata was drained.
        }
        let err = sink.write_column_metadatas().await.unwrap_err();
        assert!(
            err.to_string().contains("cannot continue"),
            "cancelled spill_page_metadata_if_needed must poison sink: {err}"
        );

        // 4) Resource-managed sinks (`has_resources() == true`) treat spill_page_metadata_if_needed as no-op.
        #[derive(Debug)]
        struct NoopResources;
        struct NoopPrepared;
        impl PreparedSpillIo for NoopPrepared {
            fn start(self: Box<Self>) -> Result<Box<dyn Send + Sync>> {
                Ok(Box::new(()))
            }
        }
        impl SpillResources for NoopResources {
            fn check_open(&self, _stage: &str) -> Result<()> {
                Ok(())
            }
            fn reserve(&self, _stage: &str, _bytes: usize) -> Result<Box<dyn Send + Sync>> {
                Ok(Box::new(()))
            }
            fn prepare_io(&self, _stage: &'static str) -> Result<Box<dyn PreparedSpillIo>> {
                Ok(Box::new(NoopPrepared))
            }
        }

        let writer = storage
            .create(&Path::from("structural_resources_noop.lance"))
            .await
            .unwrap();
        let mut sink = super::StructuralFileSink::new(writer);
        sink.set_resources(Arc::new(NoopResources), None);
        sink.initialize_columns(1);
        sink.column_metadata[0].pages.push(make_page(42));
        sink.in_memory_page_metadata_bytes = 512;
        let noop_store = LocalSpillStore::new().unwrap();
        let noop_metrics = noop_store.metrics();
        sink.spill_page_metadata_if_needed_with_limit(&noop_store, 1)
            .await
            .unwrap();
        assert_eq!(noop_metrics.snapshot().files_created, 0);
        assert_eq!(sink.column_metadata[0].pages.len(), 1);
    }
}
