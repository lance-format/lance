// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::io::Read;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::DataType;
use bytes::Bytes;
use futures::StreamExt;
use futures::future::{BoxFuture, ready};
use lance_core::cache::LanceCache;
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_encoding::EncodingsIo;
use lance_encoding::buffer::LanceBuffer;
use lance_encoding::compression::{DecompressionStrategy, DefaultDecompressionStrategy};
use lance_encoding::data::DataBlock;
use lance_encoding::decoder::{DecoderPlugins, FilterExpression, PageEncoding, PageInfo};
use lance_encoding::encodings::logical::primitive::MiniBlockBuffers;
use lance_encoding::encodings::physical::block::{
    CompressionConfig, CompressionScheme, GeneralBufferCompressor,
};
use lance_encoding::format::metadata::page_layout::Layout;
use lance_encoding::format::metadata::{CompressiveEncoding, compressive_encoding::Compression};
use lance_file::reader::{FileReader, FileReaderOptions, ReaderProjection};
use lance_io::ReadBatchParams;
use lance_io::object_store::ObjectStore;
use object_store::path::Path;

use super::metadata::{CountFileMetadata, read_exact};
use super::{CountBudget, Reservation, exhausted};

#[derive(Debug)]
pub(super) struct CountColumn {
    pub(super) array: ArrayRef,
    _output: Reservation,
    _input: Arc<EncodedPage>,
}

pub(super) struct CountBatch {
    pub(super) batch: RecordBatch,
    pub(super) columns: Vec<CountColumn>,
}

#[derive(Default)]
pub(super) struct CountPageCache(HashMap<u32, (usize, Arc<EncodedPage>)>);

/// Choose a row range contained in one physical page for every projected
/// column. Pages need not share boundaries across columns.
pub(super) async fn read_projected_batch(
    store: &ObjectStore,
    path: &Path,
    metadata: &CountFileMetadata,
    projection: &ReaderProjection,
    rows: Range<u64>,
    budget: &Arc<CountBudget>,
    cache: &mut CountPageCache,
) -> Result<CountBatch> {
    let arrow_schema = Arc::new(arrow_schema::Schema::from(projection.schema.as_ref()));
    let mut end = rows.end;
    let mut pages = Vec::with_capacity(projection.column_indices.len());
    for (field, &column) in projection
        .schema
        .fields
        .iter()
        .zip(&projection.column_indices)
    {
        if !field.children.is_empty() {
            return Err(exhausted("count cannot bound a nested data page"));
        }
        let column_data = metadata
            .data
            .column_infos
            .get(column as usize)
            .ok_or_else(|| {
                Error::corrupt_file(path.clone(), "count projection column is missing")
            })?;
        let mut position = 0u64;
        let mut selected = None;
        for (page_index, page) in column_data.page_infos.iter().enumerate() {
            position = position.checked_add(page.num_rows).ok_or_else(|| {
                Error::corrupt_file(path.clone(), "count page row range overflow")
            })?;
            if position > rows.start {
                selected = Some((page_index, page));
                break;
            }
        }
        let (page_index, page) = selected.ok_or_else(|| {
            Error::corrupt_file(path.clone(), "count projection starts after the column")
        })?;
        pages.push((field, column, page_index, page));
        end = end.min(position);
    }
    if pages.len() != projection.schema.fields.len() {
        return Err(exhausted(
            "count requires one physical column per projected field",
        ));
    }
    let mut columns = Vec::with_capacity(pages.len());
    cache.0.retain(|column, (index, _)| {
        pages
            .iter()
            .any(|(_, projected, page, _)| column == projected && *index == *page)
    });
    for (field, column, page_index, page) in pages {
        let schema = Arc::new(projection.schema.project_by_ids(&[field.id], false));
        let read = ColumnRead {
            store,
            path,
            metadata,
            schema,
            column,
            page_index,
            page,
            rows: rows.start..end,
        };
        columns.push(read.read(budget, cache).await?);
    }
    let batch = RecordBatch::try_new_with_options(
        arrow_schema,
        columns.iter().map(|column| column.array.clone()).collect(),
        &RecordBatchOptions::new().with_row_count(Some((end - rows.start) as usize)),
    )?;
    Ok(CountBatch { batch, columns })
}

/// Each page reader can only address bytes already admitted and fetched by
/// the operation. A decoder never submits more storage work from within an
/// initialization or decode task.
#[derive(Debug)]
struct EncodedPage {
    buffers: Vec<(Range<u64>, Bytes)>,
    bytes: u64,
    _memory: Reservation,
}

impl EncodedPage {
    fn slice(&self, range: Range<u64>) -> Result<Bytes> {
        if range.start == range.end {
            return Ok(Bytes::new());
        }
        for (buffer_range, buffer) in &self.buffers {
            if range.start >= buffer_range.start && range.end <= buffer_range.end {
                let start = (range.start - buffer_range.start) as usize;
                let end = (range.end - buffer_range.start) as usize;
                if start <= end {
                    return Ok(buffer.slice(start..end));
                }
            }
        }
        Err(Error::corrupt_file_named(
            "WAL count data page",
            format!("decoder requested bytes outside the admitted page: {range:?}"),
        ))
    }
}

impl EncodingsIo for EncodedPage {
    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        _priority: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        Box::pin(ready(
            ranges.into_iter().map(|range| self.slice(range)).collect(),
        ))
    }
}

pub(super) struct ColumnRead<'a> {
    pub(super) store: &'a ObjectStore,
    pub(super) path: &'a Path,
    pub(super) metadata: &'a CountFileMetadata,
    pub(super) schema: Arc<Schema>,
    pub(super) column: u32,
    pub(super) page_index: usize,
    pub(super) page: &'a PageInfo,
    pub(super) rows: Range<u64>,
}

impl ColumnRead<'_> {
    async fn read_input(&self, budget: &Arc<CountBudget>) -> Result<Arc<EncodedPage>> {
        let column = &self.metadata.data.column_infos[self.column as usize];
        let descriptors = self
            .page
            .buffer_offsets_and_sizes
            .iter()
            .chain(column.buffer_offsets_and_sizes.iter());
        let encoded = descriptors.clone().try_fold(0u64, |size, &(_, bytes)| {
            size.checked_add(bytes)
                .ok_or_else(|| exhausted("count page size overflow"))
        })?;
        let input_memory = budget.reserve(encoded, "count encoded page")?;
        let mut buffers = Vec::new();
        for &(start, size) in descriptors {
            let end = start
                .checked_add(size)
                .filter(|&end| end <= self.metadata.data.file_size())
                .ok_or_else(|| {
                    Error::corrupt_file(self.path.clone(), "count page exceeds file size")
                })?;
            let range = start..end;
            let bytes = read_exact(self.store, self.path, range.clone(), budget).await?;
            buffers.push((range, bytes));
        }
        Ok(Arc::new(EncodedPage {
            buffers,
            bytes: encoded,
            _memory: input_memory,
        }))
    }

    pub(super) async fn read(
        self,
        budget: &Arc<CountBudget>,
        cache: &mut CountPageCache,
    ) -> Result<CountColumn> {
        budget.check_caller()?;
        let data_type = self.schema.fields[0].data_type();
        let input = match cache.0.get(&self.column) {
            Some((_, input)) => input.clone(),
            None => {
                let input = self.read_input(budget).await?;
                cache
                    .0
                    .insert(self.column, (self.page_index, input.clone()));
                input
            }
        };
        let rows = self.rows.end - self.rows.start;
        let (decoded, output) =
            decoded_bytes(&data_type, self.page, &input, rows, input.bytes, budget)?;
        let output = budget.reserve(output, "count decoded column")?;
        let _workspace = budget.reserve(decoded, "count page decode workspace")?;

        let mut options = FileReaderOptions::default();
        options.decoder_config.inline_scheduling = Some(true);
        options.decoder_config.cache_repetition_index = false;
        let reader = FileReader::try_open_with_file_metadata(
            input.clone(),
            self.path.clone(),
            Some(ReaderProjection {
                schema: self.schema,
                column_indices: vec![self.column],
            }),
            Arc::<DecoderPlugins>::default(),
            self.metadata.data.clone(),
            &LanceCache::no_cache(),
            options,
        )
        .await?;
        let mut tasks = reader
            .read_tasks(
                ReadBatchParams::Range(self.rows.start as usize..self.rows.end as usize),
                u32::try_from(rows).map_err(|_| exhausted("too many rows in count page"))?,
                None,
                FilterExpression::no_filter(),
            )
            .await?;
        let mut first = None;
        // There is one active leaf and page. Await every submitted decode
        // task even if the request has closed or a previous task failed.
        let mut failure = None;
        while let Some(task) = tasks.next().await {
            match task.task.await {
                Ok(batch) if first.is_none() => first = Some(batch),
                Ok(_) => {
                    failure.get_or_insert_with(|| {
                        Error::execution("count column returned more than one batch")
                    });
                }
                Err(error) => {
                    failure.get_or_insert(error);
                }
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        budget.check_caller()?;
        let batch = first.ok_or_else(|| Error::execution("missing count column batch"))?;
        if batch.num_rows() as u64 != rows || batch.num_columns() != 1 {
            return Err(Error::execution(
                "count column returned an unexpected projection",
            ));
        }
        Ok(CountColumn {
            array: batch.column(0).clone(),
            _output: output,
            _input: input,
        })
    }
}

fn decoded_bytes(
    data_type: &DataType,
    page: &PageInfo,
    input: &EncodedPage,
    rows: u64,
    encoded: u64,
    budget: &Arc<CountBudget>,
) -> Result<(u64, u64)> {
    let width = data_type.primitive_width().or_else(|| match data_type {
        DataType::Boolean => Some(1),
        DataType::FixedSizeBinary(width) => usize::try_from(*width).ok(),
        _ => None,
    });
    let levels = page.num_rows.saturating_mul(8);
    let (variable_output, dictionary) = match &page.encoding {
        PageEncoding::Legacy(_) if width.is_some() => (0, 0),
        PageEncoding::Legacy(encoding) => (legacy_variable_bytes(encoding, encoded)?, 0),
        PageEncoding::Structural(layout) => match &layout.layout {
            Some(Layout::MiniBlockLayout(layout))
                if layout.repetition_index_depth == 0 && layout.num_items <= page.num_rows =>
            {
                if width.is_some() && layout.dictionary.is_none() {
                    (0, 0)
                } else if let Some(dictionary) = layout.dictionary.as_ref() {
                    let buffers =
                        MiniBlockBuffers::try_new(&page.buffer_offsets_and_sizes, layout)?;
                    let (start, size) = buffers.dictionary.ok_or_else(|| {
                        Error::corrupt_file_named("count data page", "missing dictionary")
                    })?;
                    let bytes = input.slice(start..start + size)?;
                    let (decoded, largest) = count_dictionary(
                        dictionary,
                        bytes,
                        layout.num_dictionary_items,
                        width,
                        budget,
                    )?;
                    (largest.saturating_mul(rows), decoded)
                } else {
                    (
                        variable_bytes(layout.value_compression.as_ref(), encoded)?,
                        0,
                    )
                }
            }
            Some(Layout::FullZipLayout(layout))
                if layout.bits_rep == 0 && u64::from(layout.num_items) <= page.num_rows =>
            {
                let output = if width.is_some() {
                    0
                } else {
                    variable_bytes(layout.value_compression.as_ref(), encoded)?
                };
                (output, 0)
            }
            Some(Layout::ConstantLayout(layout))
                if layout.num_rep_values == 0 && layout.num_def_values <= page.num_rows =>
            {
                (0, 0)
            }
            _ => return Err(exhausted("count cannot bound the selected page layout")),
        },
        PageEncoding::Planar(_) => {
            return Err(exhausted(
                "count cannot bound the selected planar page layout",
            ));
        }
    };
    let row_bytes = width.map_or(9, |width| width as u64 + 1);
    let output = rows
        .saturating_add(1)
        .saturating_mul(row_bytes)
        .saturating_add(variable_output);
    // Whole-page codec input, levels, expansion scratch, and a temporary
    // copy while Arrow materializes the selected output.
    let scratch = page
        .num_rows
        .saturating_mul(row_bytes)
        .saturating_mul(3)
        .saturating_add(levels.saturating_mul(3))
        .saturating_add(dictionary)
        .saturating_add(encoded.saturating_mul(2))
        .saturating_add(output.saturating_mul(2));
    Ok((scratch, output))
}

fn variable_bytes(encoding: Option<&CompressiveEncoding>, encoded: u64) -> Result<u64> {
    match encoding.and_then(|value| value.compression.as_ref()) {
        Some(Compression::Variable(layout)) if layout.values.is_none() => Ok(encoded),
        // Each FSST code expands to one symbol of at most eight bytes.
        Some(Compression::Fsst(_)) => Ok(encoded.saturating_mul(8)),
        _ => Err(exhausted(
            "count cannot bound this variable-width page codec",
        )),
    }
}

fn legacy_variable_bytes(
    encoding: &lance_encoding::format::pb::ArrayEncoding,
    encoded: u64,
) -> Result<u64> {
    use lance_encoding::format::pb::{array_encoding::ArrayEncoding, nullable::Nullability};
    let missing = || exhausted("count legacy page has no value encoding");
    match encoding.array_encoding.as_ref() {
        Some(ArrayEncoding::Binary(layout))
            if matches!(
                layout.bytes.as_deref().and_then(|bytes| bytes.array_encoding.as_ref()),
                Some(ArrayEncoding::Flat(bytes)) if bytes.compression.is_none()
            ) =>
        {
            Ok(encoded)
        }
        Some(ArrayEncoding::Fsst(layout)) => {
            legacy_variable_bytes(layout.binary.as_deref().ok_or_else(missing)?, encoded)
                .map(|raw| raw.saturating_mul(8))
        }
        Some(ArrayEncoding::Nullable(layout)) => match layout.nullability.as_ref() {
            Some(Nullability::NoNulls(values)) => {
                legacy_variable_bytes(values.values.as_deref().ok_or_else(missing)?, encoded)
            }
            Some(Nullability::SomeNulls(values)) => {
                legacy_variable_bytes(values.values.as_deref().ok_or_else(missing)?, encoded)
            }
            Some(Nullability::AllNulls(_)) => Ok(0),
            None => Err(missing()),
        },
        _ => Err(exhausted(
            "count cannot bound this legacy variable-width page codec",
        )),
    }
}

fn count_dictionary(
    encoding: &CompressiveEncoding,
    bytes: Bytes,
    entries: u64,
    fixed_width: Option<usize>,
    budget: &Arc<CountBudget>,
) -> Result<(u64, u64)> {
    let (decoded, codec_memory) = match encoding.compression.as_ref() {
        Some(Compression::General(general)) => {
            let compression = general.compression.ok_or_else(|| {
                Error::corrupt_file_named("count dictionary", "missing block compressor")
            })?;
            let scheme = CompressionScheme::try_from(compression.scheme())?;
            let compressor = GeneralBufferCompressor::get_compressor(CompressionConfig::new(
                scheme,
                compression.level,
            ))?;
            if scheme == CompressionScheme::Zstd
                && compressor
                    .exact_decompressed_size_of_value(&bytes)
                    .is_none()
            {
                raw_zstd_size(&bytes, budget)?
            } else {
                (
                    compressor
                        .decompressed_size_of_value(&bytes)
                        .ok_or_else(|| exhausted("count cannot bound the dictionary frame"))?,
                    0,
                )
            }
        }
        _ => match fixed_width {
            Some(width) => (entries.saturating_mul(width as u64), 0),
            None => (variable_bytes(Some(encoding), bytes.len() as u64)?, 0),
        },
    };
    let dictionary_workspace = decoded
        .saturating_mul(4)
        .saturating_add(entries.saturating_add(1).saturating_mul(32))
        .saturating_add(codec_memory);
    if fixed_width.is_some() {
        return Ok((dictionary_workspace, 0));
    }
    let _memory = budget.reserve(dictionary_workspace, "count dictionary inspection")?;
    let decoder = DefaultDecompressionStrategy::default().create_block_decompressor(encoding)?;
    let dictionary = decoder.decompress(Some(LanceBuffer::from_bytes(bytes, 1)), entries)?;
    let DataBlock::VariableWidth(dictionary) = dictionary else {
        return Err(exhausted(
            "count cannot bound the decoded dictionary layout",
        ));
    };
    let offset_width = match dictionary.bits_per_offset {
        32 => 4,
        64 => 8,
        _ => return Err(exhausted("count cannot bound dictionary offsets")),
    };
    let expected = entries
        .saturating_add(1)
        .saturating_mul(offset_width as u64);
    if dictionary.offsets.len() as u64 != expected {
        return Err(Error::corrupt_file_named(
            "count dictionary",
            "invalid offset buffer",
        ));
    }
    let mut offsets = dictionary
        .offsets
        .as_ref()
        .chunks_exact(offset_width)
        .map(|offset| {
            if offset_width == 4 {
                u64::from(u32::from_le_bytes(offset.try_into().unwrap()))
            } else {
                u64::from_le_bytes(offset.try_into().unwrap())
            }
        });
    let mut last = offsets.next().unwrap_or(0);
    if last != 0 {
        return Err(Error::corrupt_file_named(
            "count dictionary",
            "nonzero first offset",
        ));
    }
    let mut largest = 0;
    for offset in offsets {
        if offset < last || offset > dictionary.data.len() as u64 {
            return Err(Error::corrupt_file_named(
                "count dictionary",
                "invalid value offset",
            ));
        }
        largest = largest.max(offset - last);
        last = offset;
    }
    Ok((dictionary_workspace, largest))
}

fn raw_zstd_size(bytes: &[u8], budget: &Arc<CountBudget>) -> Result<(u64, u64)> {
    // Legacy frames may omit decoded length. Verify the window and count
    // output through a bounded buffer before the normal decoder allocates.
    const WINDOW_LOG: u32 = 23;
    const CODEC_MEMORY: u64 = 4 << WINDOW_LOG;
    let _workspace = budget.reserve(CODEC_MEMORY, "count Zstd frame inspection")?;
    let limit = budget.available() / 4;
    let mut decoder = zstd::stream::read::Decoder::new(bytes)?;
    decoder.window_log_max(WINDOW_LOG)?;
    let mut buffer = [0u8; 32 * 1024];
    let mut decoded = 0u64;
    loop {
        budget.check_caller()?;
        let read = decoder
            .read(&mut buffer)
            .map_err(|_| exhausted("count could not bound the Zstd frame window"))?;
        if read == 0 {
            return Ok((decoded, CODEC_MEMORY));
        }
        decoded = decoded.saturating_add(read as u64);
        if decoded > limit {
            return Err(exhausted("count Zstd frame exceeds the read budget"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn raw_zstd_frames_without_content_size_have_a_bounded_size_pass() {
        let payload = vec![b'a'; 128 * 1024];
        let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 0).unwrap();
        encoder.include_contentsize(false).unwrap();
        encoder.write_all(&payload).unwrap();
        let encoded = encoder.finish().unwrap();
        assert_eq!(
            zstd::zstd_safe::get_frame_content_size(&encoded).unwrap(),
            None
        );

        let session = crate::session::Session::default().with_read_memory_limit(64 << 20);
        let budget = CountBudget::from_session(&session).unwrap();
        assert_eq!(
            raw_zstd_size(&encoded, &budget).unwrap().0,
            payload.len() as u64
        );

        let memory = budget.reserve(32 << 20, "another count unit").unwrap();
        assert!(raw_zstd_size(&encoded, &budget).is_err());
        drop(memory);
    }
}
