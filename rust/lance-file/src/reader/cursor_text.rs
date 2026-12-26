// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::DataType;
use bytes::Bytes;
use futures::{StreamExt, future::BoxFuture};
use lance_core::{Error, Result, cache::LanceCache};
use lance_encoding::{
    EncodingsIo,
    decoder::{FilterExpression, PageEncoding, bounded_page_decode_bytes},
    format::metadata::{
        CompressiveEncoding, RepDefLayer, compressive_encoding::Compression,
        full_zip_layout::Details, page_layout::Layout,
    },
};
use lance_io::ReadBatchParams;

use super::{ConcreteFileVersion, FileReader, ReaderProjection, StructuralPageSchedulerPool};

fn unsupported() -> Error {
    Error::backpressure("cursor text requires an admitted flat V2.2 text page")
}

fn invalid_offsets() -> Error {
    Error::corrupt_file_named("cursor data page", "invalid full-zip offset index")
}

async fn fetch(
    scheduler: &dyn EncodingsIo,
    ranges: Vec<Range<u64>>,
    priority: u64,
) -> Result<Vec<(Range<u64>, Bytes)>> {
    let buffers = scheduler.submit_request(ranges.clone(), priority).await?;
    if buffers.len() != ranges.len()
        || ranges
            .iter()
            .zip(&buffers)
            .any(|(range, bytes)| bytes.len() as u64 != range.end - range.start)
    {
        return Err(Error::corrupt_file_named(
            "cursor data page",
            "short text buffer",
        ));
    }
    Ok(ranges.into_iter().zip(buffers).collect())
}

const MIN_FULLZIP_SHARD_BYTES: u64 = 1024 * 1024;

fn validate_full_zip_index(index: &Range<u64>, page_rows: u64) -> Result<u64> {
    let entries = page_rows.checked_add(1).ok_or_else(invalid_offsets)?;
    let index_size = index.end - index.start;
    let width = index_size / entries;
    if !matches!(width, 1 | 2 | 4 | 8) || !index_size.is_multiple_of(entries) {
        return Err(invalid_offsets());
    }
    Ok(width)
}

async fn fetch_full_zip_slice(
    scheduler: &dyn EncodingsIo,
    values: &Range<u64>,
    index: &Range<u64>,
    rows: Range<u64>,
    page_rows: u64,
    priority: u64,
) -> Result<Vec<(Range<u64>, Bytes)>> {
    let width = validate_full_zip_index(index, page_rows)?;
    let offset_start = index
        .start
        .checked_add(rows.start.checked_mul(width).ok_or_else(invalid_offsets)?)
        .ok_or_else(invalid_offsets)?;
    let offset_end = index
        .start
        .checked_add(
            rows.end
                .checked_add(1)
                .and_then(|end| end.checked_mul(width))
                .ok_or_else(invalid_offsets)?,
        )
        .ok_or_else(invalid_offsets)?;
    let mut offsets = fetch(scheduler, Vec::from([offset_start..offset_end]), priority).await?;
    let bytes = &offsets[0].1;
    let offset = |raw: &[u8]| {
        let mut padded = [0; 8];
        padded[..raw.len()].copy_from_slice(raw);
        u64::from_le_bytes(padded)
    };
    let mut entries = bytes.chunks_exact(width as usize).map(offset);
    let first = entries.next().ok_or_else(invalid_offsets)?;
    let last = entries.try_fold(first, |previous, next| {
        (previous <= next && next <= values.end - values.start)
            .then_some(next)
            .ok_or_else(invalid_offsets)
    })?;
    let selected = values.start + first..values.start + last;
    offsets.extend(fetch(scheduler, Vec::from([selected]), priority).await?);
    Ok(offsets)
}

struct AdmittedPageIo {
    buffers: Vec<(Range<u64>, Bytes)>,
    decode: Arc<dyn EncodingsIo>,
    _input_workspace: Arc<dyn EncodingsIo>,
}

impl fmt::Debug for AdmittedPageIo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdmittedPageIo")
            .field("buffers", &self.buffers.len())
            .finish()
    }
}

impl AdmittedPageIo {
    fn slice(buffers: &[(Range<u64>, Bytes)], range: Range<u64>) -> Result<Bytes> {
        if range.is_empty() {
            return Ok(Bytes::new());
        }
        for (bounds, buffer) in buffers {
            if bounds.start <= range.start && range.end <= bounds.end {
                let start = (range.start - bounds.start) as usize;
                let end = (range.end - bounds.start) as usize;
                return Ok(buffer.slice(start..end));
            }
        }
        Err(Error::corrupt_file_named(
            "cursor data page",
            "decoder asked for bytes outside the admitted input",
        ))
    }
}

impl EncodingsIo for AdmittedPageIo {
    fn has_payload_read_budget(&self) -> bool {
        true
    }

    fn decode_reservation(&self) -> Option<Arc<dyn Send + Sync>> {
        self.decode.decode_reservation()
    }

    fn with_decode_budget(&self, bytes: u64) -> Result<Option<Arc<dyn EncodingsIo>>> {
        Ok(self.decode.with_decode_budget(bytes)?.map(|decode| {
            Arc::new(Self {
                buffers: self.buffers.clone(),
                decode,
                _input_workspace: self._input_workspace.clone(),
            }) as Arc<dyn EncodingsIo>
        }))
    }

    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        _priority: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        let slices = ranges
            .into_iter()
            .map(|range| Self::slice(&self.buffers, range))
            .collect();
        Box::pin(std::future::ready(slices))
    }
}

impl FileReader {
    /// Decode a bounded prefix of one flat text page from an admitted file.
    /// The returned rows start at the requested offset and can end at the page
    /// boundary or earlier when the decoder needs a narrower reservation.
    #[doc(hidden)]
    pub async fn read_cursor_text_page(
        &self,
        requested: Range<u64>,
        projection: ReaderProjection,
        inspection_bytes: u64,
    ) -> Result<RecordBatch> {
        self.read_cursor_text_page_with(
            requested,
            projection,
            inspection_bytes,
            Error::is_backpressure,
        )
        .await
    }

    #[doc(hidden)]
    pub async fn read_cursor_text_page_with(
        &self,
        requested: Range<u64>,
        projection: ReaderProjection,
        inspection_bytes: u64,
        is_budget_error: impl Fn(&Error) -> bool,
    ) -> Result<RecordBatch> {
        let [field] = projection.schema.fields.as_slice() else {
            return Err(unsupported());
        };
        let [column] = projection.column_indices.as_slice() else {
            return Err(unsupported());
        };
        let data_type = field.data_type();
        let scheduler = &self.core.scheduler;
        if self.version() != ConcreteFileVersion::V2_2
            || !scheduler.has_payload_read_budget()
            || !field.children.is_empty()
            || !matches!(data_type, DataType::Utf8 | DataType::LargeUtf8)
        {
            return Err(unsupported());
        }
        if requested.start >= requested.end || requested.end > self.num_rows() {
            return Err(Error::invalid_input("invalid cursor text row range"));
        }
        let column = self
            .metadata
            .column_infos
            .get(*column as usize)
            .ok_or_else(|| Error::invalid_input("cursor text projection is missing"))?;
        let mut page_start = 0_u64;
        let mut page = None;
        for candidate in column.page_infos.iter() {
            let end = page_start
                .checked_add(candidate.num_rows)
                .ok_or_else(unsupported)?;
            if requested.start < end {
                page = Some((candidate, end));
                break;
            }
            page_start = end;
        }
        let (page, page_end) = page.ok_or_else(|| {
            Error::corrupt_file_named("cursor data page", "text column ends before its row range")
        })?;
        let PageEncoding::Structural(encoding) = &page.encoding else {
            return Err(unsupported());
        };
        let scalar = |layers: &[i32]| {
            layers == [RepDefLayer::RepdefAllValidItem as i32]
                || layers == [RepDefLayer::RepdefNullableItem as i32]
        };
        let plain_def_levels = |codec: &CompressiveEncoding| match &codec.compression {
            Some(Compression::Flat(flat)) => flat.bits_per_value == 16,
            Some(Compression::InlineBitpacking(packed)) => packed.uncompressed_bits_per_value == 16,
            Some(Compression::OutOfLineBitpacking(packed)) => {
                packed.uncompressed_bits_per_value == 16
                    && packed.compressed_bits_per_value.is_some_and(|w| w <= 16)
            }
            Some(Compression::Constant(val)) => val.value.as_ref().is_some_and(|v| v.len() == 2),
            Some(Compression::Rle(rle)) => {
                let flat = |c: Option<&CompressiveEncoding>, bits| matches!(c.and_then(|c| c.compression.as_ref()), Some(Compression::Flat(f)) if f.bits_per_value == bits);
                flat(rle.values.as_deref(), 16) && flat(rle.run_lengths.as_deref(), 8)
            }
            _ => false,
        };
        let full_zip = match &encoding.layout {
            Some(Layout::MiniBlockLayout(layout))
                if layout.rep_compression.is_none()
                    && layout.def_compression.as_ref().is_none_or(plain_def_levels)
                    && layout.repetition_index_depth == 0
                    && layout.num_items == page.num_rows
                    && scalar(&layout.layers) =>
            {
                false
            }
            Some(Layout::FullZipLayout(layout))
                if layout.bits_rep == 0
                    && layout.bits_def <= 1
                    && u64::from(layout.num_items) == page.num_rows
                    && scalar(&layout.layers)
                    && matches!(layout.details, Some(Details::BitsPerOffset(32 | 64))) =>
            {
                true
            }
            Some(Layout::ConstantLayout(layout))
                if layout.rep_compression.is_none()
                    && layout.def_compression.as_ref().is_none_or(plain_def_levels)
                    && layout.num_rep_values == 0
                    && layout.num_def_values <= page.num_rows
                    && scalar(&layout.layers) =>
            {
                false
            }
            _ => return Err(unsupported()),
        };

        let descriptors = page
            .buffer_offsets_and_sizes
            .iter()
            .chain(column.buffer_offsets_and_sizes.iter());
        let descriptor_bytes = (descriptors.clone().count() as u64)
            .checked_mul(256)
            .and_then(|bytes| bytes.checked_add(4096))
            .ok_or_else(unsupported)?;
        let input_workspace = scheduler
            .with_decode_budget(descriptor_bytes)?
            .ok_or_else(unsupported)?;
        let ranges = descriptors
            .map(|&(start, bytes)| {
                let end = start
                    .checked_add(bytes)
                    .filter(|&end| end <= self.metadata.file_size())
                    .ok_or_else(|| {
                        Error::corrupt_file_named(
                            "cursor data page",
                            "text buffer exceeds file size",
                        )
                    })?;
                Ok(start..end)
            })
            .collect::<Result<Vec<_>>>()?;
        // Indexed FullZip does not need the entire encoded page for a
        // narrow range. Other supported layouts use their full wire input.
        let indexed = full_zip
            && page.buffer_offsets_and_sizes.len() == 2
            && column.buffer_offsets_and_sizes.is_empty();
        let full_input = if indexed {
            None
        } else {
            Some(fetch(scheduler.as_ref(), ranges.clone(), page.priority).await?)
        };
        let start = requested.start - page_start;
        let mut end = requested.end.min(page_end) - page_start;
        let (mut reader, input, end) = loop {
            let attempt = async {
                let input = if let Some(full_input) = &full_input {
                    full_input.clone()
                } else if (start..end) == (0..page.num_rows) {
                    // FullZip whole-page decoding can shard across load groups
                    // whenever the value buffer exceeds the minimum shard
                    // threshold (e.g. 4 MiB under a 256 MiB cgroup or 64 MiB
                    // uncapped), which requires reading the offset index.
                    if page.num_rows > 1
                        && ranges[0].end - ranges[0].start > MIN_FULLZIP_SHARD_BYTES
                    {
                        validate_full_zip_index(&ranges[1], page.num_rows)
                            .map_err(|err| (err, false))?;
                        fetch(scheduler.as_ref(), ranges.clone(), page.priority)
                            .await
                            .map_err(|err| {
                                let narrow = is_budget_error(&err);
                                (err, narrow)
                            })?
                    } else {
                        fetch(
                            scheduler.as_ref(),
                            Vec::from([ranges[0].clone()]),
                            page.priority,
                        )
                        .await
                        .map_err(|err| {
                            let narrow = is_budget_error(&err);
                            (err, narrow)
                        })?
                    }
                } else {
                    fetch_full_zip_slice(
                        scheduler.as_ref(),
                        &ranges[0],
                        &ranges[1],
                        start..end,
                        page.num_rows,
                        page.priority,
                    )
                    .await
                    .map_err(|err| {
                        let narrow = is_budget_error(&err);
                        (err, narrow)
                    })?
                };
                let encoded = input.iter().try_fold(0_u64, |total, (range, _)| {
                    total
                        .checked_add(range.end - range.start)
                        .ok_or_else(|| (unsupported(), false))
                })?;
                let inspection = scheduler
                    .with_decode_budget(inspection_bytes)
                    .map_err(|err| {
                        let narrow = is_budget_error(&err);
                        (err, narrow)
                    })?
                    .ok_or_else(|| (unsupported(), false))?;
                let (temporary, output) = bounded_page_decode_bytes(
                    &data_type,
                    page,
                    start..end,
                    encoded,
                    inspection_bytes,
                    |range| AdmittedPageIo::slice(&input, range),
                    || Ok(()),
                )
                .map_err(|err| {
                    let narrow = super::index_decode_budget::is_inspection_budget_error(
                        &err,
                        inspection_bytes,
                    );
                    (err, narrow)
                })?;
                drop(inspection);
                let bytes = temporary
                    .checked_add(output)
                    .ok_or_else(|| (unsupported(), false))?;
                let reader = self
                    .with_decode_budget(bytes)
                    .map_err(|err| {
                        let narrow = is_budget_error(&err);
                        (err, narrow)
                    })?
                    .ok_or_else(|| (unsupported(), false))?;
                Ok::<_, (Error, bool)>((reader, input))
            }
            .await;
            match attempt {
                Ok((reader, input)) => break (reader, input, end),
                Err((_, true)) if end - start > 1 => {
                    end = start + (end - start) / 2;
                }
                Err((error, _)) => return Err(error),
            }
        };
        // Request-specific allocations and partial index reads cannot be
        // adopted by the shared page cache.
        reader.core.options.decoder_config.cache_repetition_index = false;
        reader.core.cache = Arc::new(LanceCache::no_cache());
        reader.core.page_pool = Arc::new(StructuralPageSchedulerPool::new_with_file_scoped_cache(
            reader.core.cache.clone(),
        ));
        let scheduler = Arc::new(AdmittedPageIo {
            buffers: input,
            decode: reader.core.scheduler.clone(),
            _input_workspace: input_workspace,
        });
        let reader = reader.with_scheduler(scheduler);
        let end = usize::try_from(page_start + end).map_err(|_| unsupported())?;
        let start = usize::try_from(requested.start).map_err(|_| unsupported())?;
        let rows = u32::try_from(end - start).map_err(|_| unsupported())?;
        let mut tasks = reader
            .read_tasks(
                ReadBatchParams::Range(start..end),
                rows,
                Some(projection),
                FilterExpression::no_filter(),
            )
            .await?;
        let mut batch = None;
        while let Some(task) = tasks.next().await {
            let output = task.task.await?;
            if batch.replace(output).is_some() {
                return Err(Error::execution(
                    "cursor text page returned more than one batch",
                ));
            }
        }
        let batch = batch.ok_or_else(|| Error::execution("cursor text page returned no batch"))?;
        if batch.num_rows() != rows as usize || batch.num_columns() != 1 {
            return Err(Error::execution(
                "cursor text page returned the wrong shape",
            ));
        }
        reader.retain_decode_reservation(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_encoding::BufferScheduler;

    #[test]
    fn admitted_page_io_keeps_whole_page_defaults() {
        let inner = Arc::new(BufferScheduler::new(Bytes::new()));
        let io: Arc<dyn EncodingsIo> = Arc::new(AdmittedPageIo {
            buffers: Vec::new(),
            decode: inner.clone(),
            _input_workspace: inner,
        });
        assert!(io.has_payload_read_budget());
        assert!(!io.supports_whole_page_reads());
        assert_eq!(io.max_iop_size(), None);
    }
}
