// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions};
use bytes::Bytes;
use futures::StreamExt;
use futures::future::{BoxFuture, ready};
use lance_core::cache::LanceCache;
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_encoding::EncodingsIo;
use lance_encoding::decoder::{
    DecoderPlugins, FilterExpression, PageInfo, bounded_page_decode_bytes,
};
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
        pages.push((field, column, page_index, page, position - page.num_rows));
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
            .any(|(_, projected, page, _, _)| column == projected && *index == *page)
    });
    for (field, column, page_index, page, page_start) in pages {
        let schema = Arc::new(projection.schema.project_by_ids(&[field.id], false));
        let read = ColumnRead {
            store,
            path,
            metadata,
            schema,
            column,
            page_index,
            page,
            page_start,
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
    page_start: u64,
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
        let page_rows = self.rows.start - self.page_start..self.rows.end - self.page_start;
        let (decoded, output) = loop {
            let available = budget.available();
            let inspection = budget.reserve(available, "count page inspection")?;
            let measured = bounded_page_decode_bytes(
                &data_type,
                self.page,
                page_rows.clone(),
                input.bytes,
                available,
                |range| input.slice(range),
                || budget.check_caller(),
            );
            drop(inspection);
            match measured {
                Ok(bytes) => break bytes,
                Err(Error::Backpressure { message, .. }) => {
                    if !budget.evict_index() {
                        return Err(exhausted(message));
                    }
                }
                Err(error) => return Err(error),
            }
        };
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
