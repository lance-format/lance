// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Read row lineage stored as reserved columns in data files.

mod ordered;
pub(super) mod write;

use std::{ops::Range, sync::Arc};

use arrow_array::{Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field as ArrowField};
use futures::{FutureExt, Stream, StreamExt, TryStreamExt, stream};
use lance_core::datatypes::Schema;
use lance_core::{Error, ROW_CREATED_AT_VERSION, ROW_ID, ROW_LAST_UPDATED_AT_VERSION, Result};
use lance_encoding::decoder::{ColumnInfo, DecoderPlugins, FilterExpression, PageEncoding};
use lance_encoding::format::metadata::page_layout::Layout;
use lance_file::LanceEncodingsIo;
use lance_file::reader::{FileReader, FileReaderOptions, ProjectedFileReader, ReaderProjection};
use lance_file::{version::ConcreteFileVersion, versions};
use lance_io::ReadBatchParams;
use lance_io::scheduler::{FileScheduler, ScanScheduler, SchedulerConfig};
use lance_table::format::{
    DataFile, Fragment, ROW_CREATED_AT_VERSION_FIELD_ID, ROW_ID_FIELD_ID,
    ROW_LAST_UPDATED_AT_VERSION_FIELD_ID, RowDatasetVersionSequence,
};
use lance_table::rowids::RowIdSequence;

use crate::{
    Table,
    fragment::{FileFragment, FragReadConfig, FragmentReadContext},
};

use ordered::{MIN_ORDERED_ROWS, RowIdBuffer};

/// Number of rows to decode per batch when reading a whole lineage column.
const READ_BATCH_ROWS: u32 = 64 * 1024;

// Keep the full metadata read small. Only the following projected page reads
// use the single-GET reader, with its own span and added-byte limits.
const ROW_ID_METADATA_MAX_BYTES: usize = 256 * 1024;
const ROW_ID_PAGE_MAX_BYTES: u64 = 4 * 1024 * 1024;
const ROW_ID_PAGE_MAX_PADDING: u64 = 64;
const ROW_ID_DIRECT_PAGE_MAX_ROWS: usize = 1024 * 1024;
// Permit one wave for the common five-page carrier. At most 20 MiB of
// encoded spans are prefetched per carrier, with the scan I/O budget below
// further restricting individual GETs.
const ROW_ID_PAGES_IN_FLIGHT: usize = 5;

/// The hidden row lineage columns by name and reserved field id, in the order
/// a data file written by compaction stores them.
const LINEAGE_COLUMNS: [(&str, i32); 3] = [
    (ROW_ID, ROW_ID_FIELD_ID),
    (ROW_CREATED_AT_VERSION, ROW_CREATED_AT_VERSION_FIELD_ID),
    (
        ROW_LAST_UPDATED_AT_VERSION,
        ROW_LAST_UPDATED_AT_VERSION_FIELD_ID,
    ),
];

/// The hidden column a spilled lineage sequence is stored in: a non-nullable
/// `UInt64` named after the sequence in `LINEAGE_COLUMNS`, under its
/// reserved `field_id`.
pub fn lineage_field(field_id: i32) -> Result<lance_core::datatypes::Field> {
    let (name, _) = LINEAGE_COLUMNS
        .into_iter()
        .find(|(_, id)| *id == field_id)
        .ok_or_else(|| {
            Error::internal(format!(
                "field id {field_id} is not a reserved row lineage field id"
            ))
        })?;
    let mut field =
        lance_core::datatypes::Field::try_from(&ArrowField::new(name, DataType::UInt64, false))?;
    field.id = field_id;
    Ok(field)
}

/// Read back `fragment`'s row id sequence from the data file that carries it
/// using a commit-free [`FragmentReadContext`].
pub async fn read_spilled_row_ids_from_context(
    ctx: &FragmentReadContext,
    fragment: &Fragment,
) -> Result<RowIdSequence> {
    read_spilled_column(ctx, fragment, ROW_ID_FIELD_ID, None)
        .boxed()
        .await
        .map(DecodedLineage::into_row_ids)
}

/// Read back one of `fragment`'s version sequences from the data file that
/// carries it using a commit-free [`FragmentReadContext`]; `field_id` says
/// which of the two it is.
pub async fn read_spilled_versions_from_context(
    ctx: &FragmentReadContext,
    fragment: &Fragment,
    field_id: i32,
) -> Result<RowDatasetVersionSequence> {
    let versions = read_spilled_column(ctx, fragment, field_id, None)
        .boxed()
        .await?;
    Ok(RowDatasetVersionSequence::from_versions(
        &versions.into_raw(),
    ))
}

/// Read back `fragment`'s row id sequence from the data file that carries it.
pub async fn read_spilled_row_ids(table: &Table, fragment: &Fragment) -> Result<RowIdSequence> {
    read_spilled_row_ids_from_context(&table.read_context(), fragment).await
}

/// Read back one of `fragment`'s version sequences from the data file that
/// carries it; `field_id` says which of the two it is.
pub async fn read_spilled_versions(
    table: &Table,
    fragment: &Fragment,
    field_id: i32,
) -> Result<RowDatasetVersionSequence> {
    read_spilled_versions_from_context(&table.read_context(), fragment, field_id).await
}

pub(super) enum DecodedLineage {
    Raw(Vec<u64>),
    RowIds(RowIdSequence),
}

impl DecodedLineage {
    pub(super) fn into_row_ids(self) -> RowIdSequence {
        match self {
            Self::Raw(values) => RowIdSequence::from(values.as_slice()),
            Self::RowIds(sequence) => sequence,
        }
    }

    pub(super) fn into_raw(self) -> Vec<u64> {
        match self {
            Self::Raw(values) => values,
            Self::RowIds(sequence) => sequence.iter().collect(),
        }
    }
}

fn spilled_projection<'a>(
    ctx: &FragmentReadContext,
    fragment: &'a Fragment,
    field_id: i32,
) -> Result<(&'a DataFile, ReaderProjection)> {
    let data_file = fragment.row_lineage_file(field_id)?.ok_or_else(|| {
        Error::corrupt_file(
            ctx.storage().base.clone(),
            format!(
                "fragment {} marks row lineage field {field_id} as spilled but none of its \
                 data files carries it",
                fragment.id
            ),
        )
    })?;
    let column_index = data_file
        .fields
        .iter()
        .position(|field| *field == field_id)
        .and_then(|position| data_file.column_indices.get(position))
        .ok_or_else(|| {
            Error::corrupt_file_named(
                &data_file.path,
                format!("spilled row lineage file does not carry field id {field_id}"),
            )
        })?;
    let column_index = u32::try_from(*column_index).map_err(|_| {
        Error::corrupt_file_named(
            &data_file.path,
            format!("field id {field_id} has no column index in the spilled row lineage file"),
        )
    })?;

    // The projected field is built from the reserved id rather than taken
    // from the file schema. A column index counts physical columns -- one per
    // leaf, and in 2.0 one per list or struct as well -- so once the lineage
    // columns follow nested user columns, as in a compaction output, it is no
    // longer the field's position among the file's top-level fields. Nor can
    // the file schema be searched by id: a lineage-only file stores its
    // fields under ids 0, 1 and 2.
    let projection = ReaderProjection {
        schema: Arc::new(Schema {
            fields: vec![lineage_field(field_id)?],
            metadata: Default::default(),
        }),
        column_indices: vec![column_index],
    };
    Ok((data_file, projection))
}

/// Read the hidden `UInt64` column `field_id` of `fragment` in full: one
/// value per physical row, from the one data file that carries the id.
///
/// Callers box this future: it drives the data file reader, and inlined
/// into the row id index build (reached from `take`, and from there from index
/// builds and `optimize_indices`) it makes those futures too deep for the trait
/// solver to prove `Send`/`Sync` (E0275).
pub(super) async fn read_spilled_column(
    ctx: &FragmentReadContext,
    fragment: &Fragment,
    field_id: i32,
    scheduler: Option<Arc<ScanScheduler>>,
) -> Result<DecodedLineage> {
    let (data_file, projection) = spilled_projection(ctx, fragment, field_id)?;
    let column_index = projection.column_indices[0];
    let (object_store, path) = ctx
        .storage()
        .resolve_data_file_location(data_file, ctx.base_paths())
        .await?;
    let scheduler = scheduler.unwrap_or_else(|| {
        ScanScheduler::new(
            object_store.clone(),
            SchedulerConfig::max_bandwidth(&object_store),
        )
    });
    let file = scheduler
        .open_file(&path, &data_file.file_size_bytes)
        .await?;
    let mut options = ctx
        .file_reader_options()
        .map(|o| o.as_ref().clone())
        .unwrap_or_default();
    let cache = ctx.storage().metadata_cache.file_metadata_cache(&path);
    let io =
        Arc::new(LanceEncodingsIo::new(file.clone()).with_read_chunk_size(options.read_chunk_size));
    let file_version = data_file.file_version()?;
    // An index past the file's columns means the data file entry and the file
    // disagree. The reader would reject the projection as invalid input without
    // naming the file, so it is checked here, once the column count is known.
    let check_column_index = |num_columns: usize| {
        if (column_index as usize) < num_columns {
            Ok(())
        } else {
            Err(Error::corrupt_file_named(
                &data_file.path,
                format!(
                    "spilled row lineage column {field_id} is at column index {column_index}, \
                     but the file has only {num_columns} columns"
                ),
            ))
        }
    };
    if field_id == ROW_ID_FIELD_ID
        && file_version == ConcreteFileVersion::V2_2
        && object_store.scheme() == "s3"
        && ctx.read_budget().is_none()
        && let Some(metadata_size) =
            FileFragment::full_metadata_read_size(data_file, file.io_buffer_size())
                .filter(|size| *size <= ROW_ID_METADATA_MAX_BYTES)
    {
        let metadata = Arc::new(
            FileReader::read_all_metadata(&file.with_metadata_read_size(metadata_size)?).await?,
        );
        check_column_index(metadata.column_infos.len())?;
        let page_ranges = aligned_page_ranges(
            &metadata.column_infos[column_index as usize],
            metadata.num_rows,
            file.max_single_prefetch_size()
                .unwrap_or_default()
                .min(options.read_chunk_size)
                .min(ROW_ID_PAGE_MAX_BYTES),
        );
        let direct_projection = admit_direct_page_decode(
            &mut options,
            ctx.file_reader_options().is_some()
                || std::env::var_os("LANCE_INLINE_SCHEDULING_THRESHOLD").is_some()
                || std::env::var_os("LANCE_STRUCTURAL_BATCH_DECODE_SPAWN_MODE").is_some(),
            page_ranges.as_deref(),
        )
        .then(|| projection.clone());
        let reader = FileReader::try_open_with_file_metadata(
            io,
            path,
            Some(projection),
            Arc::<DecoderPlugins>::default(),
            metadata,
            &cache,
            options,
        )
        .await?;
        let batches = if let Some(page_ranges) = page_ranges {
            read_aligned_pages(&reader, page_ranges, direct_projection).boxed()
        } else {
            reader
                .read_tasks(
                    ReadBatchParams::RangeFull,
                    READ_BATCH_ROWS,
                    None,
                    FilterExpression::no_filter(),
                )
                .await?
                .map(|task| task.task)
                .buffered(8)
                .boxed()
        };
        return collect_spilled_values(
            batches,
            reader.num_rows(),
            fragment,
            &data_file.path,
            field_id,
            fragment
                .physical_rows
                .is_some_and(|rows| rows >= MIN_ORDERED_ROWS && rows as u64 == reader.num_rows()),
        )
        .await;
    }
    let reader = open_spilled_projection(ctx, data_file, projection, file, options).await?;

    let batches = reader
        .read_tasks(
            ReadBatchParams::RangeFull,
            READ_BATCH_ROWS,
            None,
            FilterExpression::no_filter(),
        )
        .await?
        .map(|task| task.task)
        .buffered(8);
    collect_spilled_values(
        batches,
        reader.num_rows(),
        fragment,
        &data_file.path,
        field_id,
        false,
    )
    .await
}

/// Open an independently projected lineage column for sparse reads.
pub async fn open_spilled_column(
    ctx: &FragmentReadContext,
    fragment: &Fragment,
    field_id: i32,
    read_config: &FragReadConfig,
) -> Result<ProjectedFileReader> {
    let (data_file, projection) = spilled_projection(ctx, fragment, field_id)?;
    let (object_store, path) = ctx
        .storage()
        .resolve_data_file_location(data_file, ctx.base_paths())
        .await?;
    let (scheduler, priority) = read_config.scheduler_for_file(data_file.base_id, &object_store);
    let file_size = data_file.file_size_bytes.get().map(|value| value.get());
    // The small-file reader caches the entire object, including other
    // columns. A sparse replay should only fetch its projected ranges.
    let range_reader = object_store.open_range_reader(&path, file_size).await?;
    let file = scheduler
        .open_reader(range_reader.into())
        .with_priority(u64::from(priority))
        .with_metadata_read_size(lance_file::reader::FOOTER_LEN)?
        .without_prefetch();
    let options = read_config
        .file_reader_options
        .clone()
        .or_else(|| {
            ctx.file_reader_options()
                .map(|options| options.as_ref().clone())
        })
        .unwrap_or_default();
    open_spilled_projection(ctx, data_file, projection, file, options).await
}

async fn open_spilled_projection(
    ctx: &FragmentReadContext,
    data_file: &DataFile,
    projection: ReaderProjection,
    file: FileScheduler,
    options: FileReaderOptions,
) -> Result<ProjectedFileReader> {
    let path = file.reader().path().clone();
    let cache = ctx.storage().metadata_cache.file_metadata_cache(&path);
    let io =
        Arc::new(LanceEncodingsIo::new(file.clone()).with_read_chunk_size(options.read_chunk_size));
    let file_version = data_file.file_version()?;
    let column_index = projection.column_indices[0] as usize;
    let check_column_index = |num_columns: usize| {
        if column_index >= num_columns {
            return Err(Error::corrupt_file_named(
                &data_file.path,
                format!(
                    "spilled row lineage column index {column_index} exceeds {num_columns} file columns",
                ),
            ));
        }
        Ok(())
    };
    // A compaction output holds the lineage next to every user column, and
    // decoding all their metadata to read one column would cost as much as
    // opening the file for a scan. Past a few columns, only the one read here
    // has its metadata fetched, by the same threshold the fragment reader uses.
    let live_columns = data_file
        .column_indices
        .iter()
        .filter(|column_index| **column_index >= 0)
        .count();
    versions::open_projected_reader(
        file_version,
        &projection,
        projection.column_indices.len().saturating_mul(4) < live_columns,
        || async {
            let metadata_index = FileReader::read_metadata_index(&file).await?;
            check_column_index(metadata_index.num_columns() as usize)?;
            let reader = ProjectedFileReader::try_open_with_metadata_index(
                io.clone(),
                path.clone(),
                Some(projection.clone()),
                Arc::<DecoderPlugins>::default(),
                Arc::new(metadata_index),
                &cache,
                options.clone(),
            )
            .await?;
            Ok(Some(reader))
        },
        || async {
            let metadata = FileReader::read_all_metadata(&file).await?;
            check_column_index(metadata.column_infos.len())?;
            ProjectedFileReader::try_open_with_file_metadata(
                io.clone(),
                path.clone(),
                Some(projection.clone()),
                Arc::<DecoderPlugins>::default(),
                Arc::new(metadata),
                &cache,
                options.clone(),
            )
            .await
        },
    )
    .await
}

/// Resolve one whole-column read into physical page ranges. Reading each range
/// separately lets the existing single-GET reader combine that page's decoder
/// metadata and data without bridging unrelated user columns.
fn aligned_page_ranges(
    column: &ColumnInfo,
    file_rows: u64,
    max_page_bytes: u64,
) -> Option<Vec<Range<usize>>> {
    if !column.buffer_offsets_and_sizes.is_empty() {
        return None;
    }
    let mut start = 0usize;
    let mut ranges = Vec::with_capacity(column.page_infos.len());
    for page in column.page_infos.iter() {
        let &[(header_start, header_size), (data_start, data_size)] =
            page.buffer_offsets_and_sizes.as_ref()
        else {
            return None;
        };
        if !matches!(&page.encoding, PageEncoding::Structural(layout) if matches!(layout.layout, Some(Layout::MiniBlockLayout(_))))
            || page.num_rows == 0
            || page.priority != start as u64
            || header_size == 0
            || data_size == 0
        {
            return None;
        }
        let padding = data_start.checked_sub(header_start.checked_add(header_size)?)?;
        let span = data_start
            .checked_add(data_size)?
            .checked_sub(header_start)?;
        if padding > ROW_ID_PAGE_MAX_PADDING || span > max_page_bytes {
            return None;
        }
        let end = start.checked_add(usize::try_from(page.num_rows).ok()?)?;
        ranges.push(start..end);
        start = end;
    }
    (start as u64 == file_rows).then_some(ranges)
}

fn admit_direct_page_decode(
    options: &mut FileReaderOptions,
    has_explicit_options: bool,
    ranges: Option<&[Range<usize>]>,
) -> bool {
    if has_explicit_options
        || !ranges.is_some_and(|ranges| {
            !ranges.is_empty()
                && ranges
                    .iter()
                    .all(|range| range.len() <= ROW_ID_DIRECT_PAGE_MAX_ROWS)
        })
    {
        return false;
    }
    options.decoder_config.inline_scheduling = Some(true);
    true
}

fn read_aligned_pages(
    reader: &FileReader,
    page_ranges: Vec<Range<usize>>,
    direct_projection: Option<ReaderProjection>,
) -> impl Stream<Item = Result<RecordBatch>> + '_ {
    stream::iter(page_ranges)
        .map(move |range| {
            let direct_projection = direct_projection.clone();
            async move {
                let filter = FilterExpression::no_filter();
                let params = ReadBatchParams::Range(range);
                if let Some(projection) = direct_projection {
                    let stream = reader
                        .read_stream_projected_with_inline_decode(
                            params,
                            READ_BATCH_ROWS,
                            2,
                            projection,
                            filter,
                        )
                        .await?;
                    Ok::<_, Error>(stream.and_then(cooperate_after_direct_decode).boxed())
                } else {
                    Ok(reader
                        .read_stream(params, READ_BATCH_ROWS, 2, filter)
                        .await?
                        .boxed())
                }
            }
        })
        .buffered(ROW_ID_PAGES_IN_FLIGHT)
        .try_flatten()
}

async fn cooperate_after_direct_decode(batch: RecordBatch) -> Result<RecordBatch> {
    // Direct batches can all be ready in this task's poll.
    tokio::task::consume_budget().await;
    Ok(batch)
}

async fn collect_spilled_values(
    mut batches: impl Stream<Item = Result<RecordBatch>> + Unpin,
    file_rows: u64,
    fragment: &Fragment,
    file_path: &str,
    field_id: i32,
    stage_ordered: bool,
) -> Result<DecodedLineage> {
    let mut staged = stage_ordered.then(|| RowIdBuffer::new(file_rows as usize));
    let mut values = if stage_ordered {
        Vec::new()
    } else {
        Vec::with_capacity(file_rows as usize)
    };
    let mut rows_read = 0usize;
    while let Some(batch) = batches.try_next().await? {
        let column = batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                Error::corrupt_file_named(
                    file_path,
                    format!("spilled row lineage column {field_id} is not UInt64"),
                )
            })?;
        // A null has no row id or version to stand for; the format requires a
        // value for every physical row.
        if column.null_count() > 0 {
            return Err(Error::corrupt_file_named(
                file_path,
                format!("spilled row lineage column {field_id} holds nulls"),
            ));
        }
        rows_read = rows_read.checked_add(column.len()).ok_or_else(|| {
            Error::corrupt_file_named(file_path, "spilled row lineage row count overflow")
        })?;
        if let Some(staged) = &mut staged {
            staged.append(column.values(), rows_read);
        } else {
            values.extend_from_slice(column.values());
        }
    }
    if let Some(physical_rows) = fragment.physical_rows
        && rows_read != physical_rows
    {
        return Err(Error::corrupt_file_named(
            file_path,
            format!(
                "spilled row lineage column {field_id} holds {} values for a fragment of {} \
                 physical rows",
                rows_read, physical_rows
            ),
        ));
    }

    match staged {
        Some(staged) => staged.finish(file_path).map(DecodedLineage::RowIds),
        None => Ok(DecodedLineage::Raw(values)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    use arrow_schema::Schema as ArrowSchema;
    use bytes::Bytes;
    use futures::future::BoxFuture;
    use lance_core::cache::LanceCache;
    use lance_core::deepsize::{Context, DeepSizeOf};
    use lance_core::utils::address::RowAddress;
    use lance_core::utils::deletion::DeletionVector;
    use lance_encoding::constants::{STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_MINIBLOCK};
    use lance_file::writer::FileWriterOptions;
    use lance_io::object_store::ObjectStore;
    use lance_io::traits::Reader;
    use lance_table::rowids::{FragmentRowIdIndex, RowIdIndex, segment::U64Segment};
    use object_store::path::Path;

    #[derive(Debug)]
    struct ReorderedPageReader {
        inner: Arc<dyn Reader>,
        first: Range<u64>,
        second: Range<u64>,
        second_ready: Arc<tokio::sync::Notify>,
        fail_second: Arc<AtomicBool>,
    }

    impl DeepSizeOf for ReorderedPageReader {
        fn deep_size_of_children(&self, context: &mut Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }

    impl Reader for ReorderedPageReader {
        fn path(&self) -> &Path {
            self.inner.path()
        }

        fn block_size(&self) -> usize {
            self.inner.block_size()
        }

        fn io_parallelism(&self) -> usize {
            self.inner.io_parallelism()
        }

        #[allow(deprecated)]
        fn size(&self) -> BoxFuture<'_, object_store::Result<usize>> {
            self.inner.size()
        }

        fn get_range(
            &self,
            range: Range<usize>,
        ) -> BoxFuture<'static, object_store::Result<Bytes>> {
            self.get_range_u64(range.start as u64..range.end as u64)
        }

        fn get_range_u64(
            &self,
            range: Range<u64>,
        ) -> BoxFuture<'static, object_store::Result<Bytes>> {
            let is_first = range == self.first;
            let is_second = range == self.second;
            let second_ready = self.second_ready.clone();
            let read = self.inner.get_range_u64(range);
            let reject = is_second && self.fail_second.load(Ordering::Relaxed);
            let path = self.path().to_string();
            async move {
                if is_first {
                    second_ready.notified().await;
                }
                let result = if reject {
                    Err(object_store::Error::NotFound {
                        path,
                        source: Box::new(std::io::Error::other("second row-ID page failed")),
                    })
                } else {
                    read.await
                };
                if is_second {
                    second_ready.notify_one();
                }
                result
            }
            .boxed()
        }

        fn get_all(&self) -> BoxFuture<'_, object_store::Result<Bytes>> {
            self.inner.get_all()
        }
    }

    async fn collect_row_id_batches(ids: &[u64]) -> Result<RowIdSequence> {
        let batches = ids.chunks(READ_BATCH_ROWS as usize).map(|batch| {
            let array: Arc<dyn Array> = Arc::new(UInt64Array::from(batch.to_vec()));
            Ok(RecordBatch::try_from_iter([(ROW_ID, array)]).unwrap())
        });
        let mut fragment = Fragment::new(7);
        fragment.physical_rows = Some(ids.len());
        collect_spilled_values(
            stream::iter(batches),
            ids.len() as u64,
            &fragment,
            "ordered-lineage.lance",
            ROW_ID_FIELD_ID,
            true,
        )
        .await
        .map(DecodedLineage::into_row_ids)
    }

    #[tokio::test]
    async fn staged_duplicate_fallback_retains_physical_offsets_for_pruning() {
        const ROWS: u32 = 2 * READ_BATCH_ROWS;
        let second_copy = READ_BATCH_ROWS;
        let duplicate = u64::from(second_copy - 1);
        let mut ids: Vec<_> = (0..u64::from(ROWS)).collect();
        ids[second_copy as usize] = duplicate;
        let mut inverted = ids.clone();
        inverted.swap(second_copy as usize + 1, second_copy as usize + 2);
        let mut sparse = ids.clone();
        *sparse.last_mut().unwrap() = 3_000_000;

        for (values, sorted) in [(sparse, true), (inverted, false)] {
            let sequence = Arc::new(collect_row_id_batches(&values).await.unwrap());
            assert!(sequence.iter().eq(values.iter().copied()));
            assert_eq!(
                matches!(sequence.segments(), [U64Segment::SortedArray(_)]),
                sorted
            );
            for (deletions, expected) in [
                // A single deletion does not prune the prepared source map.
                (second_copy..second_copy + 1, None),
                // With half the offsets deleted, only the first copy is live.
                (second_copy..ROWS, Some(second_copy - 1)),
            ] {
                let prune = deletions.len() >= (ROWS as usize).div_ceil(2);
                let vector = if prune {
                    deletions.collect::<DeletionVector>()
                } else {
                    DeletionVector::default()
                };
                let index = RowIdIndex::new(&[FragmentRowIdIndex {
                    fragment_id: 7,
                    row_id_sequence: sequence.clone(),
                    deletion_vector: Arc::new(vector),
                }]);
                let address = index.and_then(|index| index.get(duplicate));
                if let Some(offset) = expected {
                    assert_eq!(
                        address.unwrap(),
                        Some(RowAddress::new_from_parts(7, offset))
                    );
                } else {
                    let error = address.unwrap_err();
                    assert!(matches!(error, Error::Internal { .. }));
                    assert!(error.to_string().contains("multiple physical positions"));
                }
            }
        }

        let below_count: Vec<_> = (0..duplicate)
            .chain(duplicate..duplicate + 1)
            .chain(duplicate..u64::from(ROWS) - 1)
            .collect();
        for invalid in [ids, below_count] {
            assert_eq!(invalid.len(), ROWS as usize);
            let error = collect_row_id_batches(&invalid).await.unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("stable row id 65535 has multiple physical positions"),
                "{error}"
            );
        }
    }

    #[test]
    fn direct_decode_requires_default_options_and_bounded_pages() {
        let mut options = FileReaderOptions::default();
        let ranges = [
            0..ROW_ID_DIRECT_PAGE_MAX_ROWS,
            ROW_ID_DIRECT_PAGE_MAX_ROWS..2 * ROW_ID_DIRECT_PAGE_MAX_ROWS + 1,
        ];
        assert!(!admit_direct_page_decode(&mut options, false, None));
        assert!(!admit_direct_page_decode(&mut options, false, Some(&[])));
        assert!(!admit_direct_page_decode(
            &mut options,
            true,
            Some(&ranges[..1])
        ));
        assert!(!admit_direct_page_decode(
            &mut options,
            false,
            Some(&ranges)
        ));
        assert_eq!(options.decoder_config.inline_scheduling, None);
        assert!(admit_direct_page_decode(
            &mut options,
            false,
            Some(&ranges[..1])
        ));
        assert_eq!(options.decoder_config.inline_scheduling, Some(true));
    }

    #[tokio::test]
    async fn ready_direct_batches_yield_to_other_tasks() {
        let other_ran = Arc::new(AtomicBool::new(false));
        let task_flag = other_ran.clone();
        let other = tokio::spawn(async move { task_flag.store(true, Ordering::Relaxed) });
        let schema = Arc::new(ArrowSchema::empty());
        let batches = stream::repeat_with(|| Ok(RecordBatch::new_empty(schema.clone())))
            .take(512)
            .and_then(cooperate_after_direct_decode);
        assert_eq!(batches.try_collect::<Vec<_>>().await.unwrap().len(), 512);
        assert!(other_ran.load(Ordering::Relaxed));
        other.await.unwrap();
    }

    #[rstest::rstest]
    #[case::tasks(false)]
    #[case::direct(true)]
    #[tokio::test]
    async fn aligned_row_id_pages_read_one_range_per_page(#[case] direct: bool) {
        const PAGE_ROWS: usize = 4_096;
        let (store, _) = ObjectStore::from_uri("memory://").await.unwrap();
        let path = Path::from("spilled-row-ids.lance");
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new(ROW_ID, DataType::UInt64, false).with_metadata(
                [(
                    STRUCTURAL_ENCODING_META_KEY.into(),
                    STRUCTURAL_ENCODING_MINIBLOCK.into(),
                )]
                .into_iter()
                .collect(),
            ),
        ]));
        let schema = Schema::try_from(arrow_schema.as_ref()).unwrap();
        let mut writer = versions::create_writer(
            ConcreteFileVersion::V2_2,
            store.create(&path).await.unwrap(),
            schema.clone(),
            FileWriterOptions::default(),
        )
        .unwrap();
        let ids: Vec<u64> = (0..(3 * PAGE_ROWS) as u64)
            .map(|offset| offset.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        let (pages, remainder) = ids.as_chunks::<PAGE_ROWS>();
        assert!(remainder.is_empty());
        for page in pages {
            writer.prepare_for_flush();
            let batch = RecordBatch::try_new(
                arrow_schema.clone(),
                vec![Arc::new(UInt64Array::from(page.to_vec()))],
            )
            .unwrap();
            writer.write_batch(&batch).await.unwrap();
        }
        writer.finish().await.unwrap();

        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let file = scheduler.open_file_for_ranges(&path).await.unwrap();
        let metadata = Arc::new(FileReader::read_all_metadata(&file).await.unwrap());
        let column = &metadata.column_infos[0];
        let ranges = aligned_page_ranges(column, metadata.num_rows, ROW_ID_PAGE_MAX_BYTES).unwrap();
        assert_eq!(
            ranges,
            vec![
                0..PAGE_ROWS,
                PAGE_ROWS..2 * PAGE_ROWS,
                2 * PAGE_ROWS..3 * PAGE_ROWS
            ]
        );
        assert!(aligned_page_ranges(column, metadata.num_rows, 1).is_none());
        assert!(
            aligned_page_ranges(column, metadata.num_rows + 1, ROW_ID_PAGE_MAX_BYTES).is_none()
        );
        let expected_ranges: Vec<_> = column
            .page_infos
            .iter()
            .map(|page| {
                let buffers = &page.buffer_offsets_and_sizes;
                buffers[0].0..buffers[1].0 + buffers[1].1
            })
            .collect();
        let fail_second_page = Arc::new(AtomicBool::new(false));
        let file = if direct {
            scheduler.open_reader(Arc::new(ReorderedPageReader {
                inner: file.reader().clone(),
                first: expected_ranges[0].clone(),
                second: expected_ranges[1].clone(),
                second_ready: Arc::new(tokio::sync::Notify::new()),
                fail_second: fail_second_page.clone(),
            }))
        } else {
            file
        };
        let projection = ReaderProjection {
            schema: Arc::new(schema),
            column_indices: vec![0],
        };
        let mut options = FileReaderOptions::default();
        assert_eq!(
            admit_direct_page_decode(&mut options, !direct, Some(&ranges)),
            direct
        );
        let reader = FileReader::try_open_with_file_metadata(
            Arc::new(LanceEncodingsIo::new(file)),
            path,
            Some(projection.clone()),
            Arc::default(),
            metadata,
            &LanceCache::no_cache(),
            options,
        )
        .await
        .unwrap();
        store.io_tracker().incremental_stats();
        let mut fragment = Fragment::new(0);
        fragment.physical_rows = Some(ids.len());
        let direct_projection = direct.then_some(projection);
        let read = || {
            collect_spilled_values(
                read_aligned_pages(&reader, ranges.clone(), direct_projection.clone()).boxed(),
                reader.num_rows(),
                &fragment,
                "spilled-row-ids.lance",
                ROW_ID_FIELD_ID,
                false,
            )
        };
        let actual = tokio::time::timeout(std::time::Duration::from_secs(5), read())
            .await
            .expect("aligned page reads timed out")
            .unwrap();
        assert_eq!(actual.into_raw(), ids);
        let mut actual_ranges = store
            .io_tracker()
            .incremental_stats()
            .requests
            .into_iter()
            .filter_map(|request| request.range)
            .collect::<Vec<_>>();
        actual_ranges.sort_unstable_by_key(|range| range.start);
        assert_eq!(actual_ranges, expected_ranges);

        if direct {
            fail_second_page.store(true, Ordering::Relaxed);
            let error = read().await.err().unwrap();
            assert!(matches!(error, Error::NotFound { .. }), "{error:?}");
            fail_second_page.store(false, Ordering::Relaxed);
        }

        let mut interrupted =
            read_aligned_pages(&reader, ranges.clone(), direct_projection.clone()).boxed();
        assert_eq!(
            interrupted.try_next().await.unwrap().unwrap().num_rows(),
            PAGE_ROWS
        );
        drop(interrupted);
        let retried = collect_spilled_values(
            read_aligned_pages(&reader, ranges, direct_projection).boxed(),
            reader.num_rows(),
            &fragment,
            "spilled-row-ids.lance",
            ROW_ID_FIELD_ID,
            false,
        )
        .await
        .unwrap();
        assert_eq!(retried.into_raw(), ids);
    }
}
