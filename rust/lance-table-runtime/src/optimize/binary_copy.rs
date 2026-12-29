// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::fragment::generate_random_filename;
use crate::{Table, WriteParams, WriteSeedHook};
use bytes::Bytes;
use lance_core::datatypes::Schema;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use lance_encoding::decoder::{ColumnInfo, PageInfo as DecPageInfo};
use lance_file::reader::CachedFileMetadata;
use lance_file::version::ConcreteFileVersion;
use lance_file::versions as file_versions;
use lance_file::writer::{FileWriter, FileWriterOptions};
use lance_io::scheduler::FileScheduler;
use lance_table::format::index_seed::SEED_META_KEY_PREFIX;
use lance_table::format::{DataFile, Fragment};

use super::budget::ConstrainedCompactionPolicy;
use super::io_pool::CompactionIoPool;

pub(super) mod pipeline;
pub(super) mod preflight;
pub(super) mod seed_carry;
mod writer;
use seed_carry::OutputSeed;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

pub(super) struct BinaryCopyInput {
    pub(super) scheduler: FileScheduler,
    pub(super) metadata: CachedFileMetadata,
}

impl BinaryCopyInput {
    pub(super) async fn open(
        dataset: &Table,
        file: &DataFile,
        io_pool: &CompactionIoPool,
        base_priority: u64,
    ) -> Result<Self> {
        let (scheduler, metadata) = io_pool.open_data_file(dataset, file, base_priority).await?;
        Ok(Self {
            scheduler,
            metadata,
        })
    }
}

/// Preflight and copy visit the same borrowed files in order. Keep the reader
/// with its metadata so a later open cannot pair a different object with it.
pub(super) struct BinaryCopyInputs<'a> {
    pub(super) fragments: &'a [Fragment],
    pub(super) buffered: VecDeque<(&'a DataFile, BinaryCopyInput)>,
    remaining_bytes: usize,
    pub(super) io_pool: Arc<CompactionIoPool>,
}

impl<'a> BinaryCopyInputs<'a> {
    pub(super) fn new(
        fragments: &'a [Fragment],
        budget: usize,
        io_pool: Arc<CompactionIoPool>,
    ) -> Self {
        Self {
            fragments,
            buffered: VecDeque::new(),
            remaining_bytes: budget.min(1024 * 1024),
            io_pool,
        }
    }

    pub(super) fn retain(&mut self, file: &'a DataFile, input: BinaryCopyInput) {
        // Each retained reader also keeps a scan scheduler alive. Bound both
        // their count and the estimated bytes per task, independent of fan-in.
        const MAX_READERS: usize = 16;
        let size = input.metadata.file_size_bytes;
        // open_with_size_u64 buffers a complete object up to one block.
        // A ranged reader could fetch pages from a later object generation.
        if self.buffered.len() >= MAX_READERS
            || size > self.remaining_bytes as u64
            || size > input.scheduler.block_size()
        {
            return;
        }
        // The whole GET body can be larger than the cached file size.
        let bytes = input
            .scheduler
            .reader()
            .deep_size_of()
            .saturating_add(input.metadata.deep_size_of());
        if bytes <= self.remaining_bytes {
            self.remaining_bytes -= bytes;
            self.buffered.push_back((file, input));
        }
    }
}

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy)]
pub struct BinaryCopyColBufferStats {
    pub read_calls: usize,
    pub max_ranges_per_call: usize,
    pub max_bytes_per_call: u64,
}

#[cfg(test)]
tokio::task_local! {
    static TEST_BINARY_COPY_COL_BUFFER_STATS: Arc<std::sync::Mutex<BinaryCopyColBufferStats>>;
}

#[cfg(test)]
pub async fn with_binary_copy_col_buffer_stats<F, T>(fut: F) -> (T, BinaryCopyColBufferStats)
where
    F: std::future::Future<Output = T>,
{
    let stats = Arc::new(std::sync::Mutex::new(BinaryCopyColBufferStats::default()));
    let out = TEST_BINARY_COPY_COL_BUFFER_STATS
        .scope(stats.clone(), fut)
        .await;
    let snapshot = *stats
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    (out, snapshot)
}

#[cfg(test)]
pub(super) fn record_test_binary_copy_col_buffer_read(ranges: usize, bytes: u64) {
    let _ = TEST_BINARY_COPY_COL_BUFFER_STATS.try_with(|stats| {
        let mut guard = stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.read_calls += 1;
        guard.max_ranges_per_call = guard.max_ranges_per_call.max(ranges);
        guard.max_bytes_per_call = guard.max_bytes_per_call.max(bytes);
    });
}

pub(super) async fn read_page_batch(
    scheduler: &FileScheduler,
    ranges: Vec<Range<u64>>,
) -> Result<Vec<Bytes>> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    if ranges.is_sorted_by_key(|range| range.start) {
        return scheduler.submit_request(ranges, 0).await;
    }

    // Page buffers are listed by encoding role. A tail buffer can sit after
    // its data buffer, so submit by file offset and restore the page order.
    let expected = ranges.len();
    let mut order = (0..expected).collect::<Vec<_>>();
    order.sort_unstable_by_key(|&index| (ranges[index].start, index));
    let requests = order.iter().map(|&index| ranges[index].clone()).collect();
    let buffers = scheduler.submit_request(requests, 0).await?;
    if buffers.len() != expected {
        return Err(Error::io(format!(
            "binary copy: input at '{}' returned {} page buffers, expected {expected}",
            scheduler.reader().path(),
            buffers.len(),
        )));
    }
    let mut restored = vec![Bytes::new(); expected];
    for (index, buffer) in order.into_iter().zip(buffers) {
        restored[index] = buffer;
    }
    Ok(restored)
}

pub(super) async fn init_writer_if_necessary(
    dataset: &Table,
    version: ConcreteFileVersion,
    current_writer: &mut Option<FileWriter>,
    current_filename: &mut Option<String>,
) -> Result<bool> {
    if current_writer.is_none() {
        let filename = format!("{}.lance", generate_random_filename());
        let path = dataset.data_dir().join(filename.as_str());
        let object_writer = dataset.state.storage.create(&path).await?;
        *current_writer = Some(file_versions::create_lazy_writer(
            version,
            object_writer,
            FileWriterOptions::default(),
        )?);
        *current_filename = Some(filename);
        return Ok(true);
    }
    Ok(false)
}

/// Finalize the current output file and return it as a single [Fragment].
/// - Ensures an output writer / filename is present (creates a new file if needed).
/// - Converts the in-memory `col_pages` / `col_buffers` into `ColumnInfo` metadata, draining them.
/// - Lets the exact file version normalize copied column metadata.
/// - Writes the Lance footer via [flush_footer] and registers the resulting [DataFile] in a [Fragment].
///
/// PAY ATTENTION current function will:
/// - Takes (`Option::take`) the current writer and filename.
/// - Drains `col_pages` and `col_buffers` for all columns.
#[allow(clippy::too_many_arguments)]
pub(super) async fn finalize_current_output_file(
    schema: &Schema,
    version: ConcreteFileVersion,
    current_writer: &mut Option<FileWriter>,
    current_filename: &mut Option<String>,
    current_page_table: &[ColumnInfo],
    col_pages: &mut [Vec<DecPageInfo>],
    col_buffers: &mut [Vec<(u64, u64)>],
    total_rows_in_current: u64,
    seeds: Vec<OutputSeed>,
) -> Result<Fragment> {
    let mut final_cols: Vec<Arc<ColumnInfo>> = Vec::with_capacity(current_page_table.len());
    for (i, column_info) in current_page_table.iter().enumerate() {
        let mut pages_vec = std::mem::take(&mut col_pages[i]);
        file_versions::finalize_external_metadata_column(
            version,
            schema,
            i,
            &mut pages_vec,
            total_rows_in_current,
        )?;
        let pages_arc = Arc::from(pages_vec.into_boxed_slice());
        let buffers_vec = std::mem::take(&mut col_buffers[i]);
        final_cols.push(Arc::new(ColumnInfo::new(
            column_info.index,
            pages_arc,
            buffers_vec,
            column_info.encoding.clone(),
        )));
    }
    let mut writer = current_writer
        .take()
        .ok_or_else(|| Error::internal("binary copy output writer was not initialized"))?;
    flush_footer(
        &mut writer,
        schema,
        &final_cols,
        total_rows_in_current,
        seeds,
    )
    .await?;

    // Register the newly closed output file as a fragment data file
    let mut fragment = Fragment::new(0);
    let (field_ids, field_column_indices) = file_versions::data_file_columns(version, schema);
    let filename = current_filename
        .take()
        .ok_or_else(|| Error::internal("binary copy output filename was not initialized"))?;
    let mut data_file = DataFile::new_unstarted(filename, version);
    data_file.fields = field_ids.into();
    data_file.column_indices = field_column_indices.into();
    fragment.files.push(data_file);
    fragment.physical_rows = Some(total_rows_in_current as usize);
    Ok(fragment)
}

/// Rewrite the files in a single task using binary copy semantics.
///
/// Flow overview (per task):
/// fragments
///   └── data files
///         └── columns
///               └── pages (batched reads) -> aligned writes -> page metadata
///         └── column buffers -> aligned writes -> buffer metadata
///   └── flush when target rows reached -> write footer -> fragment metadata
///   └── final flush for remaining rows
///
/// Behavior highlights:
/// - Assumes all input files share the same Lance file version.
/// - Preserves stable row ids by concatenating row-id sequences when enabled.
/// - Delegates physical-column mapping and copied metadata normalization to the exact file version.
/// - Flushes an output file once `max_rows_per_file` rows are accumulated, then repeats.
///
/// Parameters:
/// - `dataset`: target dataset (for storage/config and schema).
/// - `inputs`: validated fragments and any fully buffered source files.
/// - `params`: write parameters (uses `max_rows_per_file`).
/// - `read_batch_bytes_opt`: optional I/O batch size when coalescing page reads.
#[allow(clippy::too_many_arguments)]
pub(super) async fn rewrite_files_binary_copy(
    version: ConcreteFileVersion,
    dataset: &Table,
    inputs: BinaryCopyInputs<'_>,
    params: &WriteParams,
    read_batch_bytes_opt: Option<usize>,
    col_buffer_batch_bytes_opt: Option<usize>,
    seed_hook: Option<&dyn WriteSeedHook>,
    constrained_policy: Option<ConstrainedCompactionPolicy>,
) -> Result<Vec<Fragment>> {
    Box::pin(pipeline::run_binary_copy_pipeline(
        version,
        dataset,
        inputs,
        params,
        read_batch_bytes_opt,
        col_buffer_batch_bytes_opt,
        seed_hook,
        constrained_policy,
    ))
    .await
}

/// Finalizes a compacted data file by writing the Lance footer via `FileWriter`.
///
/// This function does not manually craft the footer. Instead it:
/// - Pads the current `ObjectWriter` position to a 64‑byte boundary (required for v2_1+ readers).
/// - Initializes the active `FileWriter` from the collected column metadata.
/// - Calls `FileWriter::finish()` to emit column metadata, offset tables, global buffers
///   (schema descriptor), version, and to close the writer.
///
/// Preconditions:
/// - All page data and column‑level buffers referenced by `final_cols` have already been written
///   to `writer`; otherwise offsets in the footer will be invalid.
///
async fn flush_footer(
    writer: &mut FileWriter,
    schema: &Schema,
    final_cols: &[Arc<ColumnInfo>],
    total_rows_in_current: u64,
    seeds: Vec<OutputSeed>,
) -> Result<()> {
    writer.write_external_buffer(&[]).await?;
    writer.initialize_with_external_columns(schema.clone(), final_cols, total_rows_in_current)?;
    // The carried seeds become the output's own global buffers, referenced by
    // freshly assigned indexes; input buffer numbers never leak through.
    for seed in seeds {
        let buf_index = writer.add_global_buffer(seed.bytes).await?;
        writer.add_schema_metadata(
            format!("{SEED_META_KEY_PREFIX}{}", seed.column_name),
            format!("{}:{}", buf_index, seed.rows_per_zone),
        );
    }
    writer.finish().await?;
    Ok(())
}
