// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Same-task byte-budgeted read-ahead pipeline for binary-copy compaction.
//!
//! Drives `prefetch_driver` and `writer_consumer` on the same Tokio task via
//! `futures::try_join!` so `tokio::task_local!` telemetry stays intact while
//! overlapping byte-budgeted reads with sequential file writes.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use futures::StreamExt;
use futures::stream::FuturesOrdered;
use lance_core::datatypes::{FieldId, Schema};
use lance_core::{Error, Result};
use lance_encoding::decoder::ColumnInfo;
use lance_file::reader::CachedFileMetadata;
use lance_file::version::ConcreteFileVersion;
use lance_file::versions as file_versions;
use lance_io::scheduler::FileScheduler;
use lance_table::format::{DataFile, Fragment};
use prost::Message;
use prost_types::Any;
use tokio::sync::mpsc;

use super::seed_carry::{self, SourceSeeds};
use super::writer::WriterState;
use super::{BinaryCopyInput, BinaryCopyInputs, read_page_batch};
use crate::optimize::budget::ConstrainedCompactionPolicy;
use crate::optimize::io_pool::{ByteBudget, ByteBudgetGuard, CompactionIoPool};
use crate::write::cleanup_data_fragments;
use crate::{Table, WriteParams, WriteSeedHook};

const DEFAULT_READ_BATCH_BYTES: u64 = 16 * 1024 * 1024;
const MIN_PIPELINE_BATCH_BYTES: u64 = 64 * 1024;
const MAX_OPEN_LOOKAHEAD: usize = 8;
const MAX_OPEN_LOOKAHEAD_MEMORY_BYTES: usize = 8 * 1024 * 1024;
const MAX_PREFETCH_SLOTS: usize = 32;
const MAX_PREFETCH_BYTE_BUDGET: u64 = 32 * 1024 * 1024;
const MIN_BLOCK_SIZE_FLOOR: usize = 64 * 1024;
const PIPELINE_CHANNEL_DEPTH: usize = 2;

pub(super) struct CopyContext<'d> {
    pub(super) version: ConcreteFileVersion,
    pub(super) dataset: &'d Table,
    pub(super) schema: Schema,
    read_batch_bytes: u64,
    col_buffer_batch_limit: Option<u64>,
    pub(super) max_rows_per_file: u64,
    pub(super) carry_v1_seeds: bool,
    pub(super) index_rows_per_zone: HashMap<FieldId, u64>,
    pub(super) unindexed_rows_per_zone: u64,
    io_pool: Arc<CompactionIoPool>,
}

pub(super) struct PageBatchSpec {
    pub(super) col_idx: usize,
    pub(super) col_info: Arc<ColumnInfo>,
    pub(super) page_start: usize,
    pub(super) buffer_counts: Vec<usize>,
}

pub(super) struct ColBufSpec {
    pub(super) col_idx: usize,
    pub(super) col_info: Arc<ColumnInfo>,
    pub(super) buf_start: usize,
    pub(super) buf_end: usize,
}

enum PendingWork<'a> {
    StartFile(Vec<Arc<ColumnInfo>>),
    PageBatch {
        scheduler: FileScheduler,
        spec: PageBatchSpec,
        ranges: Vec<Range<u64>>,
        batch_bytes: u64,
    },
    ColumnBufferBatch {
        scheduler: FileScheduler,
        spec: ColBufSpec,
        ranges: Vec<Range<u64>>,
        batch_bytes: u64,
    },
    FileSeeds {
        scheduler: FileScheduler,
        metadata: CachedFileMetadata,
        data_file: &'a DataFile,
        priority: u64,
        est_bytes: u64,
    },
}

impl PendingWork<'_> {
    fn budget_bytes(&self) -> Option<u64> {
        match self {
            Self::StartFile(_) => None,
            Self::PageBatch { batch_bytes, .. } | Self::ColumnBufferBatch { batch_bytes, .. } => {
                Some(*batch_bytes)
            }
            Self::FileSeeds { est_bytes, .. } => (*est_bytes > 0).then_some(*est_bytes),
        }
    }
}

pub(super) enum FetchedUnit {
    StartFile(Vec<Arc<ColumnInfo>>),
    PageBatch(PageBatchSpec, Vec<Bytes>, Option<ByteBudgetGuard>),
    ColumnBufferBatch(ColBufSpec, Vec<Bytes>, Option<ByteBudgetGuard>),
    FileSeeds(SourceSeeds, u64, Option<ByteBudgetGuard>),
}

async fn fetch_unit(work: PendingWork<'_>, guard: Option<ByteBudgetGuard>) -> Result<FetchedUnit> {
    match work {
        PendingWork::StartFile(column_infos) => Ok(FetchedUnit::StartFile(column_infos)),
        PendingWork::PageBatch {
            scheduler,
            spec,
            ranges,
            ..
        } => Ok(FetchedUnit::PageBatch(
            spec,
            read_page_batch(&scheduler, ranges).await?,
            guard,
        )),
        PendingWork::ColumnBufferBatch {
            scheduler,
            spec,
            ranges,
            batch_bytes,
        } => {
            let buffers = if ranges.is_empty() {
                Vec::new()
            } else {
                #[cfg(test)]
                super::record_test_binary_copy_col_buffer_read(ranges.len(), batch_bytes);
                let _ = batch_bytes;
                read_page_batch(&scheduler, ranges).await?
            };
            Ok(FetchedUnit::ColumnBufferBatch(spec, buffers, guard))
        }
        PendingWork::FileSeeds {
            scheduler,
            metadata,
            data_file,
            priority,
            ..
        } => {
            // Re-validate seeds in copy phase so object replacement on ranged
            // files cannot proceed blind. Give seeds a strictly lower urgency
            // than the same file's column reads.
            let num_rows = metadata.num_rows;
            let seed_scheduler = scheduler.with_priority(priority);
            let seeds =
                seed_carry::extract_source_seeds(&metadata, &seed_scheduler, data_file).await?;
            Ok(FetchedUnit::FileSeeds(seeds, num_rows, guard))
        }
    }
}

// Construct ranges only as the consumer asks for another batch. Bound
// metadata even when empty pages or buffers cost no payload bytes.
const MAX_BATCH_ITEMS: usize = 1024;

fn column_batches<'a>(
    scheduler: FileScheduler,
    col_idx: usize,
    col_info: Arc<ColumnInfo>,
    read_batch_bytes: u64,
    col_buffer_batch_limit: Option<u64>,
) -> impl Iterator<Item = PendingWork<'a>> {
    let mut page_index = 0usize;
    let mut buffer_index = 0usize;
    std::iter::from_fn(move || {
        if page_index < col_info.page_infos.len() {
            let page_start = page_index;
            let mut ranges: Vec<Range<u64>> = Vec::new();
            let mut buffer_counts: Vec<usize> = Vec::new();
            let mut batch_bytes: u64 = 0;
            for current_page in col_info.page_infos[page_index..]
                .iter()
                .take(MAX_BATCH_ITEMS)
            {
                let page_bytes: u64 = current_page
                    .buffer_offsets_and_sizes
                    .iter()
                    .map(|(_, size)| *size)
                    .sum();
                if page_index > page_start && batch_bytes + page_bytes > read_batch_bytes {
                    break;
                }
                buffer_counts.push(current_page.buffer_offsets_and_sizes.len());
                for (offset, size) in current_page.buffer_offsets_and_sizes.iter() {
                    if *size > 0 {
                        ranges.push((*offset)..(*offset + *size));
                    }
                }
                batch_bytes += page_bytes;
                page_index += 1;
            }
            return Some(PendingWork::PageBatch {
                scheduler: scheduler.clone(),
                spec: PageBatchSpec {
                    col_idx,
                    col_info: col_info.clone(),
                    page_start,
                    buffer_counts,
                },
                ranges,
                batch_bytes,
            });
        }

        if buffer_index < col_info.buffer_offsets_and_sizes.len() {
            let buf_start = buffer_index;
            let mut ranges: Vec<Range<u64>> = Vec::new();
            let mut batch_bytes: u64 = 0;
            for (batch_buffers, (offset, size)) in col_info.buffer_offsets_and_sizes[buffer_index..]
                .iter()
                .take(MAX_BATCH_ITEMS)
                .enumerate()
            {
                let would_exceed = col_buffer_batch_limit.is_some_and(|limit| {
                    batch_buffers > 0 && batch_bytes.saturating_add(*size) > limit
                });
                if would_exceed {
                    break;
                }
                if *size > 0 {
                    ranges.push((*offset)..(*offset + *size));
                }
                batch_bytes = batch_bytes.saturating_add(*size);
                buffer_index += 1;
            }
            return Some(PendingWork::ColumnBufferBatch {
                scheduler: scheduler.clone(),
                spec: ColBufSpec {
                    col_idx,
                    col_info: col_info.clone(),
                    buf_start,
                    buf_end: buffer_index,
                },
                ranges,
                batch_bytes,
            });
        }
        None
    })
}

#[cfg(test)]
pub(in crate::optimize) fn check_column_batch_planning(scheduler: FileScheduler) {
    let info = Arc::new(ColumnInfo::new(
        0,
        Arc::from([]),
        vec![(0, 1); MAX_BATCH_ITEMS + 1],
        Default::default(),
    ));
    let mut batches = column_batches(scheduler.clone(), 0, info.clone(), 1, Some(1));
    let first = batches.next().unwrap();
    // Only the fixture, cursor and current batch should own the metadata.
    assert!(Arc::strong_count(&info) <= 3);
    assert_eq!(first.budget_bytes(), Some(1));
    assert_eq!(batches.count(), MAX_BATCH_ITEMS);

    // Even a zero-byte column must not accumulate unlimited buffer metadata.
    let empty = Arc::new(ColumnInfo::new(
        0,
        Arc::from([]),
        vec![(0, 0); MAX_BATCH_ITEMS + 1],
        Default::default(),
    ));
    assert_eq!(column_batches(scheduler, 0, empty, 1, None).count(), 2);
}

async fn plan_file_work<'a>(
    ctx: &CopyContext<'_>,
    file_idx: usize,
    data_file: &'a DataFile,
    input: BinaryCopyInput,
    producer_rows: &mut u64,
    producer_baseline_encodings: &mut Vec<Vec<u8>>,
    col_has_pages: &mut [bool],
) -> Result<impl Iterator<Item = PendingWork<'a>> + use<'a>> {
    let BinaryCopyInput {
        scheduler,
        metadata,
    } = input;
    let src_column_infos = metadata.column_infos.clone();
    if producer_baseline_encodings.is_empty() {
        *producer_baseline_encodings = src_column_infos
            .iter()
            .map(|ci| Ok(Any::from_msg(&ci.encoding)?.encode_to_vec()))
            .collect::<Result<Vec<_>>>()?;
    }

    let mut columns = Vec::new();
    for (col_idx, col_info) in src_column_infos.iter().enumerate() {
        let mut should_copy = false;
        file_versions::copy_external_metadata_column(
            ctx.version,
            &ctx.schema,
            col_idx,
            col_has_pages[col_idx],
            || {
                should_copy = true;
                std::future::ready(Ok(()))
            },
        )
        .await?;
        if should_copy {
            if !col_info.buffer_offsets_and_sizes.is_empty() {
                let src_col_encoding_bytes = Any::from_msg(&col_info.encoding)?.encode_to_vec();
                if src_col_encoding_bytes != producer_baseline_encodings[col_idx] {
                    return Err(Error::execution(format!(
                        "binary copy: The ColumnEncoding of column {} is incompatible with the first file, \
                making it impossible to safely concatenate buffers",
                        col_idx
                    )));
                }
            }
            columns.push((col_idx, col_info.clone()));
            if !col_info.page_infos.is_empty() {
                col_has_pages[col_idx] = true;
            }
        }
    }

    let est_seed_bytes: u64 = metadata
        .file_buffers
        .iter()
        .skip(1)
        .map(|buf| buf.size)
        .sum();
    let seed_priority = (file_idx as u64).saturating_mul(2).saturating_add(1);
    let num_rows = metadata.num_rows;
    let seeds = PendingWork::FileSeeds {
        scheduler: scheduler.clone(),
        metadata,
        data_file,
        priority: seed_priority,
        est_bytes: est_seed_bytes,
    };

    *producer_rows += num_rows;
    if *producer_rows >= ctx.max_rows_per_file {
        *producer_rows = 0;
        producer_baseline_encodings.clear();
        col_has_pages.fill(false);
    }
    let read_limit = ctx.read_batch_bytes;
    let buffer_limit = ctx.col_buffer_batch_limit;
    let batches = columns.into_iter().flat_map(move |(idx, info)| {
        column_batches(scheduler.clone(), idx, info, read_limit, buffer_limit)
    });
    Ok(std::iter::once(PendingWork::StartFile(src_column_infos))
        .chain(batches)
        .chain(std::iter::once(seeds)))
}

async fn open_one_copy_input<'a>(
    dataset: &Table,
    io_pool: &CompactionIoPool,
    idx: usize,
    df: &'a DataFile,
    prebuffered: Option<BinaryCopyInput>,
) -> Result<(usize, &'a DataFile, BinaryCopyInput)> {
    match prebuffered {
        Some(input) => Ok((idx, df, input)),
        None => {
            let base_priority = (idx as u64).saturating_mul(2);
            let input = BinaryCopyInput::open(dataset, df, io_pool, base_priority).await?;
            Ok((idx, df, input))
        }
    }
}

async fn run_synchronous(
    ctx: &CopyContext<'_>,
    open_items: Vec<(usize, &DataFile, Option<BinaryCopyInput>)>,
    column_count: usize,
    out: &mut Vec<Fragment>,
) -> Result<()> {
    let mut writer = WriterState::new(ctx, out, column_count);
    let mut producer_rows = 0u64;
    let mut producer_baseline_encodings = Vec::new();
    let mut col_has_pages = vec![false; column_count];

    for (idx, df, prebuffered) in open_items {
        let (file_idx, df, input) =
            open_one_copy_input(ctx.dataset, &ctx.io_pool, idx, df, prebuffered).await?;
        let work_items = plan_file_work(
            ctx,
            file_idx,
            df,
            input,
            &mut producer_rows,
            &mut producer_baseline_encodings,
            &mut col_has_pages,
        )
        .await?;
        for work in work_items {
            let unit = fetch_unit(work, None).await?;
            writer.apply_unit(unit).await?;
        }
    }
    writer.finish().await
}

async fn next_open<T>(
    opens: &mut (impl futures::Stream<Item = T> + Unpin),
    reads: &mut (impl futures::Stream<Item = Result<FetchedUnit>> + Unpin),
    tx: &mpsc::Sender<FetchedUnit>,
) -> Result<Option<T>> {
    // A later footer may need bytes held by an earlier page response.
    // Keep consuming ordered reads so the scheduler can refund those bytes.
    loop {
        tokio::select! {
            biased;
            opened = opens.next() => return Ok(opened),
            Some(unit) = reads.next() => {
                if tx.send(unit?).await.is_err() {
                    return Ok(None);
                }
            }
        }
    }
}

async fn run_pipelined(
    ctx: &CopyContext<'_>,
    open_items: Vec<(usize, &DataFile, Option<BinaryCopyInput>)>,
    column_count: usize,
    open_lookahead: usize,
    prefetch_slots: usize,
    out: &mut Vec<Fragment>,
) -> Result<()> {
    let prefetch_byte_budget = ctx
        .read_batch_bytes
        .saturating_mul(2)
        .min(MAX_PREFETCH_BYTE_BUDGET);
    let byte_budget = ByteBudget::new(prefetch_byte_budget);
    let (tx, mut rx) = mpsc::channel::<FetchedUnit>(PIPELINE_CHANNEL_DEPTH);

    let prefetch_driver = async {
        let mut items = open_items.into_iter();
        let opens = std::iter::from_fn(|| {
            let (idx, df, prebuffered) = items.next()?;
            Some(open_one_copy_input(
                ctx.dataset,
                &ctx.io_pool,
                idx,
                df,
                prebuffered,
            ))
        });
        let mut open_stream = futures::stream::iter(opens).buffered(open_lookahead);
        let mut in_flight = FuturesOrdered::new();
        let mut producer_rows = 0u64;
        let mut producer_baseline_encodings = Vec::new();
        let mut col_has_pages = vec![false; column_count];

        while let Some(opened) = next_open(&mut open_stream, &mut in_flight, &tx).await? {
            let (file_idx, df, input) = opened?;
            let work_items = plan_file_work(
                ctx,
                file_idx,
                df,
                input,
                &mut producer_rows,
                &mut producer_baseline_encodings,
                &mut col_has_pages,
            )
            .await?;
            for work in work_items {
                if in_flight.len() >= prefetch_slots
                    && let Some(unit) = in_flight.next().await
                    && tx.send(unit?).await.is_err()
                {
                    return Ok(());
                }
                let guard = match work.budget_bytes() {
                    None => None,
                    Some(bytes) => loop {
                        if let Some(guard) = byte_budget.try_acquire(bytes) {
                            break Some(guard);
                        }
                        if let Some(unit) = in_flight.next().await {
                            if tx.send(unit?).await.is_err() {
                                return Ok(());
                            }
                        } else {
                            break Some(byte_budget.acquire(bytes).await?);
                        }
                    },
                };
                in_flight.push_back(fetch_unit(work, guard));
            }
        }

        while let Some(unit) = in_flight.next().await {
            if tx.send(unit?).await.is_err() {
                return Ok(());
            }
        }
        drop(tx);
        Ok::<(), Error>(())
    };

    let writer_consumer = async {
        let mut writer = WriterState::new(ctx, out, column_count);
        while let Some(unit) = rx.recv().await {
            writer.apply_unit(unit).await?;
        }
        writer.finish().await
    };

    // Drive producer and consumer on the same task so `tokio::task_local!`
    // telemetry remains visible without spawning.
    futures::try_join!(Box::pin(prefetch_driver), Box::pin(writer_consumer))?;
    Ok(())
}

/// Run binary copy over preflighted inputs, using same-task read-ahead when
/// uncapped and falling back to synchronous execution under constrained memory
/// or tiny batch sizes.
#[allow(clippy::too_many_arguments)]
pub(super) async fn run_binary_copy_pipeline(
    version: ConcreteFileVersion,
    dataset: &Table,
    mut inputs: BinaryCopyInputs<'_>,
    params: &WriteParams,
    read_batch_bytes_opt: Option<usize>,
    col_buffer_batch_bytes_opt: Option<usize>,
    seed_hook: Option<&dyn WriteSeedHook>,
    constrained_policy: Option<ConstrainedCompactionPolicy>,
) -> Result<Vec<Fragment>> {
    let fragments = inputs.fragments;
    if fragments.is_empty() || fragments.iter().any(|fragment| fragment.files.is_empty()) {
        return Err(Error::invalid_input(
            "binary copy requires at least one data file",
        ));
    }

    let schema = dataset.schema().clone();
    let column_count: usize = schema
        .fields
        .iter()
        .map(|field| file_versions::physical_column_count(version, field))
        .sum();
    let carry_v1_seeds = lance_table::feature_flags::write_v1_zone_write_seeds(&dataset.manifest);
    let index_rows_per_zone = match seed_hook {
        Some(hook) => hook.index_rows_per_zone(dataset).await?,
        None => HashMap::new(),
    };
    let unindexed_rows_per_zone =
        lance_table::feature_flags::ZoneWriteSeedsConfig::from_config(&dataset.manifest.config)
            .map_or(
                lance_table::format::index_seed::ROWS_PER_ZONE_DEFAULT,
                |config| config.rows_per_zone,
            );

    let mut base_ids = HashSet::new();
    let mut open_items = Vec::new();
    let mut file_idx = 0usize;
    for frag in fragments {
        for df in &frag.files {
            base_ids.insert(df.base_id);
            let prebuffered = inputs
                .buffered
                .pop_front_if(|(file, _)| std::ptr::eq(*file, df))
                .map(|(_, input)| input);
            open_items.push((file_idx, df, prebuffered));
            file_idx += 1;
        }
    }

    let (max_parallelism, max_block_size) = inputs.io_pool.prewarm_bases(dataset, base_ids).await?;
    let read_batch_bytes = read_batch_bytes_opt
        .map(|bytes| bytes as u64)
        .unwrap_or(DEFAULT_READ_BATCH_BYTES);
    // The item cap applies on all hosts. Only constrained hosts also
    // limit the bytes per column-buffer batch.
    let col_buffer_batch_limit = col_buffer_batch_bytes_opt.map(|bytes| (bytes as u64).max(1));

    let ctx = CopyContext {
        version,
        dataset,
        schema,
        read_batch_bytes,
        col_buffer_batch_limit,
        max_rows_per_file: params.max_rows_per_file as u64,
        carry_v1_seeds,
        index_rows_per_zone,
        unindexed_rows_per_zone,
        io_pool: inputs.io_pool,
    };

    let use_pipeline = constrained_policy.is_none()
        && read_batch_bytes >= MIN_PIPELINE_BATCH_BYTES
        && max_parallelism > 1;
    let mut out = Vec::new();
    let res = if use_pipeline {
        let open_lookahead = max_parallelism.clamp(1, MAX_OPEN_LOOKAHEAD).min(
            (MAX_OPEN_LOOKAHEAD_MEMORY_BYTES / max_block_size.max(MIN_BLOCK_SIZE_FLOOR)).max(1),
        );
        let prefetch_slots = max_parallelism.clamp(1, MAX_PREFETCH_SLOTS);
        run_pipelined(
            &ctx,
            open_items,
            column_count,
            open_lookahead,
            prefetch_slots,
            &mut out,
        )
        .await
    } else {
        run_synchronous(&ctx, open_items, column_count, &mut out).await
    };

    if let Err(err) = res {
        if !out.is_empty() {
            cleanup_data_fragments(&dataset.state.storage, &dataset.state.base, None, &out).await;
        }
        return Err(err);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn pending_open_does_not_block_earlier_reads() {
        // Model a footer waiting for scheduler bytes held by a page response.
        let (refund, footer) = tokio::sync::oneshot::channel();
        let mut reads = FuturesOrdered::new();
        reads.push_back(async move {
            refund.send(()).unwrap();
            Ok(FetchedUnit::StartFile(vec![]))
        });
        let mut opens = futures::stream::once(footer).map(|r| r.unwrap());
        let (tx, mut rx) = mpsc::channel(1);
        let opened = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            next_open(&mut opens, &mut reads, &tx),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(opened, Some(()));
        assert!(matches!(rx.try_recv(), Ok(FetchedUnit::StartFile(_))));
    }
}
