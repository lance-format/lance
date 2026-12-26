// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::pin::Pin;
use std::sync::{Arc, mpsc};
use std::task::{Context, Poll};

use arrow_array::RecordBatch;
use arrow_schema::{DataType as ArrowDataType, Schema as ArrowSchema};
use futures::{FutureExt, Stream, StreamExt, TryFutureExt, TryStreamExt, stream};
use lance_core::datatypes::{BlobHandling, Schema};
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn};
use lance_core::{ROW_ADDR_FIELD, ROW_ID_FIELD, Result};
use lance_encoding::decoder::BatchSizeBytesMode;
use lance_file::reader::{FileReaderOptions, ReadEstimate, ReadEstimates};
use lance_file::version::ConcreteFileVersion;
use lance_io::read_budget::{QueryId, Reservation};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Storage;
use lance_io::stream::{RecordBatchStreamAdapter, SendableRecordBatchStream};
use lance_table::format::{DataFile, Fragment};

use super::budget::{
    ActiveBatchReservation, BatchReservation, ConstrainedCompactionPolicy,
    V1ChunkedBufferAccounting, estimate_metadata_batch_size,
};
use crate::blob::{
    collect_batch_buffers, split_batch_by_bytes_with_observer, unique_batch_memory_size,
};
use crate::fragment::read_defaults::{
    BATCH_SIZE_FALLBACK, DEFAULT_FRAGMENT_READAHEAD, LEGACY_DEFAULT_FRAGMENT_READAHEAD,
    fragment_readahead_for_budget, get_default_batch_size, get_default_io_buffer_size_override,
    io_buffer_size as read_io_buffer_size, validate_batch_size,
};
use crate::read_budget::{ScanBudget, WaitTime};
use crate::rowids::{CapturedRowIds, make_rowid_capture_stream};
use crate::{BaseSchedulers, FileFragment, FragReadConfig, Table};

/// Give `config` one scheduler for the table's own files and one per base for
/// files in other bases, with an I/O buffer of `io_buffer_size`, or the
/// store's max bandwidth when it is `None`.
pub(super) fn with_io_schedulers(
    config: FragReadConfig,
    store: &Arc<Storage>,
    io_buffer_size: Option<u64>,
) -> FragReadConfig {
    let scheduler_config = io_buffer_size.map_or_else(
        || SchedulerConfig::max_bandwidth(store),
        SchedulerConfig::new,
    );
    let base_schedulers =
        io_buffer_size.map_or_else(BaseSchedulers::max_bandwidth, BaseSchedulers::new);
    config
        .with_scan_scheduler(ScanScheduler::new(store.clone(), scheduler_config))
        .with_base_schedulers(base_schedulers)
}

pub(super) struct RewriteReader {
    pub batches: SendableRecordBatchStream,
    pub row_ids: Option<mpsc::Receiver<CapturedRowIds>>,
    pub has_blob_v2: bool,
    pub active_reservation: ActiveBatchReservation,
    pub v1_buffer_accounting: Option<V1ChunkedBufferAccounting>,
}

/// Holds the `ReadMemoryBudget` reservation of the batch most recently yielded
/// to the compaction writer and releases it before polling upstream for the
/// next batch (and on drop).
struct HeldReservationStream<S> {
    inner: Pin<Box<S>>,
    active: ActiveBatchReservation,
}

impl<S> HeldReservationStream<S> {
    fn new(inner: S, active: ActiveBatchReservation) -> Self {
        Self {
            inner: Box::pin(inner),
            active,
        }
    }
}

impl<S> Drop for HeldReservationStream<S> {
    fn drop(&mut self) {
        self.active.clear();
    }
}

impl<S> Stream for HeldReservationStream<S>
where
    S: Stream<Item = Result<(RecordBatch, Option<BatchReservation>)>> + Send,
{
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // Release the previous batch's reservation before polling upstream so a
        // reader waiting for memory/overdraft can make forward progress.
        self.active.clear();
        match self.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok((batch, reservation)))) => {
                self.active.set(reservation);
                Poll::Ready(Some(Ok(batch)))
            }
            Poll::Ready(Some(Err(err))) => Poll::Ready(Some(Err(err))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy)]
pub struct RewriteSplitStats {
    pub split_batches: usize,
    pub split_pieces: usize,
    pub max_decoded_batch_bytes: usize,
    pub max_coexisting_split_bytes: usize,
}

#[cfg(test)]
tokio::task_local! {
    static TEST_REWRITE_SPLIT_STATS: Arc<std::sync::Mutex<RewriteSplitStats>>;
}

#[cfg(test)]
pub async fn with_rewrite_split_stats<F, T>(fut: F) -> (T, RewriteSplitStats)
where
    F: std::future::Future<Output = T>,
{
    let stats = Arc::new(std::sync::Mutex::new(RewriteSplitStats::default()));
    let out = TEST_REWRITE_SPLIT_STATS.scope(stats.clone(), fut).await;
    let snapshot = *stats
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    (out, snapshot)
}

#[cfg(test)]
fn record_test_rewrite_split(pieces: usize, decoded_bytes: usize, coexisting_bytes: usize) {
    let _ = TEST_REWRITE_SPLIT_STATS.try_with(|stats| {
        let mut guard = stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.split_batches += 1;
        guard.split_pieces += pieces;
        guard.max_decoded_batch_bytes = guard.max_decoded_batch_bytes.max(decoded_bytes);
        guard.max_coexisting_split_bytes = guard.max_coexisting_split_bytes.max(coexisting_bytes);
    });
}

pub fn split_accounted_batch(
    batch: RecordBatch,
    reservation: Option<Reservation>,
    max_bytes: usize,
) -> Result<Vec<(RecordBatch, Option<BatchReservation>)>> {
    let mut seen_buffers = collect_batch_buffers(&batch);
    let source_unique_bytes: usize = seen_buffers.iter().map(|(_, len)| *len).sum();
    let mut live_unique_bytes = source_unique_bytes;
    let mut peak_coexisting_bytes = source_unique_bytes;

    let pieces = split_batch_by_bytes_with_observer(batch, max_bytes, &mut |copied| {
        let mut newly_allocated: usize = 0;
        for buf_key in collect_batch_buffers(copied) {
            if seen_buffers.insert(buf_key) {
                newly_allocated = newly_allocated.saturating_add(buf_key.1);
            }
        }
        if newly_allocated > 0 {
            live_unique_bytes = live_unique_bytes.saturating_add(newly_allocated);
            peak_coexisting_bytes = peak_coexisting_bytes.max(live_unique_bytes);
            if let Some(res) = reservation.as_ref() {
                res.resize(res.bytes().saturating_add(newly_allocated as u64));
            }
        }
    })?;

    if pieces.len() <= 1 {
        return Ok(pieces
            .into_iter()
            .zip(std::iter::once(
                reservation.map(BatchReservation::from_reservation),
            ))
            .collect());
    }

    #[cfg(test)]
    record_test_rewrite_split(pieces.len(), source_unique_bytes, peak_coexisting_bytes);

    let Some(reservation) = reservation else {
        return Ok(pieces.into_iter().map(|piece| (piece, None)).collect());
    };

    // Deduplicate buffers shared across multiple split pieces (for example,
    // `DictionaryArray` values buffers) so shared memory is charged once and
    // held until the last piece referencing it drops.
    let piece_buffers: Vec<_> = pieces.iter().map(collect_batch_buffers).collect();
    let mut ref_counts: HashMap<(usize, usize), usize> = HashMap::new();
    for bufs in &piece_buffers {
        for &buf_key in bufs {
            *ref_counts.entry(buf_key).or_insert(0) += 1;
        }
    }
    let shared_bytes: u64 = ref_counts
        .iter()
        .filter(|&(_, &count)| count >= 2)
        .map(|(&(_, len), _)| len as u64)
        .sum();
    let shared_res = (shared_bytes > 0).then(|| Arc::new(reservation.split_off(shared_bytes, 0)));

    let accounted = pieces
        .into_iter()
        .zip(piece_buffers)
        .map(|(piece, bufs)| {
            let mut exclusive_bytes: u64 = 0;
            let mut uses_shared = false;
            for buf_key in bufs {
                if ref_counts.get(&buf_key).copied().unwrap_or(0) >= 2 {
                    uses_shared = true;
                } else {
                    exclusive_bytes = exclusive_bytes.saturating_add(buf_key.1 as u64);
                }
            }
            let exclusive_res = reservation.split_off(exclusive_bytes, 0);
            let batch_res = BatchReservation::new(
                exclusive_res,
                if uses_shared {
                    shared_res.clone()
                } else {
                    None
                },
            );
            (piece, Some(batch_res))
        })
        .collect();
    // `reservation` drops here so the source batch's non-shared buffers (and any
    // intermediate recursive split copies) are released immediately.
    drop(reservation);
    Ok(accounted)
}

pub fn schema_contains_dictionary(schema: &ArrowSchema) -> bool {
    schema
        .fields()
        .iter()
        .any(|field| contains_dictionary(field.data_type()))
}

fn contains_dictionary(data_type: &ArrowDataType) -> bool {
    match data_type {
        ArrowDataType::Dictionary(_, _) => true,
        ArrowDataType::List(field)
        | ArrowDataType::LargeList(field)
        | ArrowDataType::FixedSizeList(field, _)
        | ArrowDataType::Map(field, _) => contains_dictionary(field.data_type()),
        ArrowDataType::Struct(fields) => fields
            .iter()
            .any(|field| contains_dictionary(field.data_type())),
        ArrowDataType::Union(fields, _) => fields
            .iter()
            .any(|(_, field)| contains_dictionary(field.data_type())),
        ArrowDataType::RunEndEncoded(_, values) => contains_dictionary(values.data_type()),
        _ => false,
    }
}

/// Decoded bytes one default rewrite batch aims for, the scanner's target for
/// wide projections.
const DEFAULT_REWRITE_BATCH_BYTES: u64 = 16 * 1024 * 1024;

/// Rows that keep a batch near `target_bytes` when `default_batch_size` rows
/// of the widest fragment would exceed it, going by the bytes per row the
/// manifest records. `None` leaves the default alone: for narrow rows and for
/// fragments with an unrecorded file size.
///
/// Only files that still store a column of `schema` count. A file that holds
/// a dropped wide column next to live ones counts in full, and gets smaller
/// batches than it needs until it is rewritten. Compressed rows weigh less
/// here than they decode to.
fn wide_row_batch_size(
    fragments: &[Fragment],
    schema: &Schema,
    default_batch_size: usize,
    target_bytes: u64,
) -> Option<usize> {
    let live_fields: HashSet<i32> = schema.field_ids().into_iter().collect();
    let stores_live_column = |file: &DataFile| {
        file.fields.iter().enumerate().any(|(position, id)| {
            live_fields.contains(id)
                && file
                    .column_indices
                    .get(position)
                    .is_none_or(|&column| column >= 0)
        })
    };
    let bytes_per_row = fragments
        .iter()
        .filter_map(|fragment| {
            let rows = fragment.physical_rows.filter(|&rows| rows > 0)? as u64;
            let bytes = fragment
                .files
                .iter()
                .filter(|file| stores_live_column(file))
                .try_fold(0_u64, |bytes, file| {
                    Some(bytes.saturating_add(file.file_size_bytes.get()?.get()))
                })?;
            Some(bytes / rows)
        })
        .max()?
        .max(1);
    let batch_size = usize::try_from(target_bytes / bytes_per_row).unwrap_or(usize::MAX);
    (batch_size < default_batch_size).then_some(batch_size.max(1))
}

/// Ask the decoder for batches near `bytes`, learned from the batches it has
/// decoded, as automatic scans do.
fn with_automatic_batch_bytes(
    mut options: FileReaderOptions,
    bytes: Option<u64>,
) -> FileReaderOptions {
    if let Some(bytes) = bytes {
        options.batch_size_bytes = Some(bytes);
        options.decoder_config.batch_size_bytes_mode = BatchSizeBytesMode::Feedback;
    }
    options
}

/// Read the task's fragments in order with the fragment reader, which applies
/// overlays before filtering deletions. Legacy blobs need their payload bytes,
/// and Blob V2 rewrites consume descriptors paired with physical addresses.
pub(super) fn prepare_reader(
    table: &Table,
    fragments: &[Fragment],
    batch_size: Option<usize>,
    io_buffer_size: Option<u64>,
    capture_row_ids: bool,
    constrained_policy: Option<ConstrainedCompactionPolicy>,
) -> Result<RewriteReader> {
    let has_blob_v2 = table
        .schema()
        .fields_pre_order()
        .any(|field| field.is_blob_v2());
    let blob_handling = BlobHandling::SomeBlobsBinary(
        table
            .schema()
            .fields_pre_order()
            .filter(|field| field.is_blob() && !field.is_blob_v2())
            .map(|field| field.id as u32)
            .collect(),
    );
    let mut projection = table.schema().clone();
    projection.fields = projection
        .fields
        .into_iter()
        .map(|field| blob_handling.unload_if_needed(field))
        .collect();
    let mut output = projection.clone();
    if capture_row_ids {
        output.extend(std::slice::from_ref(&ROW_ID_FIELD))?;
    }
    if has_blob_v2 {
        output.extend(std::slice::from_ref(&ROW_ADDR_FIELD))?;
    }
    let schema = Arc::new(ArrowSchema::from(&output));

    let store = &table.state.storage;
    let file_version = table.manifest.data_storage_format.lance_file_format();
    let is_legacy = file_version == ConcreteFileVersion::V1;
    let has_dictionary = schema_contains_dictionary(&schema);
    let base_batch_size = (store.block_size() / 4).max(BATCH_SIZE_FALLBACK);
    // A row count alone lets one batch of wide rows hold a whole fragment.
    // Nothing changes when the caller or the environment chose the rows, or
    // when a full batch of these rows is already small.
    let wide_row_batch_size = (constrained_policy.is_none()
        && batch_size.is_none()
        && get_default_batch_size().is_none()
        && !has_dictionary
        // A byte target the caller set on the reader already sizes batches.
        && table
            .file_reader_options()
            .is_none_or(|options| options.batch_size_bytes.is_none()))
    .then(|| {
        wide_row_batch_size(
            fragments,
            table.schema(),
            base_batch_size,
            DEFAULT_REWRITE_BATCH_BYTES,
        )
    })
    .flatten();
    let default_batch_size = || {
        get_default_batch_size().unwrap_or_else(|| match constrained_policy {
            Some(policy)
                if matches!(
                    file_version,
                    ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0
                ) =>
            {
                estimate_metadata_batch_size(
                    fragments,
                    table.schema(),
                    base_batch_size,
                    policy.batch_size_bytes,
                )
            }
            _ => wide_row_batch_size.unwrap_or(base_batch_size),
        })
    };
    // Decoders from V2.1 on can also size batches from what they decode, which
    // covers rows much wider than the fragment's average.
    let automatic_batch_bytes = wide_row_batch_size
        .filter(|_| {
            !matches!(
                file_version,
                ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0
            )
        })
        .map(|_| DEFAULT_REWRITE_BATCH_BYTES);
    let batch_size = if is_legacy {
        get_default_batch_size()
            .or(batch_size)
            .unwrap_or_else(default_batch_size)
    } else {
        batch_size.unwrap_or_else(default_batch_size)
    };
    let batch_size = validate_batch_size(batch_size)?;
    // Under a read memory limit each fragment is one unit: the rewrite reads
    // whole fragments and keeps their batch size, so a fragment larger than
    // the limit is read alone through the overdraft.
    let scan_budget = table
        .session()
        .read_budget()
        .map(|budget| ScanBudget::new(budget.reader(QueryId::unique()), WaitTime::default()));
    let use_v1_buffer_accounting = is_legacy && scan_budget.is_some();
    let fragment_readahead = if use_v1_buffer_accounting {
        // V1 compaction buffers multiple input batches inside the row-group
        // chunker and admits each fragment on a sibling `ScanBudget` (same
        // `QueryId`) so earlier batches keep their original overdraft
        // reservation while the same query still admits the next fragment at
        // `limit = 1`. Keep readahead and decode concurrency at 1 so only
        // fragments actually demanded by the chunker are opened and admitted.
        1
    } else if let Some(policy) = constrained_policy {
        DEFAULT_FRAGMENT_READAHEAD
            .unwrap_or(policy.fragment_readahead)
            .max(1)
    } else if is_legacy {
        LEGACY_DEFAULT_FRAGMENT_READAHEAD
    } else {
        DEFAULT_FRAGMENT_READAHEAD
            .unwrap_or_else(|| {
                let bytes = io_buffer_size
                    .or_else(get_default_io_buffer_size_override)
                    .unwrap_or_else(SchedulerConfig::default_io_buffer_bytes);
                fragment_readahead_for_budget(bytes)
            })
            .max(1)
    };
    let decode_concurrency = if use_v1_buffer_accounting {
        1
    } else {
        constrained_policy
            .map(|policy| policy.decode_concurrency.max(1))
            .unwrap_or_else(|| get_num_compute_intensive_cpus().max(1))
    };
    let mut config = FragReadConfig::default()
        .with_row_id(capture_row_ids)
        .with_row_address(has_blob_v2);
    let mut batch_size_bytes = None;
    if !is_legacy {
        let io_buffer_size = read_io_buffer_size(io_buffer_size, scan_budget.is_some())
            .or_else(|| constrained_policy.map(|policy| policy.io_buffer_bytes));
        config = with_io_schedulers(config, store, io_buffer_size);
        match table.file_reader_options() {
            Some(file_options) => {
                if file_options.batch_size_bytes.is_some() {
                    batch_size_bytes = file_options.batch_size_bytes;
                    config = config.with_file_reader_options(file_options.clone());
                } else if let Some(policy) = constrained_policy {
                    batch_size_bytes = Some(policy.batch_size_bytes);
                    // Shared dictionary buffers are charged per batch by decoder
                    // feedback, so skip decoder byte-target rechunking when a
                    // dictionary is present and rely on `split_accounted_batch`
                    // to bound only splittable columns.
                    if has_dictionary {
                        config = config.with_file_reader_options(file_options.clone());
                    } else {
                        let mut opts = file_options.clone();
                        opts.batch_size_bytes = Some(policy.batch_size_bytes);
                        config = config.with_file_reader_options(opts);
                    }
                } else {
                    config = config.with_file_reader_options(with_automatic_batch_bytes(
                        file_options.clone(),
                        automatic_batch_bytes,
                    ));
                }
            }
            None => {
                if let Some(policy) = constrained_policy {
                    batch_size_bytes = Some(policy.batch_size_bytes);
                    if !has_dictionary {
                        let opts = FileReaderOptions {
                            batch_size_bytes: Some(policy.batch_size_bytes),
                            ..Default::default()
                        };
                        config = config.with_file_reader_options(opts);
                    }
                } else if automatic_batch_bytes.is_some() {
                    config = config.with_file_reader_options(with_automatic_batch_bytes(
                        FileReaderOptions::default(),
                        automatic_batch_bytes,
                    ));
                }
            }
        }
    }

    let table = Arc::new(table.clone());
    let projection = Arc::new(projection);
    let reads = stream::iter(fragments.to_vec())
        .enumerate()
        .map({
            let table = table.clone();
            move |(priority, fragment)| {
                let fragment = FileFragment::new(table.clone(), fragment);
                let projection = projection.clone();
                let config = config.clone().with_reader_priority(priority as u32);
                // Taken here, in fragment order, the order the rewrite consumes them.
                // For budgeted V1 rewrites, give each fragment a sibling reader
                // (same `QueryId`, independent queue) so keeping earlier buffered
                // batches' original reservations (including overdraft) never blocks
                // the next fragment needed to complete the current row group.
                let admission = scan_budget.as_ref().map(|budget| {
                    if use_v1_buffer_accounting {
                        budget.sibling().admission()
                    } else {
                        budget.admission()
                    }
                });
                let open = spawn(async move {
                    let reader = fragment.open(&projection, config).await?;
                    let Some(admission) = admission else {
                        let tasks = reader.read_all(batch_size).await?;
                        return lance_core::Result::Ok(
                            tasks
                                .map(|task| task.map_ok(|batch| (batch, None)).boxed())
                                .boxed(),
                        );
                    };
                    let rows = fragment.physical_rows().await? as u64;
                    let mut estimate = reader
                        .estimate_read_for_budget(vec![0..rows].into())
                        .await?;
                    if is_legacy
                        && rows > 0
                        && estimate.baseline.bytes == 0
                        && estimate.baseline.decoded_bytes == 0
                    {
                        // V1 files do not expose page-level read estimates, so
                        // fall back to known file sizes (or schema width) to
                        // reserve decoded bytes up front and acquire overdraft
                        // on Fragment 0 when a fragment exceeds the budget.
                        let file_bytes: u64 = fragment
                            .metadata()
                            .files
                            .iter()
                            .filter_map(|f| f.file_size_bytes.get().map(|s| s.get()))
                            .sum();
                        let decoded_bytes = if file_bytes > 0 {
                            file_bytes
                        } else {
                            let arrow_proj = ArrowSchema::from(projection.as_ref());
                            let per_row = lance_encoding::decoder::estimate_bytes_per_row(
                                &ArrowDataType::Struct(arrow_proj.fields().clone()),
                            )
                            .ceil()
                            .max(1.0) as u64;
                            rows.saturating_mul(per_row).max(1)
                        };
                        estimate = ReadEstimates::from(ReadEstimate {
                            bytes: 0,
                            decoded_bytes,
                            unknown_bytes: 0,
                        });
                    }
                    let unit = admission.reserve(rows, estimate).await;
                    let tasks = reader
                        .with_io_stats(unit.clone())
                        .read_all(batch_size)
                        .await?;
                    // Each decoded batch splits its output reservation off the unit
                    // so decoded bytes remain accounted while queued in
                    // `try_buffered` and until the writer finishes consuming them.
                    Ok(tasks
                        .map(move |task| {
                            let unit = unit.clone();
                            task.map_ok(move |batch| {
                                unit.observe_decoded(&batch);
                                let reservation = unit
                                    .charge_output(unique_batch_memory_size(&batch).max(1) as u64);
                                (batch, Some(reservation))
                            })
                            .boxed()
                        })
                        .boxed())
                });
                // Spawned tasks outlive their handles, so a dropped rewrite
                // would leave this fragment waiting for read memory.
                let abort = AbortOnDrop(open.abort_handle());
                async move {
                    let _abort = abort;
                    open.await?
                }
            }
        })
        .buffered(fragment_readahead)
        .map_ok(|tasks| tasks.map(Ok))
        .try_flatten()
        .try_buffered(decode_concurrency)
        .try_filter(|(batch, _)| std::future::ready(batch.num_rows() > 0));

    let reads = reads
        .and_then(move |(batch, reservation)| {
            std::future::ready(match batch_size_bytes {
                Some(budget) => split_accounted_batch(batch, reservation, (budget * 2) as usize),
                None => Ok(vec![(
                    batch,
                    reservation.map(BatchReservation::from_reservation),
                )]),
            })
        })
        .map_ok(|batches| stream::iter(batches.into_iter().map(Ok)))
        .try_flatten();
    let active_reservation = ActiveBatchReservation::default();
    let v1_buffer_accounting = use_v1_buffer_accounting
        .then(|| V1ChunkedBufferAccounting::new(active_reservation.clone()));
    let held = HeldReservationStream::new(reads, active_reservation.clone());
    let batches = Box::pin(RecordBatchStreamAdapter::new(schema, held));
    let (batches, row_ids) = if capture_row_ids {
        let (batches, row_ids) =
            make_rowid_capture_stream(batches, table.manifest.uses_stable_row_ids())?;
        (batches, Some(row_ids))
    } else {
        (batches as SendableRecordBatchStream, None)
    };
    Ok(RewriteReader {
        batches,
        row_ids,
        has_blob_v2,
        active_reservation,
        v1_buffer_accounting,
    })
}

/// Aborts a spawned task when dropped.
struct AbortOnDrop(tokio::task::AbortHandle);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use arrow_schema::Field as ArrowField;

    use super::*;

    const MIB: u64 = 1024 * 1024;

    fn fragment(id: u64, rows: usize, files: &[(Vec<i32>, Vec<i32>, Option<u64>)]) -> Fragment {
        let mut fragment = Fragment::new(id);
        fragment.physical_rows = Some(rows);
        for (fields, columns, bytes) in files {
            fragment.files.push(DataFile::new(
                format!("{id}-{}.lance", fragment.files.len()),
                fields.clone(),
                columns.clone(),
                ConcreteFileVersion::V2_1,
                bytes.and_then(NonZeroU64::new),
                None,
            ));
        }
        fragment
    }

    #[test]
    fn test_wide_row_batch_size() {
        let schema = Schema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", ArrowDataType::Int64, false),
            ArrowField::new("payload", ArrowDataType::Binary, false),
        ]))
        .unwrap();
        let cap = |fragments: &[Fragment]| wide_row_batch_size(fragments, &schema, 8192, 16 * MIB);
        let narrow = fragment(0, 100_000, &[(vec![0, 1], vec![0, 1], Some(10 * MIB))]);
        let wide = fragment(1, 100, &[(vec![0, 1], vec![0, 1], Some(100 * MIB))]);

        // 104 bytes a row: a full batch is under a MiB, so nothing changes.
        assert_eq!(cap(std::slice::from_ref(&narrow)), None);
        // 1 MiB a row, and the widest fragment of a task decides.
        assert_eq!(cap(std::slice::from_ref(&wide)), Some(16));
        assert_eq!(cap(&[narrow.clone(), wide]), Some(16));
        // Rows wider than the target still read one at a time.
        let huge = fragment(2, 4, &[(vec![0, 1], vec![0, 1], Some(256 * MIB))]);
        assert_eq!(cap(&[huge]), Some(1));

        // A file left with only dropped or unstored columns weighs nothing.
        let dropped = fragment(
            3,
            100_000,
            &[
                (vec![0, 1], vec![0, 1], Some(10 * MIB)),
                (vec![7], vec![0], Some(4096 * MIB)),
                (vec![-2], vec![0], Some(4096 * MIB)),
                (vec![1], vec![-1], Some(4096 * MIB)),
            ],
        );
        assert_eq!(cap(&[dropped]), None);
        // An unrecorded size or row count leaves the fragment out.
        let unsized_file = fragment(4, 100, &[(vec![0, 1], vec![0, 1], None)]);
        let mut uncounted = fragment(5, 100, &[(vec![0, 1], vec![0, 1], Some(100 * MIB))]);
        uncounted.physical_rows = None;
        assert_eq!(cap(&[unsized_file, uncounted, narrow]), None);
    }
}
