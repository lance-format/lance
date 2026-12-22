// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::VecDeque;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use arrow_array::RecordBatch;
use arrow_schema::Schema as ArrowSchema;
use futures::{StreamExt, TryStreamExt};
use lance_core::utils::tracing::{
    AUDIT_MODE_CREATE, AUDIT_MODE_DELETE, AUDIT_TYPE_DATA, TRACE_FILE_AUDIT,
};
use lance_core::{
    Error, Result,
    datatypes::{Field, Schema},
};
use lance_file::version::ConcreteFileVersion;
use lance_io::object_store::ObjectStore;
use lance_io::object_writer::PendingSinglePutCollector;
use lance_io::stream::SendableRecordBatchStream;
use lance_io::stream::chunker::{
    break_stream, break_stream_with_sizes, chunk_stream, chunk_stream_with_sizes,
};
use lance_table::format::{DataFile, Fragment};
use object_store::path::Path;
use tracing::info;

use super::bases::blob_base_resolver;
use super::dictionary_budget::DictionaryValueBudget;
use super::file::{GenericWriter, WriterOptions, open_writer};
use super::schema::{
    prepare_write_schema, promote_legacy_blob_schema_for_version, split_row_lineage_fields,
    validate_external_blob_write_params, validate_format_and_blob_schema, validate_row_limits,
};
use super::schema_adapter::SchemaAdapter;
use super::seeds::{SeedCollector, WriteSeedHook};
use super::{PRIMARY_BASE_ID, TargetBaseInfo, WriteMode, WriteParams, WriteStats};
use crate::Table;
use crate::blob::{
    BlobPayloadInventory, ExternalBaseResolver, SidecarRewrite, prepared_to_logical_blob_schema,
};
use crate::commit::assign_new_table_field_ids;
use crate::paths::DATA_DIR;

/// Operation-specific controls for writing uncommitted fragments.
#[derive(Default)]
#[doc(hidden)]
pub struct FragmentWriteOptions<'a> {
    pub target_bases_info: Option<Vec<TargetBaseInfo>>,
    pub file_row_counts: Option<Vec<usize>>,
    pub preassigned_data_file_name: Option<Arc<String>>,
    pub inherited_field_ids: bool,
    pub disable_dictionary_split: bool,
    pub created_blob_payloads: Option<BlobPayloadInventory>,
    pub sidecar_rewrite: Option<Arc<SidecarRewrite>>,
    pub seed_hook: Option<&'a dyn WriteSeedHook>,
    pub pending_single_puts: Option<PendingSinglePutCollector>,
}

fn take_batch_rows(batches: &mut VecDeque<RecordBatch>, max_rows: usize) -> Vec<RecordBatch> {
    let mut output = Vec::with_capacity(batches.len());
    let mut rows_remaining = max_rows;

    while rows_remaining > 0 {
        let Some(batch) = batches.pop_front() else {
            break;
        };
        let batch_rows = batch.num_rows();
        if batch_rows == 0 {
            continue;
        }
        if batch_rows <= rows_remaining {
            rows_remaining -= batch_rows;
            output.push(batch);
        } else {
            output.push(batch.slice(0, rows_remaining));
            batches.push_front(batch.slice(rows_remaining, batch_rows - rows_remaining));
            rows_remaining = 0;
        }
    }

    output
}

fn balanced_row_counts(total_rows: usize, max_rows_per_file: usize) -> VecDeque<usize> {
    if total_rows == 0 {
        return VecDeque::new();
    }

    let file_count = total_rows.div_ceil(max_rows_per_file);
    let base_rows_per_file = total_rows / file_count;
    let larger_file_count = total_rows % file_count;
    (0..file_count)
        .map(|file_index| base_rows_per_file + usize::from(file_index < larger_file_count))
        .collect()
}

#[allow(clippy::too_many_arguments)]
async fn do_write_fragments_impl<OpenWriter, OpenWriterFuture>(
    version: ConcreteFileVersion,
    dataset: Option<&Table>,
    object_store: Arc<ObjectStore>,
    base_dir: &Path,
    schema: &Schema,
    mut buffered_reader: futures::stream::BoxStream<'static, Result<Vec<RecordBatch>>>,
    params: WriteParams,
    open_writer: OpenWriter,
    external_base_resolver: Option<Arc<ExternalBaseResolver>>,
    target_bases_info: Option<Vec<TargetBaseInfo>>,
    mut seeds: SeedCollector,
    file_row_counts: Option<Vec<usize>>,
    preassigned_data_file_name: Option<Arc<String>>,
    created_blob_payloads: Option<BlobPayloadInventory>,
    mut dictionary_budget: Option<DictionaryValueBudget>,
    pending_single_puts: Option<PendingSinglePutCollector>,
) -> Result<Vec<Fragment>>
where
    OpenWriter: Fn(Arc<ObjectStore>, Schema, Path, WriterOptions) -> OpenWriterFuture + Send + Sync,
    OpenWriterFuture: Future<Output = Result<Box<dyn GenericWriter>>> + Send,
{
    let has_preassigned_file_name = preassigned_data_file_name.is_some();
    // V1 write batches are row groups, and a file is allowed to overshoot
    // `max_rows_per_file` by its final partial group (see
    // `test_max_rows_per_group`). Every V2 write is instead chunked at
    // `max_rows_per_file` from the stream's start, so once a file closes early
    // for its byte or dictionary budget the remaining chunks no longer line up
    // with the file boundaries and must be cut at the room left.
    let caps_rows_within_a_file = !matches!(version, ConcreteFileVersion::V1);
    let local_blob_payloads =
        (!has_preassigned_file_name).then(BlobPayloadInventory::for_write_failure_cleanup);
    let options = WriterOptions {
        source_store_registry: dataset
            .map(|ds| ds.session().store_registry())
            .unwrap_or_else(|| params.store_registry()),
        preassigned_data_file_name,
        created_blob_payloads: local_blob_payloads.clone(),
        ..WriterOptions::from_params(&params, external_base_resolver)
    };
    let cleanup_bases = target_bases_info.clone();
    let writer_generator = WriterGenerator::new(
        object_store.clone(),
        base_dir,
        schema,
        open_writer,
        target_bases_info,
        options,
    );
    let mut writer: Option<Box<dyn GenericWriter>> = None;
    let mut num_rows_in_current_file = 0;
    let mut fragments: Vec<Fragment> = Vec::new();
    let mut bytes_completed: u64 = 0;
    let mut rows_completed: u64 = 0;
    let mut files_written: u32 = 0;
    let has_file_row_counts = file_row_counts.is_some();
    let max_planned_file_rows = file_row_counts
        .as_ref()
        .and_then(|row_counts| row_counts.iter().copied().max());
    let mut planned_rows_remaining = file_row_counts
        .as_ref()
        .map(|row_counts| {
            row_counts.iter().try_fold(0_usize, |total, &row_count| {
                total
                    .checked_add(row_count)
                    .ok_or_else(|| Error::internal("Planned file row count total overflowed usize"))
            })
        })
        .transpose()?;
    let mut file_row_counts = file_row_counts.map(VecDeque::from);
    let mut rows_remaining_in_planned_file = file_row_counts.as_mut().and_then(VecDeque::pop_front);

    // Keep the active writer available for cleanup until it finishes, since its
    // sidecars can already be visible before the data file is recorded.
    let write_result: Result<()> = async {
        while let Some(batch_chunk) = buffered_reader.next().await {
            let mut pending_batches = VecDeque::from(batch_chunk?);

            while !pending_batches.is_empty() {
                let mut rows_to_take = if has_file_row_counts {
                    rows_remaining_in_planned_file.ok_or_else(|| {
                        Error::internal(
                            "Writer received rows after all planned file boundaries were consumed",
                        )
                    })?
                } else if caps_rows_within_a_file {
                    // The input is cut at multiples of `max_rows_per_file` from its
                    // start, which a file finished early for its byte or dictionary
                    // budget no longer lines up with, so take no more than the file
                    // has room for.
                    params
                        .max_rows_per_file
                        .checked_sub(num_rows_in_current_file)
                        .ok_or_else(|| {
                            Error::internal(format!(
                                "Writer holds {num_rows_in_current_file} rows in a file limited to {} rows",
                                params.max_rows_per_file
                            ))
                        })?
                } else {
                    usize::MAX
                };
                let mut reached_dictionary_limit = false;
                if let Some(budget) = dictionary_budget.as_mut() {
                    let admission = budget.admit(&pending_batches, rows_to_take)?;
                    rows_to_take = admission.rows;
                    reached_dictionary_limit = admission.is_full;
                }
                let mut reached_planned_file_boundary = false;
                let mut current_encoded_bytes = 0;
                // Nothing is admitted when the next batch would overflow a dictionary of
                // the current file; finish the file without writing.
                if rows_to_take > 0 {
                    let batch_chunk = take_batch_rows(&mut pending_batches, rows_to_take);
                    if batch_chunk.is_empty() {
                        continue;
                    }
                    // Seed observers must see the values the data file stores, so
                    // convert before handing the batches to both. The data file
                    // writer then finds nothing left to convert.
                    let batch_chunk = batch_chunk
                        .into_iter()
                        .map(|batch| SchemaAdapter::new(batch.schema()).to_physical_batch(batch))
                        .collect::<Result<Vec<_>>>()?;

                    if writer.is_none() {
                        let (new_writer, new_fragment) = writer_generator.new_writer().await?;
                        params.progress.begin(&new_fragment).await?;
                        writer = Some(new_writer);
                        fragments.push(new_fragment);
                    }

                    let active_writer = writer.as_mut().ok_or_else(|| {
                        Error::internal("Writer was not initialized before writing a batch")
                    })?;
                    let batch_chunk_rows =
                        batch_chunk.iter().map(RecordBatch::num_rows).sum::<usize>();
                    let reaches_row_limit = if has_file_row_counts {
                        rows_remaining_in_planned_file == Some(batch_chunk_rows)
                    } else {
                        num_rows_in_current_file + batch_chunk_rows >= params.max_rows_per_file
                    };
                    let input_memory = batch_chunk
                        .iter()
                        .map(RecordBatch::get_array_memory_size)
                        .sum::<usize>();
                    let data_cache_bytes = params
                        .file_writer_options
                        .as_ref()
                        .and_then(|options| options.data_cache_bytes)
                        .unwrap_or(8 * 1024 * 1024);
                    let flush_last =
                        reaches_row_limit && input_memory > data_cache_bytes as usize;
                    if flush_last {
                        let (last, prefix) = batch_chunk
                            .split_last()
                            .ok_or_else(|| Error::internal("empty writer batch chunk"))?;
                        if !prefix.is_empty() {
                            active_writer.write(prefix).await?;
                        }
                        active_writer.prepare_for_flush();
                        active_writer.write(std::slice::from_ref(last)).await?;
                    } else {
                        active_writer.write(&batch_chunk).await?;
                    }
                    for batch in &batch_chunk {
                        seeds.observe(batch)?;
                    }
                    num_rows_in_current_file += batch_chunk_rows;
                    // The writer owns the values it needs (either borrowed for an
                    // immediate page or detached into the queue).  Do not keep the
                    // input's parent buffers alive through the file finish below.
                    drop(batch_chunk);

                    reached_planned_file_boundary = if has_file_row_counts {
                        let rows_remaining =
                            rows_remaining_in_planned_file.as_mut().ok_or_else(|| {
                                Error::internal(
                                    "Writer received rows without an active planned file boundary",
                                )
                            })?;
                        *rows_remaining = rows_remaining.checked_sub(batch_chunk_rows).ok_or_else(|| {
                            Error::internal(format!(
                                "Writer chunk of {batch_chunk_rows} rows crossed a planned file boundary with {rows_remaining} rows remaining"
                            ))
                        })?;
                        let total_remaining = planned_rows_remaining.as_mut().ok_or_else(|| {
                            Error::internal("Writer lost the planned row count total")
                        })?;
                        *total_remaining =
                            total_remaining.checked_sub(batch_chunk_rows).ok_or_else(|| {
                                Error::internal(format!(
                                    "Writer consumed {batch_chunk_rows} rows after the planned row count total was exhausted"
                                ))
                            })?;
                        *rows_remaining == 0
                    } else {
                        false
                    };

                    let written_bytes = active_writer.tell().await?;
                    current_encoded_bytes = written_bytes
                        .checked_add(active_writer.pending_encoded_bytes(written_bytes))
                        .ok_or_else(|| Error::internal("Encoded data file size overflows u64"))?;
                    if let Some(cb) = &params.write_progress {
                        cb.call(WriteStats {
                            bytes_written: bytes_completed + written_bytes,
                            rows_written: rows_completed + num_rows_in_current_file as u64,
                            files_written,
                        });
                    }
                }

                let reached_row_limit = if has_file_row_counts {
                    reached_planned_file_boundary
                } else {
                    num_rows_in_current_file >= params.max_rows_per_file
                };
                let reached_byte_limit = current_encoded_bytes >= params.max_bytes_per_file as u64;

                if reached_row_limit || reached_byte_limit || reached_dictionary_limit {
                    if has_file_row_counts {
                        if reached_planned_file_boundary {
                            rows_remaining_in_planned_file = file_row_counts
                                .as_mut()
                                .and_then(VecDeque::pop_front);
                        } else {
                            // A byte- or dictionary-driven close is an extra physical boundary. Rebalance all
                            // unwritten rows under the original maximum instead of preserving a
                            // tiny abandoned remainder or rolling it into an oversized tail.
                            let total_remaining = planned_rows_remaining.ok_or_else(|| {
                                Error::internal("Writer lost the planned row count total")
                            })?;
                            let max_rows_per_file = max_planned_file_rows.ok_or_else(|| {
                                Error::internal(
                                    "Writer cannot replan byte-limited files without a maximum planned row count",
                                )
                            })?;
                            let mut replanned_counts =
                                balanced_row_counts(total_remaining, max_rows_per_file);
                            rows_remaining_in_planned_file = replanned_counts.pop_front();
                            file_row_counts = Some(replanned_counts);
                        }
                    }

                    let last_fragment = fragments.last_mut().ok_or_else(|| {
                        Error::internal("Writer completed a file without a pending fragment")
                    })?;
                    let w = writer.as_mut().ok_or_else(|| {
                        Error::internal("Writer disappeared before completing a file")
                    })?;
                    seeds.flush(w.as_mut()).await?;
                    let (num_rows, data_file) = w.finish().await?;
                    writer = None;
                    info!(target: TRACE_FILE_AUDIT, mode=AUDIT_MODE_CREATE, r#type=AUDIT_TYPE_DATA, path = &data_file.path);
                    debug_assert_eq!(num_rows as usize, num_rows_in_current_file);
                    bytes_completed += data_file.file_size_bytes.get().map_or(0, |s| s.get());
                    rows_completed += num_rows as u64;
                    files_written += 1;
                    last_fragment.physical_rows = Some(num_rows as usize);
                    last_fragment.files.push(data_file);
                    // Notify after pushing the data file so it's tracked for cleanup
                    // if the callback fails.
                    params.progress.complete(last_fragment).await?;
                    if let Some(cb) = &params.write_progress {
                        cb.call(WriteStats {
                            bytes_written: bytes_completed,
                            rows_written: rows_completed,
                            files_written,
                        });
                    }
                    num_rows_in_current_file = 0;
                    if let Some(budget) = dictionary_budget.as_mut() {
                        budget.reset();
                    }
                }
            }
        }

        if has_file_row_counts && planned_rows_remaining != Some(0) {
            return Err(Error::internal(format!(
                "Writer input ended with {} planned rows remaining",
                planned_rows_remaining.unwrap_or_default()
            )));
        }
        if let Some(w) = writer.as_mut() {
            let last_fragment = fragments.last_mut().ok_or_else(|| {
                Error::internal("Writer completed a file without a pending fragment")
            })?;
            seeds.flush(w.as_mut()).await?;
            let (num_rows, data_file) = w.finish().await?;
            writer = None;
            info!(target: TRACE_FILE_AUDIT, mode=AUDIT_MODE_CREATE, r#type=AUDIT_TYPE_DATA, path = &data_file.path);
            bytes_completed += data_file.file_size_bytes.get().map_or(0, |s| s.get());
            rows_completed += num_rows as u64;
            files_written += 1;
            last_fragment.physical_rows = Some(num_rows as usize);
            last_fragment.files.push(data_file);
            // Notify after pushing the data file so it's tracked for cleanup
            // if the callback fails.
            params.progress.complete(last_fragment).await?;
            if let Some(cb) = &params.write_progress {
                cb.call(WriteStats {
                    bytes_written: bytes_completed,
                    rows_written: rows_completed,
                    files_written,
                });
            }
        }
        Ok(())
    }
    .await;

    // Release the input stream (and any buffered batches / read-budget
    // reservations) before running async failure cleanup.
    drop(buffered_reader);

    if let Err(error) = write_result {
        // Wait for any deferred single-PUT uploads started during this call
        // before deleting written fragment files so cleanup cannot race an
        // in-flight upload and leave an orphan behind.
        if let Some(pending) = &pending_single_puts {
            let _ = pending.wait_all().await;
        }
        // A retry can reuse a preassigned file and its sidecars. Their paths
        // alone do not establish that this attempt owns them.
        if !has_preassigned_file_name {
            let unfinished_file = writer
                .filter(|_| schema.fields_pre_order().any(Field::is_blob_v2))
                .and_then(|writer| {
                    let (name, base_id) = writer.data_file_path();
                    (!name.is_empty()).then(|| (name.to_owned(), base_id))
                });
            // The writer has been dropped before deleting published objects.
            cleanup_fragment_files(
                &object_store,
                base_dir,
                cleanup_bases.as_deref(),
                &fragments,
                unfinished_file
                    .as_ref()
                    .map(|(name, id)| (name.as_str(), *id)),
            )
            .await;
            if let Some(local_blob_payloads) = local_blob_payloads {
                local_blob_payloads.delete_all().await;
            }
        }
        return Err(error);
    }

    if let (Some(caller_payloads), Some(local_payloads)) =
        (created_blob_payloads, local_blob_payloads)
    {
        caller_payloads.extend_from(&local_payloads);
    }

    Ok(fragments)
}

/// Best-effort cleanup of data files for fragments that were written but not committed.
///
/// Contract:
/// - Errors from individual `delete` calls are logged and swallowed, never returned —
///   callers should propagate the original write error.
/// - Files in the dataset's default storage (`base_id == None`) are deleted via
///   `object_store`; files whose `base_id` matches an entry in `target_bases` are
///   deleted via that base's object store. Files in bases not listed in
///   `target_bases` are skipped because we don't have their object stores here.
/// - Safe to call with an empty slice.
/// - Must be called before the fragments are committed, otherwise live data may be deleted.
pub async fn cleanup_data_fragments(
    object_store: &ObjectStore,
    base_dir: &Path,
    target_bases: Option<&[TargetBaseInfo]>,
    fragments: &[Fragment],
) {
    cleanup_fragment_files(object_store, base_dir, target_bases, fragments, None).await;
}

/// Remove uncommitted data files (for example column-patch files) and their
/// associated Blob v2 sidecar directories.
///
/// Must only be called before commit or after confirmed `NotPublished` failure.
pub async fn cleanup_data_files(
    object_store: &ObjectStore,
    base_dir: &Path,
    target_bases: Option<&[TargetBaseInfo]>,
    files: &[DataFile],
) {
    let entries: Vec<(&str, Option<u32>)> = files
        .iter()
        .map(|file| (file.path.as_str(), file.base_id))
        .collect();
    cleanup_written_file_entries(object_store, base_dir, target_bases, &entries).await;
}

async fn cleanup_fragment_files(
    object_store: &ObjectStore,
    base_dir: &Path,
    target_bases: Option<&[TargetBaseInfo]>,
    fragments: &[Fragment],
    unfinished_file: Option<(&str, Option<u32>)>,
) {
    // Deliberately not `referenced_lance_files()`: callers decide which
    // files belong to the failed write. `schema_evolution` passes a live
    // fragment whose `files` it narrowed to the newly written ones while
    // leaving `overlays` untouched, so including overlays here would delete
    // live data.
    let entries: Vec<(&str, Option<u32>)> = fragments
        .iter()
        .flat_map(|fragment| &fragment.files)
        .map(|file| (file.path.as_str(), file.base_id))
        .chain(unfinished_file)
        .collect();
    cleanup_written_file_entries(object_store, base_dir, target_bases, &entries).await;
}

async fn cleanup_written_file_entries(
    object_store: &ObjectStore,
    base_dir: &Path,
    target_bases: Option<&[TargetBaseInfo]>,
    files: &[(&str, Option<u32>)],
) {
    let data_dir = base_dir.clone().join(DATA_DIR);
    let mut skipped_external = 0usize;
    for &(name, base_id) in files {
        let (store, file_dir) = if let Some(base_id) = base_id {
            match target_bases.and_then(|bases| bases.iter().find(|b| b.base_id == base_id)) {
                Some(base_info) => {
                    let dir = if base_info.is_dataset_root {
                        base_info.base_dir.clone().join(DATA_DIR)
                    } else {
                        base_info.base_dir.clone()
                    };
                    (base_info.object_store.as_ref(), dir)
                }
                None => {
                    skipped_external += 1;
                    continue;
                }
            }
        } else {
            (object_store, data_dir.clone())
        };

        let path = file_dir.clone().join(name);
        match store.delete(&path).await {
            Ok(()) => {
                info!(target: TRACE_FILE_AUDIT, mode=AUDIT_MODE_DELETE, r#type=AUDIT_TYPE_DATA, path = name);
            }
            Err(Error::NotFound { .. }) => {}
            Err(e) => {
                log::warn!("Failed to clean up orphaned data file '{}': {}", path, e);
            }
        }

        // Blob v2 sidecars are written to `{data_file_stem}/{blob_id}.blob`.
        if let Some(stem) = std::path::Path::new(name)
            .file_stem()
            .and_then(|s| s.to_str())
        {
            let blob_dir = file_dir.join(stem);
            match store.remove_dir_all(blob_dir.clone()).await {
                Err(e) if !matches!(e, Error::NotFound { .. }) => {
                    log::warn!("Failed to clean up orphaned blob dir '{}': {}", blob_dir, e);
                }
                _ => {}
            }
        }
    }
    if skipped_external > 0 {
        log::warn!(
            "Skipped cleanup of {} orphaned data file(s) in external bases: \
             their object stores are not available here",
            skipped_external
        );
    }
}

struct WriterGenerator<OpenWriter> {
    /// Default object store (used when no target bases specified)
    object_store: Arc<ObjectStore>,
    /// Default base directory (used when no target bases specified)
    base_dir: Path,
    schema: Schema,
    open_writer: OpenWriter,
    /// Target base information (if writing to specific bases)
    target_bases_info: Option<Vec<TargetBaseInfo>>,
    /// Options every writer starts from; `add_data_dir` and `base_id` follow
    /// the selected base.
    options: WriterOptions,
    writers_created: AtomicUsize,
    /// Counter for round-robin selection
    next_base_index: AtomicUsize,
}

impl<OpenWriter, OpenWriterFuture> WriterGenerator<OpenWriter>
where
    OpenWriter: Fn(Arc<ObjectStore>, Schema, Path, WriterOptions) -> OpenWriterFuture + Send + Sync,
    OpenWriterFuture: Future<Output = Result<Box<dyn GenericWriter>>> + Send,
{
    pub fn new(
        object_store: Arc<ObjectStore>,
        base_dir: &Path,
        schema: &Schema,
        open_writer: OpenWriter,
        target_bases_info: Option<Vec<TargetBaseInfo>>,
        options: WriterOptions,
    ) -> Self {
        Self {
            object_store,
            base_dir: base_dir.clone(),
            schema: schema.clone(),
            open_writer,
            target_bases_info,
            options,
            writers_created: AtomicUsize::new(0),
            next_base_index: AtomicUsize::new(0),
        }
    }

    /// Select the next target base using round-robin strategy.
    /// TODO: In the future, we can develop different strategies for selecting target bases
    fn select_target_base(&self) -> Option<&TargetBaseInfo> {
        self.target_bases_info.as_ref().map(|bases| {
            let index = self
                .next_base_index
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            &bases[index % bases.len()]
        })
    }

    pub async fn new_writer(&self) -> Result<(Box<dyn GenericWriter>, Fragment)> {
        let writer_index = self
            .writers_created
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if writer_index > 0 && self.options.preassigned_data_file_name.is_some() {
            return Err(Error::internal(
                "a fixed data file name requires the write to produce exactly one fragment",
            ));
        }
        // Use temporary ID 0; will assign ID later.
        let fragment = Fragment::new(0);

        let writer = if let Some(base_info) = self.select_target_base() {
            (self.open_writer)(
                base_info.object_store.clone(),
                self.schema.clone(),
                base_info.base_dir.clone(),
                WriterOptions {
                    add_data_dir: base_info.is_dataset_root,
                    // Primary-storage slots stamp no base id, like a write
                    // without target bases.
                    base_id: (base_info.base_id != PRIMARY_BASE_ID).then_some(base_info.base_id),
                    ..self.options.clone()
                },
            )
            .await?
        } else {
            (self.open_writer)(
                self.object_store.clone(),
                self.schema.clone(),
                self.base_dir.clone(),
                WriterOptions {
                    add_data_dir: true,
                    base_id: None,
                    ..self.options.clone()
                },
            )
            .await?
        };

        Ok((writer, fragment))
    }
}

/// Write and close fragments without publishing a transaction.
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub async fn write_fragments(
    version: ConcreteFileVersion,
    dataset: Option<&Table>,
    object_store: Arc<ObjectStore>,
    base_dir: &Path,
    schema: Schema,
    data: SendableRecordBatchStream,
    params: WriteParams,
    options: FragmentWriteOptions<'_>,
) -> Result<(Vec<Fragment>, Schema)> {
    write_fragments_with_v1_buffer_accounting(
        version,
        dataset,
        object_store,
        base_dir,
        schema,
        data,
        params,
        options,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn write_fragments_with_v1_buffer_accounting(
    version: ConcreteFileVersion,
    dataset: Option<&Table>,
    object_store: Arc<ObjectStore>,
    base_dir: &Path,
    schema: Schema,
    data: SendableRecordBatchStream,
    mut params: WriteParams,
    options: FragmentWriteOptions<'_>,
    v1_buffer_accounting: Option<crate::optimize::budget::V1ChunkedBufferAccounting>,
) -> Result<(Vec<Fragment>, Schema)> {
    let FragmentWriteOptions {
        target_bases_info,
        file_row_counts,
        preassigned_data_file_name,
        inherited_field_ids,
        disable_dictionary_split,
        created_blob_payloads,
        sidecar_rewrite,
        seed_hook,
        pending_single_puts,
    } = options;
    params.max_rows_per_group = params.max_rows_per_group.min(params.max_rows_per_file);
    validate_external_blob_write_params(&params)?;
    let normalized_schema = prepared_to_logical_blob_schema(&schema)?;

    // A writer that spills row lineage into the fragment's own data file
    // carries the hidden columns in its stream. They are not dataset fields:
    // set them aside before the schema is checked against the dataset's and
    // put them back on the schema that is written. This has to come before
    // the blob promotion, which gives every negative field id a new one.
    let (mut normalized_schema, lineage_fields) = split_row_lineage_fields(normalized_schema)?;
    if dataset.is_none() {
        assign_new_table_field_ids(&mut normalized_schema, inherited_field_ids)?;
    }
    let normalized_schema = promote_legacy_blob_schema_for_version(version, normalized_schema)?;
    let mut schema = prepare_write_schema(
        dataset,
        normalized_schema,
        &params,
        version,
        inherited_field_ids,
    )?;
    schema.fields.extend(lineage_fields);
    validate_format_and_blob_schema(&schema, version)?;
    let seeds = if !matches!(params.mode, WriteMode::Overwrite) {
        SeedCollector::for_write(version, dataset, &schema, seed_hook).await?
    } else {
        SeedCollector::disabled()
    };
    let fragments = Box::pin(write_fragments_direct_with_v1_buffer_accounting(
        version,
        dataset,
        object_store,
        base_dir,
        &schema,
        data,
        params,
        target_bases_info,
        seeds,
        file_row_counts,
        preassigned_data_file_name,
        created_blob_payloads,
        disable_dictionary_split,
        sidecar_rewrite,
        v1_buffer_accounting,
        pending_single_puts,
    ))
    .await?;
    Ok((fragments, schema))
}

#[allow(clippy::too_many_arguments)]
pub async fn write_fragments_direct(
    version: ConcreteFileVersion,
    dataset: Option<&Table>,
    object_store: Arc<ObjectStore>,
    base_dir: &Path,
    schema: &Schema,
    data: SendableRecordBatchStream,
    params: WriteParams,
    target_bases_info: Option<Vec<TargetBaseInfo>>,
    seeds: SeedCollector,
    file_row_counts: Option<Vec<usize>>,
    preassigned_data_file_name: Option<Arc<String>>,
    created_blob_payloads: Option<BlobPayloadInventory>,
    disable_dictionary_split: bool,
    sidecar_rewrite: Option<Arc<SidecarRewrite>>,
) -> Result<Vec<Fragment>> {
    write_fragments_direct_with_v1_buffer_accounting(
        version,
        dataset,
        object_store,
        base_dir,
        schema,
        data,
        params,
        target_bases_info,
        seeds,
        file_row_counts,
        preassigned_data_file_name,
        created_blob_payloads,
        disable_dictionary_split,
        sidecar_rewrite,
        None,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn write_fragments_direct_with_v1_buffer_accounting(
    version: ConcreteFileVersion,
    dataset: Option<&Table>,
    object_store: Arc<ObjectStore>,
    base_dir: &Path,
    schema: &Schema,
    data: SendableRecordBatchStream,
    params: WriteParams,
    target_bases_info: Option<Vec<TargetBaseInfo>>,
    seeds: SeedCollector,
    file_row_counts: Option<Vec<usize>>,
    preassigned_data_file_name: Option<Arc<String>>,
    created_blob_payloads: Option<BlobPayloadInventory>,
    disable_dictionary_split: bool,
    sidecar_rewrite: Option<Arc<SidecarRewrite>>,
    v1_buffer_accounting: Option<crate::optimize::budget::V1ChunkedBufferAccounting>,
    pending_single_puts: Option<PendingSinglePutCollector>,
) -> Result<Vec<Fragment>> {
    validate_row_limits(version, &params)?;
    let buffered_reader = if let Some(file_row_counts) = file_row_counts.as_ref() {
        if let Some(rows) = file_row_counts.iter().find(|rows| **rows == 0) {
            return Err(Error::invalid_input(format!(
                "File row counts must be greater than zero, got {rows}"
            )));
        }
        if let Some(rows) = file_row_counts
            .iter()
            .find(|rows| **rows > u32::MAX as usize)
        {
            return Err(Error::invalid_input(format!(
                "File row counts cannot exceed the fragment row capacity of {} rows, got {rows}",
                u32::MAX
            )));
        }
        match version {
            ConcreteFileVersion::V1 => {
                let max_rows_per_group = params.max_rows_per_group;
                let batch_row_counts =
                    file_row_counts
                        .clone()
                        .into_iter()
                        .flat_map(move |file_rows| {
                            (0..file_rows)
                                .step_by(max_rows_per_group)
                                .map(move |offset| (file_rows - offset).min(max_rows_per_group))
                        });
                match v1_buffer_accounting {
                    Some(accounting) => accounting.wrap_chunked_stream(data, move |stream| {
                        chunk_stream_with_sizes(stream, batch_row_counts)
                    }),
                    None => chunk_stream_with_sizes(data, batch_row_counts),
                }
            }
            ConcreteFileVersion::V2_0
            | ConcreteFileVersion::V2_1
            | ConcreteFileVersion::V2_2
            | ConcreteFileVersion::V2_3 => break_stream_with_sizes(data, file_row_counts.clone()),
        }
    } else {
        match version {
            ConcreteFileVersion::V1 => {
                let max_rows_per_group = params.max_rows_per_group;
                match v1_buffer_accounting {
                    Some(accounting) => accounting.wrap_chunked_stream(data, move |stream| {
                        chunk_stream(stream, max_rows_per_group)
                    }),
                    None => chunk_stream(data, max_rows_per_group),
                }
            }
            ConcreteFileVersion::V2_0
            | ConcreteFileVersion::V2_1
            | ConcreteFileVersion::V2_2
            | ConcreteFileVersion::V2_3 => break_stream(data, params.max_rows_per_file)
                .map_ok(|batch| vec![batch])
                .boxed(),
        }
    };
    let external_base_resolver = match version {
        ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3 => {
            blob_base_resolver(dataset, &params, schema, Some((&object_store, base_dir))).await?
        }
        ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0 | ConcreteFileVersion::V2_1 => None,
    };
    // The 2.0 writer stores a null as one more dictionary value and keeps its own key-type
    // check, so its files are not split here. Neither is a write that must produce one
    // file, the preassigned one or a MemWAL generation's; the encoder's key-type check
    // applies to it instead.
    let dictionary_budget = match version {
        ConcreteFileVersion::V2_1 | ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3 => {
            if preassigned_data_file_name.is_some() || disable_dictionary_split {
                None
            } else {
                DictionaryValueBudget::try_new(&ArrowSchema::from(schema))?
            }
        }
        ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0 => None,
    };
    let pending_for_open = pending_single_puts.clone();
    do_write_fragments_impl(
        version,
        dataset,
        object_store,
        base_dir,
        schema,
        buffered_reader,
        params,
        move |object_store, schema, base_dir, options| {
            let sidecar_rewrite = sidecar_rewrite.clone();
            let pending_single_puts = pending_for_open.clone();
            async move {
                let mut options = options;
                options.sidecar_rewrite = sidecar_rewrite;
                options.pending_single_puts = pending_single_puts;
                open_writer(version, &object_store, &schema, &base_dir, options).await
            }
        },
        external_base_resolver,
        target_bases_info,
        seeds,
        file_row_counts,
        preassigned_data_file_name,
        created_blob_payloads,
        dictionary_budget,
        pending_single_puts,
    )
    .await
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::num::NonZeroUsize;
    use std::sync::Mutex;

    use arrow_array::RecordBatchIterator;

    use super::super::{
        InsertBuilder, WriteProgressFn, file::open_current_writer, progress::WriteFragmentProgress,
    };
    use super::*;
    use crate::TableBuilder;
    use crate::blob::{BlobArrayBuilder, BlobFieldOptions, blob_field_with_options};
    use crate::fragment::FragmentCreateBuilder;
    use lance_core::cache::LanceCache;
    use lance_core::datatypes::BlobKind;
    use lance_encoding::{
        constants::{
            COMPRESSION_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
        },
        decoder::{DecoderPlugins, FilterExpression},
    };
    use lance_file::{reader::FileReader, version::LanceFileVersion, writer::FileWriterOptions};
    use lance_io::{
        ReadBatchParams,
        object_store::ObjectStoreParams,
        scheduler::{ScanScheduler, SchedulerConfig},
        stream::RecordBatchStreamAdapter,
        utils::CachedFileSize,
    };
    use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
    use lance_table::format::{BasePath, DataFile};

    fn dedicated_blob_batch(payloads: &[&[u8]]) -> RecordBatch {
        let mut blobs = BlobArrayBuilder::new(payloads.len());
        for payload in payloads {
            blobs.push_bytes(payload).unwrap();
        }
        let field = blob_field_with_options(
            "blob",
            true,
            BlobFieldOptions::default()
                .with_inline_size_threshold(1)
                .with_dedicated_size_threshold(NonZeroUsize::new(2).unwrap()),
        );
        let schema = ArrowSchema::new_with_metadata(
            vec![field],
            std::collections::HashMap::from([(
                lance_table::feature_flags::MANAGED_BLOBS_META_KEY.to_string(),
                "false".to_string(),
            )]),
        );
        RecordBatch::try_new(Arc::new(schema), vec![blobs.finish().unwrap()]).unwrap()
    }

    fn managed_blob_batch(payloads: &[&[u8]]) -> RecordBatch {
        let mut blobs = BlobArrayBuilder::new(payloads.len());
        for payload in payloads {
            blobs.push_bytes(payload).unwrap();
        }
        let field = blob_field_with_options(
            "blob",
            true,
            BlobFieldOptions::default()
                .with_inline_size_threshold(1)
                .with_dedicated_size_threshold(NonZeroUsize::new(8).unwrap()),
        );
        let schema = ArrowSchema::new(vec![field]);
        RecordBatch::try_new(Arc::new(schema), vec![blobs.finish().unwrap()]).unwrap()
    }

    async fn data_file_paths(store: &ObjectStore, dir: &Path) -> BTreeSet<Path> {
        store
            .list(Some(dir.clone()))
            .map_ok(|entry| entry.location)
            .try_collect()
            .await
            .unwrap()
    }

    #[rstest::rstest]
    #[case::primary(None, 1)]
    #[case::primary_after_completed_file(None, 3)]
    #[case::external_dataset_root(Some(true), 3)]
    #[case::external_data_dir(Some(false), 3)]
    #[tokio::test]
    async fn stream_error_cleans_up_unfinished_blob_sidecars(
        #[case] external_is_dataset_root: Option<bool>,
        #[case] batch_rows: usize,
    ) {
        let committed = dedicated_blob_batch(&[b"committed first", b"committed second"]);
        let table = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_3),
                max_rows_per_file: 1,
                ..Default::default()
            })
            .execute(vec![committed])
            .await
            .unwrap();
        assert_eq!(table.count_fragments(), 2);
        let primary_store = table.object_store(None).await.unwrap();
        let primary_dir = table.data_dir();
        let committed_paths = data_file_paths(&primary_store, &primary_dir).await;

        let target = external_is_dataset_root.map(|is_dataset_root| TargetBaseInfo {
            base_id: 1,
            object_store: Arc::new(ObjectStore::memory()),
            base_dir: Path::from("external"),
            is_dataset_root,
        });
        let (write_store, write_dir) = match &target {
            Some(base) => (
                base.object_store.clone(),
                if base.is_dataset_root {
                    base.base_dir.clone().join(DATA_DIR)
                } else {
                    base.base_dir.clone()
                },
            ),
            None => (primary_store.clone(), primary_dir.clone()),
        };
        let before = data_file_paths(&write_store, &write_dir).await;
        let max_rows_per_file = 2;
        let batch = dedicated_blob_batch(&vec![b"uncommitted".as_slice(); batch_rows]);
        let arrow_schema = batch.schema();
        let stream = futures::stream::iter([Ok(batch)]).chain(futures::stream::once({
            let (store, dir, before) = (write_store.clone(), write_dir.clone(), before.clone());
            async move {
                let paths = data_file_paths(&store, &dir).await;
                let new_paths: Vec<_> = paths.difference(&before).collect();
                // Every row has a sidecar. Only full data files are visible.
                assert_eq!(new_paths.len(), batch_rows + batch_rows / max_rows_per_file);
                assert_eq!(
                    new_paths
                        .iter()
                        .filter(|path| path.as_ref().ends_with(".blob"))
                        .count(),
                    batch_rows
                );
                Err(Error::invalid_input("late batch failed"))
            }
        }));
        let error = write_fragments(
            ConcreteFileVersion::V2_3,
            Some(&table),
            primary_store.clone(),
            &table.state.base,
            table.schema().clone(),
            Box::pin(RecordBatchStreamAdapter::new(arrow_schema, stream)),
            WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file,
                ..Default::default()
            },
            FragmentWriteOptions {
                target_bases_info: target.map(|base| vec![base]),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("late batch failed"), "{error}");
        assert_eq!(data_file_paths(&write_store, &write_dir).await, before);
        assert_eq!(
            data_file_paths(&primary_store, &primary_dir).await,
            committed_paths
        );
        let blobs = table.take_blobs_by_indices(&[0, 1], "blob").await.unwrap();
        let expected_payloads = [b"committed first".as_slice(), b"committed second"];
        assert_eq!(blobs.len(), expected_payloads.len());
        for (blob, expected) in blobs.iter().zip(expected_payloads) {
            let blob = blob.as_ref().unwrap();
            assert_eq!(blob.kind(), BlobKind::Dedicated);
            assert_eq!(blob.read().await.unwrap().as_ref(), expected);
        }
    }

    #[rstest::rstest]
    #[case::worker_directory(WriteMode::Create, None)]
    #[case::existing_table(WriteMode::Append, None)]
    #[case::target_base(WriteMode::Append, Some(1))]
    #[tokio::test]
    async fn fragment_stream_error_reclaims_managed_payloads(
        #[case] mode: WriteMode,
        #[case] target_base_id: Option<u32>,
    ) {
        let temp = tempfile::tempdir().unwrap();
        let table_dir = temp.path().join("table");
        let uri = table_dir.to_str().unwrap();
        let target_dir = temp.path().join("target");
        let target_uri = url::Url::from_directory_path(&target_dir)
            .unwrap()
            .to_string();
        let mut params = WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            max_rows_per_file: 2,
            ..Default::default()
        };
        let write_dir = if let Some(base_id) = target_base_id {
            params = params
                .with_initial_bases(vec![BasePath::new(base_id, target_uri.clone(), None, true)])
                .with_base_store_params(&target_uri, ObjectStoreParams::default())
                .with_target_bases(vec![base_id]);
            &target_dir
        } else {
            &table_dir
        };
        let managed_batch = |payloads: &[&[u8]]| {
            let batch = dedicated_blob_batch(payloads);
            let schema =
                batch.schema_ref().as_ref().clone().with_metadata(
                    [(MANAGED_BLOBS_META_KEY.to_string(), "true".to_string())].into(),
                );
            RecordBatch::try_new(Arc::new(schema), batch.columns().to_vec()).unwrap()
        };
        let committed_version = if matches!(mode, WriteMode::Append) {
            let table = InsertBuilder::new(uri)
                .with_params(&WriteParams {
                    max_rows_per_file: 1,
                    ..params.clone()
                })
                .execute(vec![managed_batch(&[
                    b"committed first",
                    b"committed second",
                ])])
                .await
                .unwrap();
            assert_eq!(table.count_fragments(), 2);
            params.initial_bases = None;
            Some(table.version_id())
        } else {
            None
        };
        params.mode = mode;
        let (store, base) = ObjectStore::from_uri(write_dir.to_str().unwrap())
            .await
            .unwrap();
        let blob_dir = base.clone().join("_blobs");
        let committed_payloads = data_file_paths(&store, &blob_dir).await;
        let builder = FragmentCreateBuilder::new(uri).write_params(&params);
        let staged = managed_batch(&[b"previously staged"]);
        let schema = staged.schema();
        let fragments = builder
            .write_fragments(RecordBatchIterator::new([Ok(staged)], schema))
            .await
            .unwrap();
        assert_eq!(fragments.len(), 1);
        let payloads = data_file_paths(&store, &blob_dir).await;
        let staged_paths: Vec<_> = payloads.difference(&committed_payloads).collect();
        assert_eq!(staged_paths.len(), 1);
        let staged_path = staged_paths[0].clone();
        let before = data_file_paths(&store, &base).await;

        let batch = managed_batch(&[b"first payload", b"second payload", b"third payload"]);
        let schema = batch.schema();
        let stream = futures::stream::iter([Ok(batch)]).chain(futures::stream::once({
            let store = store.clone();
            async move {
                let current_payloads = data_file_paths(&store, &blob_dir).await;
                assert_eq!(current_payloads.difference(&payloads).count(), 3);
                Err(Error::invalid_input("late batch failed"))
            }
        }));
        let stream: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream));
        let error = builder.write_fragments(stream).await.unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("late batch failed"), "{error}");
        assert_eq!(data_file_paths(&store, &base).await, before);
        assert_eq!(
            store.read_one_all(&staged_path).await.unwrap().as_ref(),
            b"previously staged"
        );

        if let Some(version) = committed_version {
            let mut builder = TableBuilder::from_uri(uri);
            if target_base_id.is_some() {
                builder = builder.with_base_store_params(target_uri, ObjectStoreParams::default());
            }
            let table = builder.load().await.unwrap();
            assert_eq!(table.version_id(), version);
            assert_eq!(table.count_rows().await.unwrap(), 2);
            let blobs = table.take_blobs_by_indices(&[0, 1], "blob").await.unwrap();
            assert_eq!(blobs.len(), 2);
            for (blob, expected) in blobs
                .iter()
                .zip([b"committed first".as_slice(), b"committed second"])
            {
                let blob = blob.as_ref().unwrap();
                assert_eq!(blob.kind(), BlobKind::Managed);
                assert_eq!(blob.read().await.unwrap().as_ref(), expected);
            }
        } else {
            assert!(!table_dir.join("_versions").exists());
        }
    }

    #[rstest::rstest]
    #[case::primary(None)]
    #[case::external_dataset_root(Some(true))]
    #[case::external_data_dir(Some(false))]
    #[tokio::test]
    async fn stream_error_cleans_up_managed_blob_payloads(
        #[case] external_is_dataset_root: Option<bool>,
    ) {
        let committed = managed_blob_batch(&[b"pack", b"committed dedicated"]);
        let table = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_3),
                max_rows_per_file: 1,
                ..Default::default()
            })
            .execute(vec![committed])
            .await
            .unwrap();
        let primary_store = table.object_store(None).await.unwrap();
        let primary_blobs_dir = table.state.base.clone().join(crate::paths::BLOBS_DIR);
        let committed_blobs = data_file_paths(&primary_store, &primary_blobs_dir).await;
        assert_eq!(committed_blobs.len(), 2);

        let target = external_is_dataset_root.map(|is_dataset_root| TargetBaseInfo {
            base_id: 1,
            object_store: Arc::new(ObjectStore::memory()),
            base_dir: Path::from("external"),
            is_dataset_root,
        });
        let (write_store, write_blobs_dir) = match &target {
            Some(base) => (
                base.object_store.clone(),
                base.base_dir.clone().join(crate::paths::BLOBS_DIR),
            ),
            None => (primary_store.clone(), primary_blobs_dir.clone()),
        };
        let before_blobs = data_file_paths(&write_store, &write_blobs_dir).await;
        let batch = managed_blob_batch(&[b"p1", b"dedicated uncommitted"]);
        let arrow_schema = batch.schema();
        let stream = futures::stream::iter([Ok(batch)]).chain(futures::stream::once({
            let (store, dir, before) = (
                write_store.clone(),
                write_blobs_dir.clone(),
                before_blobs.clone(),
            );
            async move {
                let paths = data_file_paths(&store, &dir).await;
                assert!(
                    paths.difference(&before).count() >= 2,
                    "first batch must have flushed managed _blobs/*.blob payloads before failure"
                );
                Err(Error::invalid_input("late batch failed"))
            }
        }));
        let error = write_fragments(
            ConcreteFileVersion::V2_3,
            Some(&table),
            primary_store.clone(),
            &table.state.base,
            table.schema().clone(),
            Box::pin(RecordBatchStreamAdapter::new(arrow_schema, stream)),
            WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file: 2,
                ..Default::default()
            },
            FragmentWriteOptions {
                target_bases_info: target.map(|base| vec![base]),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("late batch failed"), "{error}");
        assert_eq!(
            data_file_paths(&write_store, &write_blobs_dir).await,
            before_blobs
        );
        assert_eq!(
            data_file_paths(&primary_store, &primary_blobs_dir).await,
            committed_blobs
        );
    }

    struct FailOnFinish {
        writer: Box<dyn GenericWriter>,
        store: Arc<ObjectStore>,
        data_dir: Path,
    }

    #[lance_derive::async_trait]
    impl GenericWriter for FailOnFinish {
        async fn write(&mut self, batches: &[RecordBatch]) -> Result<()> {
            self.writer.write(batches).await
        }

        fn data_file_path(&self) -> (&str, Option<u32>) {
            self.writer.data_file_path()
        }

        async fn tell(&mut self) -> Result<u64> {
            self.writer.tell().await
        }

        async fn finish(&mut self) -> Result<(u32, DataFile)> {
            let paths = data_file_paths(&self.store, &self.data_dir).await;
            assert_eq!(paths.len(), 1);
            assert!(paths.iter().all(|path| path.as_ref().ends_with(".blob")));
            Err(Error::io("data file finish failed"))
        }
    }

    #[rstest::rstest]
    #[case::row_limit(1)]
    #[case::end_of_stream(2)]
    #[tokio::test]
    async fn finish_error_cleans_up_unfinished_blob_sidecars(#[case] max_rows_per_file: usize) {
        let store = Arc::new(ObjectStore::memory());
        let base = Path::from("table");
        let batch = dedicated_blob_batch(&[b"uncommitted"]);
        let schema = Schema::try_from(batch.schema_ref().as_ref()).unwrap();
        let error = do_write_fragments_impl(
            ConcreteFileVersion::V2_3,
            None,
            store.clone(),
            &base,
            &schema,
            futures::stream::iter([Ok(vec![batch])]).boxed(),
            WriteParams {
                max_rows_per_file,
                ..Default::default()
            },
            async |store, schema, base, options| {
                let writer =
                    open_writer(ConcreteFileVersion::V2_3, &store, &schema, &base, options).await?;
                Ok(Box::new(FailOnFinish {
                    writer,
                    store,
                    data_dir: base.join(DATA_DIR),
                }) as Box<dyn GenericWriter>)
            },
            None,
            None,
            SeedCollector::disabled(),
            None,
            None,
            None,
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::IO { .. }));
        assert!(
            error.to_string().contains("data file finish failed"),
            "{error}"
        );
        assert!(
            data_file_paths(&store, &base.join(DATA_DIR))
                .await
                .is_empty()
        );
    }

    #[derive(Debug)]
    struct FailOnComplete;

    #[lance_derive::async_trait]
    impl WriteFragmentProgress for FailOnComplete {
        async fn begin(&self, _fragment: &Fragment) -> Result<()> {
            Ok(())
        }

        async fn complete(&self, _fragment: &Fragment) -> Result<()> {
            Err(Error::invalid_input("completion callback failed"))
        }
    }

    #[tokio::test]
    async fn progress_error_preserves_reused_blob_data_file() {
        let batch = dedicated_blob_batch(&[b"committed"]);
        let name = "reserved.lance";
        let params = WriteParams::with_storage_version(LanceFileVersion::V2_3);
        let table = InsertBuilder::new("memory://")
            .with_params(&params)
            .with_preassigned_data_file_name(name)
            .execute(vec![batch.clone()])
            .await
            .unwrap();
        let store = table.object_store(None).await.unwrap();
        let dir = table.data_dir();
        let before = data_file_paths(&store, &dir).await;
        assert_eq!(before.len(), 2);

        let error = InsertBuilder::new(&table)
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                progress: Arc::new(FailOnComplete),
                ..params
            })
            .with_preassigned_data_file_name(name)
            .execute(vec![batch])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains("completion callback failed"),
            "{error}"
        );
        assert_eq!(data_file_paths(&store, &dir).await, before);
        let blobs = table.take_blobs_by_indices(&[0], "blob").await.unwrap();
        assert_eq!(
            blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"committed"
        );
    }

    #[rstest::rstest]
    #[case::chunked_at_limit(false, 128, &[3, 3])]
    #[case::chunked_below_limit(false, 129, &[6])]
    #[case::zipped_at_limit(true, 128, &[3, 3])]
    #[case::zipped_below_limit(true, 129, &[6])]
    #[tokio::test]
    async fn fragment_byte_limit_counts_pending_page_buffers(
        #[case] zipped: bool,
        #[case] max_bytes_per_file: usize,
        #[case] expected_rows: &[usize],
    ) {
        // Each page has one aligned values buffer and one aligned initialization
        // buffer. The first write hands just the values buffer to the object writer.
        let batch = if zipped {
            let values = Arc::new(arrow_array::StringArray::from(vec!["one", "two", "three"]));
            let field = arrow_schema::Field::new("value", arrow_schema::DataType::Utf8, false)
                .with_metadata(std::collections::HashMap::from([
                    (
                        STRUCTURAL_ENCODING_META_KEY.into(),
                        STRUCTURAL_ENCODING_FULLZIP.into(),
                    ),
                    (COMPRESSION_META_KEY.into(), "none".into()),
                ]));
            RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![values]).unwrap()
        } else {
            arrow_array::record_batch!(("value", Int32, [7, -4, 13])).unwrap()
        };
        let schema = Schema::try_from(batch.schema_ref().as_ref()).unwrap();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch.clone()), Ok(batch.clone())]),
        ));
        let stats = Arc::new(Mutex::new(Vec::new()));
        let progress = stats.clone();
        let store = Arc::new(ObjectStore::memory());
        let base = Path::from("pending-page-buffers");
        let (fragments, _) = write_fragments(
            ConcreteFileVersion::V2_3,
            None,
            store.clone(),
            &base,
            schema,
            stream,
            WriteParams {
                max_bytes_per_file,
                file_writer_options: Some(FileWriterOptions {
                    data_cache_bytes: Some(1),
                    ..Default::default()
                }),
                write_progress: Some(WriteProgressFn::new(move |stats| {
                    progress.lock().unwrap().push(stats);
                })),
                ..Default::default()
            },
            FragmentWriteOptions::default(),
        )
        .await
        .unwrap();
        let fragment_rows: Vec<_> = fragments
            .iter()
            .map(|fragment| fragment.physical_rows.unwrap())
            .collect();
        assert_eq!(fragment_rows, expected_rows);
        {
            let stats = stats.lock().unwrap();
            assert_eq!(stats[0].bytes_written, 64);
            assert_eq!(stats[0].rows_written, 3);
            assert_eq!(stats[0].files_written, 0);
        }
        let scheduler = ScanScheduler::new(store, SchedulerConfig::default_for_testing());
        let mut actual = Vec::new();
        for fragment in fragments {
            let path = base
                .clone()
                .join(DATA_DIR)
                .join(fragment.files[0].path.as_str());
            let file = scheduler
                .open_file(&path, &CachedFileSize::unknown())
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
            let mut batches = reader
                .read_stream(
                    ReadBatchParams::RangeFull,
                    6,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap();
            while let Some(decoded) = batches.try_next().await.unwrap() {
                actual.push(decoded);
            }
        }
        let expected =
            arrow_select::concat::concat_batches(&batch.schema(), [&batch, &batch]).unwrap();
        assert_eq!(
            arrow_select::concat::concat_batches(&batch.schema(), &actual).unwrap(),
            expected
        );
    }

    async fn open_v2_1_test_writer(
        object_store: Arc<ObjectStore>,
        schema: Schema,
        base_dir: Path,
        options: WriterOptions,
    ) -> Result<Box<dyn GenericWriter>> {
        open_current_writer(
            |object_writer, schema, filename, base_id, options| {
                let writer =
                    lance_file::versions::v2_1::create_writer(object_writer, schema, options)?
                        .into();
                let mut data_file = DataFile::new_unstarted(filename, ConcreteFileVersion::V2_1);
                data_file.base_id = base_id;
                Ok((writer, data_file))
            },
            &object_store,
            &schema,
            &base_dir,
            options,
        )
        .await
    }

    #[tokio::test]
    async fn test_explicit_data_file_bases_writer_generator() {
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_io::object_store::ObjectStore;
        use std::sync::Arc;

        // Create test schema
        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        // Create in-memory object store
        let object_store = Arc::new(ObjectStore::memory());
        let base_dir = Path::from("test/bucket2");

        // Test WriterGenerator with explicit data file bases configuration
        let target_bases = vec![TargetBaseInfo {
            base_id: 2,
            object_store: object_store.clone(),
            base_dir: base_dir.clone(),
            is_dataset_root: false, // Test uses direct data directory
        }];
        let writer_generator = WriterGenerator::new(
            object_store.clone(),
            &base_dir,
            &schema,
            open_v2_1_test_writer,
            Some(target_bases),
            WriterOptions::default(),
        );

        // Create a writer
        let (writer, fragment) = writer_generator.new_writer().await.unwrap();

        // Verify fragment is created
        assert_eq!(fragment.id, 0); // Temporary ID

        // Verify writer is created (we can't test much more without writing data)
        drop(writer); // Clean up
    }

    #[tokio::test]
    async fn test_writer_with_base_id() {
        use arrow_array::Int32Array;
        use arrow_array::RecordBatch;
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_io::object_store::ObjectStore;
        use std::sync::Arc;

        // Create test data
        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();

        // Create in-memory object store and writer
        let object_store = Arc::new(ObjectStore::memory());
        let base_dir = Path::from("test/bucket2");

        let mut inner_writer = open_writer(
            LanceFileVersion::Stable.resolve(),
            &object_store,
            &schema,
            &base_dir,
            WriterOptions {
                add_data_dir: false, // Don't add /data
                ..Default::default()
            },
        )
        .await
        .unwrap();

        // Write data
        inner_writer.write(&[batch]).await.unwrap();

        // Finish and manually set base_id
        let base_id = 2u32;
        let (_num_rows, mut data_file) = inner_writer.finish().await.unwrap();
        data_file.base_id = Some(base_id);

        assert_eq!(data_file.base_id, Some(base_id));
        assert!(!data_file.path.is_empty());
    }

    #[tokio::test]
    async fn test_round_robin_target_base_selection() {
        use arrow_array::Int32Array;
        use arrow_array::RecordBatch;
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_io::object_store::ObjectStore;
        use std::sync::Arc;

        // Create test schema
        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        // Create in-memory object stores for different bases
        let store1 = Arc::new(ObjectStore::memory());
        let store2 = Arc::new(ObjectStore::memory());
        let store3 = Arc::new(ObjectStore::memory());

        // Create WriterGenerator with multiple target bases
        let target_bases = vec![
            TargetBaseInfo {
                base_id: 1,
                object_store: store1.clone(),
                base_dir: Path::from("base1"),
                is_dataset_root: false,
            },
            TargetBaseInfo {
                base_id: 2,
                object_store: store2.clone(),
                base_dir: Path::from("base2"),
                is_dataset_root: false,
            },
            TargetBaseInfo {
                base_id: 3,
                object_store: store3.clone(),
                base_dir: Path::from("base3"),
                is_dataset_root: false,
            },
        ];

        let writer_generator = WriterGenerator::new(
            Arc::new(ObjectStore::memory()),
            &Path::from("default"),
            &schema,
            open_v2_1_test_writer,
            Some(target_bases),
            WriterOptions::default(),
        );

        // Create test batch
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();

        // Create multiple writers and verify round-robin selection
        let mut base_ids = Vec::new();
        for _ in 0..6 {
            let (mut writer, _fragment) = writer_generator.new_writer().await.unwrap();
            writer.write(std::slice::from_ref(&batch)).await.unwrap();
            let (_num_rows, data_file) = writer.finish().await.unwrap();
            base_ids.push(data_file.base_id.unwrap());
        }

        // Verify round-robin pattern: 1, 2, 3, 1, 2, 3
        assert_eq!(base_ids, vec![1, 2, 3, 1, 2, 3]);
    }
}
