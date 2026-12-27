// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet, VecDeque};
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
use lance_file::writer::FileWriterOptions;
use lance_io::object_writer::PendingSinglePutCollector;
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_io::stream::SendableRecordBatchStream;
use lance_io::stream::chunker::{
    break_stream, break_stream_with_sizes, chunk_stream, chunk_stream_with_sizes,
};
use lance_table::format::column_manifest::{default_column_group_pack_size, field_contains_blob};
use lance_table::format::{DataFile, Fragment};
use tracing::info;

use super::bases::blob_base_resolver;
use super::create_groups::{
    CreateGroupPlan, is_groupable_top_level, is_v2_create, is_v2_overwrite, plan_create_groups,
    plan_group_base_ids, plan_group_field_ids, plan_overwrite_groups,
};
use super::dictionary_budget::DictionaryValueBudget;
use super::file::{GenericWriter, WriterOptions, open_writer};
use super::schema::{
    prepare_write_schema, promote_legacy_blob_schema_for_version, split_row_lineage_fields,
    validate_external_blob_write_params, validate_format_and_blob_schema, validate_row_limits,
};
use super::schema_adapter::SchemaAdapter;
use super::seeds::{SeedCollector, WriteSeedHook};
use super::{ColumnGroupMode, PRIMARY_BASE_ID, TargetBaseInfo, WriteMode, WriteParams, WriteStats};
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
    /// Object stores for the false bases a grouped write targets: the
    /// `initial_bases` a grouped create registers, or the registered bases a
    /// grouped overwrite places groups on. Also used to reclaim files on those
    /// bases when the write fails.
    pub initial_base_targets: Option<Vec<TargetBaseInfo>>,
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

/// The column groups a write should produce, one file per group.
///
/// A grouped write emits one data file per group instead of one all-column
/// file, so the commit can place every file in its group without a regrouping
/// rewrite. Two entries produce per-group files: a grouped create (the planned
/// initial layout) and a grouped overwrite with explicit specs (the complete
/// new layout). A table with persisted column-group definitions always writes
/// through the grouped writer, even when it has a single group: the group's
/// base may not be the dataset root, and fields outside the groups (ungrouped
/// columns, blobs, spilled lineage) still need their own root file.
///
/// Returns `None` when the write must use the single-file path: a plain (L0)
/// table, an empty B layout with no groups to place, or a derived layout that
/// fits in one file. A fallback that would produce a single file on a table
/// with persisted groups (V1 files, dictionary-typed columns, a fixed output
/// name, target bases, or a plain overwrite) is refused before any file is
/// written rather than silently placing group data on the wrong base or in a
/// cross-group file.
fn planned_write_groups(
    version: ConcreteFileVersion,
    dataset: Option<&Table>,
    schema: &Schema,
    params: &WriteParams,
    has_preassigned_name: bool,
    has_target_bases: bool,
) -> Result<Option<Vec<Vec<i32>>>> {
    let v2_create = dataset.is_none() && is_v2_create(params);
    let v2_overwrite = is_v2_overwrite(params, dataset);
    if v2_create || v2_overwrite {
        // The write entry rejects a fixed output name and round-robin target
        // bases for a grouped write before it gets here; keep the legacy
        // single-file fallback for callers that reach the planner directly.
        if has_preassigned_name || has_target_bases {
            return Ok(None);
        }
        if matches!(version, ConcreteFileVersion::V1) || schema.has_dictionary_types() {
            // V1 files and dictionary-typed schemas keep the single-file writer,
            // which cannot be split per group. The write still commits the
            // definitions, but every group must be a root group: a false-base
            // group would leave its data file on the wrong base.
            let plan = plan_group_layout(dataset, params, schema)?;
            if plan.groups.iter().any(|group| group.base_id.is_some()) {
                return Err(Error::not_supported(
                    "a group placed on a non-root base needs one data file per group, which a \
                     V1 file format or a dictionary-typed schema cannot produce"
                        .to_string(),
                ));
            }
            return Ok(None);
        }
        let plan = plan_group_layout(dataset, params, schema)?;
        let groups = plan_group_field_ids(schema, &plan)?;
        if groups.is_empty() {
            return Err(Error::invalid_input(
                "a column-group layout needs at least one group",
            ));
        }
        // A single root group stays on the single-file writer only when that
        // file can belong to the group: one all-column file at the root is both
        // the group's file and the fragment's only file. If the schema also has
        // ungrouped root fields (a blob or spilled lineage column), the publish
        // split keeps the shared file at the root and the group would end up
        // with no file at all; use the grouped writer so the group and the
        // ungrouped fields get separate files. A single group on a false base
        // must be written to that base, which only the grouped writer does.
        let grouped: HashSet<i32> = groups.iter().flatten().copied().collect();
        // A file carrying a blob or spilled lineage field always stays in the
        // root manifest, even if a future definition lists the field as a
        // group member. Exclude those fields from the single-file shortcut too.
        let has_root_only_fields = schema.fields.iter().any(|field| {
            !grouped.contains(&field.id)
                || field_contains_blob(field)
                || lance_core::row_lineage_field_id(&field.name) == Some(field.id)
        });
        if groups.len() == 1 && plan.groups[0].base_id.is_none() && !has_root_only_fields {
            return Ok(None);
        }
        return Ok(Some(groups));
    }

    // A table that has already been in the B layout keeps its persisted
    // definitions as the authoritative layout for every later write.
    let persisted_definitions = match dataset {
        Some(dataset) if dataset.manifest.has_column_groups() => {
            Some(dataset.manifest.effective_column_groups()?)
        }
        _ => None,
    };
    let has_persisted_groups = persisted_definitions
        .as_ref()
        .is_some_and(|definitions| !definitions.is_empty());

    if has_persisted_groups {
        // A single-file write cannot place each group's columns on the group's
        // base or keep separate groups out of one file. Refuse the fallback
        // before any data file is written and tell the caller how to proceed.
        if has_preassigned_name {
            return Err(grouped_write_fallback_error(
                "a preassigned data-file name requires a single output file",
            ));
        }
        if has_target_bases {
            return Err(grouped_write_fallback_error(
                "explicit target/output bases route every file round-robin instead of per group",
            ));
        }
        if matches!(version, ConcreteFileVersion::V1) {
            return Err(grouped_write_fallback_error(
                "V1 data files cannot be split into one file per column group",
            ));
        }
        if schema.has_dictionary_types() {
            return Err(grouped_write_fallback_error(
                "a dictionary-typed schema cannot be split into one file per column group",
            ));
        }
        if matches!(params.mode, WriteMode::Overwrite) {
            // A grouped overwrite with explicit specs was handled above; a
            // plain overwrite would clear the persisted layout and write one
            // file.
            return Err(Error::invalid_input(
                "overwriting a column-group table requires explicit \
                 WriteParams.column_group_specs; groups are never cleared or re-created \
                 implicitly. Pass one spec per group (the column_groups mode does not apply \
                 to overwrite)"
                    .to_string(),
            ));
        }
    }

    // Schema sharding requires every top-level field to belong to a group. A
    // write that would leave user fields ungrouped at the root (including any
    // write to an empty B layout with sharding enabled) is refused before it
    // writes files; `split_for_storage` would otherwise only catch it when a
    // pack size happens to be configured.
    if let Some(dataset) = dataset
        && dataset.manifest.has_column_groups()
        && dataset.manifest.column_groups_shard_schema()
    {
        let grouped: HashSet<i32> = persisted_definitions
            .as_deref()
            .unwrap_or_default()
            .iter()
            .flat_map(|definition| definition.field_ids.iter().copied())
            .collect();
        let uncovered: Vec<i32> = schema
            .fields
            .iter()
            .filter(|field| {
                // Hidden row-lineage columns are not dataset schema fields and
                // stay at the root by design.
                lance_core::row_lineage_field_id(&field.name) != Some(field.id)
                    && !grouped.contains(&field.id)
            })
            .map(|field| field.id)
            .collect();
        if !uncovered.is_empty() {
            return Err(Error::not_supported(format!(
                "column-group schema sharding is enabled, so every top-level field must belong \
                 to a group; fields {uncovered:?} are ungrouped. Add them with \
                 add_columns_with_groups or disable {} before writing",
                lance_table::format::column_manifest::COLUMN_GROUPS_SHARD_SCHEMA_KEY
            )));
        }
    }

    // Blob files carry sidecars and spilled lineage must stay in the root, so
    // neither can share a group file.
    let groupable = |field: &Field| is_groupable_top_level(field);
    let (groups, persisted): (Vec<Vec<i32>>, bool) = if dataset.is_some() {
        // Only persisted definitions produce per-group files on an existing
        // table: a plain (L0) table keeps the single-file writer, and a
        // configured pack size no longer derives groups for its first write
        // (including an empty table). Groups come from explicit definitions
        // only.
        let Some(definitions) = persisted_definitions.as_ref() else {
            return Ok(None);
        };
        // Keep the persisted layout: appends and rewrites add files to the
        // groups the table already has. Membership comes from the
        // authoritative definitions; the references carry no membership.
        let groups = definitions
            .iter()
            .map(|definition| {
                definition
                    .field_ids
                    .iter()
                    .copied()
                    .filter(|field| schema.field_by_id(*field).is_some_and(&groupable))
                    .collect::<Vec<_>>()
            })
            .filter(|group| !group.is_empty())
            .collect();
        (groups, true)
    } else {
        let pack_size = match params.column_groups {
            ColumnGroupMode::Disabled => return Ok(None),
            ColumnGroupMode::Fixed(pack_size) => pack_size,
            ColumnGroupMode::Auto => default_column_group_pack_size(schema),
        };
        if pack_size == 0 {
            return Ok(None);
        }
        let fields: Vec<i32> = schema
            .fields
            .iter()
            .filter(|field| groupable(field))
            .map(|field| field.id)
            .collect();
        (
            fields.chunks(pack_size).map(<[i32]>::to_vec).collect(),
            false,
        )
    };
    if groups.is_empty() {
        // An empty B layout has no group to place: ungrouped data stays at the
        // root and uses the single-file writer.
        return Ok(None);
    }
    if persisted {
        // A persisted layout, even with one group, always goes through the
        // grouped writer: the group's base is authoritative and fields outside
        // the groups need their own root file.
        return Ok(Some(groups));
    }
    if groups.len() <= 1 {
        return Ok(None);
    }
    let grouped: HashSet<i32> = groups.iter().flatten().copied().collect();
    let root_bucket = usize::from(
        schema
            .fields
            .iter()
            .any(|field| !grouped.contains(&field.id)),
    );
    let files_per_fragment = groups.len() + root_bucket;
    if files_per_fragment > lance_table::format::MAX_COLUMN_GROUP_FILES_PER_FRAGMENT {
        return Err(Error::invalid_input(format!(
            "column group layout needs {files_per_fragment} files per fragment, \
             exceeds the limit of {}",
            lance_table::format::MAX_COLUMN_GROUP_FILES_PER_FRAGMENT
        )));
    }
    Ok(Some(groups))
}

/// Error for a write that would fall back to the single-file writer on a table
/// with persisted column groups.
fn grouped_write_fallback_error(reason: &str) -> Error {
    Error::not_supported(format!(
        "a write to a column-group table with persisted groups cannot fall back to a single \
         file ({reason}); it could place a group's data on the wrong base or mix groups in one \
         file. Write one file per group (V2 file format, no dictionary-typed columns, no fixed \
         output name and no target bases), or change the layout with an explicit \
         RegroupColumnGroupsRequest / overwrite with column_group_specs."
    ))
}

/// Plan the explicit layout of a grouped create or grouped overwrite.
fn plan_group_layout(
    dataset: Option<&Table>,
    params: &WriteParams,
    schema: &Schema,
) -> Result<CreateGroupPlan> {
    if let Some(table) = dataset
        && is_v2_overwrite(params, Some(table))
    {
        return plan_overwrite_groups(params, schema, &table.manifest.base_paths);
    }
    plan_create_groups(params, schema)?
        .ok_or_else(|| Error::internal("a grouped write did not produce a column group plan"))
}

#[allow(clippy::too_many_arguments)]
async fn do_write_fragments_impl<OpenWriter, OpenWriterFuture>(
    version: ConcreteFileVersion,
    dataset: Option<&Table>,
    storage: Arc<Storage>,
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
    write_groups: Option<Vec<Vec<i32>>>,
    group_base_ids: Option<Vec<Option<u32>>>,
    initial_base_targets: Option<Vec<TargetBaseInfo>>,
) -> Result<Vec<Fragment>>
where
    OpenWriter: Fn(Arc<Storage>, Schema, Path, WriterOptions) -> OpenWriterFuture + Send + Sync,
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
    let group_targets = if let Some(group_base_ids) = group_base_ids {
        let mut targets = Vec::with_capacity(group_base_ids.len());
        for base_id in group_base_ids {
            match (dataset, base_id) {
                (Some(dataset), Some(base_id)) => targets.push(Some(GroupWriterTarget {
                    storage: dataset.storage(Some(base_id)).await?,
                    data_dir: dataset.view().data_file_dir_for_base(Some(base_id))?,
                    base_id: Some(base_id),
                })),
                // A grouped create has no table to resolve bases against yet:
                // its initial bases were opened when the write resolved them.
                (None, Some(base_id)) => {
                    let base = initial_base_targets
                        .as_ref()
                        .and_then(|bases| bases.iter().find(|base| base.base_id == base_id))
                        .ok_or_else(|| {
                            Error::internal(format!(
                                "grouped create targets base id {base_id}, which was not resolved \
                                 from initial_bases"
                            ))
                        })?;
                    if base.is_dataset_root {
                        return Err(Error::invalid_input(format!(
                            "base id {base_id} ('{}') is a dataset root (is_dataset_root=true) \
                             and cannot store column-group data",
                            base.base_dir
                        )));
                    }
                    targets.push(Some(GroupWriterTarget {
                        storage: base.storage.clone(),
                        data_dir: base.base_dir.clone(),
                        base_id: Some(base.base_id),
                    }));
                }
                _ => targets.push(None),
            }
        }
        Some(targets)
    } else {
        None
    };
    let cleanup_bases = collect_cleanup_bases(
        target_bases_info.as_deref(),
        initial_base_targets.as_deref(),
        group_targets.as_deref(),
    );
    let writer_generator = WriterGenerator::new(
        storage.clone(),
        base_dir,
        schema,
        open_writer,
        target_bases_info,
        options,
        write_groups,
        group_targets,
    );
    let mut writer: Option<Box<dyn FragmentWriter>> = None;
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

                    let (written_bytes, largest_encoded_bytes) = active_writer.sizes().await?;
                    current_encoded_bytes = largest_encoded_bytes;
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
                    w.flush_seeds(&mut seeds).await?;
                    let (num_rows, data_files) = w.finish().await?;
                    writer = None;
                    let mut file_bytes = 0u64;
                    for data_file in &data_files {
                        info!(target: TRACE_FILE_AUDIT, mode=AUDIT_MODE_CREATE, r#type=AUDIT_TYPE_DATA, path = &data_file.path);
                        file_bytes += data_file.file_size_bytes.get().map_or(0, |s| s.get());
                    }
                    debug_assert_eq!(num_rows as usize, num_rows_in_current_file);
                    bytes_completed += file_bytes;
                    rows_completed += num_rows as u64;
                    files_written += data_files.len() as u32;
                    last_fragment.physical_rows = Some(num_rows as usize);
                    last_fragment.files.extend(data_files);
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
            w.flush_seeds(&mut seeds).await?;
            let (num_rows, data_files) = w.finish().await?;
            writer = None;
            let mut file_bytes = 0u64;
            for data_file in &data_files {
                info!(target: TRACE_FILE_AUDIT, mode=AUDIT_MODE_CREATE, r#type=AUDIT_TYPE_DATA, path = &data_file.path);
                file_bytes += data_file.file_size_bytes.get().map_or(0, |s| s.get());
            }
            bytes_completed += file_bytes;
            rows_completed += num_rows as u64;
            files_written += data_files.len() as u32;
            last_fragment.physical_rows = Some(num_rows as usize);
            last_fragment.files.extend(data_files);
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
            let cleanup_blob_sidecars = schema.fields_pre_order().any(Field::is_blob_v2);
            cleanup_failed_write(
                &storage,
                base_dir,
                cleanup_bases.as_deref(),
                &fragments,
                &mut writer,
                cleanup_blob_sidecars,
            )
            .await;
            if let Some(local_blob_payloads) = local_blob_payloads {
                local_blob_payloads.delete_all().await;
            }
        } else {
            drop(writer.take());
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

/// Bases a failed grouped write must reclaim files from.
///
/// A create's initial bases, an overwrite's registered group bases, explicit
/// write targets, and the persisted group bases an append resolves from the
/// table's definitions all own files the writer may already have finished.
/// The last set is only known after `group_targets` is resolved.
fn collect_cleanup_bases(
    target_bases_info: Option<&[TargetBaseInfo]>,
    initial_base_targets: Option<&[TargetBaseInfo]>,
    group_targets: Option<&[Option<GroupWriterTarget>]>,
) -> Option<Vec<TargetBaseInfo>> {
    let mut cleanup_bases = target_bases_info.unwrap_or_default().to_vec();
    let mut push_unique = |base: TargetBaseInfo| {
        if !cleanup_bases
            .iter()
            .any(|existing| existing.base_id == base.base_id)
        {
            cleanup_bases.push(base);
        }
    };
    if let Some(initial) = initial_base_targets {
        for base in initial {
            push_unique(base.clone());
        }
    }
    if let Some(group_targets) = group_targets {
        for target in group_targets.iter().flatten() {
            let Some(base_id) = target.base_id else {
                continue;
            };
            push_unique(TargetBaseInfo {
                base_id,
                storage: target.storage.clone(),
                // Group targets resolve directly to the directory that holds
                // data files (a registered base's data dir, or a data-only
                // base root), so cleanup must not append `/data`.
                base_dir: target.data_dir.clone(),
                is_dataset_root: false,
            });
        }
    }
    (!cleanup_bases.is_empty()).then_some(cleanup_bases)
}

/// Best-effort cleanup of data files for fragments that were written but not committed.
///
/// Contract:
/// - Errors from individual `delete` calls are logged and swallowed, never returned —
///   callers should propagate the original write error.
/// - Files in the dataset's default storage (`base_id == None`) are deleted via
///   `storage`; files whose `base_id` matches an entry in `target_bases` are
///   deleted via that base's object store. Files in bases not listed in
///   `target_bases` are skipped because we don't have their object stores here.
/// - Safe to call with an empty slice.
/// - Must be called before the fragments are committed, otherwise live data may be deleted.
pub async fn cleanup_data_fragments(
    storage: &Storage,
    base_dir: &Path,
    target_bases: Option<&[TargetBaseInfo]>,
    fragments: &[Fragment],
) {
    cleanup_fragment_files(storage, base_dir, target_bases, fragments, &[]).await;
}

/// Remove uncommitted data files (for example column-patch files) and their
/// associated Blob v2 sidecar directories.
///
/// Must only be called before commit or after confirmed `NotPublished` failure.
pub async fn cleanup_data_files(
    storage: &Storage,
    base_dir: &Path,
    target_bases: Option<&[TargetBaseInfo]>,
    files: &[DataFile],
) {
    let entries: Vec<(&str, Option<u32>)> = files
        .iter()
        .map(|file| (file.path.as_str(), file.base_id))
        .collect();
    cleanup_written_file_entries(storage, base_dir, target_bases, &entries).await;
}

async fn cleanup_fragment_files(
    storage: &Storage,
    base_dir: &Path,
    target_bases: Option<&[TargetBaseInfo]>,
    fragments: &[Fragment],
    unfinished_files: &[(String, Option<u32>)],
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
        .chain(
            unfinished_files
                .iter()
                .map(|(name, base_id)| (name.as_str(), *base_id)),
        )
        .collect();
    cleanup_written_file_entries(storage, base_dir, target_bases, &entries).await;
}

async fn cleanup_written_file_entries(
    storage: &Storage,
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
                    (base_info.storage.as_ref(), dir)
                }
                None => {
                    skipped_external += 1;
                    continue;
                }
            }
        } else {
            (storage, data_dir.clone())
        };

        let path = file_dir.clone().join(name);
        match store.delete(&path).await {
            Ok(()) => {
                info!(target: TRACE_FILE_AUDIT, mode=AUDIT_MODE_DELETE, r#type=AUDIT_TYPE_DATA, path = name);
            }
            Err(lance_io::storage::Error::NotFound { .. }) => {}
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
                Err(e) if !matches!(e, lance_io::storage::Error::NotFound { .. }) => {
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

/// Writer for one fragment: a single file, or one file per column group.
///
/// The outer loop in [`do_write_fragments_impl`] owns fragmentation: it decides
/// when a fragment ends (row or byte limits) and hands every batch to this
/// writer. A grouped write only fans each batch out to its per-group writers, so
/// every file of a fragment shares the same rows.
#[lance_derive::async_trait]
trait FragmentWriter: Send {
    async fn write(&mut self, batches: &[RecordBatch]) -> Result<()>;
    fn prepare_for_flush(&mut self);
    /// Bytes written across the fragment (progress) and the largest single
    /// file's encoded size, including pending encoded buffers (what
    /// `max_bytes_per_file` bounds).
    async fn sizes(&mut self) -> Result<(u64, u64)>;
    /// Embed the pending index seeds in the file(s) that own their columns.
    async fn flush_seeds(&mut self, seeds: &mut SeedCollector) -> Result<()>;
    /// Finish every file of the fragment; all report the same row count.
    async fn finish(&mut self) -> Result<(u32, Vec<DataFile>)>;
    /// Files finished before a later one failed, so the caller can clean them up.
    fn take_finished(&mut self) -> Vec<DataFile>;
    /// Paths of files still open, so the caller can clean up sidecars they
    /// already published (blob v2).
    fn unfinished_data_file_paths(&self) -> Vec<(String, Option<u32>)>;
}

/// [`FragmentWriter`] for a write that produces one file per fragment.
struct SingleFragmentWriter {
    inner: Box<dyn GenericWriter>,
}

#[lance_derive::async_trait]
impl FragmentWriter for SingleFragmentWriter {
    async fn write(&mut self, batches: &[RecordBatch]) -> Result<()> {
        self.inner.write(batches).await
    }
    fn prepare_for_flush(&mut self) {
        self.inner.prepare_for_flush();
    }
    async fn sizes(&mut self) -> Result<(u64, u64)> {
        let written = self.inner.tell().await?;
        let encoded = written
            .checked_add(self.inner.pending_encoded_bytes(written))
            .ok_or_else(|| Error::internal("Encoded data file size overflows u64"))?;
        Ok((written, encoded))
    }
    async fn flush_seeds(&mut self, seeds: &mut SeedCollector) -> Result<()> {
        seeds.flush(self.inner.as_mut()).await
    }
    async fn finish(&mut self) -> Result<(u32, Vec<DataFile>)> {
        let (num_rows, data_file) = self.inner.finish().await?;
        Ok((num_rows, vec![data_file]))
    }
    fn take_finished(&mut self) -> Vec<DataFile> {
        Vec::new()
    }
    fn unfinished_data_file_paths(&self) -> Vec<(String, Option<u32>)> {
        let (name, base_id) = self.inner.data_file_path();
        (!name.is_empty())
            .then(|| (name.to_owned(), base_id))
            .into_iter()
            .collect()
    }
}

/// One file of a grouped fragment.
struct GroupFileWriter {
    /// Positions of this group's top-level fields in the batch handed to the
    /// fragment writer.
    column_indices: Vec<usize>,
    /// Their names, used to route index seeds to the file that stores them.
    column_names: HashSet<String>,
    writer: Box<dyn GenericWriter>,
}

/// [`FragmentWriter`] that writes one file per column group.
struct GroupedFragmentWriter {
    files: Vec<GroupFileWriter>,
    /// Files finished before a later group failed, for the caller to delete.
    finished: Vec<DataFile>,
}

fn project_batch(batch: &RecordBatch, column_indices: &[usize]) -> Result<RecordBatch> {
    if column_indices.len() == batch.num_columns() {
        return Ok(batch.clone());
    }
    batch
        .project(column_indices)
        .map_err(|error| Error::internal(format!("projecting a column group: {error}")))
}

#[lance_derive::async_trait]
impl FragmentWriter for GroupedFragmentWriter {
    async fn write(&mut self, batches: &[RecordBatch]) -> Result<()> {
        for file in self.files.iter_mut() {
            let projected = batches
                .iter()
                .map(|batch| project_batch(batch, &file.column_indices))
                .collect::<Result<Vec<_>>>()?;
            file.writer.write(&projected).await?;
        }
        Ok(())
    }
    fn prepare_for_flush(&mut self) {
        for file in self.files.iter_mut() {
            file.writer.prepare_for_flush();
        }
    }
    async fn sizes(&mut self) -> Result<(u64, u64)> {
        let mut total = 0u64;
        let mut largest_encoded = 0u64;
        for file in self.files.iter_mut() {
            let written = file.writer.tell().await?;
            let encoded = written
                .checked_add(file.writer.pending_encoded_bytes(written))
                .ok_or_else(|| Error::internal("Encoded data file size overflows u64"))?;
            total = total
                .checked_add(written)
                .ok_or_else(|| Error::internal("Encoded data file size overflows u64"))?;
            largest_encoded = largest_encoded.max(encoded);
        }
        Ok((total, largest_encoded))
    }
    async fn flush_seeds(&mut self, seeds: &mut SeedCollector) -> Result<()> {
        for file in self.files.iter_mut() {
            seeds
                .flush_columns(file.writer.as_mut(), &file.column_names)
                .await?;
        }
        Ok(())
    }
    async fn finish(&mut self) -> Result<(u32, Vec<DataFile>)> {
        let mut data_files = Vec::with_capacity(self.files.len());
        let mut num_rows: Option<u32> = None;
        for file in self.files.iter_mut() {
            match file.writer.finish().await {
                Ok((file_rows, data_file)) => {
                    if let Some(rows) = num_rows {
                        if rows != file_rows {
                            data_files.push(data_file);
                            self.finished = data_files;
                            return Err(Error::internal(format!(
                                "column-group files of one fragment disagree on row count: \
                                 {rows} vs {file_rows}"
                            )));
                        }
                    } else {
                        num_rows = Some(file_rows);
                    }
                    data_files.push(data_file);
                }
                Err(error) => {
                    // Keep the files that did finish so the caller can delete
                    // them; the rest abort when the writer is dropped.
                    self.finished = data_files;
                    return Err(error);
                }
            }
        }
        Ok((num_rows.unwrap_or_default(), data_files))
    }
    fn take_finished(&mut self) -> Vec<DataFile> {
        std::mem::take(&mut self.finished)
    }
    fn unfinished_data_file_paths(&self) -> Vec<(String, Option<u32>)> {
        self.files
            .iter()
            .filter_map(|file| {
                let (name, base_id) = file.writer.data_file_path();
                (!name.is_empty()).then(|| (name.to_owned(), base_id))
            })
            .collect()
    }
}

/// Clean up a failed write, including files a grouped writer finished before a
/// later group failed and, when `cleanup_blob_sidecars` is set, the sidecars of
/// files still open.
///
/// The writer is dropped before anything is deleted, so its in-progress files
/// abort first (LocalWriter removes its temp file; ObjectWriter aborts the
/// multipart upload).
async fn cleanup_failed_write(
    storage: &Storage,
    base_dir: &Path,
    cleanup_bases: Option<&[TargetBaseInfo]>,
    fragments: &[Fragment],
    writer: &mut Option<Box<dyn FragmentWriter>>,
    cleanup_blob_sidecars: bool,
) {
    let mut owned: Vec<Fragment> = fragments.to_vec();
    let mut unfinished_files: Vec<(String, Option<u32>)> = Vec::new();
    if let Some(active) = writer.as_mut() {
        let finished = active.take_finished();
        if !finished.is_empty() {
            let mut fragment = Fragment::new(0);
            fragment.files = finished;
            owned.push(fragment);
        }
        if cleanup_blob_sidecars {
            unfinished_files = active.unfinished_data_file_paths();
        }
    }
    drop(writer.take());
    cleanup_fragment_files(storage, base_dir, cleanup_bases, &owned, &unfinished_files).await;
}

/// Resolved destination for one output file of a grouped write.
#[derive(Clone)]
struct GroupWriterTarget {
    storage: Arc<Storage>,
    /// Directory that directly contains data files (`.../data` for dataset
    /// roots, or the data-only base root).
    data_dir: Path,
    base_id: Option<u32>,
}

struct WriterGenerator<OpenWriter> {
    /// Default object store (used when no target bases specified)
    storage: Arc<Storage>,
    /// Default base directory (used when no target bases specified)
    base_dir: Path,
    schema: Schema,
    open_writer: OpenWriter,
    /// Target base information (if writing to specific bases)
    target_bases_info: Option<Vec<TargetBaseInfo>>,
    /// Options every writer starts from; `add_data_dir` and `base_id` follow
    /// the selected base.
    options: WriterOptions,
    /// Column groups to write as separate files, one per group.
    write_groups: Option<Vec<Vec<i32>>>,
    /// Resolved per-group data destinations, aligned with `write_groups`.
    /// Missing entries (including the synthetic root bucket) use the primary
    /// dataset base.
    group_targets: Option<Vec<Option<GroupWriterTarget>>>,
    writers_created: AtomicUsize,
    /// Counter for round-robin selection
    next_base_index: AtomicUsize,
}

impl<OpenWriter, OpenWriterFuture> WriterGenerator<OpenWriter>
where
    OpenWriter: Fn(Arc<Storage>, Schema, Path, WriterOptions) -> OpenWriterFuture + Send + Sync,
    OpenWriterFuture: Future<Output = Result<Box<dyn GenericWriter>>> + Send,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        storage: Arc<Storage>,
        base_dir: &Path,
        schema: &Schema,
        open_writer: OpenWriter,
        target_bases_info: Option<Vec<TargetBaseInfo>>,
        options: WriterOptions,
        write_groups: Option<Vec<Vec<i32>>>,
        group_targets: Option<Vec<Option<GroupWriterTarget>>>,
    ) -> Self {
        Self {
            storage,
            base_dir: base_dir.clone(),
            schema: schema.clone(),
            open_writer,
            target_bases_info,
            options,
            write_groups,
            group_targets,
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

    /// Resolve the base and writer options for the next fragment.
    fn writer_target(&self) -> (Arc<Storage>, Path, WriterOptions) {
        if let Some(base_info) = self.select_target_base() {
            (
                base_info.storage.clone(),
                base_info.base_dir.clone(),
                WriterOptions {
                    add_data_dir: base_info.is_dataset_root,
                    // Primary-storage slots stamp no base id, like a write
                    // without target bases.
                    base_id: (base_info.base_id != PRIMARY_BASE_ID).then_some(base_info.base_id),
                    ..self.options.clone()
                },
            )
        } else {
            (
                self.storage.clone(),
                self.base_dir.clone(),
                WriterOptions {
                    add_data_dir: true,
                    base_id: None,
                    ..self.options.clone()
                },
            )
        }
    }

    pub async fn new_writer(&self) -> Result<(Box<dyn FragmentWriter>, Fragment)> {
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
        let (storage, base_dir, options) = self.writer_target();

        let Some(groups) = self.write_groups.as_ref() else {
            let writer =
                (self.open_writer)(storage, self.schema.clone(), base_dir, options).await?;
            return Ok((Box::new(SingleFragmentWriter { inner: writer }), fragment));
        };

        // One file per group, plus a root bucket for the fields that cannot
        // live in a group (blob, spilled lineage).
        let mut buckets = groups.clone();
        let grouped: HashSet<i32> = groups.iter().flatten().copied().collect();
        let root_fields: Vec<i32> = self
            .schema
            .fields
            .iter()
            .map(|field| field.id)
            .filter(|field| !grouped.contains(field))
            .collect();
        if !root_fields.is_empty() {
            buckets.push(root_fields);
        }
        let bucket_count = buckets.len().max(1) as u64;
        // Every file keeps its own cache; share the fixed budget across them.
        let data_cache_bytes = options
            .file_writer_options
            .data_cache_bytes
            .unwrap_or(8 * 1024 * 1024)
            .checked_div(bucket_count)
            .unwrap_or(0)
            .max(1024 * 1024);

        let positions: HashMap<i32, usize> = self
            .schema
            .fields
            .iter()
            .enumerate()
            .map(|(index, field)| (field.id, index))
            .collect();

        let mut files = Vec::with_capacity(buckets.len());
        for (bucket_index, fields) in buckets.iter().enumerate() {
            let projected = self.schema.project_by_ids(fields, true);
            let group_target = self
                .group_targets
                .as_ref()
                .and_then(|targets| targets.get(bucket_index))
                .and_then(|target| target.as_ref());
            let (target_store, target_dir, target_base_id, add_data_dir) =
                if let Some(target) = group_target {
                    (
                        target.storage.clone(),
                        target.data_dir.clone(),
                        target.base_id,
                        false,
                    )
                } else {
                    (storage.clone(), base_dir.clone(), None, true)
                };
            let options = WriterOptions {
                add_data_dir,
                base_id: target_base_id,
                file_writer_options: FileWriterOptions {
                    data_cache_bytes: Some(data_cache_bytes),
                    ..options.file_writer_options.clone()
                },
                ..options.clone()
            };
            let writer = (self.open_writer)(target_store, projected, target_dir, options).await?;
            let mut column_indices = Vec::with_capacity(fields.len());
            let mut column_names = HashSet::with_capacity(fields.len());
            for field in self.schema.fields.iter() {
                if fields.contains(&field.id) {
                    if let Some(index) = positions.get(&field.id) {
                        column_indices.push(*index);
                    }
                    column_names.insert(field.name.clone());
                }
            }
            files.push(GroupFileWriter {
                column_indices,
                column_names,
                writer,
            });
        }
        Ok((
            Box::new(GroupedFragmentWriter {
                files,
                finished: Vec::new(),
            }),
            fragment,
        ))
    }
}

/// Write and close fragments without publishing a transaction.
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub async fn write_fragments(
    version: ConcreteFileVersion,
    dataset: Option<&Table>,
    storage: Arc<Storage>,
    base_dir: &Path,
    schema: Schema,
    data: SendableRecordBatchStream,
    params: WriteParams,
    options: FragmentWriteOptions<'_>,
) -> Result<(Vec<Fragment>, Schema)> {
    write_fragments_with_v1_buffer_accounting(
        version, dataset, storage, base_dir, schema, data, params, options, None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn write_fragments_with_v1_buffer_accounting(
    version: ConcreteFileVersion,
    dataset: Option<&Table>,
    storage: Arc<Storage>,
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
        initial_base_targets,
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
    let write_groups = planned_write_groups(
        version,
        dataset,
        &schema,
        &params,
        preassigned_data_file_name.is_some(),
        target_bases_info.is_some(),
    )?;
    let fragments = Box::pin(write_fragments_direct_with_v1_buffer_accounting(
        version,
        dataset,
        storage,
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
        write_groups,
        initial_base_targets,
    ))
    .await?;
    Ok((fragments, schema))
}

#[allow(clippy::too_many_arguments)]
pub async fn write_fragments_direct(
    version: ConcreteFileVersion,
    dataset: Option<&Table>,
    storage: Arc<Storage>,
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
        storage,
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
        // This builder writes ad-hoc fragments; grouped output is only produced
        // by the dataset write path.
        None,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn write_fragments_direct_with_v1_buffer_accounting(
    version: ConcreteFileVersion,
    dataset: Option<&Table>,
    storage: Arc<Storage>,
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
    write_groups: Option<Vec<Vec<i32>>>,
    initial_base_targets: Option<Vec<TargetBaseInfo>>,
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
            blob_base_resolver(dataset, &params, schema, Some((&storage, base_dir))).await?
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
    // Persisted groups may live on different registered bases. Keep each
    // group's output file on its owning base while the writer emits the
    // per-group files for this fragment.
    let group_base_ids = match (dataset, write_groups.as_ref()) {
        (Some(dataset), Some(_groups)) if is_v2_overwrite(&params, Some(dataset)) => {
            // An overwrite replaces the persisted layout: each group's file
            // goes to the base its explicit spec names, not the old definition.
            let plan = plan_group_layout(Some(dataset), &params, schema)?;
            Some(plan_group_base_ids(&plan))
        }
        (Some(dataset), Some(groups)) => {
            // A group's base is authoritative in its definition; a group that
            // does not exist yet (new named group) stays on the root target and
            // is placed by its explicit write target instead.
            let definitions = dataset.manifest.effective_column_groups()?;
            Some(
                groups
                    .iter()
                    .map(|group| {
                        group
                            .first()
                            .and_then(|first| {
                                definitions
                                    .iter()
                                    .find(|definition| definition.field_ids.contains(first))
                                    .map(|definition| definition.base_id)
                            })
                            .unwrap_or(None)
                    })
                    .collect::<Vec<_>>(),
            )
        }
        (None, Some(groups)) => {
            if is_v2_create(&params) {
                let plan = plan_create_groups(&params, schema)?.ok_or_else(|| {
                    Error::internal("a grouped create did not produce a column group plan")
                })?;
                Some(plan_group_base_ids(&plan))
            } else {
                Some(vec![None; groups.len()])
            }
        }
        _ => None,
    };
    do_write_fragments_impl(
        version,
        dataset,
        storage,
        base_dir,
        schema,
        buffered_reader,
        params,
        move |storage, schema, base_dir, options| {
            let sidecar_rewrite = sidecar_rewrite.clone();
            let pending_single_puts = pending_for_open.clone();
            async move {
                let mut options = options;
                options.sidecar_rewrite = sidecar_rewrite;
                options.pending_single_puts = pending_single_puts;
                open_writer(version, &storage, &schema, &base_dir, options).await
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
        write_groups,
        group_base_ids,
        initial_base_targets,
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
        scheduler::{ScanScheduler, SchedulerConfig},
        storage::StorageParams,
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

    async fn data_file_paths(store: &Storage, dir: &Path) -> BTreeSet<Path> {
        store
            .list(Some(dir))
            .map_ok(|entry| entry.location)
            .try_collect()
            .await
            .unwrap()
    }

    fn assigned_schema(arrow_schema: &ArrowSchema) -> Schema {
        let mut schema = Schema::try_from(arrow_schema).unwrap();
        schema.try_assign_new_table_field_ids().unwrap();
        schema
    }

    #[test]
    fn planned_write_groups_covers_new_table_groups_and_fallbacks() {
        fn planned_write_groups_unwrap(
            version: ConcreteFileVersion,
            dataset: Option<&Table>,
            schema: &Schema,
            params: &WriteParams,
            has_preassigned_name: bool,
            has_target_bases: bool,
        ) -> Option<Vec<Vec<i32>>> {
            planned_write_groups(
                version,
                dataset,
                schema,
                params,
                has_preassigned_name,
                has_target_bases,
            )
            .unwrap()
        }

        use arrow_schema::{DataType, Field as ArrowField};

        let wide_arrow_schema = Arc::new(ArrowSchema::new(
            (0..64)
                .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
                .collect::<Vec<_>>(),
        ));
        let schema = assigned_schema(wide_arrow_schema.as_ref());
        let expected: Vec<Vec<i32>> = schema
            .fields
            .iter()
            .map(|field| field.id)
            .collect::<Vec<_>>()
            .chunks(8)
            .map(<[i32]>::to_vec)
            .collect();
        assert_eq!(expected.len(), 8);

        let fixed = WriteParams {
            column_groups: ColumnGroupMode::Fixed(8),
            ..Default::default()
        };
        assert_eq!(
            planned_write_groups_unwrap(
                ConcreteFileVersion::V2_3,
                None,
                &schema,
                &fixed,
                false,
                false
            ),
            Some(expected.clone())
        );
        let auto = WriteParams {
            column_groups: ColumnGroupMode::Auto,
            ..Default::default()
        };
        assert_eq!(
            planned_write_groups_unwrap(
                ConcreteFileVersion::V2_3,
                None,
                &schema,
                &auto,
                false,
                false
            ),
            Some(expected)
        );

        // Paths that must keep the single-file writer.
        assert!(
            planned_write_groups_unwrap(
                ConcreteFileVersion::V1,
                None,
                &schema,
                &fixed,
                false,
                false
            )
            .is_none()
        );
        assert!(
            planned_write_groups_unwrap(
                ConcreteFileVersion::V2_3,
                None,
                &schema,
                &fixed,
                true,
                false
            )
            .is_none()
        );
        assert!(
            planned_write_groups_unwrap(
                ConcreteFileVersion::V2_3,
                None,
                &schema,
                &fixed,
                false,
                true
            )
            .is_none()
        );
        assert!(
            planned_write_groups_unwrap(
                ConcreteFileVersion::V2_3,
                None,
                &schema,
                &WriteParams::default(),
                false,
                false
            )
            .is_none()
        );

        // A single group stays on the single-file path.
        let narrow_arrow_schema = Arc::new(ArrowSchema::new(
            (0..8)
                .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
                .collect::<Vec<_>>(),
        ));
        let narrow_schema = assigned_schema(narrow_arrow_schema.as_ref());
        assert!(
            planned_write_groups_unwrap(
                ConcreteFileVersion::V2_3,
                None,
                &narrow_schema,
                &fixed,
                false,
                false
            )
            .is_none()
        );

        // Dictionary-typed schemas are not grouped.
        let mut dict_fields = (0..8)
            .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
            .collect::<Vec<_>>();
        dict_fields.push(ArrowField::new(
            "dict",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        ));
        let dict_schema = Schema::try_from(&ArrowSchema::new(dict_fields)).unwrap();
        assert!(
            planned_write_groups_unwrap(
                ConcreteFileVersion::V2_3,
                None,
                &dict_schema,
                &fixed,
                false,
                false
            )
            .is_none()
        );

        // Blob and spilled-lineage fields stay in the root bucket and are not
        // part of the planned groups.
        let expected_16: Vec<Vec<i32>> = schema
            .fields
            .iter()
            .take(16)
            .map(|field| field.id)
            .collect::<Vec<_>>()
            .chunks(8)
            .map(<[i32]>::to_vec)
            .collect();
        let mut blob_fields = (0..16)
            .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
            .collect::<Vec<_>>();
        blob_fields.push(blob_field_with_options(
            "blob",
            true,
            BlobFieldOptions::default(),
        ));
        let blob_schema = assigned_schema(&ArrowSchema::new(blob_fields));
        assert_eq!(
            planned_write_groups_unwrap(
                ConcreteFileVersion::V2_3,
                None,
                &blob_schema,
                &fixed,
                false,
                false
            ),
            Some(expected_16.clone())
        );

        let lineage_arrow_schema = ArrowSchema::new(
            (0..16)
                .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
                .collect::<Vec<_>>(),
        );
        let mut lineage_schema = assigned_schema(&lineage_arrow_schema);
        let mut lineage = Field::try_from(&ArrowField::new(
            lance_core::ROW_ID,
            DataType::UInt64,
            false,
        ))
        .unwrap();
        lineage.id = lance_core::ROW_ID_FIELD_ID;
        lineage_schema.fields.push(lineage);
        assert_eq!(
            planned_write_groups_unwrap(
                ConcreteFileVersion::V2_3,
                None,
                &lineage_schema,
                &fixed,
                false,
                false
            ),
            Some(expected_16)
        );
    }

    #[tokio::test]
    async fn planned_write_groups_follows_persisted_definitions_and_ignores_l0_pack_size() {
        use arrow_array::{ArrayRef, Int32Array};
        use arrow_schema::{DataType, Field as ArrowField};

        let arrow_schema = Arc::new(ArrowSchema::new(
            (0..16)
                .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
                .collect::<Vec<_>>(),
        ));
        let schema = assigned_schema(arrow_schema.as_ref());
        let expected: Vec<Vec<i32>> = schema
            .fields
            .iter()
            .map(|field| field.id)
            .collect::<Vec<_>>()
            .chunks(8)
            .map(<[i32]>::to_vec)
            .collect();
        let columns = (0..16)
            .map(|column| {
                Arc::new(Int32Array::from_iter_values(
                    (0..4).map(|row| column * 10 + row),
                )) as ArrayRef
            })
            .collect::<Vec<_>>();
        let batch = RecordBatch::try_new(arrow_schema.clone(), columns).unwrap();
        let fixed = WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            column_groups: ColumnGroupMode::Fixed(8),
            ..Default::default()
        };

        // A plain (L0) table ignores a configured width on later writes: it
        // keeps the single-file writer and never derives groups from files.
        let plain = InsertBuilder::new("memory://plain")
            .with_params(&WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_3),
                ..Default::default()
            })
            .execute(vec![batch.clone()])
            .await
            .unwrap();
        assert!(!plain.manifest().has_column_groups());
        assert_eq!(
            planned_write_groups(
                ConcreteFileVersion::V2_3,
                Some(&plain),
                &schema,
                &fixed,
                false,
                false,
            )
            .unwrap(),
            None,
            "a plain table must not derive groups from a configured pack size"
        );

        // A table with persisted definitions keeps its layout on later writes.
        let grouped = InsertBuilder::new("memory://grouped")
            .with_params(&fixed)
            .execute(vec![batch])
            .await
            .unwrap();
        assert_eq!(grouped.manifest().column_groups.len(), 2);
        assert_eq!(
            planned_write_groups(
                ConcreteFileVersion::V2_3,
                Some(&grouped),
                &schema,
                &WriteParams::default(),
                false,
                false,
            )
            .unwrap(),
            Some(expected)
        );
    }

    #[tokio::test]
    async fn create_writes_one_file_per_column_group() {
        use arrow_array::{ArrayRef, Int32Array};
        use arrow_schema::{DataType, Field as ArrowField};

        const COLUMNS: usize = 64;
        const ROWS: usize = 12;
        let fields = (0..COLUMNS)
            .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
            .collect::<Vec<_>>();
        let arrow_schema = Arc::new(ArrowSchema::new(fields));
        let columns = (0..COLUMNS)
            .map(|column| {
                Arc::new(Int32Array::from_iter_values(
                    (0..ROWS).map(|row| (column * 10 + row) as i32),
                )) as ArrayRef
            })
            .collect::<Vec<_>>();
        let batch = RecordBatch::try_new(arrow_schema.clone(), columns).unwrap();
        let schema = Schema::try_from(arrow_schema.as_ref()).unwrap();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            arrow_schema,
            futures::stream::iter([Ok(batch)]),
        ));
        let store = Arc::new(Storage::memory());
        let base = Path::from("grouped-create");
        let (fragments, written_schema) = write_fragments(
            ConcreteFileVersion::V2_3,
            None,
            store.clone(),
            &base,
            schema,
            stream,
            WriteParams {
                max_rows_per_file: 4,
                column_groups: ColumnGroupMode::Fixed(8),
                ..Default::default()
            },
            FragmentWriteOptions::default(),
        )
        .await
        .unwrap();

        assert_eq!(fragments.len(), 3);
        let groups: Vec<Vec<i32>> = written_schema
            .fields
            .chunks(8)
            .map(|chunk| chunk.iter().map(|field| field.id).collect())
            .collect();
        assert_eq!(groups.len(), 8);
        for fragment in &fragments {
            assert_eq!(fragment.physical_rows, Some(4));
            assert_eq!(fragment.files.len(), 8);
            let mut covered = Vec::new();
            for file in &fragment.files {
                let mut fields = file.fields.to_vec();
                fields.sort_unstable();
                let matched = groups
                    .iter()
                    .position(|group| {
                        let mut expected = group.clone();
                        expected.sort_unstable();
                        expected == fields
                    })
                    .expect("each file must hold exactly one column group");
                covered.push(matched);
            }
            covered.sort_unstable();
            assert_eq!(covered, (0..8).collect::<Vec<_>>());
        }
    }

    #[tokio::test]
    async fn create_commit_places_grouped_files_in_column_groups() {
        use arrow_array::{ArrayRef, Int32Array};
        use arrow_schema::{DataType, Field as ArrowField};

        const COLUMNS: usize = 64;
        let fields = (0..COLUMNS)
            .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
            .collect::<Vec<_>>();
        let arrow_schema = Arc::new(ArrowSchema::new(fields));
        let columns = (0..COLUMNS)
            .map(|column| {
                Arc::new(Int32Array::from_iter_values(
                    (0..4).map(|row| (column * 10 + row) as i32),
                )) as ArrayRef
            })
            .collect::<Vec<_>>();
        let batch = RecordBatch::try_new(arrow_schema, columns).unwrap();
        let table = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_3),
                column_groups: ColumnGroupMode::Fixed(8),
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap();

        let manifest = table.manifest();
        assert_eq!(manifest.column_groups_pack_size().unwrap(), Some(8));
        assert_eq!(manifest.column_manifests.len(), 8);
        assert_eq!(table.count_fragments(), 1);
        let owners = lance_table::format::top_level_owner_map(&table.schema().fields);
        for fragment in table.fragments().iter() {
            assert_eq!(fragment.files.len(), 8);
            for file in &fragment.files {
                let tops = lance_table::format::file_top_level_fields(file, &owners)
                    .expect("files only cover schema fields");
                let matching_groups = manifest
                    .column_groups
                    .iter()
                    .filter(|definition| {
                        tops.iter()
                            .all(|field| definition.field_ids.contains(field))
                    })
                    .count();
                assert_eq!(matching_groups, 1, "file {} spans groups", file.path);
            }
        }
    }

    struct FailingFinishWriter {
        writer: Box<dyn GenericWriter>,
    }

    #[lance_derive::async_trait]
    impl GenericWriter for FailingFinishWriter {
        async fn write(&mut self, batches: &[RecordBatch]) -> Result<()> {
            self.writer.write(batches).await
        }
        fn prepare_for_flush(&mut self) {
            self.writer.prepare_for_flush();
        }
        fn data_file_path(&self) -> (&str, Option<u32>) {
            self.writer.data_file_path()
        }
        async fn tell(&mut self) -> Result<u64> {
            self.writer.tell().await
        }
        fn pending_encoded_bytes(&self, position: u64) -> u64 {
            self.writer.pending_encoded_bytes(position)
        }
        async fn finish(&mut self) -> Result<(u32, DataFile)> {
            Err(Error::io("group finish failed"))
        }
    }

    #[tokio::test]
    async fn grouped_finish_error_cleans_up_finished_group_files() {
        use arrow_array::{ArrayRef, Int32Array};
        use arrow_schema::{DataType, Field as ArrowField};

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(Int32Array::from(vec![3, 4])) as ArrayRef,
            ],
        )
        .unwrap();
        let mut schema = Schema::try_from(arrow_schema.as_ref()).unwrap();
        schema.try_assign_new_table_field_ids().unwrap();
        let ids: Vec<i32> = schema.fields.iter().map(|field| field.id).collect();
        let store = Arc::new(Storage::memory());
        let base = Path::from("grouped-failure");
        let opened = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let opened_for_writer = opened.clone();
        let error = do_write_fragments_impl(
            ConcreteFileVersion::V2_3,
            None,
            store.clone(),
            &base,
            &schema,
            futures::stream::iter([Ok(vec![batch])]).boxed(),
            WriteParams {
                max_rows_per_file: 8,
                ..Default::default()
            },
            move |store, schema, base, options| {
                let opened = opened_for_writer.clone();
                async move {
                    let writer =
                        open_writer(ConcreteFileVersion::V2_3, &store, &schema, &base, options)
                            .await?;
                    if opened.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 1 {
                        Ok(Box::new(FailingFinishWriter { writer }) as Box<dyn GenericWriter>)
                    } else {
                        Ok(writer)
                    }
                }
            },
            None,
            None,
            SeedCollector::disabled(),
            None,
            None,
            None,
            None,
            None,
            Some(vec![vec![ids[0]], vec![ids[1]]]),
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::IO { .. }));
        assert!(error.to_string().contains("group finish failed"), "{error}");
        assert!(
            data_file_paths(&store, &base.join(DATA_DIR))
                .await
                .is_empty()
        );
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
        let primary_store = table.storage(None).await.unwrap();
        let primary_dir = table.data_dir();
        let committed_paths = data_file_paths(&primary_store, &primary_dir).await;

        let target = external_is_dataset_root.map(|is_dataset_root| TargetBaseInfo {
            base_id: 1,
            storage: Arc::new(Storage::memory()),
            base_dir: Path::from("external"),
            is_dataset_root,
        });
        let (write_store, write_dir) = match &target {
            Some(base) => (
                base.storage.clone(),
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
                .with_base_store_params(&target_uri, StorageParams::default())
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
        let (store, base) = Storage::from_uri(write_dir.to_str().unwrap())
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
                builder = builder.with_base_store_params(target_uri, StorageParams::default());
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
        let primary_store = table.storage(None).await.unwrap();
        let primary_blobs_dir = table.state.base.clone().join(crate::paths::BLOBS_DIR);
        let committed_blobs = data_file_paths(&primary_store, &primary_blobs_dir).await;
        assert_eq!(committed_blobs.len(), 2);

        let target = external_is_dataset_root.map(|is_dataset_root| TargetBaseInfo {
            base_id: 1,
            storage: Arc::new(Storage::memory()),
            base_dir: Path::from("external"),
            is_dataset_root,
        });
        let (write_store, write_blobs_dir) = match &target {
            Some(base) => (
                base.storage.clone(),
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
        store: Arc<Storage>,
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
        let store = Arc::new(Storage::memory());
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
        let store = table.storage(None).await.unwrap();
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
        let store = Arc::new(Storage::memory());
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
        storage: Arc<Storage>,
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
            &storage,
            &schema,
            &base_dir,
            options,
        )
        .await
    }

    #[tokio::test]
    async fn test_explicit_data_file_bases_writer_generator() {
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_io::storage::Storage;
        use std::sync::Arc;

        // Create test schema
        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        // Create in-memory object store
        let storage = Arc::new(Storage::memory());
        let base_dir = Path::from("test/bucket2");

        // Test WriterGenerator with explicit data file bases configuration
        let target_bases = vec![TargetBaseInfo {
            base_id: 2,
            storage: storage.clone(),
            base_dir: base_dir.clone(),
            is_dataset_root: false, // Test uses direct data directory
        }];
        let writer_generator = WriterGenerator::new(
            storage.clone(),
            &base_dir,
            &schema,
            open_v2_1_test_writer,
            Some(target_bases),
            WriterOptions::default(),
            None,
            None,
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
        use lance_io::storage::Storage;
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
        let storage = Arc::new(Storage::memory());
        let base_dir = Path::from("test/bucket2");

        let mut inner_writer = open_writer(
            LanceFileVersion::Stable.resolve(),
            &storage,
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
        use lance_io::storage::Storage;
        use std::sync::Arc;

        // Create test schema
        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        // Create in-memory object stores for different bases
        let store1 = Arc::new(Storage::memory());
        let store2 = Arc::new(Storage::memory());
        let store3 = Arc::new(Storage::memory());

        // Create WriterGenerator with multiple target bases
        let target_bases = vec![
            TargetBaseInfo {
                base_id: 1,
                storage: store1.clone(),
                base_dir: Path::from("base1"),
                is_dataset_root: false,
            },
            TargetBaseInfo {
                base_id: 2,
                storage: store2.clone(),
                base_dir: Path::from("base2"),
                is_dataset_root: false,
            },
            TargetBaseInfo {
                base_id: 3,
                storage: store3.clone(),
                base_dir: Path::from("base3"),
                is_dataset_root: false,
            },
        ];

        let writer_generator = WriterGenerator::new(
            Arc::new(Storage::memory()),
            &Path::from("default"),
            &schema,
            open_v2_1_test_writer,
            Some(target_bases),
            WriterOptions::default(),
            None,
            None,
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
            let (_num_rows, data_files) = writer.finish().await.unwrap();
            base_ids.push(data_files[0].base_id.unwrap());
        }

        // Verify round-robin pattern: 1, 2, 3, 1, 2, 3
        assert_eq!(base_ids, vec![1, 2, 3, 1, 2, 3]);
    }

    #[test]
    fn cleanup_bases_include_persisted_group_targets() {
        let group_target = GroupWriterTarget {
            storage: Arc::new(Storage::memory()),
            data_dir: Path::from("group-base"),
            base_id: Some(7),
        };
        let cleanup = collect_cleanup_bases(None, None, Some(&[None, Some(group_target.clone())]))
            .expect("a false-base group target must produce a cleanup base");
        assert_eq!(cleanup.len(), 1);
        assert_eq!(cleanup[0].base_id, 7);
        assert_eq!(cleanup[0].base_dir, Path::from("group-base"));
        assert!(!cleanup[0].is_dataset_root);

        // An explicit/initial target for the same base wins and is not duplicated.
        let explicit = TargetBaseInfo {
            base_id: 7,
            storage: Arc::new(Storage::memory()),
            base_dir: Path::from("explicit-base"),
            is_dataset_root: true,
        };
        let cleanup =
            collect_cleanup_bases(Some(&[explicit]), None, Some(&[Some(group_target)])).unwrap();
        assert_eq!(cleanup.len(), 1);
        assert_eq!(cleanup[0].base_dir, Path::from("explicit-base"));
        assert!(cleanup[0].is_dataset_root);

        // A root-only group target needs no extra cleanup base.
        assert!(collect_cleanup_bases(None, None, Some(&[None])).is_none());
    }
}
