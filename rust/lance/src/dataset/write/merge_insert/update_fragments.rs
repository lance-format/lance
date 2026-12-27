// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::adaptive::{self, MatchCounts};
use super::job::fragment_update_session_context;
use super::{MergeInsertBudget, analysis};
use super::{MergeInsertJob, exec::MergeInsertWriteResult};
use crate::dataset::blob::BlobPayloadInventory;
use crate::dataset::scanner::bound_sort_input;
use crate::dataset::utils::SchemaAdapter;
use crate::dataset::write::cleanup_data_fragments;
use crate::dataset::write::seeds::collect_write_seeds;
use crate::dataset::write::{TargetBaseInfo, WriteParams, write_fragments_internal_impl};
use crate::{
    Dataset,
    datafusion::dataframe::SessionContextExt,
    dataset::{fragment::FileFragment, versions},
};
use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, RecordBatch, RecordBatchIterator, UInt64Array};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field};
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::physical_plan::replace_children_if_necessary;
use datafusion::{
    common::DataFusionError,
    execution::context::SessionContext,
    execution::memory_pool::MemoryConsumer,
    physical_plan::{
        ExecutionPlan, SendableRecordBatchStream, sorts::sort::SortExec,
        stream::RecordBatchStreamAdapter,
    },
    scalar::ScalarValue,
};
use futures::{
    StreamExt, TryStreamExt,
    stream::{self},
};
use lance_arrow::json::convert_json_columns;
use lance_arrow::{RecordBatchExt, SchemaExt, interleave_batches};
use lance_core::utils::address::RowAddress;
use lance_core::{
    Error, ROW_ADDR, ROW_ID, Result,
    datatypes::{Field as LanceField, OnMissing, OnTypeMismatch, format_field_path_minimal},
};
use lance_datafusion::{
    chunker::chunk_stream,
    dataframe::BatchStreamGrouper,
    exec::{LanceExecutionOptions, provider_to_stream},
    utils::{from_datafusion_stream, reader_to_stream},
};
use lance_file::version::ConcreteFileVersion;
use lance_table::format::Fragment;
use lance_table_runtime::write::FragmentColumnRewrite;
use roaring::RoaringBitmap;
use std::{
    collections::HashSet,
    iter::Peekable,
    sync::{Arc, Mutex},
};
use tokio::task::JoinSet;
use tracing::{Instrument, error};

struct UpdatedRowAddrReconciler<I>
where
    I: Iterator<Item = (u64, (usize, usize))>,
{
    updated_rows: Peekable<I>,
}

impl<I> UpdatedRowAddrReconciler<I>
where
    I: Iterator<Item = (u64, (usize, usize))>,
{
    fn new(updated_rows: I) -> Self {
        Self {
            updated_rows: updated_rows.peekable(),
        }
    }

    fn reconcile_batch(&mut self, original_row_addrs: &[u64]) -> Result<Vec<(usize, usize)>> {
        let mut indices = Vec::with_capacity(original_row_addrs.len());

        for (original_offset, original_row_addr) in original_row_addrs.iter().enumerate() {
            match self.updated_rows.peek().copied() {
                Some((updated_row_addr, updated_row_index))
                    if updated_row_addr == *original_row_addr =>
                {
                    self.updated_rows.next();
                    indices.push(updated_row_index);
                }
                Some((updated_row_addr, _)) if updated_row_addr < *original_row_addr => {
                    return Err(Self::missing_row_error(
                        updated_row_addr,
                        Some(*original_row_addr),
                    ));
                }
                _ => indices.push((0, original_offset)),
            }
        }

        Ok(indices)
    }

    fn finish(mut self) -> Result<()> {
        if let Some((updated_row_addr, _)) = self.updated_rows.next() {
            Err(Self::missing_row_error(updated_row_addr, None))
        } else {
            Ok(())
        }
    }

    fn missing_row_error(updated_row_addr: u64, next_original_row_addr: Option<u64>) -> Error {
        let updated_row_addr = RowAddress::from(updated_row_addr);
        let position = next_original_row_addr.map_or_else(
            || "no target rows remain".to_string(),
            |row_addr| format!("next target row address is {}", RowAddress::from(row_addr)),
        );
        Error::internal(format!(
            "Merge insert update row address {updated_row_addr} is missing from the target fragment; {position}"
        ))
    }
}

/// A source struct that supplies only part of the target subtree.
#[derive(Debug)]
pub(super) struct PartialStruct {
    index: usize,
    name: String,
    path: String,
    children: Vec<Self>,
    /// The path of a non-nullable target field this struct does not supply,
    /// if any.
    omitted_required: Option<String>,
}

impl PartialStruct {
    /// The partial structs among the columns of a merge source. `on` names
    /// the join keys, which are never patched.
    pub(super) fn from_source(
        source: &[Arc<Field>],
        on: &[String],
        target_fields: &[LanceField],
    ) -> Vec<Self> {
        source
            .iter()
            .enumerate()
            .filter_map(|(index, field)| {
                if on.contains(field.name()) {
                    return None;
                }
                Self::from_fields(index, field, target_fields, &mut Vec::new(), false)
            })
            .collect()
    }

    fn from_fields<'a>(
        index: usize,
        source: &'a Field,
        target_fields: &[LanceField],
        ancestors: &mut Vec<&'a str>,
        nullable_ancestor: bool,
    ) -> Option<Self> {
        let DataType::Struct(source_children) = source.data_type() else {
            return None;
        };
        let target = target_fields
            .iter()
            .find(|field| &field.name == source.name())?;
        if !target.logical_type.is_struct() || target.is_blob() || target.is_blob_v2() {
            return None;
        }

        ancestors.push(source.name());
        // This struct can only be null where it or an enclosing struct is nullable.
        let nullable = nullable_ancestor || target.nullable;
        let children: Vec<_> = source_children
            .iter()
            .enumerate()
            .filter_map(|(index, child)| {
                Self::from_fields(index, child, &target.children, ancestors, nullable)
            })
            .collect();
        let omitted_required = target
            .children
            .iter()
            .find(|child| {
                nullable && !child.nullable && source_children.find(&child.name).is_none()
            })
            .map(|child| {
                let mut segments: Vec<&str> = ancestors.to_vec();
                segments.push(&child.name);
                format_field_path_minimal(&segments)
            });
        let partial =
            (source_children.len() < target.children.len() || !children.is_empty()).then(|| Self {
                index,
                name: source.name().clone(),
                path: format_field_path_minimal(ancestors),
                children,
                omitted_required,
            });
        ancestors.pop();
        partial
    }

    fn validate(&self, columns: &[ArrayRef], unmatched: Option<&NullBuffer>) -> Result<()> {
        let array = columns[self.index].as_struct();
        if let Some(nulls) = array.nulls()
            && nulls.null_count() > 0
            && !unmatched.is_some_and(|mask| mask.contains(nulls))
        {
            // A column patch only replaces the supplied leaves. An omitted
            // sibling in another file can keep this struct valid on readback,
            // silently turning a parent clear into a child clear.
            return Err(Error::invalid_input(format!(
                "Cannot update a matched row with null partial struct '{}'; supply the complete struct schema to clear it",
                self.path
            )));
        }

        // Any null ancestor of a matched row has already been rejected, so its
        // children only need to skip the same unmatched rows.
        for child in &self.children {
            child.validate(array.columns(), unmatched)?;
        }
        Ok(())
    }

    /// The name of the source column that holds this struct.
    pub(super) fn name(&self) -> &str {
        &self.name
    }

    /// Whether this struct, or a struct nested in it, omits a non-nullable
    /// target field.
    pub(super) fn omits_required(&self) -> bool {
        self.omitted_required.is_some() || self.children.iter().any(Self::omits_required)
    }

    /// Rejects a matched row whose target struct is null where the source
    /// omits a non-nullable field.
    ///
    /// `target` holds this struct as the target stores it, for matched rows
    /// only. It needs the children the source supplies and no others.
    /// `ancestors` is the validity of the structs that enclose it.
    pub(super) fn validate_target(
        &self,
        target: &ArrayRef,
        ancestors: Option<&NullBuffer>,
    ) -> Result<()> {
        let Some(target) = target.as_struct_opt() else {
            return Err(Error::internal(format!(
                "merge insert join holds {} for the target of partial struct '{}'",
                target.data_type(),
                self.path
            )));
        };
        let nulls = NullBuffer::union(ancestors, target.nulls());
        if let Some(omitted) = &self.omitted_required
            && nulls.as_ref().is_some_and(|nulls| nulls.null_count() > 0)
        {
            // A column patch stores only the supplied leaves. The omitted
            // field keeps recording the struct as null while the patched
            // leaves record it as valid, and that row can no longer be read.
            return Err(Error::invalid_input(format!(
                "Cannot update a matched row where '{}' is null with a partial struct, because the omitted field '{}' is not nullable; supply the complete struct schema",
                self.path, omitted
            )));
        }
        for child in self.children.iter().filter(|child| child.omits_required()) {
            let child_target = target.column_by_name(&child.name).ok_or_else(|| {
                Error::internal(format!(
                    "merge insert join is missing the target of partial struct '{}'",
                    child.path
                ))
            })?;
            child.validate_target(child_target, nulls.as_ref())?;
        }
        Ok(())
    }
}

/// A partial-schema merge insert patches its columns by writing one new column
/// file per touched fragment at the dataset root.
///
/// On a column-group table that is only a valid layout when every patched
/// column belongs to the same root group (or is ungrouped at the root): a
/// false-base group's column would leave its base, and columns of two groups
/// would end up in one file. Refuse those before any patch is written and
/// point at the alternatives that do rewrite a whole group layout.
fn ensure_patch_respects_column_groups(
    dataset: &Dataset,
    source_schema: &arrow_schema::Schema,
    on: &[String],
) -> Result<()> {
    if !dataset.manifest.has_column_groups() || dataset.manifest.column_groups.is_empty() {
        return Ok(());
    }
    let schema = dataset.schema();
    let mut group_ids: Vec<u32> = Vec::new();
    let mut false_base: Option<(String, u32, u32)> = None;
    for field in source_schema.fields() {
        let name = field.name().as_str();
        if on.iter().any(|key| key.as_str() == name) || name == ROW_ADDR || name == ROW_ID {
            continue;
        }
        let Some(target_field) = schema.field(name) else {
            continue;
        };
        let Some(definition) = dataset
            .manifest
            .column_groups
            .iter()
            .find(|definition| definition.field_ids.contains(&target_field.id))
        else {
            // An ungrouped or blob field stays at the root, where the patch
            // file is written.
            continue;
        };
        if let Some(base_id) = definition.base_id {
            false_base = Some((name.to_string(), definition.group_id, base_id));
            break;
        }
        if !group_ids.contains(&definition.group_id) {
            group_ids.push(definition.group_id);
        }
    }
    if let Some((column, group_id, base_id)) = false_base {
        return Err(Error::not_supported(format!(
            "a partial-schema merge insert writes the updated columns to the dataset root, but \
             column '{column}' belongs to column group {group_id} on registered base {base_id}; \
             its data must stay on that base. Send a full-schema source (whole-row rewrite), \
             move the group to the root first, or update the column through a full-row merge"
        )));
    }
    if group_ids.len() > 1 {
        return Err(Error::not_supported(format!(
            "a partial-schema merge insert writes one column patch covering every updated \
             column, but those columns belong to column groups {group_ids:?}; that would mix \
             groups in one file. Update one group's columns per merge insert, send a full-schema \
             source (whole-row rewrite), or use an explicit regroup"
        )));
    }
    Ok(())
}

impl MergeInsertJob {
    /// Patches the columns carried by `source` into the fragments that hold the
    /// rows it names, and writes the rows with no target address as new
    /// fragments.
    ///
    /// `source` must carry `_rowaddr` plus the columns to write. A null
    /// `_rowaddr` routes the row to a new fragment. Join columns in `on` are
    /// written for new rows but preserved in existing fragments.
    ///
    /// With `may_move_rows`, the matched rows are instead rewritten whole into
    /// new fragments when that writes fewer bytes than patching; see [`adaptive`].
    #[allow(
        clippy::too_many_arguments,
        reason = "Partial updates carry operation-scoped spill resources and caller file-write parameters"
    )]
    pub(super) async fn update_fragments(
        dataset: Arc<Dataset>,
        source: SendableRecordBatchStream,
        target_bases_info: Option<Vec<TargetBaseInfo>>,
        spill_session_context: &SessionContext,
        spill_execution_options: &LanceExecutionOptions,
        write_version: ConcreteFileVersion,
        on: &[String],
        write_params: Arc<WriteParams>,
        may_move_rows: bool,
        created_blob_payloads: BlobPayloadInventory,
        deletion_write_options: Option<&lance_table_runtime::write::DeletionWriteOptions>,
        pending_data_uploads: Option<lance_io::object_writer::PendingSinglePutCollector>,
    ) -> Result<MergeInsertWriteResult> {
        let source_schema = source.schema();
        let row_addr_index = source_schema.index_of(ROW_ADDR)?;
        let partial_structs =
            PartialStruct::from_source(source_schema.fields(), on, &dataset.schema().fields);

        // Fully stage the joined updates before starting the fragment sort. An
        // indexed join can keep the merge stream of its target sort live while
        // its output is pulled; draining a disk-backed replay first releases
        // that upstream reservation before the downstream sort allocates. The
        // zero memory limit is deliberate: the staging buffer holds plain
        // RecordBatches outside DataFusion's memory-pool accounting, so any
        // in-memory allowance would weaken the operation's bounded-memory
        // contract.
        let staged_source = analysis::replay(source, 0, spill_session_context).await?;
        let counts = provider_to_stream(staged_source.clone())
            .await?
            .try_fold(MatchCounts::default(), |mut counts, batch| {
                let partial_structs = &partial_structs;
                async move {
                    // These are the joined rows chosen for writing, not the raw
                    // source. Validate before writing any fragment. A null row
                    // address means an insert, which has no old siblings to keep.
                    let unmatched = batch.column(row_addr_index).nulls();
                    for partial in partial_structs {
                        partial.validate(batch.columns(), unmatched)?;
                    }
                    if may_move_rows {
                        counts
                            .observe(&batch)
                            .map_err(|error| DataFusionError::External(Box::new(error)))?;
                    }
                    Ok::<_, DataFusionError>(counts)
                }
            })
            .await?;
        let source = provider_to_stream(staged_source).await?;
        let source_schema = source.schema();
        let update_projection: Vec<usize> = source_schema
            .fields()
            .iter()
            .enumerate()
            .filter_map(|(idx, field)| (!on.contains(field.name())).then_some(idx))
            .collect();
        // Every group has the same projected schema. Deletions and fragment
        // coverage change its rows, not whether it carries columns to write.
        let has_updated_columns = update_projection.iter().any(|&idx| {
            let name = source_schema.field(idx).name();
            name != ROW_ADDR && name != ROW_ID
        });
        // Shared across the per-group tasks spawned below; only new fragments
        // are routed to target bases, column patches stay in primary storage.
        let target_bases_info = Arc::new(target_bases_info);
        // Groups the rows by fragment. A table column can have this name too, and
        // `with_column` would replace its values, so take a name no column has.
        let mut fragment_column = "_fragment_id".to_string();
        while dataset
            .schema()
            .fields
            .iter()
            .any(|field| field.name == fragment_column)
        {
            fragment_column.push('_');
        }
        // Expected source schema: _rowaddr, updated_cols*
        use datafusion::logical_expr::{col, lit};
        let session_ctx =
            fragment_update_session_context(spill_session_context, spill_execution_options);
        // Bound input batches by the budget's share of the pool to leave room for
        // DataFusion's per-batch sort overhead and spill/merge reservation. SortExec
        // must reserve an entire input batch even when spilling is enabled, so small
        // batches are not joined beyond that share either. The cap reduces
        // reservation pressure but cannot guarantee success with a small pool
        // or competing consumers; indivisible oversized rows pass through with
        // a warning.
        let batch_bytes = MergeInsertBudget::new(spill_execution_options).batch_bytes;
        let sorted = session_ctx
            .read_one_shot(source)?
            .with_column(&fragment_column, col(ROW_ADDR) >> lit(32))?
            .sort(vec![col(ROW_ADDR).sort(true, true)])?;
        let sorted_plan = sorted.create_physical_plan().await?;
        // Walk the physical plan and bound the input batches of every sort node:
        // small ones are joined, and oversized ones are cut (deep-copying slices).
        let capped_plan = sorted_plan
            .transform_down(|node| {
                if node.downcast_ref::<SortExec>().is_some() {
                    let children = node.children();
                    let new_children: Vec<Arc<dyn ExecutionPlan>> = children
                        .into_iter()
                        .map(|c| bound_sort_input(c.clone(), batch_bytes))
                        .collect();
                    let new_node = replace_children_if_necessary(node, new_children)?;
                    Ok(Transformed::yes(new_node))
                } else {
                    Ok(Transformed::no(node))
                }
            })?
            .data;
        let capped_stream = if analysis::scope(&session_ctx).is_some() {
            // The fragment session has its own budget-derived batch size. Preserve it.
            let mut options = spill_execution_options.clone();
            options.batch_size = None;
            analysis::execute("fragment_update_sort", capped_plan, options, &session_ctx)?
        } else {
            capped_plan.execute(0, session_ctx.task_ctx())?
        };

        if may_move_rows && adaptive::prefers_moving(&dataset, &source_schema, on, &counts).await? {
            return adaptive::move_rows(
                &dataset,
                &source_schema,
                on,
                capped_stream,
                &fragment_column,
                adaptive::MoveRowsTarget {
                    pending_data_uploads,
                    write_version,
                    write_params: &write_params,
                    target_bases_info: &target_bases_info,
                    deletion_write_options,
                    created_blob_payloads: Some(created_blob_payloads),
                },
            )
            .await;
        }
        // The column-patch path below writes one new column file per touched
        // fragment at the dataset root. On a column-group table that file must
        // stay within a single root group: a false-base group's columns would
        // leave their base, and columns of different groups would be mixed in
        // one file. Refuse before any patch file is written.
        ensure_patch_respects_column_groups(&dataset, &source_schema, on)?;

        let mut group_stream = BatchStreamGrouper::new(capped_stream, fragment_column);

        // Can update the fragments in parallel.
        let rewritten = Arc::new(Mutex::new(Vec::<FragmentColumnRewrite>::new()));
        let diagnostics = analysis::scope(spill_session_context);
        let new_fragments = Arc::new(Mutex::new(Vec::new()));
        let mut tasks = JoinSet::new();
        let task_limit = dataset.table_state.storage.as_ref().io_parallelism();
        let reservation =
            MemoryConsumer::new("MergeInsert").register(session_ctx.task_ctx().memory_pool());

        // Best-effort removal of uncommitted files after a mid-update failure.
        // Aborts in-flight tasks first, then deletes the new fragments and
        // managed blob payloads written so far (including ones routed to
        // target bases). Column-patch files from completed tasks stay in
        // primary storage where regular dataset cleanup can reclaim them.
        async fn cleanup_on_failure(
            dataset: &Dataset,
            target_bases_info: &Option<Vec<TargetBaseInfo>>,
            new_fragments: &Mutex<Vec<Fragment>>,
            created_blob_payloads: &BlobPayloadInventory,
            tasks: &mut JoinSet<Result<usize>>,
            pending_data_uploads: Option<&lance_io::object_writer::PendingSinglePutCollector>,
        ) {
            tasks.shutdown().await;
            if let Some(pending) = pending_data_uploads {
                let _ = pending.wait_all().await;
            }
            let written = std::mem::take(&mut *new_fragments.lock().unwrap());
            cleanup_data_fragments(
                &dataset.table_state.storage,
                &dataset.table_state.base,
                target_bases_info.as_deref(),
                &written,
            )
            .await;
            created_blob_payloads.delete_all().await;
        }

        loop {
            let (frag_id, batches) = match group_stream.next().await.transpose() {
                Ok(Some(group)) => group,
                Ok(None) => break,
                Err(e) => {
                    cleanup_on_failure(
                        &dataset,
                        &target_bases_info,
                        &new_fragments,
                        &created_blob_payloads,
                        &mut tasks,
                        pending_data_uploads.as_ref(),
                    )
                    .await;
                    return Err(e.into());
                }
            };
            async fn handle_fragment(
                dataset: Arc<Dataset>,
                fragment: FileFragment,
                mut batches: Vec<RecordBatch>,
                rewritten: Arc<Mutex<Vec<FragmentColumnRewrite>>>,
                reservation_size: usize,
                write_version: ConcreteFileVersion,
                diagnostics: Option<Arc<analysis::AnalysisScope>>,
            ) -> Result<usize> {
                let metadata = fragment.metadata();
                // batches still have _rowaddr
                let write_schema = batches[0]
                    .schema()
                    .as_ref()
                    .without_column(ROW_ADDR)
                    .without_column(ROW_ID);
                let write_schema = dataset.schema().project_by_schema(
                    &write_schema,
                    OnMissing::Error,
                    OnTypeMismatch::Error,
                )?;

                let updated_rows: usize = batches.iter().map(|batch| batch.num_rows()).sum();

                // This function is here to help rustc with lifetimes.
                fn get_row_addr_iter(
                    batches: &[RecordBatch],
                ) -> impl Iterator<Item = (u64, (usize, usize))> + '_ + Send {
                    batches.iter().enumerate().flat_map(|(batch_idx, batch)| {
                        // The index in source batches will be one more.
                        let batch_idx = batch_idx + 1;
                        let row_addrs = batch
                            .column_by_name(ROW_ADDR)
                            .unwrap()
                            .as_any()
                            .downcast_ref::<UInt64Array>()
                            .unwrap();
                        row_addrs
                            .values()
                            .iter()
                            .enumerate()
                            .map(move |(offset, row_addr)| (*row_addr, (batch_idx, offset)))
                    })
                }

                let has_full_fragment_coverage = metadata.deletion_file.is_none()
                    && Some(updated_rows) == metadata.physical_rows
                    && get_row_addr_iter(&batches)
                        .map(|(row_addr, _)| row_addr)
                        .eq(RowAddress::address_range(metadata.id as u32).take(updated_rows));

                // Record which offsets this fragment patched before the write
                // paths below consume `_rowaddr`. Only stable row ids read the
                // row-version metadata these drive, so skip the work otherwise.
                let updated_row_offsets = if dataset.manifest.uses_stable_row_ids() {
                    get_row_addr_iter(&batches)
                        .map(|(row_addr, _)| RowAddress::from(row_addr).row_offset())
                        .collect()
                } else {
                    RoaringBitmap::new()
                };

                // A key-only match still updates row-version metadata, but
                // has no column data to write or invalidate.
                if write_schema.fields.is_empty() {
                    // Keep the matched fragments in the conflict read set even
                    // without stable row ids: a concurrent rewrite of their
                    // physical addresses must cause the merge to retry.
                    rewritten
                        .lock()
                        .map_err(|err| {
                            Error::internal(format!("Failed to lock rewritten fragments: {err}"))
                        })?
                        .push(FragmentColumnRewrite {
                            fragment_id: metadata.id,
                            tombstoned_fields: Vec::new(),
                            added_files: Vec::new(),
                            updated_row_offsets,
                            full_coverage: false,
                        });
                    return Ok(reservation_size);
                }

                if has_full_fragment_coverage {
                    // Exact, deletion-free coverage can be written directly because the
                    // batches are sorted by row address.

                    let mut seeds =
                        collect_write_seeds(write_version, &dataset, &write_schema).await?;
                    let mut writer =
                        versions::open_update_writer(write_version, &dataset, &write_schema, false)
                            .await?;

                    // We need to remove rowaddr before writing. The data file
                    // writer and the seed collector must then see the same
                    // representation: a Utf8View or BinaryView source is stored
                    // as its classic offset type, and the writer's own
                    // conversion never reaches these batches, so normalize once
                    // here for both.
                    batches.iter_mut().try_for_each(|batch| {
                        let without_addr = batch.drop_column(ROW_ADDR)?;
                        *batch = SchemaAdapter::new(without_addr.schema())
                            .to_physical_batch(without_addr)?;
                        Ok::<_, Error>(())
                    })?;

                    let source_version = metadata
                        .referenced_lance_files()
                        .next()
                        .map(|file| file.file_version())
                        .transpose()?
                        .unwrap_or_else(|| {
                            dataset.manifest.data_storage_format.lance_file_format()
                        });
                    if let Some(batch_size) =
                        versions::row_group_size_for_rewrite(source_version, &fragment).await?
                    {
                        // Need to match the existing batch size exactly, otherwise
                        // we'll get errors.
                        let stream = stream::iter(batches.into_iter().map(Ok));
                        let stream = Box::pin(RecordBatchStreamAdapter::new(
                            Arc::new((&write_schema).into()),
                            stream,
                        ));
                        let mut stream = chunk_stream(stream, batch_size as usize);
                        while let Some(chunk) = stream.next().await {
                            let chunk = chunk?;
                            writer.write(&chunk).await?;
                            for batch in &chunk {
                                seeds.observe(batch)?;
                            }
                        }
                    } else {
                        writer.write(batches.as_slice()).await?;
                        for batch in &batches {
                            seeds.observe(batch)?;
                        }
                    }

                    seeds.flush(writer.as_mut()).await?;
                    let (_num_rows, data_file) = writer.finish().await?;

                    if let Some(scope) = &diagnostics {
                        scope
                            .patches
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(data_file.clone());
                    }

                    rewritten.lock().unwrap().push(FragmentColumnRewrite {
                        fragment_id: metadata.id,
                        tombstoned_fields: Vec::new(),
                        added_files: vec![data_file],
                        updated_row_offsets,
                        full_coverage: true,
                    });
                } else {
                    // TODO: we could skip scanning row addresses we don't need.
                    let update_schema = batches[0].schema();
                    // The updater takes field paths, so quote names that contain a backtick.
                    let read_columns = update_schema
                        .field_names()
                        .into_iter()
                        .map(|name| format_field_path_minimal(&[name]))
                        .collect::<Vec<_>>();
                    let existing_files_len = metadata.files.len();
                    let mut updater = fragment
                        .updater_with_version(
                            Some(&read_columns),
                            Some((write_schema, dataset.schema().clone())),
                            None,
                            None,
                            write_version,
                        )
                        .await?;

                    // We will use interleave to update the rows. The first batch
                    // will be the original source data, and all subsequent batches
                    // will be updates.
                    let mut source_batches = Vec::with_capacity(batches.len() + 1);
                    // Convert Arrow JSON columns (Utf8) to Lance JSON (LargeBinary) so every
                    // batch is in physical format, matching what the updater reads from the
                    // fragment. `convert_json_columns` is a no-op clone when there is nothing
                    // to convert, so it can be applied unconditionally. The first entry is a
                    // placeholder for the source data (overwritten each iteration below); it
                    // must be converted too, otherwise its schema would diverge from the rest.
                    source_batches.push(convert_json_columns(&batches[0]).map_err(Error::from)?);
                    for batch in &batches {
                        let dropped = batch.drop_column(ROW_ADDR)?;
                        source_batches.push(convert_json_columns(&dropped).map_err(Error::from)?);
                    }

                    let mut updated_rows =
                        UpdatedRowAddrReconciler::new(get_row_addr_iter(&batches));

                    while let Some(batch) = updater.next().await? {
                        source_batches[0] =
                            batch.project_by_schema(source_batches[1].schema().as_ref())?;

                        let original_row_addrs = batch
                            .column_by_name(ROW_ADDR)
                            .unwrap()
                            .as_any()
                            .downcast_ref::<UInt64Array>()
                            .unwrap();
                        let indices = updated_rows.reconcile_batch(original_row_addrs.values())?;

                        let updated_batch = interleave_batches(&source_batches, &indices)?;

                        updater.update(updated_batch).await?;
                    }
                    updated_rows.finish()?;

                    let updated_fragment = updater.finish().await?;
                    let added_files = updated_fragment.files[existing_files_len..].to_vec();
                    if let Some(scope) = &diagnostics {
                        scope
                            .patches
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .extend(added_files.iter().cloned());
                    }

                    rewritten.lock().unwrap().push(FragmentColumnRewrite {
                        fragment_id: updated_fragment.id,
                        tombstoned_fields: Vec::new(),
                        added_files,
                        updated_row_offsets,
                        full_coverage: false,
                    });
                }
                Ok(reservation_size)
            }

            #[allow(
                clippy::too_many_arguments,
                reason = "New-fragment writer task receives shared dataset, spill/write config, and blob inventory"
            )]
            async fn handle_new_fragments(
                dataset: Arc<Dataset>,
                batches: Vec<RecordBatch>,
                new_fragments: Arc<Mutex<Vec<Fragment>>>,
                reservation_size: usize,
                target_bases_info: Arc<Option<Vec<TargetBaseInfo>>>,
                write_version: ConcreteFileVersion,
                write_params: Arc<WriteParams>,
                created_blob_payloads: BlobPayloadInventory,
                pending_data_uploads: Option<lance_io::object_writer::PendingSinglePutCollector>,
            ) -> Result<usize> {
                // Batches still have _rowaddr (used elsewhere to merge with existing data)
                // We need to remove it before writing to Lance files.
                let num_fields = batches[0].schema().fields().len();
                let mut projection = Vec::with_capacity(num_fields - 1);
                for (i, field) in batches[0].schema().fields().iter().enumerate() {
                    if field.name() != ROW_ADDR {
                        projection.push(i);
                    }
                }
                let write_schema = Arc::new(batches[0].schema().project(&projection).unwrap());

                let batches = batches
                    .into_iter()
                    .map(move |batch| batch.project(&projection));
                let reader = RecordBatchIterator::new(batches, write_schema.clone());
                let stream = reader_to_stream(Box::new(reader));

                let write_schema = dataset
                    .schema()
                    .project_by_schema(
                        write_schema.as_ref(),
                        OnMissing::Error,
                        OnTypeMismatch::Error,
                    )
                    .or_else(|error| {
                        if !versions::writes_blob_v2(write_version) {
                            return Err(error);
                        }
                        // Promote Blob items for projection while retaining the
                        // target's list tags and field IDs. The Blob v2 writer
                        // converts the original byte arrays.
                        let source =
                            lance_core::datatypes::Schema::try_from(write_schema.as_ref())?;
                        let (source, target) =
                            lance_table_runtime::write::blob_write_comparison_schemas(
                                &source,
                                dataset.schema(),
                                write_version,
                            )?;
                        target.project_by_schema(&source, OnMissing::Error, OnTypeMismatch::Error)
                    })?;

                let (fragments, _) = write_fragments_internal_impl(
                    write_version,
                    Some(dataset.as_ref()),
                    dataset.table_state.storage.clone(),
                    &dataset.table_state.base,
                    write_schema,
                    from_datafusion_stream(stream),
                    write_params.as_ref().clone(),
                    (*target_bases_info).clone(),
                    None,
                    None,
                    false,
                    false,
                    Some(created_blob_payloads),
                    None,
                    pending_data_uploads,
                )
                .await?;

                new_fragments.lock().unwrap().extend(fragments);
                Ok(reservation_size)
            }
            // We shouldn't need much more memory beyond what is already in the batches.
            let mut memory_size = batches
                .iter()
                .map(|batch| batch.get_array_memory_size())
                .sum();

            loop {
                let have_additional_cpus = tasks.len() < task_limit;
                if have_additional_cpus {
                    if reservation.try_grow(memory_size).is_ok() {
                        break;
                    } else if tasks.is_empty() {
                        // If there are no tasks running, we can bypass the pool limits.
                        // This lets us handle the case where we have a single large batch.
                        memory_size = 0;
                        break;
                    }
                    // If we can't grow the reservation, we will wait for a task to finish
                }

                if let Some(res) = tasks.join_next().await {
                    match res.map_err(Error::from).and_then(|size| size) {
                        Ok(size) => reservation.shrink(size),
                        Err(e) => {
                            cleanup_on_failure(
                                &dataset,
                                &target_bases_info,
                                &new_fragments,
                                &created_blob_payloads,
                                &mut tasks,
                                pending_data_uploads.as_ref(),
                            )
                            .await;
                            return Err(e);
                        }
                    }
                }
            }

            match frag_id.first() {
                Some(ScalarValue::UInt64(Some(frag_id))) => {
                    let frag_id = *frag_id;
                    let Some(fragment) = dataset.get_fragment(frag_id as usize) else {
                        error!(
                            fragment_id = frag_id,
                            dataset_uri = %dataset.uri(),
                            manifest_version = dataset.manifest().version,
                            manifest_path = %dataset.manifest_location().path,
                            branch = ?dataset.manifest().branch,
                            "Non-existent fragment id returned from merge result",
                        );
                        cleanup_on_failure(
                            &dataset,
                            &target_bases_info,
                            &new_fragments,
                            &created_blob_payloads,
                            &mut tasks,
                            pending_data_uploads.as_ref(),
                        )
                        .await;
                        return Err(Error::internal(format!(
                            "Got non-existent fragment id from merge result: {} (uri={}, version={}, manifest={}, branch={})",
                            frag_id,
                            dataset.uri(),
                            dataset.manifest().version,
                            dataset.manifest_location().path,
                            dataset.manifest().branch.as_deref().unwrap_or("main"),
                        )));
                    };
                    // Matched join columns are equal by definition. Retain
                    // them in the source only for the new-fragment branch.
                    let batches = batches
                        .into_iter()
                        .map(|batch| batch.project(&update_projection))
                        .collect::<std::result::Result<Vec<_>, _>>()?;

                    let fut = handle_fragment(
                        dataset.clone(),
                        fragment,
                        batches,
                        rewritten.clone(),
                        memory_size,
                        write_version,
                        diagnostics.clone(),
                    );
                    tasks.spawn(fut.in_current_span());
                }
                Some(ScalarValue::Null | ScalarValue::UInt64(None)) => {
                    let fut = handle_new_fragments(
                        dataset.clone(),
                        batches,
                        new_fragments.clone(),
                        memory_size,
                        target_bases_info.clone(),
                        write_version,
                        write_params.clone(),
                        created_blob_payloads.clone(),
                        pending_data_uploads.clone(),
                    );
                    tasks.spawn(fut);
                }
                _ => {
                    cleanup_on_failure(
                        &dataset,
                        &target_bases_info,
                        &new_fragments,
                        &created_blob_payloads,
                        &mut tasks,
                        pending_data_uploads.as_ref(),
                    )
                    .await;
                    return Err(Error::internal(format!(
                        "Got non-fragment id from merge result: {:?}",
                        frag_id
                    )));
                }
            };
        }

        while let Some(res) = tasks.join_next().await {
            match res.map_err(Error::from).and_then(|size| size) {
                Ok(size) => reservation.shrink(size),
                Err(e) => {
                    cleanup_on_failure(
                        &dataset,
                        &target_bases_info,
                        &new_fragments,
                        &created_blob_payloads,
                        &mut tasks,
                        pending_data_uploads.as_ref(),
                    )
                    .await;
                    return Err(e);
                }
            }
        }
        let mut rewrites = Arc::try_unwrap(rewritten).unwrap().into_inner().unwrap();

        // We keep track of all fields that are updated so we can prune the indices.
        // We could maybe be more precise since some fields are not modified in some
        // fragments (if they were already null) but this is simpler and good enough
        // for now.
        let mut all_fields_updated = HashSet::new();

        for rewrite in &mut rewrites {
            if !has_updated_columns {
                continue;
            }
            let Some(updated_fields) = rewrite.added_files.last().map(|file| file.fields.clone())
            else {
                continue;
            };
            all_fields_updated.extend(updated_fields.iter().map(|&f| f as u32));
            if let Some(fragment) = dataset.get_fragment(rewrite.fragment_id as usize) {
                let mut tombstoned = HashSet::new();
                for data_file in &fragment.metadata().files {
                    for field in data_file.fields.iter() {
                        if updated_fields.contains(field) {
                            tombstoned.insert(*field);
                        }
                    }
                }
                let mut tombstoned: Vec<i32> = tombstoned.into_iter().collect();
                tombstoned.sort_unstable();
                rewrite.tombstoned_fields = tombstoned;
            }
        }

        // Data files record physical leaf fields, while an index can be attached to
        // a logical parent such as a list. Include every affected ancestor so index
        // coverage is pruned for the complete logical column that was rewritten.
        let directly_updated_fields = all_fields_updated.iter().copied().collect::<Vec<_>>();
        for field_id in directly_updated_fields {
            if let Some(ancestry) = dataset.schema().field_ancestry_by_id(field_id as i32) {
                all_fields_updated.extend(ancestry.into_iter().map(|field| field.id as u32));
            }
        }

        let new_fragments = Arc::try_unwrap(new_fragments)
            .unwrap()
            .into_inner()
            .unwrap();

        Ok(MergeInsertWriteResult::RewriteColumns {
            rewritten_fragments: rewrites,
            inserted_fragments: new_fragments,
            fields_modified: all_fields_updated.into_iter().collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::write::merge_insert::job::merge_insert_execution_options;

    use arrow_array::record_batch;

    use crate::dataset::InsertBuilder;
    use lance_datafusion::exec::new_session_context;

    #[test]
    fn test_updated_row_addr_missing_between_target_rows() {
        let row_addr = |offset| u64::from(RowAddress::new_from_parts(3, offset));
        let mut updated_rows = UpdatedRowAddrReconciler::new([(row_addr(1), (1, 0))].into_iter());

        let error = updated_rows
            .reconcile_batch(&[row_addr(0), row_addr(2)])
            .unwrap_err();

        assert!(matches!(error, Error::Internal { .. }));
        let message = error.to_string();
        assert!(message.contains("update row address (3, 1) is missing"));
        assert!(message.contains("next target row address is (3, 2)"));
    }

    #[test]
    fn test_updated_row_addr_missing_after_target_rows() {
        let row_addr = |offset| u64::from(RowAddress::new_from_parts(7, offset));
        let mut updated_rows = UpdatedRowAddrReconciler::new([(row_addr(2), (1, 0))].into_iter());

        assert_eq!(
            updated_rows
                .reconcile_batch(&[row_addr(0), row_addr(1)])
                .unwrap(),
            vec![(0, 0), (0, 1)]
        );
        let error = updated_rows.finish().unwrap_err();

        assert!(matches!(error, Error::Internal { .. }));
        let message = error.to_string();
        assert!(message.contains("update row address (7, 2) is missing"));
        assert!(message.contains("no target rows remain"));
    }

    #[tokio::test]
    async fn test_updated_row_addr_missing_in_full_fragment_update() {
        let initial = record_batch!(("value", Int32, [10, 20])).unwrap();
        let dataset = Arc::new(
            InsertBuilder::new("memory://")
                .execute(vec![initial])
                .await
                .unwrap(),
        );
        let fragment_id = dataset.get_fragments()[0].id() as u32;
        let row_addr = |offset| u64::from(RowAddress::new_from_parts(fragment_id, offset));
        let updates = record_batch!(
            (ROW_ADDR, UInt64, [row_addr(0), row_addr(2)]),
            ("value", Int32, [100, 200])
        )
        .unwrap();
        let update_stream =
            RecordBatchStreamAdapter::new(updates.schema(), futures::stream::iter([Ok(updates)]));
        let spill_execution_options = merge_insert_execution_options();
        let spill_session_context = new_session_context(&spill_execution_options);

        let error = MergeInsertJob::update_fragments(
            dataset.clone(),
            Box::pin(update_stream),
            None,
            &spill_session_context,
            &spill_execution_options,
            dataset.manifest.data_storage_format.lance_file_format(),
            &[],
            Arc::new(WriteParams::default()),
            false,
            BlobPayloadInventory::default(),
            None,
            None,
        )
        .await
        .unwrap_err();

        assert!(matches!(error, Error::Internal { .. }));
        let message = error.to_string();
        assert!(message.contains("update row address (0, 2) is missing"));
        assert!(message.contains("no target rows remain"));
    }
}
