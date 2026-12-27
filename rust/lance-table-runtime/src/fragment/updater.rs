// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::{HashMap, HashSet, VecDeque},
    num::NonZeroU32,
    sync::Arc,
};

use arrow_array::{Array, RecordBatch};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use futures::{StreamExt, TryStreamExt, join};
use lance_arrow::RecordBatchExt;
use lance_arrow::list_merge_check::ListMergeCheck;
use lance_core::datatypes::{
    BlobHandling, Field as LanceField, OnMissing, OnTypeMismatch, Schema, format_field_path_minimal,
};
use lance_core::utils::deletion::DeletionVector;
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_file::version::ConcreteFileVersion;
use lance_file::writer::FileWriterOptions;
use lance_io::storage::{Path, Storage};
use lance_table::format::{DataFile, Fragment};
use lance_table::utils::stream::ReadBatchTaskStream;

use crate::write::{
    GenericWriter, SchemaAdapter, SeedCollector, TargetBaseInfo, WriteSeedHook,
    cleanup_data_fragments, open_update_writer_in_base_with_options, writes_blob_v2,
};
use crate::{FileFragment, FragReadConfig, FragmentReader, Table};

mod blanks;
use blanks::{
    BlankPlan, RestoredSubChunk, add_blanks, add_blanks_with_plans, batch_blank_row_bytes,
    blank_plans, compact_blank_source, plan_inter_live_subchunks,
};

/// Matches each file version's exact cache-owner divisor (`v2_0::cache_owner_count` vs
/// `structural::physical_column_count`) so bounded updates never enlarge the per-column default
/// cache when the aggregate default already fits within the merge budget.
fn writer_cache_owner_count(
    version: ConcreteFileVersion,
    field: &lance_core::datatypes::Field,
) -> usize {
    if version == ConcreteFileVersion::V2_0 {
        if field.is_blob() || field.is_packed_struct() || field.children.is_empty() {
            1
        } else if field.logical_type.is_struct() {
            field
                .children
                .iter()
                .map(|child| writer_cache_owner_count(version, child))
                .sum()
        } else {
            1 + field
                .children
                .iter()
                .map(|child| writer_cache_owner_count(version, child))
                .sum::<usize>()
        }
    } else {
        lance_file::versions::physical_column_count(version, field)
    }
}

/// Sum of per-cache-owner `(data_bytes + pure_validity_def_bytes) / data_bytes` expansion
/// weights across all physical cache owners in `field` for V2.1+ writers (e.g. a nullable flat
/// `Boolean` contributes `17`, nullable `Int8`/`UInt8`/`FixedSizeBinary(1)` contributes `3`,
/// while wider flat columns and structural `List`/`Map`/`FSL<Struct>` columns — which are
/// bounded directly by `RepDefSummary` — contribute `1` per physical cache owner).
fn weighted_flat_def_cache_owners(
    version: ConcreteFileVersion,
    field: &lance_core::datatypes::Field,
    enclosing_nullable: bool,
) -> u64 {
    let nullable = enclosing_nullable || field.nullable;
    if field.is_blob() || field.is_packed_struct() {
        return 1;
    }
    match field.data_type() {
        arrow_schema::DataType::Struct(_) => field
            .children
            .iter()
            .map(|child| weighted_flat_def_cache_owners(version, child, nullable))
            .sum::<u64>()
            .max(1),
        arrow_schema::DataType::List(_)
        | arrow_schema::DataType::LargeList(_)
        | arrow_schema::DataType::ListView(_)
        | arrow_schema::DataType::LargeListView(_)
        | arrow_schema::DataType::Map(_, _) => {
            writer_cache_owner_count(version, field).max(1) as u64
        }
        arrow_schema::DataType::FixedSizeList(inner, size) => {
            if matches!(inner.data_type(), arrow_schema::DataType::Struct(_)) {
                return writer_cache_owner_count(version, field).max(1) as u64;
            }
            if !nullable {
                return 1;
            }
            let stride = size.max(0) as usize;
            if matches!(inner.data_type(), arrow_schema::DataType::Boolean) {
                if stride == 0 {
                    1
                } else if stride < 16 {
                    // 1..15 booleans pack into 1..2 bytes vs 2 B u16 def levels.
                    1 + 16usize.div_ceil(stride) as u64
                } else {
                    1
                }
            } else if let Some(w) = inner.data_type().primitive_width() {
                let bytes = stride.saturating_mul(w);
                if bytes == 1 { 3 } else { 1 }
            } else {
                1
            }
        }
        arrow_schema::DataType::Boolean if nullable => 17,
        arrow_schema::DataType::Int8 | arrow_schema::DataType::UInt8 if nullable => 3,
        arrow_schema::DataType::FixedSizeBinary(width) if nullable && width == 1 => 3,
        arrow_schema::DataType::Dictionary(key_type, _)
            if nullable
                && matches!(
                    key_type.as_ref(),
                    arrow_schema::DataType::Int8 | arrow_schema::DataType::UInt8
                ) =>
        {
            3
        }
        _ => 1,
    }
}

fn writer_weighted_cache_owners(version: ConcreteFileVersion, write_schema: &Schema) -> (u64, u64) {
    let cache_owners = write_schema
        .fields
        .iter()
        .map(|field| writer_cache_owner_count(version, field))
        .sum::<usize>()
        .max(1) as u64;
    let weighted_owners = if version == ConcreteFileVersion::V2_0 {
        cache_owners
    } else {
        write_schema
            .fields
            .iter()
            .map(|field| weighted_flat_def_cache_owners(version, field, false))
            .sum::<u64>()
            .max(cache_owners)
    };
    (cache_owners, weighted_owners)
}

/// Default peak cache bytes reserved across all cache-owning encoders for `write_schema`.
pub fn writer_default_data_cache_bytes(version: ConcreteFileVersion, write_schema: &Schema) -> u64 {
    let (_, weighted_owners) = writer_weighted_cache_owners(version, write_schema);
    (8 * 1024 * 1024u64).saturating_mul(weighted_owners)
}

/// Build writer options capping encoder buffering and page sizes within `budget` bytes.
pub fn writer_options_for_memory_budget(
    version: ConcreteFileVersion,
    write_schema: &Schema,
    budget: u64,
) -> FileWriterOptions {
    let budget = budget.max(1);
    let data_cache_bytes = bounded_writer_data_cache_bytes(version, write_schema, budget);
    let default_max_page = std::env::var("LANCE_FILE_WRITER_MAX_PAGE_BYTES")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(32 * 1024 * 1024);
    let max_page_bytes = (budget < default_max_page).then_some(budget);
    FileWriterOptions {
        data_cache_bytes,
        max_page_bytes,
        keep_original_array: None,
    }
}

fn bounded_writer_data_cache_bytes(
    version: ConcreteFileVersion,
    write_schema: &Schema,
    budget: u64,
) -> Option<u64> {
    let (cache_owners, weighted_owners) = writer_weighted_cache_owners(version, write_schema);
    let default_aggregate_cache = (8 * 1024 * 1024u64).saturating_mul(cache_owners);
    let effective_cache_budget = ((u128::from(budget) * u128::from(cache_owners))
        / u128::from(weighted_owners))
    .clamp(1, u128::from(u64::MAX)) as u64;
    (effective_cache_budget < default_aggregate_cache).then_some(effective_cache_budget)
}

/// Update or insert a new column.
///
/// To use, call [`Updater::next`] to get the next [`RecordBatch`] as input,
/// then call [`Updater::update`] to update the batch. Repeat until
/// [`Updater::next`] returns `None`.
///
/// `write_schema` dictates the schema of the new file, while `final_schema` is
/// the schema of the full fragment after the update. These are optional and if
/// not specified, the updater will infer the write schema from the first batch
/// of results and will append them to the current schema to get the final schema.
pub struct Updater {
    fragment: FileFragment,

    /// The reader over the [`Fragment`]
    input_stream: ReadBatchTaskStream,

    /// The last batch read from the file, with deleted rows removed
    last_input: Option<RecordBatch>,

    /// Pre-deletion physical row count of `last_input` (from `ReadBatchTask.num_rows`),
    /// keeping `DeletionRestorer` aligned even when `batch_size_bytes` produces variable
    /// physical-row batch sizes.
    current_batch_physical_rows: Option<u32>,

    /// A batch discovered by `finish` while checking that the input stream is
    /// exhausted. It has not been handed to the caller yet.
    prefetched_input: Option<(RecordBatch, u32)>,

    writer: Option<Box<dyn GenericWriter>>,
    /// Write seeds for the columns of the data file being written.
    seeds: SeedCollector,
    /// When a backfill's new columns span several column groups, one writer per
    /// group so every output file lands in exactly one group.
    group_writers: Option<Vec<ColumnGroupWriter>>,
    /// Explicit business-group placement for a multi-group backfill. Each
    /// target owns one output file and may select its own base.
    column_group_targets: Option<Vec<ColumnGroupWriteTarget>>,
    seed_hook: Option<Arc<dyn WriteSeedHook>>,

    /// The final schema of the fragment after the update.
    final_schema: Option<Schema>,

    /// The schema the new files will be written in. This only contains new columns.
    write_schema: Option<Schema>,

    allow_external_blob_outside_bases: bool,

    file_writer_options: FileWriterOptions,

    /// Optional registered target base for the newly written column data file.
    target_base: Option<TargetBaseInfo>,

    write_version: ConcreteFileVersion,

    finished: bool,

    deletion_restorer: DeletionRestorer,

    /// A live output row that can supply fixed-width values for later blank-only
    /// batches. This keeps trailing deleted runs bounded without inventing values.
    blank_source: Option<RecordBatch>,

    /// Live rows already written for the current `last_input` via bounded chunk streaming.
    batch_chunks_rows_written: usize,

    /// Physical rows (live + restored deleted) already emitted for the current `last_input`
    /// via bounded chunk streaming.
    batch_chunks_physical_rows: u32,

    /// Set once [`Self::finish`] has discarded the new data file because its lists
    /// could not be read back with the stored ones. Later calls fail too, rather
    /// than return the fragment without the file.
    discarded: bool,
}

/// One output file of a multi-group column backfill.
struct ColumnGroupWriter {
    /// Positions of this group's columns in the new-column batch.
    indices: Vec<usize>,
    schema: Schema,
    /// Base selected for this output file.
    base_id: Option<u32>,
    writer: Option<Box<dyn GenericWriter>>,
    seeds: SeedCollector,
}

/// One explicitly requested business group in a multi-group backfill.
#[derive(Debug, Clone)]
pub struct ColumnGroupWriteTarget {
    pub columns: HashSet<String>,
    pub base_id: Option<u32>,
}

/// One output file's schema, column positions, and target base.
struct ColumnGroupPart {
    schema: Schema,
    indices: Vec<usize>,
    base_id: Option<u32>,
}

/// Resolve a registered base id to the writer target it describes.
async fn resolve_target_base(table: &Table, base_id: u32) -> Result<TargetBaseInfo> {
    let base = table.manifest().base_paths.get(&base_id).ok_or_else(|| {
        Error::invalid_input(format!("column group base id {base_id} is not registered"))
    })?;
    Ok(TargetBaseInfo {
        base_id,
        storage: table.storage(Some(base_id)).await?,
        base_dir: base.extract_path(table.session().store_registry())?,
        is_dataset_root: base.is_dataset_root,
    })
}

/// Whether `field` or one of its descendants is a blob column.
fn field_contains_blob(field: &LanceField) -> bool {
    field.is_blob() || field.children.iter().any(field_contains_blob)
}

impl Updater {
    /// Create a new updater with source reader, and destination writer.
    ///
    /// The `schemas` parameter is a tuple of the write schema (just the new fields)
    /// and the final schema (all the fields).
    ///
    /// If the schemas are not known, they can be None and will be inferred from
    /// the first batch of results.
    #[allow(clippy::too_many_arguments)]
    async fn try_new(
        fragment: FileFragment,
        reader: FragmentReader,
        read_schema: &Schema,
        deletion_vector: DeletionVector,
        schemas: Option<(Schema, Schema)>,
        batch_size: Option<u32>,
        write_version: ConcreteFileVersion,
        default_batch_size: impl FnOnce() -> usize,
        v1_pool_budget: Option<u64>,
    ) -> Result<Self> {
        if batch_size == Some(0) {
            return Err(Error::invalid_input(format!(
                "batch_size must be greater than zero, got 0 for fragment {}",
                fragment.id()
            )));
        }
        let (write_schema, final_schema) = if let Some((write_schema, final_schema)) = schemas {
            (Some(write_schema), Some(final_schema))
        } else {
            (None, None)
        };

        let source_version = fragment
            .metadata()
            .referenced_lance_files()
            .next()
            .map(|file| file.file_version())
            .transpose()?
            .unwrap_or_else(|| {
                fragment
                    .table()
                    .manifest()
                    .data_storage_format
                    .lance_file_format()
            });
        let legacy_batch_size = if source_version == ConcreteFileVersion::V1 {
            let v1_proj = if read_schema.fields.is_empty() {
                fragment.schema()
            } else {
                read_schema
            };
            let v1_reader = fragment
                .open_v1_fragment_reader(v1_proj, &FragReadConfig::default())
                .await?;
            if let Some(pool_budget) = v1_pool_budget
                && !read_schema.fields.is_empty()
            {
                let frag_id = fragment.id();
                let v1_ref = &v1_reader;
                futures::stream::iter((0..v1_reader.num_batches()).map(Result::Ok))
                    .try_for_each_concurrent(32, move |batch_id| async move {
                        let est = v1_ref
                            .estimate_row_group_decoded_bytes(batch_id as i32)
                            .await?;
                        if est.max_32bit_col_bytes > i32::MAX as u64 {
                            return Err(Error::not_supported(format!(
                                "Legacy V1 fragment {frag_id} row group {batch_id} contains a 32-bit \
                                 offset column of {} bytes (> i32::MAX); compact or migrate to \
                                 Lance V2 first",
                                est.max_32bit_col_bytes
                            )));
                        }
                        if est.decoded_bytes.saturating_mul(2) > pool_budget {
                            return Err(Error::not_supported(format!(
                                "Legacy V1 fragment {frag_id} row group {batch_id} requires {} decoded \
                                 bytes (2x={} > pool budget {pool_budget} bytes) and cannot be \
                                 streamed sub-row-group; rewrite or compact to Lance V2 before \
                                 updating wide columns under tight memory",
                                est.decoded_bytes,
                                est.decoded_bytes.saturating_mul(2)
                            )));
                        }
                        Ok(())
                    })
                    .await?;
            }
            v1_reader.num_rows_in_batch(0)
        } else {
            None
        };

        let batch_size = match (&legacy_batch_size, batch_size) {
            // If this is a v1 dataset we must use the row group size of the file
            (Some(legacy_batch_size), _) => *legacy_batch_size,
            // If this is a v2 dataset, let the user pick the batch size
            (None, Some(user_specified_batch_size)) => user_specified_batch_size,
            // Otherwise, default to 1024 if the user didn't specify anything
            (None, None) => {
                let default_batch_size = default_batch_size();
                u32::try_from(default_batch_size).map_err(|_| {
                    Error::invalid_input(format!(
                        "Fragment Updater: default batch size {default_batch_size} exceeds the u32 row-address limit"
                    ))
                })?
            }
        };
        // Blame whoever owns the zero: for a legacy file the size came from the file's
        // own first row group, so an empty one is a file-integrity problem, not a bad
        // argument.
        let batch_size = NonZeroU32::new(batch_size).ok_or_else(|| {
            if legacy_batch_size.is_some() {
                Error::corrupt_file_named(
                    "row group metadata",
                    format!(
                        "the first row group of fragment {} reports zero rows, so the updater \
                         has no batch size to rewrite it with",
                        fragment.id()
                    ),
                )
            } else {
                Error::invalid_input("Fragment Updater: batch size must be greater than zero")
            }
        })?;

        let input_stream = reader.read_all_tasks(batch_size.get()).await?;

        Ok(Self {
            fragment,
            input_stream,
            last_input: None,
            current_batch_physical_rows: None,
            prefetched_input: None,
            writer: None,
            seeds: SeedCollector::disabled(),
            group_writers: None,
            column_group_targets: None,
            seed_hook: None,
            write_schema,
            final_schema,
            allow_external_blob_outside_bases: false,
            file_writer_options: FileWriterOptions::default(),
            target_base: None,
            write_version,
            finished: false,
            deletion_restorer: DeletionRestorer::new(
                deletion_vector,
                legacy_batch_size,
                batch_size,
                write_version,
            ),
            blank_source: None,
            batch_chunks_rows_written: 0,
            batch_chunks_physical_rows: 0,
            discarded: false,
        })
    }

    /// Attach seed writers for updated fields that have an existing index.
    pub fn with_seed_hook(mut self, hook: Arc<dyn WriteSeedHook>) -> Self {
        self.seed_hook = Some(hook);
        self
    }

    /// Direct the newly written column data file into a registered target base.
    pub(crate) fn with_target_base(mut self, target_base: TargetBaseInfo) -> Self {
        self.target_base = Some(target_base);
        self
    }

    /// Place the data file this updater writes on a registered base, or back on
    /// the primary store when `target_base` is `None`.
    pub fn set_target_base(&mut self, target_base: Option<TargetBaseInfo>) {
        self.target_base = target_base;
    }

    /// The fragment being rewritten.
    pub fn fragment(&self) -> &FileFragment {
        &self.fragment
    }

    pub fn table(&self) -> &Table {
        self.fragment.table()
    }

    /// Returns the next [`RecordBatch`] as input for updater.
    ///
    /// Every batch this hands out must be passed back to [`Self::update`] before the
    /// next call: the deletion restorer advances there, so skipping it would leave
    /// deleted rows unaccounted for and fail the stream at its end.
    pub async fn next(&mut self) -> Result<Option<&RecordBatch>> {
        if self.finished {
            return Ok(None);
        }
        if self.last_input.is_some() {
            return Err(Error::invalid_input(
                "Fragment Updater: the previous input batch must be updated before reading the next batch",
            ));
        }
        if let Some((batch, physical_rows)) = self.prefetched_input.take() {
            self.last_input = Some(batch);
            self.current_batch_physical_rows = Some(physical_rows);
            return Ok(self.last_input.as_ref());
        }
        let batch_task = self.input_stream.next().await;
        match batch_task {
            None => {
                if !self.deletion_restorer.is_exhausted() {
                    // The stream cannot supply rows the restorer still needs. In
                    // practice that means the deletion vector points at rows the
                    // stream never produced — an id past the fragment's physical row
                    // count, or fewer rows read than the fragment claims to have.
                    //
                    // Deferred blanks can also be outstanding here, but only if no
                    // batch after the deferral had a live row, i.e. the whole fragment
                    // is deleted; `write_deletions` drops such a fragment before it
                    // reaches an updater, so that path is defensive. A legacy file
                    // cannot defer at all — its fully deleted batch is refused
                    // earlier, by `add_blanks`.
                    //
                    // Don't name a count: the deletion-vector case owes no blanks yet,
                    // so a number here would read as zero rows owed.
                    return Err(Error::not_supported(format!(
                        "Fragment Updater: the input stream for fragment {} ended while \
                         deleted rows were still unaccounted for, run compaction to \
                         materialize deletions first",
                        self.fragment.id(),
                    )));
                }
                self.finished = true;
                Ok(None)
            }
            Some(batch_task) => {
                let physical_rows = batch_task.num_rows;
                self.last_input = Some(batch_task.task.await?);
                self.current_batch_physical_rows = Some(physical_rows);
                Ok(self.last_input.as_ref())
            }
        }
    }

    /// Create a new Writer for new columns.
    ///
    /// After it is called, this Fragment contains the metadata of the new DataFile,
    /// containing the columns, even the data has not written yet.
    ///
    /// It is the caller's responsibility to close the [`FileWriter`].
    ///
    /// Internal use only.
    async fn new_writer(&mut self, schema: Schema) -> Result<Box<dyn GenericWriter>> {
        open_update_writer_in_base_with_options(
            self.write_version,
            self.table(),
            &schema,
            self.allow_external_blob_outside_bases,
            self.file_writer_options.clone(),
            self.target_base.as_ref(),
        )
        .await
    }

    /// Write the new file with `options` instead of the defaults. Call before
    /// the first [`Self::update`].
    pub fn set_file_writer_options(&mut self, options: FileWriterOptions) {
        debug_assert!(self.writer.is_none(), "the writer is already open");
        self.file_writer_options = options;
    }

    /// Allow trusted existing external blob references to pass through an update rewrite.
    /// Callers must separately validate any newly supplied references before writing.
    pub fn allow_external_blob_outside_bases(&mut self) {
        self.allow_external_blob_outside_bases = true;
    }

    /// Use the explicit business-group placement for a multi-group backfill.
    ///
    /// Each target owns one output file on its own base. This is the only way a
    /// backfill splits into per-group files; there is no implicit grouping
    /// derived from the persisted layout or the pack width.
    pub fn set_column_group_targets(&mut self, targets: Vec<ColumnGroupWriteTarget>) {
        self.column_group_targets = Some(targets);
    }

    /// Split the new-column schema into one output file per column group.
    ///
    /// Returns `None` when the caller supplied no explicit group targets or the
    /// write schema is empty; a backfill never derives group placement from the
    /// table's persisted layout. A blob column is refused when targets are set
    /// (blob files stay in the root, so they cannot share a group file).
    fn column_group_parts(&self, write_schema: &Schema) -> Result<Option<Vec<ColumnGroupPart>>> {
        // Only an explicit per-group placement splits a backfill: the persisted
        // layout never auto-packs new columns into one file per existing group.
        let Some(targets) = &self.column_group_targets else {
            return Ok(None);
        };
        if write_schema.fields.is_empty() {
            return Ok(None);
        }
        if write_schema.fields.iter().any(field_contains_blob) {
            return Err(Error::not_supported(
                "a multi-group add-columns batch cannot include a blob column; \
                 split the batch so blob columns are added separately"
                    .to_string(),
            ));
        }

        // A business call can name several groups in one batch. The caller has
        // already validated that every new top-level field belongs to exactly
        // one target; use that placement verbatim so each target gets its own
        // file and base, including when width packing would differ.
        let mut assigned = HashSet::with_capacity(write_schema.fields.len());
        let mut parts = Vec::with_capacity(targets.len());
        for target in targets {
            let mut indices = Vec::with_capacity(target.columns.len());
            for (position, field) in write_schema.fields.iter().enumerate() {
                if target.columns.contains(&field.name) {
                    indices.push(position);
                }
            }
            if indices.is_empty() {
                return Err(Error::invalid_input(
                    "a multi-group add-columns target matched no new fields".to_string(),
                ));
            }
            for position in &indices {
                if !assigned.insert(*position) {
                    return Err(Error::invalid_input(
                        "a new column was assigned to more than one column group".to_string(),
                    ));
                }
            }
            let ids: Vec<i32> = indices
                .iter()
                .map(|position| write_schema.fields[*position].id)
                .collect();
            parts.push(ColumnGroupPart {
                schema: write_schema.project_by_ids(&ids, true),
                indices,
                base_id: target.base_id,
            });
        }
        if assigned.len() != write_schema.fields.len() {
            return Err(Error::invalid_input(
                "every new column must be assigned to exactly one column group".to_string(),
            ));
        }
        Ok(Some(parts))
    }

    async fn write_batches(&mut self, batches: &[RecordBatch]) -> Result<()> {
        // The data file writer and the seed collector must see the same
        // representation: a Utf8View or BinaryView input is stored as its
        // classic offset type, and the writer's own conversion never reaches
        // the caller's batch, so normalize once here for both.
        let batches = batches
            .iter()
            .map(|batch| SchemaAdapter::new(batch.schema()).to_physical_batch(batch.clone()))
            .collect::<Result<Vec<_>>>()?;

        if self.group_writers.is_some() {
            let table = self.fragment.table();
            let write_version = self.write_version;
            let allow_external_blob_outside_bases = self.allow_external_blob_outside_bases;
            let file_writer_options = self.file_writer_options.clone();
            let seed_hook = self.seed_hook.clone();
            let group_writers = self
                .group_writers
                .as_mut()
                .ok_or_else(|| Error::internal("Fragment Updater: missing group writers"))?;
            for group in group_writers.iter_mut() {
                if group.writer.is_none() {
                    group.seeds = SeedCollector::for_write(
                        write_version,
                        Some(table),
                        &group.schema,
                        seed_hook.as_deref(),
                    )
                    .await?;
                    let target_base = match group.base_id {
                        Some(base_id) => Some(resolve_target_base(table, base_id).await?),
                        None => None,
                    };
                    group.writer = Some(
                        open_update_writer_in_base_with_options(
                            write_version,
                            table,
                            &group.schema,
                            allow_external_blob_outside_bases,
                            file_writer_options.clone(),
                            target_base.as_ref(),
                        )
                        .await?,
                    );
                }
            }
            for group in group_writers.iter_mut() {
                let projected = batches
                    .iter()
                    .map(|batch| {
                        batch.project(&group.indices).map_err(|error| {
                            Error::internal(format!(
                                "Fragment Updater: cannot project a column group: {error}"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                group
                    .writer
                    .as_mut()
                    .ok_or_else(|| Error::internal("Fragment Updater: missing group writer"))?
                    .write(&projected)
                    .await?;
                projected
                    .iter()
                    .try_for_each(|batch| group.seeds.observe(batch))?;
            }
            return Ok(());
        }

        if self.writer.is_none() {
            let write_schema = self
                .write_schema
                .as_ref()
                .ok_or_else(|| Error::internal("Fragment Updater: missing write schema"))?
                .clone();
            self.seeds = SeedCollector::for_write(
                self.write_version,
                Some(self.fragment.table()),
                &write_schema,
                self.seed_hook.as_deref(),
            )
            .await?;
            self.writer = Some(self.new_writer(write_schema).await?);
        }

        self.writer
            .as_mut()
            .ok_or_else(|| Error::internal("Fragment Updater: missing writer"))?
            .write(&batches)
            .await?;
        batches
            .iter()
            .try_for_each(|batch| self.seeds.observe(batch))
    }

    /// Update one batch.
    ///
    /// An error leaves the updater in an unspecified state: the deletion restorer may
    /// already have advanced past this batch's deleted rows, so retrying the same batch
    /// would count them twice. After an error, drop the updater and start over rather
    /// than calling `update` or `finish` again.
    pub async fn update(&mut self, batch: RecordBatch) -> Result<()> {
        self.update_batches(vec![batch]).await
    }

    /// Returns `true` when this updater targets a Legacy V1 fragment whose row groups are
    /// indivisible.
    #[doc(hidden)]
    pub fn is_legacy_v1(&self) -> bool {
        !self.deletion_restorer.can_defer()
    }

    /// Non-mutating lookahead returning how many deleted rows will be restored alongside the
    /// next `num_live_rows` live rows.
    #[doc(hidden)]
    pub fn peek_next_deleted_count(&mut self, num_live_rows: u32) -> Result<u32> {
        self.deletion_restorer
            .peek_deleted_count_for_live_rows(num_live_rows)
    }

    /// Estimate the per-deleted-row restored byte cost for `sample_batch` under this
    /// updater's storage format and write schema.
    #[doc(hidden)]
    pub fn estimate_blank_row_bytes(&self, sample_batch: &RecordBatch) -> Result<usize> {
        if sample_batch.num_rows() == 0 {
            return Ok(1);
        }
        let plans = blank_plans(
            sample_batch,
            self.deletion_restorer.storage_version,
            self.write_schema.as_ref(),
        )?;
        Ok(batch_blank_row_bytes(sample_batch, &plans))
    }

    fn ensure_write_schema(&mut self, output_schema: &ArrowSchema) -> Result<Schema> {
        if let Some(write_schema) = &self.write_schema {
            validate_output_layout(output_schema, write_schema, self.write_version)?;
        } else {
            // A leading deleted run may not produce any writable rows until a later batch.
            let mut final_schema = self.fragment.schema().merge(output_schema)?;
            final_schema.try_set_field_id(Some(self.fragment.table().manifest.max_field_id()))?;
            final_schema.validate()?;
            let write_schema = final_schema.project_by_schema(
                output_schema,
                OnMissing::Error,
                OnTypeMismatch::Error,
            )?;
            self.final_schema = Some(final_schema);
            self.write_schema = Some(write_schema);
        }
        self.write_schema
            .as_ref()
            .cloned()
            .ok_or_else(|| Error::internal("Fragment Updater: missing write schema"))
    }

    async fn write_blank_run_bounded(
        &mut self,
        blank_source: &RecordBatch,
        plans: &[BlankPlan],
        mut remaining: u32,
        max_blank_rows: u32,
    ) -> Result<()> {
        let cap = max_blank_rows.max(1);
        while remaining > 0 {
            let chunk_rows = remaining.min(cap);
            let offsets = (0..chunk_rows).collect::<Vec<_>>();
            let with_source = add_blanks_with_plans(blank_source.clone(), &offsets, plans)?;
            debug_assert_eq!(with_source.num_rows(), chunk_rows as usize + 1);
            let blanks = with_source.slice(0, chunk_rows as usize);
            self.write_batches(&[blanks]).await?;
            remaining -= chunk_rows;
        }
        Ok(())
    }

    /// Stream one bounded output chunk for the current V2 `next()` batch, splitting any
    /// leading or previously deferred deleted runs so each restored write stays within
    /// `max_restored_bytes`.
    #[doc(hidden)]
    pub async fn write_batch_chunk_bounded(
        &mut self,
        chunk: RecordBatch,
        max_restored_bytes: usize,
    ) -> Result<()> {
        if !self.deletion_restorer.can_defer() {
            return Err(Error::not_supported(
                "Fragment Updater: bounded chunk streaming is only supported on V2 fragments"
                    .to_string(),
            ));
        }
        let expected_rows = self
            .last_input
            .as_ref()
            .ok_or_else(|| {
                Error::invalid_input(
                    "Fragment Updater: no input data is available before update".to_string(),
                )
            })?
            .num_rows();
        let next_written = self
            .batch_chunks_rows_written
            .checked_add(chunk.num_rows())
            .ok_or_else(|| {
                Error::internal("Fragment Updater: chunk row count overflow".to_string())
            })?;
        if next_written > expected_rows {
            return Err(Error::invalid_input(format!(
                "Fragment Updater: chunk rows {next_written} exceed source batch rows {expected_rows}"
            )));
        }

        let write_schema = self.ensure_write_schema(chunk.schema().as_ref())?;
        let max_restored_bytes = max_restored_bytes.max(1);
        if self.writer.is_none() {
            let budget = max_restored_bytes as u64;
            if self.file_writer_options.data_cache_bytes.is_none() {
                self.file_writer_options.data_cache_bytes =
                    bounded_writer_data_cache_bytes(self.write_version, &write_schema, budget);
            }
            if self.file_writer_options.max_page_bytes.is_none() {
                let default_max_page = std::env::var("LANCE_FILE_WRITER_MAX_PAGE_BYTES")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(32 * 1024 * 1024);
                if budget < default_max_page {
                    self.file_writer_options.max_page_bytes = Some(budget);
                }
            }
        }

        if chunk.num_rows() == 0 {
            if expected_rows != 0 {
                return Ok(());
            }
            // Fully deleted V2 input batch: defer its deleted rows (bounded by this
            // batch's exact physical row count), then flush immediately if a blank
            // source is already available from an earlier live batch.
            let batch_physical_rows = self
                .current_batch_physical_rows
                .unwrap_or(self.deletion_restorer.max_output_rows.get());
            let _ = self.deletion_restorer.restore_with_max_rows(
                chunk,
                Some(&write_schema),
                batch_physical_rows,
            )?;
            if let Some(blank_source) = self.blank_source.clone()
                && self.deletion_restorer.has_pending_blanks()
            {
                let pending = self.deletion_restorer.take_all_pending_blanks();
                self.flush_blank_run_bounded(
                    &blank_source,
                    Some(&write_schema),
                    pending,
                    max_restored_bytes,
                )
                .await?;
            }
            return Ok(());
        }

        let plans = blank_plans(
            &chunk,
            self.deletion_restorer.storage_version,
            Some(&write_schema),
        )?;
        let blank_source_for_runs = if self.deletion_restorer.has_pending_blanks()
            || !self.deletion_restorer.is_exhausted()
        {
            match self.blank_source.clone() {
                Some(source) => Some(source),
                None => {
                    let compacted = compact_blank_source(
                        &chunk.slice(0, 1),
                        self.deletion_restorer.storage_version,
                        Some(&write_schema),
                    )?;
                    self.blank_source = Some(compacted.clone());
                    Some(compacted)
                }
            }
        } else {
            None
        };

        // Flush any blanks deferred by earlier empty batches in bounded chunks.
        if self.deletion_restorer.has_pending_blanks() {
            let blank_source = blank_source_for_runs
                .as_ref()
                .expect("blank source initialized when pending blanks exist");
            let pending = self.deletion_restorer.take_all_pending_blanks();
            self.flush_blank_run_bounded(
                blank_source,
                Some(&write_schema),
                pending,
                max_restored_bytes,
            )
            .await?;
        }

        // Split any contiguous leading deleted rows before live row 0 of `chunk` into
        // bounded blank-only chunks.
        let batch_physical_rows = self
            .current_batch_physical_rows
            .unwrap_or(self.deletion_restorer.max_output_rows.get());
        let remaining_physical =
            batch_physical_rows.saturating_sub(self.batch_chunks_physical_rows);
        let leading_deleted = self
            .deletion_restorer
            .drain_contiguous_deleted_run(remaining_physical)?;
        if leading_deleted > 0 {
            let blank_source = blank_source_for_runs
                .as_ref()
                .expect("blank source initialized when restorer is not exhausted");
            self.flush_blank_run_bounded(
                blank_source,
                Some(&write_schema),
                leading_deleted,
                max_restored_bytes,
            )
            .await?;
            self.batch_chunks_physical_rows = self
                .batch_chunks_physical_rows
                .checked_add(leading_deleted)
                .ok_or_else(|| {
                    Error::internal("Fragment Updater: physical row count overflow".to_string())
                })?;
        }

        // Now `current_row_id` aligns with live row 0 of `chunk`. Restore only strictly
        // inter-live deleted rows; any trailing deleted run after the last live row stays
        // in the restorer to be split cleanly before the next chunk or in `finish_batch_chunks`.
        let num_live_rows = u32::try_from(chunk.num_rows()).map_err(|_| {
            Error::internal(format!(
                "Fragment Updater: chunk has {} rows, exceeding u32 limit",
                chunk.num_rows()
            ))
        })?;
        let inter_live_deleted = self
            .deletion_restorer
            .inter_live_deleted_offsets(num_live_rows)?;
        let restored_rows = num_live_rows
            .checked_add(u32::try_from(inter_live_deleted.len()).map_err(|_| {
                Error::internal("Fragment Updater: inter-live deleted count overflow".to_string())
            })?)
            .ok_or_else(|| {
                Error::internal("Fragment Updater: restored row count overflow".to_string())
            })?;
        if inter_live_deleted.is_empty() {
            self.write_batches(&[chunk]).await?;
        } else {
            let steps =
                plan_inter_live_subchunks(&chunk, &plans, &inter_live_deleted, max_restored_bytes);
            for step in steps {
                match step {
                    RestoredSubChunk::BlankRun(count) => {
                        let blank_source = blank_source_for_runs
                            .as_ref()
                            .expect("blank source initialized for inter-live blank run");
                        self.flush_blank_run_bounded(
                            blank_source,
                            Some(&write_schema),
                            count,
                            max_restored_bytes,
                        )
                        .await?;
                    }
                    RestoredSubChunk::Live {
                        start,
                        len,
                        inter_live_offsets,
                    } => {
                        let sub = if start == 0 && len == chunk.num_rows() {
                            chunk.clone()
                        } else {
                            chunk.slice(start, len)
                        };
                        let to_write = if inter_live_offsets.is_empty() {
                            sub
                        } else {
                            add_blanks_with_plans(sub, &inter_live_offsets, &plans)?
                        };
                        self.write_batches(&[to_write]).await?;
                    }
                }
            }
        }
        self.deletion_restorer
            .advance_current_row_id(restored_rows)?;
        self.batch_chunks_physical_rows = self
            .batch_chunks_physical_rows
            .checked_add(restored_rows)
            .ok_or_else(|| {
                Error::internal("Fragment Updater: physical row count overflow".to_string())
            })?;
        self.batch_chunks_rows_written = next_written;

        Ok(())
    }

    /// Finish the current V2 `next()` batch after all live chunks have been written,
    /// emitting any trailing deleted run in bounded chunks within `max_restored_bytes`.
    #[doc(hidden)]
    pub async fn finish_batch_chunks(&mut self, max_restored_bytes: usize) -> Result<()> {
        let expected_rows = self
            .last_input
            .as_ref()
            .ok_or_else(|| {
                Error::invalid_input(
                    "Fragment Updater: no input data is available before update".to_string(),
                )
            })?
            .num_rows();
        if self.batch_chunks_rows_written != expected_rows {
            return Err(Error::invalid_input(format!(
                "Fragment Updater: new batch has different size with the source batch: {} != {}",
                expected_rows, self.batch_chunks_rows_written
            )));
        }

        if expected_rows > 0 {
            let max_restored_bytes = max_restored_bytes.max(1);
            let batch_physical_rows = self
                .current_batch_physical_rows
                .unwrap_or(self.deletion_restorer.max_output_rows.get());
            let remaining_physical =
                batch_physical_rows.saturating_sub(self.batch_chunks_physical_rows);
            let trailing_deleted = self
                .deletion_restorer
                .drain_contiguous_deleted_run(remaining_physical)?;
            if trailing_deleted > 0 {
                let write_schema = self.write_schema.clone();
                let blank_source = self.blank_source.clone().ok_or_else(|| {
                    Error::internal(
                        "Fragment Updater: missing blank source for trailing deleted run"
                            .to_string(),
                    )
                })?;
                self.flush_blank_run_bounded(
                    &blank_source,
                    write_schema.as_ref(),
                    trailing_deleted,
                    max_restored_bytes,
                )
                .await?;
            }
        }

        if self.deletion_restorer.is_exhausted() {
            self.blank_source = None;
        }
        self.batch_chunks_rows_written = 0;
        self.batch_chunks_physical_rows = 0;
        self.current_batch_physical_rows = None;
        self.last_input = None;
        Ok(())
    }

    async fn flush_blank_run_bounded(
        &mut self,
        blank_source: &RecordBatch,
        write_schema: Option<&Schema>,
        total_blanks: u32,
        max_restored_bytes: usize,
    ) -> Result<()> {
        let plans = blank_plans(
            blank_source,
            self.deletion_restorer.storage_version,
            write_schema,
        )?;
        let per_blank_bytes = batch_blank_row_bytes(blank_source, &plans);
        let max_blank_rows = u32::try_from((max_restored_bytes / per_blank_bytes).max(1))
            .unwrap_or(u32::MAX)
            .min(self.deletion_restorer.max_output_rows.get());
        self.write_blank_run_bounded(blank_source, &plans, total_blanks, max_blank_rows)
            .await
    }

    /// Update one input batch with output split across several batches.
    ///
    /// The batches together must have as many rows as the batch returned by
    /// [`Self::next`], and must share column types. They reach the writer without
    /// being concatenated, so the output for one input batch may hold more
    /// variable-width data than one array with 32-bit offsets can address. Legacy
    /// files are the exception: each restored batch has to reproduce a row group, so
    /// their batches are concatenated first.
    ///
    /// Errors leave the updater in the same unspecified state as [`Self::update`].
    pub async fn update_batches(&mut self, batches: Vec<RecordBatch>) -> Result<()> {
        let Some(last) = self.last_input.as_ref() else {
            return Err(Error::invalid_input(
                "Fragment Updater: no input data is available before update".to_string(),
            ));
        };
        let Some(first) = batches.first() else {
            return Err(Error::invalid_input(
                "Fragment Updater: cannot update with an empty batch list",
            ));
        };

        let num_rows = batches.iter().map(RecordBatch::num_rows).sum::<usize>();
        if last.num_rows() != num_rows {
            return Err(Error::invalid_input(format!(
                "Fragment Updater: new batch has different size with the source batch: {} != {}",
                last.num_rows(),
                num_rows
            )));
        };

        let output_schema = first.schema();
        let concatenates = !self.deletion_restorer.can_defer() && batches.len() > 1;
        if let Some(mismatch) = batches.iter().skip(1).find(|batch| {
            batch.num_columns() != first.num_columns()
                || batch
                    .schema_ref()
                    .fields()
                    .iter()
                    .zip(output_schema.fields())
                    .any(|(actual, expected)| {
                        actual.data_type() != expected.data_type()
                            || (concatenates && actual.name() != expected.name())
                    })
        }) {
            return Err(Error::invalid_input(format!(
                "Fragment Updater: new batches have different column types or names: {:?} != {:?}",
                mismatch.schema_ref().fields(),
                output_schema.fields()
            )));
        }

        let write_schema = self.ensure_write_schema(&output_schema)?;
        for batch in batches.iter().skip(1) {
            if !Arc::ptr_eq(batch.schema_ref(), &output_schema) {
                validate_output_layout(batch.schema_ref(), &write_schema, self.write_version)?;
            }
        }

        // A backfill that adds columns from several groups writes one file per
        // group, so no file spans groups and the storage split can place every
        // file in its group instead of leaving it in the root.
        if self.writer.is_none() && self.group_writers.is_none() {
            let parts = self.column_group_parts(&write_schema)?;
            self.group_writers = parts.map(|parts| {
                parts
                    .into_iter()
                    .map(|part| ColumnGroupWriter {
                        indices: part.indices,
                        schema: part.schema,
                        base_id: part.base_id,
                        writer: None,
                        seeds: SeedCollector::default(),
                    })
                    .collect()
            });
        }

        let batches = if concatenates {
            vec![arrow_select::concat::concat_batches(
                &output_schema,
                &batches,
            )?]
        } else if num_rows == 0 {
            batches.into_iter().take(1).collect()
        } else {
            // Restoring an empty batch defers the deleted run at its position, and
            // deferred blanks are written ahead of everything restored in this call.
            batches
                .into_iter()
                .filter(|batch| batch.num_rows() > 0)
                .collect::<Vec<_>>()
        };

        let current_blank_source = batches
            .first()
            .filter(|batch| batch.num_rows() > 0)
            .map(|batch| batch.slice(0, 1));

        // Add back deletions that belong to this input batch. Blanks deferred by
        // earlier empty batches are emitted separately below so each write stays
        // bounded by the updater's chosen batch size.
        let mut remaining_physical = self
            .current_batch_physical_rows
            .unwrap_or(self.deletion_restorer.max_output_rows.get());
        let mut restored = Vec::with_capacity(batches.len());
        for batch in batches {
            let max_rows = if self.deletion_restorer.can_defer() {
                remaining_physical
            } else {
                self.deletion_restorer.max_output_rows.get()
            };
            if let Some(batch) = self.deletion_restorer.restore_with_max_rows(
                batch,
                Some(&write_schema),
                max_rows,
            )? {
                remaining_physical = remaining_physical.saturating_sub(batch.num_rows() as u32);
                restored.push(batch);
            }
        }

        // A slice would keep all of the source batch's buffers alive until this
        // fragment finishes. Materialize the single row only when a later batch can
        // still need it. The temporary slice above lives only for this update.
        // Legacy files never defer, so they never need a source at all.
        let retained_blank_source = if self.deletion_restorer.can_defer()
            && !self.deletion_restorer.is_exhausted()
            && self.blank_source.is_none()
        {
            current_blank_source
                .as_ref()
                .map(|source| {
                    compact_blank_source(
                        source,
                        self.deletion_restorer.storage_version,
                        Some(&write_schema),
                    )
                })
                .transpose()?
        } else {
            None
        };
        let blank_source = retained_blank_source
            .as_ref()
            .or(self.blank_source.as_ref())
            .cloned();

        if let Some(blank_source) = blank_source
            .as_ref()
            .filter(|_| self.deletion_restorer.has_pending_blanks())
        {
            let plans = blank_plans(
                blank_source,
                self.deletion_restorer.storage_version,
                Some(&write_schema),
            )?;
            while let Some(blanks) = self
                .deletion_restorer
                .take_pending_blanks_with_plans(blank_source, &plans)?
            {
                self.write_batches(&[blanks]).await?;
            }
        }

        if !restored.is_empty() {
            self.write_batches(&restored).await?;
        }
        if self.deletion_restorer.is_exhausted() {
            self.blank_source = None;
        } else if retained_blank_source.is_some() {
            self.blank_source = retained_blank_source;
        }
        // `last_input` is the state token pairing one successful `next` with one
        // successful `update`. Clearing it rejects duplicate updates and lets the
        // next input batch advance the restorer exactly once.
        self.current_batch_physical_rows = None;
        self.last_input = None;

        Ok(())
    }

    /// Finish updating this fragment, and returns the updated [`Fragment`].
    pub async fn finish(&mut self) -> Result<Fragment> {
        if self.discarded {
            return Err(Error::invalid_input(format!(
                "Fragment Updater: the update of fragment {} has already failed and its \
                 data file was removed; start the update again",
                self.fragment.id(),
            )));
        }
        if self.last_input.is_some() {
            return Err(Error::invalid_input(
                "Fragment Updater: cannot finish while the last input batch has not been updated",
            ));
        }
        // Probe the stream before blaming the deletion vector. A caller that simply
        // stopped polling also leaves deleted rows unaccounted for, and telling it to run
        // compaction would be the wrong remedy; which of the two conditions it hits
        // otherwise depends only on where the deletions happen to fall. Some callers know
        // their update fits in one batch and call `finish` without polling `next` once
        // more, so preserve that usage rather than requiring a terminal `next`. Keep a
        // batch found by the probe so the error is recoverable and repeated `finish`
        // calls cannot discard the stream one batch at a time.
        if !self.finished {
            if self.prefetched_input.is_none()
                && let Some(batch_task) = self.input_stream.next().await
            {
                let physical_rows = batch_task.num_rows;
                self.prefetched_input = Some((batch_task.task.await?, physical_rows));
            }
            if self.prefetched_input.is_some() {
                return Err(Error::invalid_input(
                    "Fragment Updater: cannot finish while unread input batches remain; call next and update until the input stream ends",
                ));
            }
        }

        if !self.deletion_restorer.is_exhausted() {
            // The stream really is exhausted and blanks are still owed, which is the same
            // condition -- and the same remedy -- as the check in [`Self::next`].
            return Err(Error::not_supported(format!(
                "Fragment Updater: cannot finish fragment {} while deleted rows are still \
                 unaccounted for, run compaction to materialize deletions first",
                self.fragment.id(),
            )));
        }

        // Every data file in a fragment must cover the same physical rows, and the
        // restorer has counted exactly the rows handed to the writer. Compare the two
        // rather than trust the deletion vector to have been well formed: an id at or
        // past the fragment's last row would otherwise be restored as if it named a
        // real row, and the file would be committed one row long.
        //
        // The guards above already reject every way a caller can end up short, so this
        // one is only reachable from a deletion vector that names rows the fragment does
        // not have -- state `a normal deletion` cannot produce and only a corrupt or
        // hand-written deletion file can. It therefore has no end-to-end test by
        // construction; `test_restore_deletes_overshoots_when_deletion_vector_runs_one_past_the_end`
        // pins the miscount it detects at the restorer level.
        //
        // Only the metadata count that `FileFragment::physical_rows` itself trusts is
        // usable here. Datasets written before the writer version existed could record
        // a wrong `physical_rows`, and the reader ignores it for exactly that reason, so
        // comparing against it would reject sound updates. Those fragments keep the
        // weaker checks above.
        if self.table().manifest.writer_version.is_some()
            && let Some(physical_rows) = self.fragment.metadata().physical_rows
        {
            let restored = self.deletion_restorer.current_row_id as usize;
            if restored != physical_rows {
                return Err(Error::internal(format!(
                    "Fragment Updater: fragment {} has {physical_rows} physical rows but the \
                     update produced {restored}; the fragment's deletion vector may name rows \
                     it does not have",
                    self.fragment.id(),
                )));
            }
        }

        // Only now is the stream known to be both exhausted and fully accounted for.
        // Marking it finished any earlier would make a following `next` report a clean end
        // of stream while blanks were still owed.
        self.finished = true;

        if let Some(mut group_writers) = self.group_writers.take() {
            let storage = self.fragment.table().state.storage.clone();
            let base = self.fragment.table().state.base.clone();
            let fragment_id = self.fragment.id() as u64;
            let mut base_ids = Vec::new();
            let mut seen_bases = HashSet::new();
            for group in group_writers.iter() {
                if let Some(base_id) = group.base_id
                    && seen_bases.insert(base_id)
                {
                    base_ids.push(base_id);
                }
            }
            let mut cleanup_targets = Vec::new();
            for base_id in base_ids {
                cleanup_targets.push(resolve_target_base(self.fragment.table(), base_id).await?);
            }
            let mut finished: Vec<DataFile> = Vec::with_capacity(group_writers.len());
            for group in group_writers.iter_mut() {
                let Some(mut writer) = group.writer.take() else {
                    continue;
                };
                if let Err(error) = group.seeds.flush(writer.as_mut()).await {
                    Self::cleanup_written_files(
                        storage.clone(),
                        base.clone(),
                        &cleanup_targets,
                        fragment_id,
                        std::mem::take(&mut finished),
                    )
                    .await;
                    return Err(error);
                }
                match writer.finish().await {
                    Ok((_, data_file)) => finished.push(data_file),
                    Err(error) => {
                        Self::cleanup_written_files(
                            storage.clone(),
                            base.clone(),
                            &cleanup_targets,
                            fragment_id,
                            std::mem::take(&mut finished),
                        )
                        .await;
                        return Err(error);
                    }
                }
            }
            self.fragment.metadata_mut().files.extend(finished);
        } else if let Some(writer) = self.writer.as_mut() {
            self.seeds.flush(writer.as_mut()).await?;
            let (_, data_file) = writer.finish().await?;
            if let Err(error) = Box::pin(self.check_new_children(&data_file)).await {
                // The writer is finished, so it has no unfinished file to clean up.
                self.writer = None;
                self.discarded = true;
                self.remove_data_file(data_file).await;
                return Err(error);
            }
            self.fragment.metadata_mut().files.push(data_file);
        }
        // A finished writer is no longer an unfinished resource to clean up, and
        // dropping it makes repeated `finish` calls idempotent instead of appending
        // the same data file twice.
        self.writer = None;

        Ok(self.fragment.metadata().clone())
    }

    /// Compare each stored list or struct that gained a child with the new values, to
    /// catch ones that a read cannot merge.
    ///
    /// A child added below a stored list is written to the new data file with its
    /// own offsets, and a read merges the fragment's files row by row. That merge
    /// needs the same list lengths in every file, and nothing compares them while
    /// the new values are written. Once such a file is committed, reads,
    /// compactions and later updates of the column fail in the merge.
    ///
    /// The merge lets one side stand in for the other when it is null in every row
    /// of a batch, so whether a read fails depends on where its batches end. A side
    /// that stands in has no values for its required fields, so the merge fails if
    /// the other side has items that need them. The new file is therefore held to
    /// the merge of the fragment as one batch, which is the answer that holds for
    /// every batch size; see [`ListMergeCheck`]. Rows that are deleted count,
    /// because a compaction merges them as well, but not for required fields.
    ///
    /// A struct is stored in every file that has a child of it, with its own nulls,
    /// and a read shows the row if any of them does. That fails if a file in which
    /// the struct is null has a required child, because the child has no value. It
    /// takes one row, and nullable children have no such limit, so a struct outside a
    /// list is only read back if a required child is involved.
    ///
    /// The stored files and the new one are read side by side, a batch at a time:
    /// one leaf of each new field from the new file, and one stored leaf of each
    /// struct that gains a field from the stored files. A leaf carries the offsets of every
    /// list above it, and the reader takes them from each file that has a part of
    /// the list. The two readers can cut the rows into different batches, so the
    /// rows are paired by position; see [`ReadBack`].
    ///
    /// An error of the read-back is returned as it is. The lists were then not all
    /// compared, so the new file cannot be kept.
    async fn check_new_children(&mut self, data_file: &DataFile) -> Result<()> {
        let (Some(write_schema), Some(final_schema)) = (&self.write_schema, &self.final_schema)
        else {
            return Ok(());
        };
        // The read-back below is for the current file format. Legacy files are
        // not checked, as before.
        if self.is_legacy_v1() {
            return Ok(());
        }
        let (stored_leaf_ids, leaf_ids, columns) =
            new_children(write_schema, self.fragment.schema());
        if leaf_ids.is_empty() {
            return Ok(());
        }
        // Read through the schema the commit will publish, which is what the
        // writer stored: from 2.2 on a legacy blob is written, and then
        // published, as blob v2.
        let mut read_schema = final_schema.clone();
        if writes_blob_v2(self.write_version) {
            for field in write_schema.fields_pre_order() {
                if field.is_blob()
                    && !field.is_blob_v2()
                    && let Some(field) = read_schema.mut_field_by_id(field.id)
                {
                    field.promote_blob_v2()?;
                }
            }
            read_schema.try_set_field_id(None)?;
        }
        // Read a blob as its description, as a scan does. The reader cannot
        // decode a blob field that is still in its logical form.
        let project = |schema: &Schema, leaf_ids: &[i32]| {
            let mut projection = schema.project_by_ids(leaf_ids, true);
            projection.fields = projection
                .fields
                .into_iter()
                .map(|field| BlobHandling::BlobsDescriptions.unload_if_needed(field))
                .collect();
            projection
        };
        // The stored leaves were picked from the fragment's schema, so project them
        // from it.
        let stored_projection = project(self.fragment.schema(), &stored_leaf_ids);
        let added_projection = project(&read_schema, &leaf_ids);
        // Each side is read through the schema its fields come from, because a
        // reader opens a data file only for the fields its context knows. The
        // table's schema does not have the new fields yet. The schema to publish
        // can lack a stored one: a cast writes a child again under a new id.
        let stored_context = self.fragment.read_context();
        let added_context = stored_context.with_schema(Arc::new(read_schema));
        // Compare the data files themselves. A read merges them before it applies
        // any overlay, so an overlay must not stand in for either side here.
        let mut stored = self.fragment.metadata().clone();
        stored.overlays.clear();
        let mut added = stored.clone();
        added.files = vec![data_file.clone()];
        // Keep the deleted rows, which come with a null row address.
        let config = FragReadConfig::default()
            .with_row_address(true)
            .with_make_deletions_null(true);
        let batch_size = self.deletion_restorer.max_output_rows.get();
        let stored =
            FragmentReader::open(stored_context, &stored, &stored_projection, config.clone())
                .await?;
        let added = FragmentReader::open(&added_context, &added, &added_projection, config).await?;
        let mut stored = ReadBack::new(stored.read_all_tasks(batch_size).await?);
        let mut added = ReadBack::new(added.read_all_tasks(batch_size).await?);

        let fragment_id = self.fragment.id();
        let uneven = || {
            Error::internal(format!(
                "Fragment Updater: the new data file of fragment {fragment_id} and the stored \
                 files were not read back with the same rows"
            ))
        };
        // The stored batches hold one leaf of a struct, and a null struct, or a list
        // that is null in every row, lacks the values of all of them. The new batches
        // can lack a struct that both files hold, if its new fields need no check.
        let stored_fields = ArrowSchema::from(self.fragment.schema()).fields;
        let added_fields = ArrowSchema::from(write_schema).fields;
        let mut check = ListMergeCheck::with_fields(stored_fields, added_fields);
        loop {
            // A read that fails on either side is returned before the rows are counted.
            let rows = match (stored.rows_in_hand().await?, added.rows_in_hand().await?) {
                (0, 0) => break,
                (0, _) | (_, 0) => return Err(uneven()),
                (stored, added) => stored.min(added),
            };
            let (stored, added) = (stored.take(rows), added.take(rows));
            // A deleted row has a null row address. Its lists stay in the batch,
            // where the check counts only whether they are null: a filter would
            // build the arrays again, which arrow cannot do for every array a
            // file can hold.
            let live = stored.column_by_name(ROW_ADDR).ok_or_else(uneven)?.nulls();
            let live = live.filter(|rows| rows.null_count() > 0).cloned();
            let (stored, added) = (stored.drop_column(ROW_ADDR)?, added.drop_column(ROW_ADDR)?);
            check.observe(&stored, &added, live.as_ref());
        }
        if let Some(lists) = check.mismatch() {
            return Err(Error::invalid_input(format!(
                "Fragment Updater: the new values for {} do not line up with the lists \
                 stored in fragment {fragment_id}: a stored list of `{}` has length {} where \
                 the new list has length {}. A child added to a stored list needs a list of \
                 the same length in every row",
                columns.join(", "),
                lists.path,
                lists.left_len,
                lists.right_len,
            )));
        }
        let Some(missing) = check.missing_value() else {
            return Ok(());
        };
        let (holder, field) = field_paths(final_schema, &missing.path);
        let row = missing.row;
        Err(Error::invalid_input(if missing.on_left {
            format!(
                "Fragment Updater: the stored struct `{holder}` is null in row {row} of \
                 fragment {fragment_id} (deleted rows counted) but the new one is not, and \
                 the stored field `{field}` is not nullable, so it would have no value in \
                 that row. Make the new struct null in every row where the stored one is \
                 null, or make `{field}` nullable first",
            )
        } else {
            format!(
                "Fragment Updater: the new struct `{holder}` is null in row {row} of \
                 fragment {fragment_id} (deleted rows counted) but the stored one is not, and \
                 the new field `{field}` is not nullable, so it would have no value in that \
                 row. Give `{field}` a value in every row where the stored struct is not \
                 null, or make it nullable",
            )
        }))
    }

    /// Remove a data file, and any blob sidecars, that `finish` wrote and will not keep.
    async fn remove_data_file(&mut self, data_file: DataFile) {
        let mut fragment = Fragment::new(self.fragment.id() as u64);
        fragment.files.push(data_file);
        cleanup_data_fragments(
            &self.table().state.storage,
            &self.table().state.base,
            self.target_base.as_ref().map(std::slice::from_ref),
            &[fragment],
        )
        .await;
    }

    /// Remove data files a multi-group finish wrote before it failed.
    async fn cleanup_written_files(
        storage: Arc<Storage>,
        base: Path,
        target_bases: &[TargetBaseInfo],
        fragment_id: u64,
        files: Vec<DataFile>,
    ) {
        if files.is_empty() {
            return;
        }
        let mut fragment = Fragment::new(fragment_id);
        fragment.files = files;
        cleanup_data_fragments(
            &storage,
            &base,
            (!target_bases.is_empty()).then_some(target_bases),
            &[fragment],
        )
        .await;
    }

    /// Clean up any data file and blob sidecars created by the current unfinished writer.
    pub async fn cleanup_unfinished_writer(&mut self) {
        if let Some(group_writers) = self.group_writers.take() {
            let mut base_ids = Vec::new();
            let mut seen_bases = HashSet::new();
            for group in group_writers.iter() {
                if let Some(base_id) = group.base_id
                    && seen_bases.insert(base_id)
                {
                    base_ids.push(base_id);
                }
            }
            let mut cleanup_targets = Vec::new();
            for base_id in base_ids {
                if let Ok(target) = resolve_target_base(self.fragment.table(), base_id).await {
                    cleanup_targets.push(target);
                }
            }
            let mut fragment = Fragment::new(self.fragment.id() as u64);
            for group in group_writers {
                let Some(writer) = group.writer else {
                    continue;
                };
                let (path, base_id) = writer.data_file_path();
                let path = path.to_string();
                drop(writer);
                if !path.is_empty() {
                    fragment.files.push(DataFile::new(
                        path,
                        vec![],
                        vec![],
                        self.write_version,
                        None,
                        base_id,
                    ));
                }
            }
            if !fragment.files.is_empty() {
                cleanup_data_fragments(
                    &self.fragment.table().state.storage,
                    &self.fragment.table().state.base,
                    (!cleanup_targets.is_empty()).then_some(cleanup_targets.as_slice()),
                    &[fragment],
                )
                .await;
            }
            return;
        }
        let Some(writer) = self.writer.take() else {
            return;
        };
        let (path, base_id) = writer.data_file_path();
        let path = path.to_string();
        drop(writer);

        if path.is_empty() {
            return;
        }

        let mut fragment = Fragment::new(self.fragment.id() as u64);
        // cleanup_data_fragments only needs path/base_id to remove the unfinished
        // data file and any blob sidecars. Build a minimal synthetic fragment so
        // we can reuse the shared cleanup path without fabricating full metadata.
        fragment.files.push(DataFile::new(
            path,
            vec![],
            vec![],
            self.write_version,
            None,
            base_id,
        ));
        cleanup_data_fragments(
            &self.table().state.storage,
            &self.table().state.base,
            self.target_base.as_ref().map(std::slice::from_ref),
            &[fragment],
        )
        .await;
    }

    /// Get the final schema of the fragment after the update.
    ///
    /// This may be None if the schema is not known. This can happen if it was
    /// not specified up front and the first batch of results has not yet been
    /// processed.
    pub fn schema(&self) -> Option<&Schema> {
        self.final_schema.as_ref()
    }
}

/// One side of the read-back in [`Updater::check_new_children`]: its batches,
/// and the rows of the batch in hand that are not compared yet.
///
/// The two sides come from two readers, and each cuts the rows into batches by
/// its own columns: a byte target or a dictionary with more values than its keys
/// can count ends a batch early. So the rows are paired by position, not by batch.
struct ReadBack {
    tasks: ReadBatchTaskStream,
    in_hand: RecordBatch,
}

impl ReadBack {
    fn new(tasks: ReadBatchTaskStream) -> Self {
        Self {
            tasks,
            in_hand: RecordBatch::new_empty(Arc::new(ArrowSchema::empty())),
        }
    }

    /// The number of rows in hand, after reading on when none are left. Zero at
    /// the end of this side.
    async fn rows_in_hand(&mut self) -> Result<usize> {
        while self.in_hand.num_rows() == 0 {
            let Some(task) = self.tasks.next().await else {
                return Ok(0);
            };
            self.in_hand = task.task.await?;
        }
        Ok(self.in_hand.num_rows())
    }

    /// Hands out the first `rows` of the rows in hand.
    fn take(&mut self, rows: usize) -> RecordBatch {
        let rows = rows.min(self.in_hand.num_rows());
        let taken = self.in_hand.slice(0, rows);
        self.in_hand = self.in_hand.slice(rows, self.in_hand.num_rows() - rows);
        taken
    }
}

/// Formats the path of the struct that holds a field, and the path of the field.
///
/// `names` is the path in a `MissingValue`, which leaves out the items of a list of
/// structs. A path that a user can pass on has to name them.
fn field_paths(schema: &Schema, names: &[String]) -> (String, String) {
    let mut path: Vec<&str> = Vec::new();
    let mut above: Option<&LanceField> = None;
    for name in names {
        if let Some(list) = above.filter(|field| !field.logical_type.is_struct())
            && let [item] = list.children.as_slice()
            && item.logical_type.is_struct()
        {
            path.push(&item.name);
            above = Some(item);
        }
        let siblings = above.map_or(&schema.fields, |field| &field.children);
        above = siblings.iter().find(|field| &field.name == name);
        path.push(name);
    }
    let holder = &path[..path.len().saturating_sub(1)];
    (
        format_field_path_minimal(holder),
        format_field_path_minimal(&path),
    )
}

/// Finds the fields `write_schema` adds below a list or a struct that `stored`
/// already has, where a read can fail to merge them.
///
/// Returns the ids of the leaves to read back from the stored files and from the
/// new file, along with the names of the top-level columns they belong to: one
/// stored leaf of each struct that gains a field, and one leaf of each new field.
/// One leaf is enough, because every leaf below a list carries that list's offsets
/// and tells where the structs above it are null.
///
/// Outside a variable-size list only the nulls of the structs can be in the way,
/// and only if a required field sits below them: the new field, or a stored field
/// beside it or beside a struct above it. Any other new field is left out, so that
/// adding it reads nothing back. So is one in a struct that cannot be null, because
/// the writer refuses a null there.
fn new_children(write_schema: &Schema, stored: &Schema) -> (Vec<i32>, Vec<i32>, Vec<String>) {
    /// The cheapest leaf below `field` to read, or the first one where the field
    /// has no fixed-width leaf. Blobs, packed structs and maps are read whole.
    fn first_leaf(mut field: &LanceField) -> &LanceField {
        for name in field.validity_leaf_path().unwrap_or_default() {
            let child = field.children.iter().find(|child| child.name == name);
            field = child.expect("the path names a child at every step");
        }
        while !(field.is_blob()
            || field.is_packed_struct()
            || matches!(field.data_type(), DataType::Map(..)))
        {
            let Some(child) = field.children.first() else {
                break;
            };
            field = child;
        }
        field
    }

    /// The stored field above a field, and what is at or above it.
    #[derive(Clone, Copy)]
    struct Holder<'a> {
        field: &'a LanceField,
        /// A variable-size list.
        in_list: bool,
        /// A nullable field.
        nullable: bool,
        /// A struct that can be null and has a required field only `stored` has.
        needs_value: bool,
    }

    fn visit(
        field: &LanceField,
        stored: &Schema,
        holder: Option<Holder>,
        stored_leaf_ids: &mut Vec<i32>,
        leaf_ids: &mut Vec<i32>,
    ) {
        let Some(stored_field) = stored.field_by_id(field.id) else {
            // A new field. It has nothing to line up with if it is a new column.
            if let Some(holder) = holder
                && (holder.in_list || holder.needs_value || holder.nullable && !field.nullable)
            {
                leaf_ids.push(first_leaf(field).id);
                let stored_leaf = first_leaf(holder.field).id;
                if !stored_leaf_ids.contains(&stored_leaf) {
                    stored_leaf_ids.push(stored_leaf);
                }
            }
            return;
        };
        let logical_type = &stored_field.logical_type;
        let is_list = logical_type.is_list() || logical_type.is_large_list();
        let only_stored = |child: &&LanceField| field.child(&child.name).is_none();
        let mut stored_only = stored_field.children.iter().filter(only_stored);
        let nullable = stored_field.nullable || holder.is_some_and(|holder| holder.nullable);
        let holder = Holder {
            field: stored_field,
            in_list: is_list || holder.is_some_and(|holder| holder.in_list),
            nullable,
            needs_value: holder.is_some_and(|holder| holder.needs_value)
                || nullable && stored_only.any(|child| !child.nullable),
        };
        for child in &field.children {
            visit(child, stored, Some(holder), stored_leaf_ids, leaf_ids);
        }
    }

    let mut stored_leaf_ids = Vec::new();
    let mut leaf_ids = Vec::new();
    let mut columns = Vec::new();
    for field in &write_schema.fields {
        let before = leaf_ids.len();
        visit(field, stored, None, &mut stored_leaf_ids, &mut leaf_ids);
        if leaf_ids.len() > before {
            columns.push(format!("column `{}`", field.name));
        }
    }
    (stored_leaf_ids, leaf_ids, columns)
}

fn validate_output_layout(
    output: &ArrowSchema,
    write_schema: &Schema,
    write_version: ConcreteFileVersion,
) -> Result<()> {
    let expected = &write_schema.fields;
    let actual = output.fields();
    if actual.len() == expected.len() {
        let matches = |actual: &ArrowField, expected: &LanceField| {
            actual.name() == &expected.name && struct_children_match(actual, expected)
        };
        if actual
            .iter()
            .zip(expected)
            .all(|(actual, expected)| matches(actual, expected))
        {
            return Ok(());
        }

        // The V2 encoders select top-level columns by name. Blob preprocessing
        // binds columns by position, including legacy blobs promoted on write.
        if write_version != ConcreteFileVersion::V1
            && !(writes_blob_v2(write_version)
                && write_schema.fields_pre_order().any(LanceField::is_blob))
        {
            let by_name: HashMap<_, _> = actual.iter().map(|field| (field.name(), field)).collect();
            if by_name.len() == expected.len()
                && expected.iter().all(|field| {
                    by_name
                        .get(&field.name)
                        .is_some_and(|actual| struct_children_match(actual, field))
                })
            {
                return Ok(());
            }
        }
    }

    Err(Error::invalid_input(format!(
        "Fragment Updater: output batch schema does not match write schema: \
         expected {:?}, got {:?}",
        ArrowSchema::from(write_schema).fields(),
        actual
    )))
}

// Struct encoders bind children by position. Physical types and Blob layouts
// are validated by the adapters and file writer after conversion.
fn struct_children_match(actual: &ArrowField, expected: &LanceField) -> bool {
    if expected.is_blob_v2() {
        return true;
    }
    match (actual.data_type(), expected.children.as_slice()) {
        (DataType::Struct(children), expected_children) if expected.logical_type.is_struct() => {
            children.len() == expected_children.len()
                && children
                    .iter()
                    .zip(expected_children)
                    .all(|(actual, expected)| {
                        actual.name() == &expected.name && struct_children_match(actual, expected)
                    })
        }
        (
            DataType::List(item) | DataType::LargeList(item) | DataType::FixedSizeList(item, _),
            [expected_item],
        ) => struct_children_match(item, expected_item),
        (DataType::Map(entries, _), [expected_entries]) => {
            if let DataType::Struct(children) = entries.data_type() {
                children.len() == expected_entries.children.len()
                    && children
                        .iter()
                        .zip(&expected_entries.children)
                        .all(|(actual, expected)| struct_children_match(actual, expected))
            } else {
                false
            }
        }
        _ => true,
    }
}

/// Restores deleted rows.
///
/// All data files in a fragment must have the same # of rows (including deleted rows)
/// When we run the update process the next/update methods don't actually calculate on
/// deleted rows.  This means the updated batches will have fewer rows than the original
/// data files.  This struct restores the deleted rows, inserting arbitrary values into the
/// batches where the deleted rows should be.
///
/// To do this we scan through the deletion vector in sorted order, merging deleted rows
/// in as appropriate.
///
/// Any method returning an error leaves the restorer mid-batch: the deletion vector
/// has been walked past rows that never made it into an output batch. Drop it and
/// start over rather than calling it again.
struct DeletionRestorer {
    current_row_id: u32,

    /// Number of rows in each batch, only used in legacy files for validation
    legacy_batch_size: Option<u32>,

    /// Maximum number of rows materialized in one output batch.
    max_output_rows: NonZeroU32,

    deletion_vector_iter: Option<Box<dyn Iterator<Item = u32> + Send>>,

    stashed_deleted: VecDeque<u32>,

    /// Blank rows owed to batches that had no live row to copy a placeholder from
    ///
    /// See [`Self::restore`] for why they are deferred instead of materialized.
    /// Only ever non-zero for non-legacy files, which are the only ones that defer.
    pending_blank_rows: u32,

    /// The file version blanks will be written in, which decides whether a column
    /// can take a null blank. See [`blank_plans`].
    storage_version: ConcreteFileVersion,
}

impl DeletionRestorer {
    fn new(
        deletion_vector: DeletionVector,
        legacy_batch_size: Option<u32>,
        max_output_rows: NonZeroU32,
        storage_version: ConcreteFileVersion,
    ) -> Self {
        let deletion_vector_iter =
            (!deletion_vector.is_empty()).then(|| deletion_vector.into_sorted_iter());
        Self {
            current_row_id: 0,
            legacy_batch_size,
            max_output_rows,
            deletion_vector_iter,
            stashed_deleted: VecDeque::new(),
            pending_blank_rows: 0,
            storage_version,
        }
    }

    fn is_exhausted(&self) -> bool {
        self.deletion_vector_iter.is_none()
            && self.stashed_deleted.is_empty()
            && self.pending_blank_rows == 0
    }

    fn has_pending_blanks(&self) -> bool {
        self.pending_blank_rows != 0
    }

    fn take_all_pending_blanks(&mut self) -> u32 {
        let count = self.pending_blank_rows;
        self.pending_blank_rows = 0;
        count
    }

    fn advance_current_row_id(&mut self, rows: u32) -> Result<()> {
        self.current_row_id = self
            .current_row_id
            .checked_add(rows)
            .ok_or_else(|| Error::internal("Fragment Updater: restored row id overflow"))?;
        Ok(())
    }

    fn next_deleted_id(&mut self) -> Option<u32> {
        if let Some(id) = self.stashed_deleted.pop_front() {
            return Some(id);
        }
        let iter = self.deletion_vector_iter.as_mut()?;
        match iter.next() {
            Some(id) => Some(id),
            None => {
                self.deletion_vector_iter = None;
                None
            }
        }
    }

    fn peek_deleted_id(&mut self) -> Option<u32> {
        if let Some(&id) = self.stashed_deleted.front() {
            return Some(id);
        }
        let id = self.next_deleted_id()?;
        self.stashed_deleted.push_front(id);
        Some(id)
    }

    fn peek_deleted_count_for_live_rows(&mut self, mut num_rows: u32) -> Result<u32> {
        let first_row_id = self.current_row_id;
        let max_output_rows = self.max_output_rows.get();
        let mut last_row_id = first_row_id.checked_add(num_rows).ok_or_else(|| {
            Error::internal(format!(
                "Fragment Updater: row range overflow for first row {first_row_id} and {num_rows} live rows"
            ))
        })?;
        let mut count = 0u32;
        let mut cursor = 0usize;
        loop {
            let next_id = if cursor < self.stashed_deleted.len() {
                Some(self.stashed_deleted[cursor])
            } else if let Some(iter) = self.deletion_vector_iter.as_mut() {
                if let Some(id) = iter.next() {
                    self.stashed_deleted.push_back(id);
                    Some(id)
                } else {
                    self.deletion_vector_iter = None;
                    None
                }
            } else {
                None
            };
            let Some(next_deleted_id) = next_id else {
                return Ok(count);
            };
            if next_deleted_id > last_row_id
                || (next_deleted_id == last_row_id && num_rows >= max_output_rows)
            {
                return Ok(count);
            }
            count = count.checked_add(1).ok_or_else(|| {
                Error::internal("Fragment Updater: deleted row count overflow".to_string())
            })?;
            last_row_id = last_row_id.checked_add(1).ok_or_else(|| {
                Error::internal("Fragment Updater: deleted row range overflow".to_string())
            })?;
            num_rows = num_rows.checked_add(1).ok_or_else(|| {
                Error::internal("Fragment Updater: restored batch row count overflow".to_string())
            })?;
            cursor += 1;
        }
    }

    /// Consume up to `max_rows` contiguous deleted row IDs starting at `self.current_row_id`,
    /// advancing `self.current_row_id` by the consumed count.
    fn drain_contiguous_deleted_run(&mut self, max_rows: u32) -> Result<u32> {
        let mut drained = 0u32;
        while drained < max_rows {
            let Some(next_id) = self.peek_deleted_id() else {
                break;
            };
            if next_id != self.current_row_id {
                break;
            }
            let _ = self.next_deleted_id();
            self.advance_current_row_id(1)?;
            drained = drained.checked_add(1).ok_or_else(|| {
                Error::internal("Fragment Updater: deleted run count overflow".to_string())
            })?;
        }
        // Probe once more so an iterator exhausted right on the last drained row clears
        // `self.deletion_vector_iter` and makes `self.is_exhausted()` accurate immediately.
        let _ = self.peek_deleted_id();
        Ok(drained)
    }

    /// Collect strictly inter-live deleted offsets (`next_deleted_id < last_row_id`) for
    /// `num_live_rows` live rows starting at `self.current_row_id` (assuming `current_row_id`
    /// itself is live). Trailing deleted rows (`next_deleted_id == last_row_id`) are left
    /// unconsumed in the restorer.
    fn inter_live_deleted_offsets(&mut self, num_live_rows: u32) -> Result<Vec<u32>> {
        let mut deleted = Vec::new();
        let first_row_id = self.current_row_id;
        let mut last_row_id = first_row_id.checked_add(num_live_rows).ok_or_else(|| {
            Error::internal(format!(
                "Fragment Updater: row range overflow for first row {first_row_id} and {num_live_rows} live rows"
            ))
        })?;
        loop {
            let Some(next_deleted_id) = self.peek_deleted_id() else {
                return Ok(deleted);
            };
            if next_deleted_id >= last_row_id {
                return Ok(deleted);
            }
            let _ = self.next_deleted_id();
            deleted.push(next_deleted_id.checked_sub(first_row_id).ok_or_else(|| {
                Error::internal(format!(
                    "Fragment Updater: deletion row id {next_deleted_id} is before the current row {first_row_id}"
                ))
            })?);
            last_row_id = last_row_id.checked_add(1).ok_or_else(|| {
                Error::internal("Fragment Updater: deleted row range overflow".to_string())
            })?;
        }
    }

    /// Whether blanks owed by a batch with no live row can be deferred to a later one.
    ///
    /// Legacy files cannot: their output batches have to reproduce the original row
    /// group size, which moving rows between batches would break.
    fn can_defer(&self) -> bool {
        self.legacy_batch_size.is_none()
    }

    /// Given a batch of `num_rows`, walk through the deletion vector, and figure out where blanks
    /// should be inserted.
    ///
    /// For example, if self.current_row_id is 10 and the deletion vector is [11, 12, 19, 25] and
    /// num_rows is 7 then this function will at least return [1, 2] and the batch will at least
    /// span row ids 10..18.
    ///
    /// Then, in the example we need to choose whether the returned batch should include
    /// row 19 (and have 10 rows) or not (and have 9 rows).  This is only a concern in v1 files
    /// where we want to match the original row group size (which is the batch size).  If the
    /// batch size is 9 then we do not include 19 and return as above.
    ///
    /// If the maximum output size is 10 then we include 19 and return [1, 2, 9].
    ///
    /// In v2 files we stop at the configured output batch size. Any remaining deleted rows
    /// are handled by later input batches or emitted as bounded blank-only batches.
    fn deleted_batch_offsets_in_range(
        &mut self,
        num_rows: u32,
        max_output_rows: u32,
    ) -> Result<Vec<u32>> {
        let mut num_rows = num_rows;
        let mut deleted = Vec::new();
        let first_row_id = self.current_row_id;
        debug_assert!(num_rows <= max_output_rows);
        // The last row id (exclusive) in the batch
        let mut last_row_id = first_row_id.checked_add(num_rows).ok_or_else(|| {
            Error::internal(format!(
                "Fragment Updater: row range overflow for first row {first_row_id} and {num_rows} live rows"
            ))
        })?;
        // If there are zero deleted rows then the range covered will be first_row_id..last_row_id
        if self.deletion_vector_iter.is_none() && self.stashed_deleted.is_empty() {
            return Ok(deleted);
        }

        // Now we need to walk through our deletion vector and figure out where to insert blanks
        let mut next_deleted_id = self.next_deleted_id();
        loop {
            if let Some(next_deleted_id) = next_deleted_id {
                if next_deleted_id > last_row_id
                    || (next_deleted_id == last_row_id && num_rows >= max_output_rows)
                {
                    // Either the next deleted id is out of range or it is the next row but
                    // we are full.  Either way, stash it and return
                    self.stashed_deleted.push_front(next_deleted_id);
                    return Ok(deleted);
                }
                // We only fold an in-range deleted row here, and the reader chunks by
                // physical range so a batch's live rows plus its in-range deleted rows
                // never exceed `max_output_rows`. Assert that real invariant: folding a row
                // once `num_rows` already hit the cap would push this output batch past the
                // bound (a contiguous run stops on the `>=` branch above once it does), so a
                // future change to how the reader batches must not silently reach here.
                debug_assert!(
                    num_rows < max_output_rows,
                    "Fragment Updater: restored batch would exceed max_output_rows ({num_rows} >= {max_output_rows})"
                );
                // Otherwise, the deleted row is in range, and we have space in our batch
                // and so we include it
                deleted.push(next_deleted_id.checked_sub(first_row_id).ok_or_else(|| {
                    Error::internal(format!(
                        "Fragment Updater: deletion row id {next_deleted_id} is before the current row {first_row_id}"
                    ))
                })?);
                last_row_id = last_row_id.checked_add(1).ok_or_else(|| {
                    Error::internal("Fragment Updater: deleted row range overflow")
                })?;
                num_rows = num_rows.checked_add(1).ok_or_else(|| {
                    Error::internal("Fragment Updater: restored batch row count overflow")
                })?;
            } else {
                // Deleted row ids iterator is exhausted
                debug_assert!(self.stashed_deleted.is_empty());
                return Ok(deleted);
            }
            next_deleted_id = self.next_deleted_id();
        }
    }

    /// Restore the deleted rows for one batch of live rows.
    ///
    /// A blank is the cheapest value its column can hold (see [`add_blanks`]), and
    /// for a column that has no such value it is a copy of the batch's first live
    /// row, so a batch with no live rows may have nothing to copy from. That happens
    /// when a deleted run starts at physical row 0: there is no preceding batch for
    /// [`Self::deleted_batch_offsets_in_range`] to append the run to, so the run
    /// arrives as an empty batch carrying every one of its offsets.
    ///
    /// Rather than invent placeholder values for an arbitrary schema, we remember
    /// how many blanks we owe. [`Self::take_pending_blanks_with_plans`] later
    /// materializes them in bounded batches using a live row as the source for
    /// fixed-width values.
    #[cfg(test)]
    fn restore(
        &mut self,
        batch: RecordBatch,
        write_schema: Option<&Schema>,
    ) -> Result<Option<RecordBatch>> {
        let max_rows = self.max_output_rows.get();
        self.restore_with_max_rows(batch, write_schema, max_rows)
    }

    fn restore_with_max_rows(
        &mut self,
        batch: RecordBatch,
        write_schema: Option<&Schema>,
        max_output_rows: u32,
    ) -> Result<Option<RecordBatch>> {
        // Holds by construction today — deferring is the only thing that sets
        // pending_blank_rows and it is gated on non-legacy — so this documents the
        // invariant the legacy row-count check below depends on rather than guarding
        // against a state we can reach.
        debug_assert!(self.pending_blank_rows == 0 || self.can_defer());

        // Because of deleted rows, the number of row ids in the batch might not
        // match the length.
        let num_live_rows = u32::try_from(batch.num_rows()).map_err(|_| {
            Error::internal(format!(
                "Fragment Updater: input batch has {} rows, exceeding the u32 row-address limit",
                batch.num_rows()
            ))
        })?;
        let deleted_batch_offsets =
            self.deleted_batch_offsets_in_range(num_live_rows, max_output_rows)?;

        // Legacy files must reproduce the original row group size, which deferring
        // would break, so they keep reporting the pre-existing error instead.
        if batch.num_rows() == 0 && self.can_defer() {
            let deferred = u32::try_from(deleted_batch_offsets.len()).map_err(|_| {
                Error::internal(format!(
                    "Fragment Updater: {} deferred blanks exceed the u32 row-address limit",
                    deleted_batch_offsets.len()
                ))
            })?;
            self.pending_blank_rows =
                self.pending_blank_rows
                    .checked_add(deferred)
                    .ok_or_else(|| {
                        Error::internal("Fragment Updater: pending blank row count overflow")
                    })?;
            self.current_row_id = self
                .current_row_id
                .checked_add(deferred)
                .ok_or_else(|| Error::internal("Fragment Updater: restored row id overflow"))?;
            return Ok(None);
        }

        let batch = add_blanks(
            batch,
            &deleted_batch_offsets,
            self.storage_version,
            write_schema,
        )?;

        if let Some(batch_size) = self.legacy_batch_size {
            // validation just in case, when the input has a fixed batch size then the
            // output should have the same fixed batch size (except the last batch)
            let is_last = self.is_exhausted();
            if batch.num_rows() != batch_size as usize && !is_last {
                return Err(Error::internal(format!(
                    "Fragment Updater: batch size mismatch: {} != {}",
                    batch.num_rows(),
                    batch_size
                )));
            }
        }

        let restored_rows = u32::try_from(batch.num_rows()).map_err(|_| {
            Error::internal(format!(
                "Fragment Updater: restored batch has {} rows, exceeding the u32 row-address limit",
                batch.num_rows()
            ))
        })?;
        self.current_row_id = self
            .current_row_id
            .checked_add(restored_rows)
            .ok_or_else(|| Error::internal("Fragment Updater: restored row id overflow"))?;
        Ok(Some(batch))
    }

    /// Materialize one bounded chunk of blanks deferred by empty input batches.
    ///
    /// `source` supplies values for layouts that have no cheaper synthetic blank.
    /// `plans` must have been produced by [`blank_plans`] for `source`.
    fn take_pending_blanks_with_plans(
        &mut self,
        source: &RecordBatch,
        plans: &[BlankPlan],
    ) -> Result<Option<RecordBatch>> {
        if self.pending_blank_rows == 0 {
            return Ok(None);
        }
        debug_assert_eq!(source.num_rows(), 1);

        let chunk_size = self.pending_blank_rows.min(self.max_output_rows.get());
        let batch_offsets = (0..chunk_size).collect::<Vec<_>>();
        let with_source = add_blanks_with_plans(source.clone(), &batch_offsets, plans)?;
        // Offsets `0..n` put the blanks first and append the whole source, so exactly
        // one row -- the source itself -- has to come back off the end. Check the
        // coupling rather than only documenting it in `add_blanks`.
        debug_assert_eq!(with_source.num_rows(), chunk_size as usize + 1);
        self.pending_blank_rows -= chunk_size;
        Ok(Some(with_source.slice(0, chunk_size as usize)))
    }
}

impl FileFragment {
    /// Reads the fragment with `read_config`, of which callers set only
    /// `scan_scheduler`, `base_schedulers`, `reader_priority` and
    /// `file_reader_options`: the row id and row address flags follow `columns`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub async fn updater_with_version<T: AsRef<str>>(
        &self,
        columns: Option<&[T]>,
        schemas: Option<(Schema, Schema)>,
        batch_size: Option<u32>,
        blob_handling: Option<BlobHandling>,
        write_version: ConcreteFileVersion,
        default_batch_size: impl FnOnce() -> usize,
        read_config: FragReadConfig,
    ) -> Result<Updater> {
        self.updater_with_version_and_budget(
            columns,
            schemas,
            batch_size,
            blob_handling,
            write_version,
            default_batch_size,
            read_config,
            None,
            None,
        )
        .await
    }

    /// Like [`Self::updater_with_version`], also enforcing an optional pre-decode
    /// decoded-byte budget on legacy V1 row groups (reading only 16 bytes of offsets
    /// per variable-width column, zero payload I/O) and/or an explicit V2.0 codec
    /// memory-pool budget independent of `batch_size_bytes`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub async fn updater_with_version_and_budget<T: AsRef<str>>(
        &self,
        columns: Option<&[T]>,
        schemas: Option<(Schema, Schema)>,
        batch_size: Option<u32>,
        blob_handling: Option<BlobHandling>,
        write_version: ConcreteFileVersion,
        default_batch_size: impl FnOnce() -> usize,
        read_config: FragReadConfig,
        v1_pool_budget: Option<u64>,
        v20_codec_pool_budget: Option<u64>,
    ) -> Result<Updater> {
        let mut schema = self.schema().clone();

        let mut with_row_addr = false;
        let mut with_row_id = false;
        if let Some(columns) = columns {
            let mut projection = Vec::new();
            for column in columns {
                if column.as_ref() == ROW_ADDR {
                    with_row_addr = true;
                } else if column.as_ref() == ROW_ID {
                    with_row_id = true;
                } else {
                    projection.push(column.as_ref());
                }
            }
            schema = schema.project(&projection)?;
        }

        if let Some(blob_handling) = blob_handling {
            schema.fields = schema
                .fields
                .into_iter()
                .map(|field| blob_handling.unload_if_needed(field))
                .collect();
        }

        // If there is no projection, we at least need to read the row addresses
        with_row_addr |= !with_row_id && schema.fields.is_empty();

        let reader = self.open_with_v20_codec_pool_budget(
            &schema,
            read_config
                .with_row_address(with_row_addr)
                .with_row_id(with_row_id),
            v20_codec_pool_budget,
        );
        let deletion_vector = self.get_deletion_vector();
        let (reader, deletion_vector) = join!(reader, deletion_vector);
        let reader = reader?;
        let deletion_vector = deletion_vector?.unwrap_or_default().as_ref().clone();

        Updater::try_new(
            self.clone(),
            reader,
            &schema,
            deletion_vector,
            schemas,
            batch_size,
            write_version,
            default_batch_size,
            v1_pool_budget,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::{collections::HashMap, num::NonZeroU32, sync::Arc};

    use arrow_array::{
        Array, ArrayRef, BinaryArray, BinaryViewArray, DictionaryArray, FixedSizeListArray,
        GenericListArray, Int32Array, LargeBinaryArray, LargeStringArray, MapArray,
        OffsetSizeTrait, RecordBatch, RecordBatchIterator, StringArray, StringViewArray,
        StructArray, UInt64Array, record_batch,
    };
    use arrow_array::{cast::AsArray, types::Int32Type};
    use arrow_buffer::{NullBuffer, OffsetBuffer};
    use arrow_schema::{DataType, Field, Fields, Schema};
    use futures::TryStreamExt;
    use lance_arrow::json::{
        ARROW_JSON_EXT_NAME, JSON_EXT_NAME, convert_json_columns, encode_json, try_decode_json,
    };
    use lance_arrow::{ARROW_EXT_NAME_KEY, BLOB_V2_EXT_NAME};
    use lance_core::datatypes::Schema as LanceSchema;
    use lance_datagen::RowCount;
    use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
    use lance_io::storage::{BackendWrapper, StorageBackend};
    use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy, TestBackendWrapper};
    use lance_table::transaction::{Operation, Transaction};
    use rstest::rstest;

    use crate::{CommitBuilder, FragReadConfig, InsertBuilder, Table, WriteParams};

    use super::{
        BlankPlan, DeletionRestorer, Error, Fragment, Updater, add_blanks, blank_plans,
        compact_blank_source, new_children,
    };

    /// For tests that do not care which version they run against: the blank a
    /// nullable column gets is the same for every version that can store nulls.
    const ANY_VERSION: ConcreteFileVersion = ConcreteFileVersion::V2_1;

    fn batch_of(field: Field, array: ArrayRef) -> RecordBatch {
        RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![array]).unwrap()
    }

    fn nonzero(rows: u32) -> NonZeroU32 {
        NonZeroU32::new(rows).unwrap()
    }

    /// Materialize every blank the restorer still owes, planning them from `source`.
    ///
    /// Production code plans once per input batch and drains the debt in chunks; tests
    /// only ever have one chunk in flight, so this keeps them to a single call.
    fn take_pending_blanks(
        restorer: &mut DeletionRestorer,
        source: &RecordBatch,
        write_schema: Option<&LanceSchema>,
    ) -> Option<RecordBatch> {
        let plans = blank_plans(source, restorer.storage_version, write_schema).unwrap();
        restorer
            .take_pending_blanks_with_plans(source, &plans)
            .unwrap()
    }

    /// A field carrying the `arrow.json` extension metadata PyArrow's `pa.json_()` emits.
    fn arrow_json_field(name: &str, data_type: DataType, nullable: bool) -> Field {
        Field::new(name, data_type, nullable).with_metadata(HashMap::from([(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        )]))
    }

    /// A field carrying Lance's internal `lance.json` (JSONB) extension metadata.
    fn lance_json_field(name: &str, nullable: bool) -> Field {
        Field::new(name, DataType::LargeBinary, nullable).with_metadata(HashMap::from([(
            ARROW_EXT_NAME_KEY.to_string(),
            JSON_EXT_NAME.to_string(),
        )]))
    }

    /// Row 20 is the case the two variants disagree on: a legacy file has to stop at
    /// its row group size and leave 20 for the next batch, while a v2 file has room
    /// for it in this one.
    #[rstest]
    #[case::legacy(Some(10), 10)]
    #[case::v2(None, 1024)]
    fn test_restore_deletes(#[case] legacy_batch_size: Option<u32>, #[case] max_output_rows: u32) {
        let mut restorer = super::DeletionRestorer::new(
            vec![11, 12, 19, 20, 25].into_iter().collect(),
            legacy_batch_size,
            nonzero(max_output_rows),
            ANY_VERSION,
        );

        let batch = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(10))
            .unwrap();
        // First batch is rows ids 0..9 so nothing is restored
        let restored = restorer.restore(batch.clone(), None).unwrap().unwrap();
        assert_eq!(restored, batch);

        let batch = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(7))
            .unwrap();
        // Next batch is rows ids 10..16 so we need to restore 11, 12
        // 19, and maybe 20 (depends on batch size)
        let restored = restorer.restore(batch, None).unwrap().unwrap();
        let values = restored.column(0).as_primitive::<Int32Type>();
        assert_eq!(values.value(0), 0);
        assert_eq!(values.value(1), 0);
        assert_eq!(values.value(2), 0);
        assert_eq!(values.value(3), 1);
        assert_eq!(values.value(4), 2);
        assert_eq!(values.value(5), 3);
        assert_eq!(values.value(6), 4);
        assert_eq!(values.value(7), 5);
        assert_eq!(values.value(8), 6);
        assert_eq!(values.value(9), 0);
        if legacy_batch_size.is_some() {
            assert_eq!(values.len(), 10);
        } else {
            assert_eq!(values.value(10), 0);
            assert_eq!(values.len(), 11);
        }
    }

    /// Rows 0..10 are deleted, so the first read batch has no live rows. A legacy file
    /// cannot defer the blanks and reports the error instead;
    /// [`test_restore_deletes_leading_empty_batch`] covers the v2 side. Row 15 is here
    /// only to keep the deletion vector identical between the two tests — legacy fails
    /// on the first batch, so 15 is never reached.
    #[test]
    fn test_restore_deletes_leading_empty_batch_legacy() {
        let mut restorer = super::DeletionRestorer::new(
            (0..10).chain([15]).collect(),
            Some(10),
            nonzero(10),
            ANY_VERSION,
        );

        let empty = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(0))
            .unwrap();

        // Assert the source, not just is_err: the batch-size check further down
        // returns Internal, and the two are different failures.
        let err = restorer.restore(empty, None).unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err:?}");
    }

    /// The v2 side of the same deletion vector: blanks owed by a batch with no live
    /// row are deferred to a later batch that has one to copy.
    #[test]
    fn test_restore_deletes_leading_empty_batch() {
        let mut restorer = super::DeletionRestorer::new(
            (0..10).chain([15]).collect(),
            None,
            nonzero(10),
            ANY_VERSION,
        );

        let empty = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(0))
            .unwrap();

        // Nothing is written for the fully deleted batch itself.
        assert!(restorer.restore(empty.clone(), None).unwrap().is_none());
        assert!(!restorer.is_exhausted());

        // A second empty batch must carry the debt through untouched: row 15 is
        // out of its range, so it defers nothing of its own.
        let restored = restorer.restore(empty, None).unwrap();
        assert!(restored.is_none());
        assert!(!restorer.is_exhausted());

        // The next batch supplies a source for the 10 deferred blanks, while row 15
        // contributes one new blank after its five live rows. That last one pins the
        // offset calculation after the deferred rows were already counted.
        let batch = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(5))
            .unwrap();
        let blank_source = batch.slice(0, 1);
        let restored = restorer.restore(batch, None).unwrap().unwrap();

        let pending = take_pending_blanks(&mut restorer, &blank_source, None).unwrap();
        assert_eq!(pending.num_rows(), 10);
        let pending_values = pending.column(0).as_primitive::<Int32Type>();
        for value in pending_values.values() {
            assert_eq!(*value, 0);
        }

        assert_eq!(restored.num_rows(), 6);
        let values = restored.column(0).as_primitive::<Int32Type>();
        for i in 0..5 {
            assert_eq!(values.value(i), i as i32);
        }
        assert_eq!(values.value(5), 0);
        assert!(restorer.is_exhausted());
    }

    /// The debt itself has to keep the restorer from reporting exhaustion, not just
    /// the deletion vector. With no row past the deleted run the iterator empties on
    /// the first call, so only `pending_blank_rows` can hold `is_exhausted` back —
    /// and it must, or `Updater::next` would accept a data file short by ten rows.
    #[test]
    fn test_restore_deletes_owes_blanks_after_vector_drains() {
        let mut restorer =
            super::DeletionRestorer::new((0..10).collect(), None, nonzero(10), ANY_VERSION);

        let empty = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(0))
            .unwrap();

        assert!(restorer.restore(empty, None).unwrap().is_none());
        assert!(!restorer.is_exhausted());

        let batch = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(5))
            .unwrap();
        let blank_source = batch.slice(0, 1);
        assert_eq!(
            restorer.restore(batch, None).unwrap().unwrap().num_rows(),
            5
        );
        assert_eq!(
            take_pending_blanks(&mut restorer, &blank_source, None)
                .unwrap()
                .num_rows(),
            10
        );
        assert!(restorer.is_exhausted());
    }

    #[test]
    fn test_restore_deletes_chunks_pending_blanks() {
        let mut restorer =
            super::DeletionRestorer::new((0..12).collect(), None, nonzero(4), ANY_VERSION);
        let empty = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(0))
            .unwrap();

        for _ in 0..3 {
            assert!(restorer.restore(empty.clone(), None).unwrap().is_none());
        }
        assert!(!restorer.is_exhausted());

        let source = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(1))
            .unwrap();
        for _ in 0..3 {
            let blanks = take_pending_blanks(&mut restorer, &source, None).unwrap();
            assert_eq!(blanks.num_rows(), 4);
        }
        assert!(take_pending_blanks(&mut restorer, &source, None).is_none());
        assert!(restorer.is_exhausted());
    }

    #[test]
    fn test_restore_deletes_caps_trailing_run() {
        let mut restorer =
            super::DeletionRestorer::new((5..25).collect(), None, nonzero(10), ANY_VERSION);
        let batch = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(5))
            .unwrap();
        let source = batch.slice(0, 1);

        let restored = restorer.restore(batch, None).unwrap().unwrap();
        assert_eq!(restored.num_rows(), 10);

        let empty = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(0))
            .unwrap();
        assert!(restorer.restore(empty.clone(), None).unwrap().is_none());
        assert_eq!(
            take_pending_blanks(&mut restorer, &source, None)
                .unwrap()
                .num_rows(),
            10
        );
        assert!(restorer.restore(empty, None).unwrap().is_none());
        assert_eq!(
            take_pending_blanks(&mut restorer, &source, None)
                .unwrap()
                .num_rows(),
            5
        );
        assert!(restorer.is_exhausted());
    }

    /// A deletion vector naming the row one past the fragment's last row is consumed as
    /// if it were real, so the restorer reports exhaustion having counted one row more
    /// than the fragment has. [`Updater::finish`] compares its count against
    /// `physical_rows` precisely because `is_exhausted` cannot see this.
    #[test]
    fn test_restore_deletes_overshoots_when_deletion_vector_runs_one_past_the_end() {
        let mut restorer = super::DeletionRestorer::new(
            [25].into_iter().collect(),
            None,
            nonzero(10),
            ANY_VERSION,
        );

        let mut written = 0;
        for rows in [10u64, 10, 5] {
            let batch = lance_datagen::gen_batch()
                .col("x", lance_datagen::array::step::<Int32Type>())
                .into_batch_rows(RowCount::from(rows))
                .unwrap();
            written += restorer.restore(batch, None).unwrap().unwrap().num_rows();
        }

        // 25 physical rows went in and 26 came out: row id 25 became a blank of its own.
        assert_eq!(written, 26);
        assert_eq!(restorer.current_row_id, 26);
        assert!(
            restorer.is_exhausted(),
            "the miscount is invisible to is_exhausted, which is why finish() counts rows"
        );
    }

    /// A deletion vector naming a row the fragment does not have leaves the restorer
    /// unexhausted with no blanks owed: the id stays stashed, so the iterator is never
    /// drained. `Updater::next` relies on this to refuse rather than write a data file
    /// missing that row, and the error must not claim a blank count for it.
    #[test]
    fn test_restore_deletes_not_exhausted_when_deletion_vector_overruns() {
        let mut restorer = super::DeletionRestorer::new(
            [100].into_iter().collect(),
            None,
            nonzero(1024),
            ANY_VERSION,
        );

        let batch = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(5))
            .unwrap();

        // Row 100 is past this batch, so it is stashed rather than consumed and
        // nothing is restored. No blanks are owed either — which is why the error in
        // `Updater::next` cannot name a count.
        assert_eq!(
            restorer.restore(batch, None).unwrap().unwrap().num_rows(),
            5
        );
        assert!(!restorer.is_exhausted());
    }

    /// Deferred blanks are counted into `current_row_id` when they are deferred, so
    /// consuming them must not count them again. A later deleted row is what makes
    /// the double count observable: it lands at the wrong offset once the restorer
    /// thinks the fragment is further along than it is.
    #[test]
    fn test_restore_deletes_does_not_double_count_deferred_blanks() {
        let mut restorer = super::DeletionRestorer::new(
            (0..10).chain([22]).collect(),
            None,
            nonzero(10),
            ANY_VERSION,
        );

        let empty = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(0))
            .unwrap();
        assert!(restorer.restore(empty, None).unwrap().is_none());

        // Rows 10..20 are live, so this batch pays off the ten blanks and nothing
        // else: row 22 is past its range and stays stashed.
        let batch = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(10))
            .unwrap();
        let blank_source = batch.slice(0, 1);
        assert_eq!(
            restorer.restore(batch, None).unwrap().unwrap().num_rows(),
            10
        );
        assert_eq!(
            take_pending_blanks(&mut restorer, &blank_source, None)
                .unwrap()
                .num_rows(),
            10
        );
        assert!(!restorer.is_exhausted());

        // Row 22 falls inside this batch's range, but only if current_row_id sits at
        // 20. Counting the deferred blanks twice would have pushed it to 30, putting
        // row 22 behind the batch and dropping its blank.
        let batch = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(5))
            .unwrap();
        let restored = restorer.restore(batch, None).unwrap().unwrap();

        // Physical rows 20..25 arrive with row 22 deleted, so the blank lands third.
        assert_eq!(restored.num_rows(), 6);
        let values = restored.column(0).as_primitive::<Int32Type>();
        assert_eq!(values.value(0), 0);
        assert_eq!(values.value(1), 1);
        assert_eq!(values.value(2), 0);
        for i in 2..5 {
            assert_eq!(values.value(1 + i), i as i32);
        }
        assert!(restorer.is_exhausted());
    }

    #[test]
    fn test_add_blanks() {
        let batch = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(10))
            .unwrap();

        let with_blanks = add_blanks(batch.clone(), &[5, 7], ANY_VERSION, None).unwrap();

        assert_eq!(with_blanks.num_rows(), 12);
        let values = with_blanks.column(0).as_primitive::<Int32Type>();
        for i in 0..5 {
            assert_eq!(values.value(i), i as i32);
        }
        assert_eq!(values.value(5), 0);
        assert_eq!(values.value(6), 5);
        assert_eq!(values.value(7), 0);
        for i in 8..12 {
            assert_eq!(values.value(i), (i - 2) as i32);
        }

        let with_blanks = add_blanks(batch, &[0, 11], ANY_VERSION, None).unwrap();
        let values = with_blanks.column(0).as_primitive::<Int32Type>();
        assert_eq!(values.value(0), 0);
        for i in 1..11 {
            assert_eq!(values.value(i), (i - 1) as i32);
        }
        assert_eq!(values.value(11), 0);
    }

    /// The ways a caller can hand `add_blanks` offsets it cannot satisfy. The
    /// message keyword matters as much as the variant: most of these return
    /// `Internal`, so matching only the variant would let one check stand in for
    /// the other.
    #[rstest]
    #[case::empty_batch(0, &[0, 1, 2], "missing too many rows in merge")]
    #[case::non_increasing(5, &[3, 1], "strictly increasing")]
    #[case::equal_offsets(5, &[1, 1], "strictly increasing")]
    #[case::past_end(5, &[100], "more live rows before it, but")]
    // Rejected at the second offset with only three live rows left, so this is the
    // only case that exercises the `- batch_pos` term: without it the remaining
    // count reads as five and this offset slips through.
    #[case::past_end_after_live_rows(5, &[2, 7], "more live rows before it, but")]
    fn test_add_blanks_rejects_invalid_offsets(
        #[case] num_rows: u64,
        #[case] batch_offsets: &[u32],
        #[case] expected_message: &str,
    ) {
        let batch = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(num_rows))
            .unwrap();

        let err = add_blanks(batch, batch_offsets, ANY_VERSION, None).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains(expected_message),
            "expected {expected_message:?} in {message:?}"
        );
    }

    /// An offset equal to the batch length is the trailing-deletion shape: every
    /// live row comes first, then the blanks. It has to be accepted, which is what
    /// pins the bounds check to `>` rather than `>=`.
    #[test]
    fn test_add_blanks_at_end_of_batch() {
        let batch = lance_datagen::gen_batch()
            .col("x", lance_datagen::array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(5))
            .unwrap();

        let with_blanks = add_blanks(batch, &[5], ANY_VERSION, None).unwrap();

        assert_eq!(with_blanks.num_rows(), 6);
        let values = with_blanks.column(0).as_primitive::<Int32Type>();
        for i in 0..5 {
            assert_eq!(values.value(i), i as i32);
        }
        assert_eq!(values.value(5), 0);
    }

    /// The retained source must not pin the payload of the batch it came from. A
    /// variable-width column is never read out of it -- blanks use the filler -- so it
    /// is replaced outright rather than merely narrowed to row zero.
    #[test]
    fn test_compact_blank_source_releases_unused_payload() {
        let large_value = vec![7_u8; 8192];
        let batch = batch_of(
            Field::new("payload", DataType::Binary, false),
            Arc::new(BinaryArray::from(vec![&b"x"[..], large_value.as_slice()])),
        );

        let source = compact_blank_source(&batch.slice(0, 1), ANY_VERSION, None).unwrap();
        let payload = source.column(0).as_binary::<i32>();
        assert_eq!(payload.len(), 1);
        assert_eq!(payload.value(0), b"");
        assert_eq!(payload.value_data().len(), 0);
    }

    /// Fixed-width columns are the ones blanks actually copy from, so their row zero
    /// has to survive compaction. Dictionaries survive too, but only the values their
    /// one remaining key references.
    #[test]
    fn test_compact_blank_source_keeps_values_blanks_copy() {
        let dictionary = DictionaryArray::<Int32Type>::new(
            Int32Array::from(vec![1, 0]),
            Arc::new(StringArray::from(vec!["alpha", "beta"])),
        );
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("n", DataType::Int32, false),
                Field::new("d", dictionary.data_type().clone(), false),
            ])),
            vec![Arc::new(Int32Array::from(vec![7, 8])), Arc::new(dictionary)],
        )
        .unwrap();

        let source = compact_blank_source(&batch.slice(0, 1), ANY_VERSION, None).unwrap();
        assert_eq!(source.column(0).as_primitive::<Int32Type>().value(0), 7);
        let compacted = source.column(1).as_dictionary::<Int32Type>();
        assert_eq!(compacted.values().len(), 1);
        assert_eq!(compacted.values().as_string::<i32>().value(0), "beta");
    }

    #[test]
    fn test_dictionary_blanks_share_values() {
        let dictionary_values: ArrayRef = Arc::new(StringArray::from(vec!["alpha", "beta"]));
        let dictionary = DictionaryArray::<Int32Type>::new(
            Int32Array::from(vec![0, 1]),
            dictionary_values.clone(),
        );
        let batch = batch_of(
            Field::new("d", dictionary.data_type().clone(), false),
            Arc::new(dictionary),
        );

        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, None).unwrap();

        let values = with_blanks.column(0).as_dictionary::<Int32Type>();
        assert_eq!(values.keys().values(), &[0, 0, 1]);
        assert_eq!(values.values().len(), 2);
        assert!(Arc::ptr_eq(values.values(), &dictionary_values));
    }

    /// Both list widths go through one generic offset walk, so each instantiation needs
    /// its own coverage. `nullable` picks which blank the column gets: a null entry when
    /// it may hold one, an empty entry when it may not. Either way the child array is
    /// reused untouched -- that is the whole point of rebuilding only the offsets.
    fn assert_list_blanks_reuse_child_values<O: OffsetSizeTrait>(nullable: bool) {
        let values: ArrayRef = Arc::new(Int32Array::from(vec![10, 20, 30]));
        let child = Arc::new(Field::new("item", DataType::Int32, false));
        let lists = GenericListArray::<O>::try_new(
            child,
            OffsetBuffer::from_lengths([2, 1]),
            values.clone(),
            None,
        )
        .unwrap();
        let batch = batch_of(
            Field::new("l", lists.data_type().clone(), nullable),
            Arc::new(lists),
        );

        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, None).unwrap();

        let lists = with_blanks.column(0).as_list::<O>();
        // The blank is the zero-length entry between the two live ones.
        assert_eq!(lists.offsets().lengths().collect::<Vec<_>>(), vec![2, 0, 1]);
        assert!(Arc::ptr_eq(lists.values(), &values));
        if nullable {
            assert_eq!(lists.null_count(), 1);
            assert!(lists.is_null(1), "a nullable list blank must be null");
        } else {
            assert_eq!(
                lists.null_count(),
                0,
                "a non-nullable list blank must be empty, not null"
            );
        }
    }

    #[rstest]
    #[case::nullable(true)]
    #[case::non_nullable(false)]
    fn test_list_blanks_reuse_child_values(#[case] nullable: bool) {
        assert_list_blanks_reuse_child_values::<i32>(nullable);
    }

    #[rstest]
    #[case::nullable(true)]
    #[case::non_nullable(false)]
    fn test_large_list_blanks_reuse_child_values(#[case] nullable: bool) {
        assert_list_blanks_reuse_child_values::<i64>(nullable);
    }

    #[rstest]
    #[case::nullable(true)]
    #[case::non_nullable(false)]
    fn test_map_blanks_reuse_entries(#[case] nullable: bool) {
        let entry_fields = Fields::from(vec![
            Field::new("keys", DataType::Int32, false),
            Field::new("values", DataType::Int32, false),
        ]);
        let entries = StructArray::new(
            entry_fields.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(Int32Array::from(vec![10, 20, 30])),
            ],
            None,
        );
        let entries_field = Arc::new(Field::new("entries", DataType::Struct(entry_fields), false));
        let maps = MapArray::try_new(
            entries_field.clone(),
            OffsetBuffer::from_lengths([2, 1]),
            entries.clone(),
            None,
            false,
        )
        .unwrap();
        let batch = batch_of(
            Field::new("m", DataType::Map(entries_field, false), nullable),
            Arc::new(maps),
        );

        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, None).unwrap();

        let maps = with_blanks.column(0).as_map();
        assert_eq!(maps.value_offsets(), &[0, 2, 2, 3]);
        assert_eq!(maps.entries(), &entries);
        if nullable {
            assert_eq!(maps.null_count(), 1);
            assert!(maps.is_null(1), "a nullable map blank must be null");
        } else {
            assert_eq!(
                maps.null_count(),
                0,
                "a non-nullable map blank must be empty, not null"
            );
        }
    }

    /// A map whose *entries* field is declared nullable violates the Arrow spec, but
    /// Lance's `Field` validation lets it through, so a stored column can have this shape.
    /// The blank path rebuilds with `MapArray::try_new`, which rejects a nullable entries
    /// field, so the plan must fall back to `Take` (the pre-existing behavior) instead of
    /// newly failing with "MapArray entries cannot contain nulls" on a deleted fragment.
    #[test]
    fn test_nullable_map_entries_field_copies_row_zero() {
        let entry_fields = Fields::from(vec![
            Field::new("keys", DataType::Int32, false),
            Field::new("values", DataType::Int32, false),
        ]);
        let entries = StructArray::new(
            entry_fields.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(Int32Array::from(vec![10, 20, 30])),
            ],
            None,
        );
        // Deliberately nullable entries field. `MapArray::try_new` would reject it, so
        // build the array unchecked the way Lance's readers surface such a column.
        let entries_field = Arc::new(Field::new("entries", DataType::Struct(entry_fields), true));
        let map_type = DataType::Map(entries_field, false);
        let offsets = OffsetBuffer::<i32>::from_lengths([2, 1]);
        // SAFETY: offsets are monotonic and cover the entries; the only spec violation is
        // the nullable entries field, which is exactly the shape under test.
        let map_data = unsafe {
            arrow_data::ArrayData::builder(map_type.clone())
                .len(2)
                .add_buffer(offsets.into_inner().into_inner())
                .add_child_data(entries.to_data())
                .build_unchecked()
        };
        let maps = MapArray::from(map_data);
        let batch = batch_of(Field::new("m", map_type, true), Arc::new(maps));

        let plans = blank_plans(&batch, ANY_VERSION, None).unwrap();
        assert!(
            matches!(plans.as_slice(), [BlankPlan::Take]),
            "a nullable entries field must fall back to Take"
        );

        // Previously this errored with "MapArray entries cannot contain nulls". Take
        // copies row zero into the blank, so its span repeats row zero's.
        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, None).unwrap();
        let maps = with_blanks.column(0).as_map();
        assert_eq!(maps.len(), 3);
        assert_eq!(maps.value_offsets(), &[0, 2, 4, 5]);
    }

    /// A map whose entries *struct* carries a null (its entries field is non-nullable, so
    /// only `new_unchecked`/unvalidated `ArrayData` can build it) also can't be rebuilt by
    /// `MapArray::try_new`, which rejects `entries.null_count() != 0`. It must fall back to
    /// `Take`, the same as a nullable entries field.
    #[test]
    fn test_map_entries_struct_null_copies_row_zero() {
        let entry_fields = Fields::from(vec![
            Field::new("keys", DataType::Int32, false),
            Field::new("values", DataType::Int32, true),
        ]);
        // One entry row, but the entries struct itself is null there.
        let entries = StructArray::new(
            entry_fields.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(Int32Array::from(vec![10])),
            ],
            Some(NullBuffer::from(vec![false])),
        );
        assert_eq!(entries.null_count(), 1);
        // Entries field is non-nullable, so `MapArray::try_new` would reject the null; build
        // the map the way an unvalidated reader path would.
        let entries_field = Arc::new(Field::new("entries", DataType::Struct(entry_fields), false));
        let map_type = DataType::Map(entries_field, false);
        // SAFETY: offsets are monotonic and cover the entries; the only invariant broken is
        // the null inside the entries struct, which is exactly the shape under test.
        let map_data = unsafe {
            arrow_data::ArrayData::builder(map_type.clone())
                .len(1)
                .add_buffer(
                    OffsetBuffer::<i32>::from_lengths([1])
                        .into_inner()
                        .into_inner(),
                )
                .add_child_data(entries.to_data())
                .build_unchecked()
        };
        let maps = MapArray::from(map_data);
        let batch = batch_of(Field::new("m", map_type, true), Arc::new(maps));

        let plans = blank_plans(&batch, ANY_VERSION, None).unwrap();
        assert!(
            matches!(plans.as_slice(), [BlankPlan::Take]),
            "a null in the entries struct must fall back to Take"
        );
        // Previously this failed with "MapArray entries cannot contain nulls".
        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, None).unwrap();
        assert_eq!(with_blanks.column(0).as_map().len(), 2);
    }

    /// The retained blank source drops the payload of every column whose blank does not copy
    /// row zero: a `List`/`Map` becomes an empty row and a `Struct`'s variable-width child
    /// becomes its filler. The plan is unchanged on the compacted source and the blanks it
    /// produces are still correct.
    ///
    /// The `List`/`Map` children are checked by retained buffer size, not just length: a
    /// zero-length slice of the source child still holds the source's buffers, which the
    /// writer would copy again into every deferred blank-only batch.
    #[test]
    fn test_compact_blank_source_drops_variable_width_payload() {
        const PAYLOAD: usize = 64 * 1024;
        let big = "x".repeat(PAYLOAD);

        let list_child = Arc::new(Field::new("item", DataType::Utf8, true));
        let lists = GenericListArray::<i32>::try_new(
            list_child.clone(),
            OffsetBuffer::<i32>::from_lengths([1]),
            Arc::new(StringArray::from(vec![big.as_str()])),
            None,
        )
        .unwrap();
        let entry_fields = Fields::from(vec![
            Field::new("keys", DataType::Int32, false),
            Field::new("values", DataType::Utf8, true),
        ]);
        let entries_field = Arc::new(Field::new(
            "entries",
            DataType::Struct(entry_fields.clone()),
            false,
        ));
        let maps = MapArray::try_new(
            entries_field.clone(),
            OffsetBuffer::<i32>::from_lengths([1]),
            StructArray::new(
                entry_fields,
                vec![
                    Arc::new(Int32Array::from(vec![1])),
                    Arc::new(StringArray::from(vec![big.as_str()])),
                ],
                None,
            ),
            None,
            false,
        )
        .unwrap();
        let struct_fields = Fields::from(vec![Field::new("t", DataType::Utf8, true)]);
        let structs = StructArray::new(
            struct_fields.clone(),
            vec![Arc::new(StringArray::from(vec![big.as_str()]))],
            None,
        );
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("l", DataType::List(list_child), true),
                Field::new("m", DataType::Map(entries_field, false), true),
                Field::new("s", DataType::Struct(struct_fields), true),
            ])),
            vec![Arc::new(lists), Arc::new(maps), Arc::new(structs)],
        )
        .unwrap();

        let compacted = compact_blank_source(&batch, ANY_VERSION, None).unwrap();
        let list_values = compacted.column(0).as_list::<i32>().values().clone();
        assert_eq!(list_values.len(), 0, "the list child must be empty");
        assert!(
            list_values.get_buffer_memory_size() < PAYLOAD,
            "the list child still retains {} bytes of source payload",
            list_values.get_buffer_memory_size()
        );
        let map_entries = compacted.column(1).as_map().entries().clone();
        assert_eq!(map_entries.len(), 0, "the map entries must be empty");
        assert!(
            map_entries.get_buffer_memory_size() < PAYLOAD,
            "the map entries still retain {} bytes of source payload",
            map_entries.get_buffer_memory_size()
        );
        let struct_child = compacted.column(2).as_struct().column(0).clone();
        assert!(
            struct_child.as_string::<i32>().is_null(0),
            "the struct's variable-width child must be dropped to a null filler"
        );
        assert!(struct_child.get_buffer_memory_size() < PAYLOAD);

        // Two blanks followed by the (sliced-off elsewhere) source row: the blanks are the
        // cheapest value, proving the compacted source still plans and applies identically.
        let with_blanks = add_blanks(compacted, &[0, 1], ANY_VERSION, None).unwrap();
        let lists = with_blanks.column(0).as_list::<i32>();
        assert_eq!(lists.len(), 3);
        assert!(
            lists.is_null(0) && lists.is_null(1),
            "nullable list blanks are null"
        );
        let maps = with_blanks.column(1).as_map();
        assert_eq!(maps.len(), 3);
        assert!(
            maps.is_null(0) && maps.is_null(1),
            "nullable map blanks are null"
        );
        let structs = with_blanks.column(2).as_struct();
        assert!(
            structs.column(0).as_string::<i32>().is_null(0)
                && structs.column(0).as_string::<i32>().is_null(1),
            "struct blank child is null"
        );
    }

    #[test]
    fn test_fixed_size_list_blanks_shrink_variable_width_children() {
        let child = Arc::new(Field::new("item", DataType::Binary, false));
        let values: ArrayRef = Arc::new(BinaryArray::from(vec![
            &b"aa"[..],
            &b"bb"[..],
            &b"cc"[..],
            &b"dd"[..],
        ]));
        let lists = FixedSizeListArray::try_new(child.clone(), 2, values, None).unwrap();
        let batch = batch_of(
            Field::new("l", DataType::FixedSizeList(child, 2), true),
            Arc::new(lists),
        );

        let with_blanks = add_blanks(batch, &[1, 3], ANY_VERSION, None).unwrap();

        let lists = with_blanks.column(0).as_fixed_size_list();
        assert_eq!(lists.len(), 4);
        assert_eq!(lists.null_count(), 2);
        assert!(lists.is_null(1));
        assert!(lists.is_null(3));

        let values = lists.values().as_binary::<i32>();
        assert_eq!(values.null_count(), 0);
        assert_eq!(values.value(0), b"aa");
        assert_eq!(values.value(1), b"bb");
        assert_eq!(values.value(2), b"");
        assert_eq!(values.value(3), b"");
        assert_eq!(values.value(4), b"cc");
        assert_eq!(values.value(5), b"dd");
        assert_eq!(values.value(6), b"");
        assert_eq!(values.value(7), b"");
        assert_eq!(values.value_data().len(), 8);
    }

    /// A non-nullable fixed-size list cannot take a null blank, so `blank_is_null` is
    /// false and the blank keeps row zero's validity. Its child may still be nullable,
    /// and then the child slots take nulls rather than empty values.
    #[test]
    fn test_non_nullable_fixed_size_list_blanks_keep_row_zero_validity() {
        let child = Arc::new(Field::new("item", DataType::Binary, true));
        let values: ArrayRef = Arc::new(BinaryArray::from(vec![
            &b"aa"[..],
            &b"bb"[..],
            &b"cc"[..],
            &b"dd"[..],
        ]));
        let lists = FixedSizeListArray::try_new(child.clone(), 2, values, None).unwrap();
        let batch = batch_of(
            Field::new("l", DataType::FixedSizeList(child, 2), false),
            Arc::new(lists),
        );

        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, None).unwrap();

        let lists = with_blanks.column(0).as_fixed_size_list();
        assert_eq!(lists.len(), 3);
        // Row zero is valid, so the blank that mirrors it is valid too.
        assert_eq!(lists.null_count(), 0);
        let values = lists.values().as_binary::<i32>();
        assert_eq!(values.value(0), b"aa");
        assert_eq!(values.value(1), b"bb");
        assert!(values.is_null(2), "a nullable child blank must be null");
        assert!(values.is_null(3));
        assert_eq!(values.value(4), b"cc");
        assert_eq!(values.value(5), b"dd");
        assert_eq!(values.value_data().len(), 8);
    }

    /// A fixed-size list whose child is fixed width collapses to `Take`, so its blank is
    /// a copy of row zero -- values and validity both. That is not the same as the
    /// `FixedSizeList` plan would produce: it would null the parent instead.
    #[test]
    fn test_fixed_width_fixed_size_list_blanks_copy_row_zero() {
        let child = Arc::new(Field::new("item", DataType::Int32, false));
        let values: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3, 4]));
        let lists = FixedSizeListArray::try_new(child.clone(), 2, values, None).unwrap();
        let batch = batch_of(
            Field::new("l", DataType::FixedSizeList(child, 2), true),
            Arc::new(lists),
        );

        let plans = blank_plans(&batch, ANY_VERSION, None).unwrap();
        assert!(
            matches!(plans.as_slice(), [BlankPlan::Take]),
            "a fixed-width child makes the whole column cheapest to take"
        );

        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, None).unwrap();

        let lists = with_blanks.column(0).as_fixed_size_list();
        assert_eq!(lists.len(), 3);
        assert_eq!(
            lists.null_count(),
            0,
            "the collapse copies row zero rather than nulling the parent"
        );
        assert_eq!(
            lists.values().as_primitive::<Int32Type>().values(),
            &[1, 2, 1, 2, 3, 4]
        );
    }

    /// A fixed-size list of structs is the one shape whose FSL child plan is `Struct`,
    /// which is the only path that runs the child validity loop in
    /// `apply_fixed_size_list_blank_plan`. No built-in Lance type has this shape, so it
    /// is covered here directly rather than through a writer round-trip.
    #[test]
    fn test_fixed_size_list_of_struct_blanks() {
        let struct_fields = Fields::from(vec![
            Field::new("name", DataType::Utf8, true),
            Field::new("n", DataType::Int32, false),
        ]);
        // Two structs per list row, two list rows.
        let child = StructArray::new(
            struct_fields.clone(),
            vec![
                Arc::new(StringArray::from(vec!["a", "b", "c", "d"])),
                Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            ],
            None,
        );
        let child_field = Arc::new(Field::new("item", DataType::Struct(struct_fields), true));
        let lists =
            FixedSizeListArray::try_new(child_field.clone(), 2, Arc::new(child), None).unwrap();
        let batch = batch_of(
            Field::new("l", DataType::FixedSizeList(child_field, 2), true),
            Arc::new(lists),
        );

        // A variable-width struct member keeps the child plan a `Struct`, so the FSL plan
        // does not collapse to `Take`.
        let plans = blank_plans(&batch, ANY_VERSION, None).unwrap();
        assert!(
            matches!(
                plans.as_slice(),
                [BlankPlan::FixedSizeList { child, .. }]
                    if matches!(child.as_ref(), BlankPlan::Struct(_))
            ),
            "expected FixedSizeList<Struct> to keep a Struct child plan"
        );

        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, None).unwrap();
        let lists = with_blanks.column(0).as_fixed_size_list();
        assert_eq!(lists.len(), 3);
        assert!(lists.is_valid(0));
        assert!(lists.is_null(1), "a nullable FSL blank must be null");
        assert!(lists.is_valid(2));

        let structs = lists.values().as_struct();
        let names = structs.column(0).as_string::<i32>();
        let ns = structs.column(1).as_primitive::<Int32Type>();
        assert_eq!(names.value(0), "a");
        assert_eq!(names.value(1), "b");
        assert!(
            names.is_null(2) && names.is_null(3),
            "the blank's nullable struct member is nulled"
        );
        assert_eq!(names.value(4), "c");
        assert_eq!(names.value(5), "d");
        // `n` is non-nullable fixed width, so the blank copies row zero's two slots (1, 2).
        assert_eq!(ns.values(), &[1, 2, 1, 2, 3, 4]);
    }

    #[test]
    fn test_nullable_variable_width_blanks_are_null() {
        let batch = batch_of(
            Field::new("s", DataType::Utf8, true),
            Arc::new(StringArray::from(vec!["alpha", "beta", "gamma"])),
        );

        let with_blanks = add_blanks(batch, &[1, 4], ANY_VERSION, None).unwrap();

        assert_eq!(with_blanks.num_rows(), 5);
        let values = with_blanks.column(0).as_string::<i32>();
        assert_eq!(values.null_count(), 2);
        assert!(values.is_null(1));
        assert!(values.is_null(4));
        assert_eq!(values.value(0), "alpha");
        assert_eq!(values.value(2), "beta");
        assert_eq!(values.value(3), "gamma");
        assert_eq!(values.value_data().len(), "alphabetagamma".len());
    }

    #[test]
    fn test_non_nullable_variable_width_blanks_are_empty() {
        let batch = batch_of(
            Field::new("b", DataType::Binary, false),
            Arc::new(BinaryArray::from(vec![&[1u8, 2, 3][..], &[4u8, 5, 6][..]])),
        );

        let with_blanks = add_blanks(batch, &[1, 3], ANY_VERSION, None).unwrap();

        let values = with_blanks.column(0).as_binary::<i32>();
        assert_eq!(values.null_count(), 0);
        assert_eq!(values.value(0), &[1, 2, 3]);
        assert_eq!(values.value(1), b"");
        assert_eq!(values.value(2), &[4, 5, 6]);
        assert_eq!(values.value(3), b"");
        assert_eq!(values.value_data().len(), 6);
    }

    #[test]
    fn test_write_schema_controls_blank_nullability() {
        let batch = batch_of(
            // Arrow producers commonly mark every input field nullable.
            Field::new("b", DataType::Binary, true),
            Arc::new(BinaryArray::from(vec![&[1u8, 2, 3][..]])),
        );
        let write_schema =
            LanceSchema::try_from(&Schema::new(vec![Field::new("b", DataType::Binary, false)]))
                .unwrap();

        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, Some(&write_schema)).unwrap();

        let values = with_blanks.column(0).as_binary::<i32>();
        assert_eq!(values.null_count(), 0);
        assert_eq!(values.value(1), b"");
    }

    /// The cheap-blank optimization is gated on v2.0+. Legacy v1 keeps the original
    /// behavior of copying row zero into every blank; v2.0+ gives a nullable column a
    /// null blank instead.
    #[rstest]
    #[case::v1_copies_row_zero(ConcreteFileVersion::V1, false)]
    #[case::v2_0(ConcreteFileVersion::V2_0, true)]
    #[case::v2_1(ConcreteFileVersion::V2_1, true)]
    fn test_blank_optimization_gated_on_v2(
        #[case] storage_version: ConcreteFileVersion,
        #[case] expect_null: bool,
    ) {
        let batch = batch_of(
            Field::new("b", DataType::LargeBinary, true),
            Arc::new(LargeBinaryArray::from(vec![&[1u8, 2][..]])),
        );

        let with_blanks = add_blanks(batch, &[1], storage_version, None).unwrap();

        let values = with_blanks.column(0).as_binary::<i64>();
        if expect_null {
            assert_eq!(values.null_count(), 1);
            assert!(values.is_null(1));
        } else {
            // v1 falls back to take(0): the blank copies row zero, not null or empty.
            assert_eq!(values.null_count(), 0);
            assert_eq!(values.value(1), &[1u8, 2]);
        }
    }

    #[rstest]
    #[case::v2_0(ConcreteFileVersion::V2_0)]
    #[case::v2_1(ConcreteFileVersion::V2_1)]
    fn test_struct_blanks_shrink_variable_width_children(
        #[case] storage_version: ConcreteFileVersion,
    ) {
        let fields = Fields::from(vec![
            Field::new("payload", DataType::Binary, false),
            Field::new("n", DataType::Int32, false),
        ]);
        let struct_array = StructArray::new(
            fields.clone(),
            vec![
                Arc::new(BinaryArray::from(vec![&[1u8; 8][..], &[2u8; 8][..]])) as ArrayRef,
                Arc::new(Int32Array::from(vec![10, 20])),
            ],
            None,
        );
        let batch = batch_of(
            Field::new("s", DataType::Struct(fields), true),
            Arc::new(struct_array),
        );

        let with_blanks = add_blanks(batch, &[1, 3], storage_version, None).unwrap();

        let structs = with_blanks.column(0).as_struct();
        assert_eq!(structs.null_count(), 0);
        let payload = structs.column(0).as_binary::<i32>();
        assert_eq!(payload.value(0), &[1u8; 8]);
        assert_eq!(payload.value(1), b"");
        assert_eq!(payload.value(2), &[2u8; 8]);
        assert_eq!(payload.value(3), b"");
        assert_eq!(payload.value_data().len(), 16);
        let n = structs.column(1).as_primitive::<Int32Type>();
        assert_eq!(n.values(), &[10, 10, 20, 10]);
    }

    /// A blob v2 column that pins `position`/`size` as required cannot use the empty inline
    /// descriptor: that blank nulls every non-`data` child, but a non-nullable child cannot
    /// be nulled, and taking it from row zero would leave `position`/`size` set while `uri`
    /// is null -- a descriptor the blob writer rejects. The column falls back to copying row
    /// zero, the pre-optimization blank, which is always a valid descriptor.
    ///
    /// The two-field shape keeps the optimization;
    /// `test_non_nullable_blob_blanks_add_no_sidecar_bytes` pins that end to end.
    #[test]
    fn test_blob_blank_with_required_position_and_size_copies_row_zero() {
        let fields = Fields::from(vec![
            Field::new("data", DataType::LargeBinary, true),
            Field::new("uri", DataType::Utf8, true),
            Field::new("position", DataType::UInt64, false),
            Field::new("size", DataType::UInt64, false),
        ]);
        // A valid external descriptor: `uri` set, `data` absent, `position`/`size` present.
        let struct_array = StructArray::new(
            fields.clone(),
            vec![
                Arc::new(LargeBinaryArray::from(vec![None::<&[u8]>])) as ArrayRef,
                Arc::new(StringArray::from(vec![Some("ref://blob")])),
                Arc::new(UInt64Array::from(vec![7])),
                Arc::new(UInt64Array::from(vec![7])),
            ],
            None,
        );
        let blob_field = Field::new("blob", DataType::Struct(fields), false).with_metadata(
            HashMap::from([(ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string())]),
        );
        let batch = batch_of(blob_field, Arc::new(struct_array));

        let plans = blank_plans(&batch, ANY_VERSION, None).unwrap();
        assert!(
            matches!(plans.as_slice(), [BlankPlan::Take]),
            "a required `position`/`size` forces the whole column to copy row zero"
        );

        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, None).unwrap();

        let structs = with_blanks.column(0).as_struct();
        assert_eq!(structs.null_count(), 0);
        // The blank is a copy of row zero's external descriptor.
        let data = structs.column(0).as_binary::<i64>();
        assert!(data.is_null(0) && data.is_null(1), "`data` stays absent");
        let uri = structs.column(1).as_string::<i32>();
        assert_eq!(uri.value(0), "ref://blob");
        assert_eq!(
            uri.value(1),
            "ref://blob",
            "the blank copies row zero's uri"
        );
        assert_eq!(
            structs
                .column(2)
                .as_primitive::<arrow_array::types::UInt64Type>()
                .values(),
            &[7, 7]
        );
        assert_eq!(
            structs
                .column(3)
                .as_primitive::<arrow_array::types::UInt64Type>()
                .values(),
            &[7, 7]
        );
    }

    /// A nested child takes a null rather than an empty value when its own Arrow field
    /// allows one. Both cost nothing to store, but an empty value is a real value a
    /// reader may interpret: a blob v2 column is a struct of `data` and `uri`, and an
    /// empty `uri` reads as an external reference to nowhere instead of "no blob".
    /// `test_add_columns_blob_blanks_round_trip` covers that end to end.
    #[test]
    fn test_nullable_struct_children_take_null_blanks() {
        let fields = Fields::from(vec![
            Field::new("data", DataType::LargeBinary, true),
            Field::new("uri", DataType::Utf8, true),
        ]);
        let struct_array = StructArray::new(
            fields.clone(),
            vec![
                Arc::new(LargeBinaryArray::from(vec![&b"payload"[..]])) as ArrayRef,
                Arc::new(StringArray::from(vec![None::<&str>])),
            ],
            None,
        );
        let batch = batch_of(
            Field::new("blob", DataType::Struct(fields), true),
            Arc::new(struct_array),
        );

        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, None).unwrap();

        let structs = with_blanks.column(0).as_struct();
        // The struct itself stays valid, mirroring row zero.
        assert_eq!(structs.null_count(), 0);
        let data = structs.column(0).as_binary::<i64>();
        assert_eq!(data.value(0), b"payload");
        assert!(data.is_null(1), "the blank payload must be null, not empty");
        assert!(
            structs.column(1).as_string::<i32>().is_null(1),
            "the blank uri must be null, not an empty reference"
        );
    }

    #[test]
    fn test_write_schema_controls_nested_blank_nullability() {
        let input_children = Fields::from(vec![Field::new("payload", DataType::Binary, true)]);
        let struct_array = StructArray::new(
            input_children.clone(),
            vec![Arc::new(BinaryArray::from(vec![&b"payload"[..]]))],
            None,
        );
        let batch = batch_of(
            Field::new("s", DataType::Struct(input_children), true),
            Arc::new(struct_array),
        );

        let write_children = Fields::from(vec![Field::new("payload", DataType::Binary, false)]);
        let write_schema = LanceSchema::try_from(&Schema::new(vec![Field::new(
            "s",
            DataType::Struct(write_children),
            true,
        )]))
        .unwrap();

        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, Some(&write_schema)).unwrap();

        let payload = with_blanks
            .column(0)
            .as_struct()
            .column(0)
            .as_binary::<i32>();
        assert_eq!(payload.null_count(), 0);
        assert_eq!(payload.value(0), b"payload");
        assert_eq!(payload.value(1), b"");
    }

    #[test]
    fn test_struct_blanks_preserve_parent_nulls() {
        let fields = Fields::from(vec![
            Field::new("payload", DataType::Binary, false),
            Field::new("n", DataType::Int32, false),
        ]);
        let struct_array = StructArray::new(
            fields.clone(),
            vec![
                Arc::new(BinaryArray::from(vec![&b"a"[..], &b"b"[..]])) as ArrayRef,
                Arc::new(Int32Array::from(vec![10, 20])),
            ],
            Some(NullBuffer::from(vec![true, false])),
        );
        let batch = batch_of(
            Field::new("s", DataType::Struct(fields), true),
            Arc::new(struct_array),
        );

        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, None).unwrap();

        let structs = with_blanks.column(0).as_struct();
        assert_eq!(structs.null_count(), 1);
        assert!(structs.is_valid(0));
        assert!(structs.is_valid(1), "the blank struct row must be valid");
        assert!(
            structs.is_null(2),
            "the original parent null must be preserved"
        );
    }

    /// The shape that used to overflow: a long deleted run behind a large value.
    ///
    /// This asserts the mechanism -- blanks add no payload bytes, so the values buffer
    /// stays the size of the live rows alone -- rather than the overflow itself.
    /// Reproducing an `i32` offset overflow needs `live_rows * value_len > i32::MAX`,
    /// over 2 GiB of allocation, which is not something a unit test should do. Keeping
    /// the buffer flat is what makes the overflow unreachable at any scale.
    #[test]
    fn test_heavy_deletion_blanks_cost_no_payload_bytes() {
        const LIVE_ROWS: usize = 410;
        const BLANKS: usize = 9583;
        const VALUE_LEN: usize = 8 * 1024;

        let value = vec![7u8; VALUE_LEN];
        let array: ArrayRef = Arc::new(BinaryArray::from_iter_values(
            (0..LIVE_ROWS).map(|_| value.as_slice()),
        ));
        let live_payload = array
            .to_data()
            .buffers()
            .iter()
            .map(|b| b.len())
            .sum::<usize>();
        let batch = batch_of(Field::new("b", DataType::Binary, true), array);
        let offsets = (LIVE_ROWS as u32..(LIVE_ROWS + BLANKS) as u32).collect::<Vec<_>>();

        let with_blanks = add_blanks(batch, &offsets, ANY_VERSION, None).unwrap();

        assert_eq!(with_blanks.num_rows(), LIVE_ROWS + BLANKS);
        let values = with_blanks.column(0).as_binary::<i32>();
        assert_eq!(values.null_count(), BLANKS);
        // Copying row zero into every blank would have made this
        // `(LIVE_ROWS + BLANKS) * VALUE_LEN`, roughly 78 MiB instead of 3 MiB.
        assert_eq!(values.value_data().len(), LIVE_ROWS * VALUE_LEN);
        let out_payload = with_blanks
            .column(0)
            .to_data()
            .buffers()
            .iter()
            .map(|buffer| buffer.len())
            .sum::<usize>();
        assert!(
            out_payload < live_payload * 102 / 100,
            "blanks grew the column from {live_payload} to {out_payload} bytes"
        );
    }

    /// View types keep their data buffers no matter how they are selected, so the
    /// blank only has to avoid inventing a value.
    #[rstest]
    #[case::utf8_view(DataType::Utf8View)]
    #[case::binary_view(DataType::BinaryView)]
    fn test_view_type_blanks(#[case] data_type: DataType) {
        let array: ArrayRef = match data_type {
            DataType::Utf8View => Arc::new(StringViewArray::from(vec!["alpha"])),
            _ => Arc::new(BinaryViewArray::from(vec![&b"alpha"[..]])),
        };

        let empty = add_blanks(
            batch_of(Field::new("v", data_type.clone(), false), array.clone()),
            &[1],
            ANY_VERSION,
            None,
        )
        .unwrap();
        assert_eq!(empty.column(0).null_count(), 0);
        assert_eq!(empty.column(0).len(), 2);

        let nulled = add_blanks(
            batch_of(Field::new("v", data_type, true), array),
            &[1],
            ANY_VERSION,
            None,
        )
        .unwrap();
        assert_eq!(nulled.column(0).null_count(), 1);
        assert!(nulled.column(0).is_null(1));
    }

    /// A zero-width fixed-size list has no child rows to select, so the child array
    /// passes through untouched and only the parent validity is rebuilt.
    #[test]
    fn test_zero_width_fixed_size_list_blanks() {
        let child = Arc::new(Field::new("item", DataType::Binary, false));
        let values: ArrayRef = Arc::new(BinaryArray::from(Vec::<&[u8]>::new()));
        let lists =
            FixedSizeListArray::try_new_with_length(child.clone(), 0, values, None, 2).unwrap();
        let batch = batch_of(
            Field::new("l", DataType::FixedSizeList(child, 0), true),
            Arc::new(lists),
        );

        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, None).unwrap();

        let lists = with_blanks.column(0).as_fixed_size_list();
        assert_eq!(lists.len(), 3);
        assert_eq!(lists.values().len(), 0);
        assert!(lists.is_null(1));
    }

    /// The write schema is indexed by top-level name. Resolving the name as a field
    /// path instead would mishandle the characters that syntax reserves: a backtick is
    /// legal in a Lance field name -- only `.` is rejected -- but it either fails to
    /// parse or, worse, parses as a quote and points at a different field.
    #[test]
    fn test_blank_plans_look_up_names_that_are_not_field_paths() {
        for name in ["payload`raw", "`payload`"] {
            // Arrow producers commonly mark every input field nullable; the dataset's
            // non-nullable declaration is what has to win.
            let batch = batch_of(
                Field::new(name, DataType::Binary, true),
                Arc::new(BinaryArray::from(vec![&[1u8, 2, 3][..]])),
            );
            let write_schema = LanceSchema::try_from(&Schema::new(vec![Field::new(
                name,
                DataType::Binary,
                false,
            )]))
            .unwrap();

            let with_blanks = add_blanks(batch, &[1], ANY_VERSION, Some(&write_schema))
                .unwrap_or_else(|error| {
                    panic!("add_blanks rejected the column named {name:?}: {error}")
                });

            let values = with_blanks.column(0).as_binary::<i32>();
            assert_eq!(values.null_count(), 0, "{name}");
            assert_eq!(values.value(1), b"", "{name}");
        }
    }

    #[test]
    fn test_blank_plans_reject_field_missing_from_write_schema() {
        let batch = batch_of(
            Field::new("b", DataType::Binary, true),
            Arc::new(BinaryArray::from(vec![&[1u8][..]])),
        );
        let write_schema =
            LanceSchema::try_from(&Schema::new(vec![Field::new("c", DataType::Binary, true)]))
                .unwrap();

        let err = add_blanks(batch, &[1], ANY_VERSION, Some(&write_schema)).unwrap_err();
        assert!(matches!(err, Error::Internal { .. }), "{err:?}");
        assert!(
            err.to_string().contains("missing from the write schema"),
            "{err}"
        );
    }

    /// A JSON column stores its documents as text (`arrow.json`) or as encoded JSONB
    /// (`lance.json`), and the writer re-encodes or decodes every value it is handed.
    /// The generic zero-payload blank is an empty value in both cases, which only works
    /// because `jsonb` reads empty input as the `null` document. Pin that: if it ever
    /// became an error instead, `add_columns` would start failing on any fragment with
    /// deleted rows and a non-nullable JSON column.
    #[rstest]
    #[case::arrow_json_utf8(arrow_json_field("j", DataType::Utf8, false))]
    #[case::arrow_json_large_utf8(arrow_json_field("j", DataType::LargeUtf8, false))]
    #[case::lance_json(lance_json_field("j", false))]
    fn test_non_nullable_json_blanks_round_trip_as_null_documents(#[case] field: Field) {
        let document = r#"{"name": "Alice"}"#;
        let array: ArrayRef = match field.data_type() {
            DataType::Utf8 => Arc::new(StringArray::from(vec![document])),
            DataType::LargeUtf8 => Arc::new(LargeStringArray::from(vec![document])),
            _ => Arc::new(LargeBinaryArray::from(vec![
                encode_json(document).unwrap().as_slice(),
            ])),
        };
        let is_jsonb = matches!(field.data_type(), DataType::LargeBinary);

        let with_blanks = add_blanks(batch_of(field, array), &[1], ANY_VERSION, None).unwrap();

        assert_eq!(with_blanks.column(0).null_count(), 0);
        let encoded = if is_jsonb {
            with_blanks.column(0).clone()
        } else {
            // This is the step that re-encodes the blank, so it is where an empty
            // string would be rejected.
            convert_json_columns(&with_blanks)
                .unwrap()
                .column(0)
                .clone()
        };
        let values = encoded.as_binary::<i64>();
        assert_eq!(
            try_decode_json(values.value(0)).unwrap(),
            r#"{"name":"Alice"}"#
        );
        assert_eq!(try_decode_json(values.value(1)).unwrap(), "null");
    }

    #[rstest]
    #[case::arrow_json(arrow_json_field("j", DataType::Utf8, true))]
    #[case::lance_json(lance_json_field("j", true))]
    fn test_nullable_json_blanks_are_null(#[case] field: Field) {
        let document = r#"{"name": "Alice"}"#;
        let array: ArrayRef = match field.data_type() {
            DataType::Utf8 => Arc::new(StringArray::from(vec![document])),
            _ => Arc::new(LargeBinaryArray::from(vec![
                encode_json(document).unwrap().as_slice(),
            ])),
        };

        let with_blanks = add_blanks(batch_of(field, array), &[1], ANY_VERSION, None).unwrap();

        assert_eq!(with_blanks.column(0).null_count(), 1);
        assert!(with_blanks.column(0).is_null(1));
        // A null passes through the conversion untouched.
        convert_json_columns(&with_blanks).unwrap();
    }

    /// v1 no longer runs the cheap-blank path at all, so even a JSON column just copies
    /// row zero rather than getting the empty-document treatment v2.0+ would give it.
    #[test]
    fn test_legacy_v1_blanks_copy_row_zero() {
        let field = arrow_json_field("j", DataType::Utf8, true);
        let document = r#"{"name": "Alice"}"#;
        let batch = batch_of(field, Arc::new(StringArray::from(vec![document])));

        let with_blanks = add_blanks(batch, &[1], ConcreteFileVersion::V1, None).unwrap();

        assert_eq!(with_blanks.column(0).null_count(), 0);
        assert_eq!(with_blanks.column(0).as_string::<i32>().value(1), document);
    }

    /// A JSON child of a struct is planned like any other variable-width child, so its
    /// blank is the empty document rather than a copy of row zero.
    #[test]
    fn test_json_inside_struct_is_shrunk() {
        let document = r#"{"name": "Alice"}"#;
        let fields = Fields::from(vec![
            arrow_json_field("j", DataType::Utf8, false),
            Field::new("n", DataType::Int32, false),
        ]);
        let struct_array = StructArray::new(
            fields.clone(),
            vec![
                Arc::new(StringArray::from(vec![document])) as ArrayRef,
                Arc::new(Int32Array::from(vec![10])),
            ],
            None,
        );
        let batch = batch_of(
            Field::new("s", DataType::Struct(fields), true),
            Arc::new(struct_array),
        );

        let plans = blank_plans(&batch, ANY_VERSION, None).unwrap();
        assert!(matches!(plans.as_slice(), [BlankPlan::Struct(_)]));

        let with_blanks = add_blanks(batch, &[1], ANY_VERSION, None).unwrap();
        let converted = convert_json_columns(&with_blanks).unwrap();
        let json = converted.column(0).as_struct().column(0).as_binary::<i64>();
        assert_eq!(
            try_decode_json(json.value(0)).unwrap(),
            r#"{"name":"Alice"}"#
        );
        assert_eq!(try_decode_json(json.value(1)).unwrap(), "null");
    }

    #[test]
    fn test_bounded_writer_data_cache_bytes_sums_weights_across_columns() {
        // 1 nullable Boolean (weight 17) + 7 Int64 (weight 1 each) = 8 cache owners, weight 24.
        // Default 8 MiB per column needs 8 MiB * 24 = 192 MiB peak, so a 256 MiB budget preserves
        // the default (`None`) instead of shrinking unrelated Int64 columns.
        let mut fields = vec![Field::new("flag", DataType::Boolean, true)];
        for i in 0..7 {
            fields.push(Field::new(format!("c{i}"), DataType::Int64, false));
        }
        let arrow_schema = arrow_schema::Schema::new(fields);
        let schema = lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap();

        assert_eq!(
            super::bounded_writer_data_cache_bytes(
                ConcreteFileVersion::V2_1,
                &schema,
                256 * 1024 * 1024,
            ),
            None
        );
        // Under a 16 MiB budget, aggregate cache is scaled by `8 / 24 = 1/3` (~5.33 MiB,
        // giving ~682 KiB/col -> 682 KiB * 24 = 16 MiB total peak).
        assert_eq!(
            super::bounded_writer_data_cache_bytes(
                ConcreteFileVersion::V2_1,
                &schema,
                16 * 1024 * 1024,
            ),
            Some((16 * 1024 * 1024u64 * 8) / 24)
        );
        // On V2.0, `Struct<Struct<Int32>>` has 1 cache owner (not 3 physical columns), so a
        // 16 MiB budget preserves the 8 MiB default (`None`) instead of doubling it to 16 MiB.
        let nested_arrow = arrow_schema::Schema::new(vec![Field::new(
            "outer",
            DataType::Struct(Fields::from(vec![Field::new(
                "inner",
                DataType::Struct(Fields::from(vec![Field::new("x", DataType::Int32, true)])),
                true,
            )])),
            true,
        )]);
        let nested_schema = lance_core::datatypes::Schema::try_from(&nested_arrow).unwrap();
        assert_eq!(
            super::bounded_writer_data_cache_bytes(
                ConcreteFileVersion::V2_0,
                &nested_schema,
                16 * 1024 * 1024,
            ),
            None
        );
    }

    async fn int_table_with_deletions(
        rows: i32,
        deleted_offsets: &[u32],
        version: LanceFileVersion,
        max_rows_per_group: usize,
    ) -> Table {
        let batch = batch_of(
            Field::new("id", DataType::Int32, false),
            Arc::new(Int32Array::from((0..rows).collect::<Vec<_>>())),
        );
        table_with_deletions(batch, deleted_offsets, version, max_rows_per_group).await
    }

    async fn table_with_deletions(
        batch: RecordBatch,
        deleted_offsets: &[u32],
        version: LanceFileVersion,
        max_rows_per_group: usize,
    ) -> Table {
        let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let params = WriteParams {
            data_storage_version: Some(version),
            max_rows_per_group,
            ..Default::default()
        };
        let table = InsertBuilder::new("memory://")
            .with_params(&params)
            .execute_stream(reader)
            .await
            .unwrap();
        if deleted_offsets.is_empty() {
            return table;
        }
        let fragment = table.get_fragment(0).unwrap();
        let deleted = fragment
            .extend_deletions(deleted_offsets.iter().copied())
            .await
            .unwrap()
            .unwrap();
        let operation = Operation::Delete {
            updated_fragments: vec![deleted.into()],
            deleted_fragment_ids: vec![],
            predicate: "physical offset".into(),
        };
        CommitBuilder::new(&table)
            .execute(Transaction::new(table.version_id(), operation, None))
            .await
            .unwrap()
    }

    #[rstest]
    #[case::different_name_deleted_in_second_batch(&[3], record_batch!(("b", Int32, [10])).unwrap())]
    #[case::different_name_deleted_in_first_batch(&[0], record_batch!(("b", Int32, [10, 11])).unwrap())]
    #[case::different_name_trailing_empty_batch(&[2, 3], record_batch!(("b", Int32, Vec::<i32>::new())).unwrap())]
    #[case::extra_column(&[0], record_batch!(("a", Int32, [10, 11]), ("b", Int32, [20, 21])).unwrap())]
    #[tokio::test]
    async fn test_update_batches_rejects_cross_call_schema_drift(
        #[case] deleted_offsets: &[u32],
        #[case] second_batch: RecordBatch,
    ) {
        let table =
            int_table_with_deletions(4, deleted_offsets, LanceFileVersion::V2_2, 1024).await;
        let fragment = table.get_fragment(0).unwrap();
        let mut updater = fragment
            .updater_with_version::<&str>(
                None,
                None,
                Some(2),
                None,
                ConcreteFileVersion::V2_2,
                || 1024,
                FragReadConfig::default(),
            )
            .await
            .unwrap();

        let first_len = updater.next().await.unwrap().unwrap().num_rows();
        let first_batch = batch_of(
            Field::new("a", DataType::Int32, false),
            Arc::new(Int32Array::from((0..first_len as i32).collect::<Vec<_>>())),
        );
        updater.update(first_batch).await.unwrap();
        let row_id_after_first = updater.deletion_restorer.current_row_id;

        let second_len = updater.next().await.unwrap().unwrap().num_rows();
        assert_eq!(second_len, second_batch.num_rows());
        let err = updater
            .update_batches(vec![second_batch])
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("Fragment Updater") && msg.contains("schema"),
            "expected Fragment Updater schema mismatch error, got: {msg}"
        );
        assert_eq!(
            updater.deletion_restorer.current_row_id, row_id_after_first,
            "rejected batch should fail before advancing the deletion restorer"
        );
    }

    #[rstest]
    #[case::v2(LanceFileVersion::V2_2, ConcreteFileVersion::V2_2)]
    #[case::legacy(LanceFileVersion::Legacy, ConcreteFileVersion::V1)]
    #[tokio::test]
    async fn test_update_batches_rejects_within_call_field_name_mismatch(
        #[case] storage_version: LanceFileVersion,
        #[case] write_version: ConcreteFileVersion,
    ) {
        let table = int_table_with_deletions(4, &[], storage_version, 4).await;
        let fragment = table.get_fragment(0).unwrap();
        let mut updater = fragment
            .updater_with_version::<&str>(
                None,
                None,
                Some(4),
                None,
                write_version,
                || 1024,
                FragReadConfig::default(),
            )
            .await
            .unwrap();

        assert_eq!(updater.next().await.unwrap().unwrap().num_rows(), 4);
        let first = record_batch!(("a", Int32, [0, 1])).unwrap();
        let second = record_batch!(("b", Int32, [2, 3])).unwrap();
        let err = updater
            .update_batches(vec![first, second])
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("Fragment Updater"),
            "expected Fragment Updater validation error, got: {msg}"
        );
        assert!(
            updater.writer.is_none(),
            "within-call schema mismatch should fail before opening the writer"
        );
    }

    #[tokio::test]
    async fn test_update_batches_rejects_mismatch_against_prespecified_write_schema() {
        let table = int_table_with_deletions(4, &[0], LanceFileVersion::V2_2, 1024).await;
        let fragment = table.get_fragment(0).unwrap();
        let expected_arrow = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
        let mut final_schema = fragment.schema().merge(&expected_arrow).unwrap();
        final_schema
            .try_set_field_id(Some(table.manifest.max_field_id()))
            .unwrap();
        let write_schema = final_schema
            .project_by_schema(
                &expected_arrow,
                lance_core::datatypes::OnMissing::Error,
                lance_core::datatypes::OnTypeMismatch::Error,
            )
            .unwrap();

        let mut updater = fragment
            .updater_with_version::<&str>(
                None,
                Some((write_schema, final_schema)),
                Some(2),
                None,
                ConcreteFileVersion::V2_2,
                || 1024,
                FragReadConfig::default(),
            )
            .await
            .unwrap();

        assert_eq!(updater.next().await.unwrap().unwrap().num_rows(), 1);
        let err = updater
            .update(record_batch!(("b", Int32, [42])).unwrap())
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("output batch schema does not match write schema")
                && msg.contains("name: \"a\"")
                && msg.contains("name: \"b\""),
            "expected field names and types in error message, got: {msg}"
        );
        assert_eq!(updater.deletion_restorer.current_row_id, 0);
        assert!(updater.writer.is_none());
    }

    #[tokio::test]
    async fn test_update_batches_accepts_view_and_json_with_reordered_columns() {
        // Multi-call updates with Utf8View and Arrow JSON must continue to succeed
        // because write_schema records their stored representations (Utf8 and lance.json).
        let table = int_table_with_deletions(4, &[3], LanceFileVersion::V2_2, 1024).await;
        let fragment = table.get_fragment(0).unwrap();
        let mut updater = fragment
            .updater_with_version::<&str>(
                None,
                None,
                Some(2),
                None,
                ConcreteFileVersion::V2_2,
                || 1024,
                FragReadConfig::default(),
            )
            .await
            .unwrap();

        let view_and_json_schema = Arc::new(Schema::new(vec![
            Field::new("s", DataType::Utf8View, false),
            arrow_json_field("j", DataType::Utf8, false),
        ]));
        assert_eq!(updater.next().await.unwrap().unwrap().num_rows(), 2);
        let batch1 = RecordBatch::try_new(
            view_and_json_schema.clone(),
            vec![
                Arc::new(StringViewArray::from(vec!["one", "two"])),
                Arc::new(StringArray::from(vec![r#"{"k":1}"#, r#"{"k":2}"#])),
            ],
        )
        .unwrap();
        updater.update(batch1).await.unwrap();

        assert_eq!(updater.next().await.unwrap().unwrap().num_rows(), 1);
        let reordered = Arc::new(Schema::new(vec![
            view_and_json_schema.field(1).clone(),
            view_and_json_schema.field(0).clone(),
        ]));
        let batch2 = RecordBatch::try_new(
            reordered,
            vec![
                Arc::new(StringArray::from(vec![r#"{"k":3}"#])),
                Arc::new(StringViewArray::from(vec!["three"])),
            ],
        )
        .unwrap();
        updater.update(batch2).await.unwrap();
        assert!(updater.next().await.unwrap().is_none());
        let updated = updater.finish().await.unwrap();
        assert_eq!(updated.files.len(), 2);
    }

    /// A struct array with one int32 child that counts up from zero.
    fn struct_of_ints(child: &str, rows: usize) -> StructArray {
        let fields = Fields::from(vec![Field::new(child, DataType::Int32, true)]);
        let values = Int32Array::from((0..rows as i32).collect::<Vec<_>>());
        StructArray::new(fields, vec![Arc::new(values)], None)
    }

    /// One column named `s` of lists over `items`, with the given lengths and validity.
    fn list_batch(items: ArrayRef, lengths: &[usize], valid: &[bool]) -> RecordBatch {
        let item = Arc::new(Field::new("item", items.data_type().clone(), true));
        let lists = GenericListArray::<i32>::new(
            item.clone(),
            OffsetBuffer::from_lengths(lengths.iter().copied()),
            items,
            Some(NullBuffer::from(valid.to_vec())),
        );
        batch_of(Field::new("s", DataType::List(item), true), Arc::new(lists))
    }

    /// One `list<struct<child: int32>>` column named `s`, with a list of the given
    /// length in each row and a null list for `None`.
    fn list_of_struct_batch(child: &str, lengths: &[Option<usize>]) -> RecordBatch {
        let valid = lengths.iter().map(Option::is_some).collect::<Vec<_>>();
        let lengths = lengths
            .iter()
            .map(|length| length.unwrap_or(0))
            .collect::<Vec<_>>();
        let items = struct_of_ints(child, lengths.iter().sum());
        list_batch(Arc::new(items), &lengths, &valid)
    }

    /// An updater of fragment 0 that reads `batch_size` rows at a time.
    async fn list_updater(table: &Table, batch_size: u32) -> Updater {
        list_updater_with_schemas(table, batch_size, None).await
    }

    /// The same, for a write that names the schema to write and the one to publish.
    async fn list_updater_with_schemas(
        table: &Table,
        batch_size: u32,
        schemas: Option<(LanceSchema, LanceSchema)>,
    ) -> Updater {
        let fragment = table.get_fragment(0).unwrap();
        let version = table.manifest().data_storage_format.lance_file_format();
        fragment
            .updater_with_version::<&str>(
                None,
                schemas,
                Some(batch_size),
                None,
                version,
                || 1024,
                FragReadConfig::default(),
            )
            .await
            .unwrap()
    }

    /// Hands `new_values` to an updater of fragment 0, `batch_size` rows at a time,
    /// and finishes it.
    async fn finish_update_in_batches(
        table: &Table,
        new_values: RecordBatch,
        batch_size: u32,
    ) -> (Updater, lance_core::Result<Fragment>) {
        let updater = list_updater(table, batch_size).await;
        finish_updater(updater, new_values).await
    }

    /// Hands `new_values` to `updater`, a batch of live rows at a time, and finishes it.
    async fn finish_updater(
        mut updater: Updater,
        new_values: RecordBatch,
    ) -> (Updater, lance_core::Result<Fragment>) {
        let mut written = 0;
        while let Some(batch) = updater.next().await.unwrap() {
            let live_rows = batch.num_rows();
            let values = new_values.slice(written, live_rows);
            updater.update(values).await.unwrap();
            written += live_rows;
        }
        assert_eq!(written, new_values.num_rows());
        let result = updater.finish().await;
        (updater, result)
    }

    /// Hands `new_values` to an updater of fragment 0 and finishes it.
    async fn finish_update(
        table: &Table,
        new_values: RecordBatch,
    ) -> (Updater, lance_core::Result<Fragment>) {
        finish_update_in_batches(table, new_values, 4).await
    }

    /// Commits a schema change to fragment 0, with or without a new data file.
    async fn commit_merge(table: &Table, fragment: Fragment, schema: LanceSchema) -> Table {
        let operation = Operation::Merge {
            fragments: vec![fragment],
            schema,
            preserves_nullability: false,
        };
        CommitBuilder::new(table)
            .execute(Transaction::new(table.version_id(), operation, None))
            .await
            .unwrap()
    }

    fn assert_lists_do_not_line_up(result: lance_core::Result<Fragment>) {
        let err = result.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        let msg = err.to_string();
        assert!(
            msg.contains(
                "the new values for column `s` do not line up with the lists stored in fragment 0"
            ) && msg.contains("a stored list of `s")
                && msg.contains("where the new list has length"),
            "{msg}"
        );
    }

    /// Adds `new_values` to fragment 0 and checks that the updater keeps the new
    /// data file only when the lists line up.
    async fn check_added_child(table: &Table, new_values: RecordBatch, lines_up: bool) {
        let stored_files = table.get_fragment(0).unwrap().metadata().files.len();
        let (_, result) = finish_update(table, new_values).await;
        if lines_up {
            assert_eq!(result.unwrap().files.len(), stored_files + 1);
        } else {
            assert_lists_do_not_line_up(result);
        }
    }

    // The stored lists have 2, 1 and 0 items and then a null list.
    #[rstest]
    #[case::same_lengths(&[Some(2), Some(1), Some(0), None], &[], true)]
    #[case::null_and_empty_swapped(&[Some(2), Some(1), None, Some(0)], &[], true)]
    #[case::one_item_longer(&[Some(2), Some(2), Some(0), None], &[], false)]
    #[case::same_total_shifted(&[Some(1), Some(2), Some(0), None], &[], false)]
    #[case::items_where_the_stored_list_is_null(&[Some(2), Some(1), Some(0), Some(2)], &[], false)]
    #[case::deleted_row_is_not_compared(&[Some(2), Some(0), None], &[1], true)]
    #[case::longer_beside_a_deleted_row(&[Some(2), Some(1), None], &[1], false)]
    #[tokio::test]
    async fn test_finish_checks_a_child_added_to_a_stored_list(
        #[case] new_lengths: &[Option<usize>],
        #[case] deleted_offsets: &[u32],
        #[case] lines_up: bool,
    ) {
        let stored = list_of_struct_batch("p", &[Some(2), Some(1), Some(0), None]);
        let table =
            table_with_deletions(stored, deleted_offsets, LanceFileVersion::V2_2, 1024).await;

        let (mut updater, result) =
            finish_update(&table, list_of_struct_batch("z", new_lengths)).await;
        if lines_up {
            assert_eq!(result.unwrap().files.len(), 2);
            return;
        }
        assert_lists_do_not_line_up(result);

        // The new file is gone, so the updater must not hand out the fragment without it.
        assert_eq!(updater.fragment().metadata().files.len(), 1);
        let again = updater.finish().await.unwrap_err();
        assert!(again.to_string().contains("has already failed"), "{again}");
    }

    // A read merges two files of a list when their lengths agree, or when one
    // file is null in every row of the batch. A file that only some batch sizes
    // can read must not get through the second rule, however it was written.
    #[rstest]
    #[case::stored_null_beside_new_items(
        &[Some(1), Some(1), None], &[], &[Some(1), Some(1), Some(1)], false
    )]
    #[case::new_null_beside_stored_items(
        &[Some(1), Some(1), Some(1)], &[], &[Some(1), Some(1), None], false
    )]
    // Only a compaction reads the lists of deleted rows, and it would fail.
    #[case::stored_lists_in_deleted_rows_only(
        &[Some(2), None, Some(1), Some(3)], &[0, 2, 3], &[Some(1)], false
    )]
    #[case::stored_null_in_every_row(
        &[None, None, None, None], &[0], &[Some(1), Some(2), Some(0)], true
    )]
    #[case::same_lengths(&[Some(1), None, Some(2)], &[], &[Some(1), None, Some(2)], true)]
    #[tokio::test]
    async fn test_finish_judges_the_lists_of_the_whole_fragment(
        #[case] stored_lengths: &[Option<usize>],
        #[case] deleted_offsets: &[u32],
        #[case] new_lengths: &[Option<usize>],
        #[case] lines_up: bool,
        #[values(1, 2, 4)] batch_size: u32,
    ) {
        let stored = list_of_struct_batch("p", stored_lengths);
        let table =
            table_with_deletions(stored, deleted_offsets, LanceFileVersion::V2_2, 1024).await;

        let new_values = list_of_struct_batch("z", new_lengths);
        let (updater, result) = finish_update_in_batches(&table, new_values, batch_size).await;
        if lines_up {
            assert_eq!(result.unwrap().files.len(), 2);
        } else {
            assert_lists_do_not_line_up(result);
            assert_eq!(updater.fragment().metadata().files.len(), 1);
        }
    }

    /// One `list<struct<..>>` column named `s` with the given int32 children, where
    /// each says whether it is nullable. A name with a dot is a child of a struct,
    /// which is null in every item if `null_struct` is set.
    fn list_of_children_batch(
        children: &[(&str, bool)],
        struct_nullable: bool,
        null_struct: bool,
        lengths: &[Option<usize>],
    ) -> RecordBatch {
        let total = lengths.iter().flatten().sum::<usize>();
        let ints = || Arc::new(Int32Array::from_iter_values(0..total as i32)) as ArrayRef;
        let mut fields = Vec::new();
        let mut columns = Vec::new();
        for (name, nullable) in children {
            let (holder, name) = match name.split_once('.') {
                Some((holder, name)) => (Some(holder), name),
                None => (None, *name),
            };
            let field = Field::new(name, DataType::Int32, *nullable);
            let Some(holder) = holder else {
                fields.push(field);
                columns.push(ints());
                continue;
            };
            let nulls = null_struct.then(|| NullBuffer::new_null(total));
            let inner = StructArray::new(Fields::from(vec![field]), vec![ints()], nulls);
            fields.push(Field::new(
                holder,
                inner.data_type().clone(),
                struct_nullable,
            ));
            columns.push(Arc::new(inner));
        }
        let items = StructArray::new(Fields::from(fields), columns, None);
        let valid = lengths.iter().map(Option::is_some).collect::<Vec<_>>();
        let lengths = lengths.iter().map(|length| length.unwrap_or(0));
        list_batch(Arc::new(items), &lengths.collect::<Vec<_>>(), &valid)
    }

    // One side has only null lists, so a read fills its fields with nulls in the
    // items of the other side. It cannot do that for a required field.
    #[rstest]
    #[case::required_stored_field(&[("p", false)], &[("z", true)], true, false, false)]
    #[case::required_stored_field_that_is_not_read(
        &[("o", true), ("p", false)], &[("z", true)], true, false, false
    )]
    #[case::required_new_field(&[("p", true)], &[("z", false)], true, false, false)]
    #[case::required_field_in_a_shared_struct(
        &[("o", true), ("a.x", true)], &[("a.y", false)], true, false, false
    )]
    #[case::shared_struct_is_null(
        &[("o", true), ("a.x", true)], &[("a.y", false)], true, true, true
    )]
    #[case::shared_struct_is_required(
        &[("o", true), ("a.x", true)], &[("a.y", true)], false, false, true
    )]
    #[case::required_field_in_a_struct_of_one_side(
        &[("a.x", false)], &[("z", true)], true, false, true
    )]
    #[case::nullable_fields(&[("p", true)], &[("z", true)], true, false, true)]
    #[tokio::test]
    async fn test_finish_checks_required_fields_beside_null_lists(
        #[case] stored_children: &[(&str, bool)],
        #[case] new_children: &[(&str, bool)],
        #[case] struct_nullable: bool,
        #[case] null_struct: bool,
        #[case] fits: bool,
        #[values(1, 4)] batch_size: u32,
        #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
    ) {
        let stored = |lengths: &[Option<usize>]| {
            list_of_children_batch(stored_children, struct_nullable, null_struct, lengths)
        };
        let new = |lengths: &[Option<usize>]| {
            list_of_children_batch(new_children, struct_nullable, null_struct, lengths)
        };
        let nulls = [None, None];
        let items = [None, Some(1)];
        // A required field needs a value only from the side that has the null lists.
        let stored_needs = stored_children
            .iter()
            .any(|(name, nullable)| !nullable && !name.contains('.'));
        let cases = [
            (stored(&nulls), new(&items), fits || !stored_needs),
            (stored(&items), new(&nulls), fits || stored_needs),
            (stored(&nulls), new(&[None, Some(0)]), true),
            (stored(&items), new(&items), true),
        ];
        for (stored, new_values, fits) in cases {
            let table = table_with_deletions(stored, &[], version, 1024).await;
            let (updater, result) = finish_update_in_batches(&table, new_values, batch_size).await;
            if fits {
                assert_eq!(result.unwrap().files.len(), 2);
            } else {
                assert_lists_do_not_line_up(result);
                assert_eq!(updater.fragment().metadata().files.len(), 1);
            }
        }
    }

    /// A `list<struct<k: list<struct<child: int32>>>>` column named `s` with one
    /// item in each row, whose `k` has the given length.
    fn list_in_list_batch(child: &str, lengths: &[Option<usize>]) -> RecordBatch {
        let k = list_of_struct_batch(child, lengths).column(0).clone();
        let fields = Fields::from(vec![Field::new("k", k.data_type().clone(), true)]);
        let items = StructArray::new(fields, vec![k], None);
        list_batch(
            Arc::new(items),
            &vec![1; lengths.len()],
            &vec![true; lengths.len()],
        )
    }

    // The outer lists always line up here, so the answer is in the lists inside
    // their items.
    #[rstest]
    #[case::same_lengths(&[Some(1), None, Some(2)], true)]
    #[case::items_where_the_stored_list_is_null(&[Some(1), Some(1), Some(2)], false)]
    #[case::one_item_longer(&[Some(1), None, Some(3)], false)]
    #[tokio::test]
    async fn test_finish_judges_a_list_inside_a_stored_list(
        #[case] new_lengths: &[Option<usize>],
        #[case] lines_up: bool,
        #[values(1, 4)] batch_size: u32,
    ) {
        let stored = list_in_list_batch("q", &[Some(1), None, Some(2)]);
        let table = table_with_deletions(stored, &[], LanceFileVersion::V2_2, 1024).await;

        let new_values = list_in_list_batch("z", new_lengths);
        let (updater, result) = finish_update_in_batches(&table, new_values, batch_size).await;
        if lines_up {
            assert_eq!(result.unwrap().files.len(), 2);
            return;
        }
        let msg = result.unwrap_err().to_string();
        assert!(msg.contains("a stored list of `s.k` has length"), "{msg}");
        assert_eq!(updater.fragment().metadata().files.len(), 1);
    }

    /// The same table, which calls `hook` before every read of a data file.
    fn with_read_hook(
        table: &Table,
        hook: impl Fn() -> lance_core::Result<()> + Send + Sync + 'static,
    ) -> Table {
        let mut policy = ProxyBackendPolicy::new();
        policy.set_before_policy(
            "read_hook",
            Arc::new(move |method, path| {
                if method.starts_with("get") && path.as_ref().ends_with(".lance") {
                    hook()?;
                }
                Ok(())
            }),
        );
        let policy = Arc::new(Mutex::new(policy));
        let wrapper: Arc<dyn BackendWrapper> = Arc::new(TestBackendWrapper::new(move |backend| {
            Arc::new(ProxyBackend::new(backend, policy.clone())) as Arc<dyn StorageBackend>
        }));
        table.with_backend_wrappers([wrapper])
    }

    #[tokio::test]
    async fn test_finish_returns_a_failed_read_back_and_removes_the_new_file() {
        let stored = list_of_struct_batch("p", &[Some(2), Some(1)]);
        let table = table_with_deletions(stored, &[], LanceFileVersion::V2_2, 1024).await;

        // Fail every read of a data file once the new values are written.
        let armed = Arc::new(AtomicBool::new(false));
        let fail_reads = armed.clone();
        let table = with_read_hook(&table, move || {
            if fail_reads.load(Ordering::SeqCst) {
                return Err(Error::io("injected read failure"));
            }
            Ok(())
        });
        let data_files = || async {
            let files = table.state.storage.list(Some(&table.data_dir()));
            files.try_collect::<Vec<_>>().await.unwrap().len()
        };

        // The new lists line up, so only the read-back can fail.
        let mut updater = list_updater(&table, 4).await;
        updater.next().await.unwrap().unwrap();
        let new_values = list_of_struct_batch("z", &[Some(2), Some(1)]);
        updater.update(new_values).await.unwrap();
        armed.store(true, Ordering::SeqCst);
        let err = updater.finish().await.unwrap_err();
        armed.store(false, Ordering::SeqCst);

        assert!(!matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains("injected read failure"), "{err}");
        assert_eq!(updater.fragment().metadata().files.len(), 1);
        assert_eq!(data_files().await, 1);
        let again = updater.finish().await.unwrap_err();
        assert!(again.to_string().contains("has already failed"), "{again}");
    }

    /// A column `s` that holds `structs`, one in each row: as it is, in a struct, or
    /// as the one item of a list or a fixed size list.
    fn struct_batch(container: &str, structs: StructArray) -> RecordBatch {
        let rows = structs.len();
        let data_type = structs.data_type().clone();
        let item = Arc::new(Field::new("item", data_type.clone(), true));
        let column: ArrayRef = match container {
            "column" => Arc::new(structs),
            "struct" => {
                let fields = Fields::from(vec![Field::new("a", data_type, true)]);
                Arc::new(StructArray::new(fields, vec![Arc::new(structs)], None))
            }
            "list" => return list_batch(Arc::new(structs), &vec![1; rows], &vec![true; rows]),
            "fixed_size_list" => {
                Arc::new(FixedSizeListArray::new(item, 1, Arc::new(structs), None))
            }
            // The nulls are on the lists and not on their items.
            "null_fixed_size_list" => {
                let (fields, columns, nulls) = structs.into_parts();
                let items = StructArray::new(fields, columns, None);
                Arc::new(FixedSizeListArray::new(item, 1, Arc::new(items), nulls))
            }
            other => panic!("unknown container {other}"),
        };
        batch_of(Field::new("s", column.data_type().clone(), true), column)
    }

    /// Structs with one int32 child, null where `valid` is false.
    fn structs_of(child: &str, nullable: bool, valid: &[bool]) -> StructArray {
        let fields = Fields::from(vec![Field::new(child, DataType::Int32, nullable)]);
        let values = Int32Array::from_iter_values(0..valid.len() as i32);
        let nulls = NullBuffer::from(valid.to_vec());
        StructArray::new(fields, vec![Arc::new(values)], Some(nulls))
    }

    // A read shows a struct that is null in one file and valid in the other, and
    // then has no value for a required child in the first. `refused` is the row that
    // the error names and whether the stored struct is the null one.
    #[rstest]
    #[case::stored_null((false, vec![true, false, true]), (true, vec![true; 3]), &[], Some((1, true)))]
    #[case::new_null((true, vec![true; 3]), (false, vec![true, true, false]), &[], Some((2, false)))]
    #[case::stored_null_everywhere((false, vec![false; 3]), (true, vec![true; 3]), &[], Some((0, true)))]
    #[case::live_null_after_a_deleted_one(
        (false, vec![true, false, false]), (true, vec![true, true]), &[1], Some((2, true))
    )]
    #[case::deleted_null((false, vec![true, false, true]), (true, vec![true, true]), &[1], None)]
    #[case::filler_of_a_deleted_row_is_null(
        (true, vec![true, false, true]), (false, vec![false, true]), &[0], None
    )]
    #[case::nullable_children((true, vec![true, false, true]), (true, vec![false, true, true]), &[], None)]
    #[case::same_nulls((false, vec![true, false, true]), (false, vec![true, false, true]), &[], None)]
    #[case::null_everywhere((false, vec![false; 3]), (false, vec![false; 3]), &[], None)]
    #[case::no_nulls((false, vec![true; 3]), (false, vec![true; 3]), &[], None)]
    #[case::required_child_has_values((false, vec![true; 3]), (true, vec![true, false, true]), &[], None)]
    #[tokio::test]
    async fn test_finish_checks_required_fields_beside_null_structs(
        #[case] (stored_nullable, stored_valid): (bool, Vec<bool>),
        #[case] (new_nullable, new_valid): (bool, Vec<bool>),
        #[case] deleted_offsets: &[u32],
        #[case] refused: Option<(usize, bool)>,
        #[values("column", "struct", "list", "fixed_size_list", "null_fixed_size_list")]
        container: &str,
        #[values(1, 4)] batch_size: u32,
        #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
    ) {
        let stored = struct_batch(container, structs_of("p", stored_nullable, &stored_valid));
        let table = table_with_deletions(stored, deleted_offsets, version, 1024).await;
        let new_values = struct_batch(container, structs_of("z", new_nullable, &new_valid));

        let (updater, result) = finish_update_in_batches(&table, new_values, batch_size).await;

        let Some((row, stored_is_null)) = refused else {
            assert_eq!(result.unwrap().files.len(), 2);
            return;
        };
        let err = result.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert_eq!(updater.fragment().metadata().files.len(), 1);
        let holder = match container {
            "column" => "s",
            "struct" => "s.a",
            _ => "s.item",
        };
        let (side, field, way_out) = if stored_is_null {
            (
                "stored",
                "p",
                format!("or make `{holder}.p` nullable first"),
            )
        } else {
            ("new", "z", "or make it nullable".to_string())
        };
        let msg = err.to_string();
        for part in [
            format!("the {side} struct `{holder}` is null in row {row} of fragment 0"),
            format!("the {side} field `{holder}.{field}` is not nullable"),
            way_out,
        ] {
            assert!(msg.contains(&part), "`{part}` is not in: {msg}");
        }
    }

    // The required field can sit beside any struct above the new one.
    #[tokio::test]
    async fn test_finish_checks_a_required_field_beside_an_outer_struct() {
        let column = |inner: StructArray, sibling: Option<ArrayRef>, valid: &[bool]| {
            let mut fields = vec![Field::new("a", inner.data_type().clone(), true)];
            let mut columns = vec![Arc::new(inner) as ArrayRef];
            if let Some(sibling) = sibling {
                fields.push(Field::new("q.r", sibling.data_type().clone(), false));
                columns.push(sibling);
            }
            let nulls = Some(NullBuffer::from(valid.to_vec()));
            let column = StructArray::new(Fields::from(fields), columns, nulls);
            batch_of(
                Field::new("s", column.data_type().clone(), true),
                Arc::new(column),
            )
        };
        // The sibling is a list, which is not read back.
        let item = Arc::new(Field::new("item", DataType::Int32, true));
        let values = Arc::new(Int32Array::from(vec![1, 2]));
        let offsets = OffsetBuffer::from_lengths([1, 1]);
        let sibling = Arc::new(GenericListArray::<i32>::new(item, offsets, values, None));
        let stored = column(
            structs_of("p", true, &[true; 2]),
            Some(sibling),
            &[true, false],
        );
        let table = table_with_deletions(stored, &[], LanceFileVersion::V2_2, 1024).await;

        let new_structs = || structs_of("z", true, &[true; 2]);
        let (_, result) = finish_update(&table, column(new_structs(), None, &[true; 2])).await;
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("the stored struct `s` is null in row 1"),
            "{msg}"
        );
        assert!(msg.contains("make `s.`q.r`` nullable first"), "{msg}");

        let (_, result) = finish_update(&table, column(new_structs(), None, &[true, false])).await;
        assert_eq!(result.unwrap().files.len(), 2);
    }

    // Both files hold the required struct `sub`, so a null stored struct is no reason to
    // refuse the new values, unless `sub` has a required field of its own. Only `z` needs
    // a check if it does not, and `sub` is then not read back from the new file.
    #[rstest]
    #[tokio::test]
    async fn test_finish_accepts_a_required_struct_that_both_files_hold(
        #[values(true, false)] x_nullable: bool,
        #[values("column", "struct", "list", "fixed_size_list", "null_fixed_size_list")]
        container: &str,
    ) {
        let column =
            |child: &str, child_nullable, sibling: &str, sibling_nullable, valid: &[bool]| {
                let sub = structs_of(child, child_nullable, &[true; 2]);
                let fields = Fields::from(vec![
                    Field::new("sub", sub.data_type().clone(), false),
                    Field::new(sibling, DataType::Int32, sibling_nullable),
                ]);
                let columns: Vec<ArrayRef> =
                    vec![Arc::new(sub), Arc::new(Int32Array::from(vec![5, 6]))];
                let nulls = Some(NullBuffer::from(valid.to_vec()));
                struct_batch(container, StructArray::new(fields, columns, nulls))
            };
        let stored = column("x", x_nullable, "a", true, &[false, true]);
        let table = table_with_deletions(stored, &[], LanceFileVersion::V2_2, 1024).await;

        let (_, result) = finish_update(&table, column("y", true, "z", false, &[true; 2])).await;
        if x_nullable {
            assert_eq!(result.unwrap().files.len(), 2);
        } else {
            let msg = result.unwrap_err().to_string();
            assert!(msg.contains("is null in row 0 of fragment 0"), "{msg}");
            assert!(msg.contains("sub.x` nullable first"), "{msg}");
        }
    }

    // The stored side is read back 64 rows at a time and the new one, with about 1 KiB
    // in each row, in smaller batches. Row 3 is deleted and has the same mismatch.
    #[rstest]
    #[case::null_beside_the_stored_null(false)]
    #[case::value_beside_the_stored_null(true)]
    #[tokio::test]
    async fn test_finish_checks_structs_read_back_in_other_batches(#[case] refused: bool) {
        const ROWS: usize = 150;
        let stored_valid = (0..ROWS).map(|row| row != 3 && row != 140);
        let stored = structs_of("p", false, &stored_valid.collect::<Vec<_>>());
        let stored = struct_batch("column", stored);
        let mut table = table_with_deletions(stored, &[3], LanceFileVersion::V2_2, 1024).await;
        let options = lance_file::reader::FileReaderOptions {
            batch_size_bytes: Some(4096),
            ..Default::default()
        };
        table.state.file_reader_options = Some(Arc::new(options));

        let words = (0..ROWS - 1).map(|row| format!("{row:04}").repeat(256));
        let words = Arc::new(arrow_array::StringArray::from_iter_values(words));
        let fields = Fields::from(vec![Field::new("z", DataType::Utf8, true)]);
        // One row before row 140 is deleted.
        let valid = (0..ROWS - 1).map(|row| refused || row != 139);
        let nulls = NullBuffer::from(valid.collect::<Vec<_>>());
        let new_values = struct_batch("column", StructArray::new(fields, vec![words], Some(nulls)));

        let (_, result) = finish_update_in_batches(&table, new_values, 64).await;
        if refused {
            let msg = result.unwrap_err().to_string();
            assert!(msg.contains("is null in row 140 of fragment 0"), "{msg}");
        } else {
            assert_eq!(result.unwrap().files.len(), 2);
        }
    }

    // Adding a child reads nothing back unless a required field can lack a value.
    #[rstest]
    #[case::nullable_children(true, true, true, false)]
    #[case::stored_struct_cannot_be_null(false, false, true, false)]
    #[case::required_stored_child(true, false, true, true)]
    #[case::required_new_child(true, true, false, true)]
    #[case::non_nullable_struct_required_new_child(false, true, false, false)]
    #[tokio::test]
    async fn test_finish_reads_back_only_for_required_fields(
        #[case] struct_nullable: bool,
        #[case] stored_nullable: bool,
        #[case] new_nullable: bool,
        #[case] reads_back: bool,
    ) {
        let batch = |child: &str, nullable: bool| {
            let fields = Fields::from(vec![Field::new(child, DataType::Int32, nullable)]);
            let values = Arc::new(Int32Array::from(vec![1, 2]));
            let structs = StructArray::new(fields, vec![values], None);
            let field = Field::new("s", structs.data_type().clone(), struct_nullable);
            batch_of(field, Arc::new(structs))
        };
        let stored = batch("p", stored_nullable);
        let table = table_with_deletions(stored, &[], LanceFileVersion::V2_2, 1024).await;
        let reads = Arc::new(AtomicUsize::new(0));
        let counter = reads.clone();
        let table = with_read_hook(&table, move || {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(())
        });

        let mut updater = list_updater(&table, 4).await;
        updater.next().await.unwrap().unwrap();
        updater.update(batch("z", new_nullable)).await.unwrap();
        assert!(updater.next().await.unwrap().is_none());
        let before = reads.load(Ordering::SeqCst);
        let fragment = updater.finish().await.unwrap();

        assert_eq!(fragment.files.len(), 2);
        let added = reads.load(Ordering::SeqCst) - before;
        assert_eq!(added > 0, reads_back, "{added} reads");
    }

    #[tokio::test]
    async fn test_finish_accepts_items_hidden_under_a_null_list() {
        let stored = list_of_struct_batch("p", &[Some(2), Some(1), Some(0), None]);
        let table = table_with_deletions(stored, &[], LanceFileVersion::V2_2, 1024).await;
        // The last list is null and still spans three items, which a read drops.
        let new_values = list_batch(
            Arc::new(struct_of_ints("z", 6)),
            &[2, 1, 0, 3],
            &[true, true, true, false],
        );
        check_added_child(&table, new_values, true).await;
    }

    // Two stored files hold children of the same list. The first holds only null
    // lists, which line up with anything, so the second has to be read as well.
    #[rstest]
    #[case::same_lengths(&[Some(1), Some(1)], true)]
    #[case::one_item_longer(&[Some(1), Some(2)], false)]
    #[tokio::test]
    async fn test_finish_checks_every_stored_file_of_the_list(
        #[case] new_lengths: &[Option<usize>],
        #[case] lines_up: bool,
    ) {
        let stored = list_of_struct_batch("p", &[None, None]);
        let table = table_with_deletions(stored, &[], LanceFileVersion::V2_2, 1024).await;
        // The first child with real lists is taken as it is.
        let (updater, fragment) =
            finish_update(&table, list_of_struct_batch("q", &[Some(1), Some(1)])).await;
        let fragment = fragment.unwrap();
        assert_eq!(fragment.files.len(), 2);
        let table = commit_merge(&table, fragment, updater.schema().unwrap().clone()).await;

        check_added_child(&table, list_of_struct_batch("z", new_lengths), lines_up).await;
    }

    // `s` is a list of structs with an int `m` and a list `k`. The fragment has a
    // file for `m` and none for `k`, so only `m` carries the lengths of `s`.
    #[rstest]
    #[case::same_lengths(&[2, 1], true)]
    #[case::other_lengths(&[1, 2], false)]
    #[tokio::test]
    async fn test_finish_checks_an_outer_list_when_the_inner_list_has_no_file(
        #[case] new_lengths: &[usize],
        #[case] lines_up: bool,
    ) {
        let inner_item = |child: &str| {
            let fields = Fields::from(vec![Field::new(child, DataType::Int32, true)]);
            Arc::new(Field::new("item", DataType::Struct(fields), true))
        };
        let k_of = |child: &str| Field::new("k", DataType::List(inner_item(child)), true);

        let stored = list_of_struct_batch("m", &[Some(2), Some(1)]);
        let table = table_with_deletions(stored, &[], LanceFileVersion::V2_2, 1024).await;
        // Add `s.k`, a list of `struct<p>`, to the schema alone.
        let outer_item = Field::new(
            "item",
            DataType::Struct(Fields::from(vec![k_of("p")])),
            true,
        );
        let with_k = Schema::new(vec![Field::new(
            "s",
            DataType::List(Arc::new(outer_item)),
            true,
        )]);
        let mut schema = table.schema().merge(&with_k).unwrap();
        schema
            .try_set_field_id(table.schema().max_field_id())
            .unwrap();
        let fragment = table.get_fragment(0).unwrap().metadata().clone();
        let table = commit_merge(&table, fragment, schema).await;

        // Every item of the new `s` has a list `k` of one `struct<z>`.
        let items = new_lengths.iter().sum::<usize>();
        let k = GenericListArray::<i32>::new(
            inner_item("z"),
            OffsetBuffer::from_lengths(vec![1; items]),
            Arc::new(struct_of_ints("z", items)),
            None,
        );
        let outer_items = StructArray::new(Fields::from(vec![k_of("z")]), vec![Arc::new(k)], None);
        let new_values = list_batch(
            Arc::new(outer_items),
            new_lengths,
            &vec![true; new_lengths.len()],
        );
        check_added_child(&table, new_values, lines_up).await;
    }

    // These adds work without the check, so it has to let them through: a child
    // that is not nullable, and a file version other than the one the tests use.
    #[rstest]
    #[case::required_child(LanceFileVersion::V2_2, false)]
    #[case::version_2_3(LanceFileVersion::V2_3, true)]
    #[tokio::test]
    async fn test_finish_accepts_children_that_line_up(
        #[case] version: LanceFileVersion,
        #[case] nullable: bool,
    ) {
        let stored = list_of_struct_batch("p", &[Some(2), Some(1), Some(0), None]);
        let table = table_with_deletions(stored, &[2], version, 1024).await;

        let fields = Fields::from(vec![Field::new("z", DataType::Int32, nullable)]);
        let values = Arc::new(Int32Array::from(vec![7, 8, 9]));
        let items = StructArray::new(fields, vec![values], None);
        let new_values = list_batch(Arc::new(items), &[2, 1, 0], &[true, true, false]);
        check_added_child(&table, new_values, true).await;
    }

    // A cast writes a child again under a new field id, and the schema it then
    // publishes no longer has the old one. The stored lists are still the ones to
    // line up with. A stored side that is read without the old child goes wrong
    // in two ways: beside a sibling in the same file a required child cannot be
    // merged, and alone it reads as null in every row, which lines up with anything.
    #[rstest]
    #[case::same_lengths(&[2, 0], true)]
    #[case::other_lengths(&[1, 1], false)]
    #[tokio::test]
    async fn test_finish_checks_a_child_written_again_under_a_new_id(
        #[case] new_lengths: &[usize],
        #[case] lines_up: bool,
        #[values(false, true)] with_sibling: bool,
        #[values(1, 4)] batch_size: u32,
    ) {
        let lists_of_required = |children: &[&str], lengths: &[usize]| {
            let items = lengths.iter().sum::<usize>() as i32;
            let (fields, values): (Vec<_>, Vec<_>) = children
                .iter()
                .map(|child| {
                    let values = Arc::new(Int32Array::from_iter_values(0..items)) as ArrayRef;
                    (Field::new(*child, DataType::Int32, false), values)
                })
                .unzip();
            let items = StructArray::new(Fields::from(fields), values, None);
            list_batch(Arc::new(items), lengths, &vec![true; lengths.len()])
        };
        // The stored lists have 2, 1 and 0 items, and the row in the middle is deleted.
        let stored_children: &[&str] = if with_sibling { &["p", "q"] } else { &["p"] };
        let stored = lists_of_required(stored_children, &[2, 1, 0]);
        let table = table_with_deletions(stored, &[1], LanceFileVersion::V2_2, 1024).await;

        let mut final_schema = table.schema().clone();
        let old_id = final_schema.field("s.item.p").unwrap().id;
        let new_id = final_schema.max_field_id().unwrap() + 1;
        final_schema.mut_field_by_id(old_id).unwrap().id = new_id;
        let write_schema = final_schema.project_by_ids(&[new_id], true);

        let schemas = Some((write_schema, final_schema));
        let updater = list_updater_with_schemas(&table, batch_size, schemas).await;
        let new_values = lists_of_required(&["p"], new_lengths);
        let (_, result) = finish_updater(updater, new_values).await;
        if lines_up {
            assert_eq!(result.unwrap().files.len(), 2);
        } else {
            assert_lists_do_not_line_up(result);
        }
    }

    // The two sides are read back by two readers, which need not cut the rows into
    // the same batches. A reader cuts a list over a dictionary with more values
    // than its keys can count into small batches of its own, and a byte target
    // cuts wide values short.
    // The deleted rows then fall anywhere in the batches of either side.
    #[rstest]
    #[case::same_lengths(1, true)]
    #[case::other_lengths(2, false)]
    #[tokio::test]
    async fn test_finish_checks_sides_read_back_in_other_batches(
        #[case] odd_length: usize,
        #[case] lines_up: bool,
        #[values(false, true)] byte_target: bool,
        #[values("two_rows", "every_other_row", "batch_edges")] deleted: &str,
    ) {
        const ROWS: u32 = 150;
        const BATCH: u32 = 64;
        // The stored side is read back this many rows at a time. The dictionary
        // gets the fragment as one batch: `Updater::update` cannot yet keep a row
        // of such a list to fill deleted rows of a later batch.
        let batch_size = if byte_target { BATCH } else { 1024 };
        // The deleted rows, and a live row beside them for the list of another length.
        let (deleted, odd_row): (Vec<u32>, u32) = match deleted {
            "two_rows" => (vec![3, 140], 141),
            "every_other_row" => ((1..ROWS).step_by(2).collect(), 74),
            // The first and the last row of a batch, a whole batch, and the last row.
            _ => {
                let whole_batch = BATCH..2 * BATCH;
                let edges = [0, BATCH - 1].into_iter().chain(whole_batch);
                (edges.chain([ROWS - 1]).collect(), 2 * BATCH)
            }
        };
        // Every stored list has one item.
        let stored = list_of_struct_batch("p", &[Some(1); ROWS as usize]);
        let mut table = table_with_deletions(stored, &deleted, LanceFileVersion::V2_2, 1024).await;
        if byte_target {
            let options = lance_file::reader::FileReaderOptions {
                batch_size_bytes: Some(4096),
                ..Default::default()
            };
            table.state.file_reader_options = Some(Arc::new(options));
        }

        let lengths = (0..ROWS)
            .filter(|row| !deleted.contains(row))
            .map(|row| if row == odd_row { odd_length } else { 1 })
            .collect::<Vec<_>>();
        let items = lengths.iter().sum::<usize>();
        let values: ArrayRef = if byte_target {
            // About 1 KiB an item, beside 4 bytes an item on the stored side.
            Arc::new(arrow_array::StringArray::from_iter_values(
                (0..items).map(|item| format!("{item:04}").repeat(256)),
            ))
        } else {
            // 130 values under keys that count to 127.
            let keys =
                arrow_array::Int8Array::from_iter_values((0..items).map(|i| (i % 100) as i8));
            let words =
                arrow_array::StringArray::from_iter_values((0..130).map(|i| format!("v{i}")));
            Arc::new(arrow_array::DictionaryArray::new(keys, Arc::new(words)))
        };
        let fields = Fields::from(vec![Field::new("z", values.data_type().clone(), true)]);
        let items = StructArray::new(fields, vec![values], None);
        let new_values = list_batch(Arc::new(items), &lengths, &vec![true; lengths.len()]);

        let (_, result) = finish_update_in_batches(&table, new_values, batch_size).await;
        if lines_up {
            assert_eq!(result.unwrap().files.len(), 2);
        } else {
            assert_lists_do_not_line_up(result);
        }
    }

    // `s` is in the schema and in no data file, so its first child has no stored
    // lists to line up with.
    #[tokio::test]
    async fn test_finish_accepts_the_first_child_of_a_list_without_a_file() {
        let table = int_table_with_deletions(2, &[], LanceFileVersion::V2_2, 1024).await;
        let item = |child: &str| {
            let fields = Fields::from(vec![Field::new(child, DataType::Int32, true)]);
            Arc::new(Field::new("item", DataType::Struct(fields), true))
        };
        let with_s = Schema::new(vec![Field::new("s", DataType::List(item("p")), true)]);
        let mut schema = table.schema().merge(&with_s).unwrap();
        schema
            .try_set_field_id(table.schema().max_field_id())
            .unwrap();
        let fragment = table.get_fragment(0).unwrap().metadata().clone();
        let table = commit_merge(&table, fragment, schema).await;

        check_added_child(&table, list_of_struct_batch("z", &[Some(1), Some(2)]), true).await;
    }

    // A packed struct is stored under its own field id, not under its children's.
    #[rstest]
    #[case::same_lengths(&[Some(2), Some(1)], true)]
    #[case::other_lengths(&[Some(1), Some(2)], false)]
    #[tokio::test]
    async fn test_finish_checks_a_stored_list_of_packed_structs(
        #[case] new_lengths: &[Option<usize>],
        #[case] lines_up: bool,
    ) {
        let ints =
            |rows: i32| Arc::new(Int32Array::from((0..rows).collect::<Vec<_>>())) as ArrayRef;
        let pair = Fields::from(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]);
        let packed = Field::new("pk", DataType::Struct(pair.clone()), false)
            .with_metadata(HashMap::from([("packed".to_string(), "true".to_string())]));
        let items = StructArray::new(
            Fields::from(vec![packed]),
            vec![Arc::new(StructArray::new(
                pair,
                vec![ints(3), ints(3)],
                None,
            ))],
            None,
        );
        let stored = list_batch(Arc::new(items), &[2, 1], &[true, true]);
        let table = table_with_deletions(stored, &[], LanceFileVersion::V2_2, 1024).await;

        check_added_child(&table, list_of_struct_batch("z", new_lengths), lines_up).await;
    }

    #[test]
    fn test_new_children_takes_one_leaf_of_each_field_a_read_may_not_merge() {
        let struct_of = |children: Vec<Field>| DataType::Struct(Fields::from(children));
        let list_of = |children: Vec<Field>| {
            DataType::List(Arc::new(Field::new("item", struct_of(children), true)))
        };
        let int = |name: &str| Field::new(name, DataType::Int32, true);
        let schema_of = |fields: Vec<Field>| LanceSchema::try_from(&Schema::new(fields)).unwrap();
        let required = |name: &str| Field::new(name, DataType::Int32, false);
        // A required field beside a struct with the given children.
        let strict = |children| vec![required("sa"), Field::new("sm", struct_of(children), true)];

        let stored = schema_of(vec![
            Field::new(
                "lists",
                list_of(vec![
                    int("p"),
                    int("q"),
                    Field::new("m", struct_of(vec![int("r"), int("t")]), true),
                ]),
                true,
            ),
            Field::new("plain", struct_of(vec![int("a")]), true),
            Field::new("strict", struct_of(strict(vec![int("sb")])), true),
            Field::new("firm", struct_of(vec![required("fa")]), false),
            int("id"),
        ]);
        let added = Schema::new(vec![
            Field::new(
                "lists",
                list_of(vec![
                    int("z"),
                    Field::new("n", struct_of(vec![int("x"), int("y")]), true),
                    Field::new("m", struct_of(vec![int("w")]), true),
                ]),
                true,
            ),
            Field::new("plain", struct_of(vec![int("b"), required("c2")]), true),
            Field::new(
                "strict",
                struct_of(vec![Field::new("sm", struct_of(vec![int("sz")]), true)]),
                true,
            ),
            Field::new("firm", struct_of(vec![int("fz"), required("fr")]), false),
            Field::new("fresh", list_of(vec![int("c")]), true),
        ]);
        let mut merged = stored.merge(&added).unwrap();
        merged.try_set_field_id(stored.max_field_id()).unwrap();
        let write_schema = merged
            .project_by_schema(
                &added,
                lance_core::datatypes::OnMissing::Error,
                lance_core::datatypes::OnTypeMismatch::Error,
            )
            .unwrap();
        let id_of = |name: &str| {
            let field = merged.fields_pre_order().find(|field| field.name == name);
            field.unwrap().id
        };

        // `lists.z`, `lists.n` and `lists.m.w` sit below a stored list, the last one
        // in a struct of its own. `plain.c2` is required, and `strict.sa` has no value
        // where only the new `strict` is valid. `plain.b` and the stored fields beside
        // it are nullable, `firm` is never null in either file, and a new top-level list
        // has nothing to line up with.
        let (stored_leaf_ids, leaf_ids, columns) = new_children(&write_schema, &stored);
        let ids_of = |names: &[&str]| names.iter().map(|name| id_of(name)).collect::<Vec<_>>();
        assert_eq!(stored_leaf_ids, ids_of(&["p", "r", "a", "sb"]));
        assert_eq!(leaf_ids, ids_of(&["z", "x", "w", "c2", "sz"]));
        assert_eq!(
            columns,
            ["column `lists`", "column `plain`", "column `strict`"]
        );
    }

    #[rstest]
    #[case::update(false)]
    #[case::bounded_chunks(true)]
    #[tokio::test]
    async fn test_update_batches_rejects_nested_struct_child_name_drift(#[case] bounded: bool) {
        let table = int_table_with_deletions(4, &[], LanceFileVersion::V2_2, 1024).await;
        let fragment = table.get_fragment(0).unwrap();
        let mut updater = fragment
            .updater_with_version::<&str>(
                None,
                None,
                Some(2),
                None,
                ConcreteFileVersion::V2_2,
                || 1024,
                FragReadConfig::default(),
            )
            .await
            .unwrap();

        let batch = |name| {
            let fields = Fields::from(vec![Field::new(name, DataType::Int32, false)]);
            batch_of(
                Field::new("s", DataType::Struct(fields.clone()), false),
                Arc::new(StructArray::new(
                    fields,
                    vec![Arc::new(Int32Array::from(vec![1, 2]))],
                    None,
                )),
            )
        };

        assert_eq!(updater.next().await.unwrap().unwrap().num_rows(), 2);
        let budget = 1024 * 1024;
        if bounded {
            updater
                .write_batch_chunk_bounded(batch("x"), budget)
                .await
                .unwrap();
            updater.finish_batch_chunks(budget).await.unwrap();
        } else {
            updater.update(batch("x")).await.unwrap();
        }

        assert_eq!(updater.next().await.unwrap().unwrap().num_rows(), 2);
        let row_id = updater.deletion_restorer.current_row_id;
        let err = if bounded {
            updater.write_batch_chunk_bounded(batch("y"), budget).await
        } else {
            updater.update(batch("y")).await
        }
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string()
                .contains("output batch schema does not match write schema"),
            "{err}"
        );
        assert_eq!(updater.deletion_restorer.current_row_id, row_id);
    }
}
