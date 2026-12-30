// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_schema::{DataType, Field as ArrowField};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt, future, stream};
use lance_arrow::RecordBatchExt;
use lance_arrow::json::convert_lance_json_to_arrow;
use lance_core::datatypes::{OnMissing, OnTypeMismatch, Schema};
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{
    Error, ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID, ROW_LAST_UPDATED_AT_VERSION, ROW_OFFSET,
    Result, is_system_column,
};
use lance_file::reader::FileReaderOptions;
use lance_file::version::ConcreteFileVersion;
use lance_io::read_budget::ReadMemoryBudget;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Path;
use lance_table::format::{BasePath, Fragment, Manifest};
use lance_table::rowids::{FragmentRowOffset, compute_row_offset_array};
use roaring::RoaringBitmap;

use crate::base::TableStorage;
use crate::fragment::{BaseSchedulers, FragReadConfig, FragmentOpenCache, FragmentReader};
use crate::io::deletion::read_deletion_file_from_storage;
use crate::{Table, TableView};

const DEFAULT_SCAN_BATCH_SIZE: u32 = 1024;

/// Schema and base-path anchor preserving [`FragmentOpenCache`] identity without
/// cloning `Schema` on the `TableView` path, while allowing standalone readers
/// to supply an `Arc<Schema>` without a `Manifest`.
#[derive(Clone, Debug)]
pub enum ReadMetadata {
    Manifest(Arc<Manifest>),
    Standalone {
        schema: Arc<Schema>,
        base_paths: Arc<HashMap<u32, BasePath>>,
    },
}

impl ReadMetadata {
    pub(crate) fn schema(&self) -> &Schema {
        match self {
            Self::Manifest(manifest) => &manifest.schema,
            Self::Standalone { schema, .. } => schema.as_ref(),
        }
    }

    pub(crate) fn base_paths(&self) -> &HashMap<u32, BasePath> {
        match self {
            Self::Manifest(manifest) => &manifest.base_paths,
            Self::Standalone { base_paths, .. } => base_paths.as_ref(),
        }
    }

    pub(crate) fn same_identity(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Manifest(a), Self::Manifest(b)) => Arc::ptr_eq(a, b),
            (
                Self::Standalone {
                    schema: schema_a,
                    base_paths: bases_a,
                },
                Self::Standalone {
                    schema: schema_b,
                    base_paths: bases_b,
                },
            ) => Arc::ptr_eq(schema_a, schema_b) && Arc::ptr_eq(bases_a, bases_b),
            _ => false,
        }
    }
}

/// Commit-free metadata and storage bindings retained by a reader for its
/// lifetime, including deferred row-ID, version, and overlay reads.
///
/// Holds no [`CommitHandler`](lance_table::io::commit::CommitHandler), branch/tag
/// refs, [`TableSession`](crate::TableSession), or [`Table`] handle.
#[derive(Clone, Debug)]
pub struct FragmentReadContext {
    storage: Arc<TableStorage>,
    metadata: ReadMetadata,
    version: u64,
    uses_stable_row_ids: bool,
    trust_physical_rows: bool,
    data_storage_format: ConcreteFileVersion,
    manifest_path: Path,
    file_reader_options: Option<Arc<FileReaderOptions>>,
    read_budget: Option<Arc<ReadMemoryBudget>>,
}

/// Options for [`scan_fragments`].
#[derive(Clone, Debug)]
pub struct ScanOptions {
    /// Maximum number of rows per output batch. Defaults to `1024`.
    pub batch_size: u32,
    /// Maximum number of fragments opened concurrently. Defaults to `storage.storage.io_parallelism()`.
    pub fragment_readahead: Option<usize>,
    /// Optional zero-based logical row range across the supplied fragments.
    pub range: Option<Range<u64>>,
    /// When true, deleted rows are not filtered out.
    pub ignore_deletions: bool,
    /// When true, deleted rows are retained with null values (requires `_rowid` or `_rowaddr`).
    pub make_deletions_null: bool,
    /// Optional I/O stats recorder attributed to data-file reads.
    pub io_stats: Option<Arc<dyn IoStatsRecorder>>,
    /// Optional file-reader options overriding the read context default.
    pub file_reader_options: Option<FileReaderOptions>,
    /// Optional I/O buffer size used by the shared scan schedulers.
    pub io_buffer_size: Option<u64>,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            batch_size: DEFAULT_SCAN_BATCH_SIZE,
            fragment_readahead: None,
            range: None,
            ignore_deletions: false,
            make_deletions_null: false,
            io_stats: None,
            file_reader_options: None,
            io_buffer_size: None,
        }
    }
}

impl FragmentReadContext {
    /// Construct a commit-free read context from [`TableStorage`] and explicit
    /// table metadata without opening a [`Table`] or [`Manifest`].
    pub fn new(
        storage: Arc<TableStorage>,
        schema: Arc<Schema>,
        base_paths: Arc<HashMap<u32, BasePath>>,
        version: u64,
        uses_stable_row_ids: bool,
        trust_physical_rows: bool,
        data_storage_format: ConcreteFileVersion,
    ) -> Self {
        let manifest_path = storage.base.clone();
        Self {
            storage,
            metadata: ReadMetadata::Standalone { schema, base_paths },
            version,
            uses_stable_row_ids,
            trust_physical_rows,
            data_storage_format,
            manifest_path,
            file_reader_options: None,
            read_budget: None,
        }
    }

    /// Construct a commit-free read context from [`TableStorage`] and a loaded
    /// [`Manifest`], without a [`Table`], [`Refs`](crate::refs::Refs), or
    /// [`CommitHandler`](lance_table::io::commit::CommitHandler).
    pub fn from_manifest(storage: Arc<TableStorage>, manifest: Arc<Manifest>) -> Self {
        let manifest_path = storage.base.clone();
        let version = manifest.version;
        let uses_stable_row_ids = manifest.uses_stable_row_ids();
        let trust_physical_rows = manifest.writer_version.is_some();
        let data_storage_format = manifest.data_storage_format.lance_file_format();
        Self {
            storage,
            metadata: ReadMetadata::Manifest(manifest),
            version,
            uses_stable_row_ids,
            trust_physical_rows,
            data_storage_format,
            manifest_path,
            file_reader_options: None,
            read_budget: None,
        }
    }

    /// The same context, reading through `schema` in place of the table's schema.
    ///
    /// A data file that is not committed yet holds fields the table's schema does
    /// not have, and a reader only opens a file for fields its context knows.
    pub(crate) fn with_schema(&self, schema: Arc<Schema>) -> Self {
        let mut context = self.clone();
        context.metadata = ReadMetadata::Standalone {
            schema,
            base_paths: Arc::new(self.base_paths().clone()),
        };
        context
    }

    pub(crate) fn without_metadata_cache(&self) -> Self {
        let mut context = self.clone();
        Arc::make_mut(&mut context.storage).metadata_cache =
            Arc::new(crate::caches::DSMetadataCache::no_cache());
        context
    }

    pub fn storage(&self) -> &Arc<TableStorage> {
        &self.storage
    }

    pub fn schema(&self) -> &Schema {
        self.metadata.schema()
    }

    pub fn base_paths(&self) -> &HashMap<u32, BasePath> {
        self.metadata.base_paths()
    }

    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn uses_stable_row_ids(&self) -> bool {
        self.uses_stable_row_ids
    }

    pub(crate) fn data_storage_format(&self) -> ConcreteFileVersion {
        self.data_storage_format
    }

    pub(crate) fn manifest_path(&self) -> &Path {
        &self.manifest_path
    }

    pub(crate) fn file_reader_options(&self) -> Option<&Arc<FileReaderOptions>> {
        self.file_reader_options.as_ref()
    }

    pub(crate) fn read_budget(&self) -> Option<&Arc<ReadMemoryBudget>> {
        self.read_budget.as_ref()
    }

    pub(crate) fn metadata(&self) -> &ReadMetadata {
        &self.metadata
    }

    /// Return `fragment.physical_rows` when writer metadata for this version is trustworthy.
    pub fn trusted_physical_rows(&self, fragment: &Fragment) -> Option<usize> {
        self.trust_physical_rows
            .then_some(fragment.physical_rows)
            .flatten()
    }

    /// Read and cache the deletion vector for `fragment`, if any.
    pub async fn get_deletion_vector(
        &self,
        fragment: &Fragment,
    ) -> Result<Option<Arc<DeletionVector>>> {
        let Some(deletion_file) = fragment.deletion_file.as_ref() else {
            return Ok(None);
        };
        let dv = read_deletion_file_from_storage(
            &self.storage,
            fragment.id,
            deletion_file,
            self.base_paths(),
        )
        .await?;
        Ok(Some(dv))
    }

    /// Count deleted rows in `fragment`, falling back to reading its deletion vector when needed.
    pub async fn count_deletions(&self, fragment: &Fragment) -> Result<usize> {
        Ok(self.deletion_count(fragment).await?.0)
    }

    async fn deletion_count(
        &self,
        fragment: &Fragment,
    ) -> Result<(usize, Option<Arc<DeletionVector>>)> {
        if let Some(count) = fragment
            .deletion_file
            .as_ref()
            .and_then(|file| file.num_deleted_rows)
        {
            return Ok((count, None));
        }
        let dv = self.get_deletion_vector(fragment).await?;
        Ok((dv.as_ref().map_or(0, |dv| dv.len()), dv))
    }

    /// Count physical rows in `fragment`, falling back to a data file when cached counts are untrusted.
    pub async fn physical_rows(&self, fragment: &Fragment) -> Result<usize> {
        if let Some(physical_rows) = self.trusted_physical_rows(fragment) {
            return Ok(physical_rows);
        }

        if fragment.files.is_empty() {
            return Err(Error::not_found(format!(
                "Fragment {} does not contain any data",
                fragment.id
            )));
        }

        let some_file = &fragment.files[0];
        let reader = self
            .open_reader(fragment, some_file, None, &FragReadConfig::default(), None)
            .await?
            .ok_or_else(|| {
                Error::internal(format!(
                    "The data file {} did not have any fields contained in the dataset schema",
                    some_file.path
                ))
            })?;

        Ok(reader.len() as usize)
    }

    /// Count live rows (`physical_rows - deleted_rows`) in `fragment`.
    pub async fn live_rows(&self, fragment: &Fragment) -> Result<usize> {
        Ok(self.live_rows_with_deletions(fragment).await?.0)
    }

    // Return any deletion vector loaded to recover a missing count.
    pub(crate) async fn live_rows_with_deletions(
        &self,
        fragment: &Fragment,
    ) -> Result<(usize, Option<Arc<DeletionVector>>)> {
        let (physical_rows, (deleted_rows, dv)) =
            future::try_join(self.physical_rows(fragment), self.deletion_count(fragment)).await?;
        let live_rows = physical_rows.checked_sub(deleted_rows).ok_or_else(|| {
            Error::corrupt_file(
                self.manifest_path.clone(),
                format!(
                    "Fragment {} has {deleted_rows} deleted rows but only {physical_rows} physical rows",
                    fragment.id
                ),
            )
        })?;
        Ok((live_rows, dv))
    }

    /// Compute starting logical offsets and deletion vectors across `fragments` in order.
    pub async fn fragment_row_offsets(
        &self,
        fragments: &[Fragment],
    ) -> Result<HashMap<u32, FragmentRowOffset>> {
        self.fragment_row_offsets_for(fragments, None).await
    }

    /// Like [`Self::fragment_row_offsets`], but only `fragment_ids` need deletion vectors.
    pub(crate) async fn fragment_row_offsets_for(
        &self,
        fragments: &[Fragment],
        fragment_ids: Option<&RoaringBitmap>,
    ) -> Result<HashMap<u32, FragmentRowOffset>> {
        let mut io_indices = Vec::new();
        for (idx, fragment) in fragments.iter().enumerate() {
            let wants_deletions = fragment_ids.is_none_or(|ids| ids.contains(fragment.id as u32));
            let can_skip_io = (fragment.deletion_file.is_none() || !wants_deletions)
                && self
                    .trusted_physical_rows(fragment)
                    .and_then(|_| fragment.num_rows())
                    .is_some();
            if !can_skip_io {
                io_indices.push(idx);
            }
        }

        let mut loaded = HashMap::with_capacity(io_indices.len());
        if !io_indices.is_empty() {
            // Deletion reads can run concurrently, while cumulative offsets are
            // computed in fragment order below.
            let mut infos = stream::iter(io_indices)
                .map(|idx| {
                    let fragment = &fragments[idx];
                    async move {
                        let deletion_vector = self.get_deletion_vector(fragment).await?;
                        let num_rows = self.live_rows(fragment).await?;
                        Ok::<_, Error>((idx, deletion_vector, num_rows))
                    }
                })
                .buffer_unordered(self.storage.storage.io_parallelism());
            while let Some((idx, deletion_vector, num_rows)) = infos.try_next().await? {
                loaded.insert(idx, (deletion_vector, num_rows));
            }
        }

        let mut offsets = HashMap::with_capacity(fragments.len());
        let mut row_offset = 0;
        for (idx, fragment) in fragments.iter().enumerate() {
            let (deletion_vector, num_rows) = match loaded.remove(&idx) {
                Some(entry) => entry,
                None => (None, fragment.num_rows().unwrap_or_default()),
            };
            offsets.insert(
                fragment.id as u32,
                FragmentRowOffset {
                    row_offset,
                    deletion_vector,
                },
            );
            row_offset += num_rows as u64;
        }
        Ok(offsets)
    }
}

async fn plan_fragment_ranges(
    ctx: &FragmentReadContext,
    fragments: Vec<Fragment>,
    range: Option<&Range<u64>>,
    ignore_deletions: bool,
) -> Result<Vec<(Fragment, Option<Range<u32>>)>> {
    let Some(range) = range else {
        return Ok(fragments.into_iter().map(|frag| (frag, None)).collect());
    };
    let mut rows_to_skip = range.start;
    let mut rows_to_take = range.end - range.start;
    let mut selected = Vec::new();
    for fragment in fragments {
        if rows_to_take == 0 {
            break;
        }
        let frag_rows = if ignore_deletions {
            ctx.physical_rows(&fragment).await? as u64
        } else {
            ctx.live_rows(&fragment).await? as u64
        };
        if rows_to_skip >= frag_rows {
            rows_to_skip -= frag_rows;
            continue;
        }
        let rows_in_frag = (frag_rows - rows_to_skip).min(rows_to_take);
        let frag_range = rows_to_skip as u32..(rows_to_skip + rows_in_frag) as u32;
        selected.push((fragment, Some(frag_range)));
        rows_to_skip = 0;
        rows_to_take -= rows_in_frag;
    }
    Ok(selected)
}

/// Stream projected batches across `fragments` directly from storage and context
/// metadata, resolving deletion vectors, overlays, and requested system columns
/// (`_rowid`, `_rowaddr`, `_rowoffset`, `_row_created_at_version`,
/// `_row_last_updated_at_version`) without [`Table`], `CommitHandler`, or DataFusion.
///
/// When `_rowoffset` is projected on a manifest-backed context, offsets accumulate
/// in table order across the manifest's fragments (not only the scanned subset).
/// On a standalone context without a manifest, `_rowoffset` accumulates across the
/// supplied fragments in order.
pub async fn scan_fragments(
    ctx: &FragmentReadContext,
    fragments: Vec<Fragment>,
    projection: &Schema,
    options: ScanOptions,
) -> Result<BoxStream<'static, Result<RecordBatch>>> {
    if options.batch_size == 0 {
        return Err(Error::invalid_input(
            "ScanOptions::batch_size must be positive",
        ));
    }
    ctx.storage().validate_base_paths(ctx.base_paths())?;

    let mut with_row_id = false;
    let mut with_row_address = false;
    let mut with_row_offset = false;
    let mut with_row_created_at_version = false;
    let mut with_row_last_updated_at_version = false;
    let mut data_fields = Vec::with_capacity(projection.fields.len());
    let mut requested_columns = Vec::with_capacity(projection.fields.len());

    for field in &projection.fields {
        requested_columns.push(field.name.clone());
        match field.name.as_str() {
            ROW_ID => with_row_id = true,
            ROW_ADDR => with_row_address = true,
            ROW_OFFSET => with_row_offset = true,
            ROW_CREATED_AT_VERSION => with_row_created_at_version = true,
            ROW_LAST_UPDATED_AT_VERSION => with_row_last_updated_at_version = true,
            name if is_system_column(name) => {
                return Err(Error::invalid_input(format!(
                    "System column {name} is not supported by fragment scan"
                )));
            }
            _ => data_fields.push(field.clone()),
        }
    }

    let data_projection = if data_fields.is_empty() {
        Arc::new(Schema {
            fields: Vec::new(),
            metadata: projection.metadata.clone(),
        })
    } else {
        let unvalidated = Schema {
            fields: data_fields,
            metadata: projection.metadata.clone(),
        };
        Arc::new(ctx.schema().project_by_schema(
            &unvalidated,
            OnMissing::Error,
            OnTypeMismatch::Error,
        )?)
    };

    if options.make_deletions_null && !with_row_id && !with_row_address {
        return Err(Error::invalid_input(
            "make_deletions_null requires _rowid or _rowaddr in the projection",
        ));
    }
    if options.make_deletions_null && with_row_offset {
        return Err(Error::invalid_input(
            "make_deletions_null cannot be combined with _rowoffset",
        ));
    }
    if options.ignore_deletions && with_row_offset {
        return Err(Error::invalid_input(
            "ignore_deletions cannot be combined with _rowoffset",
        ));
    }

    if fragments.is_empty()
        || options
            .range
            .as_ref()
            .is_some_and(|range| range.start >= range.end)
    {
        return Ok(stream::empty().boxed());
    }

    let fragment_offsets = if with_row_offset {
        let offset_fragments = match ctx.metadata() {
            ReadMetadata::Manifest(manifest) => {
                let mut remaining: HashSet<u64> = fragments.iter().map(|f| f.id).collect();
                let mut last_idx = 0;
                for (idx, fragment) in manifest.fragments.iter().enumerate() {
                    if remaining.remove(&fragment.id) {
                        last_idx = idx;
                        if remaining.is_empty() {
                            break;
                        }
                    }
                }
                if !remaining.is_empty() {
                    return Err(Error::invalid_input(
                        "Cannot compute _rowoffset for fragments not present in the manifest",
                    ));
                }
                &manifest.fragments[..=last_idx]
            }
            ReadMetadata::Standalone { .. } => fragments.as_slice(),
        };
        // Only scanned fragments need deletion vectors; the rest contribute counts.
        let scanned: RoaringBitmap = fragments.iter().map(|f| f.id as u32).collect();
        let offsets = ctx.fragment_row_offsets_for(offset_fragments, Some(&scanned));
        Some(Arc::new(offsets.await?))
    } else {
        None
    };

    let planned_fragments = plan_fragment_ranges(
        ctx,
        fragments,
        options.range.as_ref(),
        options.ignore_deletions,
    )
    .await?;

    if planned_fragments.is_empty() {
        return Ok(stream::empty().boxed());
    }

    let (scheduler_config, base_schedulers) = match options.io_buffer_size {
        Some(io_buffer_size) => (
            SchedulerConfig::new(io_buffer_size),
            BaseSchedulers::new(io_buffer_size),
        ),
        None => (
            SchedulerConfig::max_bandwidth(&ctx.storage().storage),
            BaseSchedulers::max_bandwidth(),
        ),
    };
    let scan_scheduler = ScanScheduler::new(ctx.storage().storage.clone(), scheduler_config);

    let mut base_read_config = FragReadConfig::default()
        .with_row_id(with_row_id)
        .with_row_address(with_row_address || with_row_offset || data_projection.fields.is_empty())
        .with_row_created_at_version(with_row_created_at_version)
        .with_row_last_updated_at_version(with_row_last_updated_at_version)
        .with_ignore_deletions(options.ignore_deletions)
        .with_make_deletions_null(options.make_deletions_null)
        .with_scan_scheduler(scan_scheduler)
        .with_base_schedulers(base_schedulers);
    if let Some(file_reader_options) = options.file_reader_options {
        base_read_config = base_read_config.with_file_reader_options(file_reader_options);
    }

    let open_cache = Arc::new(FragmentOpenCache::for_context(ctx, data_projection.clone()));
    let frag_readahead = options
        .fragment_readahead
        .unwrap_or_else(|| ctx.storage().storage.io_parallelism())
        .max(1);
    let batch_size = options.batch_size;
    let io_stats = options.io_stats;
    let ctx = ctx.clone();

    let frag_streams = stream::iter(planned_fragments.into_iter().enumerate()).map(
        move |(priority, (fragment, frag_range))| {
            let ctx = ctx.clone();
            let data_projection = data_projection.clone();
            let open_cache = open_cache.clone();
            let io_stats = io_stats.clone();
            let read_config = base_read_config
                .clone()
                .with_reader_priority(priority as u32);

            async move {
                let reader = FragmentReader::open_with_open_cache_and_io_stats(
                    &ctx,
                    &fragment,
                    &data_projection,
                    read_config,
                    &open_cache,
                    io_stats,
                )
                .await?;
                let stream = match frag_range {
                    Some(range) => reader.read_range(range, batch_size).await?,
                    None => reader.read_all(batch_size).await?,
                };
                Ok::<_, Error>(stream)
            }
        },
    );

    let requested_columns = Arc::new(requested_columns);
    let decode_concurrency = get_num_compute_intensive_cpus().max(1);

    let batch_stream = frag_streams
        .buffered(frag_readahead)
        .map_ok(|stream| stream.map(Ok::<_, Error>))
        .try_flatten()
        .try_buffered(decode_concurrency)
        .and_then(move |mut batch| {
            let fragment_offsets = fragment_offsets.clone();
            let requested_columns = requested_columns.clone();
            async move {
                if let Some(offsets) = fragment_offsets.as_ref()
                    && batch.column_by_name(ROW_OFFSET).is_none()
                {
                    let row_addr_col = batch
                        .column_by_name(ROW_ADDR)
                        .ok_or_else(|| Error::internal("_rowaddr column not found"))?
                        .as_primitive::<UInt64Type>();
                    let row_offset_col = compute_row_offset_array(row_addr_col, offsets)?;
                    batch = batch.try_with_column(
                        ArrowField::new(ROW_OFFSET, DataType::UInt64, false),
                        Arc::new(row_offset_col),
                    )?;
                }

                let batch_schema = batch.schema();
                let column_indices = requested_columns
                    .iter()
                    .map(|name| batch_schema.index_of(name))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let batch = batch.project(&column_indices)?;
                if batch.schema().fields().iter().any(|f| {
                    lance_arrow::json::is_json_field(f) || lance_arrow::json::has_json_fields(f)
                }) {
                    Ok(convert_lance_json_to_arrow(&batch)?)
                } else {
                    Ok(batch)
                }
            }
        })
        .boxed();

    Ok(batch_stream)
}

impl TableView<'_> {
    /// Extract a commit-free [`FragmentReadContext`] capturing this view's
    /// metadata and storage bindings for fragment reads and deferred loads.
    pub fn read_context(&self) -> FragmentReadContext {
        FragmentReadContext {
            storage: Arc::new(self.table_storage()),
            metadata: ReadMetadata::Manifest(self.manifest.clone()),
            version: self.manifest.version,
            uses_stable_row_ids: self.manifest.uses_stable_row_ids(),
            trust_physical_rows: self.manifest.writer_version.is_some(),
            data_storage_format: self.manifest.data_storage_format.lance_file_format(),
            manifest_path: self.state.manifest_location.path.clone(),
            file_reader_options: self.state.file_reader_options.clone(),
            read_budget: self.state.session.read_budget().cloned(),
        }
    }
}

impl Table {
    /// Extract a commit-free [`FragmentReadContext`] capturing this table's
    /// metadata and storage bindings for fragment reads and deferred loads.
    pub fn read_context(&self) -> FragmentReadContext {
        self.view().read_context()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow_array::cast::AsArray;
    use arrow_array::types::{Int32Type, UInt64Type};
    use arrow_array::{Array, Int32Array, RecordBatch, StringArray, StructArray, record_batch};
    use arrow_buffer::NullBuffer;
    use arrow_schema::{
        DataType, Field as ArrowField, Fields as ArrowFields, Schema as ArrowSchema,
    };
    use arrow_select::concat::concat_batches;
    use futures::TryStreamExt;
    use lance_core::datatypes::Schema;
    use lance_core::utils::address::RowAddress;
    use lance_core::utils::deletion::DeletionVector;
    use lance_core::{
        ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID, ROW_LAST_UPDATED_AT_VERSION, ROW_OFFSET,
    };
    use lance_file::version::ConcreteFileVersion;
    use lance_file::versions;
    use lance_io::storage::{Storage, StorageParams, StorageRegistry};
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use lance_table::format::{
        BasePath, DataFile, DataStorageFormat, DeletionFile, DeletionFileType, Fragment,
        ROW_CREATED_AT_VERSION_FIELD_ID, ROW_ID_FIELD_ID, ROW_LAST_UPDATED_AT_VERSION_FIELD_ID,
        RowDatasetVersionMeta, RowDatasetVersionSequence, RowIdMeta,
    };
    use lance_table::io::deletion::{deletion_file_path, write_deletion_file};
    use lance_table::rowids::{RowIdSequence, write_row_ids};
    use roaring::RoaringBitmap;

    use super::*;
    use crate::fragment::{FileFragment, FragReadConfig, FragmentOpenCache, FragmentReader};
    use crate::paths::DATA_DIR;
    use crate::test_util::{test_commit_table, write_file};

    async fn write_lance_file_with_schema(
        store: &Storage,
        base: &Path,
        name: &str,
        batch: &RecordBatch,
        schema: &Schema,
        version: ConcreteFileVersion,
    ) -> DataFile {
        let path = base.clone().join(DATA_DIR).join(name);
        let file = store.create(&path).await.unwrap();
        let mut writer =
            versions::create_writer(version, file, schema.clone(), Default::default()).unwrap();
        writer.write_batch(batch).await.unwrap();
        let mapping = writer.field_id_to_column_indices().to_vec();
        let summary = writer.finish().await.unwrap();
        let fields = mapping.iter().map(|(fid, _)| *fid as i32).collect();
        let column_indices = mapping.iter().map(|(_, cid)| *cid as i32).collect();
        DataFile::new(
            name,
            fields,
            column_indices,
            version,
            std::num::NonZero::new(summary.size_bytes),
            None,
        )
    }

    async fn collect_batches(
        stream: BoxStream<'static, Result<RecordBatch>>,
    ) -> Result<Option<RecordBatch>> {
        let batches: Vec<RecordBatch> = stream.try_collect().await?;
        if batches.is_empty() {
            return Ok(None);
        }
        Ok(Some(concat_batches(batches[0].schema_ref(), &batches)?))
    }

    #[tokio::test]
    async fn standalone_projected_scan_with_deletions_overlays_lineage_and_range() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap().to_string();
        let (store, base) = Storage::from_uri(&uri).await.unwrap();

        let struct_fields = ArrowFields::from(vec![
            ArrowField::new("x", DataType::Int32, true),
            ArrowField::new("y", DataType::Utf8, true),
        ]);
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("val", DataType::Utf8, true),
            ArrowField::new("nested", DataType::Struct(struct_fields.clone()), true),
        ]));
        let schema = Arc::new(Schema::try_from(arrow_schema.as_ref()).unwrap());

        // Fragment 0: 4 rows (row 1 deleted -> 3 live rows: ids 10, 12, 13)
        let batch0 = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![10, 11, 12, 13])),
                Arc::new(StringArray::from(vec!["a", "b", "c", "d"])),
                Arc::new(StructArray::new(
                    struct_fields.clone(),
                    vec![
                        Arc::new(Int32Array::from(vec![100, 101, 102, 103])),
                        Arc::new(StringArray::from(vec!["s0", "s1", "s2", "s3"])),
                    ],
                    Some(NullBuffer::from(vec![true, true, false, true])),
                )),
            ],
        )
        .unwrap();
        let file0 = write_lance_file_with_schema(
            &store,
            &base,
            "f0.lance",
            &batch0,
            &schema,
            ConcreteFileVersion::V2_1,
        )
        .await;

        let dv0 = DeletionVector::from(RoaringBitmap::from_iter([1_u32]));
        let deletion_file0 = write_deletion_file(&base, 0, 1, &dv0, &store, 0)
            .await
            .unwrap()
            .unwrap();

        // Overlay on Fragment 0 covering physical rows 1 (deleted) and 2 (was null struct -> now valid).
        let overlay_arrow = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "nested",
            DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                "x",
                DataType::Int32,
                true,
            )])),
            true,
        )]));
        let overlay_batch = RecordBatch::try_new(
            overlay_arrow,
            vec![Arc::new(StructArray::new(
                ArrowFields::from(vec![ArrowField::new("x", DataType::Int32, true)]),
                vec![Arc::new(Int32Array::from(vec![901, 902]))],
                Some(NullBuffer::from(vec![true, true])),
            ))],
        )
        .unwrap();
        let overlay_schema = schema.project(&["nested.x"]).unwrap();
        let overlay_file = write_lance_file_with_schema(
            &store,
            &base,
            "overlay0.lance",
            &overlay_batch,
            &overlay_schema,
            ConcreteFileVersion::V2_1,
        )
        .await;
        let coverage = OverlayCoverage::dense(RoaringBitmap::from_iter([1, 2]));
        let overlay0 = DataOverlayFile {
            data_file: overlay_file,
            coverage,
            committed_version: 2,
        };

        // Fragment 1: 3 rows (row 0 deleted -> 2 live rows: ids 21, 22), with inline deletion & lineage.
        let batch1 = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![20, 21, 22])),
                Arc::new(StringArray::from(vec!["e", "f", "g"])),
                Arc::new(StructArray::new(
                    struct_fields,
                    vec![
                        Arc::new(Int32Array::from(vec![200, 201, 202])),
                        Arc::new(StringArray::from(vec!["t0", "t1", "t2"])),
                    ],
                    None,
                )),
            ],
        )
        .unwrap();
        let file1 = write_lance_file_with_schema(
            &store,
            &base,
            "f1.lance",
            &batch1,
            &schema,
            ConcreteFileVersion::V2_1,
        )
        .await;

        let mut inline_dv = Vec::new();
        RoaringBitmap::from_iter([0_u32])
            .serialize_into(&mut inline_dv)
            .unwrap();
        let deletion_file1 = DeletionFile {
            read_version: 2,
            id: 2,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: Some(inline_dv.into()),
        };

        let frag0 = Fragment {
            files: vec![file0],
            deletion_file: Some(deletion_file0),
            row_id_meta: Some(RowIdMeta::Inline(
                write_row_ids(&RowIdSequence::from(100..104)).into(),
            )),
            created_at_version_meta: Some(
                RowDatasetVersionMeta::from_sequence(&RowDatasetVersionSequence::from_versions(&[
                    1, 1, 1, 1,
                ]))
                .unwrap(),
            ),
            last_updated_at_version_meta: Some(
                RowDatasetVersionMeta::from_sequence(&RowDatasetVersionSequence::from_versions(&[
                    1, 1, 2, 1,
                ]))
                .unwrap(),
            ),
            physical_rows: Some(4),
            overlays: vec![overlay0],
            ..Fragment::new(0)
        };
        let frag1 = Fragment {
            files: vec![file1],
            deletion_file: Some(deletion_file1),
            row_id_meta: Some(RowIdMeta::Inline(
                write_row_ids(&RowIdSequence::from(200..203)).into(),
            )),
            created_at_version_meta: Some(
                RowDatasetVersionMeta::from_sequence(&RowDatasetVersionSequence::from_versions(&[
                    2, 2, 2,
                ]))
                .unwrap(),
            ),
            last_updated_at_version_meta: Some(
                RowDatasetVersionMeta::from_sequence(&RowDatasetVersionSequence::from_versions(&[
                    2, 2, 3,
                ]))
                .unwrap(),
            ),
            physical_rows: Some(3),
            ..Fragment::new(1)
        };

        // Construct TableStorage and FragmentReadContext without Table, Dataset, CommitHandler, or Refs.
        let storage = Arc::new(TableStorage::simple(store, base, &uri));
        let ctx = FragmentReadContext::new(
            storage,
            schema.clone(),
            Arc::new(HashMap::new()),
            3,
            true,
            true,
            ConcreteFileVersion::V2_1,
        );

        let projection = schema
            .project_preserve_system_columns(&[
                ROW_OFFSET,
                "nested",
                ROW_ID,
                "id",
                ROW_LAST_UPDATED_AT_VERSION,
                ROW_CREATED_AT_VERSION,
                ROW_ADDR,
            ])
            .unwrap();

        let stream = scan_fragments(
            &ctx,
            vec![frag0.clone(), frag1.clone()],
            &projection,
            ScanOptions {
                batch_size: 2,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let batch = collect_batches(stream).await.unwrap().unwrap();

        assert_eq!(batch.num_rows(), 5);
        assert_eq!(
            batch
                .schema()
                .fields()
                .iter()
                .map(|f| f.name().as_str())
                .collect::<Vec<_>>(),
            vec![
                ROW_OFFSET,
                "nested",
                ROW_ID,
                "id",
                ROW_LAST_UPDATED_AT_VERSION,
                ROW_CREATED_AT_VERSION,
                ROW_ADDR,
            ]
        );
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values().as_ref(),
            &[10, 12, 13, 21, 22]
        );
        assert_eq!(
            batch[ROW_OFFSET]
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[0, 1, 2, 3, 4]
        );
        assert_eq!(
            batch[ROW_ID].as_primitive::<UInt64Type>().values().as_ref(),
            &[100, 102, 103, 201, 202]
        );
        assert_eq!(
            batch[ROW_LAST_UPDATED_AT_VERSION]
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[1, 2, 1, 2, 3]
        );
        assert_eq!(
            batch[ROW_CREATED_AT_VERSION]
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[1, 1, 1, 2, 2]
        );
        assert_eq!(
            batch[ROW_ADDR]
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[
                u64::from(RowAddress::new_from_parts(0, 0)),
                u64::from(RowAddress::new_from_parts(0, 2)),
                u64::from(RowAddress::new_from_parts(0, 3)),
                u64::from(RowAddress::new_from_parts(1, 1)),
                u64::from(RowAddress::new_from_parts(1, 2)),
            ]
        );

        // Verify overlay merged `nested.x = 902` and revived `nested` struct validity on row id=12.
        let nested = batch["nested"].as_struct();
        assert!(nested.is_valid(1));
        assert_eq!(
            nested
                .column_by_name("x")
                .unwrap()
                .as_primitive::<Int32Type>()
                .values()
                .as_ref(),
            &[100, 902, 103, 201, 202]
        );

        // Verify logical `range` slicing skips frag0 cleanly and preserves table `_rowoffset`.
        let ranged = scan_fragments(
            &ctx,
            vec![frag0.clone(), frag1.clone()],
            &projection,
            ScanOptions {
                range: Some(3..5),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let ranged_batch = collect_batches(ranged).await.unwrap().unwrap();
        assert_eq!(
            ranged_batch["id"]
                .as_primitive::<Int32Type>()
                .values()
                .as_ref(),
            &[21, 22]
        );
        assert_eq!(
            ranged_batch[ROW_OFFSET]
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[3, 4]
        );

        // With a manifest-backed context, scanning a fragment subset still computes
        // table-wide `_rowoffset` across preceding manifest fragments.
        let mut manifest = Manifest::new(
            schema.as_ref().clone(),
            Arc::new(vec![frag0, frag1.clone()]),
            DataStorageFormat::new(ConcreteFileVersion::V2_1),
            HashMap::new(),
        );
        manifest.version = 3;
        manifest.enable_features(&[lance_table::feature_flags::Feature::InlineDeletions]);
        lance_table::feature_flags::apply_feature_flags(&mut manifest, false, false).unwrap();
        let manifest_ctx =
            FragmentReadContext::from_manifest(ctx.storage().clone(), Arc::new(manifest));

        let subset_stream = scan_fragments(
            &manifest_ctx,
            vec![frag1],
            &projection,
            ScanOptions::default(),
        )
        .await
        .unwrap();
        let subset_batch = collect_batches(subset_stream).await.unwrap().unwrap();
        assert_eq!(
            subset_batch["id"]
                .as_primitive::<Int32Type>()
                .values()
                .as_ref(),
            &[21, 22]
        );
        assert_eq!(
            subset_batch[ROW_OFFSET]
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[3, 4]
        );

        let missing_err = scan_fragments(
            &manifest_ctx,
            vec![Fragment::new(99)],
            &projection,
            ScanOptions::default(),
        )
        .await
        .err()
        .unwrap();
        assert!(matches!(missing_err, Error::InvalidInput { .. }));
    }

    #[tokio::test]
    async fn standalone_scan_supports_spilled_lineage_and_external_base_authorization() {
        let root_dir = tempfile::tempdir().unwrap();
        let primary_dir = root_dir.path().join("primary");
        std::fs::create_dir_all(&primary_dir).unwrap();

        let registry = Arc::new(StorageRegistry::default());
        let primary_uri = primary_dir.to_str().unwrap().to_string();
        let ext_uri = "memory://ext_base/dir".to_string();
        let (primary_store, primary_base) =
            Storage::from_uri_and_params(registry.clone(), &primary_uri, &Default::default())
                .await
                .unwrap();
        let (ext_store, ext_base) =
            Storage::from_uri_and_params(registry.clone(), &ext_uri, &Default::default())
                .await
                .unwrap();

        // Write data file and spilled lineage into external base (base_id = 7).
        let batch = record_batch!(
            ("id", Int32, [10, 20, 30]),
            (ROW_ID, UInt64, [500, 501, 502]),
            (ROW_CREATED_AT_VERSION, UInt64, [1, 1, 2]),
            (ROW_LAST_UPDATED_AT_VERSION, UInt64, [1, 3, 2])
        )
        .unwrap();
        let mut data_file = write_file(
            &ext_store,
            &ext_base,
            "ext.lance",
            &batch,
            ConcreteFileVersion::V2_1,
        )
        .await;
        data_file.base_id = Some(7);
        data_file.fields = Arc::from([
            0,
            ROW_ID_FIELD_ID,
            ROW_CREATED_AT_VERSION_FIELD_ID,
            ROW_LAST_UPDATED_AT_VERSION_FIELD_ID,
        ]);
        data_file.column_indices = Arc::from([0, 1, 2, 3]);

        // Deletion vector also lives on external base_id = 7 (deleting offset 1 -> id 20).
        let mut dv_bytes = Vec::new();
        RoaringBitmap::from_iter([1_u32])
            .serialize_into(&mut dv_bytes)
            .unwrap();
        let del_file = DeletionFile {
            read_version: 2,
            id: 9,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: Some(7),
            path: Some("_deletions/ext.bin".to_string()),
            inline: None,
        };
        let del_path = deletion_file_path(&ext_base, 0, &del_file);
        ext_store.put(&del_path, &dv_bytes).await.unwrap();

        let schema = Arc::new(
            Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
                "id",
                DataType::Int32,
                false,
            )]))
            .unwrap(),
        );
        let fragment = Fragment {
            files: vec![data_file],
            deletion_file: Some(del_file),
            row_id_meta: Some(RowIdMeta::Column),
            created_at_version_meta: Some(RowDatasetVersionMeta::Column),
            last_updated_at_version_meta: Some(RowDatasetVersionMeta::Column),
            physical_rows: Some(3),
            ..Fragment::new(0)
        };
        let base_paths = Arc::new(HashMap::from([(
            7,
            BasePath::new(7, ext_uri.clone(), Some("ext".to_string()), true),
        )]));
        let projection = schema
            .project_preserve_system_columns(&[
                "id",
                ROW_ID,
                ROW_CREATED_AT_VERSION,
                ROW_LAST_UPDATED_AT_VERSION,
            ])
            .unwrap();

        // Unauthorized external base (outside primary's storage authority) must be rejected.
        let unauthorized_storage = Arc::new(
            TableStorage::simple(primary_store.clone(), primary_base.clone(), &primary_uri)
                .with_store_registry(registry.clone()),
        );
        let unauthorized_ctx = FragmentReadContext::new(
            unauthorized_storage,
            schema.clone(),
            base_paths.clone(),
            3,
            true,
            true,
            ConcreteFileVersion::V2_1,
        );
        let err = scan_fragments(
            &unauthorized_ctx,
            vec![fragment.clone()],
            &projection,
            ScanOptions::default(),
        )
        .await
        .err()
        .unwrap();
        assert!(
            err.to_string()
                .contains("outside the dataset's storage authority")
        );

        // Grant prefix via base_store_params on TableStorage.
        let authorized_storage = Arc::new(
            TableStorage::simple(primary_store, primary_base, &primary_uri)
                .with_store_registry(registry)
                .with_base_store_params(HashMap::from([(ext_uri, StorageParams::default())])),
        );
        let authorized_ctx = FragmentReadContext::new(
            authorized_storage,
            schema,
            base_paths,
            3,
            true,
            true,
            ConcreteFileVersion::V2_1,
        );

        let stream = scan_fragments(
            &authorized_ctx,
            vec![fragment],
            &projection,
            ScanOptions::default(),
        )
        .await
        .unwrap();
        let result = collect_batches(stream).await.unwrap().unwrap();
        assert_eq!(
            result["id"].as_primitive::<Int32Type>().values().as_ref(),
            &[10, 30]
        );
        assert_eq!(
            result[ROW_ID]
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[500, 502]
        );
        assert_eq!(
            result[ROW_CREATED_AT_VERSION]
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[1, 2]
        );
        assert_eq!(
            result[ROW_LAST_UPDATED_AT_VERSION]
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[1, 2]
        );
    }

    #[tokio::test]
    async fn fragment_reader_releases_table_even_with_deferred_row_ids() {
        let mut table = test_commit_table(4, 2).await;
        // Enable inline stable row IDs on fragment 1 while keeping reader open deferred.
        let mut manifest = (*table.manifest).clone();
        let fragments = Arc::make_mut(&mut manifest.fragments);
        fragments[0].row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(10..12)).into(),
        ));
        fragments[1].row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(40..42)).into(),
        ));
        lance_table::feature_flags::apply_feature_flags(&mut manifest, false, false).unwrap();
        table.manifest = Arc::new(manifest);

        let table = Arc::new(table);
        let fragment = FileFragment::new(table.clone(), table.manifest.fragments[1].clone());
        let table_weak = Arc::downgrade(&table);
        let commit_handler_weak = Arc::downgrade(&table.state.commit_handler);
        let session_weak = Arc::downgrade(&table.state.session);

        let mut reader = fragment
            .open(table.schema(), FragReadConfig::default())
            .await
            .unwrap();
        drop(table);
        // `fragment` itself holds the watched `Arc<Table>` while `reader` does not.
        assert!(table_weak.upgrade().is_some());
        drop(fragment);
        // FragmentReadContext holds TableStorage, not Table/CommitHandler/Refs!
        assert!(table_weak.upgrade().is_none());
        assert!(commit_handler_weak.upgrade().is_none());
        assert!(session_weak.upgrade().is_none());

        reader.with_row_id();
        let batches: Vec<RecordBatch> = reader
            .read_all(2)
            .await
            .unwrap()
            .buffered(2)
            .try_collect()
            .await
            .unwrap();
        let batch = concat_batches(batches[0].schema_ref(), &batches).unwrap();
        assert_eq!(
            batch[ROW_ID].as_primitive::<UInt64Type>().values().as_ref(),
            &[40, 41]
        );
    }

    #[tokio::test]
    async fn standalone_open_cache_reuses_layout_across_fragments() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap().to_string();
        let (store, base) = Storage::from_uri(&uri).await.unwrap();

        let b0 = record_batch!(("a", Int32, [1, 2]), ("b", Int32, [10, 20])).unwrap();
        let b1 = record_batch!(("a", Int32, [3, 4]), ("b", Int32, [30, 40])).unwrap();
        let f0 = write_file(&store, &base, "0.lance", &b0, ConcreteFileVersion::V2_1).await;
        let f1 = write_file(&store, &base, "1.lance", &b1, ConcreteFileVersion::V2_1).await;
        let schema = Arc::new(Schema::try_from(b0.schema_ref().as_ref()).unwrap());
        let projection = Arc::new(schema.project(&["b"]).unwrap());

        let storage = Arc::new(TableStorage::simple(store, base, &uri));
        let ctx = FragmentReadContext::new(
            storage,
            schema,
            Arc::new(HashMap::new()),
            1,
            false,
            true,
            ConcreteFileVersion::V2_1,
        );
        let open_cache = FragmentOpenCache::for_context(&ctx, projection.clone());

        for (id, file) in [(0, f0), (1, f1)] {
            let frag = Fragment {
                files: vec![file],
                physical_rows: Some(2),
                ..Fragment::new(id)
            };
            let reader = FragmentReader::open_with_open_cache(
                &ctx,
                &frag,
                &projection,
                FragReadConfig::default(),
                &open_cache,
            )
            .await
            .unwrap();
            let batches: Vec<RecordBatch> = reader
                .read_all(10)
                .await
                .unwrap()
                .buffered(1)
                .try_collect()
                .await
                .unwrap();
            assert_eq!(batches[0].num_rows(), 2);
        }
        assert_eq!(open_cache.num_entries(), 1);
    }

    #[tokio::test]
    async fn standalone_scan_make_deletions_null_and_validation_errors() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap().to_string();
        let (store, base) = Storage::from_uri(&uri).await.unwrap();

        let b0 = record_batch!(("a", Int32, [1, 2, 3])).unwrap();
        let f0 = write_file(&store, &base, "0.lance", &b0, ConcreteFileVersion::V2_1).await;
        let schema = Arc::new(Schema::try_from(b0.schema_ref().as_ref()).unwrap());

        let dv = DeletionVector::from(RoaringBitmap::from_iter([1_u32]));
        let del_file = write_deletion_file(&base, 0, 1, &dv, &store, 0)
            .await
            .unwrap()
            .unwrap();
        let frag = Fragment {
            files: vec![f0],
            deletion_file: Some(del_file),
            physical_rows: Some(3),
            ..Fragment::new(0)
        };

        let storage = Arc::new(TableStorage::simple(store, base, &uri));
        let ctx = FragmentReadContext::new(
            storage,
            schema.clone(),
            Arc::new(HashMap::new()),
            1,
            false,
            true,
            ConcreteFileVersion::V2_1,
        );

        let proj_missing = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "nonexistent",
            DataType::Int32,
            true,
        )]))
        .unwrap();
        assert!(
            scan_fragments(
                &ctx,
                vec![frag.clone()],
                &proj_missing,
                ScanOptions::default()
            )
            .await
            .is_err()
        );

        let proj_with_offset = schema
            .project_preserve_system_columns(&["a", ROW_OFFSET])
            .unwrap();
        let err = scan_fragments(
            &ctx,
            vec![frag.clone()],
            &proj_with_offset,
            ScanOptions {
                ignore_deletions: true,
                ..Default::default()
            },
        )
        .await
        .err()
        .unwrap();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");

        let proj_with_addr = schema
            .project_preserve_system_columns(&["a", ROW_ADDR])
            .unwrap();
        let stream = scan_fragments(
            &ctx,
            vec![frag],
            &proj_with_addr,
            ScanOptions {
                make_deletions_null: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let batch = collect_batches(stream).await.unwrap().unwrap();
        assert_eq!(batch.num_rows(), 3);
        let a_col = batch["a"].as_primitive::<Int32Type>();
        assert_eq!(a_col.value(0), 1);
        assert_eq!(a_col.value(2), 3);
        assert!(!batch[ROW_ADDR].is_null(0));
        assert!(batch[ROW_ADDR].is_null(1));
        assert!(!batch[ROW_ADDR].is_null(2));
    }
}
