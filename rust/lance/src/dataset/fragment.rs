// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Wraps a Fragment of the dataset.

mod aligned_update;
pub mod session;
pub mod write;

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::cast::as_primitive_array;
use arrow_array::{RecordBatch, RecordBatchReader, UInt64Array};
use datafusion::logical_expr::Expr;
use datafusion::scalar::ScalarValue;
use futures::future::try_join_all;
use futures::{FutureExt, Stream, StreamExt, TryStreamExt};
use lance_core::datatypes::{BlobHandling, Schema, SchemaCompareOptions};
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::{Error, ROW_ADDR, Result};
use lance_datafusion::utils::StreamingWriteSource;
use lance_encoding::decoder::DecoderPlugins;
use lance_file::reader::{CachedFileMetadata, FileMetadataIndex};
use lance_file::version::ConcreteFileVersion;
use lance_file::writer::FileWriterOptions;
use lance_file::{determine_file_version, versions as file_versions};
use lance_io::scheduler::{FileScheduler, ScanScheduler, SchedulerConfig};
use lance_io::stream::RecordBatchStream;
use lance_io::utils::CachedFileSize;
use lance_table::format::{DataFile, Fragment};
use lance_table::utils::stream::ReadBatchFutStream;
use lance_table_runtime::Table;
use roaring::RoaringBitmap;

use self::write::FragmentCreateBuilder;

use super::hash_joiner::HashJoiner;
use super::scanner::{DecodedColumnWidths, Scanner};
use super::updater::Updater;
use super::write::seeds::LanceWriteSeedHook;
use super::{NewColumnTransform, WriteParams, schema_evolution, versions};
use crate::blob::BlobWriteSources;
use crate::dataset::fragment::session::FragmentSession;
use crate::dataset::overlay::writer::{OverlayWriter, WriteOverlayError};
use crate::dataset::{Dataset, UpdateJoinOptions};

/// Result of a fragment column update: updated fragment metadata, modified field ids, and physical
/// row offsets that matched the join (for stable row-id version metadata).
#[derive(Debug, Clone)]
pub struct FragmentUpdateColumnsResult {
    pub fragment: Fragment,
    pub fields_modified: Vec<u32>,
    /// Physical row offsets (0-based within this fragment) whose columns were rewritten from the right-hand stream.
    pub matched_offsets: RoaringBitmap,
}

/// Cleanup ownership for files staged by [`FileFragment::add_columns_with_cleanup`].
///
/// Call [`Self::cleanup`] only after establishing that the outer commit did not
/// land. Dropping this value does not remove any files because a failed commit
/// response can have an ambiguous outcome.
#[derive(Debug)]
#[must_use = "retain this token until the outer fragment merge has committed"]
pub struct FragmentAddColumnsCleanup {
    original_fragment: FileFragment,
    fragments_to_cleanup: Vec<Fragment>,
}

impl FragmentAddColumnsCleanup {
    /// Remove only the files created by the fragment-level add-columns operation.
    ///
    /// Pre-existing fragment files and files stored in an external base are
    /// preserved. Cleanup is best effort; failures are logged for later dataset
    /// garbage collection.
    pub async fn cleanup(self) {
        schema_evolution::cleanup_new_column_data_files(
            std::slice::from_ref(&self.original_fragment),
            &self.fragments_to_cleanup,
        )
        .await;
    }
}

/// A staged fragment-level add-columns result and its cleanup ownership.
///
/// The fragment and schema can be used to build an outer [`Operation::Merge`].
/// Keep `cleanup` until that commit succeeds. If the commit definitively fails,
/// invoking the token removes only files staged by this operation.
///
/// [`Operation::Merge`]: crate::dataset::transaction::Operation::Merge
#[derive(Debug)]
#[must_use = "the cleanup token must be retained until the outer merge commits"]
pub struct FragmentAddColumnsResult {
    /// Fragment metadata containing the staged columns.
    pub fragment: Fragment,
    /// Dataset schema containing the staged columns.
    pub schema: Schema,
    /// Ownership token for the files written by this operation.
    pub cleanup: FragmentAddColumnsCleanup,
}

/// A Fragment of a Lance [`Dataset`].
///
/// The interface is modeled after `pyarrow.dataset.Fragment`.
#[derive(Debug, Clone)]
pub struct FileFragment {
    core: lance_table_runtime::FileFragment,
    dataset: Arc<Dataset>,
}

pub(crate) use lance_table_runtime::fragment::FragmentOpenCache;
pub(crate) use lance_table_runtime::fragment::V1FragmentReader;
pub use lance_table_runtime::fragment::{
    BaseSchedulers, FragReadConfig, FragmentReader, GenericFileReader,
};

pub(crate) use lance_table_runtime::fragment::{duplicate_field_path, relax_nullability};

impl FileFragment {
    /// Creates a new FileFragment.
    pub fn new(dataset: Arc<Dataset>, metadata: Fragment) -> Self {
        let table = Arc::new(dataset.table_view().to_table());
        Self::from_table(dataset, table, metadata)
    }

    pub(crate) fn from_table(dataset: Arc<Dataset>, table: Arc<Table>, metadata: Fragment) -> Self {
        let core = lance_table_runtime::FileFragment::new(table, metadata);
        Self { dataset, core }
    }

    /// Returns full-file decoded bytes per row for matching fields in this fragment.
    /// Only immediately available in-memory measurements are included. A partial
    /// read, cache miss or async-only cache yields no entry for that field.
    /// This never opens a file or performs I/O. Reuse the result as a hint only
    /// for reads of the same fragment and projection.
    ///
    /// ```
    /// # use lance::Dataset;
    /// # fn example(dataset: &Dataset) {
    /// if let Some(fragment) = dataset.get_fragment(0) {
    ///     let widths = fragment.cached_decoded_column_widths(dataset.schema());
    ///     if let Some(field) = dataset.schema().field("payload") {
    ///         let bytes_per_row = widths.get(field);
    ///     }
    /// }
    /// # }
    /// ```
    pub fn cached_decoded_column_widths(&self, projection: &Schema) -> DecodedColumnWidths {
        self.core.cached_decoded_column_widths(projection)
    }

    pub(super) fn as_runtime(&self) -> &lance_table_runtime::FileFragment {
        &self.core
    }

    /// Create a new [`FileFragment`] from a [`StreamingWriteSource`].
    ///
    /// This method can be used before a `Dataset` is created. For example,
    /// Fragments can be created distributed first, before a central machine to
    /// commit the dataset with these fragments.
    ///
    pub async fn create(
        dataset_uri: &str,
        id: usize,
        source: impl StreamingWriteSource,
        params: Option<WriteParams>,
    ) -> Result<Fragment> {
        let mut builder = FragmentCreateBuilder::new(dataset_uri);

        if let Some(params) = params.as_ref() {
            builder = builder.write_params(params);
        }

        builder.write(source, Some(id as u64)).await
    }

    /// Create a list of [`FileFragment`] from a [`StreamingWriteSource`].
    pub async fn create_fragments(
        dataset_uri: &str,
        source: impl StreamingWriteSource,
        params: Option<WriteParams>,
    ) -> Result<Vec<Fragment>> {
        let mut builder = FragmentCreateBuilder::new(dataset_uri);

        if let Some(params) = params.as_ref() {
            builder = builder.write_params(params);
        }

        builder.write_fragments(source).await
    }

    pub async fn create_from_file(
        filename: &str,
        dataset: &Dataset,
        fragment_id: usize,
        physical_rows: Option<usize>,
    ) -> Result<Fragment> {
        let filepath = dataset.data_dir().join(filename);
        let file_version =
            determine_file_version(dataset.table_state.object_store.as_ref(), &filepath, None)
                .await?;

        super::versions::create_fragment_from_file(
            file_version,
            dataset.manifest.data_storage_format.lance_file_format(),
            filename,
            dataset,
            fragment_id,
            physical_rows,
        )
        .await
    }

    pub(crate) async fn create_from_v1_file(
        filename: &str,
        dataset: &Dataset,
        fragment_id: usize,
        physical_rows: Option<usize>,
    ) -> Result<Fragment> {
        Ok(Fragment::with_file_legacy(
            fragment_id as u64,
            filename,
            dataset.schema(),
            physical_rows,
        ))
    }

    pub(crate) async fn create_from_current_file(
        filename: &str,
        dataset: &Dataset,
        fragment_id: usize,
    ) -> Result<Fragment> {
        let filepath = dataset.data_dir().join(filename);
        // Load the file metadata, confirm the schema is compatible, and
        // determine the column offsets
        let mut frag = Fragment::new(fragment_id as u64);
        let scheduler = ScanScheduler::new(
            dataset.table_state.object_store.clone(),
            SchedulerConfig::max_bandwidth(&dataset.table_state.object_store),
        );
        let file_scheduler = scheduler
            .open_file(&filepath, &CachedFileSize::unknown())
            .await?;
        let reader = lance_file::reader::FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &dataset
                .table_state
                .metadata_cache
                .file_metadata_cache(&filepath),
            dataset
                .table_state
                .file_reader_options
                .as_deref()
                .cloned()
                .unwrap_or_default(),
        )
        .await?;
        // If the schemas are not compatible we can't calculate field id offsets
        reader
            .schema()
            .check_compatible(dataset.schema(), &SchemaCompareOptions::default())?;
        let projection = file_versions::reader_projection_from_whole_schema(
            dataset.schema(),
            reader.metadata().version(),
        );
        frag.physical_rows = Some(reader.metadata().num_rows as usize);

        let column_indices = projection
            .column_indices
            .into_iter()
            .map(|column| column as i32)
            .collect();
        frag.add_file(
            filename,
            dataset.schema().field_ids(),
            column_indices,
            reader.metadata().version(),
            None,
        );
        Ok(frag)
    }

    /// On-disk bytes for each field of the current dataset schema.
    ///
    /// The ids are the schema's fields, the same set as
    /// [`DatasetStatisticsExt::calculate_data_stats`](crate::dataset::statistics::DatasetStatisticsExt::calculate_data_stats).
    /// A field with no bytes in this fragment is included as `0`. Ids that have been dropped, and
    /// tombstoned slots still stored in a data file, are omitted. A field that
    /// appears in more than one data file is summed, including bytes in data
    /// overlays. The pairs are sorted by field id.
    ///
    /// V1 datasets do not record per-field sizes. This returns the initialized
    /// zeros and does not open data files, the same as dataset statistics.
    pub async fn storage_stats(&self) -> Result<Vec<(u32, u64)>> {
        // V1 files have no per-field byte statistics. Dataset statistics leave
        // the initialized zeros in place and skip the data files.
        if self
            .dataset
            .manifest
            .data_storage_format
            .lance_file_format()
            == ConcreteFileVersion::V1
        {
            let mut totals: Vec<(u32, u64)> = self
                .dataset
                .schema()
                .field_ids()
                .into_iter()
                .map(|id| (id as u32, 0))
                .collect();
            totals.sort_unstable_by_key(|(field_id, _)| *field_id);
            return Ok(totals);
        }
        let scan_scheduler = ScanScheduler::new(
            self.dataset.table_state.object_store.clone(),
            SchedulerConfig::max_bandwidth(self.dataset.table_state.object_store.as_ref()),
        );
        let pairs = self
            .storage_stats_with(self.dataset.schema(), scan_scheduler)
            .await?;
        let mut totals = HashMap::<u32, u64>::from_iter(
            self.dataset
                .schema()
                .field_ids()
                .into_iter()
                .map(|id| (id as u32, 0)),
        );
        for (field_id, bytes) in pairs {
            if let Some(total) = totals.get_mut(&field_id) {
                *total += bytes;
            }
        }
        let mut totals: Vec<(u32, u64)> = totals.into_iter().collect();
        totals.sort_unstable_by_key(|(field_id, _)| *field_id);
        Ok(totals)
    }

    /// Storage stats as `(field_id, bytes_on_disk)` pairs for this fragment.
    ///
    /// The same field id can appear more than once when it is stored in more
    /// than one data file.
    pub(crate) async fn storage_stats_with(
        &self,
        dataset_schema: &Schema,
        scan_scheduler: Arc<ScanScheduler>,
    ) -> Result<Vec<(u32, u64)>> {
        let read_config = FragReadConfig::default().with_scan_scheduler(scan_scheduler);
        let mut stats = Vec::new();
        for reader in self
            .core
            .open_readers_with_full_metadata(dataset_schema, &read_config)
            .await?
        {
            stats.extend(reader.storage_stats()?);
        }
        // An overlay's values live outside the base data files, but they are
        // bytes their fields occupy on disk all the same.
        let overlay_readers = try_join_all(self.metadata().overlays.iter().map(|overlay| {
            self.core.open_reader_with_full_metadata(
                &overlay.data_file,
                Some(dataset_schema),
                &read_config,
            )
        }))
        .await?;
        for reader in overlay_readers.into_iter().flatten() {
            stats.extend(reader.storage_stats()?);
        }
        Ok(stats)
    }

    pub fn dataset(&self) -> &Dataset {
        self.dataset.as_ref()
    }

    pub fn schema(&self) -> &Schema {
        self.core.schema()
    }

    /// Returns the fragment's metadata.
    pub fn metadata(&self) -> &Fragment {
        self.core.metadata()
    }

    pub(super) fn metadata_mut(&mut self) -> &mut Fragment {
        self.core.metadata_mut()
    }

    /// The id of this [`FileFragment`].
    pub fn id(&self) -> usize {
        self.core.id()
    }

    /// The number of data files in this fragment.
    pub fn num_data_files(&self) -> usize {
        self.core.num_data_files()
    }

    /// Gets the data file for a given field.
    pub fn data_file_for_field(&self, field_id: u32) -> Option<&DataFile> {
        self.core.data_file_for_field(field_id)
    }

    /// Open a reader for the supplied projection and read options.
    ///
    /// Use [`FragReadConfig`] to include system columns or share I/O schedulers.
    pub async fn open(
        &self,
        projection: &Schema,
        read_config: FragReadConfig,
    ) -> Result<FragmentReader> {
        self.core.open(projection, read_config).await
    }

    /// Like [`Self::open`], sharing per-file open state with the other
    /// fragments a scan opens with `open_cache`.
    pub(crate) async fn open_with_open_cache(
        &self,
        projection: &Schema,
        read_config: FragReadConfig,
        open_cache: &FragmentOpenCache,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> Result<FragmentReader> {
        self.core
            .open_with_open_cache_and_io_stats(projection, read_config, open_cache, io_stats)
            .await
    }

    pub(crate) async fn open_v1_fragment_reader(
        &self,
        projection: &Schema,
        read_config: &FragReadConfig,
    ) -> Result<V1FragmentReader> {
        self.core
            .open_v1_fragment_reader(projection, read_config)
            .await
    }

    /// Count the rows in this fragment.
    pub async fn count_rows(&self, filter: Option<String>) -> Result<usize> {
        match filter {
            Some(expr) => self
                .scan()
                .project(&Vec::<String>::default())
                .unwrap()
                .with_row_id()
                .filter(&expr)?
                .count_rows()
                .await
                .map(|v| v as usize),
            None => self.core.count_rows().await,
        }
    }

    /// Get the number of rows that have been deleted in this fragment.
    pub async fn count_deletions(&self) -> Result<usize> {
        self.core.count_deletions().await
    }

    /// Return the physical row count from trusted manifest metadata.
    pub fn fast_physical_rows(&self) -> Result<usize> {
        self.core.fast_physical_rows()
    }

    /// Return the deleted row count from manifest metadata.
    pub fn fast_num_deletions(&self) -> Result<usize> {
        self.core.fast_num_deletions()
    }

    /// Return the number of live rows using the counts in manifest metadata.
    pub fn fast_logical_rows(&self) -> Result<usize> {
        self.core.fast_logical_rows()
    }

    /// Get the number of physical rows in this [`FileFragment`].
    ///
    /// Physical rows include deleted rows. If there are no deleted rows, this is
    /// equal to the number of logical rows in the fragment.
    ///
    /// When the dataset manifest contains writer-version metadata, this method
    /// trusts [`Fragment::physical_rows`] when it is present. This includes
    /// file-less fragments, which can represent rows whose columns are all null.
    /// Use [`Self::metadata`] to inspect the persisted [`Fragment`] metadata.
    ///
    /// Legacy manifests without writer-version metadata may contain an incorrect
    /// cached count, so this method ignores it and reads the count from a data
    /// file. If such a fragment has no data files, this method returns
    /// [`Error::NotFound`]. See [`Self::validate`] for the corresponding metadata
    /// checks.
    ///
    /// # Example
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// for fragment in dataset.get_fragments() {
    ///     let physical_rows = fragment.physical_rows().await?;
    ///     if fragment.num_data_files() == 0 {
    ///         assert_eq!(fragment.metadata().physical_rows, Some(physical_rows));
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn physical_rows(&self) -> Result<usize> {
        self.core.physical_rows().await
    }

    /// Validate this [`FileFragment`] and its persisted [`Fragment`] metadata.
    ///
    /// Verifies:
    /// * All field ids in the fragment are distinct.
    /// * Within each data file, field ids are in increasing order.
    /// * All data files holding user data exist and have the same length. A
    ///   file kept only for the spilled row lineage it carries is not opened;
    ///   [`Dataset::validate`] reads that lineage back, which checks its length.
    /// * Field ids are distinct between data files.
    /// * The deletion file exists and has row offsets in the correct range.
    /// * [`Fragment::physical_rows`], when present, matches the data-file length.
    /// * [`DeletionFile::num_deleted_rows`](lance_table::format::DeletionFile::num_deleted_rows),
    ///   when present, matches the deletion-vector length.
    ///
    /// When no file holds user data, the fragment is accepted if the manifest contains
    /// writer-version metadata, [`Fragment::physical_rows`] is present, and the
    /// remaining metadata is valid. The cached count supplies the expected length
    /// for deletion metadata validation. A missing count returns
    /// [`Error::CorruptFile`].
    ///
    /// For legacy manifests without writer-version metadata, a file-less fragment
    /// returns [`Error::CorruptFile`] even when [`Fragment::physical_rows`] is
    /// present, because the cached count cannot be trusted. See
    /// [`Self::physical_rows`] for the corresponding row-count lookup behavior.
    ///
    /// # Example
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// for fragment in dataset.get_fragments() {
    ///     fragment.validate().await?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn validate(&self) -> Result<()> {
        self.core.validate().await
    }

    /// Open a [`FragmentSession`], which manages a short-lived session of [`FileFragment`].
    ///
    /// This API works well for users making repeated requests over the same projected schema.
    pub async fn open_session(
        &self,
        projection: &Schema,
        with_row_address: bool,
    ) -> Result<FragmentSession> {
        FragmentSession::open(Arc::new(self.clone()), projection, with_row_address).await
    }

    /// Take rows from this fragment based on the offset in the file.
    ///
    /// This will always return the same number of rows as the input indices.
    /// If indices are out-of-bounds, this will return an error.
    ///
    /// The projection may include the `_rowid` and `_rowaddr` system columns
    /// (for example from [`Schema::project_preserve_system_columns`]). They
    /// are returned in the order they appear in the projection.
    pub async fn take(&self, indices: &[u32], projection: &Schema) -> Result<RecordBatch> {
        self.core.take(indices, projection).await
    }

    /// Read a fragment-local half-open physical row interval without applying deletions.
    ///
    /// Unlike logical range reads, offsets address the immutable rows stored in
    /// the fragment's files. Deleted positions remain present with their stored
    /// column values. Callers can stream the batches into
    /// [`Dataset::write_data_file_part`](super::Dataset::write_data_file_part)
    /// when independently computing a physical-row part.
    ///
    /// ```
    /// # use lance::{dataset::fragment::FileFragment, Result};
    /// # use lance_core::datatypes::Schema;
    /// # async fn read(fragment: &FileFragment, schema: &Schema) -> Result<()> {
    /// let batches = fragment.read_physical_slice(0..100, schema, 1024).await?;
    /// # let _ = batches;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn read_physical_slice(
        &self,
        rows: Range<u64>,
        projection: &Schema,
        batch_size: u32,
    ) -> Result<ReadBatchFutStream> {
        if batch_size == 0 {
            return Err(Error::invalid_input(
                "read_physical_slice batch_size must be greater than zero",
            ));
        }
        let physical_rows = self.physical_rows().await? as u64;
        if rows.start > rows.end || rows.end > physical_rows {
            return Err(Error::invalid_input(format!(
                "physical slice {}..{} is outside fragment {} with {} physical rows",
                rows.start,
                rows.end,
                self.id(),
                physical_rows
            )));
        }
        let offset = i64::try_from(rows.start).map_err(|_| {
            Error::invalid_input(format!(
                "physical slice start {} exceeds the supported scan offset range",
                rows.start
            ))
        })?;
        let limit = i64::try_from(rows.end - rows.start).map_err(|_| {
            Error::invalid_input(format!(
                "physical slice length {} exceeds the supported scan limit range",
                rows.end - rows.start
            ))
        })?;

        // Build a read-only view of this exact fragment without its deletion
        // file. The normal scanner can then apply overlays and Blob descriptor
        // materialization while offsets still address immutable physical rows.
        let mut physical_metadata = self.metadata().clone();
        physical_metadata.deletion_file = None;
        let mut physical_dataset = self.dataset.as_ref().clone();
        let mut physical_manifest = self.dataset.manifest.as_ref().clone();
        physical_manifest.fragments = Arc::new(vec![physical_metadata.clone()]);
        physical_dataset.manifest = Arc::new(physical_manifest);
        let physical_dataset = Arc::new(physical_dataset);
        let fragment = Self::new(physical_dataset.clone(), physical_metadata);
        let mut scanner = fragment.scan();
        let columns = projection
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>();
        scanner.project(&columns)?;
        scanner.batch_size(batch_size as usize);
        scanner.limit(Some(limit), Some(offset))?;

        let has_blob_columns = projection.fields_pre_order().any(|field| field.is_blob());
        if has_blob_columns {
            scanner.with_row_address();
        }
        let stream = scanner.try_into_stream().await?;
        if has_blob_columns {
            let rewrite_plan = Arc::new(super::blob::BlobV2BatchRewritePlan::try_new(
                projection,
                stream.schema().as_ref(),
                false,
                false,
            )?);
            Ok(stream
                .map(move |batch_result| {
                    let physical_dataset = physical_dataset.clone();
                    let rewrite_plan = rewrite_plan.clone();
                    async move {
                        rewrite_plan
                            .transform_batch(&physical_dataset, batch_result?)
                            .await
                    }
                    .boxed()
                })
                .boxed())
        } else {
            Ok(stream
                .map(|batch_result| async move { batch_result }.boxed())
                .boxed())
        }
    }

    /// Get the deletion vector for this fragment, using the cache if available.
    pub async fn get_deletion_vector(&self) -> Result<Option<Arc<DeletionVector>>> {
        self.core.get_deletion_vector().await
    }

    /// Get the file metadata for this fragment, using the cache if available.
    pub async fn get_file_metadata(
        &self,
        file_scheduler: &FileScheduler,
    ) -> Result<Arc<CachedFileMetadata>> {
        self.core.get_file_metadata(file_scheduler).await
    }

    pub async fn get_file_metadata_index(
        &self,
        file_scheduler: &FileScheduler,
        known_schema: Option<(Arc<Schema>, u64)>,
    ) -> Result<Arc<FileMetadataIndex>> {
        self.core
            .get_file_metadata_index(file_scheduler, known_schema)
            .await
    }

    pub(crate) async fn take_rows(
        &self,
        row_offsets: &[u32],
        projection: &Schema,
        read_config: FragReadConfig,
    ) -> Result<RecordBatch> {
        self.core
            .take_rows(row_offsets, projection, read_config)
            .await
    }

    /// Scan this [`FileFragment`].
    ///
    /// See [`Dataset::scan`].
    pub fn scan(&self) -> Scanner {
        Scanner::from_fragment(self.dataset.clone(), self.metadata().clone())
    }

    /// Create an [`Updater`] to append new columns.
    ///
    /// The `columns` parameter is a list of existing columns to be read from
    /// the fragment. They can be used to derive new columns. This is allowed to
    /// be empty.
    ///
    /// The columns `_rowaddr` and `_rowid` can be used to load the row id or row address
    ///
    /// The `schemas` parameter is a tuple of the write schema (just the new fields)
    /// and the full schema (the target schema after the update). If the write
    /// schema is None, it is inferred from the first batch of results. The full
    /// schema is inferred by appending the write schema to the existing schema.
    ///
    /// The `batch_size` parameter can be used to influence how much data is processed
    /// at a time. This can be useful to control memory usage when processing very large
    /// fields. The batch_size will only be used if the dataset is a v2 dataset.  It will
    /// be ignored for v1 datasets.
    ///
    /// The `blob_handling` parameter controls the in-memory representation of blob
    /// columns read by the updater. If unset, the dataset schema is used unchanged.
    pub(crate) async fn updater<T: AsRef<str>>(
        &self,
        columns: Option<&[T]>,
        schemas: Option<(Schema, Schema)>,
        batch_size: Option<u32>,
        blob_handling: Option<BlobHandling>,
    ) -> Result<Updater> {
        let write_version = self
            .dataset
            .manifest
            .data_storage_format
            .lance_file_format();
        self.updater_with_version(columns, schemas, batch_size, blob_handling, write_version)
            .await
    }

    pub(crate) async fn updater_with_version<T: AsRef<str>>(
        &self,
        columns: Option<&[T]>,
        schemas: Option<(Schema, Schema)>,
        batch_size: Option<u32>,
        blob_handling: Option<BlobHandling>,
        write_version: ConcreteFileVersion,
    ) -> Result<Updater> {
        self.updater_with_read_budget(
            columns,
            schemas,
            batch_size,
            blob_handling,
            write_version,
            None,
            None,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn updater_with_read_budget<T: AsRef<str>>(
        &self,
        columns: Option<&[T]>,
        schemas: Option<(Schema, Schema)>,
        batch_size: Option<u32>,
        blob_handling: Option<BlobHandling>,
        write_version: ConcreteFileVersion,
        lhs_read_budget_bytes: Option<u64>,
        v1_pool_budget: Option<u64>,
        v20_codec_pool_budget: Option<u64>,
    ) -> Result<Updater> {
        let mut read_config = FragReadConfig::default();
        let active_data_files =
            if lhs_read_budget_bytes.is_some() || v20_codec_pool_budget.is_some() {
                if let Some(cols) = columns {
                    let non_sys: Vec<&str> = cols
                        .iter()
                        .map(AsRef::as_ref)
                        .filter(|name| {
                            *name != ROW_ADDR
                                && *name != lance_core::ROW_ID
                                && *name != lance_core::ROW_OFFSET
                        })
                        .collect();
                    let field_ids: std::collections::HashSet<i32> = self
                        .schema()
                        .project(&non_sys)
                        .map(|s| s.field_ids().into_iter().collect())
                        .unwrap_or_default();
                    if field_ids.is_empty() {
                        self.metadata().files.len().max(1)
                    } else {
                        self.metadata()
                            .files
                            .iter()
                            .filter(|f| f.fields.iter().any(|id| field_ids.contains(id)))
                            .count()
                            .max(1)
                    }
                } else {
                    self.metadata().files.len().max(1)
                }
            } else {
                1
            };
        if let Some(budget) = lhs_read_budget_bytes {
            // Divide the LHS read budget across active data files participating in this
            // projection so multi-file fragments (after prior column rewrites) do not
            // multiply live merged-batch memory by the number of files.
            let per_file_budget = (budget / active_data_files as u64).max(1);
            // Preserve dataset/caller FileReaderOptions (e.g. validate_on_decode,
            // read_chunk_size) rather than overwriting them with defaults.
            let mut file_reader_options = self
                .dataset
                .file_reader_options()
                .cloned()
                .unwrap_or_default();
            file_reader_options.batch_size_bytes = Some(
                file_reader_options
                    .batch_size_bytes
                    .map_or(per_file_budget, |existing| existing.min(per_file_budget)),
            );
            read_config = read_config.with_file_reader_options(file_reader_options);
        }
        // Divide the operation's V2.0 codec pool cap across active projected data files as
        // well, while keeping it independent of any small caller-set `batch_size_bytes`.
        let per_file_v20_pool =
            v20_codec_pool_budget.map(|p| (p / active_data_files as u64).max(1));
        let updater = Box::pin(self.core.updater_with_version_and_budget(
            columns,
            schemas,
            batch_size,
            blob_handling,
            write_version,
            || super::scanner::get_default_batch_size().unwrap_or(1024),
            read_config,
            v1_pool_budget,
            per_file_v20_pool,
        ))
        .await?;
        let hook = Arc::new(LanceWriteSeedHook::new(self.dataset.session.clone()));
        Ok(Updater::from_runtime(
            self.clone(),
            updater.with_seed_hook(hook),
        ))
    }

    /// Fail-fast pre-decode check for legacy V1 fragments: estimates each row group's
    /// decoded Arrow bytes for `columns` using only offset metadata (16 B per binary
    /// column, zero payload I/O) and rejects cleanly with `NotSupported` before
    /// spilling or decoding if any row group cannot fit in `pool_budget`.
    pub(crate) async fn open_with_v20_codec_pool_budget(
        &self,
        projection: &Schema,
        read_config: FragReadConfig,
        v20_codec_pool_budget: Option<u64>,
    ) -> Result<FragmentReader> {
        self.core
            .open_with_v20_codec_pool_budget(projection, read_config, v20_codec_pool_budget)
            .await
    }

    pub(crate) async fn check_legacy_v1_update_budget(
        &self,
        columns: &[String],
        pool_budget: u64,
    ) -> Result<()> {
        let source_version = self
            .metadata()
            .referenced_lance_files()
            .next()
            .map(|file| file.file_version())
            .transpose()?
            .unwrap_or_else(|| {
                self.dataset
                    .manifest
                    .data_storage_format
                    .lance_file_format()
            });
        if source_version != ConcreteFileVersion::V1 {
            return Ok(());
        }
        let projection_paths: Vec<String> = columns
            .iter()
            .map(String::as_str)
            .filter(|c| *c != ROW_ADDR && *c != lance_core::ROW_ID && *c != lance_core::ROW_OFFSET)
            .map(|c| lance_core::datatypes::format_field_path_minimal(&[c]))
            .collect();
        if projection_paths.is_empty() {
            return Ok(());
        }
        let read_schema = self.schema().project(&projection_paths)?;
        let v1_reader = self
            .core
            .open_v1_fragment_reader(&read_schema, &FragReadConfig::default())
            .await?;
        let frag_id = self.id();
        let v1_ref = &v1_reader;
        futures::stream::iter((0..v1_reader.num_batches()).map(Result::Ok))
            .try_for_each_concurrent(32, move |batch_id| async move {
                let est = v1_ref
                    .estimate_row_group_decoded_bytes(batch_id as i32)
                    .await?;
                if est.max_32bit_col_bytes > i32::MAX as u64 {
                    return Err(Error::not_supported(format!(
                        "Legacy V1 fragment {frag_id} row group {batch_id} contains a 32-bit offset \
                         column of {} bytes (> i32::MAX); compact or migrate to Lance V2 first",
                        est.max_32bit_col_bytes
                    )));
                }
                if est.decoded_bytes.saturating_mul(2) > pool_budget {
                    return Err(Error::not_supported(format!(
                        "Legacy V1 fragment {frag_id} row group {batch_id} requires {} decoded bytes \
                         (2x={} > pool budget {pool_budget} bytes) and cannot be streamed \
                         sub-row-group; rewrite or compact to Lance V2 before updating wide \
                         columns under tight memory",
                        est.decoded_bytes,
                        est.decoded_bytes.saturating_mul(2)
                    )));
                }
                Ok(())
            })
            .await?;
        Ok(())
    }

    pub async fn merge_columns(
        &mut self,
        stream: impl RecordBatchReader + Send + 'static,
        left_on: &str,
        right_on: &str,
    ) -> Result<(Fragment, Schema)> {
        super::merge_join::merge_fragment(self, Box::new(stream), left_on, right_on).await
    }

    #[allow(dead_code)]
    pub(crate) async fn merge(self, join_column: &str, joiner: &HashJoiner) -> Result<Self> {
        super::merge_join::merge_fragment_with_joiner(self, join_column, joiner).await
    }

    /// Same as [`Self::update_columns_with_offsets`] but discards the matched row offsets.
    /// Use [`Self::update_columns_with_offsets`] if you need per-row version metadata for stable row IDs.
    pub async fn update_columns(
        &mut self,
        right_stream: impl RecordBatchReader + Send + 'static,
        left_on: &str,
        right_on: &str,
    ) -> Result<(Fragment, Vec<u32>)> {
        let r = self
            .update_columns_with_offsets(right_stream, left_on, right_on)
            .await?;
        Ok((r.fragment, r.fields_modified))
    }

    /// Same operation as [`Self::update_columns`], and also returns matched physical row offsets for stable row IDs.
    pub async fn update_columns_with_offsets(
        &mut self,
        right_stream: impl RecordBatchReader + Send + 'static,
        left_on: &str,
        right_on: &str,
    ) -> Result<FragmentUpdateColumnsResult> {
        self.update_columns_with_options(
            right_stream,
            left_on,
            right_on,
            UpdateJoinOptions::default(),
        )
        .await
    }

    /// Updates columns using explicit join-strategy and external-resource controls.
    ///
    /// The returned offsets are physical row offsets within this fragment. Existing callers can
    /// continue to use [`Self::update_columns`] or [`Self::update_columns_with_offsets`], which use
    /// [`UpdateJoinOptions::default`].
    ///
    /// ```
    /// # use arrow_array::RecordBatchReader;
    /// # use lance::Result;
    /// # use lance::dataset::UpdateJoinOptions;
    /// # use lance::dataset::fragment::FileFragment;
    /// # async fn update(
    /// #     fragment: &mut FileFragment,
    /// #     updates: impl RecordBatchReader + Send + 'static,
    /// # ) -> Result<()> {
    /// let options = UpdateJoinOptions::default()
    ///     .with_hash_thresholds(500_000, 1024 * 1024 * 1024)
    ///     .with_external_memory_pool_bytes(256 * 1024 * 1024);
    /// fragment
    ///     .update_columns_with_options(updates, "id", "id", options)
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn update_columns_with_options(
        &mut self,
        right_stream: impl RecordBatchReader + Send + 'static,
        left_on: &str,
        right_on: &str,
        options: UpdateJoinOptions,
    ) -> Result<FragmentUpdateColumnsResult> {
        super::update_join::update_columns(self, Box::new(right_stream), left_on, right_on, options)
            .await
    }

    /// Append new columns to the fragment
    ///
    /// This is the fragment-level version of [`Dataset::add_columns`].
    /// Call [`Self::add_columns_with_cleanup`] when the resulting files will be
    /// committed by a separate fallible operation and explicit cleanup is needed.
    pub async fn add_columns(
        &self,
        transforms: NewColumnTransform,
        read_columns: Option<Vec<String>>,
        batch_size: Option<u32>,
    ) -> Result<(Fragment, Schema)> {
        let result = self
            .add_columns_with_cleanup(transforms, read_columns, batch_size)
            .await?;
        Ok((result.fragment, result.schema))
    }

    /// Append new columns while retaining ownership of the staged files.
    ///
    /// This variant is intended for distributed or multi-step callers that
    /// perform the final [`Operation::Merge`] separately. The returned cleanup
    /// token should be dropped after a successful commit and invoked only when
    /// the caller can establish that the commit did not land.
    ///
    /// # Example
    ///
    /// ```
    /// # use lance::Result;
    /// # use lance::dataset::{NewColumnTransform, fragment::FileFragment};
    /// # async fn stage(
    /// #     fragment: &FileFragment,
    /// #     transform: NewColumnTransform,
    /// # ) -> Result<()> {
    /// let staged = fragment
    ///     .add_columns_with_cleanup(transform, None, None)
    ///     .await?;
    ///
    /// // Use staged.fragment and staged.schema in an outer Merge commit.
    /// // If that commit definitively fails, release the staged files:
    /// staged.cleanup.cleanup().await;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// [`Operation::Merge`]: crate::dataset::transaction::Operation::Merge
    pub async fn add_columns_with_cleanup(
        &self,
        transforms: NewColumnTransform,
        read_columns: Option<Vec<String>>,
        batch_size: Option<u32>,
    ) -> Result<FragmentAddColumnsResult> {
        let (fragments, schema, fragments_to_cleanup, _) =
            schema_evolution::add_columns_to_fragments(
                self.dataset.as_ref(),
                transforms,
                read_columns,
                std::slice::from_ref(self),
                batch_size,
            )
            .await?;
        let fragment_count = fragments.len();
        let Ok([fragment]) = <Vec<Fragment> as TryInto<[Fragment; 1]>>::try_into(fragments) else {
            return Err(Error::internal(format!(
                "fragment add-columns produced {} fragments for fragment {}",
                fragment_count,
                self.id()
            )));
        };
        Ok(FragmentAddColumnsResult {
            fragment,
            schema,
            cleanup: FragmentAddColumnsCleanup {
                original_fragment: self.clone(),
                fragments_to_cleanup,
            },
        })
    }

    /// Write new data for columns of this fragment as a standalone data file,
    /// without committing it, and return the
    /// [`DataReplacementGroup`](super::transaction::DataReplacementGroup)
    /// describing it.
    ///
    /// Unlike [`Self::add_columns`], the staged file answers for a field that
    /// already exists, so this recomputes a column rather than appending one.
    ///
    /// `schema` names the fields being written. Each must be a top-level
    /// column the dataset schema already defines, matching its manifest
    /// definition; a column is staged whole, so a nested field cannot be
    /// staged on its own. To recompute a new column, declare it first with an
    /// all-null [`Self::add_columns`], then stage its data. Physical layout
    /// comes from the manifest, so staging cannot change a field's storage
    /// encoding. Batch columns are matched by name at every level, so struct
    /// children may arrive in any order, but a batch whose fields are not
    /// exactly the target's, at every level, is rejected.
    ///
    /// `data` must produce exactly the fragment's physical row count, nulls
    /// included: the file is positionally aligned with the fragment and no
    /// deletion vector is applied on the way in. Batches are pulled one at a
    /// time, so the full column need not be held in memory.
    ///
    /// Callers should take care to set the read version correctly. If this is
    /// not done then multiple replacements to the same field will not be
    /// detected as a conflict.
    pub async fn write_columns(
        &self,
        data: impl Stream<Item = Result<RecordBatch>> + Send,
        schema: &Schema,
    ) -> Result<super::transaction::DataReplacementGroup> {
        self.write_columns_with_file_writer_options(data, schema, FileWriterOptions::default())
            .await
    }

    /// Write replacement column data with runtime file-writer options.
    ///
    /// This has the same format and commit semantics as [`Self::write_columns`].
    /// The options control buffering and execution only; the fragment's
    /// manifest still selects the file grammar and physical layout.
    pub async fn write_columns_with_file_writer_options(
        &self,
        data: impl Stream<Item = Result<RecordBatch>> + Send,
        schema: &Schema,
        file_writer_options: FileWriterOptions,
    ) -> Result<super::transaction::DataReplacementGroup> {
        let write_version = self
            .dataset
            .manifest
            .data_storage_format
            .lance_file_format();
        let data = data.map(|result| result.map(|batch| (batch, None)));
        self.write_column_with_version_and_options(
            data,
            schema,
            write_version,
            file_writer_options,
            false,
        )
        .await
    }

    /// Stage replacement columns using prepared Blob v2 leaves and trusted
    /// payload sources associated with each batch.
    ///
    /// See [`Self::write_columns`] for the schema, row alignment and commit
    /// contract. Each batch can supply [`BlobWriteSources`] for payloads
    /// uploaded into primary dataset storage or resolved from a prior write.
    /// Only the dataset schema's Managed opt-in determines whether the
    /// writer can adopt a completed upload. Requires file version 2.2 or newer.
    ///
    /// ```
    /// # use arrow_array::RecordBatch;
    /// # use lance::{Result, blob::BlobWriteSources, dataset::fragment::FileFragment};
    /// # use lance_core::datatypes::Schema;
    /// # use lance_file::writer::FileWriterOptions;
    /// # async fn example(fragment: &FileFragment, batch: RecordBatch, schema: &Schema,
    /// #   sources: BlobWriteSources) -> Result<()> {
    /// let replacement = fragment.write_columns_with_blob_sources(
    ///     futures::stream::iter([Ok((batch, sources))]), schema, FileWriterOptions::default(),
    /// ).await?;
    /// # let _ = replacement;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn write_columns_with_blob_sources(
        &self,
        data: impl Stream<Item = Result<(RecordBatch, BlobWriteSources)>> + Send,
        schema: &Schema,
        file_writer_options: FileWriterOptions,
    ) -> Result<super::transaction::DataReplacementGroup> {
        let write_version = self
            .dataset
            .manifest
            .data_storage_format
            .lance_file_format();
        if !versions::writes_blob_v2(write_version) {
            return Err(Error::not_supported(
                "Column writes with Blob sources require Lance file version 2.2 or later",
            ));
        }
        let data = data.map(|result| result.map(|(batch, sources)| (batch, Some(sources))));
        self.write_column_with_version_and_options(
            data,
            schema,
            write_version,
            file_writer_options,
            true,
        )
        .await
    }

    /// Write replacement column data using an exact V2 data file version.
    ///
    /// The input and commit requirements are the same as [`Self::write_columns`].
    /// V1 targets and legacy datasets are not supported.
    /// When the version differs from the manifest default, the commit that
    /// publishes the returned replacement group derives the mixed-version
    /// capability from its final manifest.
    ///
    /// ```
    /// # use lance::{dataset::fragment::FileFragment, Result};
    /// # use lance_core::datatypes::Schema;
    /// # use lance_file::version::ConcreteFileVersion;
    /// # async fn example(fragment: &FileFragment, batch: arrow_array::RecordBatch, schema: &Schema) -> Result<()> {
    /// let replacement = fragment.write_column_with_version(
    ///     futures::stream::iter([Ok(batch)]), schema, ConcreteFileVersion::V2_2,
    /// ).await?;
    /// // Commit the replacement with Operation::DataReplacement.
    /// # Ok(())
    /// # }
    /// ```
    pub async fn write_column_with_version(
        &self,
        data: impl Stream<Item = Result<RecordBatch>> + Send,
        schema: &Schema,
        write_version: ConcreteFileVersion,
    ) -> Result<super::transaction::DataReplacementGroup> {
        let data = data.map(|result| result.map(|batch| (batch, None)));
        self.write_column_with_version_and_options(
            data,
            schema,
            write_version,
            FileWriterOptions::default(),
            false,
        )
        .await
    }

    async fn write_column_with_version_and_options(
        &self,
        data: impl Stream<Item = Result<(RecordBatch, Option<BlobWriteSources>)>> + Send,
        schema: &Schema,
        write_version: ConcreteFileVersion,
        file_writer_options: FileWriterOptions,
        has_blob_sources: bool,
    ) -> Result<super::transaction::DataReplacementGroup> {
        let hook = LanceWriteSeedHook::new(self.dataset.session.clone());
        Box::pin(self.core.write_column_with_version_and_options(
            data,
            schema,
            write_version,
            file_writer_options,
            has_blob_sources,
            Some(&hook),
        ))
        .await
    }

    /// Stage a data overlay supplying new values for a subset of this fragment's
    /// cells, without rewriting its base data files.
    ///
    /// `schema` declares the fields the overlay may supply, by the dataset's own
    /// field ids, exactly as [`Self::write_columns`] does. Values are then fed to
    /// the returned writer keyed by `_rowaddr`; see [`OverlayWriter`] for the
    /// ordering and coverage rules it enforces, and for how to finish or discard
    /// what it stages.
    ///
    /// An overlay is the cheap way to fill a small fraction of a column: write
    /// cost is proportional to the cells supplied, rows keep their addresses, and
    /// no existing values are re-read to carry them forward. It costs a merge on
    /// every later read of the cells it covers, so a dense fill of a whole column
    /// is better served by [`Self::write_columns`].
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use arrow_array::RecordBatch;
    /// # use futures::TryStreamExt;
    /// # use lance::Dataset;
    /// # use lance::dataset::transaction::Operation;
    /// # use lance::dataset::WriteDestination;
    /// # use lance_core::Result;
    /// # async fn backfill(
    /// #     dataset: Arc<Dataset>,
    /// #     mut values: impl futures::TryStream<Ok = RecordBatch, Error = lance_core::Error> + Unpin,
    /// #     field_id: i32,
    /// # ) -> Result<()> {
    /// let read_version = dataset.version().version;
    /// let fragment = dataset.get_fragment(0).expect("fragment 0 exists");
    /// let schema = dataset.schema().project_by_ids(&[field_id], true);
    ///
    /// let mut overlay = fragment.write_overlay(&schema).await?;
    /// // Each batch carries `_rowaddr` plus the fields being filled, for the
    /// // rows it has values for. Addresses must strictly ascend per field.
    /// while let Some(batch) = values.try_next().await? {
    ///     overlay.write_batch(&batch).await?;
    /// }
    ///
    /// if let Some(group) = overlay.finish().await? {
    ///     Dataset::commit(
    ///         WriteDestination::Dataset(dataset),
    ///         Operation::DataOverlay { groups: vec![group] },
    ///         Some(read_version),
    ///         None,
    ///         None,
    ///         Arc::new(Default::default()),
    ///         false,
    ///     )
    ///     .await?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn write_overlay(
        &self,
        schema: &Schema,
    ) -> std::result::Result<OverlayWriter, WriteOverlayError> {
        Box::pin(self.core.write_overlay(schema)).await
    }

    /// Delete rows from the fragment.
    ///
    /// If all rows are deleted, returns `Ok(None)`. Otherwise, returns a new
    /// fragment with the updated deletion vector. This must be persisted to
    /// the manifest.
    pub async fn delete(self, predicate: &str) -> Result<Option<Self>> {
        // Load existing deletion vector
        let mut deletion_vector = self
            .get_deletion_vector()
            .await?
            .unwrap_or_default()
            .as_ref()
            .clone();

        let starting_length = deletion_vector.len();

        // scan with predicate and row addresses
        let mut scanner = self.scan();

        let predicate_lower = predicate.trim().to_lowercase();
        if predicate_lower == "true" {
            return Ok(None);
        } else if predicate_lower == "false" {
            return Ok(Some(self));
        }

        scanner
            .with_row_address()
            .filter(predicate)?
            .project::<&str>(&[])?;

        // if predicate is `true`, delete the whole fragment
        // else if predicate is `false`, filter the predicate
        // We do this on the expression level after expression optimization has
        // occurred so we also catch expressions that are equivalent to `true`
        if let Some(predicate) = &scanner.get_expr_filter()? {
            if matches!(
                predicate,
                Expr::Literal(ScalarValue::Boolean(Some(false)), _)
            ) {
                return Ok(Some(self));
            }
            if matches!(
                predicate,
                Expr::Literal(ScalarValue::Boolean(Some(true)), _)
            ) {
                return Ok(None);
            }
        }

        // As we get row addrs, add them into our deletion vector
        scanner
            .try_into_stream()
            .await?
            .try_for_each(|batch| {
                let array = batch[ROW_ADDR].clone();
                let int_array: &UInt64Array = as_primitive_array(array.as_ref());

                // _rowaddr is global, not within fragment level. The high bits
                // are the fragment_id, the low bits are the row_id within the
                // fragment.
                let local_row_ids = int_array.values().iter().map(|v| *v as u32);

                deletion_vector.extend(local_row_ids);
                futures::future::ready(Ok(()))
            })
            .await?;

        // If we haven't deleted any additional rows, we can return the fragment as-is.
        if deletion_vector.len() == starting_length {
            return Ok(Some(self));
        }

        self.write_deletions(deletion_vector).await
    }

    pub async fn extend_deletions(
        self,
        new_deletions: impl IntoIterator<Item = u32>,
    ) -> Result<Option<Self>> {
        let Self { dataset, core } = self;
        Ok(Box::pin(core.extend_deletions(new_deletions))
            .await?
            .map(|core| Self { dataset, core }))
    }

    async fn write_deletions(self, deletion_vector: DeletionVector) -> Result<Option<Self>> {
        let Self { dataset, core } = self;
        Ok(Box::pin(core.write_deletions(deletion_vector))
            .await?
            .map(|core| Self { dataset, core }))
    }
}

impl From<FileFragment> for Fragment {
    fn from(fragment: FileFragment) -> Self {
        fragment.core.into()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::dataset::rowids::load_row_id_sequence;
    use arrow_array::cast::AsArray;
    use arrow_array::types::UInt64Type;
    use lance_core::ROW_ID;
    use lance_core::utils::address::RowAddress;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datagen::{RowCount, array, gen_batch};
    use lance_file::version::LanceFileVersion;
    use rstest::rstest;

    use super::*;
    use crate::session::Session;

    pub mod demand_row_ids {
        use super::*;
        use arrow_array::types::Int32Type;
        use lance_datagen::ArrayGeneratorExt;
        use lance_io::object_store::{ObjectStoreRegistry, WrappingObjectStore, uri_to_url};
        use lance_io::utils::tracking_store::{IOTracker, IoStats};
        use lance_table::format::{ROW_ID_FIELD_ID, RowIdMeta};
        use pretty_assertions::assert_eq;

        use crate::dataset::builder::DatasetBuilder;
        use crate::dataset::optimize::{CompactionMode, CompactionOptions, compact_files};
        use crate::dataset::rowids::{
            INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, SPILL_ROW_LINEAGE_CONFIG_KEY,
        };
        use crate::index::DatasetIndexExt;
        use crate::utils::test::FailingProxyStore;
        use lance_index::{IndexType, scalar::ScalarIndexParams};

        // Binary-copy compaction gives each output a separate lineage-only file,
        // so its reads cannot be confused with user-column or footer reads.
        pub async fn fixture(spill: bool) -> (TempStrDir, Dataset) {
            let dir = TempStrDir::default();
            // Normalize the file URL first so Windows drive letters remain in
            // the path, rather than being parsed as the custom scheme's host.
            let uri = uri_to_url(dir.as_str()).unwrap().as_str().replacen(
                "file:",
                "file-object-store:",
                1,
            );
            let data = gen_batch()
                .col("i", array::step::<Int32Type>())
                .col("n", array::fill::<Int32Type>(0).with_random_nulls(1.0))
                .into_reader_rows(RowCount::from(6), lance_datagen::BatchCount::from(4));
            let mut dataset = Dataset::write(
                data,
                &uri,
                Some(WriteParams {
                    enable_stable_row_ids: true,
                    max_rows_per_file: 6,
                    data_storage_version: Some(LanceFileVersion::Stable),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            if spill {
                dataset
                    .update_config([
                        (SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
                        (INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
                    ])
                    .await
                    .unwrap();
            }
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 12,
                    // The assertions use the original row order; concurrent
                    // compaction commits its outputs in completion order.
                    num_threads: Some(1),
                    compaction_mode: Some(CompactionMode::ForceBinaryCopy),
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert_eq!(dataset.get_fragments().len(), 2);
            for fragment in dataset.get_fragments() {
                assert_eq!(
                    matches!(fragment.metadata().row_id_meta, Some(RowIdMeta::Column)),
                    spill
                );
            }
            dataset.delete("i % 6 = 1").await.unwrap();
            // Disable both caches so sharing across cloned readers, including
            // concurrent reads, cannot accidentally be supplied by the session.
            let dataset = DatasetBuilder::from_uri(&uri)
                .with_session(Arc::new(Session::new(
                    0,
                    0,
                    Arc::new(ObjectStoreRegistry::default()),
                )))
                .load()
                .await
                .unwrap();
            (dir, dataset)
        }

        pub fn lineage_reads(stats: &IoStats, fragment: &FileFragment) -> usize {
            let file = fragment
                .metadata()
                .row_lineage_file(ROW_ID_FIELD_ID)
                .unwrap()
                .unwrap();
            stats
                .requests
                .iter()
                .filter(|request| request.path.as_ref().ends_with(&file.path))
                .count()
        }

        #[rstest]
        #[case::payload(false)]
        #[case::row_address_only(true)]
        #[tokio::test]
        async fn skips_unused_sequence(#[case] addresses_only: bool) {
            let (_dir, dataset) = fixture(true).await;
            let fragment = dataset.get_fragments().remove(0);
            let projection = if addresses_only {
                dataset.schema().project::<&str>(&[]).unwrap()
            } else {
                dataset.schema().clone()
            };
            dataset.table_state.object_store.io_stats_incremental();
            let reader = fragment
                .open(
                    &projection,
                    FragReadConfig::default().with_row_address(addresses_only),
                )
                .await
                .unwrap();
            let batch = reader.read_range_as_batch(0..12).await.unwrap();
            assert_eq!(batch.num_rows(), 10);
            let stats = dataset.table_state.object_store.io_stats_incremental();
            assert_eq!(lineage_reads(&stats, &fragment), 0, "{stats:?}");
            if addresses_only {
                let expected: Vec<u64> = (0..12)
                    .filter(|i| i % 6 != 1)
                    .map(|i| RowAddress::new_from_parts(fragment.id() as u32, i).into())
                    .collect();
                assert_eq!(
                    batch[ROW_ADDR]
                        .as_primitive::<UInt64Type>()
                        .values()
                        .as_ref(),
                    expected
                );
            } else {
                assert_eq!(batch["n"].null_count(), 10);
                assert!(
                    stats.read_bytes > 0,
                    "user data and metadata must still be read"
                );
            }
        }

        #[rstest]
        #[case::payload(false)]
        #[case::row_address_only(true)]
        #[tokio::test]
        async fn skips_unused_scan_sequence(#[case] addresses_only: bool) {
            let (_dir, dataset) = fixture(true).await;
            let mut scanner = dataset.scan();
            if addresses_only {
                scanner.project::<&str>(&[]).unwrap().with_row_address();
            }
            dataset.table_state.object_store.io_stats_incremental();
            let batch = scanner.try_into_batch().await.unwrap();
            assert_eq!(batch.num_rows(), 20);
            let stats = dataset.table_state.object_store.io_stats_incremental();
            for fragment in dataset.get_fragments() {
                assert_eq!(lineage_reads(&stats, &fragment), 0, "{stats:?}");
            }
        }

        #[rstest]
        #[case::inline(false)]
        #[case::spilled(true)]
        #[tokio::test]
        async fn late_ids_on_cloned_reader(#[case] spill: bool) {
            let (_dir, dataset) = fixture(spill).await;
            for (index, fragment) in dataset.get_fragments().into_iter().enumerate() {
                let reader = fragment
                    .open(dataset.schema(), FragReadConfig::default())
                    .await
                    .unwrap();
                let mut ids_reader = reader.clone();
                ids_reader.with_row_id().with_row_address();
                let batch = ids_reader
                    .take_as_batch(&[0, 2, 2, 5, 11], None)
                    .await
                    .unwrap();
                let expected = [0, 2, 2, 5, 11].map(|i| (index * 12 + i) as u64);
                assert_eq!(
                    batch[ROW_ID].as_primitive::<UInt64Type>().values().as_ref(),
                    expected
                );
                assert_eq!(batch["n"].null_count(), expected.len());
                assert!(
                    reader
                        .read_range_as_batch(0..2)
                        .await
                        .unwrap()
                        .column_by_name(ROW_ID)
                        .is_none()
                );
                let batches = ids_reader
                    .read_ranges(Arc::from([0..3, 5..8]), 2)
                    .await
                    .unwrap()
                    .buffered(2)
                    .try_collect::<Vec<_>>()
                    .await
                    .unwrap();
                let actual = batches
                    .iter()
                    .flat_map(|batch| {
                        batch[ROW_ID]
                            .as_primitive::<UInt64Type>()
                            .values()
                            .iter()
                            .copied()
                    })
                    .collect::<Vec<_>>();
                assert_eq!(actual, [0, 2, 5, 6].map(|i| (index * 12 + i) as u64));
                let logical = ids_reader
                    .read_range(1..3, 2)
                    .await
                    .unwrap()
                    .buffered(1)
                    .try_collect::<Vec<_>>()
                    .await
                    .unwrap();
                assert_eq!(
                    logical[0][ROW_ID]
                        .as_primitive::<UInt64Type>()
                        .values()
                        .as_ref(),
                    [(index * 12 + 2) as u64, (index * 12 + 3) as u64]
                );
                let mut null_reader = ids_reader.clone();
                null_reader.with_make_deletions_null();
                let null_batch = null_reader.read_range_as_batch(0..3).await.unwrap();
                assert_eq!(
                    null_batch[ROW_ID]
                        .as_primitive::<UInt64Type>()
                        .iter()
                        .collect::<Vec<_>>(),
                    [
                        Some((index * 12) as u64),
                        None,
                        Some((index * 12 + 2) as u64)
                    ]
                );
                assert_eq!(
                    ids_reader
                        .take_as_batch(&[], None)
                        .await
                        .unwrap()
                        .num_rows(),
                    0
                );
            }
            let batch = dataset
                .scan()
                .filter("i >= 10 AND n IS NULL")
                .unwrap()
                .with_row_id()
                .try_into_batch()
                .await
                .unwrap();
            let expected: Vec<u64> = (10..24).filter(|i| i % 6 != 1).collect();
            assert_eq!(
                batch[ROW_ID].as_primitive::<UInt64Type>().values().as_ref(),
                expected
            );
        }

        #[tokio::test]
        async fn indexed_scan_skips_stable_id_mapping_for_a_fresh_index() {
            // A freshly built scalar index is address-domain, even on a
            // stable-row-id dataset, so the scalar-index scan path consumes
            // its result directly — no per-fragment row-id-sequence read is
            // needed to map it back to physical offsets.
            let (_dir, mut dataset) = fixture(true).await;
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    None,
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            let mut scanner = dataset.scan();
            scanner
                .project(&["i"])
                .unwrap()
                .filter("i >= 10 AND i < 17")
                .unwrap();
            let plan = scanner.explain_plan(false).await.unwrap();
            assert!(plan.contains("ScalarIndex"), "{plan}");
            dataset.table_state.object_store.io_stats_incremental();
            let batch = scanner.try_into_batch().await.unwrap();
            assert_eq!(
                batch["i"].as_primitive::<Int32Type>().values().as_ref(),
                [10, 11, 12, 14, 15, 16]
            );
            let stats = dataset.table_state.object_store.io_stats_incremental();
            for fragment in dataset.get_fragments() {
                assert_eq!(
                    lineage_reads(&stats, &fragment),
                    0,
                    "address-domain index results need no stable-to-physical mapping: {stats:?}"
                );
            }
        }

        #[tokio::test]
        async fn shared_load_retries_and_preserves_request_store() {
            let (_dir, dataset) = fixture(true).await;
            let failures = Arc::new(FailingProxyStore::new());
            let tracker = Arc::new(IOTracker::default());
            let request_dataset = dataset.with_object_store_wrappers([
                failures.clone() as Arc<dyn WrappingObjectStore>,
                tracker.clone() as Arc<dyn WrappingObjectStore>,
            ]);
            let fragment = request_dataset.get_fragments().remove(0);
            let mut reader = fragment
                .open(
                    &dataset.schema().project::<&str>(&[]).unwrap(),
                    FragReadConfig::default().with_row_address(true),
                )
                .await
                .unwrap();
            reader.with_row_id();
            tracker.incremental_stats();
            failures.fail_when("get_opts", ".lance", "retry deferred lineage read");
            let error = reader.read_range_as_batch(0..3).await.unwrap_err();
            assert!(matches!(error, Error::IO { .. }), "{error:?}");
            assert!(
                error.to_string().contains("retry deferred lineage read"),
                "{error}"
            );
            failures.clear_fail_when("get_opts", ".lance");
            tracker.incremental_stats();
            let cloned = reader.clone();
            let (first, second) = tokio::join!(
                reader.read_range_as_batch(0..3),
                cloned.read_range_as_batch(5..8)
            );
            assert_eq!(
                first.unwrap()[ROW_ID]
                    .as_primitive::<UInt64Type>()
                    .values()
                    .as_ref(),
                [0, 2]
            );
            assert_eq!(
                second.unwrap()[ROW_ID]
                    .as_primitive::<UInt64Type>()
                    .values()
                    .as_ref(),
                [5, 6]
            );
            let first_load = tracker.incremental_stats();
            assert!(
                lineage_reads(&first_load, &fragment) > 0,
                "late load must use this request's store"
            );
            reader.read_range_as_batch(2..3).await.unwrap();
            assert_eq!(
                tracker.incremental_stats().read_iops,
                0,
                "clones must retain the loaded sequence even with the session cache disabled"
            );
            load_row_id_sequence(&request_dataset, fragment.metadata())
                .await
                .unwrap();
            let single_load = tracker.incremental_stats();
            assert_eq!(
                first_load.read_iops, single_load.read_iops,
                "concurrent clones must perform only one sequence load"
            );
            assert_eq!(first_load.read_bytes, single_load.read_bytes);
        }
    }
}
