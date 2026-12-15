// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

mod decoded_width;
mod v1;
mod v2;

#[doc(hidden)]
pub use v1::V1FragmentReader;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use arrow_array::{RecordBatch, new_null_array};
use arrow_schema::{DataType, Schema as ArrowSchema};
use futures::future::{BoxFuture, try_join_all};
use futures::{FutureExt, StreamExt, TryFutureExt};
use lance_core::cache::{CacheKey, CacheKeySchema, KeyBuilder};
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::{Error, Result, datatypes::Schema};
use lance_encoding::decoder::DecoderPlugins;
use lance_file::reader::{
    CachedFileMetadata, FileMetadataIndex, ProjectedFileReader, ReadEstimate, ReadEstimates,
};
use lance_file::version::ConcreteFileVersion;
use lance_file::{LanceEncodingsIo, versions as file_versions};
use lance_io::scheduler::{FileScheduler, ScanScheduler, SchedulerConfig};
use lance_table::format::{DataFile, Fragment};
use lance_table::utils::stream::{ReadBatchTask, ReadBatchTaskStream};

use super::FragmentOpenCache;
use super::open_cache::{FileOpenState, PhysicalProjection};
use super::read_context::FragmentReadContext;
use super::{FileFragment, FragReadConfig};
use crate::read_budget::DecodedColumnWidths;

/// A trait for file readers to be implemented by both the v1 and v2 readers
///
/// The `read_*_tasks` methods are async because for v2 files they drive
/// the decode scheduler's `initialize` step (and, for small reads, the
/// synchronous scheduling that follows) before returning the stream.
/// Doing that work here keeps it on whichever task awaits this call —
/// typically a per-fragment `tokio::spawn` — instead of smuggling it
/// into the first poll of the returned stream.
#[allow(clippy::len_without_is_empty)]
pub trait GenericFileReader: std::fmt::Debug + Send + Sync {
    /// Reads the requested range of rows from the file, returning as a stream
    /// of tasks.
    fn read_range_tasks(
        &self,
        range: Range<u64>,
        batch_size: u32,
        projection: Arc<lance_core::datatypes::Schema>,
    ) -> BoxFuture<'_, Result<ReadBatchTaskStream>>;
    /// Reads the requested ranges of rows from the file, only supported by v2
    fn read_ranges_tasks(
        &self,
        ranges: Arc<[Range<u64>]>,
        batch_size: u32,
        projection: Arc<lance_core::datatypes::Schema>,
    ) -> BoxFuture<'_, Result<ReadBatchTaskStream>>;
    /// Reads all rows from the file, returning as a stream of tasks
    fn read_all_tasks(
        &self,
        batch_size: u32,
        projection: Arc<lance_core::datatypes::Schema>,
    ) -> BoxFuture<'_, Result<ReadBatchTaskStream>>;
    /// Take specific rows from the file, returning as a stream of tasks
    fn take_all_tasks(
        &self,
        indices: &[u32],
        batch_size: u32,
        projection: Arc<lance_core::datatypes::Schema>,
        take_priority: Option<u32>,
    ) -> BoxFuture<'_, Result<ReadBatchTaskStream>>;

    /// Estimates what reading `ranges` (sorted and disjoint) of `projection`
    /// loads. Readers that cannot read ranges (v1) report nothing.
    fn estimate_read(
        &self,
        _ranges: Arc<[Range<u64>]>,
        _projection: Arc<Schema>,
    ) -> BoxFuture<'_, Result<ReadEstimate>> {
        futures::future::ready(Ok(ReadEstimate::default())).boxed()
    }

    /// Estimate a read for a budget that learns from decoding. Readers with
    /// width information supply an initial estimate alongside the baseline.
    #[doc(hidden)]
    fn estimate_read_for_budget(
        &self,
        ranges: Arc<[Range<u64>]>,
        projection: Arc<Schema>,
    ) -> BoxFuture<'_, Result<ReadEstimates>> {
        self.estimate_read(ranges, projection)
            .map_ok(ReadEstimates::from)
            .boxed()
    }

    /// Estimate a budgeted read with optional caller-supplied decoded widths.
    /// Readers that cannot use hints keep their existing budget estimate.
    #[doc(hidden)]
    fn estimate_read_with_decoded_widths<'a>(
        &'a self,
        ranges: Arc<[Range<u64>]>,
        projection: Arc<Schema>,
        _widths: Option<&'a DecodedColumnWidths>,
    ) -> BoxFuture<'a, Result<ReadEstimates>> {
        self.estimate_read_for_budget(ranges, projection)
    }

    /// Track contiguous decode units belonging to a planned whole-file read.
    #[doc(hidden)]
    fn observe_widths_across_units(&mut self) {}

    /// Return the number of rows in the file
    fn len(&self) -> u32;

    /// Schema of the reader
    fn projection(&self) -> &Arc<Schema>;

    /// Get storage statistics for this file (ignored by v1 reader)
    fn storage_stats(&self) -> Result<Vec<(u32, u64)>>;

    // Clone the reader, this is needed because Box<dyn Foo: Clone> doesn't
    // implement Clone
    fn clone_box(&self) -> Box<dyn GenericFileReader>;

    /// A clone whose I/O is also recorded into `stats`. Readers that cannot
    /// record (v1, all-null) return a plain clone.
    fn with_io_stats(&self, _stats: Arc<dyn IoStatsRecorder>) -> Box<dyn GenericFileReader> {
        self.clone_box()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MetadataMode {
    LazyAllowed,
    Full,
    /// An overlay reader opened before admission and reused across read units.
    Overlay,
}

impl FileFragment {
    /// Use a plausible persisted suffix to fetch full metadata in one scheduled read.
    /// Invalid or over-budget hints preserve footer-directed loading as the fallback.
    pub(crate) fn full_metadata_read_size(
        data_file: &DataFile,
        io_buffer_size: u64,
    ) -> Option<usize> {
        FragmentReadContext::full_metadata_read_size(data_file, io_buffer_size)
    }

    pub(crate) async fn open_reader(
        &self,
        data_file: &DataFile,
        projection: Option<&Schema>,
        read_config: &FragReadConfig,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> Result<Option<Box<dyn GenericFileReader>>> {
        self.read_context()
            .open_reader(&self.metadata, data_file, projection, read_config, io_stats)
            .await
    }

    /// Open a file with the full metadata required for storage statistics.
    #[doc(hidden)]
    pub async fn open_reader_with_full_metadata(
        &self,
        data_file: &DataFile,
        projection: Option<&Schema>,
        read_config: &FragReadConfig,
    ) -> Result<Option<Box<dyn GenericFileReader>>> {
        self.read_context()
            .open_reader_with_full_metadata(data_file, projection, read_config)
            .await
    }

    /// Open the base data files with the full metadata required for storage statistics.
    #[doc(hidden)]
    pub async fn open_readers_with_full_metadata(
        &self,
        projection: &Schema,
        read_config: &FragReadConfig,
    ) -> Result<Vec<Box<dyn GenericFileReader>>> {
        self.read_context()
            .open_readers_with_full_metadata(&self.metadata, projection, read_config)
            .await
    }

    /// Get the file metadata for this fragment, using the cache if available.
    pub async fn get_file_metadata(
        &self,
        file_scheduler: &FileScheduler,
    ) -> Result<Arc<CachedFileMetadata>> {
        self.read_context().get_file_metadata(file_scheduler).await
    }

    #[cfg(test)]
    pub(super) fn file_open_state(
        &self,
        data_file: &DataFile,
        projection: Option<&Schema>,
        open_cache: Option<&FragmentOpenCache>,
    ) -> Result<Arc<FileOpenState>> {
        self.read_context()
            .file_open_state(data_file, projection, open_cache)
    }

    #[cfg(test)]
    fn read_fits_io_buffer(read_size: usize, io_buffer_size: u64) -> bool {
        FragmentReadContext::read_fits_io_buffer(read_size, io_buffer_size)
    }

    pub async fn get_file_metadata_index(
        &self,
        file_scheduler: &FileScheduler,
        known_schema: Option<(Arc<Schema>, u64)>,
    ) -> Result<Arc<FileMetadataIndex>> {
        self.read_context()
            .get_file_metadata_index(file_scheduler, known_schema)
            .await
    }
}

impl FragmentReadContext {
    /// Keep a speculative tail read within byte backpressure; zero means unbounded.
    fn read_fits_io_buffer(read_size: usize, io_buffer_size: u64) -> bool {
        io_buffer_size == 0
            || u64::try_from(read_size).is_ok_and(|read_size| read_size <= io_buffer_size)
    }

    /// Use a plausible persisted suffix to fetch full metadata in one scheduled read.
    /// Invalid or over-budget hints preserve footer-directed loading as the fallback.
    pub(crate) fn full_metadata_read_size(
        data_file: &DataFile,
        io_buffer_size: u64,
    ) -> Option<usize> {
        let metadata_size = data_file.file_metadata_size_bytes?;
        let file_size = data_file.file_size_bytes.get()?;
        if metadata_size > file_size || metadata_size.get() < lance_file::reader::FOOTER_LEN as u64
        {
            return None;
        }
        let metadata_size = usize::try_from(metadata_size.get()).ok()?;
        Self::read_fits_io_buffer(metadata_size, io_buffer_size).then_some(metadata_size)
    }

    pub(crate) async fn open_reader(
        &self,
        fragment: &Fragment,
        data_file: &DataFile,
        projection: Option<&Schema>,
        read_config: &FragReadConfig,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> Result<Option<Box<dyn GenericFileReader>>> {
        self.open_reader_impl(
            fragment,
            data_file,
            projection,
            read_config,
            None,
            MetadataMode::LazyAllowed,
            io_stats,
            None,
        )
        .await
    }

    /// Open an overlay without buffering any part of its value columns.
    /// The returned reader can be reused with a recorder for each read unit.
    pub(crate) async fn open_overlay_reader_for_estimate(
        &self,
        fragment: &Fragment,
        data_file: &DataFile,
        projection: &Schema,
        read_config: &FragReadConfig,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> Result<Option<Box<dyn GenericFileReader>>> {
        self.open_reader_impl(
            fragment,
            data_file,
            Some(projection),
            read_config,
            None,
            MetadataMode::Overlay,
            io_stats,
            None,
        )
        .await
    }

    /// Open a file with the full metadata required for storage statistics.
    pub(crate) async fn open_reader_with_full_metadata(
        &self,
        data_file: &DataFile,
        projection: Option<&Schema>,
        read_config: &FragReadConfig,
    ) -> Result<Option<Box<dyn GenericFileReader>>> {
        self.open_reader_impl_unframed(
            None,
            data_file,
            projection,
            read_config,
            None,
            MetadataMode::Full,
            None,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    fn open_reader_impl<'a>(
        &'a self,
        fragment: &'a Fragment,
        data_file: &'a DataFile,
        projection: Option<&'a Schema>,
        read_config: &'a FragReadConfig,
        open_cache: Option<&'a FragmentOpenCache>,
        metadata_mode: MetadataMode,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
        v20_codec_pool_budget: Option<u64>,
    ) -> BoxFuture<'a, Result<Option<Box<dyn GenericFileReader>>>> {
        self.open_reader_impl_unframed(
            Some(fragment),
            data_file,
            projection,
            read_config,
            open_cache,
            metadata_mode,
            io_stats,
            v20_codec_pool_budget,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_reader_impl_unframed<'a>(
        &'a self,
        fragment: Option<&'a Fragment>,
        data_file: &'a DataFile,
        projection: Option<&'a Schema>,
        read_config: &'a FragReadConfig,
        open_cache: Option<&'a FragmentOpenCache>,
        metadata_mode: MetadataMode,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
        v20_codec_pool_budget: Option<u64>,
    ) -> BoxFuture<'a, Result<Option<Box<dyn GenericFileReader>>>> {
        async move {
            match data_file.file_version()? {
                ConcreteFileVersion::V1 => {
                    let fragment_id = fragment.map(|f| f.id as u32).unwrap_or(0);
                    Ok(self
                        .open_v1_reader(fragment_id, data_file, projection)
                        .await?
                        .map(|reader| Box::new(reader) as Box<dyn GenericFileReader>))
                }
                ConcreteFileVersion::V2_0
                | ConcreteFileVersion::V2_1
                | ConcreteFileVersion::V2_2
                | ConcreteFileVersion::V2_3 => {
                    self.open_current_file_reader(
                        fragment,
                        data_file,
                        projection,
                        read_config,
                        open_cache,
                        metadata_mode,
                        io_stats,
                        v20_codec_pool_budget,
                    )
                    .await
                }
            }
        }
        .boxed()
    }

    /// Layout-dependent state for opening `data_file`, served from
    /// `open_cache` when it applies to this context schema and projection.
    pub(super) fn file_open_state(
        &self,
        data_file: &DataFile,
        projection: Option<&Schema>,
        open_cache: Option<&FragmentOpenCache>,
    ) -> Result<Arc<FileOpenState>> {
        let cache = match (projection, open_cache) {
            (Some(projection), Some(cache)) if cache.applies_to(self.metadata(), projection) => {
                Some(cache)
            }
            _ => None,
        };
        if let Some(state) = cache.and_then(|cache| cache.get(data_file)) {
            return Ok(state);
        }

        let full_schema = self.schema();
        let projection = projection.unwrap_or(full_schema);
        let schema_per_file = Arc::new(data_file_projection(
            projection,
            &data_file_schema_for_projection(full_schema, data_file, projection),
        )?);
        let field_id_to_column_idx = Arc::new(BTreeMap::from_iter(
            data_file
                .fields
                .iter()
                .copied()
                .zip(data_file.column_indices.iter().copied())
                .filter_map(|(field_id, column_index)| {
                    (column_index >= 0).then_some((field_id as u32, column_index as u32))
                }),
        ));
        let mut state = FileOpenState {
            fields: data_file.fields.clone(),
            column_indices: data_file.column_indices.clone(),
            file_major_version: data_file.file_major_version,
            file_minor_version: data_file.file_minor_version,
            data_file_schema: OnceLock::new(),
            schema_per_file,
            field_id_to_column_idx,
            physical: None,
        };
        if !state.schema_per_file.fields.is_empty() {
            let file_version = data_file.file_version()?;
            let has_blob_v2 = state
                .schema_per_file
                .fields_pre_order()
                .any(|field| field.is_blob_v2());
            let legacy_blobs = match file_version {
                ConcreteFileVersion::V2_0 | ConcreteFileVersion::V2_1 => Some(
                    state
                        .schema_per_file
                        .fields_pre_order()
                        .filter(|field| field.is_blob_v2())
                        .map(|field| field.id)
                        .collect(),
                ),
                ConcreteFileVersion::V2_2 if has_blob_v2 => None,
                _ => Some(HashSet::new()),
            };
            if let Some(legacy_blobs) = legacy_blobs {
                state.physical = Some(Self::physical_projection(
                    file_version,
                    &state,
                    legacy_blobs,
                )?);
            }
        }
        let state = Arc::new(state);
        Ok(match cache {
            Some(cache) => cache.insert(state),
            None => state,
        })
    }

    fn physical_projection(
        file_version: ConcreteFileVersion,
        state: &FileOpenState,
        legacy_blobs: HashSet<i32>,
    ) -> Result<PhysicalProjection> {
        let reader_projection = v2::read_projection(
            file_version,
            &state.schema_per_file,
            state.field_id_to_column_idx.as_ref(),
            &legacy_blobs,
            &v2::PackedStructLayouts::new(),
        )?;
        Ok(PhysicalProjection {
            legacy_blobs: Arc::new(legacy_blobs),
            reader_projection,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn open_current_file_reader(
        &self,
        fragment: Option<&Fragment>,
        data_file: &DataFile,
        projection: Option<&Schema>,
        read_config: &FragReadConfig,
        open_cache: Option<&FragmentOpenCache>,
        metadata_mode: MetadataMode,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
        v20_codec_pool_budget: Option<u64>,
    ) -> Result<Option<Box<dyn GenericFileReader>>> {
        let open_state = self.file_open_state(data_file, projection, open_cache)?;
        let schema_per_file = open_state.schema_per_file.clone();
        if schema_per_file.fields.is_empty() {
            return Ok(None);
        }

        let (object_store, path) = self
            .storage()
            .resolve_data_file_location(data_file, self.base_paths())
            .await?;
        let (store_scheduler, reader_priority) = if let Some(base_id) = data_file.base_id {
            // Reuse one scheduler per base for the scan's lifetime so the
            // scheduler budget scales with the number of bases, not files. When
            // there is no scan cache (a one-off read), fall back to a dedicated
            // scheduler for this file.
            let scheduler = match read_config.base_schedulers.as_ref() {
                Some(cache) => cache.get_or_create(base_id, object_store.clone()),
                None => ScanScheduler::new(
                    object_store.clone(),
                    SchedulerConfig::max_bandwidth(&object_store),
                ),
            };
            (scheduler, read_config.reader_priority.unwrap_or(0))
        } else if let Some(scan_scheduler) = read_config.scan_scheduler.as_ref() {
            (
                scan_scheduler.clone(),
                read_config.reader_priority.unwrap_or(0),
            )
        } else {
            (
                ScanScheduler::new(
                    object_store.clone(),
                    SchedulerConfig::max_bandwidth(&object_store),
                ),
                0,
            )
        };
        let file_reader_options = read_config
            .file_reader_options
            .clone()
            .or_else(|| self.file_reader_options().map(|o| o.as_ref().clone()))
            .unwrap_or_default();
        let standard_metadata_layout = file_reader_options.decoder_config.list_structure.is_empty();
        let is_overlay = metadata_mode == MetadataMode::Overlay;
        let range_only = is_overlay || !standard_metadata_layout;
        let untracked_scheduler = if !range_only {
            store_scheduler
                .open_file_with_priority(&path, reader_priority as u64, &data_file.file_size_bytes)
                .await?
        } else {
            // SmallReader retains the whole object after any metadata request.
            // A reader reused after overlay planning must hold only metadata.
            let file_size = data_file.file_size_bytes.get().map(|size| size.get());
            let reader = object_store.open_range_reader(&path, file_size).await?;
            // Current-format footers occupy 40 bytes. A full tail block may
            // otherwise fetch image payload before the structural read begins.
            let scheduler = store_scheduler
                .open_reader(reader.into())
                .with_priority(reader_priority as u64)
                .with_metadata_read_size(lance_file::reader::FOOTER_LEN)?;
            if standard_metadata_layout {
                scheduler
            } else {
                scheduler.with_block_size(0)
            }
        };
        // The session estimates memory only for pages touched by the caller's
        // selection. An index prefetch could read other pages without a charge.
        let untracked_scheduler = if is_overlay || self.read_budget().is_some() {
            untracked_scheduler.without_prefetch()
        } else {
            untracked_scheduler
        };
        let file_scheduler = match io_stats.as_ref() {
            Some(stats) => untracked_scheduler.with_io_stats(stats.clone()),
            None => untracked_scheduler.clone(),
        };
        let full_metadata_scheduler = if !range_only {
            Self::full_metadata_read_size(data_file, file_scheduler.io_buffer_size())
                .map(|read_size| file_scheduler.with_metadata_read_size(read_size))
                .transpose()?
                .unwrap_or_else(|| file_scheduler.clone())
        } else {
            file_scheduler.clone()
        };
        let path = file_scheduler.reader().path().clone();
        let metadata_cache = self.storage().metadata_cache.file_metadata_cache(&path);
        let field_id_to_column_idx = open_state.field_id_to_column_idx.clone();
        // The read map is keyed by field id, so repeated tombstones collapse
        // there. Byte attribution needs every slot, and only storage_stats
        // consumes it, so ordinary projected opens skip the vector.
        let stats_field_slots = if metadata_mode == MetadataMode::Full {
            Some(Arc::<[(i32, i32)]>::from(
                data_file
                    .fields
                    .iter()
                    .copied()
                    .zip(data_file.column_indices.iter().copied())
                    .collect::<Vec<_>>(),
            ))
        } else {
            None
        };
        let file_version = data_file.file_version()?;
        let mut physical = match &open_state.physical {
            Some(physical) => physical.clone(),
            // Both Blob layouts use the same physical indices. Resolve the shape
            // from the relevant columns' page metadata after choosing how to load it.
            None => Self::physical_projection(file_version, &open_state, HashSet::new())?,
        };
        let live_columns = data_file
            .column_indices
            .iter()
            .filter(|column_index| **column_index >= 0)
            .count();
        let metadata_index = if metadata_mode != MetadataMode::Full
            && file_versions::supports_indexed_metadata(file_version)
            && physical
                .reader_projection
                .prefers_indexed_metadata(live_columns)
        {
            // The manifest schema can reflect promotion, renames or tombstones.
            // Only the stored schema can establish opaque column layouts and slots.
            // Overlay value columns are dense in their own coverage, which can
            // be smaller than the base fragment's physical row count.
            let known_schema = fragment
                .and_then(|fragment| fragment.physical_rows)
                .filter(|_| !is_overlay && !physical.reader_projection.has_opaque_fields())
                .map(|num_rows| {
                    let open_state = &open_state;
                    move || {
                        let file_schema = open_state
                            .data_file_schema
                            .get_or_init(|| Arc::new(data_file.schema(self.schema())));
                        (file_schema.clone(), num_rows as u64)
                    }
                });
            let index = self
                .get_file_metadata_index_with(&file_scheduler, known_schema)
                .await?;
            // The manifest's mapping is a hint. Use the persisted column
            // count to make the final selectivity decision.
            physical
                .reader_projection
                .prefers_indexed_metadata(index.num_columns() as usize)
                .then_some(index)
        } else {
            None
        };

        let read_chunk_size = file_reader_options.read_chunk_size;
        let encodings_io = Arc::new(
            LanceEncodingsIo::new(file_scheduler.clone()).with_read_chunk_size(read_chunk_size),
        );
        let mut full_metadata = None;
        if open_state.physical.is_none() {
            let legacy_blobs = match &metadata_index {
                Some(index) => {
                    let columns = index
                        .read_column_infos(
                            encodings_io.as_ref(),
                            &path,
                            &metadata_cache,
                            &physical.reader_projection.column_indices,
                        )
                        .await?;
                    let columns_by_index: HashMap<_, _> = columns
                        .iter()
                        .map(|column| (column.index, column.as_ref()))
                        .collect();
                    v2::legacy_blob_fields(&schema_per_file, &field_id_to_column_idx, |index| {
                        columns_by_index.get(&index).copied()
                    })
                }
                None => {
                    let metadata = full_metadata
                        .insert(self.get_file_metadata(&full_metadata_scheduler).await?);
                    v2::legacy_blob_fields(&schema_per_file, &field_id_to_column_idx, |index| {
                        metadata.column_infos.get(index as usize).map(Arc::as_ref)
                    })
                }
            };
            if !legacy_blobs.is_empty() {
                physical = Self::physical_projection(file_version, &open_state, legacy_blobs)?;
            }
        }

        let replacement_schema = if matches!(
            file_version,
            ConcreteFileVersion::V2_1 | ConcreteFileVersion::V2_2
        ) && schema_per_file.fields_pre_order().any(|field| {
            field.is_packed_struct()
                && !field.is_blob()
                && field_id_to_column_idx.contains_key(&(field.id as u32))
        }) {
            self.packed_replacement_schema(fragment, data_file).await?
        } else {
            None
        };
        // This layout belongs to the file, even when fragments share the same
        // manifest mapping and cached open state.
        let projection_for_file = |stored_schema: Option<&Schema>, num_columns| {
            let layouts = v2::packed_struct_layouts(
                &schema_per_file,
                &field_id_to_column_idx,
                stored_schema,
                num_columns,
                data_file,
                replacement_schema.as_ref(),
                &path,
            )?;
            let projection = if layouts.is_empty() {
                physical.reader_projection.clone()
            } else {
                v2::read_projection(
                    file_version,
                    &schema_per_file,
                    &field_id_to_column_idx,
                    &physical.legacy_blobs,
                    &layouts,
                )?
            };
            Ok::<_, Error>((projection, layouts))
        };
        let indexed_reader = if let Some(index) = metadata_index {
            let (projection, layouts) =
                projection_for_file(index.stored_schema(), index.num_columns() as usize)?;
            match ProjectedFileReader::try_open_with_metadata_index(
                encodings_io.clone(),
                path.clone(),
                Some(projection),
                Arc::<DecoderPlugins>::default(),
                index,
                &metadata_cache,
                file_reader_options.clone(),
            )
            .await
            {
                Ok(reader) => Some((reader, layouts)),
                // Older packing flags may not describe the actual file layout.
                // The full reader can still use the manifest's column mapping.
                Err(Error::NotSupported { .. }) => None,
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        let (reader, packed_structs) = match indexed_reader {
            Some(opened) => opened,
            None => {
                let file_metadata = match full_metadata {
                    Some(metadata) => metadata,
                    None => self.get_file_metadata(&full_metadata_scheduler).await?,
                };
                let (projection, layouts) = projection_for_file(
                    Some(file_metadata.file_schema.as_ref()),
                    file_metadata.column_infos.len(),
                )?;
                let reader = ProjectedFileReader::try_open_with_file_metadata(
                    encodings_io,
                    path,
                    Some(projection),
                    Arc::<DecoderPlugins>::default(),
                    file_metadata,
                    &metadata_cache,
                    file_reader_options,
                )
                .await?;
                (reader, layouts)
            }
        };
        // Attribute I/O during open to its caller, then keep the reusable
        // overlay reader independent of any particular read's reservation.
        let (reader, file_scheduler) = if is_overlay && io_stats.is_some() {
            let scheduler = LanceEncodingsIo::new(untracked_scheduler.clone())
                .with_read_chunk_size(read_chunk_size);
            (
                reader.with_scheduler(Arc::new(scheduler)),
                untracked_scheduler,
            )
        } else {
            (reader, file_scheduler)
        };
        let reader = if v20_codec_pool_budget.is_some() {
            reader.with_v20_codec_pool_budget(v20_codec_pool_budget)
        } else {
            reader
        };
        let mut reader = v2::Reader::new(
            Arc::new(reader),
            schema_per_file,
            field_id_to_column_idx,
            stats_field_slots,
            v2::FileLayouts {
                legacy_blobs: physical.legacy_blobs,
                packed_structs,
            },
            reader_priority,
            file_scheduler,
        );
        // The session read budget consumes physical widths. Overlay value
        // reads select indices and cannot produce a full-column observation.
        if standard_metadata_layout && !is_overlay && self.read_budget().is_some() {
            reader.enable_decoded_widths(metadata_cache);
        }
        Ok(Some(Box::new(reader)))
    }

    pub(super) async fn open_readers(
        &self,
        fragment: &Fragment,
        projection: &Schema,
        read_config: &FragReadConfig,
        open_cache: Option<&FragmentOpenCache>,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
        v20_codec_pool_budget: Option<u64>,
    ) -> Result<Vec<Box<dyn GenericFileReader>>> {
        self.open_readers_impl(
            fragment,
            projection,
            read_config,
            open_cache,
            MetadataMode::LazyAllowed,
            io_stats,
            v20_codec_pool_budget,
        )
        .await
    }

    /// The id of `field` and of every field under it.
    fn collect_field_ids(field: &lance_core::datatypes::Field, out: &mut HashSet<i32>) {
        out.insert(field.id);
        for child in &field.children {
            Self::collect_field_ids(child, out);
        }
    }

    /// Open the base data files with the full metadata required for storage statistics.
    pub(crate) async fn open_readers_with_full_metadata(
        &self,
        fragment: &Fragment,
        projection: &Schema,
        read_config: &FragReadConfig,
    ) -> Result<Vec<Box<dyn GenericFileReader>>> {
        self.open_readers_impl(
            fragment,
            projection,
            read_config,
            None,
            MetadataMode::Full,
            None,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    fn open_readers_impl<'a>(
        &'a self,
        fragment: &'a Fragment,
        projection: &'a Schema,
        read_config: &'a FragReadConfig,
        open_cache: Option<&'a FragmentOpenCache>,
        metadata_mode: MetadataMode,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
        v20_codec_pool_budget: Option<u64>,
    ) -> BoxFuture<'a, Result<Vec<Box<dyn GenericFileReader>>>> {
        async move {
            // A fragment written through several `add_columns` holds one file
            // per column group. Projecting the full schema through every file
            // only to learn that it holds none of the requested fields costs
            // more CPU than the read itself on a wide table, so test the ids
            // first. A projected struct or list takes its validity and offsets
            // from whichever of its leaves a file holds, so every leaf under a
            // projected parent counts as wanted even when it is not projected.
            let mut wanted_ids: HashSet<i32> = projection.field_ids().into_iter().collect();
            for parent in projection
                .fields_pre_order()
                .filter(|field| !field.children.is_empty())
            {
                if let Some(full) = self.schema().field_by_id(parent.id) {
                    Self::collect_field_ids(full, &mut wanted_ids);
                }
            }
            // Each open is at least one object-store round trip for the file's
            // metadata; a fragment with several data files (one per
            // `add_columns` / merge) would otherwise pay them back to back.
            // `try_join_all` keeps the readers in data-file order.
            let opens = fragment
                .files
                .iter()
                .filter(|data_file| data_file.fields.iter().any(|id| wanted_ids.contains(id)))
                .map(|data_file| {
                    let io_stats = io_stats.clone();
                    async move {
                        match metadata_mode {
                            MetadataMode::LazyAllowed | MetadataMode::Overlay => {
                                self.open_reader_impl(
                                    fragment,
                                    data_file,
                                    Some(projection),
                                    read_config,
                                    open_cache,
                                    MetadataMode::LazyAllowed,
                                    io_stats,
                                    v20_codec_pool_budget,
                                )
                                .await
                            }
                            MetadataMode::Full => {
                                self.open_reader_with_full_metadata(
                                    data_file,
                                    Some(projection),
                                    read_config,
                                )
                                .await
                            }
                        }
                    }
                });
            let mut opened_files: Vec<Box<dyn GenericFileReader>> =
                try_join_all(opens).await?.into_iter().flatten().collect();

            // This should return immediately on modern datasets.  Need to use physical_rows because
            // deletions will be applied later
            let num_rows = self.physical_rows(fragment).await?;

            // Check if there are any fields that are not in any data files
            let field_ids_in_files = opened_files
                .iter()
                .flat_map(|r| r.projection().fields_pre_order().map(|f| f.id))
                .filter(|id| *id >= 0)
                .collect::<HashSet<_>>();
            let mut missing_fields = projection.field_ids();
            missing_fields.retain(|f| !field_ids_in_files.contains(f) && *f >= 0);
            if !missing_fields.is_empty() {
                let missing_projection = projection.project_by_ids(&missing_fields, true);
                let null_reader = NullReader::new(Arc::new(missing_projection), num_rows as u32);
                opened_files.push(Box::new(null_reader));
            }

            Ok(opened_files)
        }
        .boxed()
    }

    /// Get the file metadata for this fragment, using the cache if available.
    pub async fn get_file_metadata(
        &self,
        file_scheduler: &FileScheduler,
    ) -> Result<Arc<CachedFileMetadata>> {
        let path = file_scheduler.reader().path();
        let cache = self.storage().metadata_cache.file_metadata_cache(path);

        let file_metadata = cache
            .get_or_insert_with_key(FileMetadataCacheKey, || async {
                let file_metadata: CachedFileMetadata =
                    lance_file::reader::FileReader::read_all_metadata(file_scheduler).await?;
                Ok(file_metadata)
            })
            .await?;
        Ok(file_metadata)
    }

    pub async fn get_file_metadata_index(
        &self,
        file_scheduler: &FileScheduler,
        known_schema: Option<(Arc<Schema>, u64)>,
    ) -> Result<Arc<FileMetadataIndex>> {
        self.get_file_metadata_index_with(file_scheduler, known_schema.map(|schema| move || schema))
            .await
    }

    /// Like [`Self::get_file_metadata_index`], but builds the known schema only on a cache miss.
    async fn get_file_metadata_index_with(
        &self,
        file_scheduler: &FileScheduler,
        known_schema: Option<impl FnOnce() -> (Arc<Schema>, u64) + Send>,
    ) -> Result<Arc<FileMetadataIndex>> {
        let path = file_scheduler.reader().path();
        let cache = self.storage().metadata_cache.file_metadata_cache(path);
        let key = FileMetadataIndexCacheKey {
            has_known_schema: known_schema.is_some(),
        };

        let metadata_index = cache
            .get_or_insert_with_key(key, || async {
                let metadata_index = if let Some(known_schema) = known_schema {
                    let (file_schema, num_rows) = known_schema();
                    lance_file::reader::FileReader::read_metadata_index_with_schema(
                        file_scheduler,
                        file_schema,
                        num_rows,
                    )
                    .await?
                } else {
                    lance_file::reader::FileReader::read_metadata_index(file_scheduler).await?
                };
                Ok(metadata_index)
            })
            .await?;
        Ok(metadata_index)
    }
}

#[cfg(test)]
mod metadata_hint_tests {
    use std::num::NonZero;

    use lance_file::version::ConcreteFileVersion;
    use lance_table::format::DataFile;

    use super::FileFragment;

    fn data_file(file_size: Option<u64>, metadata_size: Option<u64>) -> DataFile {
        let mut data_file = DataFile::new(
            "data.lance",
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_1,
            file_size.and_then(NonZero::new),
            None,
        );
        data_file.file_metadata_size_bytes = metadata_size.and_then(NonZero::new);
        data_file
    }

    #[test]
    fn zero_io_buffer_allows_unbounded_metadata_reads() {
        assert!(FileFragment::read_fits_io_buffer(usize::MAX, 0));
        assert!(FileFragment::read_fits_io_buffer(1024, 1024));
        assert!(!FileFragment::read_fits_io_buffer(1025, 1024));
    }

    #[test]
    fn full_metadata_hint_requires_valid_bounded_suffix() {
        let footer_len = lance_file::reader::FOOTER_LEN as u64;
        let valid = data_file(Some(4096), Some(2048));
        assert_eq!(
            FileFragment::full_metadata_read_size(&valid, 2048),
            Some(2048)
        );
        assert_eq!(FileFragment::full_metadata_read_size(&valid, 2047), None);
        assert_eq!(FileFragment::full_metadata_read_size(&valid, 0), Some(2048));

        assert_eq!(
            FileFragment::full_metadata_read_size(&data_file(Some(4096), None), 4096),
            None
        );
        assert_eq!(
            FileFragment::full_metadata_read_size(&data_file(None, Some(2048)), 4096),
            None
        );
        assert_eq!(
            FileFragment::full_metadata_read_size(&data_file(Some(1024), Some(2048)), 4096),
            None
        );
        assert_eq!(
            FileFragment::full_metadata_read_size(
                &data_file(Some(4096), Some(footer_len - 1)),
                4096,
            ),
            None
        );
    }
}

/// A reader where all rows are null. Used when there are fields that have no
/// data files in a fragment.
#[derive(Debug, Clone)]
struct NullReader {
    schema: Arc<Schema>,
    num_rows: u32,
}

impl NullReader {
    fn new(schema: Arc<Schema>, num_rows: u32) -> Self {
        Self { schema, num_rows }
    }

    /// The Arrow schema of the placeholder batches for `projection`.
    ///
    /// When a nested child is added to an existing parent, the parent lands
    /// here as well (all-null) even though the dataset schema may declare it
    /// NOT NULL; the later merge with the data files rebuilds it from the
    /// parent's real data. Mark the placeholder fields nullable so the batch
    /// is not rejected for violating a constraint the merged result satisfies.
    fn nullable_schema(projection: &Schema) -> Arc<ArrowSchema> {
        let schema = ArrowSchema::from(projection);
        let fields = schema
            .fields()
            .iter()
            .map(|f| f.as_ref().clone().with_nullable(true))
            .collect::<Vec<_>>();
        Arc::new(ArrowSchema::new_with_metadata(fields, schema.metadata))
    }

    fn batch(projection: Arc<ArrowSchema>, num_rows: usize) -> RecordBatch {
        let columns = projection
            .fields()
            .iter()
            .map(|f| new_null_array(f.data_type(), num_rows))
            .collect::<Vec<_>>();
        RecordBatch::try_new(projection, columns).unwrap()
    }
}

impl GenericFileReader for NullReader {
    fn read_range_tasks(
        &self,
        range: Range<u64>,
        batch_size: u32,
        projection: Arc<Schema>,
    ) -> BoxFuture<'_, Result<ReadBatchTaskStream>> {
        self.read_ranges_tasks(vec![range].into(), batch_size, projection)
    }

    fn read_ranges_tasks(
        &self,
        ranges: Arc<[Range<u64>]>,
        batch_size: u32,
        projection: Arc<Schema>,
    ) -> BoxFuture<'_, Result<ReadBatchTaskStream>> {
        let mut remaining_rows = ranges.iter().map(|r| r.end - r.start).sum::<u64>();
        let projection = Self::nullable_schema(projection.as_ref());

        let task_iter = std::iter::from_fn(move || {
            if remaining_rows == 0 {
                return None;
            }

            let num_rows = remaining_rows.min(batch_size as u64) as usize;
            remaining_rows -= num_rows as u64;
            let batch = Self::batch(projection.clone(), num_rows);
            let task = ReadBatchTask {
                task: futures::future::ready(Ok(batch)).boxed(),
                num_rows: num_rows as u32,
            };
            Some(task)
        });

        async move { Ok(futures::stream::iter(task_iter).boxed()) }.boxed()
    }

    fn read_all_tasks(
        &self,
        batch_size: u32,
        projection: Arc<Schema>,
    ) -> BoxFuture<'_, Result<ReadBatchTaskStream>> {
        self.read_ranges_tasks(vec![0..self.num_rows as u64].into(), batch_size, projection)
    }

    fn take_all_tasks(
        &self,
        indices: &[u32],
        batch_size: u32,
        projection: Arc<Schema>,
        _take_priority: Option<u32>,
    ) -> BoxFuture<'_, Result<ReadBatchTaskStream>> {
        let num_rows = indices.len() as u64;
        self.read_ranges_tasks(vec![0..num_rows].into(), batch_size, projection)
    }

    fn storage_stats(&self) -> Result<Vec<(u32, u64)>> {
        // No-op for null reader
        Ok(Vec::new())
    }

    fn projection(&self) -> &Arc<Schema> {
        &self.schema
    }

    fn len(&self) -> u32 {
        self.num_rows
    }

    fn clone_box(&self) -> Box<dyn GenericFileReader> {
        Box::new(self.clone())
    }
}

/// `data_file.schema(full_schema)` restricted to the top-level fields that
/// `projection.intersection_ignore_types` can match, so a narrow projection of a
/// wide schema doesn't clone every field the file holds.
fn data_file_schema_for_projection(
    full_schema: &Schema,
    data_file: &DataFile,
    projection: &Schema,
) -> Schema {
    // A projection this broad matches nearly every field, so filtering costs more than it saves.
    if projection.fields.len() >= full_schema.fields.len() {
        return data_file.schema(full_schema);
    }
    let projected_names: HashSet<&str> = projection
        .fields
        .iter()
        .map(|field| field.name.as_str())
        .collect();
    data_file.schema_filtered(full_schema, |field| {
        projected_names.contains(field.name.as_str())
    })
}

/// `projection` intersected with a data file's schema. A nested field none of
/// whose projected children are in the file keeps one file leaf, which still
/// carries its validity and offsets. Packed structs keep all stored children
/// in physical order for decoding; the final projection drops unrequested fields.
fn data_file_projection(projection: &Schema, file_schema: &Schema) -> Result<Schema> {
    fn restore_physical_fields(
        field: &mut lance_core::datatypes::Field,
        file_schema: &Schema,
    ) -> Result<()> {
        if field.is_blob() {
            return Ok(());
        }
        if !field.is_packed_struct() && !field.children.is_empty() {
            return field
                .children
                .iter_mut()
                .try_for_each(|child| restore_physical_fields(child, file_schema));
        }
        let Some(file_field) = file_schema.field_by_id(field.id) else {
            return Ok(());
        };
        if field.is_packed_struct() {
            // Packed decoders consume children by position within one physical
            // column. Pruning or reordering them here would read the wrong values.
            field.children.clone_from(&file_field.children);
            return Ok(());
        }
        if file_field.children.is_empty() {
            return Ok(());
        }
        let path = file_field.validity_leaf_path().unwrap_or_else(|| {
            // No fixed-width leaf: any leaf carries the validity.
            let mut path = vec![];
            let mut node = file_field;
            while !(node.is_blob()
                || node.is_packed_struct()
                || matches!(node.data_type(), DataType::Map(..)))
                && let Some(child) = node.children.first()
            {
                path.push(child.name.as_str());
                node = child;
            }
            path
        });
        *field = file_field.project(&path)?;
        Ok(())
    }
    let mut schema = projection.intersection_ignore_types(file_schema)?;
    for field in &mut schema.fields {
        restore_physical_fields(field, file_schema)?;
    }
    Ok(schema)
}

// Cache key for file metadata
#[derive(Debug, Clone)]
struct FileMetadataCacheKey;

impl CacheKey for FileMetadataCacheKey {
    type ValueType = CachedFileMetadata;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        "".into()
    }

    fn type_name() -> &'static str {
        "FileMetadata"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.fragment-file-metadata-key", 1)
    }

    fn write_key(&self, _builder: &mut KeyBuilder) {}
}

#[derive(Debug, Clone)]
struct FileMetadataIndexCacheKey {
    // Manifest schemas can change across snapshots that share the same file
    // path. Opaque projections use the index built from the file descriptor.
    has_known_schema: bool,
}

impl CacheKey for FileMetadataIndexCacheKey {
    type ValueType = FileMetadataIndex;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        if self.has_known_schema {
            "metadata_index/manifest_schema".into()
        } else {
            "metadata_index/stored_schema".into()
        }
    }

    fn type_name() -> &'static str {
        "FileMetadataIndex"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.fragment-file-metadata-index-key", 2)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_bool(self.has_known_schema);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow_schema::Field as ArrowField;

    use super::*;

    #[test]
    fn test_data_file_schema_for_projection_matches_full_file_schema() {
        let struct_of = |names: &[&str]| {
            DataType::Struct(
                names
                    .iter()
                    .map(|name| ArrowField::new(*name, DataType::Int32, true))
                    .collect::<Vec<_>>()
                    .into(),
            )
        };
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Utf8, true),
            ArrowField::new("nested", struct_of(&["x", "y"]), true),
            ArrowField::new(
                "list",
                DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))),
                true,
            ),
            ArrowField::new(
                "large_list",
                DataType::LargeList(Arc::new(ArrowField::new(
                    "item",
                    struct_of(&["p", "q"]),
                    true,
                ))),
                true,
            ),
            ArrowField::new("c", DataType::Float64, true),
            ArrowField::new("`a`", DataType::Int64, true),
            ArrowField::new("a`b", DataType::Int32, true),
            ArrowField::new("", DataType::Int64, true),
        ]);
        let full = Schema::try_from(&arrow_schema).unwrap();
        let top = |name: &str| full.fields.iter().find(|f| f.name == name).unwrap();
        let ids = |name: &str| {
            Schema {
                fields: vec![top(name).clone()],
                metadata: HashMap::new(),
            }
            .fields_pre_order()
            .map(|field| field.id)
            .collect::<Vec<_>>()
        };
        let data_file = |version, fields: Vec<i32>, unmapped: &[i32]| {
            let columns = (0..fields.len() as i32)
                .zip(&fields)
                .map(|(column, id)| if unmapped.contains(id) { -1 } else { column })
                .collect();
            DataFile::new("f.lance", fields, columns, version, None, None)
        };
        let nested = top("nested");
        let large_list_item = &top("large_list").children[0];
        let data_files = [
            // Part of a struct, plus a field id the dataset no longer has.
            data_file(
                ConcreteFileVersion::V2_1,
                vec![
                    nested.id,
                    nested.children[0].id,
                    top("a").id,
                    top("c").id,
                    1_000,
                ],
                &[nested.id],
            ),
            data_file(
                ConcreteFileVersion::V2_1,
                [ids("a"), ids("nested"), ids("list"), ids("large_list")].concat(),
                &[],
            ),
            data_file(
                ConcreteFileVersion::V2_1,
                [
                    ids("a"),
                    ids("b"),
                    ids("list"),
                    ids("`a`"),
                    ids("a`b"),
                    ids(""),
                ]
                .concat(),
                &[],
            ),
            // Part of a struct inside a large list.
            data_file(
                ConcreteFileVersion::V2_1,
                vec![
                    top("large_list").id,
                    large_list_item.id,
                    large_list_item.children[1].id,
                ],
                &[top("large_list").id, large_list_item.id],
            ),
            // A 2.0 struct header without its children.
            data_file(ConcreteFileVersion::V2_0, vec![nested.id, top("b").id], &[]),
            DataFile::new_legacy_from_fields(
                "f.lance",
                [ids("a"), ids("nested"), ids("`a`")].concat(),
                None,
            ),
            data_file(ConcreteFileVersion::V2_1, vec![], &[]),
        ];

        let projections = [
            full.project(&["a"]).unwrap(),
            full.project(&["c", "a"]).unwrap(),
            full.project(&["b", "list"]).unwrap(),
            full.project(&["nested"]).unwrap(),
            full.project(&["nested.y", "c"]).unwrap(),
            full.project(&["large_list"]).unwrap(),
            full.project_by_ids(&[large_list_item.children[0].id], false),
            full.project_by_ids(&[top("`a`").id, top("a`b").id, top("").id], false),
            full.clone(),
            Schema::default(),
        ];
        for data_file in &data_files {
            for projection in &projections {
                let expected = data_file_projection(projection, &data_file.schema(&full));
                let actual = data_file_projection(
                    projection,
                    &data_file_schema_for_projection(&full, data_file, projection),
                );
                match (expected, actual) {
                    (Ok(expected), Ok(actual)) => assert_eq!(
                        actual, expected,
                        "projection {projection:?}, data file {:?}",
                        data_file.fields
                    ),
                    (Err(_), Err(_)) => {}
                    (expected, actual) => panic!(
                        "projection {projection:?}, data file {:?}: expected {expected:?}, got \
                         {actual:?}",
                        data_file.fields
                    ),
                }
            }
        }
    }
}
