// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Accounted scalar training scans over current local data files.

use std::sync::Arc;

use arrow_array::{RecordBatch, UInt32Array, UInt64Array, new_null_array};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema, SchemaRef, SortOptions};
use futures::{StreamExt, TryStreamExt, stream::BoxStream};
use lance_arrow::DataTypeExt;
use lance_core::{
    Error, ROW_ADDR, ROW_ID, Result,
    cache::{Context, DeepSizeOf},
    datatypes::Schema,
    utils::{
        address::RowAddress,
        tokio::{MemoryOwned, cpu_task_with_resources},
    },
};
use lance_encoding::{decoder::FilterExpression, utils::batch::ResourceBatchStream};
use lance_file::{
    reader::{FileReader, ReaderProjection},
    version::ConcreteFileVersion,
};
use lance_index::{
    resources::IndexBuildResources,
    scalar::{
        TrainingCriteria, TrainingOrdering, registry::VALUE_COLUMN_NAME, sort::ResourceSortStream,
    },
};
use lance_io::storage::Path;
use lance_io::{
    ReadBatchParams,
    read_budget::{BudgetReader, QueryId},
    scheduler::{ScanScheduler, SchedulerConfig},
    utils::CachedFileSize,
};
use lance_table::format::{DataFile, Fragment, Manifest};

use crate::Dataset;

mod deletions;
mod row_ids;

use row_ids::RowIds;

// Admission halves an uncommitted window when its codec workspace cannot fit.
// Start with enough rows to amortize driver and CPU dispatch costs for narrow
// columns, independently of the final B-tree page size.
const WINDOW_ROWS: u32 = 4096;

struct Config {
    manifest: Arc<Manifest>,
    data_dir: Path,
    base_dir: Path,
    stable_row_ids: bool,
    projection: Arc<Schema>,
    schema: Arc<MemoryOwned<SchemaRef>>,
    filter: Option<MemoryOwned<Vec<u32>>>,
    scan: Arc<ScanScheduler>,
    resources: Arc<IndexBuildResources>,
    read_budget: Option<BudgetReader>,
    field_id: i32,
    window_rows: u32,
}

struct Source {
    config: Arc<MemoryOwned<Config>>,
    fragment_index: usize,
    current: Option<BoxStream<'static, Result<MemoryOwned<RecordBatch>>>>,
    fragment_id: u32,
    row_offset: u64,
    expected_rows: u64,
    null_rows_remaining: u64,
    deletions: Option<Arc<MemoryOwned<Arc<roaring::RoaringBitmap>>>>,
    row_ids: RowIds,
}

pub(super) fn configuration_bytes(
    field: &lance_core::datatypes::Field,
    extra_text: usize,
) -> Result<usize> {
    let text = field
        .name
        .len()
        .checked_add(
            field
                .logical_type
                .deep_size_of_children(&mut Context::new()),
        )
        .and_then(|bytes| bytes.checked_add(extra_text))
        .ok_or_else(|| Error::invalid_input("scalar configuration text size overflow"))?;
    let mut bytes = text
        .checked_mul(16)
        .and_then(|bytes| {
            field
                .deep_size_of()
                .checked_mul(8)
                .and_then(|field| bytes.checked_add(field))
        })
        .and_then(|bytes| bytes.checked_add(65536))
        .ok_or_else(|| Error::invalid_input("scalar configuration size overflow"))?;
    for (key, value) in &field.metadata {
        bytes = key
            .len()
            .checked_add(value.len())
            .and_then(|text| text.checked_mul(16))
            .and_then(|text| text.checked_add(2048))
            .and_then(|text| bytes.checked_add(text))
            .ok_or_else(|| Error::invalid_input("scalar configuration metadata size overflow"))?;
    }
    Ok(bytes)
}

fn selected(config: &Config, fragment: &Fragment) -> bool {
    config.filter.as_ref().is_none_or(|filter| {
        u32::try_from(fragment.id).is_ok_and(|id| filter.value().binary_search(&id).is_ok())
    })
}

fn data_file<'a>(config: &Config, fragment: &'a Fragment) -> Option<&'a DataFile> {
    fragment
        .files
        .iter()
        .find(|file| file.fields.contains(&config.field_id))
}

async fn open_source(config: &Arc<MemoryOwned<Config>>, file: &DataFile) -> Result<TrainingFile> {
    let shared = config.value();
    let position = file
        .fields
        .iter()
        .position(|id| *id == shared.field_id)
        .ok_or_else(|| Error::internal("scalar source file lost its selected field"))?;
    let physical = file.column_indices.get(position).copied().ok_or_else(|| {
        Error::corrupt_file_named(
            &file.path,
            format!(
                "missing physical column for field_id={}, position={position}",
                shared.field_id
            ),
        )
    })?;
    let physical = u32::try_from(physical).map_err(|_| {
        Error::corrupt_file_named(
            &file.path,
            format!(
                "negative physical column index={physical} for field_id={}",
                shared.field_id
            ),
        )
    })?;
    let pool = shared.resources.scratch_memory_pool();
    let projection = Arc::new(
        MemoryOwned::try_new(pool.as_ref(), "scalar file projection", 4096, || {
            Ok(ReaderProjection {
                schema: shared.projection.clone(),
                column_indices: vec![physical],
            })
        })?
        .with_owner(config.clone())?,
    );
    TrainingFile::open(config, file, projection).await
}

struct TrainingFile {
    reader: FileReader,
    projection: ReaderProjection,
    _projection_owner: Arc<MemoryOwned<ReaderProjection>>,
    config: Arc<MemoryOwned<Config>>,
}

impl TrainingFile {
    async fn open(
        config: &Arc<MemoryOwned<Config>>,
        file: &DataFile,
        projection: Arc<MemoryOwned<ReaderProjection>>,
    ) -> Result<Self> {
        let shared = config.value();
        let path = shared.data_dir.clone().join(file.path.as_str());
        let scheduler = shared.open_file(&path, &file.file_size_bytes).await?;
        let schema = projection.value().schema.clone();
        let physical = projection
            .value()
            .column_indices
            .first()
            .copied()
            .ok_or_else(|| Error::internal("admitted scalar projection has no physical column"))?;
        let reader =
            FileReader::try_open_admitted_flat_column(scheduler, schema.clone(), physical).await?;
        Ok(Self {
            reader,
            projection: ReaderProjection {
                schema,
                column_indices: vec![0],
            },
            _projection_owner: projection,
            config: config.clone(),
        })
    }

    fn num_rows(&self) -> u64 {
        self.reader.num_rows()
    }

    fn into_stream(self, target_rows: u32) -> BoxStream<'static, Result<MemoryOwned<RecordBatch>>> {
        futures::stream::try_unfold((self, 0_usize), move |(file, start)| async move {
            let total_rows = usize::try_from(file.num_rows())
                .map_err(|_| Error::invalid_input("training row count exceeds usize"))?;
            if start == total_rows {
                return Ok(None);
            }
            let mut rows = (total_rows - start).min(target_rows as usize);
            loop {
                match file.read_window(start, rows).await {
                    Ok(batch) => return Ok(Some((batch, (file, start + rows)))),
                    Err(error)
                        if rows > 1
                            && (error.is_backpressure()
                                || file
                                    .config
                                    .value()
                                    .resources
                                    .scratch_memory_pool()
                                    .is_capacity_error(&error)) =>
                    {
                        rows = rows.div_ceil(2);
                    }
                    Err(error) => return Err(error),
                }
            }
        })
        .boxed()
    }

    async fn read_window(&self, start: usize, rows: usize) -> Result<MemoryOwned<RecordBatch>> {
        let shared = self.config.value();
        let projection = &self.projection;
        let range = start..start + rows;
        let params = ReadBatchParams::Range(range.clone());
        let _scheduled = if let Some(budget) = &shared.read_budget {
            let estimate = self
                .reader
                .estimate_read(
                    &[start as u64..(start + rows) as u64],
                    Some(projection.clone()),
                )
                .await?;
            Some(budget.admission().reserve(estimate.total_bytes()).await)
        } else {
            None
        };
        let reader = self
            .reader
            .admit_flat_index_ranges(&[range], projection)
            .await?
            .ok_or_else(|| Error::backpressure("training range could not be admitted"))?;
        let pool = shared.resources.scratch_memory_pool();
        let output = MemoryOwned::try_new(
            pool.as_ref(),
            "training decode stream handoff",
            8192,
            || Ok(None::<RecordBatch>),
        )?;
        let mut batches = reader
            .read_stream_projected(
                params,
                rows as u32,
                1,
                projection.clone(),
                FilterExpression::no_filter(),
            )
            .await?;
        let batch = batches
            .try_next()
            .await?
            .ok_or_else(|| Error::corrupt_file_named("index_training", "missing decoded window"))?;
        if batch.num_rows() != rows {
            return Err(Error::corrupt_file_named(
                "index_training",
                "incomplete decoded window",
            ));
        }
        // The native decoder has already attached the payload and decode
        // reservations to the Arrow backing buffers.
        output.try_map(|_| Ok(batch))
    }
}

impl Config {
    async fn open_file(
        &self,
        path: &Path,
        size: &CachedFileSize,
    ) -> Result<lance_io::scheduler::FileScheduler> {
        self.scan
            .open_file_with_payload_read_budget(path, 0, size, self.resources.payload_read_budget())
            .await
    }
}

async fn preflight(config: &Arc<MemoryOwned<Config>>) -> Result<()> {
    let shared = config.value();
    for fragment in shared
        .manifest
        .fragments
        .iter()
        .filter(|fragment| selected(shared, fragment))
    {
        u32::try_from(fragment.id).map_err(|_| {
            Error::invalid_input(format!(
                "scalar fragment_id={} exceeds UInt32 row-address domain",
                fragment.id
            ))
        })?;
        if fragment
            .physical_rows
            .is_some_and(|rows| rows as u64 > u64::from(u32::MAX) + 1)
        {
            return Err(Error::invalid_input(format!(
                "scalar fragment_id={} has physical_rows={:?} exceeding UInt32 row offsets",
                fragment.id, fragment.physical_rows
            )));
        }
        if !fragment.overlays.is_empty() {
            return Err(Error::not_supported(format!(
                "resource index source has no audited overlay reader: fragment_id={}",
                fragment.id
            )));
        }
        if let Some(file) = data_file(shared, fragment) {
            if file.base_id.is_some() || !matches!(file.file_version()?, ConcreteFileVersion::V2_2)
            {
                return Err(Error::not_supported(format!(
                    "resource scalar source requires current structural files on local storage: path={}, base_id={:?}, file_version={}",
                    file.path,
                    file.base_id,
                    file.file_version()?
                )));
            }
            // Preflight every selected file before creating final index output.
            // Release metadata between files rather than retaining the dataset's
            // full collection of decoder descriptions for the build.
            let source = open_source(config, file).await?;
            if fragment
                .physical_rows
                .is_some_and(|rows| rows as u64 != source.num_rows())
            {
                return Err(Error::corrupt_file_named(
                    &file.path,
                    format!(
                        "file num_rows={} differs from fragment physical_rows={:?}",
                        source.num_rows(),
                        fragment.physical_rows
                    ),
                ));
            }
            if source.num_rows() > u64::from(u32::MAX) + 1 {
                return Err(Error::invalid_input(format!(
                    "scalar fragment_id={} has num_rows={} exceeding UInt32 row offsets",
                    fragment.id,
                    source.num_rows()
                )));
            }
        } else if fragment.physical_rows.is_none() {
            return Err(Error::not_supported(format!(
                "resource scalar source requires physical_rows for a missing column: fragment_id={}",
                fragment.id
            )));
        }
    }
    Ok(())
}

async fn map_rows(
    config: &Config,
    input: Option<MemoryOwned<RecordBatch>>,
    fragment_id: u32,
    start: u64,
    rows: usize,
    stable_ids: Option<MemoryOwned<UInt64Array>>,
    deletions: Option<Arc<MemoryOwned<Arc<roaring::RoaringBitmap>>>>,
) -> Result<MemoryOwned<RecordBatch>> {
    let schema = config.schema.clone();
    let pool = config.resources.scratch_memory_pool();
    let row_bytes = match schema.value().field(0).data_type() {
        DataType::FixedSizeList(child, dimension) if *dimension > 0 => child
            .data_type()
            .byte_width_opt()
            .and_then(|width| width.checked_add(1))
            .and_then(|width| width.checked_mul(*dimension as usize))
            .and_then(|width| width.checked_add(64))
            .ok_or_else(|| Error::invalid_input("index null vector workspace overflow"))?,
        _ => 40,
    };
    let payload = input
        .as_ref()
        .map_or(0, |input| input.value().get_array_memory_size());
    let bytes = rows
        .checked_mul(row_bytes)
        .and_then(|bytes| {
            payload
                .checked_mul(4)
                .and_then(|payload| bytes.checked_add(payload))
        })
        .and_then(|bytes| bytes.checked_add(8192))
        .ok_or_else(|| Error::invalid_input("index row mapping workspace overflow"))?;
    let native = Arc::new((
        input,
        stable_ids,
        deletions,
        schema,
        config.resources.clone(),
    ));
    let input = native.0.as_ref().map(|input| input.value().clone());
    let stable_ids = native.1.as_ref().map(|ids| ids.value().clone());
    let deletions = native.2.as_ref().map(|deleted| deleted.value().clone());
    let schema = native.3.value().clone();
    MemoryOwned::try_new(
        pool.as_ref(),
        "index row filtering and identifier mapping",
        bytes,
        || Ok(None::<RecordBatch>),
    )?
    .with_owner(native.clone())?
    .into_cpu_task(pool, "index row filtering", 4096, native, move |_| {
        let mut selected = Vec::with_capacity(rows);
        let mut ids = Vec::with_capacity(rows);
        for row in 0..rows {
            let offset = start
                .checked_add(row as u64)
                .and_then(|offset| u32::try_from(offset).ok())
                .ok_or_else(|| Error::invalid_input("index row offset exceeds UInt32"))?;
            if deletions
                .as_ref()
                .is_some_and(|deleted| deleted.contains(offset))
            {
                continue;
            }
            selected.push(row as u32);
            ids.push(if let Some(ids) = &stable_ids {
                ids.value(row)
            } else {
                u64::from(RowAddress::new_from_parts(fragment_id, offset))
            });
        }
        let values = if let Some(input) = &input {
            let values = input.column(0);
            if selected.len() == rows {
                values.clone()
            } else {
                arrow::compute::take(values.as_ref(), &UInt32Array::from(selected), None)?
            }
        } else {
            new_null_array(schema.field(0).data_type(), selected.len())
        };
        RecordBatch::try_new(
            schema.clone(),
            vec![values, Arc::new(UInt64Array::from(ids))],
        )
        .map_err(Into::into)
    })?
    .await
}

impl Source {
    async fn next_batch(&mut self) -> Result<Option<MemoryOwned<RecordBatch>>> {
        loop {
            if let Some(current) = &mut self.current {
                if let Some(batch) = current.try_next().await? {
                    let rows = batch.value().num_rows();
                    let ids = self
                        .row_ids
                        .read(self.config.value(), self.row_offset, rows)
                        .await?;
                    let output = map_rows(
                        self.config.value(),
                        Some(batch),
                        self.fragment_id,
                        self.row_offset,
                        rows,
                        ids,
                        self.deletions.clone(),
                    )
                    .await?;
                    self.row_offset = self
                        .row_offset
                        .checked_add(rows as u64)
                        .ok_or_else(|| Error::invalid_input("scalar source row count overflow"))?;
                    if output.value().num_rows() == 0 {
                        continue;
                    }
                    return Ok(Some(output));
                }
                self.current = None;
                if self.row_offset != self.expected_rows {
                    return Err(Error::corrupt_file_named(
                        "scalar_training",
                        format!(
                            "fragment_id={} decoded num_rows={}, expected_rows={}",
                            self.fragment_id, self.row_offset, self.expected_rows
                        ),
                    ));
                }
            }
            if self.null_rows_remaining != 0 {
                let mut rows = self
                    .null_rows_remaining
                    .min(u64::from(self.config.value().window_rows))
                    as usize;
                let output = loop {
                    let ids = self
                        .row_ids
                        .read(self.config.value(), self.row_offset, rows)
                        .await?;
                    match map_rows(
                        self.config.value(),
                        None,
                        self.fragment_id,
                        self.row_offset,
                        rows,
                        ids,
                        self.deletions.clone(),
                    )
                    .await
                    {
                        Ok(output) => break output,
                        Err(error)
                            if rows > 1
                                && !self.config.value().stable_row_ids
                                && self
                                    .config
                                    .value()
                                    .resources
                                    .scratch_memory_pool()
                                    .is_capacity_error(&error) =>
                        {
                            rows = rows.div_ceil(2);
                        }
                        Err(error) => return Err(error),
                    }
                };
                self.null_rows_remaining -= rows as u64;
                self.row_offset = self
                    .row_offset
                    .checked_add(rows as u64)
                    .ok_or_else(|| Error::invalid_input("scalar null-column row count overflow"))?;
                if output.value().num_rows() == 0 {
                    continue;
                }
                return Ok(Some(output));
            }
            let shared = self.config.value();
            let Some(fragment) = shared.manifest.fragments.get(self.fragment_index) else {
                return Ok(None);
            };
            self.fragment_index = self
                .fragment_index
                .checked_add(1)
                .ok_or_else(|| Error::invalid_input("scalar source fragment cursor overflow"))?;
            if !selected(shared, fragment) {
                continue;
            }
            self.fragment_id = u32::try_from(fragment.id)
                .map_err(|_| Error::invalid_input("scalar fragment id exceeds UInt32"))?;
            self.row_offset = 0;
            self.deletions = deletions::load(&self.config, fragment).await?;
            self.row_ids = RowIds::open(&self.config, fragment).await?;
            if let Some(file) = data_file(shared, fragment) {
                let source = open_source(&self.config, file).await?;
                self.expected_rows = source.num_rows();
                self.current = Some(source.into_stream(shared.window_rows));
            } else {
                self.null_rows_remaining = fragment.physical_rows.ok_or_else(|| {
                    Error::invalid_input("scalar missing-column physical_rows is absent")
                })? as u64;
            }
        }
    }
}

/// Identifier emitted beside each independently admitted source value.
pub(in crate::index) enum RowIdentifier {
    Address,
    Id,
}

pub(in crate::index) struct OwnedTrainingSource {
    pub(in crate::index) schema: Arc<MemoryOwned<SchemaRef>>,
    pub(in crate::index) stream: BoxStream<'static, Result<MemoryOwned<RecordBatch>>>,
}

pub(in crate::index) async fn load_owned_source(
    dataset: &Dataset,
    column: &str,
    output_column: &str,
    identifier: RowIdentifier,
    fragments: Option<&[u32]>,
    train: bool,
    resources: Arc<IndexBuildResources>,
) -> Result<OwnedTrainingSource> {
    if !dataset.table_state.storage.has_direct_local_paths() {
        return Err(Error::not_supported(format!(
            "scalar trainer source requires accounted direct local storage: scheme={}, memory_limit_bytes={:?}, spill_limit_bytes={:?}",
            dataset.table_state.storage.scheme(),
            resources.options().memory_limit_bytes,
            resources.options().spill_limit_bytes
        )));
    }
    let field = dataset
        .schema()
        .field(column)
        .ok_or_else(|| Error::invalid_input(format!("no scalar source column={column}")))?;
    let primitive_vector = matches!(field.data_type(), DataType::FixedSizeList(ref child, dimension)
        if dimension > 0 && child.data_type().byte_width_opt().is_some());
    let flat_list = matches!(field.data_type(), DataType::List(ref child) | DataType::LargeList(ref child) if !child.data_type().is_nested());
    if (!field.children.is_empty() && !primitive_vector && !flat_list) || field.dictionary.is_some()
    {
        return Err(Error::not_supported(
            "resource index source requires flat values or one primitive list layer, without dictionaries",
        ));
    }
    let text_bytes = field
        .name
        .len()
        .checked_add(
            field
                .logical_type
                .deep_size_of_children(&mut Context::new()),
        )
        .and_then(|bytes| bytes.checked_add(column.len()))
        .ok_or_else(|| Error::invalid_input("scalar source schema size overflow"))?;
    let control_bytes = configuration_bytes(field, column.len())?
        .checked_add(
            field
                .deep_size_of()
                .checked_mul(8)
                .ok_or_else(|| Error::invalid_input("index source field size overflow"))?,
        )
        .and_then(|bytes| bytes.checked_add(output_column.len()))
        .ok_or_else(|| Error::invalid_input("index source controller size overflow"))?;
    let pool = resources.scratch_memory_pool();
    let control = MemoryOwned::<Option<Config>>::try_new(
        pool.as_ref(),
        "scalar scan controller",
        control_bytes,
        || Ok(None),
    )?;
    let filter = if let Some(ids) = fragments {
        let bytes = ids
            .len()
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_add(4096))
            .ok_or_else(|| Error::invalid_input("scalar fragment filter size overflow"))?;
        let owned =
            MemoryOwned::try_new(pool.as_ref(), "scalar fragment selection", bytes, || {
                Ok(ids.to_vec())
            })?;
        if ids.len() <= 1024 {
            Some(owned.try_map(|mut ids| {
                ids.sort_unstable();
                ids.dedup();
                Ok(ids)
            })?)
        } else {
            let (mut ids, owner) = owned.into_parts();
            Some(
                cpu_task_with_resources(
                    pool.clone(),
                    "scalar fragment selection ordering",
                    4096,
                    Arc::new(owner),
                    move || {
                        ids.sort_unstable();
                        ids.dedup();
                        Ok(ids)
                    },
                )?
                .await?,
            )
        }
    } else {
        None
    };
    let schema_bytes = text_bytes
        .checked_mul(16)
        .and_then(|bytes| {
            field
                .deep_size_of()
                .checked_mul(8)
                .and_then(|field| bytes.checked_add(field))
        })
        .and_then(|bytes| bytes.checked_add(8192))
        .ok_or_else(|| Error::invalid_input("scalar training schema size overflow"))?;
    let schema = Arc::new(MemoryOwned::try_new(
        pool.as_ref(),
        "scalar training schema",
        schema_bytes,
        || {
            Ok(Arc::new(ArrowSchema::new(vec![
                ArrowField::from(field)
                    .with_name(output_column)
                    .with_nullable(true),
                ArrowField::new(
                    if matches!(identifier, RowIdentifier::Address) {
                        ROW_ADDR
                    } else {
                        ROW_ID
                    },
                    DataType::UInt64,
                    false,
                ),
            ])))
        },
    )?);
    let io_bytes = resources
        .options()
        .memory_limit_bytes
        .unwrap_or(32 * 1024 * 1024)
        .min(32 * 1024 * 1024);
    let scan = ScanScheduler::new(
        dataset.table_state.storage.clone(),
        SchedulerConfig::new(io_bytes as u64),
    );
    // Vector consumers also need assignment and quantization workspace while
    // retaining the decoded parent. Do not let a wide decode occupy that room.
    let window_rows = if let DataType::FixedSizeList(child, dimension) = field.data_type() {
        let width = child
            .data_type()
            .byte_width_opt()
            .and_then(|width| width.checked_mul(dimension as usize))
            .and_then(|width| width.checked_add(128))
            .ok_or_else(|| Error::invalid_input("index vector decode row width overflow"))?;
        (pool.memory_limit_bytes().unwrap_or(32 << 20) / 256 / width).clamp(1, WINDOW_ROWS as usize)
            as u32
    } else {
        WINDOW_ROWS
    };
    let shared = Arc::new(control.try_map(|_| {
        Ok(Config {
            manifest: dataset.manifest.clone(),
            data_dir: dataset.data_dir(),
            base_dir: dataset.table_state.base.clone(),
            stable_row_ids: matches!(identifier, RowIdentifier::Id)
                && dataset.manifest.uses_stable_row_ids(),
            projection: Arc::new(Schema {
                fields: vec![field.clone()],
                metadata: Default::default(),
            }),
            schema: schema.clone(),
            filter,
            scan,
            read_budget: dataset
                .session
                .read_budget()
                .map(|budget| budget.reader(QueryId::unique())),
            resources: resources.clone(),
            // Structural files map leaf field IDs to physical columns. List
            // parents carry schema identity but have no separate column.
            field_id: field.children.first().map_or(field.id, |child| child.id),
            window_rows,
        })
    })?);
    if train {
        preflight(&shared).await?;
    }
    let source: BoxStream<'static, Result<MemoryOwned<RecordBatch>>> = if train {
        futures::stream::try_unfold(
            Source {
                config: shared,
                fragment_index: 0,
                current: None,
                fragment_id: 0,
                row_offset: 0,
                expected_rows: 0,
                null_rows_remaining: 0,
                deletions: None,
                row_ids: RowIds::Address,
            },
            |mut source| async move {
                source
                    .next_batch()
                    .await
                    .map(|batch| batch.map(|batch| (batch, source)))
            },
        )
        .boxed()
    } else {
        futures::stream::empty().boxed()
    };
    Ok(OwnedTrainingSource {
        schema,
        stream: source,
    })
}

pub(super) async fn load_training_data(
    dataset: &Dataset,
    column: &str,
    criteria: &TrainingCriteria,
    fragments: Option<&[u32]>,
    train: bool,
    resources: Arc<IndexBuildResources>,
) -> Result<ResourceBatchStream> {
    if criteria.needs_row_ids == criteria.needs_row_addrs {
        return Err(Error::not_supported(
            "resource scalar source requires exactly one row-ID or row-address column",
        ));
    }
    let identifier = if criteria.needs_row_addrs {
        RowIdentifier::Address
    } else {
        RowIdentifier::Id
    };
    let OwnedTrainingSource {
        schema,
        stream: source,
    } = load_owned_source(
        dataset,
        column,
        VALUE_COLUMN_NAME,
        identifier,
        fragments,
        train,
        resources.clone(),
    )
    .await?;
    let pool = resources.scratch_memory_pool();
    let source = if criteria.ordering == TrainingOrdering::Values {
        let sorted = ResourceSortStream::try_new(
            source,
            schema.clone(),
            resources,
            VALUE_COLUMN_NAME,
            SortOptions {
                descending: false,
                nulls_first: true,
            },
            WINDOW_ROWS as usize,
        )?;
        futures::stream::try_unfold(sorted, |mut sorted| async move {
            sorted
                .next_batch()
                .await
                .map(|batch| batch.map(|batch| (batch, sorted)))
        })
        .boxed()
    } else {
        source
    };
    ResourceBatchStream::try_new(source, schema, pool, WINDOW_ROWS as usize)?
        .with_input_boundaries()
}
