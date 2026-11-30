// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Projected FTS payload columns, keyed by immutable source field and physical row offset.
use std::{borrow::Cow, collections::HashMap, fmt, sync::Arc};

use arrow_array::{Array, ArrayRef, RecordBatch, UInt32Array, UInt64Array};
use arrow_schema::{Field, Schema};
use datafusion::{
    common::tree_node::TreeNodeRecursion,
    execution::{
        TaskContext,
        memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation},
    },
    physical_expr::PhysicalExpr,
};
use datafusion_physical_expr::EquivalenceProperties;
use datafusion_physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
    execution_plan::{Boundedness, EmissionType},
    metrics::{Count, ExecutionPlanMetricsSet, Gauge, MetricBuilder, MetricsSet},
    stream::RecordBatchStreamAdapter,
};
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::datatypes::Projection;
use lance_core::{
    ROW_ID,
    cache::{CacheKey, LanceCache},
    utils::address::RowAddress,
};
use lance_index::scalar::{
    FullTextSearchQuery, IndexFile, IndexStore,
    lance_format::{BufferedIndexFile, LanceIndexStore},
};
use lance_table::format::{Fragment, IndexMetadata};
use roaring::RoaringBitmap;
use std::sync::atomic::{AtomicUsize, Ordering};
use uuid::Uuid;

use crate::io::exec::take::batch::array_size;
use crate::{
    Dataset, Error, Result,
    dataset::{index::LanceIndexStoreExt, rowids::get_row_id_index},
    index::DatasetIndexExt,
};

const COVERING_FIELD_IDS: &str = "covering_field_ids";
const FILE_PREFIX: &str = "fts_covering_v1_";

pub fn resolve(dataset: &Dataset, names: &[String]) -> Result<Vec<i32>> {
    let mut ids = Vec::with_capacity(names.len());
    for name in names {
        let field = dataset
            .schema()
            .fields
            .iter()
            .find(|field| &field.name == name)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "covering_columns contains missing top-level field {name:?}"
                ))
            })?;
        let ty = field.data_type();
        if field.is_blob()
            || !(ty.is_primitive()
                || matches!(
                    ty,
                    arrow_schema::DataType::Boolean
                        | arrow_schema::DataType::Utf8
                        | arrow_schema::DataType::LargeUtf8
                        | arrow_schema::DataType::Binary
                        | arrow_schema::DataType::LargeBinary
                        | arrow_schema::DataType::FixedSizeBinary(_)
                ))
        {
            return Err(Error::invalid_input(format!(
                "unsupported covering_columns field {name:?} of type {ty}"
            )));
        }
        if matches!(
            name.as_str(),
            "_rowid" | "_rowaddr" | "_score" | "_doc_index"
        ) {
            return Err(Error::invalid_input(format!(
                "covering_columns contains reserved field {name:?}"
            )));
        }
        if ids.contains(&field.id) {
            return Err(Error::invalid_input(format!(
                "duplicate covering_columns field {name:?}"
            )));
        }
        ids.push(field.id);
    }
    Ok(ids)
}

/// The immutable base-file binding for this field. An overlay, ambiguous binding, or
/// a file without the field leaves this field to ordinary materialization.
fn file_name(fragment: &Fragment, id: i32) -> Option<String> {
    if fragment
        .overlays
        .iter()
        .any(|o| o.data_file.fields.contains(&id))
    {
        return None;
    }
    let mut sources = fragment.files.iter().filter_map(|file| {
        file.fields
            .iter()
            .position(|&field| field == id)
            .map(|position| (file, position))
    });
    let (file, position) = sources.next()?;
    if sources.next().is_some() {
        return None;
    }
    let column = if file.column_indices.is_empty() {
        u32::try_from(position).ok()?
    } else {
        u32::try_from(*file.column_indices.get(position)?).ok()?
    };
    let mut digest = blake3::Hasher::new();
    match file.base_id {
        Some(base_id) => {
            digest.update(&[1]);
            digest.update(&base_id.to_le_bytes());
        }
        None => {
            digest.update(&[0]);
        }
    };
    digest.update(&(file.path.len() as u64).to_le_bytes());
    digest.update(file.path.as_bytes());
    digest.update(&column.to_le_bytes());
    Some(format!(
        "{FILE_PREFIX}{id}_{}_{}.lance",
        fragment.id,
        digest.finalize().to_hex()
    ))
}

pub fn stored_fields(segment: &IndexMetadata) -> Option<&[i32]> {
    let details = segment.index_details.as_deref()?;
    (!segment.covering_fields.is_empty()
        && lance_index::scalar::inverted::is_inverted_details_type(&details.type_url))
    .then_some(segment.covering_fields.as_slice())
}

// The physical postings of a segment can survive removal of some entries from its
// logical coverage. Record their original ownership so a later delta never admits
// old hits for an in-place rewrite. Older writers without the hint rebuild safely.
const POPULATION: &str = "lance.fts.covering_population";
fn population(segment: &IndexMetadata, dataset: &Dataset) -> Option<String> {
    let mut digest = blake3::Hasher::new();
    digest.update(segment.uuid.as_bytes());
    for frag_id in segment.fragment_bitmap.as_ref()? {
        let frag = dataset.find_fragment(frag_id as u64)?;
        digest.update(&frag_id.to_le_bytes());
        if dataset.manifest().uses_stable_row_ids() {
            // A delete+reinsert can give a live row its predecessor's stable ID.
            if let Some(file) = &frag.deletion_file {
                digest.update(&[1]);
                digest.update(&file.id.to_le_bytes());
                digest.update(&file.read_version.to_le_bytes());
                digest.update(file.file_type.suffix().as_bytes());
                if let Some(base_id) = file.base_id {
                    digest.update(&[1]);
                    digest.update(&base_id.to_le_bytes());
                } else {
                    digest.update(&[0]);
                }
                for component in [
                    file.path.as_ref().map(|path| path.as_bytes()),
                    file.inline.as_deref(),
                ] {
                    match component {
                        Some(bytes) => {
                            digest.update(&[1]);
                            digest.update(&(bytes.len() as u64).to_le_bytes());
                            digest.update(bytes);
                        }
                        None => {
                            digest.update(&[0]);
                        }
                    }
                }
            } else {
                digest.update(&[0]);
            }
        }
    }
    Some(digest.finalize().to_hex().to_string())
}

pub fn record_population(segment: &mut IndexMetadata, dataset: &Dataset) {
    if stored_fields(segment).is_none() {
        return;
    }
    if let Some(files) = &mut segment.files {
        files.sort_unstable_by(|a, b| a.path.cmp(&b.path));
    }
    if let Some(value) = population(segment, dataset) {
        segment.metadata.insert(POPULATION.into(), value);
    } else {
        segment.metadata.remove(POPULATION);
    }
}

pub fn needs_rescan(dataset: &Dataset, segment: &IndexMetadata) -> bool {
    stored_fields(segment).is_some()
        && !segment
            .metadata
            .get(POPULATION)
            .zip(population(segment, dataset))
            .is_some_and(|(stored, live)| *stored == live)
}

/// Rebuild the postings and their payload from exactly the same pinned population.
/// Remap and incremental recovery both need a *committed* segment, whereas a
/// fragment-restricted inverted build initially emits distributed staging files.
pub async fn rebuild_segment(
    dataset: &Dataset,
    reference: &IndexMetadata,
    fragments: RoaringBitmap,
    progress: Arc<dyn lance_index::progress::IndexBuildProgress>,
) -> Result<IndexMetadata> {
    let (path, _) = super::append::index_field_path(dataset, reference).await?;
    if reference.base_id.is_none()
        && reference.files.as_ref().is_none_or(|files| {
            files
                .iter()
                .any(|file| lance_index::scalar::inverted::builder::is_staged_path(&file.path))
        })
    {
        super::scalar::inverted::finalize_segment_files_if_needed(dataset, reference).await?;
    }
    let params = super::scalar::load_scalar_segment_params(dataset, reference).await?;
    let uuid = Uuid::new_v4();
    let ids = fragments.iter().collect::<Vec<_>>();
    let built = super::scalar::build_scalar_index(
        dataset,
        &path,
        uuid,
        &params,
        true,
        Some(ids.clone()),
        None,
        progress,
    )
    .await?;
    let mut segment = IndexMetadata {
        uuid,
        base_id: None,
        clustering_id: None,
        created_at: Some(chrono::Utc::now()),
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(fragments),
        index_details: Some(Arc::new(built.index_details)),
        index_version: built.index_version as i32,
        files: None,
        ..reference.clone()
    };
    let mut files =
        match super::scalar::inverted::finalize_segment_files_if_needed(dataset, &segment).await? {
            Some(finalized) => finalized,
            None => built.files,
        };
    files.extend(write_fields(dataset, uuid, &reference.covering_fields, Some(&ids)).await?);
    segment.files = Some(lance_index::scalar::index_files_to_table(files));
    record_population(&mut segment, dataset);
    Ok(segment)
}

pub async fn write_fields(
    dataset: &Dataset,
    uuid: Uuid,
    ids: &[i32],
    subset: Option<&[u32]>,
) -> Result<Vec<IndexFile>> {
    let fields = ids
        .iter()
        .map(|&id| {
            dataset
                .schema()
                .field_by_id(id)
                .ok_or_else(|| Error::invalid_input(format!("missing covering field id {id}")))
        })
        .collect::<Result<Vec<_>>>()?;
    let fragments = match subset {
        Some(ids) => dataset.get_fragments_from_ids(ids)?,
        None => dataset.get_fragments(),
    };
    let store = LanceIndexStore::from_dataset_for_new(dataset, &uuid)?;
    let mut files = Vec::new();
    for fragment in fragments {
        // Read all carried fields in a single pass over the fragment. Include deleted slots:
        // a payload row number must be the original physical offset, even after a delete.
        let mut writers = Vec::new();
        let mut field_ids = Vec::new();
        for &field in &fields {
            let Some(name) = file_name(fragment.metadata(), field.id) else {
                continue;
            };
            let schema = Arc::new(Schema::new_with_metadata(
                vec![Field::from(field)],
                HashMap::from([(COVERING_FIELD_IDS.to_string(), field.id.to_string())]),
            ));
            writers.push((schema.clone(), store.new_index_file(&name, schema).await?));
            field_ids.push(field.id);
        }
        if writers.is_empty() {
            continue;
        }
        let projection = dataset.schema().project_by_ids(&field_ids, true);
        let reader = fragment
            .open(
                &projection,
                crate::dataset::fragment::FragReadConfig::default().with_ignore_deletions(true),
            )
            .await?;
        let mut batches = futures::StreamExt::buffered(reader.read_all(8192).await?, 2);
        let mut count = 0;
        while let Some(batch) = batches.try_next().await? {
            count += batch.num_rows();
            for (schema, writer) in &mut writers {
                let array = batch
                    .column_by_name(schema.field(0).name())
                    .ok_or_else(|| Error::internal("fragment scan omitted a covering field"))?;
                writer
                    .write_record_batch(RecordBatch::try_new(schema.clone(), vec![array.clone()])?)
                    .await?;
            }
        }
        if count != fragment.physical_rows().await? {
            return Err(Error::internal(
                "covering column count differs from physical fragment length",
            ));
        }
        for (schema, mut writer) in writers {
            let metadata = schema.metadata().clone();
            files.push(writer.finish_with_metadata(metadata).await?);
        }
    }
    Ok(files)
}

struct PayloadKey(String);

impl CacheKey for PayloadKey {
    type ValueType = BufferedIndexFile;
    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed(&self.0)
    }
    fn type_name() -> &'static str {
        "FtsCoveringEncodedFile"
    }
}

#[derive(Debug)]
struct CoveringMetrics {
    set: ExecutionPlanMetricsSet,
    fills: Count,
    fill_bytes: Count,
    demand_rows: Count,
    take_rows: Count,
    session_fill_peak: Gauge,
    output_peak: Gauge,
    output_reserved: AtomicUsize,
}

impl Default for CoveringMetrics {
    fn default() -> Self {
        let set = ExecutionPlanMetricsSet::new();
        Self {
            fills: MetricBuilder::new(&set).global_counter("covering_file_fills"),
            fill_bytes: MetricBuilder::new(&set).global_counter("covering_file_fill_bytes"),
            demand_rows: MetricBuilder::new(&set).global_counter("covering_demand_rows"),
            take_rows: MetricBuilder::new(&set).global_counter("covering_take_rows"),
            session_fill_peak: MetricBuilder::new(&set)
                .global_gauge("covering_session_fill_peak_bytes"),
            output_peak: MetricBuilder::new(&set).global_gauge("covering_output_peak_bytes"),
            output_reserved: AtomicUsize::default(),
            set,
        }
    }
}

/// Sum live output reservations across all batches and partitions of this node.
struct CoveringOutput<'a> {
    reservation: MemoryReservation,
    metrics: &'a CoveringMetrics,
}

impl<'a> CoveringOutput<'a> {
    fn new(pool: &Arc<dyn MemoryPool>, metrics: &'a CoveringMetrics) -> Self {
        Self {
            reservation: MemoryConsumer::new("FtsCoveringOutput").register(pool),
            metrics,
        }
    }

    fn try_grow(&self, bytes: usize) -> Result<()> {
        self.reservation.try_grow(bytes)?;
        let prev = self
            .metrics
            .output_reserved
            .fetch_add(bytes, Ordering::Relaxed);
        self.metrics.output_peak.set_max(prev + bytes);
        Ok(())
    }
}

impl Drop for CoveringOutput<'_> {
    fn drop(&mut self) {
        self.metrics
            .output_reserved
            .fetch_sub(self.reservation.size(), Ordering::Relaxed);
    }
}

/// Bound speculative encoded-file reads across concurrent scans and fields. A denied
/// reservation always has a point-read path. Cache eviction accounts for resident values.
struct CoveringFill {
    in_flight: Arc<AtomicUsize>,
    reservation: MemoryReservation,
}

impl CoveringFill {
    /// Called only by the elected cache loader. The scheduled I/O owns its budget
    /// even if the consumer cancels before an already-issued read completes.
    async fn run<T: Send + 'static>(
        in_flight: &Arc<AtomicUsize>,
        pool: &Arc<dyn MemoryPool>,
        cache: &LanceCache,
        size: usize,
        metrics: &CoveringMetrics,
        read: impl Future<Output = Result<T>> + Send + 'static,
    ) -> Result<T> {
        let fill = Self::try_reserve(
            in_flight,
            pool,
            size,
            cache.capacity_bytes().unwrap_or_default(),
            cache.max_entry_bytes().unwrap_or_default(),
            &metrics.session_fill_peak,
        )
        .ok_or_else(|| Error::external(Box::new(FillDeclined)))?;
        let fills = metrics.fills.clone();
        let fill_bytes = metrics.fill_bytes.clone();
        lance_core::utils::tokio::spawn(async move {
            let _fill = fill;
            let value = read.await?;
            fills.add(1);
            fill_bytes.add(size);
            Ok(value)
        })
        .await
        .map_err(|e| Error::internal(format!("covering file loader failed: {e}")))?
    }

    fn try_reserve(
        in_flight: &Arc<AtomicUsize>,
        pool: &Arc<dyn MemoryPool>,
        encoded_bytes: usize,
        cache_capacity: usize,
        max_entry_bytes: u64,
        session_peak: &Gauge,
    ) -> Option<Self> {
        if encoded_bytes == 0 || encoded_bytes as u64 > max_entry_bytes {
            return None;
        }
        // Allow both the I/O response and its independently owned resident copy.
        // Limit temporary loads across the session to 1/8 of its current cache
        // budget. This also limits one fragment to 1/16 of that budget.
        let bytes = encoded_bytes.checked_mul(2)?;
        let limit = cache_capacity / 8;
        if bytes > limit {
            return None;
        }
        let reservation = MemoryConsumer::new("FtsCoveringExec").register(pool);
        reservation.try_grow(bytes).ok()?;
        let previous = in_flight
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(bytes).filter(|total| *total <= limit)
            })
            .ok()?;
        session_peak.set_max(previous + bytes);
        Some(Self {
            in_flight: in_flight.clone(),
            reservation,
        })
    }
}

impl Drop for CoveringFill {
    fn drop(&mut self) {
        self.in_flight
            .fetch_sub(self.reservation.size(), Ordering::Relaxed);
    }
}

#[derive(Debug)]
struct FillDeclined;
impl fmt::Display for FillDeclined {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FTS covering file exceeds current fill budget")
    }
}
impl std::error::Error for FillDeclined {}

#[derive(Debug)]
struct Payload {
    dataset: Arc<Dataset>,
    field: Field,
    id: i32,
    files: PayloadFiles,
}

impl Payload {
    async fn read(
        &self,
        fragment: u32,
        offsets: &[u32],
        pool: &Arc<dyn MemoryPool>,
        metrics: &CoveringMetrics,
    ) -> Result<Option<ArrayRef>> {
        let Some((segment, file)) = self.files.get(&self.dataset, fragment, self.id) else {
            return Ok(None);
        };
        let cache = &self.dataset.index_cache;
        let key = PayloadKey(format!("{}/{}", segment.uuid, file.path));
        let mut resident = cache.get_with_key(&key).await;
        if resident.is_none()
            && let Ok(size) = usize::try_from(file.size_bytes)
            && size > 0
            && cache
                .max_entry_bytes()
                .is_some_and(|limit| file.size_bytes <= limit)
        {
            let result = cache
                .get_or_insert_with_key(key, || async {
                    let store =
                        LanceIndexStore::from_dataset_for_existing(&self.dataset, segment).await?;
                    let name = file.path.clone();
                    CoveringFill::run(
                        &self.dataset.session.fts_covering_fill_bytes,
                        pool,
                        cache,
                        size,
                        metrics,
                        async move { store.buffer_index_file(&name, size).await },
                    )
                    .await
                })
                .await;
            match result {
                Ok(file) => resident = Some(file),
                Err(e)
                    if e.external_source()
                        .is_some_and(|source| source.is::<FillDeclined>()) => {}
                Err(e) if e.is_not_found() => return Ok(None),
                Err(e) => return Err(e),
            }
        }
        let demand = resident.is_none();
        let reader = match resident {
            Some(file) => file.reader(),
            None => {
                let store =
                    LanceIndexStore::from_dataset_for_existing(&self.dataset, segment).await?;
                match store
                    .open_covering_index_file(&file.path, file.size_bytes)
                    .await
                {
                    Ok(reader) => reader,
                    Err(e) if e.is_not_found() => return Ok(None),
                    Err(e) => return Err(e),
                }
            }
        };
        let schema = reader.schema();
        if offsets
            .last()
            .is_some_and(|&max| max as usize >= reader.num_rows())
            || schema.fields.len() != 1
            || schema
                .metadata
                .get(COVERING_FIELD_IDS)
                .and_then(|ids| ids.parse::<i32>().ok())
                != Some(self.id)
            || schema.fields[0].data_type() != *self.field.data_type()
        {
            return Ok(None);
        }
        let ranges = offsets
            .iter()
            .map(|&v| v as usize..v as usize + 1)
            .collect::<Vec<_>>();
        let batch = reader.read_ranges(&ranges, None).await?;
        if demand {
            metrics.demand_rows.add(batch.num_rows());
        }
        Ok(Some(batch.column(0).clone()))
    }

    async fn apply(
        &self,
        batch: RecordBatch,
        schema: Arc<Schema>,
        pool: &Arc<dyn MemoryPool>,
        metrics: &CoveringMetrics,
    ) -> Result<RecordBatch> {
        let logical = batch
            .column_by_name(ROW_ID)
            .and_then(|a| a.as_any().downcast_ref::<UInt64Array>())
            .ok_or_else(|| Error::internal("FTS source missing row ids"))?;
        let stable = get_row_id_index(&self.dataset).await?;
        let mut groups: HashMap<u32, Vec<(usize, u64, u32)>> = HashMap::new();
        for (position, id) in logical.iter().enumerate() {
            let Some(id) = id else { continue };
            let address = if let Some(stable) = &stable {
                let Some(address) = stable.get(id)? else {
                    continue;
                };
                address
            } else {
                RowAddress::from(id)
            };
            let frag = address.fragment_id();
            groups
                .entry(frag)
                .or_default()
                .push((position, id, address.row_offset()));
        }
        if groups.is_empty() {
            return Ok(RecordBatch::new_empty(schema));
        }
        let parallelism = self
            .dataset
            .object_store(None)
            .await?
            .io_parallelism()
            .max(1);
        // Charge the winner arrays held while other fragments complete and the
        // subsequent reordered copies to the caller's pool. The consumer owns the
        // final batch once it leaves this operator, like ordinary Take.
        let staging = CoveringOutput::new(pool, metrics);
        let staging = &staging;
        let materialized: Vec<_> =
            stream::iter(groups.into_iter().map(|(frag, mut rows)| async move {
                let Some(fragment) = self.dataset.get_fragment(frag as usize) else {
                    return Ok(None);
                };
                if fragment.metadata().deletion_file.is_some()
                    && let Some(deleted) = fragment.get_deletion_vector().await?
                {
                    rows.retain(|row| !deleted.contains(row.2));
                    if rows.is_empty() {
                        return Ok(None);
                    }
                }
                rows.sort_unstable_by_key(|row| row.2);
                let mut unique = rows
                    .iter()
                    .map(|(_, id, offset)| (*id, *offset))
                    .collect::<Vec<_>>();
                unique.dedup_by_key(|row| row.1);
                let offsets = unique.iter().map(|row| row.1).collect::<Vec<_>>();
                let stored = self.read(frag, &offsets, pool, metrics).await?;
                let values = if let Some(values) = stored {
                    values
                } else {
                    let ids = unique.iter().map(|row| row.0).collect::<Vec<_>>();
                    let projection = self
                        .dataset
                        .schema()
                        .project(&[self.field.name().as_str()])?;
                    let batch = self.dataset.take_rows(&ids, projection).await?;
                    metrics.take_rows.add(batch.num_rows());
                    batch.column(0).clone()
                };
                if values.len() != unique.len() {
                    return Err(Error::internal(
                        "FTS covering materialization lost a live row",
                    ));
                }
                let selected = winner_positions(rows, &offsets, &values, staging)?;
                Ok(Some((selected, values)))
            }))
            .buffer_unordered(parallelism)
            .try_filter_map(|item| std::future::ready(Ok(item)))
            .try_collect::<Vec<_>>()
            .await?;
        if materialized.is_empty() {
            return Ok(RecordBatch::new_empty(schema));
        }
        let mut slots = Vec::new();
        for (group, (rows, _)) in materialized.iter().enumerate() {
            slots.extend(
                rows.iter()
                    .map(|&(position, within)| (position, (group, within))),
            );
        }
        slots.sort_unstable_by_key(|row| row.0);
        let mut columns = if slots.len() == batch.num_rows() {
            // No masked rows. Preserve existing columns, including previously
            // materialized payloads, without allocating new Arrow buffers.
            batch.columns().to_vec()
        } else {
            let positions =
                UInt32Array::from(slots.iter().map(|row| row.0 as u32).collect::<Vec<_>>());
            // Masking may copy the input columns, including earlier covering fields.
            for column in batch.columns() {
                staging.try_grow(array_size(column.as_ref())?)?;
            }
            batch
                .columns()
                .iter()
                .map(|column| arrow_select::take::take(column.as_ref(), &positions, None))
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        let arrays = materialized
            .iter()
            .map(|(_, values)| values.as_ref())
            .collect::<Vec<_>>();
        columns.push(arrow_select::interleave::interleave(
            &arrays,
            &slots.into_iter().map(|row| row.1).collect::<Vec<_>>(),
        )?);
        Ok(RecordBatch::try_new(schema, columns)?)
    }
}

/// Reconstruct every winner in the original input, charging repeated variable-width values
/// before interleave allocates the final output buffers.
fn winner_positions(
    rows: Vec<(usize, u64, u32)>,
    offsets: &[u32],
    values: &ArrayRef,
    staging: &CoveringOutput<'_>,
) -> Result<Vec<(usize, usize)>> {
    staging.try_grow(values.get_array_memory_size())?;
    let mut selected = Vec::with_capacity(rows.len());
    let mut bytes = array_size(values.as_ref())?;
    let mut within = 0;
    for (i, (position, _, offset)) in rows.into_iter().enumerate() {
        if i > 0 {
            if offsets[within] == offset {
                bytes = bytes
                    .checked_add(array_size(values.slice(within, 1).as_ref())?)
                    .ok_or_else(|| {
                        Error::invalid_input("FTS covering result exceeds addressable memory")
                    })?;
            } else {
                within += 1;
            }
        }
        selected.push((position, within));
    }
    staging.try_grow(bytes)?;
    Ok(selected)
}

/// Borrow immutable file inventories from the snapshot. Keeping only segment indices
/// avoids a per-query allocation proportional to the number of fragments.
#[derive(Debug)]
struct PayloadFiles {
    indices: Arc<Vec<IndexMetadata>>,
    segments: Vec<usize>,
}

impl PayloadFiles {
    fn get(
        &self,
        dataset: &Dataset,
        fragment: u32,
        field: i32,
    ) -> Option<(&IndexMetadata, &lance_table::format::IndexFile)> {
        let source = dataset.find_fragment(u64::from(fragment))?;
        let name = file_name(source, field)?;
        self.segments.iter().find_map(|&index| {
            let segment = &self.indices[index];
            if !segment.fragment_bitmap.as_ref()?.contains(fragment) {
                return None;
            }
            let files = segment.files.as_deref()?;
            // The writer sorts its inventory. Imported inventories may be unordered.
            let entry = match files.binary_search_by(|f| f.path.cmp(&name)) {
                Ok(position) => &files[position],
                Err(_) => files.iter().find(|f| f.path == name)?,
            };
            Some((segment, entry))
        })
    }
}

#[derive(Debug)]
pub struct FtsCoveringExec {
    input: Arc<dyn ExecutionPlan>,
    payload: Arc<Payload>,
    properties: Arc<PlanProperties>,
    metrics: Arc<CoveringMetrics>,
}

impl FtsCoveringExec {
    fn new(input: Arc<dyn ExecutionPlan>, payload: Arc<Payload>) -> Self {
        let input_schema = input.schema();
        let mut fields = input_schema.fields().to_vec();
        fields.push(Arc::new(payload.field.clone()));
        let schema = Arc::new(Schema::new(fields));
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema),
            input.properties().partitioning.clone(),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self {
            input,
            payload,
            properties,
            metrics: Arc::default(),
        }
    }

    pub(crate) async fn plan(
        dataset: Arc<Dataset>,
        input: Arc<dyn ExecutionPlan>,
        projection: &Projection,
        query: &FullTextSearchQuery,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if dataset.manifest().reader_feature_flags
            & lance_table::feature_flags::FLAG_COVERED_INDEX_METADATA
            == 0
            || input.schema().column_with_name(ROW_ID).is_none()
        {
            return Ok(input);
        }
        // Bind this lookup to a single search key. Multi-index ranking keeps its
        // existing late materialization.
        let columns = query.columns();
        if columns.len() != 1 {
            return Ok(input);
        }
        let Some(key) = columns
            .iter()
            .next()
            .and_then(|name| dataset.schema().field(name))
        else {
            return Ok(input);
        };

        let indices = dataset.load_indices().await?;
        let mut plan = input.clone();
        for field in projection.to_bare_schema().fields {
            if input.schema().column_with_name(&field.name).is_some() {
                continue;
            }
            // A partial nested projection or a blob descriptor needs the scanner's
            // own materialization rules.
            if dataset.schema().field_by_id(field.id) != Some(&field) {
                return Ok(input);
            }
            let segments: Vec<_> = indices
                .iter()
                .enumerate()
                .filter_map(|(index, segment)| {
                    (segment.keyed_fields() == [key.id]
                        && segment.covering_fields.contains(&field.id)
                        && segment
                            .fragment_bitmap
                            .as_ref()
                            .is_some_and(|b| !b.is_empty())
                        && segment.files.is_some()
                        && segment.index_details.as_ref().is_some_and(|d| {
                            lance_index::scalar::inverted::is_inverted_details_type(&d.type_url)
                        }))
                    .then_some(index)
                })
                .collect();
            if segments.is_empty() {
                // Reading the table for other fields already incurs a combined Take.
                return Ok(input);
            }
            let payload = Payload {
                dataset: dataset.clone(),
                id: field.id,
                field: Field::from(&field),
                files: PayloadFiles {
                    indices: indices.clone(),
                    segments,
                },
            };
            plan = Arc::new(Self::new(plan, Arc::new(payload)));
        }
        Ok(plan)
    }
}

impl DisplayAs for FtsCoveringExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "FtsCoveringExec: column={}", self.payload.field.name())
    }
}

impl ExecutionPlan for FtsCoveringExec {
    fn name(&self) -> &str {
        "FtsCoveringExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.set.clone_inner())
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion::error::Result<TreeNodeRecursion>,
    ) -> datafusion::error::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        let [child]: [_; 1] = children.try_into().map_err(|_| {
            datafusion::error::DataFusionError::Internal("FTS payload requires one child".into())
        })?;
        Ok(Arc::new(Self::new(child, self.payload.clone())))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> datafusion::error::Result<SendableRecordBatchStream> {
        let pool = context.memory_pool().clone();
        let source = self.input.execute(partition, context)?;
        let schema = self.schema();
        let payload = self.payload.clone();
        let metrics = self.metrics.clone();
        let stream = source.and_then(move |batch| {
            let payload = payload.clone();
            let metrics = metrics.clone();
            let schema = schema.clone();
            let pool = pool.clone();
            async move { Ok(payload.apply(batch, schema, &pool, &metrics).await?) }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        )))
    }
}

#[cfg(test)]
mod covering_cache_tests {
    use super::*;
    use datafusion::execution::memory_pool::GreedyMemoryPool;

    struct TestKey(&'static str);
    impl CacheKey for TestKey {
        type ValueType = Vec<u8>;
        fn key(&self) -> Cow<'_, str> {
            Cow::Borrowed(self.0)
        }
        fn type_name() -> &'static str {
            "CoveringFillTest"
        }
    }

    #[tokio::test]
    async fn singleflight_admits_only_the_loader_and_observes_resize() {
        let session = crate::session::Session::default();
        let cache = session.index_cache.for_dataset("fill_test");
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
        let counter = &session.fts_covering_fill_bytes;
        let metrics = CoveringMetrics::default();
        let (resume, wait) = tokio::sync::oneshot::channel::<()>();
        let mut first = Box::pin(cache.get_or_insert_with_key(TestKey("one"), || {
            CoveringFill::run(counter, &pool, &cache, 32, &metrics, async move {
                wait.await.unwrap();
                Ok(vec![42; 32])
            })
        }));
        assert!(futures::poll!(&mut first).is_pending());
        let mut waiter = Box::pin(cache.get_or_insert_with_key(TestKey("one"), || async {
            panic!("second loader ran");
        }));
        assert!(futures::poll!(&mut waiter).is_pending());
        assert_eq!(pool.reserved(), 64);
        resume.send(()).unwrap();
        let (first, waiter) = futures::try_join!(first, waiter).unwrap();
        assert!(Arc::ptr_eq(&first, &waiter));
        assert_eq!(metrics.fills.value(), 1);
        assert_eq!(metrics.fill_bytes.value(), 32);
        assert_eq!(metrics.session_fill_peak.value(), 64);
        assert_eq!(pool.reserved(), 0);

        let (resume, wait) = tokio::sync::oneshot::channel::<()>();
        let mut loading = Box::pin(CoveringFill::run(
            counter,
            &pool,
            &cache,
            32,
            &metrics,
            async move {
                wait.await.unwrap();
                Ok(())
            },
        ));
        assert!(futures::poll!(&mut loading).is_pending());
        session.set_index_cache_capacity(0).unwrap();
        drop(loading);
        assert_eq!(pool.reserved(), 64);
        let denied = CoveringFill::run(counter, &pool, &cache, 32, &metrics, async { Ok(()) })
            .await
            .unwrap_err();
        assert!(denied.external_source().unwrap().is::<FillDeclined>());
        resume.send(()).unwrap();
        while counter.load(Ordering::Relaxed) != 0 {
            tokio::task::yield_now().await;
        }
        session.set_index_cache_capacity(1024 * 1024).unwrap();
        assert_eq!(
            CoveringFill::run(counter, &pool, &cache, 32, &metrics, async { Ok(43) })
                .await
                .unwrap(),
            43
        );
        assert_eq!(pool.reserved(), 0);
        assert_eq!(metrics.fills.value(), 3);
        assert_eq!(metrics.fill_bytes.value(), 96);
    }

    #[tokio::test]
    async fn shared_backend_evicts_entries_while_sessions_own_independent_fills() {
        use crate::session::Session;
        use futures::FutureExt;
        use lance_core::cache::QuickCacheBackend;

        const CAPACITY: usize = 1 << 16;
        const FILE_SIZE: usize = CAPACITY / 16;
        let backend = Arc::new(QuickCacheBackend::with_shared_capacity(CAPACITY));
        let make_session =
            || Session::with_index_cache_backend(backend.clone(), 0, Default::default());
        let a = make_session();
        let b = make_session();
        let cache_a = a.index_cache.for_dataset("shared");
        let cache_b = b.index_cache.for_dataset("shared");
        let key = TestKey("warm");
        cache_a
            .insert_with_key(&key, Arc::new(vec![37; FILE_SIZE]))
            .await;
        let held = cache_b.get_with_key(&key).await.unwrap();

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(CAPACITY));
        let (resume, wait) = tokio::sync::oneshot::channel::<()>();
        let wait = async move { wait.await.unwrap() }.shared();
        let metrics_a = CoveringMetrics::default();
        let metrics_b = CoveringMetrics::default();
        let mut load_a = Box::pin(CoveringFill::run(
            &a.fts_covering_fill_bytes,
            &pool,
            &cache_a,
            FILE_SIZE,
            &metrics_a,
            wait.clone().map(Ok),
        ));
        let mut load_b = Box::pin(CoveringFill::run(
            &b.fts_covering_fill_bytes,
            &pool,
            &cache_b,
            FILE_SIZE,
            &metrics_b,
            wait.map(Ok),
        ));
        assert!(futures::poll!(&mut load_a).is_pending());
        assert!(futures::poll!(&mut load_b).is_pending());
        assert_eq!(metrics_a.session_fill_peak.value(), CAPACITY / 8);
        assert_eq!(metrics_b.session_fill_peak.value(), CAPACITY / 8);
        assert_eq!(pool.reserved(), CAPACITY / 4);

        a.set_index_cache_capacity(0).unwrap();
        assert!(cache_b.get_with_key(&key).await.is_none());
        assert_eq!(held.len(), FILE_SIZE);
        assert!(held.iter().all(|&byte| byte == 37));
        assert_eq!(pool.reserved(), CAPACITY / 4);
        resume.send(()).unwrap();
        futures::try_join!(load_a, load_b).unwrap();
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn restores_and_charges_repeated_winners() {
        let large = "w".repeat(8_192);
        let values: ArrayRef = Arc::new(arrow_array::StringArray::from(vec![
            "first",
            large.as_str(),
        ]));
        let rows = vec![(1, 7, 7), (2, 15, 15), (0, 15, 15)];
        let offsets = [7, 15];
        let limit = values.get_array_memory_size() + array_size(values.as_ref()).unwrap();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let metrics = CoveringMetrics::default();
        let staging = CoveringOutput::new(&pool, &metrics);
        assert!(winner_positions(rows.clone(), &offsets, &values, &staging).is_err());
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit + 16_384));
        let other = CoveringOutput::new(&pool, &metrics);
        let mut selection = winner_positions(rows, &offsets, &values, &other).unwrap();
        selection.sort_by_key(|row| row.0);
        assert_eq!(selection, [(0, 1), (1, 0), (2, 1)]);
        assert!(pool.reserved() >= limit + large.len());
        let peak = staging.reservation.size() + other.reservation.size();
        assert_eq!(metrics.output_peak.value(), peak);
        drop(other);
        drop(staging);
        assert_eq!(metrics.output_reserved.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.output_peak.value(), peak);
    }

    #[test]
    fn concurrent_fills_respect_cache_and_query_budgets() {
        let in_flight = Arc::new(AtomicUsize::new(0));
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64));
        let peak = Gauge::new();
        let reserve = |bytes, capacity, max_entry| {
            CoveringFill::try_reserve(&in_flight, &pool, bytes, capacity, max_entry, &peak)
        };
        // A 32-byte file read and owned copy reserve 64 bytes in both budgets.
        let first = reserve(32, 512, 32).unwrap();
        assert_eq!(in_flight.load(Ordering::Relaxed), 64);
        assert_eq!(pool.reserved(), 64);
        assert!(reserve(1, 512, 32).is_none());
        drop(first);
        assert_eq!(pool.reserved(), 0);
        assert_eq!(in_flight.load(Ordering::Relaxed), 0);
        assert!(reserve(32, 511, 32).is_none());
        assert!(reserve(32, 512, 31).is_none());
        assert!(reserve(33, 4096, 64).is_none());
        assert!(reserve(usize::MAX, usize::MAX, u64::MAX).is_none());

        let first = reserve(8, 256, 32).unwrap();
        assert!(reserve(16, 128, 32).is_none());
        assert!(reserve(9, 256, 32).is_none());
        assert_eq!(pool.reserved(), 16);
        drop(first);
        assert!(reserve(16, 256, 32).is_some());
    }
}
