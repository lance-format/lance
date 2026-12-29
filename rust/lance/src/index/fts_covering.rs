// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Project optional document columns at partition-local winning document ordinals.
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    fmt,
    sync::Arc,
};

use arrow_array::{Array, ArrayRef, RecordBatch, UInt64Array};
use arrow_schema::{Field, Schema};
use datafusion::{
    common::tree_node::TreeNodeRecursion,
    execution::{
        TaskContext,
        memory_pool::{MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation},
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
    ROW_ADDR, ROW_ID,
    cache::{CacheKey, CacheTier, LanceCache},
};
use lance_datafusion::exec::RecordBatchExec;
use lance_index::scalar::inverted::COVERING_SOURCE;
use lance_index::scalar::{
    FullTextSearchQuery,
    lance_format::{BufferedIndexColumn, CoveringFile, LanceIndexStore},
};
use lance_table::format::IndexMetadata;
use lance_table_runtime::{TakeOptions, TakeSelection};
use roaring::RoaringBitmap;
use std::sync::atomic::{AtomicUsize, Ordering};
use uuid::Uuid;

use crate::io::exec::take::batch::array_size;
use crate::{
    Dataset, Error, Result,
    dataset::index::LanceIndexStoreExt,
    index::DatasetIndexExt,
    io::exec::fts::{fts_doc_location, with_fts_doc_locations},
};

mod field_identity;
pub(super) use field_identity::{reconcile_staged_fields, source_snapshot};

/// Take covering columns in their stored physical representation so JSON
/// columns stay JSONB bytes instead of decoding to Arrow JSON text.
pub(super) async fn take_stored_columns(
    dataset: &Dataset,
    selection: TakeSelection<'_>,
    field_ids: &[i32],
    identity: Option<&str>,
) -> Result<RecordBatch> {
    let mut projection = Projection::empty(dataset.manifest.clone());
    projection.field_ids.extend(field_ids.iter().copied());
    match identity {
        Some(ROW_ID) => projection.with_row_id = true,
        Some(ROW_ADDR) => projection.with_row_addr = true,
        Some(other) => {
            return Err(Error::internal(format!(
                "unexpected FTS identity column {other}"
            )));
        }
        None => {}
    }
    let batch = dataset
        .table_view()
        .take_physical_with_io_stats(selection, &projection, false, TakeOptions::default(), None)
        .await?;
    Ok(batch.unwrap_or_else(|| RecordBatch::new_empty(Arc::new(projection.to_arrow_schema()))))
}

fn supports_covering_field(field: &lance_core::datatypes::Field) -> bool {
    use arrow_schema::DataType;
    let ty = field.data_type();
    !field.is_blob()
        && (ty.is_primitive()
            || matches!(
                ty,
                DataType::Boolean
                    | DataType::Utf8
                    | DataType::LargeUtf8
                    | DataType::Binary
                    | DataType::LargeBinary
                    | DataType::FixedSizeBinary(_)
            ))
}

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
        if !supports_covering_field(field) {
            return Err(Error::invalid_input(format!(
                "unsupported covering_columns field {name:?} of type {}",
                field.data_type()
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

pub fn stored_fields(segment: &IndexMetadata) -> Option<&[i32]> {
    stored_fields_parts(&segment.covering_fields, segment.index_details.as_deref())
}

fn stored_fields_parts<'a>(
    covering_fields: &'a [i32],
    index_details: Option<&prost_types::Any>,
) -> Option<&'a [i32]> {
    let details = index_details?;
    (!covering_fields.is_empty()
        && lance_index::scalar::inverted::is_inverted_details_type(&details.type_url))
    .then_some(covering_fields)
}

// The physical postings of a segment can survive removal of some entries from its
// logical coverage. Record their original ownership so a later delta never admits
// old hits for an in-place rewrite. Older writers without the hint rebuild safely.
const POPULATION: &str = "lance.fts.covering_population";
fn population(segment: &IndexMetadata, dataset: &Dataset) -> Option<String> {
    population_parts(segment.uuid, segment.fragment_bitmap.as_ref()?, dataset)
}

fn population_parts(
    uuid: Uuid,
    fragment_bitmap: &RoaringBitmap,
    dataset: &Dataset,
) -> Option<String> {
    let mut digest = blake3::Hasher::new();
    digest.update(uuid.as_bytes());
    for frag_id in fragment_bitmap {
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

/// Only a build that reads the table can stamp a new source for stored values.
pub(super) async fn record_build(segment: &mut IndexMetadata, dataset: &Dataset) -> Result<()> {
    record_population(segment, dataset);
    if stored_fields(segment).is_some() {
        segment.metadata.remove(COVERING_SOURCE);
        if let Some(source) = source_snapshot(dataset).await? {
            segment.metadata.insert(COVERING_SOURCE.into(), source);
        }
    }
    Ok(())
}

/// [`record_build`] directly on an uncommitted [`crate::index::IndexSegment`].
pub(super) async fn record_build_segment(
    segment: &mut crate::index::IndexSegment,
    dataset: &Dataset,
) -> Result<()> {
    let is_covering_fts = stored_fields_parts(
        segment.covering_fields(),
        Some(segment.index_details().as_ref()),
    )
    .is_some();
    if !is_covering_fts {
        return Ok(());
    }
    segment
        .files_mut()
        .sort_unstable_by(|a, b| a.path.cmp(&b.path));
    if let Some(value) = population_parts(segment.uuid(), segment.fragment_bitmap(), dataset) {
        segment.metadata_mut().insert(POPULATION.into(), value);
    } else {
        segment.metadata_mut().remove(POPULATION);
    }
    segment.metadata_mut().remove(COVERING_SOURCE);
    if let Some(source) = source_snapshot(dataset).await? {
        segment
            .metadata_mut()
            .insert(COVERING_SOURCE.into(), source);
    }
    Ok(())
}

pub fn needs_rescan(dataset: &Dataset, segment: &IndexMetadata) -> bool {
    stored_fields(segment).is_some()
        && !segment
            .metadata
            .get(POPULATION)
            .zip(population(segment, dataset))
            .is_some_and(|(stored, live)| *stored == live)
}

/// A withdrawn live fragment can reuse IDs still present in an old owner's
/// postings. Include those owners even in append mode, and migrate any
/// remaining legacy identifiers in the same commit. A physical merge also
/// needs a rescan when it must refresh postings and stored values together.
/// Such a refresh alone must stay within the selected merge window.
pub(super) fn rescan_sources<'a>(
    dataset: &Dataset,
    segments: &[&'a IndexMetadata],
    window: &[&'a IndexMetadata],
    refresh_window: &[&'a IndexMetadata],
) -> Option<Vec<&'a IndexMetadata>> {
    let withdrawn = segments.iter().any(|s| needs_rescan(dataset, s));
    if !withdrawn && refresh_window.is_empty() {
        return None;
    }
    if dataset.manifest.uses_stable_row_ids() && segments.iter().any(|s| !s.results_are_row_addrs())
    {
        return Some(segments.to_vec());
    }
    if !withdrawn {
        return Some(refresh_window.to_vec());
    }
    let mut selected = window.to_vec();
    let window = selected.iter().map(|s| s.uuid).collect::<HashSet<_>>();
    selected.extend(
        segments
            .iter()
            .copied()
            .filter(|s| !window.contains(&s.uuid) && needs_rescan(dataset, s)),
    );
    Some(selected)
}

/// Rebuild the postings and their payload from exactly the same pinned population.
pub fn rebuild_segment<'a>(
    dataset: &'a Dataset,
    sources: &'a [&'a IndexMetadata],
    fragments: RoaringBitmap,
    progress: Arc<dyn lance_index::progress::IndexBuildProgress>,
) -> futures::future::BoxFuture<'a, Result<IndexMetadata>> {
    // Keep the FTS rebuild state off the caller's stack. Vector maintenance
    // shares the same async callers and can run on a JVM thread.
    Box::pin(async move {
        let rebuild = super::scalar::inverted::plan_covering_rebuild(dataset, sources).await?;
        let uuid = Uuid::new_v4();
        let ids = fragments.iter().collect::<Vec<_>>();
        let built = super::scalar::build_scalar_index(
            dataset,
            &rebuild.column,
            uuid,
            &rebuild.params,
            true,
            Some(ids),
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
            files: Some(built.files),
            ..rebuild.reference.clone()
        };
        record_build(&mut segment, dataset).await?;
        segment.minor_version = super::segment::written_minor_version(&segment);
        Ok(segment)
    })
}

struct PayloadKey(String);

impl CacheKey for PayloadKey {
    type ValueType = BufferedIndexColumn;
    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed(&self.0)
    }
    fn type_name() -> &'static str {
        "FtsCoveringEncodedColumn"
    }
}

// Kept in the dataset-scoped index cache so evicting or clearing it also forgets
// the touch. The distinct key type separates it from the encoded column itself.
struct PayloadTouch<'a>(&'a str);

impl CacheKey for PayloadTouch<'_> {
    type ValueType = u8;
    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed(self.0)
    }
    fn type_name() -> &'static str {
        "FtsCoveringRemoteTouch"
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
    borrowed: Gauge,
    borrowed_peak: Gauge,
    borrowed_total: AtomicUsize,
    output_peak: Gauge,
    output_reserved: AtomicUsize,
}

impl Default for CoveringMetrics {
    fn default() -> Self {
        let set = ExecutionPlanMetricsSet::new();
        Self {
            fills: MetricBuilder::new(&set).global_counter("covering_column_fills"),
            fill_bytes: MetricBuilder::new(&set).global_counter("covering_column_fill_bytes"),
            demand_rows: MetricBuilder::new(&set).global_counter("covering_demand_rows"),
            take_rows: MetricBuilder::new(&set).global_counter("covering_take_rows"),
            session_fill_peak: MetricBuilder::new(&set)
                .global_gauge("covering_session_fill_peak_bytes"),
            borrowed: MetricBuilder::new(&set).global_gauge("covering_encoded_borrowed_bytes"),
            borrowed_peak: MetricBuilder::new(&set)
                .global_gauge("covering_encoded_borrowed_peak_bytes"),
            borrowed_total: AtomicUsize::default(),
            output_peak: MetricBuilder::new(&set).global_gauge("covering_output_peak_bytes"),
            output_reserved: AtomicUsize::default(),
            set,
        }
    }
}

/// Encoded backing borrowed by active readers, including a read draining after
/// eviction. This is a sum of reader borrows, not additional cache ownership.
struct CoveringBorrow {
    bytes: usize,
    metrics: Arc<CoveringMetrics>,
}

impl CoveringBorrow {
    fn new(bytes: usize, metrics: &Arc<CoveringMetrics>) -> Arc<Self> {
        let previous = metrics.borrowed_total.fetch_add(bytes, Ordering::Relaxed);
        metrics.borrowed_peak.set_max(previous + bytes);
        metrics.borrowed.add(bytes);
        Arc::new(Self {
            bytes,
            metrics: metrics.clone(),
        })
    }
}

impl Drop for CoveringBorrow {
    fn drop(&mut self) {
        self.metrics
            .borrowed_total
            .fetch_sub(self.bytes, Ordering::Relaxed);
        self.metrics.borrowed.sub(self.bytes);
    }
}

/// Sum live output reservations across all batches and partitions of this node.
struct CoveringOutput {
    reservation: MemoryReservation,
    metrics: Arc<CoveringMetrics>,
}

impl CoveringOutput {
    fn new(pool: &Arc<dyn MemoryPool>, metrics: &Arc<CoveringMetrics>) -> Self {
        Self {
            reservation: MemoryConsumer::new("FtsCoveringOutput").register(pool),
            metrics: metrics.clone(),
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

impl Drop for CoveringOutput {
    fn drop(&mut self) {
        self.metrics
            .output_reserved
            .fetch_sub(self.reservation.size(), Ordering::Relaxed);
    }
}

/// Bound speculative encoded column reads across concurrent scans and fields. A denied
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

    fn reservation_size(encoded_bytes: usize, capacity: usize, max_entry: u64) -> Option<usize> {
        if encoded_bytes == 0 || u64::try_from(encoded_bytes).ok()? > max_entry {
            return None;
        }
        // The response and owned copy share the session's 1/8 fill budget.
        let bytes = encoded_bytes.checked_mul(2)?;
        (bytes <= capacity / 8).then_some(bytes)
    }

    async fn should_fill(
        cache: &LanceCache,
        key: &PayloadKey,
        size: usize,
        remote: bool,
    ) -> Result<bool> {
        if Self::reservation_size(
            size,
            cache.capacity_bytes().unwrap_or_default(),
            cache.max_entry_bytes().unwrap_or_default(),
        )
        .is_none()
        {
            return Ok(false);
        }
        if !remote {
            return Ok(true);
        }
        // Concurrent callers count as separate touches. The actual fill below has
        // its own singleflight, and repeats admission against current budgets.
        let (_, already_touched) = cache
            .get_or_insert_with_key_hit(PayloadTouch(&key.0), || async { Ok(1) })
            .await?;
        Ok(already_touched)
    }

    fn try_reserve(
        in_flight: &Arc<AtomicUsize>,
        pool: &Arc<dyn MemoryPool>,
        encoded_bytes: usize,
        cache_capacity: usize,
        max_entry_bytes: u64,
        session_peak: &Gauge,
    ) -> Option<Self> {
        let bytes = Self::reservation_size(encoded_bytes, cache_capacity, max_entry_bytes)?;
        let limit = cache_capacity / 8;
        let reservation = MemoryConsumer::new("FtsCoveringExec").register(pool);
        reservation.try_grow(bytes).ok()?;
        let previous = in_flight
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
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
    async fn open_document_file(
        &self,
        segment: &IndexMetadata,
        file: &lance_table::format::IndexFile,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<Option<CoveringFile>> {
        let store = LanceIndexStore::from_dataset_for_existing(&self.dataset, segment).await?;
        let result = if matches!(pool.memory_limit(), MemoryLimit::Infinite) {
            store
                .open_covering_file(&file.path, file.size_bytes)
                .await
                .map(Some)
        } else {
            store
                .open_covering_file_from_cache(&file.path, file.size_bytes)
                .await
        };
        match result {
            Err(e) if e.is_not_found() => Ok(None),
            result => result,
        }
    }

    /// Decide before splitting a ranked page for point decoding. If no selected
    /// cloud partition can serve this field from cache, a large page benefits
    /// from the scanner grouping all its winners by fragment in one Take.
    async fn prefer_batch_take(
        &self,
        batch: &RecordBatch,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<bool> {
        use lance_io::storage::DEFAULT_CLOUD_IO_PARALLELISM;
        if batch.num_rows() < DEFAULT_CLOUD_IO_PARALLELISM {
            return Ok(false);
        }
        let cache = &self.dataset.index_cache;
        let mut checked = HashSet::new();
        let scratch = MemoryConsumer::new("FTS covering route").register(pool);
        for row in 0..batch.num_rows() {
            let Some((uuid, part, _)) = fts_doc_location(batch, row)? else {
                continue;
            };
            if checked.contains(&(uuid, part)) {
                continue;
            }
            let Some((segment, file)) = self.files.get(uuid, part) else {
                continue;
            };
            let store = self.dataset.storage_for_index(segment).await?;
            if !store.is_cloud() || batch.num_rows() < store.io_parallelism() {
                return Ok(false);
            }
            // Distinct-partition descriptors are transient and optional.
            // Decline this optimization if the task cannot hold the next entry.
            if scratch.try_grow(128).is_err() {
                return Ok(false);
            }
            checked.insert((uuid, part));
            let key = PayloadKey(format!("{uuid}/{part}/{}", self.id));
            if cache.peek_tier_with_key(&key).await != CacheTier::Absent {
                return Ok(false);
            }
            let capacity = cache.capacity_bytes().unwrap_or_default();
            let max_entry = cache.max_entry_bytes().unwrap_or_default();
            if capacity == 0 || max_entry == 0 {
                continue;
            }
            let Some(docs) = self.open_document_file(segment, file, pool).await? else {
                continue;
            };
            if let Some(name) = self.physical_name(docs.schema(), segment, pool).await
                && let Some(buffers) = docs.column_buffers(name)?
                && !buffers.miniblock_only()
                && CoveringFill::reservation_size(buffers.size(), capacity, max_entry).is_some()
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    async fn read(
        &self,
        uuid: Uuid,
        partition: u64,
        offsets: &[u64],
        pool: &Arc<dyn MemoryPool>,
        metrics: &Arc<CoveringMetrics>,
        staging: &CoveringOutput,
    ) -> Result<Option<Vec<ArrayRef>>> {
        let Some((segment, file)) = self.files.get(uuid, partition) else {
            return Ok(None);
        };
        let cache = &self.dataset.index_cache;
        let key = PayloadKey(format!("{uuid}/{partition}/{}", self.id));
        let mut demand = false;
        let mut remote_demand = false;
        let (reader, borrow) = if let Some(resident) = cache.get_with_key(&key).await {
            (
                resident.points(),
                Some(CoveringBorrow::new(resident.encoded_bytes(), metrics)),
            )
        } else {
            let Some(docs) = self.open_document_file(segment, file, pool).await? else {
                return Ok(None);
            };
            let docs = Arc::new(docs);
            let Some(physical) = self.physical_name(docs.schema(), segment, pool).await else {
                return Ok(None);
            };
            let remote = self.dataset.storage_for_index(segment).await?.is_cloud();
            let mut resident = None;
            if cache.max_entry_bytes().is_some_and(|n| n > 0)
                && let Some(buffers) = docs.column_buffers(physical)?
                && !buffers.miniblock_only()
                && CoveringFill::should_fill(cache, &key, buffers.size(), remote).await?
            {
                let file = docs.clone();
                let result = cache
                    .get_or_insert_with_key(key, || async {
                        CoveringFill::run(
                            &self.dataset.session.fts_covering_fill_bytes,
                            pool,
                            cache,
                            buffers.size(),
                            metrics,
                            async move { file.buffer_column(buffers).await },
                        )
                        .await
                    })
                    .await;
                match result {
                    Ok(column) => resident = Some(column),
                    Err(e)
                        if e.external_source()
                            .is_some_and(|source| source.is::<FillDeclined>()) => {}
                    Err(e) => return Err(e),
                }
            }
            if let Some(column) = resident {
                (
                    column.points(),
                    Some(CoveringBorrow::new(column.encoded_bytes(), metrics)),
                )
            } else {
                demand = true;
                remote_demand = remote;
                (docs.points(), None)
            }
        };
        let Some(physical) = self.physical_name(reader.schema(), segment, pool).await else {
            return Ok(None);
        };
        let Some(column) = reader.column_index(physical)? else {
            return Ok(None);
        };
        // Preserve the single-point memory requirement for bounded or unknown
        // task pools. Unbounded remote scans can overlap four independent reads.
        let parallelism = if remote_demand && matches!(pool.memory_limit(), MemoryLimit::Infinite) {
            4
        } else {
            1
        };
        let mut points = stream::iter(offsets.iter().copied())
            .map(|row| {
                let reader = reader.clone();
                let borrow = borrow.clone();
                let ty = self.field.data_type().clone();
                let work = CoveringOutput::new(pool, metrics);
                // A single point has at most a 16-byte offset pair, two Arrow value
                // buffers and one validity bitmap, plus the scalar's fixed scaffolding.
                async move {
                    work.try_grow(1024)?;
                    lance_core::utils::tokio::spawn(async move {
                        let _borrow = borrow;
                        let value = reader
                            .read(column, row, &ty, |bytes| {
                                // One I/O response, a possible scheduler assembly and a detached
                                // Arrow copy. The reader rejects codecs without a physical bound.
                                work.try_grow(bytes.checked_mul(3).ok_or_else(|| {
                                    Error::invalid_input(
                                        "covering point exceeds addressable memory",
                                    )
                                })?)
                            })
                            .await?;
                        Ok::<_, Error>((value, work))
                    })
                    .await
                    .map_err(|e| Error::internal(format!("covering point reader failed: {e}")))?
                }
            })
            .buffered(parallelism);
        let mut values = Vec::with_capacity(offsets.len());
        while let Some((value, _work)) = points.try_next().await? {
            let Some(value) = value else {
                return Ok(None);
            };
            // Transfer the Arrow scalar to batch staging before the I/O task's
            // reservation (which also survives consumer cancellation) is released.
            staging.try_grow(value.get_array_memory_size())?;
            values.push(value);
        }
        if demand {
            metrics.demand_rows.add(values.len());
        }
        Ok(Some(values))
    }

    /// Bind physical names at write time to logical dataset fields at read time.
    async fn physical_name<'a>(
        &self,
        schema: &'a lance_core::datatypes::Schema,
        segment: &IndexMetadata,
        pool: &Arc<dyn MemoryPool>,
    ) -> Option<&'a str> {
        let fields = lance_index::scalar::inverted::covering_document_fields(
            schema,
            &segment.covering_fields,
        )?;
        let field = fields.get(&self.id)?;
        if field.data_type() != *self.field.data_type() {
            return None;
        }
        let source = schema.metadata.get(COVERING_SOURCE)?;
        // A bounded query uses only an already-proven binding. Walking manifests
        // can load a whole transaction outside the query pool.
        let cache_only = !matches!(pool.memory_limit(), MemoryLimit::Infinite);
        field_identity::field_binding(&self.dataset, source, &[self.id], cache_only, None)
            .await
            .map(|binding| binding.covers(segment))
            .unwrap_or_else(|error| {
                log::debug!("Cannot verify stored FTS field {}: {error}", self.id);
                false
            })
            .then_some(field.name.as_str())
    }

    async fn apply(
        &self,
        batch: RecordBatch,
        schema: Arc<Schema>,
        pool: &Arc<dyn MemoryPool>,
        metrics: &Arc<CoveringMetrics>,
    ) -> Result<Option<RecordBatch>> {
        let addresses = batch
            .column_by_name(ROW_ADDR)
            .and_then(|a| a.as_any().downcast_ref::<UInt64Array>())
            .ok_or_else(|| Error::internal("FTS source missing row addresses"))?;
        if !matches!(pool.memory_limit(), MemoryLimit::Infinite)
            && batch
                .column_by_name(crate::io::exec::fts::FTS_DOC_LOCATION)
                .is_some_and(|locations| locations.null_count() != 0)
        {
            return Ok(None);
        }
        let staging = CoveringOutput::new(pool, metrics);
        // The grouping map, row/slot vectors and Arrow interleave's per-input
        // references are linear in the winning batch. Account before constructing them.
        staging.try_grow(batch.num_rows().checked_mul(256).ok_or_else(|| {
            Error::invalid_input("FTS winner batch exceeds addressable memory")
        })?)?;
        let mut groups = HashMap::<Option<(Uuid, u64)>, Vec<(usize, u64, u64)>>::new();
        for (position, address) in addresses.iter().enumerate() {
            let address =
                address.ok_or_else(|| Error::internal("null row address in ranked FTS output"))?;
            let location = fts_doc_location(&batch, position)?;
            let (group, ordinal) = match location {
                Some((uuid, part, doc)) => (Some((uuid, part)), u64::from(doc)),
                None => (None, address),
            };
            groups
                .entry(group)
                .or_default()
                .push((position, address, ordinal));
        }
        if groups.is_empty() {
            return Ok(Some(RecordBatch::new_empty(schema)));
        }

        let mut arrays = Vec::<ArrayRef>::new();
        let mut slots = vec![(0, 0); batch.num_rows()];
        for (location, mut rows) in groups {
            rows.sort_unstable_by_key(|row| row.2);
            let mut unique = rows
                .iter()
                .map(|(_, address, offset)| (*address, *offset))
                .collect::<Vec<_>>();
            unique.dedup_by_key(|row| row.1);
            let offsets = unique.iter().map(|row| row.1).collect::<Vec<_>>();
            let points = match location {
                Some((uuid, partition)) => {
                    self.read(uuid, partition, &offsets, pool, metrics, &staging)
                        .await?
                }
                None => None,
            };
            let base = arrays.len();
            let stored = points.is_some();
            if let Some(points) = points {
                arrays.extend(points);
            } else {
                // The finite-pool caller routes the input through the scanner's
                // same-snapshot Take. Do not run an unchecked table decode here.
                if !matches!(pool.memory_limit(), MemoryLimit::Infinite)
                    || rows.len() == batch.num_rows()
                {
                    return Ok(None);
                }
                let addresses = unique
                    .iter()
                    .map(|(address, _)| *address)
                    .collect::<Vec<_>>();
                let taken = take_stored_columns(
                    &self.dataset,
                    TakeSelection::RowAddresses(&addresses),
                    &[self.id],
                    None,
                )
                .await?;
                if taken.num_rows() != addresses.len() {
                    return Err(Error::internal(
                        "FTS covering materialization lost a live row",
                    ));
                }
                let values = taken.column(0).clone();
                staging.try_grow(values.get_array_memory_size())?;
                arrays.push(values);
                metrics.take_rows.add(addresses.len());
            }
            for (position, _, ordinal) in rows {
                let within = offsets
                    .binary_search(&ordinal)
                    .expect("ordinal present in winning rows");
                let (array, element) = if stored {
                    (base + within, 0)
                } else {
                    (base, within)
                };
                // Includes repeated winners before allocating the final Arrow array.
                let bytes = if stored {
                    array_size(arrays[array].as_ref())?
                } else {
                    array_size(arrays[array].slice(element, 1).as_ref())?
                };
                staging.try_grow(bytes)?;
                slots[position] = (array, element);
            }
        }
        let mut columns = batch.columns().to_vec();
        columns.push(arrow_select::interleave::interleave(
            &arrays.iter().map(AsRef::as_ref).collect::<Vec<_>>(),
            &slots,
        )?);
        Ok(Some(RecordBatch::try_new(schema, columns)?))
    }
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
        uuid: Uuid,
        partition: u64,
    ) -> Option<(&IndexMetadata, &lance_table::format::IndexFile)> {
        let segment = self
            .segments
            .iter()
            .map(|&i| &self.indices[i])
            .find(|s| s.uuid == uuid)?;
        let name = format!("part_{partition}_docs.lance");
        let files = segment.files.as_deref()?;
        let file = files
            .binary_search_by(|f| f.path.cmp(&name))
            .ok()
            .map(|i| &files[i])
            .or_else(|| files.iter().find(|f| f.path == name))?;
        Some((segment, file))
    }
}

#[derive(Debug)]
pub struct FtsCoveringExec {
    input: Arc<dyn ExecutionPlan>,
    fallback: Arc<dyn ExecutionPlan>,
    payload: Arc<Payload>,
    properties: Arc<PlanProperties>,
    metrics: Arc<CoveringMetrics>,
}

impl FtsCoveringExec {
    fn new(
        input: Arc<dyn ExecutionPlan>,
        fallback: Arc<dyn ExecutionPlan>,
        payload: Arc<Payload>,
    ) -> Self {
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
            fallback,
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
        index_name: Option<&str>,
        take: impl Fn(Arc<dyn ExecutionPlan>, Projection) -> Result<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if dataset.manifest().reader_feature_flags
            & lance_table::feature_flags::FLAG_INDEPENDENT_COVERING_FIELDS
            == 0
            || input.schema().column_with_name(ROW_ADDR).is_none()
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
        let mut payloads = Vec::new();
        for field in projection.to_bare_schema().fields {
            if input.schema().column_with_name(&field.name).is_some() {
                continue;
            }
            // A partial nested projection or a blob descriptor needs the scanner's
            // own materialization rules.
            if !supports_covering_field(&field)
                || dataset.schema().field_by_id(field.id) != Some(&field)
            {
                return Ok(input);
            }
            let segments: Vec<_> = indices
                .iter()
                .enumerate()
                .filter_map(|(index, segment)| {
                    (index_name.is_none_or(|name| segment.name == name)
                        && segment.keyed_fields() == [key.id]
                        && segment.covering_fields.contains(&field.id)
                        && segment
                            .fragment_bitmap
                            .as_ref()
                            .is_some_and(|b| !b.is_empty())
                        && !dataset.manifest.fragments.iter().any(|f| {
                            !f.overlays.is_empty()
                                && segment
                                    .fragment_bitmap
                                    .as_ref()
                                    .is_some_and(|b| b.contains(f.id as u32))
                                && f.overlays.iter().any(|o| {
                                    o.committed_version > segment.dataset_version
                                        && o.data_file.fields.contains(&field.id)
                                })
                        })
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
            payloads.push(payload);
        }
        if payloads.is_empty() {
            return Ok(input);
        }
        let Some(mut plan) = with_fts_doc_locations(input.clone())? else {
            return Ok(input);
        };
        for payload in payloads {
            // Preserve the scanner's format-specific Take and reader options. At
            // execution its child is the already-ranked batch, never a second search.
            let placeholder = Arc::new(datafusion_physical_plan::empty::EmptyExec::new(
                plan.schema(),
            ));
            let mut field = Projection::empty(dataset.clone());
            field.field_ids.insert(payload.id);
            let fallback = take(placeholder, field)?;
            plan = Arc::new(Self::new(plan, fallback, Arc::new(payload)));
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
        Ok(Arc::new(Self::new(
            child,
            self.fallback.clone(),
            self.payload.clone(),
        )))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> datafusion::error::Result<SendableRecordBatchStream> {
        let source = self.input.execute(partition, context.clone())?;
        let batch_size = context.session_config().batch_size();
        let route_payload = self.payload.clone();
        let pool = context.memory_pool().clone();
        let source = source
            .and_then(move |batch| {
                let payload = route_payload.clone();
                let pool = pool.clone();
                async move {
                    let take = payload.prefer_batch_take(&batch, &pool).await?;
                    let rows = batch.num_rows();
                    // Leave complete native Take inputs available for fragment grouping.
                    // Bound only the points path by the execution context's batch size.
                    let step = if take { rows.max(1) } else { batch_size };
                    Ok(stream::iter((0..rows).step_by(step).map(move |start| {
                        let part = if step >= rows {
                            batch.clone()
                        } else {
                            batch.slice(start, step.min(rows - start))
                        };
                        Ok::<_, datafusion::error::DataFusionError>((part, take))
                    })))
                }
            })
            .try_flatten();
        let schema = self.schema();
        let payload = self.payload.clone();
        let metrics = self.metrics.clone();
        let fallback = self.fallback.clone();
        let stream = source
            .and_then(move |(batch, take)| {
                let payload = payload.clone();
                let metrics = metrics.clone();
                let schema = schema.clone();
                let context = context.clone();
                let fallback = fallback.clone();
                async move {
                    if !take
                        && let Some(result) = payload
                            .apply(
                                batch.clone(),
                                schema.clone(),
                                context.memory_pool(),
                                &metrics,
                            )
                            .await?
                    {
                        return Ok(Box::pin(RecordBatchStreamAdapter::new(
                            schema,
                            stream::once(async { Ok(result) }),
                        )) as SendableRecordBatchStream);
                    }
                    // A finite pool may encounter an unbounded variable-width
                    // value or a residual. Let ordinary ordered Take stream its
                    // batches; collecting them here would defeat its byte budget.
                    // Keep the ranked keys together so Take can group them by fragment.
                    let input = Arc::new(RecordBatchExec::new(batch));
                    let plan = fallback.replace_children(
                        vec![input],
                        datafusion_physical_plan::ReplaceChildrenOptions::new(
                            datafusion_physical_plan::ChildrenPropertiesMode::Recompute,
                        ),
                    )?;
                    let order = schema
                        .fields()
                        .iter()
                        .map(|field| plan.schema().index_of(field.name()))
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    let taken = plan.execute(0, context)?;
                    let output_schema = schema.clone();
                    let stream = taken.map(move |batch| {
                        let batch = batch?;
                        let columns = order
                            .iter()
                            .map(|&index| batch.column(index).clone())
                            .collect();
                        let result = RecordBatch::try_new(output_schema.clone(), columns)?;
                        metrics.take_rows.add(result.num_rows());
                        Ok(result)
                    });
                    Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream))
                        as SendableRecordBatchStream)
                }
            })
            .try_flatten();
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
    async fn remote_covering_fill_requires_a_reusable_touch() {
        let session = crate::session::Session::default();
        session.set_index_cache_capacity(1 << 20).unwrap();
        let cache = session.index_cache.for_dataset("first");
        let second = session.index_cache.for_dataset("second");
        let key = PayloadKey("partition/field".into());
        assert!(
            CoveringFill::should_fill(&cache, &key, 32, false)
                .await
                .unwrap()
        );
        assert!(
            !CoveringFill::should_fill(&cache, &key, 1 << 20, true)
                .await
                .unwrap()
        );
        assert!(!cache.peek_resident_with_key(&PayloadTouch(&key.0)).await);
        let (left, right) = tokio::join!(
            CoveringFill::should_fill(&cache, &key, 32, true),
            CoveringFill::should_fill(&cache, &key, 32, true),
        );
        assert_ne!(left.unwrap(), right.unwrap());
        assert!(
            CoveringFill::should_fill(&cache, &key, 32, true)
                .await
                .unwrap()
        );
        assert!(
            !CoveringFill::should_fill(&second, &key, 32, true)
                .await
                .unwrap()
        );

        session.set_index_cache_capacity(0).unwrap();
        assert!(
            !CoveringFill::should_fill(&cache, &key, 32, true)
                .await
                .unwrap()
        );
        assert!(!cache.peek_resident_with_key(&PayloadTouch(&key.0)).await);
        session.set_index_cache_capacity(1 << 20).unwrap();
        assert!(
            !CoveringFill::should_fill(&cache, &key, 32, true)
                .await
                .unwrap()
        );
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

    #[tokio::test]
    async fn reserved_point_survives_cancellation_and_releases_to_other_queries() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8192));
        let metrics = Arc::new(CoveringMetrics::default());
        let held = CoveringOutput::new(&pool, &metrics);
        held.try_grow(6144).unwrap();
        let (resume, wait) = tokio::sync::oneshot::channel::<()>();
        let read = lance_core::utils::tokio::spawn(async move {
            wait.await.unwrap();
            drop(held);
        });
        drop(read);
        let other = CoveringOutput::new(&pool, &metrics);
        assert!(other.try_grow(4096).is_err());
        other.try_grow(1024).unwrap();
        resume.send(()).unwrap();
        while pool.reserved() > 1024 {
            tokio::task::yield_now().await;
        }
        other.try_grow(4096).unwrap();
        assert_eq!(metrics.output_peak.value(), 7168);
        drop(other);
        assert_eq!(pool.reserved(), 0);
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

#[cfg(test)]
mod remote_tests;
