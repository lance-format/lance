// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Join planning and capacity-limited assignment of raw vectors. Quantization
//! and file writing remain in the common pipeline.

use super::*;
use datafusion_physical_expr::{LexOrdering, PhysicalSortExpr, expressions::col};
use datafusion_physical_plan::sorts::sort::SortExec;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter as DataFusionStream;
use lance_arrow::deepcopy::deep_copy_batch_sliced;
use lance_datafusion::exec::{LanceExecutionOptions, OneShotExec, execute_plan};
use lance_index::vector::CENTROID_DIST_COLUMN;
use lance_select::{RowAddrTreeMap, RowSetOps};

const OWNER: &str = "__ivf_join_owner";
const ORDINAL: &str = "__ivf_join_ordinal";
const RAW_VECTOR: &str = "__ivf_join_raw_vector";
// One external sorter, independent of the number of removed partitions.
const SORT_MEMORY_BYTES: u64 = 128 * 1024 * 1024;

type PreparedJoinNewStream = (
    usize,
    Arc<FixedSizeListArray>,
    Arc<Vec<Option<u32>>>,
    BatchStream,
);

/// Immutable inputs to an assignment pass. Each retry owns a new room vector.
pub(in crate::index::vector) struct JoinAssignment {
    pub(super) reference: IvfModel,
    pub(super) kept: Vec<usize>,
    pub(super) reassign_ids: RoaringTreemap,
    owners: Vec<u32>,
    owner_offsets: Vec<(u64, usize)>,
    /// Disjoint row IDs per removed partition, sorted by ascending owner
    /// partition ID so dataset sources stream in exact `(OWNER, ROW_ID, ORDINAL)`
    /// order without external `SortExec` disk spill.
    owner_rows: Vec<(usize, RoaringTreemap)>,
    address_domain: bool,
    room: Vec<usize>,
    removed: HashSet<usize>,
    column: String,
    transformer: Arc<IvfTransformer>,
    distance_type: DistanceType,
    multivector: bool,
}

async fn scan_unassigned_join_batches_with<T, V>(
    input: &RawVectorSource,
    transformer: &Arc<IvfTransformer>,
    inline_cpu: bool,
    admission_guard: &Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
    transform: T,
    mut visit: V,
) -> Result<()>
where
    T: Fn(Arc<IvfTransformer>, RecordBatch) -> Result<RecordBatch> + Clone + Send + 'static,
    V: FnMut(u64, u32) -> Result<()>,
{
    let mut batches = input.open().await?;
    while let Some(batch) = batches.try_next().await? {
        let transformer = Arc::clone(transformer);
        let transform = transform.clone();
        let assigned = run_guarded_cpu(inline_cpu, admission_guard, move || {
            transform(transformer, batch)
        })
        .await?;
        let ids = row_ids(&assigned)?;
        let parts = assigned
            .column_by_name(PART_ID_COLUMN)
            .ok_or_else(|| Error::internal("join assignment has no partition ids"))?
            .as_primitive::<datatypes::UInt32Type>();
        for (id, part) in ids.values().iter().zip(parts.iter()) {
            let Some(part) = part else {
                continue;
            };
            visit(*id, part)?;
        }
    }
    Ok(())
}

async fn scan_unassigned_join_batches<V>(
    input: &RawVectorSource,
    transformer: &Arc<IvfTransformer>,
    inline_cpu: bool,
    admission_guard: &Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
    visit: V,
) -> Result<()>
where
    V: FnMut(u64, u32) -> Result<()>,
{
    scan_unassigned_join_batches_with(
        input,
        transformer,
        inline_cpu,
        admission_guard,
        |transformer, batch| transformer.transform(&batch),
        visit,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn update(
    dataset: &Dataset,
    column: &str,
    distance_type: DistanceType,
    transformer: Arc<IvfTransformer>,
    reference: &IvfModel,
    sources: &[ExistingIndex],
    input: &RawVectorSource,
    cached_new_assignments: Option<(&[u64], &[u32])>,
    partitions: Vec<usize>,
    sizes: Vec<usize>,
    target: usize,
    address_domain: bool,
    inline_cpu: bool,
    admission_guard: Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
) -> Result<(IvfModel, IvfUpdate)> {
    if partitions.is_empty() {
        return Ok((reference.clone(), IvfUpdate::Unchanged));
    }
    let (_, element_type) = get_vector_type(dataset.schema(), column)?;
    if !matches!(
        element_type,
        DataType::Float16
            | DataType::Float32
            | DataType::Float64
            | DataType::Int8
            | DataType::UInt8
    ) {
        return Err(Error::invalid_input(format!(
            "unsupported join vector element type {element_type}"
        )));
    }
    let removed: HashSet<_> = partitions.iter().copied().collect();
    let kept: Vec<_> = (0..reference.num_partitions())
        .filter(|id| !removed.contains(id))
        .collect();
    let centroids = reference
        .centroids_array()
        .ok_or_else(|| Error::internal("join reference has no centroids"))?;
    let is_multivector = is_multivector_column(dataset.schema(), column)?;
    let concurrency = partition_scan_concurrency(dataset, sources);
    let mut rows: Vec<(usize, RoaringTreemap)> = partitions
        .iter()
        .copied()
        .map(|partition| (partition, RoaringTreemap::new()))
        .collect();
    let mut source_removed_ids = vec![RoaringTreemap::new(); sources.len()];
    for_each_partition_row_ids(
        sources,
        &partitions,
        concurrency,
        |part_idx, source_idx, source_ids| {
            if !is_multivector && sources[source_idx].is_dataset_index {
                source_removed_ids[source_idx] |= &source_ids;
            }
            rows[part_idx].1 |= source_ids;
        },
    )
    .await?;
    // New values participate in the same whole-row reassignment as old values.
    if let Some((cached_ids, cached_parts)) = cached_new_assignments {
        for (&id, &part) in cached_ids.iter().zip(cached_parts.iter()) {
            if let Ok(position) = rows.binary_search_by_key(&(part as usize), |(p, _)| *p) {
                rows[position].1.insert(id);
            }
        }
    } else {
        scan_unassigned_join_batches(
            input,
            &transformer,
            inline_cpu,
            &admission_guard,
            |id, part| {
                if let Ok(position) = rows.binary_search_by_key(&(part as usize), |(p, _)| *p) {
                    rows[position].1.insert(id);
                }
                Ok(())
            },
        )
        .await?;
    }
    let mut reassign_ids = RoaringTreemap::new();
    for (_, ids) in &mut rows {
        *ids -= &reassign_ids;
        reassign_ids |= &*ids;
    }
    let owner_count = usize::try_from(reassign_ids.len())
        .map_err(|_| Error::invalid_input("join row count exceeds addressable memory"))?;
    // Global roaring rank scans preceding containers. Index their prefix
    // counts once so each lookup only ranks within one 16-bit container.
    let mut owner_offsets = Vec::new();
    for (offset, id) in reassign_ids.iter().enumerate() {
        let start = id & !u64::from(u16::MAX);
        if owner_offsets
            .last()
            .is_none_or(|&(previous, _)| previous != start)
        {
            owner_offsets.push((start, offset));
        }
    }
    let mut owners = vec![0; owner_count];
    for (partition, ids) in &rows {
        for id in ids {
            owners[owner_position(&reassign_ids, &owner_offsets, id)?] = *partition as u32;
        }
    }
    let mut owner_rows = rows;
    owner_rows.sort_by_key(|(partition, _)| *partition);
    let mut retained = sizes;
    if !reassign_ids.is_empty() {
        // Count occurrences, not distinct ids: all subvectors of a reassigned
        // row leave every survivor before its new assignments consume room.
        let mut filters = Vec::with_capacity(sources.len());
        let mut active_sources = Vec::with_capacity(sources.len());
        for (source_idx, (source, removed_ids)) in
            sources.iter().zip(source_removed_ids).enumerate()
        {
            let filter = source.old_data_filter().await?;
            filters.push(filter);
            if !is_multivector
                && source.is_dataset_index
                && let Some(filter) = filter
            {
                // A single-vector dataset row belongs to one old partition.
                // Other sources and explicit input may reassign its id, so
                // prove those ids fall outside this source's live coverage.
                // Public builder inputs may repeat ids across partitions and
                // must retain the occurrence-counting path.
                let mut candidates = RowAddrTreeMap::from(&reassign_ids - &removed_ids);
                filter.retain_old_rows(&mut candidates);
                if candidates.is_empty() {
                    continue;
                }
            }
            active_sources.push(source_idx);
        }
        subtract_kept_partition_occurrences(
            sources,
            &filters,
            &active_sources,
            &kept,
            &reassign_ids,
            concurrency,
            &mut retained,
        )
        .await?;
        if let Some((cached_ids, cached_parts)) = cached_new_assignments {
            for (&id, &part) in cached_ids.iter().zip(cached_parts.iter()) {
                if reassign_ids.contains(id) && !removed.contains(&(part as usize)) {
                    subtract_entries(&mut retained, part as usize, 1)?;
                }
            }
        } else {
            scan_unassigned_join_batches(
                input,
                &transformer,
                inline_cpu,
                &admission_guard,
                |id, part| {
                    if reassign_ids.contains(id) && !removed.contains(&(part as usize)) {
                        subtract_entries(&mut retained, part as usize, 1)?;
                    }
                    Ok(())
                },
            )
            .await?;
        }
    }
    let threshold = MAX_PARTITION_SIZE_FACTOR
        .checked_mul(target)
        .ok_or_else(|| Error::invalid_input("join threshold overflow"))?;
    let room = retained
        .into_iter()
        .map(|size| threshold.saturating_sub(size))
        .collect();
    let kept_ids = UInt32Array::from(kept.iter().map(|id| *id as u32).collect::<Vec<_>>());
    let mut model = reference.clone();
    model.centroids = Some(
        arrow::compute::take(centroids, &kept_ids, None)?
            .as_fixed_size_list()
            .clone(),
    );
    let assignment = JoinAssignment {
        reference: reference.clone(),
        kept,
        reassign_ids,
        owners,
        owner_offsets,
        owner_rows,
        address_domain,
        room,
        removed,
        column: column.to_owned(),
        transformer,
        distance_type,
        multivector: is_multivector,
    };
    Ok((model, IvfUpdate::Join(Arc::new(assignment))))
}

async fn count_partition_occurrences(
    source: &ExistingIndex,
    partition: usize,
    filter: Option<&OldIndexDataFilter>,
    reassign_ids: &RoaringTreemap,
) -> Result<usize> {
    let mut count = 0usize;
    let mut batches = source
        .index
        .partition_reader(partition, false, &NoOpMetricsCollector)
        .await?;
    while let Some(batch) = batches.try_next().await? {
        let ids = row_ids(&batch)?;
        let allowed = filter.map(|filter| filter.filter_row_ids(ids));
        let batch_count = ids
            .values()
            .iter()
            .enumerate()
            .filter(|(i, id)| {
                reassign_ids.contains(**id)
                    && allowed.as_ref().is_none_or(|allowed| allowed.value(*i))
            })
            .count();
        count = count
            .checked_add(batch_count)
            .ok_or_else(|| Error::invalid_input("join partition occurrence count overflow"))?;
    }
    Ok(count)
}

async fn subtract_kept_partition_occurrences(
    sources: &[ExistingIndex],
    filters: &[Option<&OldIndexDataFilter>],
    active_sources: &[usize],
    kept: &[usize],
    reassign_ids: &RoaringTreemap,
    concurrency: usize,
    retained: &mut [usize],
) -> Result<()> {
    let mut active_idx = 0usize;
    let mut kept_idx = 0usize;
    let tasks = std::iter::from_fn(move || {
        while active_idx < active_sources.len() {
            let source_idx = active_sources[active_idx];
            let num_partitions = sources[source_idx].index.ivf_model().num_partitions();
            while kept_idx < kept.len() {
                let partition = kept[kept_idx];
                kept_idx += 1;
                if partition < num_partitions {
                    return Some((source_idx, partition));
                }
            }
            active_idx += 1;
            kept_idx = 0;
        }
        None
    });
    let mut counts = stream::iter(tasks.map(|(source_idx, partition)| {
        let source = &sources[source_idx];
        let filter = filters[source_idx];
        async move {
            let count =
                count_partition_occurrences(source, partition, filter, reassign_ids).await?;
            Ok::<_, Error>((partition, count))
        }
    }))
    .buffered(concurrency.max(1));
    while let Some((partition, count)) = counts.try_next().await? {
        subtract_entries(retained, partition, count)?;
    }
    Ok(())
}

fn subtract_entries(sizes: &mut [usize], partition: usize, count: usize) -> Result<()> {
    let size = sizes
        .get_mut(partition)
        .ok_or_else(|| Error::internal(format!("join partition {partition} has no size")))?;
    *size = size.checked_sub(count).ok_or_else(|| {
        Error::invalid_input(format!(
            "join partition {partition} cannot remove {count} entries from size {size}"
        ))
    })?;
    Ok(())
}

fn owner_position(ids: &RoaringTreemap, offsets: &[(u64, usize)], id: u64) -> Result<usize> {
    if !ids.contains(id) {
        return Err(Error::internal(format!(
            "reassigned row {id} has no join owner"
        )));
    }
    let start = id & !u64::from(u16::MAX);
    let container = offsets
        .binary_search_by_key(&start, |&(start, _)| start)
        .map_err(|_| Error::internal(format!("join owner container for row {id} is missing")))?;
    Ok(offsets[container].1 + ids.range_cardinality(start..=id) as usize - 1)
}

impl JoinAssignment {
    /// Assign unaffected new rows first, then stream reassigned rows directly
    /// from `dataset` in ascending `(OWNER, ROW_ID, ORDINAL)` order with zero
    /// DataFusion `SortExec` disk spill.
    pub(in crate::index::vector::builder) async fn assign_from_dataset(
        self: &Arc<Self>,
        dataset: &Dataset,
        new: BatchStream,
    ) -> Result<BatchStream> {
        let (sort_batch_size, distances, old_to_new, new_stream) = self.prepare_new_stream(new)?;
        if self.reassign_ids.is_empty() {
            return Ok(new_stream);
        }

        let field = dataset
            .schema()
            .field(&self.column)
            .ok_or_else(|| Error::invalid_input(format!("column {} not found", self.column)))?;
        let arrow_field = Field::from(field);
        let dimension = utils::get_vector_dim(dataset.schema(), &self.column)?;
        let constrained_bytes = bounded_vector_scan_batch_bytes();
        let trim_heap = is_constrained_heap_limit();
        let batch_bytes = constrained_bytes.unwrap_or(RAW_VECTOR_FETCH_BYTES);
        let max_rows = if constrained_bytes.is_some() {
            if self.multivector {
                1
            } else {
                let row_bytes = dimension
                    .saturating_mul(vector_field_element_width(&arrow_field))
                    .saturating_add(size_of::<u64>());
                (batch_bytes / row_bytes.max(1)).clamp(1, sort_batch_size)
            }
        } else {
            u32::MAX as usize
        };
        let (rows_per_fetch, default_prefetch) =
            raw_vector_fetch_shape(self.multivector, dimension, &arrow_field, max_rows);
        let prefetch = if constrained_bytes.is_some() {
            1
        } else {
            default_prefetch
        };

        // Pack contiguous removed partitions into RAM-bounded owner-groups so
        // each group fetches its rows in ONE sequential fragment-coalesced scan
        // (~16 S3 GETs instead of O(rows) random point takes), orders rows in
        // RAM by `(OWNER, ROW_ID, ORDINAL)`, and emits with `0 B` SortExec spill.
        //
        // Multivector columns can expand unpredictably (e.g. 128+ sub-vectors/row),
        // so multivector owners are NEVER buffered in `collected` — each owner
        // streams directly in exact `(OWNER, ROW_ID, ORDINAL)` order with O(batch) RAM.
        let group_ram_budget = effective_memory_limit_bytes()
            .map(|limit| ((limit / 12) as usize).clamp(32 * 1024 * 1024, 256 * 1024 * 1024))
            .unwrap_or(256 * 1024 * 1024);
        let est_row_bytes = if self.multivector {
            usize::MAX
        } else {
            dimension
                .saturating_mul(vector_field_element_width(&arrow_field))
                .saturating_add(32)
                .max(16)
        };
        let mut owner_groups: Vec<std::ops::Range<usize>> = Vec::new();
        if self.multivector {
            for idx in 0..self.owner_rows.len() {
                owner_groups.push(idx..idx + 1);
            }
        } else {
            let mut g_start = 0usize;
            while g_start < self.owner_rows.len() {
                let mut g_end = g_start + 1;
                let mut g_bytes =
                    (self.owner_rows[g_start].1.len() as usize).saturating_mul(est_row_bytes);
                while g_end < self.owner_rows.len() {
                    let next_bytes =
                        (self.owner_rows[g_end].1.len() as usize).saturating_mul(est_row_bytes);
                    if g_bytes.saturating_add(next_bytes) > group_ram_budget {
                        break;
                    }
                    g_bytes = g_bytes.saturating_add(next_bytes);
                    g_end += 1;
                }
                owner_groups.push(g_start..g_end);
                g_start = g_end;
            }
        }

        const MAX_LOGICAL_TAKE_CHUNK_IDS: usize = 16_384;
        let dataset = Arc::new(dataset.clone());
        let assignment = self.clone();
        let ordered_reassigned = stream::iter(owner_groups)
            .then(move |group_range| {
                let dataset = Arc::clone(&dataset);
                let assignment = assignment.clone();
                async move {
                    // Multivector owners and oversized single owners (> group_ram_budget)
                    // stream directly in exact ascending `(OWNER, ROW_ID, ORDINAL)` order
                    // without buffering the whole partition in RAM:
                    // - `address_domain == true`: fragment-coalesced `fetch_selected_vectors_stream`
                    //   already emits strictly ascending `RowAddress` order.
                    // - `address_domain == false`: chunked `take_vectors_stream` emits strictly
                    //   ascending logical `ROW_ID` order with O(batch_bytes) peak RAM.
                    let single_owner_stream = assignment.multivector
                        || (group_range.len() == 1
                            && ((assignment.owner_rows[group_range.start].1.len() as usize)
                                .saturating_mul(est_row_bytes)
                                > group_ram_budget));
                    if single_owner_stream {
                        let (owner_part, ids_map) = &assignment.owner_rows[group_range.start];
                        let owner_u32 = *owner_part as u32;
                        let raw: BatchStream = if assignment.address_domain {
                            fetch_selected_vectors_stream(
                                &dataset,
                                &assignment.column,
                                ids_map,
                                rows_per_fetch,
                                prefetch,
                                true,
                            )
                            .await?
                        } else {
                            let ids_arc = Arc::new(ids_map.clone());
                            let total_ids = ids_arc.len() as usize;
                            let dataset_for_chunks = Arc::clone(&dataset);
                            let col_for_chunks = assignment.column.clone();
                            let chunk_starts: Vec<usize> =
                                (0..total_ids).step_by(MAX_LOGICAL_TAKE_CHUNK_IDS).collect();
                            stream::iter(chunk_starts)
                                .then(move |start| {
                                    let ids_arc = Arc::clone(&ids_arc);
                                    let dataset = Arc::clone(&dataset_for_chunks);
                                    let column = col_for_chunks.clone();
                                    async move {
                                        let chunk: Vec<u64> = ids_arc
                                            .iter()
                                            .skip(start)
                                            .take(MAX_LOGICAL_TAKE_CHUNK_IDS)
                                            .collect();
                                        if chunk.is_empty() {
                                            return Ok::<BatchStream, Error>(
                                                stream::empty().boxed(),
                                            );
                                        }
                                        let s = take_vectors_stream(
                                            &dataset,
                                            &column,
                                            &chunk,
                                            rows_per_fetch,
                                            prefetch,
                                            false,
                                        )
                                        .await?;
                                        Ok(s.boxed())
                                    }
                                })
                                .try_flatten()
                                .boxed()
                        };
                        let bounded = bound_raw_input(raw, &assignment.column, batch_bytes);
                        let bytes_since_trim = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                        let inline = constrained_bytes.is_some();
                        let flat_with_owner = bounded
                            .and_then(move |batch| {
                                let column = assignment.column.clone();
                                let bytes_since_trim = Arc::clone(&bytes_since_trim);
                                async move {
                                    super::super::run_cpu_bounded(inline, move || {
                                        let batch_mem = if trim_heap {
                                            batch.get_array_memory_size()
                                        } else {
                                            0
                                        };
                                        let batch = Flatten::new(&column).transform(&batch)?;
                                        let owners =
                                            UInt32Array::from_value(owner_u32, batch.num_rows());
                                        let out = batch.try_with_column(
                                            Field::new(OWNER, DataType::UInt32, false),
                                            Arc::new(owners),
                                        )?;
                                        if trim_heap
                                            && bytes_since_trim
                                                .fetch_add(
                                                    batch_mem,
                                                    std::sync::atomic::Ordering::Relaxed,
                                                )
                                                .saturating_add(batch_mem)
                                                >= CONSTRAINED_HEAP_TRIM_INTERVAL_BYTES
                                        {
                                            bytes_since_trim
                                                .store(0, std::sync::atomic::Ordering::Relaxed);
                                            lance_core::memory::trim_glibc_heap();
                                        }
                                        Ok::<_, Error>(out)
                                    })
                                    .await
                                }
                            })
                            .try_filter(|batch| futures::future::ready(batch.num_rows() > 0))
                            .map_ok(move |batch| {
                                let slices = batch.num_rows().div_ceil(sort_batch_size);
                                stream::iter(slice_evenly(batch, slices).map(Ok))
                            })
                            .try_flatten()
                            .boxed();
                        return Ok::<BatchStream, Error>(flat_with_owner);
                    }

                    // Multi-owner (or logical-ID single-owner) group: fetch via ONE
                    // sequential coalesced scan, then emit in exact `(OWNER, ROW_ID, ORDINAL)` order.
                    let mut group_ids = RoaringTreemap::new();
                    let mut id_to_owner: HashMap<u64, u32> = HashMap::new();
                    for (owner_part, ids_map) in &assignment.owner_rows[group_range] {
                        let owner_u32 = *owner_part as u32;
                        group_ids |= ids_map;
                        for id in ids_map.iter() {
                            id_to_owner.insert(id, owner_u32);
                        }
                    }
                    if group_ids.is_empty() {
                        return Ok::<BatchStream, Error>(stream::empty().boxed());
                    }
                    let raw = fetch_selected_vectors_stream(
                        &dataset,
                        &assignment.column,
                        &group_ids,
                        rows_per_fetch,
                        prefetch,
                        assignment.address_domain,
                    )
                    .await?;
                    let mut bounded = bound_raw_input(raw, &assignment.column, batch_bytes);
                    let mut collected: Vec<RecordBatch> = Vec::new();
                    let mut entries: Vec<(u32, u64, u32, u32)> =
                        Vec::with_capacity(group_ids.len() as usize);
                    while let Some(batch) = bounded.try_next().await? {
                        if batch.num_rows() == 0 {
                            continue;
                        }
                        let batch_idx = u32::try_from(collected.len()).map_err(|_| {
                            Error::internal("join owner-group batch count overflow")
                        })?;
                        let ids = row_ids(&batch)?;
                        for (row_idx, &id) in ids.values().iter().enumerate() {
                            if let Some(&owner_u32) = id_to_owner.get(&id) {
                                entries.push((owner_u32, id, batch_idx, row_idx as u32));
                            }
                        }
                        collected.push(batch);
                    }
                    drop(id_to_owner);
                    if entries.is_empty() {
                        return Ok::<BatchStream, Error>(stream::empty().boxed());
                    }
                    // Sort by `(owner, row_id, batch_idx, row_idx)` so split multivector
                    // rows retain exact ascending ORDINAL stability.
                    entries.sort_unstable();
                    let collected = Arc::new(collected);
                    let entries = Arc::new(entries);
                    let total_entries = entries.len();
                    let chunk_ranges: Vec<std::ops::Range<usize>> = (0..total_entries)
                        .step_by(sort_batch_size)
                        .map(|start| start..(start + sort_batch_size).min(total_entries))
                        .collect();
                    let column = assignment.column.clone();
                    let interleave_concurrency = if trim_heap || constrained_bytes.is_some() {
                        1
                    } else {
                        lance_core::utils::tokio::get_num_compute_intensive_cpus().min(8)
                    };
                    let inline = constrained_bytes.is_some();
                    let group_stream = stream::iter(chunk_ranges)
                        .map(move |range| {
                            let collected = Arc::clone(&collected);
                            let entries = Arc::clone(&entries);
                            let column = column.clone();
                            let is_last = range.end == total_entries;
                            async move {
                                let out = super::super::run_cpu_bounded(inline, move || {
                                    let slice = &entries[range];
                                    let indices: Vec<(usize, usize)> = slice
                                        .iter()
                                        .map(|&(_, _, b, r)| (b as usize, r as usize))
                                        .collect();
                                    let schema = collected[0].schema();
                                    let mut cols = Vec::with_capacity(schema.fields().len());
                                    for c_idx in 0..schema.fields().len() {
                                        let arrs: Vec<&dyn arrow_array::Array> = collected
                                            .iter()
                                            .map(|b| b.column(c_idx).as_ref())
                                            .collect();
                                        cols.push(arrow_select::interleave::interleave(
                                            &arrs, &indices,
                                        )?);
                                    }
                                    let interleaved = RecordBatch::try_new(schema, cols)?;
                                    let flat = Flatten::new(&column).transform(&interleaved)?;
                                    let ids = row_ids(&flat)?;
                                    let mut flat_owners = Vec::with_capacity(flat.num_rows());
                                    let mut cursor = 0usize;
                                    for &id in ids.values() {
                                        while cursor < slice.len() && slice[cursor].1 != id {
                                            cursor += 1;
                                        }
                                        let owner =
                                            slice.get(cursor).map(|e| e.0).ok_or_else(|| {
                                                Error::internal(format!(
                                                    "join interleave missing owner for row_id {id}"
                                                ))
                                            })?;
                                        flat_owners.push(owner);
                                    }
                                    let with_owner = flat.try_with_column(
                                        Field::new(OWNER, DataType::UInt32, false),
                                        Arc::new(UInt32Array::from(flat_owners)),
                                    )?;
                                    Ok::<_, Error>(with_owner)
                                })
                                .await?;
                                if is_last && trim_heap {
                                    lance_core::memory::trim_glibc_heap();
                                }
                                Ok::<_, Error>(out)
                            }
                        })
                        .buffered(interleave_concurrency)
                        .try_filter(|batch| futures::future::ready(batch.num_rows() > 0))
                        .map_ok(move |batch| {
                            let slices = batch.num_rows().div_ceil(sort_batch_size);
                            stream::iter(slice_evenly(batch, slices).map(Ok))
                        })
                        .try_flatten()
                        .boxed();
                    Ok::<BatchStream, Error>(group_stream)
                }
            })
            .try_flatten()
            .boxed();

        let reassigned = self.route_ordered_stream(ordered_reassigned, distances, old_to_new);
        Ok(new_stream.chain(reassigned).boxed())
    }

    fn prepare_new_stream(self: &Arc<Self>, new: BatchStream) -> Result<PreparedJoinNewStream> {
        let centroids = self
            .reference
            .centroids_array()
            .ok_or_else(|| Error::internal("join reference has no centroids"))?;
        let reference_transformer = self.transformer.clone();
        let vector_bytes = (centroids.value_length() as usize)
            .checked_mul(centroids.value_type().primitive_width().ok_or_else(|| {
                Error::invalid_input(format!(
                    "unsupported join vector type {}",
                    centroids.value_type()
                ))
            })?)
            .and_then(|bytes| bytes.checked_add(20))
            .ok_or_else(|| Error::invalid_input("join sort row width overflow"))?;
        let sort_batch_size =
            JOIN_VECTORS_PER_BATCH.min((RAW_VECTOR_FETCH_BYTES / vector_bytes).max(1));
        let kept_ids = UInt32Array::from(self.kept.iter().map(|id| *id as u32).collect::<Vec<_>>());
        let final_centroids = arrow::compute::take(centroids, &kept_ids, None)?
            .as_fixed_size_list()
            .clone();
        let distances = Arc::new(final_centroids);
        let mut old_to_new = vec![None; self.reference.num_partitions()];
        for (new, old) in self.kept.iter().enumerate() {
            old_to_new[*old] = Some(new as u32);
        }
        let old_to_new = Arc::new(old_to_new);

        let assignment = self.clone();
        let transformer = reference_transformer;
        let final_distances = distances.clone();
        let mapping = old_to_new.clone();
        let inline = super::super::bounded_vector_scan_batch_bytes().is_some();
        let new = new
            .then(move |batch| {
                let assignment = assignment.clone();
                let transformer = transformer.clone();
                let distances = final_distances.clone();
                let mapping = mapping.clone();
                async move {
                    let batch = batch?;
                    super::super::run_cpu_bounded(inline, move || {
                        // Keep the reference transform's batch shape: changing it can
                        // select a different numeric kernel for borderline vectors.
                        let assigned = assignment.prepare(&batch, &transformer)?;
                        let keep = BooleanArray::from_iter(
                            row_ids(&assigned)?
                                .values()
                                .iter()
                                .map(|id| Some(!assignment.reassign_ids.contains(*id))),
                        );
                        let assigned = arrow::compute::filter_record_batch(&assigned, &keep)?;
                        let parts = assigned
                            .column_by_name(PART_ID_COLUMN)
                            .ok_or_else(|| Error::internal("new join input has no partition ids"))?
                            .as_primitive::<datatypes::UInt32Type>();
                        let final_parts = parts
                            .values()
                            .iter()
                            .map(|part| {
                                mapping
                                    .get(*part as usize)
                                    .copied()
                                    .flatten()
                                    .ok_or_else(|| {
                                        Error::internal(format!(
                                            "unselected row assigned to removed partition {part}"
                                        ))
                                    })
                            })
                            .collect::<Result<Vec<_>>>()?;
                        assignment.finish(assigned, final_parts, &distances)
                    })
                    .await
                }
            })
            .try_filter(|batch| futures::future::ready(batch.num_rows() > 0))
            .boxed();
        Ok((sort_batch_size, distances, old_to_new, new))
    }

    fn route_ordered_stream(
        self: &Arc<Self>,
        sorted: BatchStream,
        distances: Arc<FixedSizeListArray>,
        old_to_new: Arc<Vec<Option<u32>>>,
    ) -> BatchStream {
        let assignment = self.clone();
        let reference_transformer = self.transformer.clone();
        let room = self.room.clone();
        let inline = super::super::bounded_vector_scan_batch_bytes().is_some();
        stream::try_unfold((sorted, room), move |(mut batches, room)| {
            let assignment = assignment.clone();
            let transformer = reference_transformer.clone();
            let distances = distances.clone();
            let mapping = old_to_new.clone();
            async move {
                let Some(batch) = batches.try_next().await? else {
                    return Ok(None);
                };
                let (batch, room) = super::super::run_cpu_bounded(inline, move || {
                    let batch = assignment.prepare(&batch, &transformer)?;
                    let mut room = room;
                    let parts = {
                        let raw_vectors = batch
                            .column_by_name(RAW_VECTOR)
                            .ok_or_else(|| Error::internal("join routing has no raw vectors"))?
                            .as_fixed_size_list();
                        match raw_vectors.value_type() {
                            DataType::Float16 => assignment.route::<Float16Type>(
                                &batch,
                                raw_vectors,
                                &mut room,
                                &mapping,
                            )?,
                            DataType::Float32 => assignment.route::<Float32Type>(
                                &batch,
                                raw_vectors,
                                &mut room,
                                &mapping,
                            )?,
                            DataType::Float64 => assignment.route::<Float64Type>(
                                &batch,
                                raw_vectors,
                                &mut room,
                                &mapping,
                            )?,
                            DataType::Int8 => {
                                let widened = raw_vectors.convert_to_floating_point()?;
                                assignment
                                    .route::<Float32Type>(&batch, &widened, &mut room, &mapping)?
                            }
                            DataType::UInt8 => assignment.route::<UInt8Type>(
                                &batch,
                                raw_vectors,
                                &mut room,
                                &mapping,
                            )?,
                            dt => {
                                return Err(Error::invalid_input(format!(
                                    "unsupported join vector type {dt}"
                                )));
                            }
                        }
                    };
                    Ok((assignment.finish(batch, parts, &distances)?, room))
                })
                .await?;
                Ok(Some((batch, (batches, room))))
            }
        })
        .boxed()
    }

    /// Assign unaffected new rows first, then whole reassigned rows in stable
    /// owner/id/occurrence order. Only the latter pass needs external sorting.
    pub(in crate::index::vector::builder) async fn assign(
        self: &Arc<Self>,
        new: BatchStream,
        selected: BatchStream,
    ) -> Result<BatchStream> {
        let (sort_batch_size, distances, old_to_new, new) = self.prepare_new_stream(new)?;

        let assignment = self.clone();
        let inline = super::super::bounded_vector_scan_batch_bytes().is_some();
        let selected: BatchStream =
            stream::try_unfold((selected, 0u64), move |(mut input, ordinal)| {
                let assignment = assignment.clone();
                async move {
                    let Some(batch) = input.try_next().await? else {
                        return Ok(None);
                    };
                    let (batch, next) = super::super::run_cpu_bounded(inline, move || {
                        let keep = BooleanArray::from_iter(
                            row_ids(&batch)?
                                .values()
                                .iter()
                                .map(|id| Some(assignment.reassign_ids.contains(*id))),
                        );
                        let batch = arrow::compute::filter_record_batch(&batch, &keep)?;
                        let batch = Flatten::new(&assignment.column).transform(&batch)?;
                        let mut previous = None;
                        let owners = row_ids(&batch)?
                            .values()
                            .iter()
                            .map(|id| {
                                if let Some((previous_id, owner)) = previous
                                    && previous_id == *id
                                {
                                    return Ok(owner);
                                }
                                let owner = assignment.owner(*id)?;
                                previous = Some((*id, owner));
                                Ok(owner)
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let next =
                            ordinal
                                .checked_add(batch.num_rows() as u64)
                                .ok_or_else(|| {
                                    Error::invalid_input("join occurrence ordinal overflow")
                                })?;
                        let batch = batch
                            .try_with_column(
                                Field::new(OWNER, DataType::UInt32, false),
                                Arc::new(UInt32Array::from(owners)),
                            )?
                            .try_with_column(
                                Field::new(ORDINAL, DataType::UInt64, false),
                                Arc::new(UInt64Array::from_iter_values(ordinal..next)),
                            )?;
                        Ok::<_, Error>((batch, next))
                    })
                    .await?;
                    Ok::<_, Error>(Some((batch, (input, next))))
                }
            })
            .try_filter(|batch| futures::future::ready(batch.num_rows() > 0))
            .map_ok(move |batch| {
                let slices = batch.num_rows().div_ceil(sort_batch_size);
                stream::iter(slice_evenly(batch, slices).map(Ok))
            })
            .try_flatten()
            .and_then(move |batch| async move {
                // A small slice can retain an entire oversized multivector row.
                // The sorter accounts for backing allocations, so detach each
                // bounded slice before it enters the sorter's memory pool.
                super::super::run_cpu_bounded(inline, move || {
                    deep_copy_batch_sliced(&batch).map_err(Error::from)
                })
                .await
            })
            .boxed();

        // Peek only the reassigned stream to discover its flat-vector schema.
        let mut selected = selected;
        let Some(first) = selected.try_next().await? else {
            return Ok(new);
        };
        let schema = first.schema();
        let ordering = [OWNER, ROW_ID, ORDINAL]
            .into_iter()
            .map(|name| Ok(PhysicalSortExpr::new_default(col(name, &schema)?)))
            .collect::<Result<Vec<_>>>()?;
        let selected = stream::iter([Ok(first)])
            .chain(selected)
            .map_err(datafusion::common::DataFusionError::from);
        let plan = Arc::new(SortExec::new(
            LexOrdering::new(ordering)
                .ok_or_else(|| Error::internal("join sort has no ordering"))?,
            Arc::new(OneShotExec::new(Box::pin(DataFusionStream::new(
                schema, selected,
            )))),
        ));
        let sorted = execute_plan(
            plan,
            LanceExecutionOptions {
                use_spilling: true,
                mem_pool_size: Some(SORT_MEMORY_BYTES),
                target_partition: Some(1),
                batch_size: Some(sort_batch_size),
                skip_logging: true,
                ..Default::default()
            },
        )?;
        let sorted = sorted.map_err(Error::from).boxed();
        let reassigned = self.route_ordered_stream(sorted, distances, old_to_new);
        Ok(new.chain(reassigned).boxed())
    }

    fn owner(&self, id: u64) -> Result<u32> {
        let position = owner_position(&self.reassign_ids, &self.owner_offsets, id)?;
        self.owners.get(position).copied().ok_or_else(|| {
            Error::internal(format!(
                "join owner position {position} is missing for row {id}"
            ))
        })
    }

    fn prepare(&self, batch: &RecordBatch, transformer: &IvfTransformer) -> Result<RecordBatch> {
        let flat = Flatten::new(&self.column).transform(batch)?;
        let vectors = flat
            .column_by_name(&self.column)
            .ok_or_else(|| {
                Error::invalid_input(format!("join input has no vector column {}", self.column))
            })?
            .clone();
        let flat = flat.try_with_column(
            Field::new(RAW_VECTOR, vectors.data_type().clone(), true),
            vectors,
        )?;
        let assigned = transformer.transform(&flat)?;
        let parts = assigned
            .column_by_name(PART_ID_COLUMN)
            .ok_or_else(|| Error::internal("join preparation has no partition ids"))?
            .as_primitive::<datatypes::UInt32Type>();
        if parts.null_count() == 0 {
            return Ok(assigned);
        }
        // Finite coordinates can still overflow every centroid distance. Match
        // the ordinary shuffler, which omits these unassigned vectors.
        let keep = BooleanArray::from_iter(parts.iter().map(|part| Some(part.is_some())));
        Ok(arrow::compute::filter_record_batch(&assigned, &keep)?)
    }

    fn finish(
        &self,
        batch: RecordBatch,
        parts: Vec<u32>,
        centroids: &FixedSizeListArray,
    ) -> Result<RecordBatch> {
        let batch = batch
            .drop_column(PART_ID_COLUMN)?
            .try_with_column(PART_ID_FIELD.clone(), Arc::new(UInt32Array::from(parts)))?;
        let metric = if self.distance_type == DistanceType::Cosine {
            DistanceType::L2
        } else {
            self.distance_type
        };
        let vectors = batch
            .column_by_name(&self.column)
            .ok_or_else(|| Error::internal("join loss has no vectors"))?
            .as_fixed_size_list();
        let parts = batch
            .column_by_name(PART_ID_COLUMN)
            .ok_or_else(|| Error::internal("join loss has no partition ids"))?
            .as_primitive::<datatypes::UInt32Type>();
        let mut loss = 0.0f64;
        for (row, part) in parts.values().iter().enumerate() {
            if *part as usize >= centroids.len() {
                return Err(Error::internal(format!(
                    "join partition {part} exceeds {} final centroids",
                    centroids.len()
                )));
            }
            loss += metric
                .batch(&vectors.value(row), &centroids.slice(*part as usize, 1))?
                .value(0) as f64;
        }
        let measured = batch.add_metadata(LOSS_METADATA_KEY.to_owned(), loss.to_string())?;
        let raw = measured
            .column_by_name(RAW_VECTOR)
            .ok_or_else(|| Error::internal("join lost raw vector values"))?
            .clone();
        let measured = measured
            .replace_column_by_name(&self.column, raw)?
            .drop_column(CENTROID_DIST_COLUMN)?;
        let schema = measured.schema();
        let columns = [ROW_ID, self.column.as_str(), PART_ID_COLUMN]
            .into_iter()
            .map(|name| schema.index_of(name).map_err(Error::from))
            .collect::<Result<Vec<_>>>()?;
        Ok(measured.project(&columns)?)
    }

    fn route<T: ArrowPrimitiveType>(
        &self,
        batch: &RecordBatch,
        vectors: &FixedSizeListArray,
        room: &mut [usize],
        mapping: &[Option<u32>],
    ) -> Result<Vec<u32>>
    where
        T::Native: Dot + L2 + Normalize,
    {
        let owners = batch
            .column_by_name(OWNER)
            .ok_or_else(|| Error::internal("join routing has no owners"))?
            .as_primitive::<datatypes::UInt32Type>();
        let mut parts = Vec::with_capacity(batch.num_rows());
        let mut window = None;
        let mut previous_owner = None;
        let mut overflowed = 0usize;
        for (i, owner) in owners.values().iter().enumerate() {
            let vector = vectors.value(i);
            if self.multivector || previous_owner != Some(*owner) {
                window = Some(if self.multivector {
                    window_for_vector(self.distance_type, &self.reference, &vector, &self.removed)?
                } else {
                    let centroid = self.reference.centroid(*owner as usize).ok_or_else(|| {
                        Error::internal(format!("missing join owner centroid {owner}"))
                    })?;
                    select_reassign_candidates_impl(
                        self.distance_type,
                        &self.reference,
                        *owner as usize,
                        &centroid,
                        &self.removed,
                    )?
                });
                previous_owner = Some(*owner);
            }
            let (ids, centroids) = window
                .as_ref()
                .ok_or_else(|| Error::internal("join candidate window is missing"))?;
            let (target, had_room) = choose_join_destination(
                self.distance_type,
                vector.as_primitive::<T>(),
                ids,
                centroids,
                &self.reference,
                &self.removed,
                room,
            )?;
            if had_room {
                room[target as usize] -= 1;
            } else {
                overflowed += 1;
            }
            parts.push(
                mapping
                    .get(target as usize)
                    .copied()
                    .flatten()
                    .ok_or_else(|| {
                        Error::internal(format!("join chose removed partition {target}"))
                    })?,
            );
        }
        if overflowed > 0 {
            log::warn!(
                "{overflowed} joined vectors found no partition below the split threshold and went to the nearest full one"
            );
        }
        Ok(parts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::types::UInt32Type;
    use arrow_array::{Float32Array, ListArray, RecordBatchIterator};
    use arrow_buffer::OffsetBuffer;
    use lance_index::vector::flat::index::{FlatIndex, FlatQuantizer};
    use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
    use lance_io::storage::StorageParams;
    use uuid::Uuid;

    #[derive(Clone, Copy)]
    enum SurvivorRows {
        Disjoint,
        InputOverlap,
        SourceOverlap,
        Multivector,
        RepeatedInput,
        UnknownCoverage,
        RepeatedOldRows,
        CoveredRepeatedOldRows,
    }

    #[rstest::rstest]
    #[case::disjoint(SurvivorRows::Disjoint, false, [31, 31])]
    #[case::input_overlap(SurvivorRows::InputOverlap, true, [32, 31])]
    #[case::source_overlap(SurvivorRows::SourceOverlap, true, [31, 31])]
    #[case::multivector(SurvivorRows::Multivector, true, [31, 31])]
    #[case::repeated_input(SurvivorRows::RepeatedInput, false, [31, 31])]
    #[case::unknown_coverage(SurvivorRows::UnknownCoverage, true, [31, 31])]
    #[case::repeated_old_rows(SurvivorRows::RepeatedOldRows, true, [31, 31])]
    #[case::covered_repeated_old_rows(SurvivorRows::CoveredRepeatedOldRows, true, [31, 31])]
    #[tokio::test]
    async fn survivor_reads_follow_row_overlap(
        #[case] case: SurvivorRows,
        #[case] reads_survivors: bool,
        #[case] expected_room: [usize; 2],
        #[values(false, true)] stable_ids: bool,
    ) -> Result<()> {
        let vectors = |values: Vec<f32>| -> ArrayRef {
            Arc::new(
                FixedSizeListArray::try_new_from_values(Float32Array::from(values), 1).unwrap(),
            )
        };
        let values = if matches!(case, SurvivorRows::Multivector) {
            let items = vectors(vec![0., 10., 10., 10., 20., 0.]);
            Arc::new(ListArray::new(
                Arc::new(Field::new("item", items.data_type().clone(), true)),
                OffsetBuffer::new(vec![0, 3, 4, 5, 6].into()),
                items,
                None,
            )) as ArrayRef
        } else {
            vectors(vec![0., 10., 20., 0.])
        };
        let batch = RecordBatch::try_from_iter([("vec", values)])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(crate::dataset::WriteParams {
                max_rows_per_file: 3,
                enable_stable_row_ids: stable_ids,
                // Avoid caching the entire tiny index file when it is opened,
                // so survivor partition reads remain visible to the counter.
                store_params: Some(StorageParams {
                    block_size: Some(64),
                    ..Default::default()
                }),
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.get_fragments().len(), 2);
        // Every segment here is built from these rows, so they carry the
        // identity a build of this dataset stores; the join matches the input
        // against the sources on that identifier alone.
        let rows =
            crate::index::vector::builder::pipeline::tests::scan_build_identities(&dataset).await?;
        let reference = IvfModel::new(
            vectors(vec![0., 10., 20.]).as_fixed_size_list().clone(),
            None,
        );
        let mut source_batches = vec![vec![rows.slice(0, 3)]];
        if matches!(
            case,
            SurvivorRows::SourceOverlap
                | SurvivorRows::RepeatedOldRows
                | SurvivorRows::CoveredRepeatedOldRows
        ) {
            let duplicate = rows
                .slice(0, 1)
                .replace_column_by_name("vec", vectors(vec![10.]))?;
            if matches!(case, SurvivorRows::SourceOverlap) {
                source_batches.push(vec![duplicate]);
            } else {
                source_batches[0].push(duplicate);
            }
        }
        #[derive(Debug)]
        struct CountingPartitionIndex {
            inner: Arc<dyn VectorIndex>,
            survivor_reads: Arc<std::sync::atomic::AtomicUsize>,
        }

        impl lance_core::cache::DeepSizeOf for CountingPartitionIndex {
            fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
                0
            }
        }

        #[async_trait::async_trait]
        impl lance_index::Index for CountingPartitionIndex {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }

            fn as_index(self: Arc<Self>) -> Arc<dyn lance_index::Index> {
                self
            }

            fn statistics(&self) -> Result<serde_json::Value> {
                self.inner.statistics()
            }

            async fn prewarm(&self) -> Result<()> {
                self.inner.prewarm().await
            }

            fn index_type(&self) -> lance_index::IndexType {
                self.inner.index_type()
            }

            async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
                self.inner.calculate_included_frags().await
            }
        }

        #[async_trait::async_trait]
        impl VectorIndex for CountingPartitionIndex {
            async fn search(
                &self,
                query: &lance_index::vector::Query,
                pre_filter: Arc<dyn lance_index::prefilter::PreFilter>,
                metrics: &dyn lance_index::metrics::MetricsCollector,
            ) -> Result<RecordBatch> {
                self.inner.search(query, pre_filter, metrics).await
            }

            fn find_partitions(
                &self,
                query: &lance_index::vector::Query,
            ) -> Result<(UInt32Array, Float32Array)> {
                self.inner.find_partitions(query)
            }

            fn total_partitions(&self) -> usize {
                self.inner.total_partitions()
            }

            async fn search_in_partition(
                &self,
                partition_id: usize,
                query: &lance_index::vector::Query,
                pre_filter: Arc<dyn lance_index::prefilter::PreFilter>,
                metrics: &dyn lance_index::metrics::MetricsCollector,
            ) -> Result<RecordBatch> {
                self.inner
                    .search_in_partition(partition_id, query, pre_filter, metrics)
                    .await
            }

            fn is_loadable(&self) -> bool {
                self.inner.is_loadable()
            }

            fn use_residual(&self) -> bool {
                self.inner.use_residual()
            }

            async fn load(
                &self,
                reader: Arc<dyn lance_io::traits::Reader>,
                offset: usize,
                length: usize,
            ) -> Result<Box<dyn VectorIndex>> {
                self.inner.load(reader, offset, length).await
            }

            async fn partition_reader(
                &self,
                partition_id: usize,
                with_vector: bool,
                metrics: &dyn lance_index::metrics::MetricsCollector,
            ) -> Result<datafusion::execution::SendableRecordBatchStream> {
                if partition_id != 0 {
                    self.survivor_reads
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
                self.inner
                    .partition_reader(partition_id, with_vector, metrics)
                    .await
            }

            fn supports_row_id_only_partition_reader(&self) -> bool {
                self.inner.supports_row_id_only_partition_reader()
            }

            async fn to_batch_stream(
                &self,
                with_vector: bool,
            ) -> Result<datafusion::execution::SendableRecordBatchStream> {
                self.inner.to_batch_stream(with_vector).await
            }

            fn num_rows(&self) -> u64 {
                self.inner.num_rows()
            }

            fn row_ids(&self) -> Box<dyn Iterator<Item = &'_ u64> + '_> {
                self.inner.row_ids()
            }

            async fn remap(
                &mut self,
                mapping: &lance_core::utils::row_addr_remap::RowAddrRemap,
            ) -> Result<()> {
                let _ = mapping;
                unimplemented!()
            }

            fn ivf_model(&self) -> &lance_index::vector::ivf::storage::IvfModel {
                self.inner.ivf_model()
            }

            fn quantizer(&self) -> lance_index::vector::quantizer::Quantizer {
                self.inner.quantizer()
            }

            fn partition_size(&self, part_id: usize) -> usize {
                self.inner.partition_size(part_id)
            }

            fn sub_index_type(
                &self,
            ) -> (
                lance_index::vector::v3::subindex::SubIndexType,
                lance_index::vector::quantizer::QuantizationType,
            ) {
                self.inner.sub_index_type()
            }

            fn metric_type(&self) -> DistanceType {
                self.inner.metric_type()
            }
        }

        let survivor_reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut sources = Vec::new();
        for batches in source_batches {
            let id = Uuid::new_v4();
            let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
                dataset.clone(),
                "vec".into(),
                dataset.indices_dir().join(id.to_string()),
                DistanceType::L2,
                create_owned_ivf_shuffler(3, dataset_format_version(&dataset), None)?,
                None,
                None,
                (),
                None,
            )?;
            builder
                .with_ivf(reference.clone())
                .with_quantizer(FlatQuantizer::new(1, DistanceType::L2))
                .shuffle_data_input(Some(RecordBatchStreamAdapter::new(
                    rows.schema(),
                    stream::iter(batches.into_iter().map(Ok)),
                )))
                .build()
                .await?;
            let inner: Arc<dyn VectorIndex> = Arc::new(
                IVFIndex::<FlatIndex, FlatQuantizer>::try_new(
                    dataset.table_state.storage.clone(),
                    dataset.indices_dir(),
                    id,
                    None,
                    dataset.table_state.metadata_cache.as_ref(),
                    dataset.index_cache.for_index(&id, None),
                    HashMap::new(),
                    Default::default(),
                )
                .await?,
            );
            inner.prewarm_partitions(&[0]).await?;
            let index: Arc<dyn VectorIndex> = Arc::new(CountingPartitionIndex {
                inner,
                survivor_reads: survivor_reads.clone(),
            });
            let source = if matches!(
                case,
                SurvivorRows::UnknownCoverage | SurvivorRows::RepeatedOldRows
            ) {
                ExistingIndex::unfiltered(index, true)
            } else if matches!(case, SurvivorRows::CoveredRepeatedOldRows) {
                ExistingIndex::with_coverage(
                    index,
                    dataset.clone(),
                    [0].into(),
                    RoaringBitmap::new(),
                    true,
                )
            } else {
                ExistingIndex::from_dataset(
                    index,
                    dataset.clone(),
                    [0].into(),
                    RoaringBitmap::new(),
                    true,
                )
            };
            source.old_data_filter().await?;
            sources.push(source);
        }
        let mut input_batches = match case {
            SurvivorRows::InputOverlap => vec![
                rows.slice(1, 1)
                    .replace_column_by_name("vec", vectors(vec![0.]))?,
            ],
            SurvivorRows::SourceOverlap => Vec::new(),
            _ => vec![rows.slice(3, 1)],
        };
        if matches!(case, SurvivorRows::RepeatedInput) {
            input_batches.push(
                rows.slice(3, 1)
                    .replace_column_by_name("vec", vectors(vec![10.]))?,
            );
        }
        let transformer = Arc::new(IvfTransformer::new_partition_transformer(
            reference.centroids_array().unwrap().clone(),
            DistanceType::L2,
            "vec",
        ));
        let mut sizes: Vec<usize> = (0..3)
            .map(|partition| {
                sources
                    .iter()
                    .map(|source| source.index.partition_size(partition))
                    .sum()
            })
            .collect();
        for batch in &input_batches {
            let assigned = transformer.transform(batch)?;
            for partition in assigned[PART_ID_COLUMN]
                .as_primitive::<UInt32Type>()
                .values()
            {
                sizes[*partition as usize] += 1;
            }
        }
        let input = RawVectorSource::Replay(
            RecordingInput::new(stream::iter(input_batches.into_iter().map(Ok)).boxed())
                .finish(dataset.session().spill_store())
                .await?,
        );
        survivor_reads.store(0, std::sync::atomic::Ordering::SeqCst);
        let (model, update) = update(
            &dataset,
            "vec",
            DistanceType::L2,
            transformer,
            &reference,
            &sources,
            &input,
            None,
            vec![0],
            sizes,
            8,
            true,
            false,
            None,
        )
        .await?;
        let reads = survivor_reads.load(std::sync::atomic::Ordering::SeqCst);
        let assignment = update.join_assignment().unwrap();
        assert_eq!(model.num_partitions(), 2);
        assert_eq!(&assignment.room[1..], &expected_room);
        assert_eq!(
            reads > 0,
            reads_survivors,
            "survivor read operations: {reads}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn assignment_orders_owners_and_compacts_retained_buffers() -> Result<()> {
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from((0..129).map(|id| id as f32).collect::<Vec<_>>()),
            1,
        )?;
        let batch =
            RecordBatch::try_from_iter([("vec", Arc::new(centroids.slice(0, 1)) as ArrayRef)])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await?;
        let reference = IvfModel::new(centroids.clone(), None);
        let transformer = Arc::new(IvfTransformer::new_partition_transformer(
            centroids,
            DistanceType::L2,
            "vec",
        ));
        let ids: Vec<_> = (0..128u64)
            .map(|id| ((id / 8 + 1) << 32) + ((id % 8 / 4) << 16) + (id % 4) * 3)
            .collect();
        // A tiny logical array can retain a larger allocation than the entire
        // sort budget. Do not initialize a huge fixture just to reproduce it.
        let mut values = Vec::with_capacity(SORT_MEMORY_BYTES as usize / 4 + 1);
        let mut input_ids = Vec::new();
        for owner in (0..128).rev() {
            values.push(owner as f32);
            input_ids.push(ids[owner]);
        }
        values.push(5.);
        input_ids.push(ids[100]);
        for _ in 0..JOIN_VECTORS_PER_BATCH + 1 {
            values.push(127.);
            input_ids.push(ids[127]);
        }
        let expected_values = values.clone();
        let vectors = FixedSizeListArray::try_new_from_values(Float32Array::from(values), 1)?;
        let raw = RecordBatch::try_from_iter([
            (
                ROW_ID,
                Arc::new(UInt64Array::from(input_ids.clone())) as ArrayRef,
            ),
            ("vec", Arc::new(vectors) as ArrayRef),
        ])?;
        assert!(raw.get_array_memory_size() > SORT_MEMORY_BYTES as usize);
        let source = RawVectorSource::Replay(
            RecordingInput::new(stream::iter([Ok(raw.clone())]).boxed())
                .finish(dataset.session().spill_store())
                .await?,
        );
        let (model, update) = update(
            &dataset,
            "vec",
            DistanceType::L2,
            transformer,
            &reference,
            &[],
            &source,
            None,
            (0..128).collect(),
            vec![0; 129],
            4096,
            true,
            false,
            None,
        )
        .await?;
        assert_eq!(model.num_partitions(), 1);
        let assignment = update.join_assignment().unwrap();
        for (owner, id) in ids.iter().enumerate() {
            assert_eq!(
                assignment.owner(*id)?,
                if owner == 100 { 5 } else { owner as u32 }
            );
        }
        let mut expected: Vec<_> = input_ids
            .into_iter()
            .zip(expected_values)
            .enumerate()
            .map(|(ordinal, (id, value))| (assignment.owner(id).unwrap(), id, ordinal, value))
            .collect();
        expected.sort_by_key(|&(owner, id, ordinal, _)| (owner, id, ordinal));
        for _ in 0..2 {
            let batches = assignment
                .assign(
                    stream::empty().boxed(),
                    stream::iter([Ok(raw.clone())]).boxed(),
                )
                .await?
                .try_collect::<Vec<_>>()
                .await?;
            let mut actual = Vec::new();
            for batch in batches {
                assert!(batch.num_rows() <= JOIN_VECTORS_PER_BATCH);
                assert!(batch.get_array_memory_size() < RAW_VECTOR_FETCH_BYTES);
                assert_eq!(batch.num_columns(), 3);
                assert!(
                    batch[PART_ID_COLUMN]
                        .as_primitive::<datatypes::UInt32Type>()
                        .values()
                        .iter()
                        .all(|part| *part == 0)
                );
                actual.extend(
                    batch[ROW_ID]
                        .as_primitive::<UInt64Type>()
                        .values()
                        .iter()
                        .copied()
                        .zip(
                            batch["vec"]
                                .as_fixed_size_list()
                                .values()
                                .as_primitive::<Float32Type>()
                                .values()
                                .iter()
                                .copied(),
                        ),
                );
            }
            assert_eq!(
                actual,
                expected
                    .iter()
                    .map(|&(_, id, _, value)| (id, value))
                    .collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    #[rstest::rstest]
    #[case::serial(1)]
    #[case::concurrent(3)]
    #[tokio::test]
    async fn subtract_kept_partition_occurrences_respects_concurrency_and_order(
        #[case] concurrency: usize,
    ) -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let in_flight = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let s0 = Arc::new(super::super::tests::MockPartitionIndex::new(
            vec![
                vec![vec![1, 2], vec![1]],
                vec![vec![2, 3]],
                vec![vec![4, 5]],
                vec![vec![1, 1, 6]],
            ],
            HashMap::new(),
            std::time::Duration::from_millis(20),
            in_flight.clone(),
            peak.clone(),
        ));
        let s1 = Arc::new(super::super::tests::MockPartitionIndex::new(
            vec![vec![vec![2, 2]], vec![vec![3]], vec![vec![1, 4]]],
            HashMap::new(),
            std::time::Duration::from_millis(20),
            in_flight,
            peak.clone(),
        ));
        let sources = [
            ExistingIndex::unfiltered(s0, true),
            ExistingIndex::unfiltered(s1, true),
        ];
        let reassign_ids: RoaringTreemap = [1u64, 2, 3].into_iter().collect();
        let filters = [None, None];
        let active_sources = [0, 1];
        let kept = [0, 1, 2, 3];
        let mut retained = vec![10, 10, 10, 10];
        subtract_kept_partition_occurrences(
            &sources,
            &filters,
            &active_sources,
            &kept,
            &reassign_ids,
            concurrency,
            &mut retained,
        )
        .await?;
        let peak = peak.load(Ordering::SeqCst);
        if concurrency == 1 {
            assert_eq!(peak, 1);
        } else {
            assert!(
                peak > 1 && peak <= concurrency,
                "unexpected peak_in_flight={peak}"
            );
        }
        // Partition 0: s0 has 3 (1,2,1), s1 has 2 (2,2) => 10 - 5 = 5
        // Partition 1: s0 has 2 (2,3), s1 has 1 (3) => 10 - 3 = 7
        // Partition 2: s0 has 0, s1 has 1 (1) => 10 - 1 = 9
        // Partition 3: s0 has 2 (1,1) => 10 - 2 = 8
        assert_eq!(retained, vec![5, 7, 9, 8]);
        Ok(())
    }

    #[tokio::test]
    async fn subtract_kept_partition_occurrences_preserves_partition_task_error_order() -> Result<()>
    {
        use std::sync::atomic::AtomicUsize;
        let index = Arc::new(super::super::tests::MockPartitionIndex::new(
            vec![vec![vec![1, 1]], vec![vec![1]], vec![vec![1]]],
            HashMap::from([(2, "err-part-2".to_string())]),
            std::time::Duration::from_millis(20),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        ));
        let sources = [ExistingIndex::unfiltered(index, true)];
        let reassign_ids: RoaringTreemap = [1u64].into_iter().collect();
        let filters = [None];
        let active_sources = [0];
        let kept = [0, 1, 2];
        // Partition 0 underflows (1 < 2), which must be reported before partition 2's error.
        let mut retained = vec![1, 5, 5];
        let err = subtract_kept_partition_occurrences(
            &sources,
            &filters,
            &active_sources,
            &kept,
            &reassign_ids,
            3,
            &mut retained,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("join partition 0 cannot remove 2 entries"),
            "got: {err}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_join_planning_retains_admission_guard_on_cancellation() -> Result<()> {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
            false,
        )]));
        let fsl = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0f32, 0.0, 1.0, 1.0]),
            2,
        )?;
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)])?;
        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            dir.as_str(),
            None,
        )
        .await?;
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0f32, 0.0, 1.0, 1.0]),
            2,
        )?;
        let transformer = Arc::new(IvfTransformer::new_partition_transformer_with_l2(
            centroids,
            DistanceType::L2,
            "vec",
            F32L2Kernel::Standard,
        ));
        let input =
            RawVectorSource::dataset(Arc::new(ds), "vec".to_string(), None, true, false, None);

        let sem = Arc::new(tokio::sync::Semaphore::new(1));
        let permit = Arc::new(Arc::clone(&sem).acquire_owned().await.unwrap());
        let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
        let started_tx = Arc::new(std::sync::Mutex::new(Some(started_tx)));
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
        let (finished_tx, finished_rx) = tokio::sync::oneshot::channel::<()>();
        let finished_tx = Arc::new(std::sync::Mutex::new(Some(finished_tx)));

        let permit_for_task = Arc::clone(&permit);
        let handle = tokio::spawn(async move {
            let guard = Some(permit_for_task);
            let _ = scan_unassigned_join_batches_with(
                &input,
                &transformer,
                false,
                &guard,
                move |t, b| {
                    if let Some(tx) = started_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    let _ = release_rx.lock().unwrap().recv();
                    let out = t.transform(&b);
                    if let Some(tx) = finished_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    out
                },
                |_, _| Ok(()),
            )
            .await;
        });

        started_rx.await.unwrap();
        handle.abort();
        let _ = handle.await;
        drop(permit);

        assert!(
            sem.try_acquire().is_err(),
            "join planning admission permit must stay held while blocked spawn_cpu transform runs"
        );

        release_tx.send(()).unwrap();
        finished_rx.await.unwrap();
        let reacquired = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            Arc::clone(&sem).acquire_owned(),
        )
        .await
        .expect("join planning admission permit must release after blocked transform exits")
        .unwrap();
        drop(reacquired);
        Ok(())
    }
}
