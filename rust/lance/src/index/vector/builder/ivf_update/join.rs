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

/// Immutable inputs to an assignment pass. Each retry owns a new room vector.
pub(in crate::index::vector) struct JoinAssignment {
    pub(super) reference: IvfModel,
    pub(super) kept: Vec<usize>,
    pub(super) reassign_ids: RoaringTreemap,
    owners: Vec<u32>,
    owner_offsets: Vec<(u64, usize)>,
    room: Vec<usize>,
    removed: HashSet<usize>,
    column: String,
    transformer: Arc<IvfTransformer>,
    distance_type: DistanceType,
    multivector: bool,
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
    partitions: Vec<usize>,
    sizes: Vec<usize>,
    target: usize,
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
    let mut batches = input.open().await?;
    while let Some(batch) = batches.try_next().await? {
        let transformer = transformer.clone();
        let assigned = spawn_cpu(move || transformer.transform(&batch)).await?;
        let ids = row_ids(&assigned)?;
        let parts = assigned
            .column_by_name(PART_ID_COLUMN)
            .ok_or_else(|| Error::internal("join assignment has no partition ids"))?
            .as_primitive::<datatypes::UInt32Type>();
        for (id, part) in ids.values().iter().zip(parts.iter()) {
            let Some(part) = part else {
                continue;
            };
            if let Ok(position) = rows.binary_search_by_key(&(part as usize), |(p, _)| *p) {
                rows[position].1.insert(*id);
            }
        }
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
    for (partition, ids) in rows {
        for id in ids {
            owners[owner_position(&reassign_ids, &owner_offsets, id)?] = partition as u32;
        }
    }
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
        let mut batches = input.open().await?;
        while let Some(batch) = batches.try_next().await? {
            let transformer = transformer.clone();
            let assigned = spawn_cpu(move || transformer.transform(&batch)).await?;
            let ids = row_ids(&assigned)?;
            let parts = assigned
                .column_by_name(PART_ID_COLUMN)
                .ok_or_else(|| Error::internal("join assignment has no partition ids"))?
                .as_primitive::<datatypes::UInt32Type>();
            for (id, part) in ids.values().iter().zip(parts.iter()) {
                let Some(part) = part else {
                    continue;
                };
                if reassign_ids.contains(*id) && !removed.contains(&(part as usize)) {
                    subtract_entries(&mut retained, part as usize, 1)?;
                }
            }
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
        room,
        removed,
        column: column.to_owned(),
        transformer,
        distance_type,
        multivector: is_multivector,
    };
    Ok((model, IvfUpdate::Join(Arc::new(assignment))))
}

fn count_batch_occurrences(
    batch: &RecordBatch,
    filter: Option<&OldIndexDataFilter>,
    reassign_ids: &RoaringTreemap,
) -> Result<usize> {
    let ids = row_ids(batch)?;
    let allowed = filter.map(|filter| filter.filter_row_ids(ids));
    Ok(ids
        .values()
        .iter()
        .enumerate()
        .filter(|(i, id)| {
            reassign_ids.contains(**id) && allowed.as_ref().is_none_or(|allowed| allowed.value(*i))
        })
        .count())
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
        let batch_count = count_batch_occurrences(&batch, filter, reassign_ids)?;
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
    let mut planner: Option<Arc<RequestPlanner>> = None;
    for &source_idx in active_sources {
        let source = &sources[source_idx];
        let filter = filters[source_idx];
        let num_partitions = source.index.ivf_model().num_partitions();
        let source_kept: Vec<usize> = kept
            .iter()
            .copied()
            .filter(|&partition| partition < num_partitions)
            .collect();
        if source_kept.is_empty() {
            continue;
        }

        if source_kept.len() >= 2
            && source_kept.windows(2).all(|w| w[0] < w[1])
            && let Some(storage) = try_non_resident_rq_storage(source)
        {
            let planner = match &planner {
                Some(existing) => existing,
                None => planner.insert(Arc::new(RequestPlanner::try_new(
                    RequestPlannerConfig::default(),
                )?)),
            };
            let mut win_start = 0usize;
            while win_start < source_kept.len() {
                let mut win_end = win_start;
                let mut win_rows = 0usize;
                while win_end < source_kept.len()
                    && (win_end - win_start) < BATCHED_ROW_ID_MAX_PARTITIONS
                {
                    let part_rows = storage.ivf().partition_size(source_kept[win_end]);
                    if win_end > win_start
                        && win_rows.saturating_add(part_rows) > BATCHED_ROW_ID_MAX_ROWS
                    {
                        break;
                    }
                    win_rows = win_rows.saturating_add(part_rows);
                    win_end += 1;
                }
                let win_slice = &source_kept[win_start..win_end];
                if win_slice.len() >= 2
                    && let Ok(raw_batches) =
                        read_rq_partitions_raw_row_ids(storage, win_slice, planner).await
                {
                    for (&partition, raw_batch) in win_slice.iter().zip(raw_batches) {
                        let batch = storage.remap_row_major_batch(raw_batch).await?;
                        let batch_count = count_batch_occurrences(&batch, filter, reassign_ids)?;
                        let count = 0usize.checked_add(batch_count).ok_or_else(|| {
                            Error::invalid_input("join partition occurrence count overflow")
                        })?;
                        subtract_entries(retained, partition, count)?;
                    }
                } else {
                    // Per-partition fallback preserves exact source-major, kept-partition-minor
                    // error ordering on window I/O faults (including earlier `subtract_entries`
                    // underflow before a later partition I/O error).
                    for &partition in win_slice {
                        let count =
                            count_partition_occurrences(source, partition, filter, reassign_ids)
                                .await?;
                        subtract_entries(retained, partition, count)?;
                    }
                }
                win_start = win_end;
            }
        } else {
            let mut counts = stream::iter(source_kept.into_iter().map(|partition| async move {
                let count =
                    count_partition_occurrences(source, partition, filter, reassign_ids).await?;
                Ok::<_, Error>((partition, count))
            }))
            .buffered(concurrency.max(1));
            while let Some((partition, count)) = counts.try_next().await? {
                subtract_entries(retained, partition, count)?;
            }
        }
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
    /// Assign unaffected new rows first, then whole reassigned rows in stable
    /// owner/id/occurrence order. Only the latter pass needs external sorting.
    pub(in crate::index::vector::builder) async fn assign(
        self: &Arc<Self>,
        new: BatchStream,
        selected: BatchStream,
    ) -> Result<BatchStream> {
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
        let transformer = reference_transformer.clone();
        let final_distances = distances.clone();
        let mapping = old_to_new.clone();
        let new = new
            .then(move |batch| {
                let assignment = assignment.clone();
                let transformer = transformer.clone();
                let distances = final_distances.clone();
                let mapping = mapping.clone();
                async move {
                    let batch = batch?;
                    spawn_cpu(move || {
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

        let assignment = self.clone();
        let selected: BatchStream =
            stream::try_unfold((selected, 0u64), move |(mut input, ordinal)| {
                let assignment = assignment.clone();
                async move {
                    let Some(batch) = input.try_next().await? else {
                        return Ok(None);
                    };
                    let (batch, next) = spawn_cpu(move || {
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
            .and_then(|batch| async move {
                // A small slice can retain an entire oversized multivector row.
                // The sorter accounts for backing allocations, so detach each
                // bounded slice before it enters the sorter's memory pool.
                spawn_cpu(move || deep_copy_batch_sliced(&batch).map_err(Error::from)).await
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
        let assignment = self.clone();
        let room = self.room.clone();
        let reassigned = stream::try_unfold((sorted, room), move |(mut batches, room)| {
            let assignment = assignment.clone();
            let transformer = reference_transformer.clone();
            let distances = distances.clone();
            let mapping = old_to_new.clone();
            async move {
                let Some(batch) = batches.try_next().await? else {
                    return Ok(None);
                };
                let (batch, room) = spawn_cpu(move || {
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
        });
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
            vec![0],
            sizes,
            8,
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
            (0..128).collect(),
            vec![0; 129],
            4096,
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
    async fn real_rq_batched_subtract_kept_occurrences_multiplicity_and_error_order() -> Result<()>
    {
        use crate::index::DatasetIndexExt;
        use crate::index::frag_reuse::{OpenPurpose, ResolvedRemapping};
        use crate::index::vector::VectorIndexParams;
        use crate::index::vector::ivf::v2::IvfOpenContext;
        use arrow_array::{FixedSizeListArray, ListArray};
        use arrow_buffer::OffsetBuffer;
        use lance_arrow::FixedSizeListArrayExt;
        use lance_index::IndexType;
        use lance_index::vector::bq::{RQBuildParams, RQRotationType};
        use lance_linalg::distance::MetricType;

        // Build a multivector dataset where every row has 3 identical subvectors so
        // duplicate `_rowid` occurrences land inside the same RQ partition.
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let dim = 16usize;
        let num_rows = 64usize;
        let subs_per_row = 3usize;
        let mut flat_vals = Vec::with_capacity(num_rows * subs_per_row * dim);
        for r in 0..num_rows {
            for _ in 0..subs_per_row {
                for d in 0..dim {
                    flat_vals.push(((r * 13 + d) % 53) as f32 * 0.1);
                }
            }
        }
        let sub_vecs = FixedSizeListArray::try_new_from_values(
            arrow_array::Float32Array::from(flat_vals),
            dim as i32,
        )?;
        let offsets = OffsetBuffer::from_lengths(vec![subs_per_row; num_rows]);
        let mv_field = Arc::new(arrow_schema::Field::new(
            "item",
            sub_vecs.data_type().clone(),
            false,
        ));
        let mv = ListArray::try_new(mv_field, offsets, Arc::new(sub_vecs), None)?;
        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "vector",
            mv.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(mv) as ArrayRef])?;
        let mut ds = Dataset::write(
            arrow_array::RecordBatchIterator::new(vec![Ok(batch)], schema),
            dir.as_str(),
            None,
        )
        .await?;
        let mut rq = RQBuildParams::new(1);
        rq.rotation_type = RQRotationType::Fast;
        let params =
            VectorIndexParams::with_ivf_rq_params(MetricType::Cosine, IvfBuildParams::new(4), rq);
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("mv_rq_idx".into()),
            &params,
            true,
        )
        .await?;
        let seg = ds.load_indices_by_name("mv_rq_idx").await?[0].clone();
        let idx = ds
            .open_vector_index_from_metadata_with_purpose(
                "vector",
                &seg,
                &NoOpMetricsCollector,
                OpenPurpose::Maintenance,
            )
            .await?;
        let rq_source = ExistingIndex::unfiltered(idx.clone(), true);
        assert!(try_non_resident_rq_storage(&rq_source).is_some());

        let kept: Vec<usize> = (0..idx.ivf_model().num_partitions()).collect();
        let mut reassign_ids = RoaringTreemap::new();
        for id in 0..num_rows as u64 {
            if id % 2 == 0 {
                reassign_ids.insert(id);
            }
        }
        let mut expected_retained = vec![1000usize; kept.len()];
        for &p in &kept {
            let c = count_partition_occurrences(&rq_source, p, None, &reassign_ids).await?;
            subtract_entries(&mut expected_retained, p, c)?;
        }
        // Verify multiplicity > 1 actually occurred in at least one partition.
        assert!(
            expected_retained
                .iter()
                .any(|&r| r < 1000 && (1000 - r) >= subs_per_row),
            "expected multivector multiplicity >= {subs_per_row}, got {expected_retained:?}"
        );

        let mut actual_retained = vec![1000usize; kept.len()];
        subtract_kept_partition_occurrences(
            std::slice::from_ref(&rq_source),
            &[None],
            &[0],
            &kept,
            &reassign_ids,
            4,
            &mut actual_retained,
        )
        .await?;
        assert_eq!(actual_retained, expected_retained);

        // Verify source-major, kept-partition-minor error ordering against a competing
        // later-partition remapper fault: underflow on the earlier partition MUST be
        // reported before the later partition's remapper fault.
        let matching_parts: Vec<usize> = kept
            .iter()
            .copied()
            .filter(|&p| 1000 - expected_retained[p] > 0)
            .collect();
        assert!(
            matching_parts.len() >= 2,
            "expected at least 2 partitions with reassign matches"
        );
        let underflow_p = matching_parts[0];
        let fault_p = *matching_parts.last().unwrap();
        let fault_row_ids = scan_partition_row_ids(&rq_source, fault_p, None).await?;
        let fault_row_id = fault_row_ids.iter().next().unwrap();
        let failing_ivf = IVFIndex::<FlatIndex, RabitQuantizer>::try_new(
            ds.table_state.storage.clone(),
            ds.indices_dir(),
            seg.uuid,
            Some(ResolvedRemapping::V1Translate {
                remapper: Arc::new(super::super::tests::FailingOnRowIdsRemapper {
                    faults: vec![(fault_row_id, format!("rq-join-fault-part-{fault_p}"))],
                }),
                fingerprint: [0u8; 32],
            }),
            ds.table_state.metadata_cache.as_ref(),
            ds.index_cache.for_index(&seg.uuid, None),
            HashMap::new(),
            IvfOpenContext {
                disable_resident_columns: true,
                ..Default::default()
            },
        )
        .await?;
        let failing_source = ExistingIndex::unfiltered(Arc::new(failing_ivf), true);
        assert!(try_non_resident_rq_storage(&failing_source).is_some());

        let mut underflow_retained = vec![1000usize; kept.len()];
        underflow_retained[underflow_p] = 0;
        let err = subtract_kept_partition_occurrences(
            &[failing_source],
            &[None],
            &[0],
            &kept,
            &reassign_ids,
            4,
            &mut underflow_retained,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string()
                .contains(&format!("join partition {underflow_p} cannot remove")),
            "expected earlier underflow on partition {underflow_p} before later fault on {fault_p}, got: {err}"
        );
        Ok(())
    }
}
