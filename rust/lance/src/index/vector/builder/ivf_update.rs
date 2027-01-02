// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Resolve final partitions and their row selections before quantization.

use super::input::{RawReplay, RawVectorSource, RecordingInput, bound_raw_input};
use super::*;
use lance_linalg::distance::l2::F32L2Kernel;

mod join;
pub(super) use join::JoinAssignment;

#[derive(Clone)]
pub(in crate::index::vector) enum IvfUpdate {
    Unchanged,
    Split {
        reference: Arc<IvfModel>,
        /// Rows belonging to the split partitions themselves (plus neighbors when
        /// M2 delta-only neighbor reassignment is ineligible).
        reassign_ids: RoaringTreemap,
        reassigned_partitions: RoaringBitmap,
        /// Non-split neighbor partitions kept in place and scanned via M2
        /// delta-only scoring (only migrating rows are shuffled and excluded).
        delta_neighbors: RoaringBitmap,
        /// Neighbor rows that migrated to a different partition or overlapped
        /// with incoming new rows; populated post-shuffle.
        migrated_ids: RoaringTreemap,
        /// Exact centroid distance loss of delta-neighbor rows that stayed in
        /// their original partition `q`, retained across post-shuffle retries.
        staying_neighbor_loss: f64,
    },
    Join(Arc<JoinAssignment>),
}

impl IvfUpdate {
    pub(in crate::index::vector) fn num_indices_to_merge(
        &self,
        options: Option<&OptimizeOptions>,
        available: usize,
    ) -> usize {
        if self.merges_all() || options.is_some_and(|options| options.retrain) {
            available
        } else {
            options
                .map_or(available, |options| {
                    options.num_indices_to_merge.unwrap_or(0)
                })
                .min(available)
        }
    }

    pub(super) fn reassign_ids(&self) -> RoaringTreemap {
        match self {
            Self::Split { reassign_ids, .. } => reassign_ids.clone(),
            Self::Join(assignment) => assignment.reassign_ids.clone(),
            _ => RoaringTreemap::new(),
        }
    }

    pub(super) fn effective_reassign_ids(&self) -> RoaringTreemap {
        match self {
            Self::Split {
                reassign_ids,
                migrated_ids,
                ..
            } => {
                if migrated_ids.is_empty() {
                    reassign_ids.clone()
                } else {
                    reassign_ids | migrated_ids
                }
            }
            Self::Join(assignment) => assignment.reassign_ids.clone(),
            _ => RoaringTreemap::new(),
        }
    }

    pub(super) fn delta_neighbors(&self) -> Option<&RoaringBitmap> {
        match self {
            Self::Split {
                delta_neighbors, ..
            } if !delta_neighbors.is_empty() => Some(delta_neighbors),
            _ => None,
        }
    }

    pub(super) fn set_migrated_ids(&mut self, ids: RoaringTreemap) {
        if let Self::Split { migrated_ids, .. } = self {
            *migrated_ids = ids;
        }
    }

    pub(super) fn staying_neighbor_loss(&self) -> f64 {
        match self {
            Self::Split {
                staying_neighbor_loss,
                ..
            } => *staying_neighbor_loss,
            _ => 0.0,
        }
    }

    pub(super) fn set_staying_neighbor_loss(&mut self, loss: f64) {
        if let Self::Split {
            staying_neighbor_loss,
            ..
        } = self
        {
            *staying_neighbor_loss = loss;
        }
    }

    pub(super) fn reference(&self) -> Option<&IvfModel> {
        match self {
            Self::Unchanged => None,
            Self::Split { reference, .. } => Some(reference),
            Self::Join(assignment) => Some(&assignment.reference),
        }
    }

    pub(super) fn old_partition_ids(&self, count: usize) -> Vec<Option<usize>> {
        match self {
            Self::Unchanged => (0..count).map(Some).collect(),
            Self::Split {
                reference,
                reassigned_partitions,
                delta_neighbors,
                ..
            } => (0..count)
                .map(|id| {
                    (id < reference.num_partitions()
                        && (!reassigned_partitions.contains(id as u32)
                            || delta_neighbors.contains(id as u32)))
                    .then_some(id)
                })
                .collect(),
            Self::Join(assignment) => assignment.kept.iter().copied().map(Some).collect(),
        }
    }

    pub(super) fn join_assignment(&self) -> Option<&Arc<JoinAssignment>> {
        match self {
            Self::Join(assignment) => Some(assignment),
            _ => None,
        }
    }

    pub(super) fn merges_all(&self) -> bool {
        !matches!(self, Self::Unchanged)
    }
}

/// Maximum RAM budget for caching `(row_id, partition_id)` pairs during the
/// initial `update_ivf` sizing scan (`12 bytes/row` across parallel `Vec<u64>`
/// and `Vec<u32>` -> ~1.39M new rows). When `!trim_heap` and the input stays
/// within this cap, split candidate collection and join planning reuse the
/// cached assignments directly in memory instead of re-scanning `input` from
/// object storage. Exceeding the cap drops the cache and falls back cleanly to
/// re-streaming `input`.
const MAX_CACHED_NEW_ASSIGNMENTS_BYTES: usize = 16 * 1024 * 1024;
const CACHED_ASSIGNMENT_ROW_BYTES: usize = size_of::<u64>() + size_of::<u32>();

struct BoundedAssignmentCache {
    ids: Vec<u64>,
    parts: Vec<u32>,
    max_bytes: usize,
    max_rows: usize,
    overflowed: bool,
}

impl BoundedAssignmentCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            ids: Vec::new(),
            parts: Vec::new(),
            max_bytes,
            max_rows: max_bytes / CACHED_ASSIGNMENT_ROW_BYTES,
            overflowed: false,
        }
    }

    fn allocated_bytes(&self) -> usize {
        self.ids
            .capacity()
            .saturating_mul(size_of::<u64>())
            .saturating_add(self.parts.capacity().saturating_mul(size_of::<u32>()))
    }

    fn drop_cache(&mut self) {
        self.overflowed = true;
        self.ids = Vec::new();
        self.parts = Vec::new();
    }

    fn push(&mut self, row_id: u64, partition: u32) {
        if self.overflowed {
            return;
        }
        if self.ids.len() >= self.max_rows {
            self.drop_cache();
            return;
        }
        if self.ids.len() == self.ids.capacity() {
            let next_cap = self
                .ids
                .capacity()
                .saturating_mul(2)
                .max(4096.min(self.max_rows))
                .min(self.max_rows);
            self.ids.reserve_exact(next_cap - self.ids.len());
        }
        if self.parts.len() == self.parts.capacity() {
            let next_cap = self
                .parts
                .capacity()
                .saturating_mul(2)
                .max(4096.min(self.max_rows))
                .min(self.max_rows);
            self.parts.reserve_exact(next_cap - self.parts.len());
        }
        if self.allocated_bytes() > self.max_bytes {
            self.drop_cache();
            return;
        }
        self.ids.push(row_id);
        self.parts.push(partition);
    }

    fn as_slices(&self) -> Option<(&[u64], &[u32])> {
        (!self.overflowed).then_some((self.ids.as_slice(), self.parts.as_slice()))
    }
}

/// Run `IvfTransformer::transform` in `<= 1024`-row slices when `num_centroids > 256`
/// so `[rows x K]` distance matrices stay `<= 4 MiB` on worker threads.
fn transform_partition_batch_sliced(
    transformer: &IvfTransformer,
    batch: &RecordBatch,
    num_centroids: usize,
) -> Result<Vec<RecordBatch>> {
    const MAX_ASSIGN_SLICE_ROWS: usize = 1024;
    if batch.num_rows() <= MAX_ASSIGN_SLICE_ROWS || num_centroids <= 256 {
        return Ok(vec![transformer.transform(batch)?]);
    }
    let mut out = Vec::with_capacity(batch.num_rows().div_ceil(MAX_ASSIGN_SLICE_ROWS));
    let mut offset = 0usize;
    while offset < batch.num_rows() {
        let len = MAX_ASSIGN_SLICE_ROWS.min(batch.num_rows() - offset);
        out.push(transformer.transform(&batch.slice(offset, len))?);
        offset += len;
    }
    Ok(out)
}

async fn run_guarded_cpu<F, R>(
    inline: bool,
    guard: &Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
    f: F,
) -> Result<R>
where
    F: FnOnce() -> Result<R> + Send + 'static,
    R: Send + 'static,
{
    let job_guard = guard.clone();
    super::run_cpu_bounded(inline, move || {
        // Bind `_guard` first so LIFO drop order releases memory admission
        // strictly after `f()` and its temporary allocations drop.
        let _guard = job_guard;
        f()
    })
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn update_ivf(
    dataset: &Dataset,
    column: &str,
    distance_type: DistanceType,
    ivf: &IvfModel,
    sources: &[ExistingIndex],
    input: &RawVectorSource,
    target_size: usize,
    f32_l2: F32L2Kernel,
    input_address_domain: bool,
    admission_guard: Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
) -> Result<(IvfModel, IvfUpdate)> {
    validate_target_size(target_size)?;
    let centroids = ivf
        .centroids_array()
        .ok_or_else(|| Error::invalid_input("IVF centroids missing before partition update"))?;
    let (_, element_type) = get_vector_type(dataset.schema(), column)?;
    // Resolve the stored identifier domain explicitly so overlay refreshes that
    // cleared `sources` on stable-row-ID segments never default to physical row
    // addresses when the input carries logical row IDs.
    let address_domain = sources
        .first()
        .map(ExistingIndex::stores_row_addrs)
        .or_else(|| input.address_domain())
        .unwrap_or(input_address_domain);
    let transformer = Arc::new(IvfTransformer::new_partition_transformer_with_l2(
        centroids.clone(),
        distance_type,
        column,
        f32_l2,
    ));
    let trim_heap = is_constrained_heap_limit();
    let inline_cpu = bounded_vector_scan_batch_bytes().is_some();
    let mut sizes = vec![0usize; ivf.num_partitions()];
    let mut cached_assignments =
        (!trim_heap).then(|| BoundedAssignmentCache::new(MAX_CACHED_NEW_ASSIGNMENTS_BYTES));
    let mut batches = input.open().await?;
    let mut scanned_bytes = 0usize;
    while let Some(batch) = batches.try_next().await? {
        let batch_mem = if trim_heap {
            batch.get_array_memory_size()
        } else {
            0
        };
        let transformer = transformer.clone();
        let num_centroids = ivf.num_partitions();
        row_ids(&batch)?;
        let assigned_batches = run_guarded_cpu(inline_cpu, &admission_guard, move || {
            transform_partition_batch_sliced(&transformer, &batch, num_centroids)
        })
        .await?;
        for assigned in assigned_batches {
            let ids = row_ids(&assigned)?;
            let parts = assigned
                .column_by_name(PART_ID_COLUMN)
                .ok_or_else(|| Error::internal("partition assignment produced no partition ids"))?
                .as_primitive::<datatypes::UInt32Type>();
            for (row_id, partition) in ids.values().iter().zip(parts.iter()) {
                let Some(partition) = partition else {
                    continue;
                };
                let size = sizes.get_mut(partition as usize).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "partition id {partition} exceeds {} centroids",
                        ivf.num_partitions()
                    ))
                })?;
                *size = size
                    .checked_add(1)
                    .ok_or_else(|| Error::invalid_input("IVF new partition size overflow"))?;
                if let Some(cache) = cached_assignments.as_mut() {
                    cache.push(*row_id, partition);
                }
            }
        }
        if trim_heap {
            scanned_bytes = scanned_bytes.saturating_add(batch_mem);
            if scanned_bytes >= CONSTRAINED_HEAP_TRIM_INTERVAL_BYTES {
                scanned_bytes = 0;
                lance_core::memory::trim_glibc_heap();
            }
        }
    }
    if trim_heap {
        lance_core::memory::trim_glibc_heap();
    }
    for (partition, size) in sizes.iter_mut().enumerate() {
        for source in sources {
            *size = size
                .checked_add(source.index.partition_size(partition))
                .ok_or_else(|| {
                    Error::invalid_input(format!("IVF partition {partition} size overflow"))
                })?;
        }
    }
    sizes.iter().try_fold(0usize, |sum, size| {
        sum.checked_add(*size)
            .ok_or_else(|| Error::invalid_input("IVF total partition size overflow"))
    })?;
    let (splits, joins) = plan_partition_adjustment(&sizes, target_size);
    if splits.is_empty() {
        return Box::pin(join::update(
            dataset,
            column,
            distance_type,
            transformer,
            ivf,
            sources,
            input,
            cached_assignments
                .as_ref()
                .and_then(BoundedAssignmentCache::as_slices),
            joins,
            sizes,
            target_size,
            address_domain,
            inline_cpu,
            admission_guard,
        ))
        .await;
    }

    if !matches!(
        element_type,
        DataType::Float16
            | DataType::Float32
            | DataType::Float64
            | DataType::Int8
            | DataType::UInt8
    ) {
        return Err(Error::invalid_input(format!(
            "unsupported split vector element type {element_type}"
        )));
    }

    let concurrency = partition_scan_concurrency(dataset, sources);
    // Gather only candidate ids, not vectors. The sample is selected from the
    // same sorted union as the former reader-based split implementation, and
    // `new_candidates` tracks which sampled ids came from `input` so dataset-backed
    // sampling preserves the exact `[new..., old...]` training order for seeded K-means.
    let mut candidates = vec![RoaringTreemap::new(); splits.len()];
    let mut new_candidates = vec![RoaringTreemap::new(); splits.len()];
    let mut split_positions = HashMap::with_capacity(splits.len());
    for (position, split) in splits.iter().enumerate() {
        split_positions.insert(split.partition, position);
    }
    let split_partitions: Vec<usize> = splits.iter().map(|split| split.partition).collect();
    for_each_partition_row_ids(
        sources,
        &split_partitions,
        concurrency,
        |position, _source_idx, ids| {
            candidates[position] |= ids;
        },
    )
    .await?;
    if let Some((cached_ids, cached_parts)) = cached_assignments
        .as_ref()
        .and_then(BoundedAssignmentCache::as_slices)
    {
        for (&row_id, &partition) in cached_ids.iter().zip(cached_parts.iter()) {
            if let Some(position) = split_positions.get(&(partition as usize)) {
                candidates[*position].insert(row_id);
                new_candidates[*position].insert(row_id);
            }
        }
    } else {
        let mut batches = input.open().await?;
        let mut scanned_bytes = 0usize;
        while let Some(batch) = batches.try_next().await? {
            let batch_mem = if trim_heap {
                batch.get_array_memory_size()
            } else {
                0
            };
            let transformer = transformer.clone();
            let num_centroids = ivf.num_partitions();
            row_ids(&batch)?;
            let assigned_batches = run_guarded_cpu(inline_cpu, &admission_guard, move || {
                transform_partition_batch_sliced(&transformer, &batch, num_centroids)
            })
            .await?;
            for assigned in assigned_batches {
                let ids = row_ids(&assigned)?;
                let partitions = assigned
                    .column_by_name(PART_ID_COLUMN)
                    .ok_or_else(|| {
                        Error::internal("partition assignment produced no partition ids")
                    })?
                    .as_primitive::<datatypes::UInt32Type>();
                for (row_id, partition) in ids.values().iter().zip(partitions.iter()) {
                    if let Some(position) =
                        partition.and_then(|p| split_positions.get(&(p as usize)))
                    {
                        candidates[*position].insert(*row_id);
                        new_candidates[*position].insert(*row_id);
                    }
                }
            }
            if trim_heap {
                scanned_bytes = scanned_bytes.saturating_add(batch_mem);
                if scanned_bytes >= CONSTRAINED_HEAP_TRIM_INTERVAL_BYTES {
                    scanned_bytes = 0;
                    lance_core::memory::trim_glibc_heap();
                }
            }
        }
        if trim_heap {
            lance_core::memory::trim_glibc_heap();
        }
    }
    drop(cached_assignments);
    let max_sample_vectors = constrained_split_sample_bytes()
        .map(|budget| -> Result<usize> {
            let field = dataset
                .schema()
                .field(column)
                .ok_or_else(|| Error::invalid_input(format!("column {column} not found")))?;
            let single_vector_bytes = match field.data_type() {
                DataType::List(_) => multivector_row_bytes(&field.data_type(), 1)?,
                _ => {
                    let dimension = utils::get_vector_dim(dataset.schema(), column)?;
                    dimension.saturating_mul(vector_field_element_width(&Field::from(field)))
                }
            };
            // Account for 2x live copies during `BoundedVectorReservoir::finish()`
            // (`arrow::compute::concat` / `FlatVectorReservoir::from_initial`)
            // plus `Int8 -> Float32` widening.
            let copies = if element_type == DataType::Int8 {
                2 + size_of::<f32>()
            } else {
                2
            };
            let single_vector_bytes = single_vector_bytes.saturating_mul(copies);
            Ok((budget / single_vector_bytes.max(1)).max(2))
        })
        .transpose()?;
    let mut new_sample_ids = Vec::with_capacity(splits.len());
    let samples = splits
        .iter()
        .zip(candidates.into_iter().zip(new_candidates))
        .map(|(split, (ids, new_ids))| {
            let mut limit = SPLIT_SAMPLE_RATE
                .checked_mul(split.ways)
                .ok_or_else(|| Error::invalid_input("IVF split sample size overflow"))?;
            if let Some(max_vectors) = max_sample_vectors {
                limit = limit.min(max_vectors);
            }
            let step = (ids.len() / limit as u64).max(1) as usize;
            let sample = ids
                .iter()
                .step_by(step)
                .take(limit)
                .collect::<RoaringTreemap>();
            new_sample_ids.push(&sample & &new_ids);
            Ok(sample)
        })
        .collect::<Result<Vec<_>>>()?;
    let split_runner = if inline_cpu && !super::is_in_constrained_build_runtime() {
        Some(SingleThreadCpuRunner::spawn(admission_guard.clone())?)
    } else {
        None
    };
    let mut applied = Vec::new();
    let train_one_split = |split: PartitionSplit,
                           vectors: FixedSizeListArray,
                           element_type: DataType,
                           model: IvfModel| {
        let job_guard = admission_guard.clone();
        let work = move || {
            let _guard = job_guard;
            let vectors = utils::filter_finite_training_data(vectors)?;
            match element_type {
                DataType::Float16 => train_split_centroids::<Float16Type>(
                    vectors,
                    split,
                    &model,
                    distance_type,
                    f32_l2,
                ),
                DataType::Float32 => train_split_centroids::<Float32Type>(
                    vectors,
                    split,
                    &model,
                    distance_type,
                    f32_l2,
                ),
                DataType::Float64 => train_split_centroids::<Float64Type>(
                    vectors,
                    split,
                    &model,
                    distance_type,
                    f32_l2,
                ),
                DataType::Int8 => {
                    let widened = vectors.convert_to_floating_point()?;
                    drop(vectors);
                    train_split_centroids::<Float32Type>(
                        widened,
                        split,
                        &model,
                        distance_type,
                        f32_l2,
                    )
                }
                DataType::UInt8 => train_split_centroids::<UInt8Type>(
                    vectors,
                    split,
                    &model,
                    distance_type,
                    f32_l2,
                ),
                _ => Err(Error::invalid_input("unsupported split element type")),
            }
        };
        let runner = split_runner.as_ref();
        async move {
            if let Some(runner) = runner {
                runner.run(work).await
            } else {
                super::run_cpu_bounded(inline_cpu, work).await
            }
        }
    };

    if input.is_dataset_or_empty() {
        let is_multivector = matches!(
            dataset.schema().field(column).map(|f| f.data_type()),
            Some(DataType::List(_))
        );
        let sample_lens: Vec<usize> = samples.iter().map(|ids| ids.len() as usize).collect();
        let groups = plan_split_sample_groups(&sample_lens, is_multivector, max_sample_vectors);
        for group in groups {
            let group_len = group.len();
            let mut reservoirs = sample_vectors_batch_from_dataset_with_runner(
                dataset,
                column,
                &samples[group.clone()],
                input.is_dataset().then_some(&new_sample_ids[group.clone()]),
                max_sample_vectors,
                address_domain,
                split_runner.as_ref(),
            )
            .await?;
            debug_assert_eq!(reservoirs.len(), group_len);
            for (local_idx, split) in splits[group].iter().enumerate() {
                let Some(vectors) = std::mem::take(&mut reservoirs[local_idx]) else {
                    continue;
                };
                let trained =
                    train_one_split(*split, vectors, element_type.clone(), ivf.clone()).await?;
                if let Some(trained) = trained {
                    applied.push((split.partition, trained));
                }
                if trim_heap {
                    lance_core::memory::trim_glibc_heap();
                }
            }
        }
    } else {
        let new_samples = sample_new_vectors(dataset, input, &samples).await?;
        for ((split, ids), new_sample) in splits.iter().zip(samples).zip(new_samples) {
            let Some(vectors) = sample_vectors(
                dataset,
                column,
                ids,
                new_sample,
                max_sample_vectors,
                address_domain,
            )
            .await?
            else {
                continue;
            };
            let trained =
                train_one_split(*split, vectors, element_type.clone(), ivf.clone()).await?;
            if let Some(trained) = trained {
                applied.push((split.partition, trained));
            }
            if trim_heap {
                lance_core::memory::trim_glibc_heap();
            }
        }
    }
    drop(split_runner);
    if applied.is_empty() {
        return Box::pin(join::update(
            dataset,
            column,
            distance_type,
            transformer,
            ivf,
            sources,
            input,
            None,
            joins,
            sizes,
            target_size,
            address_domain,
            inline_cpu,
            admission_guard,
        ))
        .await;
    }
    let final_count = applied
        .iter()
        .try_fold(ivf.num_partitions(), |count, (_, centroids)| {
            count
                .checked_add(centroids.len() - 1)
                .ok_or_else(|| Error::invalid_input("IVF partition count overflow"))
        })?;
    u32::try_from(final_count).map_err(|_| {
        Error::invalid_input(format!("IVF partition count {final_count} exceeds u32"))
    })?;
    let centroids = apply_centroid_splits(centroids, &applied)?;
    let mut split_partitions_bitmap = RoaringBitmap::new();
    let mut reassigned_partitions = RoaringBitmap::new();
    for (partition, _) in &applied {
        split_partitions_bitmap.insert(*partition as u32);
        reassigned_partitions.insert(*partition as u32);
        let centroid = ivf.centroid(*partition).ok_or_else(|| {
            Error::invalid_input(format!("missing centroid for partition {partition}"))
        })?;
        let (neighbors, _) = select_reassign_candidates_impl(
            distance_type,
            ivf,
            *partition,
            &centroid,
            &HashSet::new(),
        )?;
        reassigned_partitions.extend(neighbors.values().iter().copied());
    }
    let is_multivector = is_multivector_column(dataset.schema(), column)?;
    let delta_neighbors = if !sources.is_empty()
        && !is_multivector
        && sources.iter().all(|source| source.is_dataset_index)
    {
        &reassigned_partitions - &split_partitions_bitmap
    } else {
        RoaringBitmap::new()
    };
    let full_reassign_partitions = &reassigned_partitions - &delta_neighbors;
    let mut reassign_ids = RoaringTreemap::new();
    let reassigned_list: Vec<usize> = full_reassign_partitions
        .iter()
        .map(|partition| partition as usize)
        .collect();
    for_each_partition_row_ids(
        sources,
        &reassigned_list,
        concurrency,
        |_position, _source_idx, ids| {
            reassign_ids |= ids;
        },
    )
    .await?;
    let mut model = ivf.clone();
    model.centroids = Some(centroids);
    Ok((
        model,
        IvfUpdate::Split {
            reference: Arc::new(ivf.clone()),
            reassign_ids,
            reassigned_partitions,
            delta_neighbors,
            migrated_ids: RoaringTreemap::new(),
            staying_neighbor_loss: 0.0,
        },
    ))
}

pub(super) async fn validate_reference(
    dataset: &Dataset,
    column: &str,
    model: &IvfModel,
) -> Result<()> {
    let centroids = model
        .centroids_array()
        .ok_or_else(|| Error::invalid_input("IVF centroids missing before partition update"))?;
    let dimension = utils::get_vector_dim(dataset.schema(), column)?;
    let (_, vector_type) = get_vector_type(dataset.schema(), column)?;
    let centroid_type = match vector_type {
        DataType::Int8 => DataType::Float32,
        data_type => data_type,
    };
    let count = centroids.len();
    if count == 0 || u32::try_from(count).is_err() {
        return Err(Error::invalid_input(format!(
            "IVF centroid count {count} must be positive and fit u32"
        )));
    }
    if dimension == 0 || centroids.value_length() as usize != dimension {
        return Err(Error::invalid_input(format!(
            "IVF centroid dimension {} does not match vector column {column} dimension {dimension}",
            centroids.value_length()
        )));
    }
    if centroids.value_type() != centroid_type {
        return Err(Error::invalid_input(format!(
            "IVF centroid type {} does not match vector column {column} expected centroid type {centroid_type}",
            centroids.value_type()
        )));
    }
    let centroids = centroids.clone();
    let inline = bounded_vector_scan_batch_bytes().is_some();
    super::run_cpu_bounded(inline, move || {
        if utils::filter_finite_training_data(centroids)?.len() != count {
            return Err(Error::invalid_input(format!(
                "IVF model must contain {count} finite, non-null centroids"
            )));
        }
        Ok(())
    })
    .await
}

pub(super) fn validate_target_size(target: usize) -> Result<()> {
    if target == 0
        || target.checked_mul(MAX_PARTITION_SIZE_FACTOR).is_none()
        || target.checked_mul(MIN_PARTITION_SIZE_PERCENT).is_none()
    {
        return Err(Error::invalid_input(format!(
            "target_partition_size {target} must be positive and support split/join threshold multiplication"
        )));
    }
    Ok(())
}

fn row_ids(batch: &RecordBatch) -> Result<&UInt64Array> {
    let ids = batch
        .column_by_name(ROW_ID)
        .and_then(|ids| ids.as_primitive_opt::<UInt64Type>())
        .ok_or_else(|| Error::invalid_input("IVF input must contain a UInt64 _rowid column"))?;
    if ids.null_count() != 0 {
        return Err(Error::invalid_input(
            "IVF input _rowid must not contain nulls",
        ));
    }
    Ok(ids)
}

fn partition_scan_concurrency(dataset: &Dataset, sources: &[ExistingIndex]) -> usize {
    if bounded_vector_scan_batch_bytes().is_some()
        || sources
            .iter()
            .any(|source| !source.index.supports_row_id_only_partition_reader())
    {
        return 1;
    }
    sources
        .iter()
        .filter_map(|source| {
            source
                .coverage
                .as_deref()
                .map(|coverage| coverage.dataset.table_state.storage.io_parallelism())
        })
        .fold(dataset.table_state.storage.io_parallelism(), usize::min)
        .max(1)
}

async fn resolve_source_filters<'a>(
    sources: &'a [ExistingIndex],
    needed: &[bool],
) -> Result<Vec<Option<&'a OldIndexDataFilter>>> {
    let mut filters = Vec::with_capacity(sources.len());
    for (source, &needed) in sources.iter().zip(needed) {
        let filter = if needed {
            source.old_data_filter().await?
        } else {
            None
        };
        filters.push(filter);
    }
    Ok(filters)
}

async fn scan_partition_row_ids(
    source: &ExistingIndex,
    partition: usize,
    filter: Option<&OldIndexDataFilter>,
) -> Result<RoaringTreemap> {
    let mut ids = RoaringTreemap::new();
    let mut batches = source
        .index
        .partition_reader(partition, false, &NoOpMetricsCollector)
        .await?;
    while let Some(batch) = batches.try_next().await? {
        let batch_ids = row_ids(&batch)?;
        if let Some(filter) = filter {
            let keep = filter.filter_row_ids(batch_ids);
            ids.extend(
                batch_ids
                    .values()
                    .iter()
                    .zip(keep.values())
                    .filter_map(|(id, keep)| keep.then_some(*id)),
            );
        } else {
            ids.extend(batch_ids.values().iter().copied());
        }
    }
    Ok(ids)
}

pub(super) async fn for_each_partition_row_ids(
    sources: &[ExistingIndex],
    partitions: &[usize],
    concurrency: usize,
    mut on_ids: impl FnMut(usize, usize, RoaringTreemap),
) -> Result<()> {
    let mut needed = vec![false; sources.len()];
    for &partition in partitions {
        for (source_idx, source) in sources.iter().enumerate() {
            if partition < source.index.ivf_model().num_partitions() {
                needed[source_idx] = true;
            }
        }
    }
    let filters = resolve_source_filters(sources, &needed).await?;
    let mut part_idx = 0usize;
    let mut source_idx = 0usize;
    let tasks = std::iter::from_fn(move || {
        while part_idx < partitions.len() {
            let partition = partitions[part_idx];
            while source_idx < sources.len() {
                let current_source = source_idx;
                source_idx += 1;
                if partition < sources[current_source].index.ivf_model().num_partitions() {
                    return Some((part_idx, partition, current_source));
                }
            }
            part_idx += 1;
            source_idx = 0;
        }
        None
    });
    let mut scanned = stream::iter(tasks.map(|(part_idx, partition, source_idx)| {
        let source = &sources[source_idx];
        let filter = filters[source_idx];
        async move {
            let ids = scan_partition_row_ids(source, partition, filter).await?;
            Ok::<_, Error>((part_idx, source_idx, ids))
        }
    }))
    .buffered(concurrency.max(1));
    while let Some((part_idx, source_idx, ids)) = scanned.try_next().await? {
        on_ids(part_idx, source_idx, ids);
    }
    Ok(())
}

/// Spill the sampled new rows once. Each partition gets a range selection into
/// the same spill, so training does not rescan all unindexed vectors per split.
async fn sample_new_vectors(
    dataset: &Dataset,
    input: &RawVectorSource,
    samples: &[RoaringTreemap],
) -> Result<Vec<RawReplay>> {
    let mut owners: HashMap<u64, Vec<usize>> = HashMap::new();
    for (partition, ids) in samples.iter().enumerate() {
        for id in ids {
            owners.entry(id).or_default().push(partition);
        }
    }
    let ranges = Arc::new(Mutex::new(vec![Vec::new(); samples.len()]));
    let selected_ranges = ranges.clone();
    let mut batch_index = 0usize;
    let stream = input
        .open()
        .await?
        .try_filter_map(move |batch| {
            let result = (|| {
                let ids = row_ids(&batch)?;
                let mut partitions = RoaringBitmap::new();
                let keep = BooleanArray::from_iter(ids.values().iter().map(|id| {
                    let selected = owners.get(id);
                    if let Some(selected) = selected {
                        partitions.extend(selected.iter().map(|p| *p as u32));
                    }
                    Some(selected.is_some())
                }));
                if keep.true_count() == 0 {
                    return Ok(None);
                }
                let mut ranges = selected_ranges
                    .lock()
                    .map_err(|_| Error::internal("IVF sample range lock poisoned"))?;
                for partition in partitions {
                    ranges[partition as usize].push(batch_index);
                }
                batch_index += 1;
                Ok(Some(arrow::compute::filter_record_batch(&batch, &keep)?))
            })();
            futures::future::ready(result)
        })
        .boxed();
    let replay = RecordingInput::new(stream)
        .finish(dataset.session().spill_store())
        .await?;
    let ranges = ranges
        .lock()
        .map_err(|_| Error::internal("IVF sample range lock poisoned"))?;
    ranges
        .iter()
        .map(|indices| replay.select(indices))
        .collect()
}

const SPLIT_SAMPLE_RESERVOIR_SEED: u64 = 0x0045_0953_504c_4954;

struct FlatVectorReservoir {
    item_field: Arc<Field>,
    value_data_type: DataType,
    dim: usize,
    elem_width: usize,
    vector_bytes: usize,
    limit: usize,
    bytes: arrow_buffer::MutableBuffer,
    nulls: Option<Vec<bool>>,
    child_nulls: Option<Vec<bool>>,
}

impl FlatVectorReservoir {
    fn from_initial(initial: &[ArrayRef], limit: usize) -> Result<Self> {
        let first = initial
            .first()
            .and_then(|arr| arr.as_fixed_size_list_opt())
            .ok_or_else(|| Error::internal("IVF split sample must be a FixedSizeListArray"))?;
        let DataType::FixedSizeList(item_field, dim) = first.data_type() else {
            return Err(Error::internal(
                "IVF split sample must have FixedSizeList data type",
            ));
        };
        let dim = usize::try_from(*dim)
            .map_err(|_| Error::invalid_input(format!("invalid vector dimension {dim}")))?;
        let value_data_type = first.values().data_type().clone();
        let elem_width = value_data_type.primitive_width().ok_or_else(|| {
            Error::invalid_input(format!("unsupported vector element type {value_data_type}"))
        })?;
        let vector_bytes = dim
            .checked_mul(elem_width)
            .ok_or_else(|| Error::invalid_input("IVF split sample vector byte width overflow"))?;
        let total_bytes = limit
            .checked_mul(vector_bytes)
            .ok_or_else(|| Error::invalid_input("IVF split sample buffer size overflow"))?;
        let mut reservoir = Self {
            item_field: item_field.clone(),
            value_data_type,
            dim,
            elem_width,
            vector_bytes,
            limit,
            bytes: arrow_buffer::MutableBuffer::from_len_zeroed(total_bytes),
            nulls: None,
            child_nulls: None,
        };
        let mut slot = 0usize;
        for part in initial {
            let fsl = part.as_fixed_size_list();
            for row in 0..fsl.len() {
                reservoir.copy_vector(slot, fsl, row);
                slot += 1;
            }
        }
        debug_assert_eq!(slot, limit);
        Ok(reservoir)
    }

    fn copy_vector(&mut self, slot: usize, src: &FixedSizeListArray, src_idx: usize) {
        let dst_start = slot * self.vector_bytes;
        let dst_end = dst_start + self.vector_bytes;
        if src.is_null(src_idx) {
            let nulls = self.nulls.get_or_insert_with(|| vec![true; self.limit]);
            nulls[slot] = false;
            self.bytes.as_slice_mut()[dst_start..dst_end].fill(0);
            if let Some(child_nulls) = &mut self.child_nulls {
                child_nulls[slot * self.dim..(slot + 1) * self.dim].fill(true);
            }
            return;
        }
        if let Some(nulls) = &mut self.nulls {
            nulls[slot] = true;
        }
        let values = src.values();
        let values_data = values.to_data();
        let src_buf = values_data.buffers()[0].as_slice();
        let elem_start = values_data.offset() + src_idx * self.dim;
        let byte_start = elem_start * self.elem_width;
        self.bytes.as_slice_mut()[dst_start..dst_end]
            .copy_from_slice(&src_buf[byte_start..byte_start + self.vector_bytes]);
        if values.null_count() > 0 {
            let child_nulls = self
                .child_nulls
                .get_or_insert_with(|| vec![true; self.limit * self.dim]);
            let src_elem_start = src_idx * self.dim;
            let dst_elem_start = slot * self.dim;
            for d in 0..self.dim {
                child_nulls[dst_elem_start + d] = values.is_valid(src_elem_start + d);
            }
        } else if let Some(child_nulls) = &mut self.child_nulls {
            child_nulls[slot * self.dim..(slot + 1) * self.dim].fill(true);
        }
    }

    fn finish(self) -> Result<FixedSizeListArray> {
        let buffer: arrow_buffer::Buffer = self.bytes.into();
        let has_child_nulls = self.child_nulls.is_some();
        let mut values_builder = arrow::array::ArrayData::builder(self.value_data_type)
            .len(self.limit * self.dim)
            .add_buffer(buffer);
        if let Some(child_nulls) = self.child_nulls {
            values_builder =
                values_builder.nulls(Some(arrow_buffer::NullBuffer::from(child_nulls)));
        } else {
            values_builder = values_builder.null_count(0);
        }
        let values = arrow_array::make_array(values_builder.build()?);
        let nulls = self.nulls.map(arrow_buffer::NullBuffer::from);
        let item_field = if has_child_nulls && !self.item_field.is_nullable() {
            Arc::new(self.item_field.as_ref().clone().with_nullable(true))
        } else {
            self.item_field
        };
        Ok(FixedSizeListArray::try_new(
            item_field,
            self.dim as i32,
            values,
            nulls,
        )?)
    }
}

enum ReservoirStorage {
    Initial(Vec<ArrayRef>),
    Flat(FlatVectorReservoir),
}

struct BoundedVectorReservoir {
    max_vectors: Option<usize>,
    storage: ReservoirStorage,
    seen: usize,
    rng: rand::rngs::StdRng,
}

impl BoundedVectorReservoir {
    fn new(max_vectors: Option<usize>) -> Self {
        use rand::SeedableRng;
        Self {
            max_vectors: max_vectors.map(|limit| limit.max(1)),
            storage: ReservoirStorage::Initial(Vec::new()),
            seen: 0,
            rng: rand::rngs::StdRng::seed_from_u64(SPLIT_SAMPLE_RESERVOIR_SEED),
        }
    }

    fn push(&mut self, array: ArrayRef) -> Result<()> {
        use rand::Rng;

        if array.is_empty() {
            return Ok(());
        }
        let Some(limit) = self.max_vectors else {
            self.seen += array.len();
            if let ReservoirStorage::Initial(initial) = &mut self.storage {
                initial.push(array);
            }
            return Ok(());
        };
        if let ReservoirStorage::Initial(initial) = &mut self.storage
            && self.seen + array.len() <= limit
        {
            self.seen += array.len();
            initial.push(array);
            return Ok(());
        }

        let tail = if matches!(self.storage, ReservoirStorage::Initial(_)) {
            let ReservoirStorage::Initial(mut initial) =
                std::mem::replace(&mut self.storage, ReservoirStorage::Initial(Vec::new()))
            else {
                unreachable!()
            };
            let take_initial = limit - self.seen;
            if take_initial > 0 {
                initial.push(array.slice(0, take_initial));
            }
            self.storage =
                ReservoirStorage::Flat(FlatVectorReservoir::from_initial(&initial, limit)?);
            self.seen = limit;
            array.slice(take_initial, array.len() - take_initial)
        } else {
            array
        };

        if tail.is_empty() {
            return Ok(());
        }

        let ReservoirStorage::Flat(flat) = &mut self.storage else {
            unreachable!()
        };
        let tail_fsl = tail.as_fixed_size_list();
        for src_idx in 0..tail_fsl.len() {
            self.seen += 1;
            let slot = self.rng.random_range(0..self.seen);
            if slot < limit {
                flat.copy_vector(slot, tail_fsl, src_idx);
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<Option<FixedSizeListArray>> {
        match self.storage {
            ReservoirStorage::Flat(flat) => Ok(Some(flat.finish()?)),
            ReservoirStorage::Initial(initial) => {
                if initial.is_empty() {
                    return Ok(None);
                }
                let arrays = initial
                    .iter()
                    .map(|array| array.as_ref())
                    .collect::<Vec<_>>();
                let vectors = arrow::compute::concat(&arrays)?;
                Ok(Some(vectors.as_fixed_size_list().clone()))
            }
        }
    }
}

async fn sample_vectors(
    dataset: &Dataset,
    column: &str,
    mut ids: RoaringTreemap,
    new_sample: RawReplay,
    max_sample_vectors: Option<usize>,
    address_domain: bool,
) -> Result<Option<FixedSizeListArray>> {
    let selected = ids.clone();
    let mut reservoir = BoundedVectorReservoir::new(max_sample_vectors);
    let mut input = new_sample.open().await?;
    while let Some(batch) = input.try_next().await? {
        let batch_ids = row_ids(&batch)?;
        let keep = BooleanArray::from_iter(batch_ids.values().iter().map(|id| {
            ids.remove(*id);
            Some(selected.contains(*id))
        }));
        let batch = arrow::compute::filter_record_batch(&batch, &keep)?;
        if batch.num_rows() > 0 {
            let batch = Flatten::new(column).transform(&batch)?;
            reservoir.push(utils::get_column_from_batch(&batch, column)?)?;
        }
    }
    if !ids.is_empty() {
        let field = dataset
            .schema()
            .field(column)
            .ok_or_else(|| Error::invalid_input(format!("column {column} not found")))?;
        let constrained_bytes = bounded_vector_scan_batch_bytes();
        let batch_bytes = constrained_bytes.unwrap_or(RAW_VECTOR_FETCH_BYTES);
        let is_multivector = matches!(field.data_type(), DataType::List(_));
        let arrow_field = Field::from(field);
        let dimension = utils::get_vector_dim(dataset.schema(), column)?;
        let max_rows = if constrained_bytes.is_some() {
            if is_multivector {
                1
            } else {
                let row_bytes = dimension
                    .saturating_mul(vector_field_element_width(&arrow_field))
                    .saturating_add(size_of::<u64>());
                (batch_bytes / row_bytes.max(1)).clamp(1, 1024)
            }
        } else {
            u32::MAX as usize
        };
        let (rows_per_fetch, default_prefetch) =
            raw_vector_fetch_shape(is_multivector, dimension, &arrow_field, max_rows);
        let prefetch = if constrained_bytes.is_some() {
            1
        } else {
            default_prefetch
        };
        let old = fetch_selected_vectors_stream(
            dataset,
            column,
            &ids,
            rows_per_fetch,
            prefetch,
            address_domain,
        )
        .await?;
        let mut old = bound_raw_input(old, column, batch_bytes);
        while let Some(batch) = old.try_next().await? {
            let batch = Flatten::new(column).transform(&batch)?;
            reservoir.push(utils::get_column_from_batch(&batch, column)?)?;
        }
    }
    reservoir.finish()
}

/// Default upper bound on total sampled vectors per coalesced dataset-sampling
/// group when RAM is not cgroup-constrained. Keeps `owners` maps and live
/// reservoirs bounded even across thousands of simultaneous splits while
/// preserving single-scan coalescing for typical multi-split workloads.
const DEFAULT_SPLIT_SAMPLE_GROUP_VECTORS: usize = 262_144;

/// Pack dataset-backed splits into RAM-bounded reservoir groups so aggregate
/// expanded vectors across live reservoirs stay within `max_sample_vectors`
/// (or `DEFAULT_SPLIT_SAMPLE_GROUP_VECTORS` when unconstrained).
///
/// Multivector rows expand into arbitrarily many sub-vectors per row ID, so
/// multivector splits are never grouped simultaneously (1 live reservoir at a time).
pub(super) fn plan_split_sample_groups(
    sample_lens: &[usize],
    is_multivector: bool,
    max_sample_vectors: Option<usize>,
) -> Vec<std::ops::Range<usize>> {
    if is_multivector {
        return (0..sample_lens.len()).map(|i| i..i + 1).collect();
    }
    let group_limit = max_sample_vectors.unwrap_or(DEFAULT_SPLIT_SAMPLE_GROUP_VECTORS);
    let mut groups = Vec::new();
    let mut start = 0usize;
    while start < sample_lens.len() {
        let mut end = start + 1;
        let mut group_vectors = sample_lens[start];
        while end < sample_lens.len() {
            let next_vecs = sample_lens[end];
            if group_vectors.saturating_add(next_vecs) > group_limit {
                break;
            }
            group_vectors = group_vectors.saturating_add(next_vecs);
            end += 1;
        }
        groups.push(start..end);
        start = end;
    }
    groups
}

/// Dedicated single-thread runner for large split-sample `concat` + K-means
/// allocations under tight (`<= 2 GiB`) memory limits. Running all split
/// training allocations and frees on one OS thread confines glibc's dynamic
/// `mmap_threshold` / arena retention to a single arena instead of dozens of
/// Tokio worker arenas.
struct SingleThreadCpuRunner {
    tx: std::sync::mpsc::SyncSender<Box<dyn FnOnce() + Send + 'static>>,
    guard: Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
}

impl SingleThreadCpuRunner {
    fn spawn(guard: Option<Arc<tokio::sync::OwnedSemaphorePermit>>) -> Result<Self> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Box<dyn FnOnce() + Send + 'static>>(1);
        std::thread::Builder::new()
            .name("lance-ivf-split-cpu".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    job();
                }
            })
            .map_err(|e| Error::internal(format!("failed to spawn split CPU thread: {e}")))?;
        Ok(Self { tx, guard })
    }

    async fn run<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce() -> Result<T> + Send + 'static,
        T: Send + 'static,
    {
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let job_guard = self.guard.clone();
        self.tx
            .send(Box::new(move || {
                // Bind `_guard` first so LIFO drop order releases memory
                // admission strictly AFTER `f()` and any undelivered return
                // value (when the async caller was cancelled) are dropped.
                let _guard = job_guard;
                let result = f();
                let _ = done_tx.send(result);
            }))
            .map_err(|_| Error::internal("IVF split CPU thread terminated unexpectedly"))?;
        done_rx
            .await
            .map_err(|_| Error::internal("IVF split CPU task cancelled unexpectedly"))?
    }
}

fn finish_split_reservoirs(
    new_reservoirs: Vec<BoundedVectorReservoir>,
    old_reservoirs: Vec<BoundedVectorReservoir>,
    per_split_old_row_ids: Vec<Vec<u64>>,
) -> Result<Vec<Option<FixedSizeListArray>>> {
    new_reservoirs
        .into_iter()
        .zip(old_reservoirs)
        .zip(per_split_old_row_ids)
        .map(|((new_res, old_res), old_ids)| {
            let new_arr = new_res.finish()?;
            let old_arr = match old_res.finish()? {
                Some(o)
                    if old_ids.len() == o.len() && !old_ids.windows(2).all(|w| w[0] <= w[1]) =>
                {
                    let mut order: Vec<u32> = (0..old_ids.len() as u32).collect();
                    order.sort_by_key(|&i| old_ids[i as usize]);
                    Some(
                        arrow::compute::take(&o, &UInt32Array::from(order), None)?
                            .as_fixed_size_list()
                            .clone(),
                    )
                }
                other => other,
            };
            match (new_arr, old_arr) {
                (Some(n), Some(o)) => {
                    let combined = arrow::compute::concat(&[&n as &dyn Array, &o as &dyn Array])?;
                    Ok(Some(combined.as_fixed_size_list().clone()))
                }
                (Some(n), None) => Ok(Some(n)),
                (None, Some(o)) => Ok(Some(o)),
                (None, None) => Ok(None),
            }
        })
        .collect()
}

/// Sample one RAM-bounded group of splits from `dataset` in a single coalesced
/// sequential scan (`0 B` temp disk), routing each fetched row into its split's
/// `BoundedVectorReservoir` while enforcing an aggregate cap `<= max_sample_vectors`.
///
/// When `new_split_samples` is provided, vectors whose row ID belongs to
/// `new_split_samples[i]` are emitted ahead of existing (`old`) vectors for
/// split `i`, matching `sample_vectors`'s exact `[new..., old...]` ordering for
/// seeded K-means without extra S3 reads or temp-disk spill.
#[cfg(test)]
pub(super) async fn sample_vectors_batch_from_dataset(
    dataset: &Dataset,
    column: &str,
    split_samples: &[RoaringTreemap],
    new_split_samples: Option<&[RoaringTreemap]>,
    max_sample_vectors: Option<usize>,
    address_domain: bool,
) -> Result<Vec<Option<FixedSizeListArray>>> {
    sample_vectors_batch_from_dataset_with_runner(
        dataset,
        column,
        split_samples,
        new_split_samples,
        max_sample_vectors,
        address_domain,
        None,
    )
    .await
}

async fn sample_vectors_batch_from_dataset_with_runner(
    dataset: &Dataset,
    column: &str,
    split_samples: &[RoaringTreemap],
    new_split_samples: Option<&[RoaringTreemap]>,
    max_sample_vectors: Option<usize>,
    address_domain: bool,
    cpu_runner: Option<&SingleThreadCpuRunner>,
) -> Result<Vec<Option<FixedSizeListArray>>> {
    if split_samples.is_empty() {
        return Ok(Vec::new());
    }
    let has_new_ordering =
        new_split_samples.is_some_and(|new_sets| new_sets.iter().any(|ids| !ids.is_empty()));
    if split_samples.len() == 1 && !has_new_ordering {
        let one = sample_vectors(
            dataset,
            column,
            split_samples[0].clone(),
            RawReplay::empty(),
            max_sample_vectors,
            address_domain,
        )
        .await?;
        return Ok(vec![one]);
    }

    let mut union_ids = RoaringTreemap::new();
    let total_entries: usize = split_samples.iter().map(|ids| ids.len() as usize).sum();
    // Map each sampled row ID to `(split_idx, is_new)` pairs.
    let mut owners: HashMap<u64, Vec<(usize, bool)>> = HashMap::with_capacity(total_entries);
    for (local_idx, ids) in split_samples.iter().enumerate() {
        let new_ids = new_split_samples.and_then(|s| s.get(local_idx));
        union_ids |= ids;
        for id in ids.iter() {
            let is_new = new_ids.is_some_and(|n| n.contains(id));
            owners.entry(id).or_default().push((local_idx, is_new));
        }
    }
    if union_ids.is_empty() {
        return Ok(vec![None; split_samples.len()]);
    }

    let field = dataset
        .schema()
        .field(column)
        .ok_or_else(|| Error::invalid_input(format!("column {column} not found")))?;
    let constrained_bytes = bounded_vector_scan_batch_bytes();
    let trim_heap = is_constrained_heap_limit();
    let batch_bytes = constrained_bytes.unwrap_or(RAW_VECTOR_FETCH_BYTES);
    let is_multivector = matches!(field.data_type(), DataType::List(_));
    let arrow_field = Field::from(field);
    let dimension = utils::get_vector_dim(dataset.schema(), column)?;
    let max_rows = if constrained_bytes.is_some() {
        if is_multivector {
            1
        } else {
            let row_bytes = dimension
                .saturating_mul(vector_field_element_width(&arrow_field))
                .saturating_add(size_of::<u64>());
            (batch_bytes / row_bytes.max(1)).clamp(1, 1024)
        }
    } else {
        u32::MAX as usize
    };
    let (rows_per_fetch, default_prefetch) =
        raw_vector_fetch_shape(is_multivector, dimension, &arrow_field, max_rows);
    let prefetch = if constrained_bytes.is_some() {
        1
    } else {
        default_prefetch
    };

    let raw = fetch_selected_vectors_stream(
        dataset,
        column,
        &union_ids,
        rows_per_fetch,
        prefetch,
        address_domain,
    )
    .await?;
    let mut bounded = bound_raw_input(raw, column, batch_bytes);
    // Enforce strict aggregate expanded-vector budget across all live reservoirs:
    // - For single-vector rows, allocate each split its exact row count capped by
    //   remaining aggregate budget (or equal shares if called directly with sum > limit).
    // - For multivector rows, callers pass singleton groups; defensively divide
    //   `limit` evenly across splits if ever invoked directly with `len > 1`.
    // - When a split has both `new` and `old` ids, partition its cap cleanly across
    //   `new_reservoirs[i]` and `old_reservoirs[i]` so aggregate live vectors never
    //   exceed `per_split_caps[i]`.
    let per_split_caps: Vec<Option<usize>> = match max_sample_vectors {
        None => vec![None; split_samples.len()],
        Some(limit) => {
            if is_multivector || total_entries > limit {
                let base = (limit / split_samples.len()).max(1);
                let mut rem = limit.saturating_sub(base * split_samples.len());
                (0..split_samples.len())
                    .map(|_| {
                        let extra = usize::from(rem > 0);
                        rem = rem.saturating_sub(extra);
                        Some(base + extra)
                    })
                    .collect()
            } else {
                split_samples
                    .iter()
                    .map(|ids| Some((ids.len() as usize).max(1)))
                    .collect()
            }
        }
    };
    let mut new_reservoirs: Vec<BoundedVectorReservoir> = Vec::with_capacity(split_samples.len());
    let mut old_reservoirs: Vec<BoundedVectorReservoir> = Vec::with_capacity(split_samples.len());
    let mut old_caps: Vec<Option<usize>> = Vec::with_capacity(split_samples.len());
    for (s_idx, cap) in per_split_caps.into_iter().enumerate() {
        let total = split_samples[s_idx].len() as usize;
        let new_cnt = new_split_samples
            .and_then(|s| s.get(s_idx))
            .map_or(0, |n| n.len() as usize);
        let old_cnt = total.saturating_sub(new_cnt);
        let (new_cap, old_cap) = match cap {
            None => (None, None),
            Some(c) if new_cnt == 0 => (Some(0), Some(c)),
            Some(c) if old_cnt == 0 => (Some(c), Some(0)),
            Some(c) if !is_multivector => {
                let nc = new_cnt.min(c);
                (Some(nc), Some(c.saturating_sub(nc)))
            }
            Some(c) => {
                let nc = ((c as u128 * new_cnt as u128) / (total.max(1) as u128))
                    .clamp(1, c as u128) as usize;
                (Some(nc), Some(c.saturating_sub(nc)))
            }
        };
        new_reservoirs.push(BoundedVectorReservoir::new(new_cap));
        old_reservoirs.push(BoundedVectorReservoir::new(old_cap));
        old_caps.push(old_cap);
    }
    let mut per_split_new_indices: Vec<Vec<u32>> = vec![Vec::new(); split_samples.len()];
    let mut per_split_old_indices: Vec<Vec<u32>> = vec![Vec::new(); split_samples.len()];
    // Track `old` row IDs per split so when `fetch_selected_vectors_stream` scans
    // across fragments whose stable row IDs are non-monotonic (e.g. `UpdateBuilder`),
    // `old` vectors are restored to ascending `_rowid` order matching `take_rows`.
    let mut per_split_old_row_ids: Vec<Vec<u64>> = vec![Vec::new(); split_samples.len()];
    let mut processed_bytes = 0usize;

    while let Some(batch) = bounded.try_next().await? {
        if batch.num_rows() == 0 {
            continue;
        }
        let batch_mem = if trim_heap {
            batch.get_array_memory_size()
        } else {
            0
        };
        let flat = Flatten::new(column).transform(&batch)?;
        let ids = row_ids(&flat)?;
        let vectors = utils::get_column_from_batch(&flat, column)?;
        for indices in &mut per_split_new_indices {
            indices.clear();
        }
        for indices in &mut per_split_old_indices {
            indices.clear();
        }
        for (row_idx, id) in ids.values().iter().enumerate() {
            if let Some(split_entries) = owners.get(id) {
                for &(s_idx, is_new) in split_entries {
                    if is_new {
                        per_split_new_indices[s_idx].push(row_idx as u32);
                    } else {
                        per_split_old_indices[s_idx].push(row_idx as u32);
                        if old_caps[s_idx]
                            .is_none_or(|cap| per_split_old_row_ids[s_idx].len() <= cap)
                        {
                            per_split_old_row_ids[s_idx].push(*id);
                        }
                    }
                }
            }
        }
        for (s_idx, indices) in per_split_new_indices.iter().enumerate() {
            if indices.is_empty() {
                continue;
            }
            let taken = if indices.len() == flat.num_rows() {
                vectors.clone()
            } else {
                arrow::compute::take(vectors.as_ref(), &UInt32Array::from(indices.clone()), None)?
            };
            new_reservoirs[s_idx].push(taken)?;
        }
        for (s_idx, indices) in per_split_old_indices.iter().enumerate() {
            if indices.is_empty() {
                continue;
            }
            let taken = if indices.len() == flat.num_rows() {
                vectors.clone()
            } else {
                arrow::compute::take(vectors.as_ref(), &UInt32Array::from(indices.clone()), None)?
            };
            old_reservoirs[s_idx].push(taken)?;
        }
        if trim_heap {
            processed_bytes = processed_bytes.saturating_add(batch_mem);
            if processed_bytes >= CONSTRAINED_HEAP_TRIM_INTERVAL_BYTES {
                processed_bytes = 0;
                lance_core::memory::trim_glibc_heap();
            }
        }
    }

    if let Some(runner) = cpu_runner {
        runner
            .run(move || {
                finish_split_reservoirs(new_reservoirs, old_reservoirs, per_split_old_row_ids)
            })
            .await
    } else {
        finish_split_reservoirs(new_reservoirs, old_reservoirs, per_split_old_row_ids)
    }
}

pub(super) fn train_split_centroids<T: ArrowPrimitiveType>(
    vectors: FixedSizeListArray,
    split: PartitionSplit,
    ivf: &IvfModel,
    distance_type: DistanceType,
    f32_l2: F32L2Kernel,
) -> Result<Option<Vec<ArrayRef>>>
where
    T::Native: Dot + L2 + Normalize,
    PrimitiveArray<T>: From<Vec<T::Native>>,
{
    let ways = split.ways.min(vectors.len());
    if ways < 2 {
        return Ok(None);
    }

    let dimension = infer_vector_dim(vectors.data_type())?;
    let (normalized_dist_type, normalized_vectors) = match distance_type {
        DistanceType::Cosine => {
            let vectors = normalize_fsl(&vectors)?;
            (DistanceType::L2, vectors)
        }
        _ => (distance_type, vectors),
    };
    // Seeded per partition so a rerun trains the same split.
    let params =
        KMeansParams::new(None, 50, 1, normalized_dist_type).with_seed(split.partition as u64);
    let values = normalized_vectors.values().as_primitive::<T>();
    let kmeans = match lance_index::vector::kmeans::train_kmeans_with_l2::<T>(
        values,
        params.clone(),
        dimension,
        ways,
        SPLIT_SAMPLE_RATE,
        f32_l2,
    ) {
        Ok(kmeans) => kmeans,
        Err(err) => {
            // Above 256 ways the trainer goes hierarchical, which refuses a
            // sample with fewer distinct rows than pieces rather than return
            // fewer centroids. Flat k-means leaves the surplus centroids
            // empty instead, and those are dropped below, so the partition
            // still splits as far as its distinct rows allow.
            log::info!(
                "retrying the {ways}-way split of partition {} with flat k-means: {err}",
                split.partition
            );
            lance_index::vector::kmeans::train_kmeans_with_l2::<T>(
                values,
                params.with_hierarchical_k(1),
                dimension,
                ways,
                SPLIT_SAMPLE_RATE,
                f32_l2,
            )?
        }
    };

    let c0 = ivf
        .centroid(split.partition)
        .ok_or(Error::invalid_input("original centroid not found"))?;
    let (_, neighbor_centroids) =
        select_reassign_candidates_impl(distance_type, ivf, split.partition, &c0, &HashSet::new())?;
    // Assign against both groups together so a near tie takes the same
    // reassignment path as the shuffle. Put neighbors first so an exact tie
    // cannot be the only sample supporting a proposed centroid.
    let candidates = arrow::compute::concat(&[
        neighbor_centroids.values().as_ref(),
        kmeans.centroids.as_ref(),
    ])?;
    let candidates = FixedSizeListArray::try_new_from_values(candidates, dimension as i32)?;
    let (membership, _) = lance_index::vector::kmeans::compute_partitions_arrow_array_with_l2(
        &candidates,
        &normalized_vectors,
        normalized_dist_type,
        f32_l2,
    )?;
    let mut attracts_rows = vec![false; ways];
    for winner in membership.into_iter().flatten() {
        if let Some(proposal) = (winner as usize).checked_sub(neighbor_centroids.len()) {
            attracts_rows[proposal] = true;
        }
    }
    let centroids: Vec<ArrayRef> = (0..ways)
        .filter(|&i| attracts_rows[i])
        .map(|i| kmeans.centroids.slice(i * dimension, dimension))
        .collect();
    if centroids.len() < 2 {
        log::warn!(
            "partition {} is oversized but its sampled rows are too alike to split; leaving it as is",
            split.partition
        );
        return Ok(None);
    }
    Ok(Some(centroids))
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::types::Int8Type;
    use arrow_array::{Float32Array, Int8Array, RecordBatchIterator};

    #[rstest::rstest]
    #[case::split_precedes_join(false)]
    #[case::degenerate_split_allows_join(true)]
    #[tokio::test]
    async fn split_result_selects_the_join_boundary(#[case] duplicates: bool) -> Result<()> {
        let mut values = (0..17)
            .map(|value| if duplicates { 0.0 } else { value as f32 })
            .collect::<Vec<_>>();
        values.push(200.0);
        let vectors = FixedSizeListArray::try_new_from_values(Float32Array::from(values), 1)?;
        let batch = RecordBatch::try_from_iter([("vec", Arc::new(vectors) as ArrayRef)])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await?;
        let model = IvfModel::new(
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0., 100., 200.]), 1)?,
            None,
        );
        let raw = RawVectorSource::dataset(
            Arc::new(dataset.clone()),
            "vec".into(),
            None,
            true,
            false,
            None,
        );
        let (updated, result) = update_ivf(
            &dataset,
            "vec",
            DistanceType::L2,
            &model,
            &[],
            &raw,
            4,
            F32L2Kernel::Standard,
            true,
            None,
        )
        .await?;
        if duplicates {
            assert!(matches!(result, IvfUpdate::Join(_)));
            assert_eq!(updated.num_partitions(), 2);
            assert_eq!(result.old_partition_ids(2), vec![Some(0), Some(2)]);
        } else {
            assert!(matches!(result, IvfUpdate::Split { .. }));
            assert_eq!(updated.num_partitions(), 7);
        }
        Ok(())
    }

    #[rstest::rstest]
    #[case::float16(DataType::Float16, DistanceType::L2)]
    #[case::float32(DataType::Float32, DistanceType::L2)]
    #[case::float64(DataType::Float64, DistanceType::L2)]
    #[case::int8_l2(DataType::Int8, DistanceType::L2)]
    #[case::int8_dot(DataType::Int8, DistanceType::Dot)]
    #[case::cosine(DataType::Float32, DistanceType::Cosine)]
    #[case::cosine_float64(DataType::Float64, DistanceType::Cosine)]
    #[case::dot(DataType::Float32, DistanceType::Dot)]
    #[case::dot_float64(DataType::Float64, DistanceType::Dot)]
    #[case::binary(DataType::UInt8, DistanceType::Hamming)]
    #[tokio::test]
    async fn repartition_preserves_vector_type_and_metric(
        #[case] element_type: DataType,
        #[case] metric: DistanceType,
        #[values(false, true)] join: bool,
    ) -> Result<()> {
        let (dimension, values, centers) = if join {
            if metric == DistanceType::Hamming {
                (1, vec![0., 255., 255., 255., 255., 255.], vec![0., 255.])
            } else if metric == DistanceType::Dot {
                (
                    2,
                    [-1., 1., 1., 1., 1., 1.]
                        .into_iter()
                        .flat_map(|x| [x, 0.])
                        .collect(),
                    vec![0.5, 0., 100., 0.],
                )
            } else {
                (
                    2,
                    [2., -2., -2., -2., -2., -2.]
                        .into_iter()
                        .flat_map(|x| [x, 0.])
                        .collect(),
                    vec![1., 0., -1., 0.],
                )
            }
        } else if metric == DistanceType::Hamming {
            (1, vec![0., 1., 2., 4., 8., 16.], vec![0., 255.])
        } else {
            let values = if element_type == DataType::Int8 {
                // Six distinct Int8 points with equal norm (65.0) in the first
                // quadrant so every point strictly wins its own centroid under
                // both L2 and Dot.
                vec![65., 0., 63., 16., 60., 25., 56., 33., 52., 39., 39., 52.]
            } else {
                (0..6)
                    .flat_map(|row| {
                        let angle = row as f32 * 0.2;
                        [angle.cos(), angle.sin()]
                    })
                    .collect()
            };
            let centers = if metric == DistanceType::Dot {
                // Dot assigns these vectors to the large positive centroid;
                // L2 would assign them to the small one instead.
                vec![0.5, 0., 100., 0.]
            } else {
                vec![1., 0., -1., 0.]
            };
            (2, values, centers)
        };
        let centroid_type = if element_type == DataType::Int8 {
            DataType::Float32
        } else {
            element_type.clone()
        };
        let make_vectors = |values, data_type: &DataType| -> Result<FixedSizeListArray> {
            let values = arrow::compute::cast(&Float32Array::from(values), data_type)?;
            Ok(FixedSizeListArray::try_new(
                Arc::new(Field::new("item", data_type.clone(), true)),
                dimension,
                values,
                None,
            )?)
        };
        let batch = RecordBatch::try_from_iter([(
            "vec",
            Arc::new(make_vectors(values, &element_type)?) as ArrayRef,
        )])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await?;
        let model = IvfModel::new(make_vectors(centers, &centroid_type)?, None);
        validate_reference(&dataset, "vec", &model).await?;
        let raw = RawVectorSource::dataset(
            Arc::new(dataset.clone()),
            "vec".into(),
            None,
            true,
            false,
            None,
        );
        let (updated, result) = update_ivf(
            &dataset,
            "vec",
            metric,
            &model,
            &[],
            &raw,
            if join { 8 } else { 1 },
            F32L2Kernel::Standard,
            true,
            None,
        )
        .await?;
        if join {
            assert_eq!(updated.num_partitions(), 1);
            assert_eq!(updated.centroid(0), model.centroid(1));
            assert_eq!(
                updated.centroids_array().unwrap().value_type(),
                centroid_type
            );
            let assignment = result.join_assignment().unwrap();
            let output = assignment
                .assign(raw.open().await?, raw.open().await?)
                .await?
                .try_collect::<Vec<_>>()
                .await?;
            let mut ids = RoaringTreemap::new();
            let mut loss = 0.;
            for output in output {
                let vectors = output["vec"].as_fixed_size_list();
                assert_eq!(vectors.value_type(), element_type);
                for (position, id) in row_ids(&output)?.values().iter().enumerate() {
                    assert!(ids.insert(*id));
                    assert_eq!(
                        vectors.value(position).to_data(),
                        batch["vec"]
                            .as_fixed_size_list()
                            .value(*id as usize)
                            .to_data()
                    );
                }
                loss += output.schema().metadata()[LOSS_METADATA_KEY]
                    .parse::<f64>()
                    .unwrap();
            }
            assert_eq!(ids.len(), 6);
            let vectors = batch["vec"].as_fixed_size_list();
            let normalized = if metric == DistanceType::Cosine {
                normalize_fsl(vectors)?
            } else {
                vectors.clone()
            };
            let loss_metric = if metric == DistanceType::Cosine {
                DistanceType::L2
            } else {
                metric
            };
            let expected: f64 = (0..normalized.len())
                .map(|row| {
                    loss_metric
                        .batch(&normalized.value(row), updated.centroids_array().unwrap())
                        .unwrap()
                        .value(0) as f64
                })
                .sum();
            assert_eq!(loss, expected);
            return Ok(());
        }
        assert!(matches!(result, IvfUpdate::Split { .. }));
        assert_eq!(updated.num_partitions(), 7);
        let unchanged = usize::from(metric != DistanceType::Dot);
        assert_eq!(updated.centroid(unchanged), model.centroid(unchanged));
        assert_eq!(
            updated.centroids_array().unwrap().value_type(),
            centroid_type
        );
        validate_reference(&dataset, "vec", &updated).await?;
        Ok(())
    }

    #[rstest::rstest]
    #[case::single_split(false, false)]
    #[case::single_join(false, true)]
    #[case::multivector_split(true, false)]
    #[case::multivector_join(true, true)]
    #[tokio::test]
    async fn int8_repartition_filters_nulls_and_supports_multivector(
        #[case] multivector: bool,
        #[case] join: bool,
    ) -> Result<()> {
        let item_field = Arc::new(Field::new("item", DataType::Int8, true));
        let (raw_values, row_nulls, centers, expected_valid) = if join {
            // 1 valid vector near [-100, 0], 5 valid vectors near [100, 0],
            // plus 1 child-null vector and 1 row-null vector.
            (
                vec![
                    Some(-128_i8),
                    Some(0),
                    Some(-128),
                    None,
                    Some(80),
                    Some(0),
                    Some(0),
                    Some(0),
                    Some(90),
                    Some(10),
                    Some(100),
                    Some(-10),
                    Some(110),
                    Some(20),
                    Some(127),
                    Some(0),
                ],
                vec![true, true, true, false, true, true, true, true],
                vec![-100.0_f32, 0.0, 100.0, 0.0],
                vec![
                    [-128_i8, 0],
                    [80, 0],
                    [90, 10],
                    [100, -10],
                    [110, 20],
                    [127, 0],
                ],
            )
        } else {
            // 6 distinct valid Int8 vectors closer to [0, 0] than [-100, 0],
            // including i8::MIN and i8::MAX, plus 1 child-null and 1 row-null.
            (
                vec![
                    Some(10),
                    Some(0),
                    Some(20),
                    Some(10),
                    Some(10),
                    None,
                    Some(30),
                    Some(-20),
                    Some(0),
                    Some(0),
                    Some(40),
                    Some(30),
                    Some(80),
                    Some(0),
                    Some(127),
                    Some(-128),
                ],
                vec![true, true, true, true, false, true, true, true],
                vec![0.0, 0.0, -100.0, 0.0],
                vec![[10, 0], [20, 10], [30, -20], [40, 30], [80, 0], [127, -128]],
            )
        };
        let fsl = FixedSizeListArray::try_new(
            item_field,
            2,
            Arc::new(Int8Array::from(raw_values)),
            Some(arrow_buffer::NullBuffer::from(row_nulls)),
        )?;
        let column: ArrayRef = if multivector {
            // Row 0 spans both valid and child-null vectors (and in join mode
            // spans both the removed and kept partitions), row 1 is a null list,
            // row 2 is an empty list, and row 3 holds the remaining vectors.
            Arc::new(arrow_array::ListArray::new(
                Arc::new(Field::new("item", fsl.data_type().clone(), true)),
                arrow_buffer::OffsetBuffer::new(vec![0_i32, 3, 3, 3, 8].into()),
                Arc::new(fsl),
                Some(arrow_buffer::NullBuffer::from(vec![
                    true, false, true, true,
                ])),
            ))
        } else {
            Arc::new(fsl)
        };
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "vec",
            column.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![column])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            None,
        )
        .await?;
        let model = IvfModel::new(
            FixedSizeListArray::try_new_from_values(Float32Array::from(centers), 2)?,
            None,
        );
        validate_reference(&dataset, "vec", &model).await?;
        let raw = RawVectorSource::dataset(
            Arc::new(dataset.clone()),
            "vec".into(),
            None,
            true,
            false,
            None,
        );
        let (updated, result) = update_ivf(
            &dataset,
            "vec",
            DistanceType::L2,
            &model,
            &[],
            &raw,
            if join { 8 } else { 1 },
            F32L2Kernel::Standard,
            true,
            None,
        )
        .await?;
        assert_eq!(
            updated.centroids_array().unwrap().value_type(),
            DataType::Float32
        );
        validate_reference(&dataset, "vec", &updated).await?;
        if join {
            assert_eq!(updated.num_partitions(), 1);
            assert_eq!(updated.centroid(0), model.centroid(1));
            let assignment = result.join_assignment().unwrap();
            let outputs = assignment
                .assign(raw.open().await?, raw.open().await?)
                .await?
                .try_collect::<Vec<_>>()
                .await?;
            let mut emitted = Vec::new();
            for output in outputs {
                let vectors = output["vec"].as_fixed_size_list();
                assert_eq!(vectors.value_type(), DataType::Int8);
                let values = vectors.values().as_primitive::<Int8Type>();
                assert_eq!(vectors.null_count(), 0);
                assert_eq!(values.null_count(), 0);
                for row in 0..vectors.len() {
                    emitted.push([values.value(row * 2), values.value(row * 2 + 1)]);
                }
            }
            emitted.sort_unstable();
            let mut expected = expected_valid;
            expected.sort_unstable();
            assert_eq!(emitted, expected);
        } else {
            assert!(matches!(result, IvfUpdate::Split { .. }));
            assert_eq!(updated.num_partitions(), 7);
            assert_eq!(updated.centroid(1), model.centroid(1));
        }
        Ok(())
    }

    #[rstest::rstest]
    #[case::zero(0)]
    #[case::overflow(usize::MAX)]
    fn invalid_target_size_is_rejected(#[case] size: usize) {
        let error = validate_target_size(size).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains(&format!("target_partition_size {size}"))
        );
    }

    #[tokio::test]
    async fn no_op_does_not_require_a_split_kernel_for_int8() -> Result<()> {
        let vectors = FixedSizeListArray::try_new_from_values(Int8Array::from(vec![0]), 1)?;
        let batch = RecordBatch::try_from_iter([("vec", Arc::new(vectors.clone()) as ArrayRef)])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await?;
        let model = IvfModel::new(
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0]), 1)?,
            None,
        );
        validate_reference(&dataset, "vec", &model).await?;
        let (updated, result) = update_ivf(
            &dataset,
            "vec",
            DistanceType::L2,
            &model,
            &[],
            &RawVectorSource::Empty,
            4,
            F32L2Kernel::Standard,
            true,
            None,
        )
        .await?;
        assert!(matches!(result, IvfUpdate::Unchanged));
        assert_eq!(updated.centroids, model.centroids);
        Ok(())
    }

    #[tokio::test]
    async fn sample_vectors_bounds_flattened_multivector_sample_incrementally() -> Result<()> {
        let fsl = FixedSizeListArray::try_new_from_values(
            Float32Array::from((0..20).map(|i| i as f32).collect::<Vec<_>>()),
            2,
        )?;
        // 2 rows of 5 vectors each = 10 flattened vectors total.
        let list = arrow_array::ListArray::new(
            Arc::new(Field::new("item", fsl.data_type().clone(), true)),
            arrow_buffer::OffsetBuffer::new(vec![0_i32, 5, 10].into()),
            Arc::new(fsl),
            None,
        );
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "vec",
            list.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(list)])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            None,
        )
        .await?;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let ids = rows[ROW_ID].as_primitive::<UInt64Type>();
        let all_ids = RoaringTreemap::from_iter(ids.values().iter().copied());
        let replay = RecordingInput::new(stream::iter([Ok(rows)]).boxed())
            .finish(dataset.session().spill_store())
            .await?;

        let bounded_a = sample_vectors(
            &dataset,
            "vec",
            all_ids.clone(),
            replay.clone(),
            Some(4),
            true,
        )
        .await?
        .expect("expected bounded sample");
        let bounded_b = sample_vectors(&dataset, "vec", all_ids, replay, Some(4), true)
            .await?
            .expect("expected bounded sample");
        assert_eq!(bounded_a.len(), 4);
        assert_eq!(
            bounded_a, bounded_b,
            "reservoir sample must be deterministic"
        );
        Ok(())
    }

    #[tokio::test]
    async fn sample_vectors_reservoir_splits_when_first_row_saturates_budget() -> Result<()> {
        // Row 0 (new) has 32 identical vectors at [1, 0, 0, 0], alone exceeding
        // max_sample_vectors = 16. Row 1 (new) and Row 2 (old, fetched from dataset)
        // belong to a distinct cluster around [10, 0, 0, 0]. Deterministic reservoir
        // sampling must draw across all selected new and old rows so split training
        // finds 2 centroids instead of collapsing on Row 0's prefix.
        let mut flat = Vec::new();
        for _ in 0..32 {
            flat.extend_from_slice(&[1.0_f32, 0.0, 0.0, 0.0]);
        }
        for i in 0..16 {
            let jitter = (i as f32) * 0.01;
            flat.extend_from_slice(&[10.0 + jitter, 0.0, 0.0, 0.0]);
        }
        for i in 0..32 {
            let jitter = (i as f32) * 0.01;
            flat.extend_from_slice(&[10.0 + jitter, 1.0, 0.0, 0.0]);
        }
        let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(flat), 4)?;
        let list = arrow_array::ListArray::new(
            Arc::new(Field::new("item", fsl.data_type().clone(), true)),
            arrow_buffer::OffsetBuffer::new(vec![0_i32, 32, 48, 80].into()),
            Arc::new(fsl),
            None,
        );
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "vec",
            list.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(list)])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            None,
        )
        .await?;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let ids = rows[ROW_ID].as_primitive::<UInt64Type>();
        let all_ids = RoaringTreemap::from_iter(ids.values().iter().copied());
        // Replay carries only new rows 0 and 1; row 2 must be read from the dataset as an old row.
        let new_rows = rows.slice(0, 2);
        let replay = RecordingInput::new(stream::iter([Ok(new_rows)]).boxed())
            .finish(dataset.session().spill_store())
            .await?;

        let sample = sample_vectors(&dataset, "vec", all_ids, replay, Some(16), true)
            .await?
            .expect("expected bounded reservoir sample");
        assert_eq!(sample.len(), 16);

        let vals = sample.values().as_primitive::<Float32Type>().values();
        let has_cluster_a = (0..sample.len()).any(|i| vals[i * 4] < 2.0);
        let has_cluster_b = (0..sample.len()).any(|i| vals[i * 4] > 9.0);
        let has_old_row = (0..sample.len()).any(|i| vals[i * 4 + 1] > 0.5);
        assert!(has_cluster_a, "reservoir must include cluster A from row 0");
        assert!(
            has_cluster_b,
            "reservoir must include cluster B from later rows"
        );
        assert!(
            has_old_row,
            "reservoir must include old rows fetched from dataset"
        );

        let ivf = IvfModel::new(
            FixedSizeListArray::try_new_from_values(
                Float32Array::from(vec![5.0_f32, 0.0, 0.0, 0.0]),
                4,
            )?,
            None,
        );
        let centroids = train_split_centroids::<Float32Type>(
            sample,
            PartitionSplit {
                partition: 0,
                ways: 2,
            },
            &ivf,
            DistanceType::L2,
            F32L2Kernel::Standard,
        )?
        .expect("reservoir sample across clusters must produce a valid 2-way split");
        assert_eq!(centroids.len(), 2);
        Ok(())
    }

    #[test]
    fn bounded_vector_reservoir_handles_sliced_and_nullable_inputs_in_place() -> Result<()> {
        // Feed 1,000 single-vector sliced arrays (non-zero offset, periodic nulls)
        // into the flat in-place reservoir and verify exact offset extraction,
        // null preservation, determinism, and O(1) slot updates.
        const TOTAL: usize = 1_000;
        const DIM: usize = 4;
        let flat: Vec<f32> = (0..TOTAL * DIM)
            .map(|i| ((i / DIM) as f32) * 10.0 + (i % DIM) as f32)
            .collect();
        let nulls = arrow_buffer::NullBuffer::from_iter((0..TOTAL).map(|i| !i.is_multiple_of(17)));
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let fsl = FixedSizeListArray::try_new(
            item_field,
            DIM as i32,
            Arc::new(Float32Array::from(flat)),
            Some(nulls),
        )?;

        let run_once = || -> Result<FixedSizeListArray> {
            let mut reservoir = BoundedVectorReservoir::new(Some(32));
            for i in 0..TOTAL {
                reservoir.push(Arc::new(fsl.slice(i, 1)))?;
            }
            assert!(matches!(reservoir.storage, ReservoirStorage::Flat(_)));
            Ok(reservoir.finish()?.expect("expected non-empty reservoir"))
        };

        let out_a = run_once()?;
        let out_b = run_once()?;
        assert_eq!(out_a.len(), 32);
        assert_eq!(out_a, out_b);

        let vals = out_a.values().as_primitive::<Float32Type>().values();
        let mut valid_count = 0usize;
        for row in 0..out_a.len() {
            if out_a.is_null(row) {
                continue;
            }
            valid_count += 1;
            let base = vals[row * DIM];
            assert_eq!(
                base % 10.0,
                0.0,
                "sliced offset corrupted row {row}: {base}"
            );
            let orig_idx = (base / 10.0) as usize;
            assert!(orig_idx < TOTAL && !orig_idx.is_multiple_of(17));
            for d in 0..DIM {
                assert_eq!(vals[row * DIM + d], base + d as f32);
            }
        }
        assert!(valid_count > 0);
        Ok(())
    }

    #[test]
    fn bounded_vector_reservoir_preserves_midstream_child_nulls_in_place() -> Result<()> {
        // Initialize the reservoir with valid vectors, then push 1,000 single-vector
        // batches where even indices carry a null in child component 2. The reservoir
        // must remain strictly in-place (`Flat`) without falling back to full copies
        // and preserve exact child-element validity.
        const LIMIT: usize = 16;
        const DIM: usize = 4;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));

        let init_vals: Vec<Option<f32>> = (0..LIMIT * DIM)
            .map(|i| Some(((i / DIM) as f32) * 10.0 + (i % DIM) as f32))
            .collect();
        let init_fsl = FixedSizeListArray::try_new(
            item_field.clone(),
            DIM as i32,
            Arc::new(Float32Array::from(init_vals)),
            None,
        )?;

        let mut reservoir = BoundedVectorReservoir::new(Some(LIMIT));
        reservoir.push(Arc::new(init_fsl))?;

        for i in 0..1_000usize {
            let base = ((LIMIT + i) as f32) * 10.0;
            let vals = Float32Array::from(vec![
                Some(base),
                Some(base + 1.0),
                if i.is_multiple_of(2) {
                    None
                } else {
                    Some(base + 2.0)
                },
                Some(base + 3.0),
            ]);
            let single =
                FixedSizeListArray::try_new(item_field.clone(), DIM as i32, Arc::new(vals), None)?;
            reservoir.push(Arc::new(single))?;
        }

        assert!(matches!(reservoir.storage, ReservoirStorage::Flat(_)));
        let out = reservoir.finish()?.expect("expected non-empty reservoir");
        assert_eq!(out.len(), LIMIT);

        let child = out.values().as_primitive::<Float32Type>();
        let mut saw_child_null = false;
        let mut saw_valid_after = false;
        for row in 0..LIMIT {
            assert!(!out.is_null(row));
            let base = child.value(row * DIM);
            assert_eq!(base % 10.0, 0.0);
            let seq = (base / 10.0) as usize;
            assert!(child.is_valid(row * DIM));
            assert!(child.is_valid(row * DIM + 1));
            assert!(child.is_valid(row * DIM + 3));
            assert_eq!(child.value(row * DIM + 1), base + 1.0);
            assert_eq!(child.value(row * DIM + 3), base + 3.0);
            if seq >= LIMIT && (seq - LIMIT).is_multiple_of(2) {
                assert!(child.is_null(row * DIM + 2));
                saw_child_null = true;
            } else {
                assert!(child.is_valid(row * DIM + 2));
                assert_eq!(child.value(row * DIM + 2), base + 2.0);
                if seq >= LIMIT {
                    saw_valid_after = true;
                }
            }
        }
        assert!(saw_child_null, "expected mid-stream child null in sample");
        assert!(saw_valid_after, "expected valid single-vector replacement");
        Ok(())
    }

    pub(super) struct MockPartitionIndex {
        ivf: IvfModel,
        partitions: Vec<Vec<Vec<u64>>>,
        errors: HashMap<usize, String>,
        delay: std::time::Duration,
        in_flight: Arc<std::sync::atomic::AtomicUsize>,
        peak_in_flight: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl MockPartitionIndex {
        pub(super) fn new(
            partitions: Vec<Vec<Vec<u64>>>,
            errors: HashMap<usize, String>,
            delay: std::time::Duration,
            in_flight: Arc<std::sync::atomic::AtomicUsize>,
            peak_in_flight: Arc<std::sync::atomic::AtomicUsize>,
        ) -> Self {
            let num_partitions = partitions.len();
            let centroids = FixedSizeListArray::try_new_from_values(
                Float32Array::from(vec![0.0; num_partitions]),
                1,
            )
            .unwrap();
            let mut ivf = IvfModel::new(centroids, None);
            for part in &partitions {
                let len: usize = part.iter().map(Vec::len).sum();
                ivf.add_partition(len as u32);
            }
            Self {
                ivf,
                partitions,
                errors,
                delay,
                in_flight,
                peak_in_flight,
            }
        }
    }

    impl std::fmt::Debug for MockPartitionIndex {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MockPartitionIndex")
                .field("num_partitions", &self.partitions.len())
                .finish()
        }
    }

    impl lance_core::cache::DeepSizeOf for MockPartitionIndex {
        fn deep_size_of_children(&self, _context: &mut lance_core::cache::Context) -> usize {
            0
        }
    }

    #[async_trait::async_trait]
    impl lance_index::Index for MockPartitionIndex {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn as_index(self: Arc<Self>) -> Arc<dyn lance_index::Index> {
            self
        }

        async fn prewarm(&self) -> Result<()> {
            Ok(())
        }

        fn statistics(&self) -> Result<serde_json::Value> {
            Ok(serde_json::Value::Null)
        }

        fn index_type(&self) -> lance_index::IndexType {
            lance_index::IndexType::Vector
        }

        async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
            Ok(RoaringBitmap::new())
        }
    }

    #[async_trait::async_trait]
    impl lance_index::vector::VectorIndex for MockPartitionIndex {
        async fn search(
            &self,
            _: &lance_index::vector::Query,
            _: Arc<dyn lance_index::prefilter::PreFilter>,
            _: &dyn lance_index::metrics::MetricsCollector,
        ) -> Result<RecordBatch> {
            unimplemented!()
        }

        fn find_partitions(
            &self,
            _: &lance_index::vector::Query,
        ) -> Result<(UInt32Array, Float32Array)> {
            unimplemented!()
        }

        async fn search_in_partition(
            &self,
            _: usize,
            _: &lance_index::vector::Query,
            _: Arc<dyn lance_index::prefilter::PreFilter>,
            _: &dyn lance_index::metrics::MetricsCollector,
        ) -> Result<RecordBatch> {
            unimplemented!()
        }

        fn total_partitions(&self) -> usize {
            self.partitions.len()
        }

        fn is_loadable(&self) -> bool {
            false
        }

        fn use_residual(&self) -> bool {
            false
        }

        async fn load(
            &self,
            _: Arc<dyn lance_io::traits::Reader>,
            _: usize,
            _: usize,
        ) -> Result<Box<dyn lance_index::vector::VectorIndex>> {
            unimplemented!()
        }

        fn num_rows(&self) -> u64 {
            self.partitions
                .iter()
                .flat_map(|p| p.iter())
                .map(|b| b.len() as u64)
                .sum()
        }

        fn row_ids(&self) -> Box<dyn Iterator<Item = &u64>> {
            unimplemented!()
        }

        async fn remap(
            &mut self,
            _: &lance_core::utils::row_addr_remap::RowAddrRemap,
        ) -> Result<()> {
            unimplemented!()
        }

        async fn partition_reader(
            &self,
            partition_id: usize,
            _with_vector: bool,
            _metrics: &dyn lance_index::metrics::MetricsCollector,
        ) -> Result<datafusion::execution::SendableRecordBatchStream> {
            struct InFlightGuard(Arc<std::sync::atomic::AtomicUsize>);
            impl Drop for InFlightGuard {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                }
            }
            let current = self
                .in_flight
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1;
            self.peak_in_flight
                .fetch_max(current, std::sync::atomic::Ordering::SeqCst);
            let _guard = InFlightGuard(self.in_flight.clone());
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            if let Some(msg) = self.errors.get(&partition_id) {
                return Err(Error::invalid_input(msg.clone()));
            }
            let batches = self.partitions[partition_id]
                .iter()
                .map(|ids| {
                    RecordBatch::try_from_iter([(
                        ROW_ID,
                        Arc::new(UInt64Array::from(ids.clone())) as ArrayRef,
                    )])
                    .map_err(datafusion::common::DataFusionError::from)
                })
                .collect::<Vec<_>>();
            let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
                ROW_ID,
                DataType::UInt64,
                false,
            )]));
            Ok(Box::pin(
                datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
                    schema,
                    stream::iter(batches),
                ),
            ))
        }

        async fn to_batch_stream(
            &self,
            _: bool,
        ) -> Result<datafusion::execution::SendableRecordBatchStream> {
            unimplemented!()
        }

        fn ivf_model(&self) -> &IvfModel {
            &self.ivf
        }

        fn quantizer(&self) -> lance_index::vector::quantizer::Quantizer {
            unimplemented!()
        }

        fn partition_size(&self, part_id: usize) -> usize {
            self.partitions
                .get(part_id)
                .map(|p| p.iter().map(Vec::len).sum())
                .unwrap_or(0)
        }

        fn sub_index_type(&self) -> (SubIndexType, QuantizationType) {
            unimplemented!()
        }

        fn metric_type(&self) -> DistanceType {
            DistanceType::L2
        }
    }

    #[tokio::test]
    async fn for_each_partition_row_ids_respects_concurrency_and_matches_serial() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let make_sources = |in_flight: Arc<AtomicUsize>, peak: Arc<AtomicUsize>| {
            let s0 = Arc::new(MockPartitionIndex::new(
                vec![
                    vec![vec![0, 1], vec![2]],
                    vec![vec![10, 11]],
                    vec![vec![20]],
                    vec![vec![30, 31]],
                ],
                HashMap::new(),
                std::time::Duration::from_millis(20),
                in_flight.clone(),
                peak.clone(),
            ));
            let s1 = Arc::new(MockPartitionIndex::new(
                vec![vec![vec![100]], vec![vec![110, 111]], vec![vec![120]]],
                HashMap::new(),
                std::time::Duration::from_millis(20),
                in_flight,
                peak,
            ));
            vec![
                ExistingIndex::unfiltered(s0, true),
                ExistingIndex::unfiltered(s1, true),
            ]
        };
        let partitions = [0, 1, 2, 3];

        // Serial (concurrency == 1)
        let in_flight_serial = Arc::new(AtomicUsize::new(0));
        let peak_serial = Arc::new(AtomicUsize::new(0));
        let mut serial_rows = vec![RoaringTreemap::new(); partitions.len()];
        let mut serial_order = Vec::new();
        for_each_partition_row_ids(
            &make_sources(in_flight_serial, peak_serial.clone()),
            &partitions,
            1,
            |part_idx, source_idx, ids| {
                serial_order.push((part_idx, source_idx));
                serial_rows[part_idx] |= ids;
            },
        )
        .await?;
        assert_eq!(peak_serial.load(Ordering::SeqCst), 1);

        // Concurrent (concurrency == 3)
        let in_flight_par = Arc::new(AtomicUsize::new(0));
        let peak_par = Arc::new(AtomicUsize::new(0));
        let mut par_rows = vec![RoaringTreemap::new(); partitions.len()];
        let mut par_order = Vec::new();
        for_each_partition_row_ids(
            &make_sources(in_flight_par, peak_par.clone()),
            &partitions,
            3,
            |part_idx, source_idx, ids| {
                par_order.push((part_idx, source_idx));
                par_rows[part_idx] |= ids;
            },
        )
        .await?;
        let peak = peak_par.load(Ordering::SeqCst);
        assert!(peak > 1 && peak <= 3, "unexpected peak_in_flight={peak}");
        assert_eq!(par_order, serial_order);
        assert_eq!(par_rows, serial_rows);
        // Out-of-bounds partition 3 on source 1 must be skipped cleanly.
        assert_eq!(par_rows[3].iter().collect::<Vec<_>>(), vec![30, 31]);
        Ok(())
    }

    #[tokio::test]
    async fn for_each_partition_row_ids_preserves_partition_task_error_order() -> Result<()> {
        use std::sync::atomic::AtomicUsize;
        let index = Arc::new(MockPartitionIndex::new(
            vec![vec![vec![0]], vec![vec![1]], vec![vec![2]], vec![vec![3]]],
            HashMap::from([(1, "err-part-1".to_string()), (3, "err-part-3".to_string())]),
            std::time::Duration::from_millis(20),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        ));
        let sources = [ExistingIndex::unfiltered(index, true)];
        let err = for_each_partition_row_ids(&sources, &[0, 1, 2, 3], 4, |_, _, _| {})
            .await
            .unwrap_err();
        assert!(err.to_string().contains("err-part-1"), "got: {err}");
        Ok(())
    }

    #[tokio::test]
    async fn partition_scan_concurrency_falls_back_to_serial_for_full_partition_reader()
    -> Result<()> {
        use std::sync::atomic::AtomicUsize;

        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "id",
            DataType::UInt64,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt64Array::from(vec![1u64])) as ArrayRef],
        )?;
        let reader = arrow_array::RecordBatchIterator::new(vec![Ok(batch)], schema);
        let dataset = Dataset::write(reader, dir.as_str(), None).await?;

        let index = Arc::new(MockPartitionIndex::new(
            vec![vec![vec![0]]],
            HashMap::new(),
            std::time::Duration::ZERO,
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        ));
        assert!(!index.supports_row_id_only_partition_reader());
        let sources = [ExistingIndex::unfiltered(index, true)];
        assert_eq!(partition_scan_concurrency(&dataset, &sources), 1);
        Ok(())
    }

    #[test]
    fn bounded_assignment_cache_stores_within_cap_and_drops_on_overflow() {
        let mut cache = BoundedAssignmentCache::new(3 * CACHED_ASSIGNMENT_ROW_BYTES);
        cache.push(10, 1);
        cache.push(20, 2);
        cache.push(30, 3);
        assert!(cache.allocated_bytes() <= 3 * CACHED_ASSIGNMENT_ROW_BYTES);
        assert_eq!(
            cache.as_slices(),
            Some((&[10u64, 20, 30][..], &[1u32, 2, 3][..]))
        );

        cache.push(40, 4);
        assert_eq!(cache.as_slices(), None);
        assert!(cache.ids.is_empty());
        assert!(cache.parts.is_empty());
        assert_eq!(cache.allocated_bytes(), 0);

        // Subsequent pushes after overflow stay dropped.
        cache.push(50, 5);
        assert_eq!(cache.as_slices(), None);
    }

    #[test]
    fn bounded_assignment_cache_bounds_allocated_capacity_at_growth_boundary() {
        // Choose a non-power-of-two cap past the 4096-row initial step where
        // naive geometric doubling (4096 -> 8192) would double allocated bytes.
        let max_rows = 4097usize;
        let max_bytes = max_rows * CACHED_ASSIGNMENT_ROW_BYTES;
        let mut cache = BoundedAssignmentCache::new(max_bytes);
        for i in 0..max_rows {
            cache.push(i as u64, (i % 16) as u32);
            assert!(
                cache.allocated_bytes() <= max_bytes,
                "allocated {} bytes exceeded budget {} at row {}",
                cache.allocated_bytes(),
                max_bytes,
                i
            );
        }
        assert_eq!(cache.as_slices().map(|(ids, _)| ids.len()), Some(max_rows));

        // One more row overflows and releases both backing allocations.
        cache.push(max_rows as u64, 0);
        assert_eq!(cache.as_slices(), None);
        assert_eq!(cache.allocated_bytes(), 0);
    }

    #[tokio::test]
    async fn test_single_thread_cpu_runner_retains_admission_guard_on_cancellation() {
        let sem = Arc::new(tokio::sync::Semaphore::new(1));
        let permit = Arc::new(Arc::clone(&sem).acquire_owned().await.unwrap());
        let runner = SingleThreadCpuRunner::spawn(Some(Arc::clone(&permit))).unwrap();

        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let (finished_tx, finished_rx) = tokio::sync::oneshot::channel();

        let handle = tokio::spawn(async move {
            let _ = runner
                .run(move || {
                    let _ = started_tx.send(());
                    let _ = release_rx.recv();
                    let _ = finished_tx.send(());
                    Ok(())
                })
                .await;
        });

        // Wait until the worker thread is actively executing the job, then
        // cancel the async caller and drop the caller's permit handle.
        started_rx.await.unwrap();
        handle.abort();
        let _ = handle.await;
        drop(permit);

        // Admission must stay held while the blocked worker retains its
        // allocations so a retry cannot start concurrently.
        assert!(
            sem.try_acquire().is_err(),
            "admission permit must remain held while cancelled CPU worker is still blocked"
        );

        // Unblock the worker and confirm the permit is released once the job
        // completes and exits.
        release_tx.send(()).unwrap();
        finished_rx.await.unwrap();
        let reacquired = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            Arc::clone(&sem).acquire_owned(),
        )
        .await
        .expect("admission permit must be released after blocked worker finishes")
        .unwrap();
        drop(reacquired);
    }
}
