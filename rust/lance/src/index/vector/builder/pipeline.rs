// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::input::{RawVectorSource, RecordingInput, bound_raw_input, coalesce_raw_input};
use super::ivf_update::IvfUpdate;
use super::*;
use lance_core::utils::request_planner::{RequestPlanner, RequestPlannerConfig};
use lance_index::vector::shared::partition_writer::estimate_schema_row_bytes;
use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
use lance_index::vector::v3::shuffler::memory::MemoryPoolLease;
use lance_linalg::distance::l2::F32L2Kernel;
use roaring::RoaringTreemap;
use tokio::sync::OwnedSemaphorePermit;

const RQ_MERGE_WINDOW_MAX_PARTITIONS: usize = 256;
const RQ_MERGE_MAX_WINDOW_BYTES: usize = 32 * 1024 * 1024;

/// Returns `true` when every column in an IVF_RQ storage file has fine-grained
/// per-partition pages (written with `colocate_partition_pages = true`), rather
/// than multi-partition column-major pages.
///
/// Colocated files already pack all columns of a partition into one contiguous
/// byte range on disk (`SingleGetIndex` fetches each partition in 1 range GET
/// with 1.00× bytes). Routing colocated files through multi-partition
/// `load_partitions` + `RequestPlanner` instead triggers per-column
/// `RequestBatch` flush splits and `RequestPlanner` gap-bridging read
/// amplification (1.7–4.0× extra bytes). Only non-colocated (legacy
/// column-major) sources benefit from multi-partition batched `load_partitions`
/// windows; colocated sources still use `StreamedOversized` when a single
/// partition exceeds `window_budget`.
fn storage_has_colocated_partition_pages<Q: Quantization>(
    storage: &lance_index::vector::storage::IvfQuantizationStorage<Q>,
) -> bool {
    let nonempty_partitions = storage.ivf().lengths.iter().filter(|&&len| len > 0).count();
    if nonempty_partitions < 2 {
        return false;
    }
    let infos = &storage.reader().metadata().column_infos;
    if infos.len() < 2 {
        return false;
    }
    let min_col_pages = infos
        .iter()
        .map(|col| col.page_infos.len())
        .min()
        .unwrap_or(0);
    min_col_pages >= nonempty_partitions
}

#[cfg(test)]
#[derive(Debug, Default)]
pub(in crate::index::vector) struct RqMergeExecStats {
    pub(in crate::index::vector) batched_windows: std::sync::atomic::AtomicUsize,
    pub(in crate::index::vector) streamed_partitions: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
tokio::task_local! {
    pub(in crate::index::vector) static RQ_MERGE_WINDOW_BUDGET_OVERRIDE: usize;
    static RQ_MERGE_EXEC_STATS: Arc<RqMergeExecStats>;
}

#[cfg(test)]
pub(in crate::index::vector) async fn with_rq_merge_exec_stats<F, T>(fut: F) -> (T, usize, usize)
where
    F: std::future::Future<Output = T>,
{
    let stats = Arc::new(RqMergeExecStats::default());
    let output = RQ_MERGE_EXEC_STATS.scope(stats.clone(), fut).await;
    (
        output,
        stats
            .batched_windows
            .load(std::sync::atomic::Ordering::Relaxed),
        stats
            .streamed_partitions
            .load(std::sync::atomic::Ordering::Relaxed),
    )
}

fn is_strictly_increasing_old_partitions(old_partition_ids: &[Option<usize>]) -> bool {
    let mut prev: Option<usize> = None;
    for &old_p in old_partition_ids {
        if let Some(p) = old_p {
            if prev.is_some_and(|last| p <= last) {
                return false;
            }
            prev = Some(p);
        }
    }
    true
}

fn filter_reassign_ids_from_batches(
    batches: &mut [RecordBatch],
    reassign_ids: &RoaringTreemap,
) -> Result<()> {
    if reassign_ids.is_empty() {
        return Ok(());
    }
    for batch in batches.iter_mut() {
        if batch.num_rows() == 0 {
            continue;
        }
        let ids = batch
            .column_by_name(ROW_ID)
            .ok_or_else(|| Error::invalid_input("old partition is missing _rowid"))?
            .as_primitive::<UInt64Type>();
        let keep = BooleanArray::from_iter(
            ids.values()
                .iter()
                .map(|id| Some(!reassign_ids.contains(*id))),
        );
        if keep.true_count() < batch.num_rows() {
            *batch = arrow::compute::filter_record_batch(batch, &keep)?;
        }
    }
    Ok(())
}

type MergePartitionItem = (
    PartitionBuildResult,
    Option<OwnedSemaphorePermit>,
    Option<MemoryPoolLease>,
);
type MergeJobStream = BoxStream<'static, Result<MergePartitionItem>>;
type MergeJobOutput = (std::ops::Range<usize>, MergeJobStream);

/// Reorder completed window streams by partition range (`0..num_partitions`)
/// before flattening so prefetched window `k + 1` retains its
/// `BoundedPartitionStream` admission permit without starting CPU builds or
/// filling `merge_partitions`'s out-of-order reorder map while window `k` is
/// still writing.
fn order_merge_window_streams<S>(windows: S) -> BoxStream<'static, Result<Budgeted<MergeJobStream>>>
where
    S: futures::Stream<Item = Result<Budgeted<MergeJobOutput>>> + Send + Unpin + 'static,
{
    stream::try_unfold(
        (
            windows,
            0usize,
            std::collections::BTreeMap::<usize, (usize, Budgeted<MergeJobStream>)>::new(),
        ),
        |(mut windows, mut next_pid, mut ready)| async move {
            if let Some((end_pid, budgeted)) = ready.remove(&next_pid) {
                next_pid = end_pid;
                return Ok(Some((budgeted, (windows, next_pid, ready))));
            }
            while let Some(window) = windows.try_next().await? {
                let Budgeted {
                    value: (range, builds),
                    permit,
                    entry_permit,
                    output_lease,
                } = window;
                let budgeted = Budgeted {
                    value: builds,
                    permit,
                    entry_permit,
                    output_lease,
                };
                if range.start == next_pid {
                    next_pid = range.end;
                    return Ok(Some((budgeted, (windows, next_pid, ready))));
                }
                if ready.insert(range.start, (range.end, budgeted)).is_some() {
                    return Err(Error::internal(format!(
                        "duplicate merge partition window starting at {}",
                        range.start
                    )));
                }
            }
            if !ready.is_empty() {
                return Err(Error::internal(format!(
                    "merge partition window stream ended at partition {} with {} buffered out-of-order windows",
                    next_pid,
                    ready.len()
                )));
            }
            Ok(None)
        },
    )
    .boxed()
}

#[cfg(test)]
fn record_rq_streamed_partition<Q: Quantization>(rq_exec_stats: Option<&Arc<RqMergeExecStats>>) {
    if Q::quantization_type() == QuantizationType::Rabit
        && let Some(stats) = rq_exec_stats
    {
        stats
            .streamed_partitions
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[allow(clippy::too_many_arguments)]
fn make_single_merge_partition_job<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    partition: usize,
    old_partition: Option<usize>,
    weight_bytes: usize,
    decoded_budget_bytes: usize,
    sources: Arc<Vec<ExistingIndex>>,
    reassign_ids: Arc<RoaringTreemap>,
    reader: Arc<dyn ShuffleReader>,
    build_partition: BuildPartitionFn,
    broker: Arc<MemoryPoolBroker>,
    flat_stream_config: Option<streaming::FreshFlatStreamConfig<Q>>,
    reuse_graphs: bool,
    compact_shared_outputs: bool,
    #[cfg(test)] rq_exec_stats: Option<Arc<RqMergeExecStats>>,
) -> WeightedJob<MergeJobOutput> {
    if weight_bytes > decoded_budget_bytes
        && let Some(stream_config) = flat_stream_config.clone()
    {
        vector_memory_pool_spill_metrics()
            .static_oversized_stream_routes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(test)]
        record_rq_streamed_partition::<Q>(rq_exec_stats.as_ref());
        return WeightedJob::exclusive_streaming(Box::new(move |admission| {
            Box::pin(async move {
                let writer_fn = streaming::make_merge_flat_stream_writer::<S, Q>(
                    partition,
                    old_partition,
                    sources,
                    reassign_ids,
                    reader,
                    stream_config,
                    broker,
                );
                let out: MergeJobStream = stream::once(async move {
                    Ok((
                        PartitionBuildResult::streamed(partition, writer_fn),
                        None,
                        None,
                    ))
                })
                .boxed();
                Ok::<_, Error>(((partition..partition + 1, out), admission))
            })
        }));
    }

    let sources_start = Arc::clone(&sources);
    let reader_start = Arc::clone(&reader);
    let reassign_start = Arc::clone(&reassign_ids);
    let broker_start = Arc::clone(&broker);
    let start =
        move |mut admission: crate::index::vector::bounded_partition_stream::AdmissionPermit| async move {
            let mut batches = match old_partition {
                Some(old_partition) => {
                    take_partition_batches(old_partition, &sources_start, None)
                        .await?
                        .0
                }
                None => Vec::new(),
            };
            filter_reassign_ids_from_batches(&mut batches, &reassign_start)?;
            let mut loss = 0.0;
            if reader_start.partition_size(partition)? > 0 {
                let read_budget = BoundedReadBudget::PreReserved {
                    budget_bytes: admission.reserved_bytes(),
                };
                let mut partition_data = reader_start
                    .read_partition_bounded(partition, read_budget)
                    .await?
                    .ok_or_else(|| {
                        Error::invalid_input(format!("partition {} is empty", partition))
                    })?;
                while let Some(batch) = partition_data.try_next().await? {
                    loss += batch
                        .metadata()
                        .get(LOSS_METADATA_KEY)
                        .map(|s| s.parse::<f64>().unwrap_or(0.0))
                        .unwrap_or(0.0);
                    batches.push(batch.drop_column(PART_ID_COLUMN)?);
                }
            }
            let graphs = if let Some(old_partition) = old_partition.filter(|_| reuse_graphs) {
                load_partition_graphs::<S, Q>(old_partition, &sources_start, &reassign_start)
                    .await?
            } else {
                Vec::new()
            };
            let actual_input_bytes: usize =
                batches.iter().map(RecordBatch::get_array_memory_size).sum();
            let actual_graph_bytes: usize = graphs
                .iter()
                .map(|g| {
                    g.graph.get_array_memory_size().saturating_add(
                        g.row_ids
                            .capacity()
                            .saturating_mul(std::mem::size_of::<Option<u64>>()),
                    )
                })
                .sum();
            admission.reconcile(actual_input_bytes.saturating_add(actual_graph_bytes));
            let input_guard = admission
                .take_broker_lease()
                .map(|lease| Arc::new(memory_pool::WindowInputGuard::new(lease, batches.iter())));
            let (built, output_lease) = spawn_cpu(move || {
                let mut built = build_partition(partition, batches, loss, graphs)?;
                let output_lease = if let Some(built_part) = built.as_mut() {
                    let extra_bytes = if compact_shared_outputs {
                        built_part.compact_shared_outputs()?;
                        drop(input_guard);
                        built_part.owned_memory_bytes(None)
                    } else {
                        let covered = input_guard.as_deref().map(|g| g.covered_memory());
                        let extra = built_part.owned_memory_bytes(covered);
                        built_part.attach_shared_input_guard(input_guard);
                        extra
                    };
                    Some(if extra_bytes > 0 {
                        broker_start.acquire_or_record_debt(extra_bytes)
                    } else {
                        broker_start.empty_lease()
                    })
                } else {
                    drop(input_guard);
                    None
                };
                Ok::<_, Error>((built, output_lease))
            })
            .await?;
            let out: MergeJobStream = stream::once(async move {
                Ok((
                    PartitionBuildResult::built(partition, built),
                    None,
                    output_lease,
                ))
            })
            .boxed();
            Ok::<_, Error>(((partition..partition + 1, out), admission))
        };

    if let Some(stream_config) = flat_stream_config {
        WeightedJob::with_pool_fallback(weight_bytes, start, move || {
            vector_memory_pool_spill_metrics()
                .merge_stream_fallbacks
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            #[cfg(test)]
            record_rq_streamed_partition::<Q>(rq_exec_stats.as_ref());
            PoolFallback::StreamExclusive(Box::new(move |admission| {
                Box::pin(async move {
                    let writer_fn = streaming::make_merge_flat_stream_writer::<S, Q>(
                        partition,
                        old_partition,
                        sources,
                        reassign_ids,
                        reader,
                        stream_config,
                        broker,
                    );
                    let out: MergeJobStream = stream::once(async move {
                        Ok((
                            PartitionBuildResult::streamed(partition, writer_fn),
                            None,
                            None,
                        ))
                    })
                    .boxed();
                    Ok::<_, Error>(((partition..partition + 1, out), admission))
                })
            }))
        })
    } else {
        WeightedJob::with_permit(weight_bytes, start)
    }
}

/// Immutable configuration shared by the stages. Models and prepared data are
/// separate inputs, so an append can reuse a model without merging its source.
pub(in crate::index::vector) struct BuildOptions<S: IvfSubIndex, Q: Quantization> {
    pub dataset: Option<Dataset>,
    pub column: String,
    pub store: Storage,
    pub index_dir: Path,
    pub distance_type: DistanceType,
    /// Automatic updates may omit this until the final partition count is known.
    pub shuffler: Option<Arc<dyn Shuffler>>,
    pub ivf_params: Option<IvfBuildParams>,
    /// A running CPU training job can outlive the build future that dispatched it.
    pub quantizer_params: Option<Arc<Q::BuildParams>>,
    pub sub_index_params: Option<S::BuildParams>,
    pub fragment_filter: Option<Vec<u32>>,
    pub format_version: ConcreteFileVersion,
    pub transpose_codes: bool,
    pub frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
    pub progress: Arc<dyn IndexBuildProgress>,
    pub merge_write_pipeline_depth: usize,
    /// Absent for fresh builds; present for incremental source selection and rebalance policy.
    pub optimize_options: Option<OptimizeOptions>,
    /// The persisted target, or the index type's default when absent.
    pub target_partition_size: Option<usize>,
    /// The identity domain selected by the caller. The scan of new rows,
    /// stored identifiers, and the segment version must all use this domain.
    pub address_domain: bool,
    /// Per-build DataFusion `MemoryPool` shared across shuffle (including
    /// resident `TwoFileShuffleReader` offsets) and partition build / merge.
    pub memory_pool: Arc<dyn MemoryPool>,
}

impl<S: IvfSubIndex, Q: Quantization> BuildOptions<S, Q> {
    /// Whether the segment this build writes is stamped from
    /// `VECTOR_ROW_ADDR_DOMAIN_VERSION` onward, which is exactly when the
    /// auxiliary file names its identity column `_rowaddr`.
    ///
    /// Without stable row ids a row id and a row address are the same number
    /// and the segment keeps its subtype's `row_id_domain_version`, so the
    /// column keeps the older name too and an older reader still understands
    /// the file it reads.
    pub(in crate::index::vector) fn writes_row_addr_identity(&self) -> bool {
        self.address_domain
            && self
                .dataset
                .as_ref()
                .is_some_and(|dataset| dataset.manifest.uses_stable_row_ids())
    }

    fn f32_l2(&self) -> F32L2Kernel {
        let kernel = build_l2::<S, Q>(self.distance_type);
        // A supplied stream can name a vector column that only exists in its
        // batches. Use the standard kernel when the dataset cannot supply its type.
        if kernel == F32L2Kernel::FourAccumulators
            && let Some(dataset) = &self.dataset
            && matches!(
                get_vector_type(dataset.schema(), &self.column),
                Ok((_, DataType::Float32))
            )
        {
            kernel
        } else {
            F32L2Kernel::Standard
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::index::vector) fn new(
        dataset: Dataset,
        column: String,
        index_dir: Path,
        distance_type: DistanceType,
        shuffler: Option<Box<dyn Shuffler>>,
        ivf_params: Option<IvfBuildParams>,
        quantizer_params: Option<Q::BuildParams>,
        sub_index_params: S::BuildParams,
        frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
        address_domain: bool,
    ) -> Self {
        Self {
            store: dataset.table_state.storage.as_ref().clone(),
            format_version: dataset_format_version(&dataset),
            dataset: Some(dataset),
            column,
            index_dir,
            distance_type,
            shuffler: shuffler.map(Arc::from),
            ivf_params,
            quantizer_params: quantizer_params.map(Arc::new),
            sub_index_params: Some(sub_index_params),
            frag_reuse_index,
            fragment_filter: None,
            transpose_codes: true,
            progress: Arc::new(NoopIndexBuildProgress),
            merge_write_pipeline_depth: 0,
            optimize_options: None,
            target_partition_size: None,
            address_domain,
            memory_pool: default_vector_build_memory_pool(effective_memory_limit_bytes()),
        }
    }
}

/// The rows selected by the caller, or their already shuffled representation.
/// A stream carries the authoritative vector values, including repeated batches
/// for slices of one multivector row. It is never replaced by a dataset scan.
pub(in crate::index::vector) enum VectorInput {
    Dataset,
    Stream(BatchStream),
    /// No new rows. Reassigned old rows can still be read during a split or join.
    Empty,
    /// A one-shot shuffle was interrupted and requires replacement input.
    Consumed,
    /// Own partially written raw input until its spill can be reopened.
    Recording(Box<RecordingInput>),
    Replayable(RawVectorSource),
    /// Retain raw input so a changed model can replace this prepared shuffle.
    Shuffled {
        source: RawVectorSource,
        reader: Arc<dyn ShuffleReader>,
    },
    Prepared(Arc<dyn ShuffleReader>),
    PreparedGroupedArtifact(PreparedShuffle),
}

/// A completed shuffle and its private finalization policy, kept together on retry.
#[derive(Clone)]
pub(in crate::index::vector) struct PreparedShuffle {
    pub(super) reader: Arc<dyn ShuffleReader>,
    grouped_artifact: bool,
}

impl PreparedShuffle {
    pub(super) fn ordinary(reader: Arc<dyn ShuffleReader>) -> Self {
        Self {
            reader,
            grouped_artifact: false,
        }
    }

    fn artifact(reader: PartitionArtifactShuffleReader) -> Self {
        let grouped_artifact = reader.has_grouped_partitions();
        Self {
            reader: Arc::new(reader),
            grouped_artifact,
        }
    }

    pub(super) fn into_input(self) -> VectorInput {
        if self.grouped_artifact {
            VectorInput::PreparedGroupedArtifact(self)
        } else {
            VectorInput::Prepared(self.reader)
        }
    }

    fn fresh_build_limits(
        &self,
        mut limits: FreshPartitionBuildLimits,
    ) -> FreshPartitionBuildLimits {
        if self.grouped_artifact {
            // BoundedPartitionStream counts a window's admission entry until
            // the last result holding its permit is written or dropped. The
            // window can share Arrow backing allocations across partitions.
            // Do not lower the CPU-worker or decoded-byte budget, or increase
            // concurrency on an already-constrained build.
            const MAX_LIVE_GROUPED_WINDOWS: usize = 2;
            limits.window_concurrency = limits.window_concurrency.min(MAX_LIVE_GROUPED_WINDOWS);
        }
        limits
    }
}

/// Explicit models and selected rows, retained by the caller across a retry.
pub(in crate::index::vector) struct BuildInput<Q> {
    pub ivf: Option<IvfModel>,
    pub quantizer: Option<Q>,
    pub vectors: VectorInput,
    /// A completed model update, retained with its exclusions across retries.
    /// Absence means the model stage still needs to run.
    pub update: Option<IvfUpdate>,
}

pub(in crate::index::vector) fn uses_fixed_partitions(options: &OptimizeOptions) -> bool {
    options.num_indices_to_merge.is_some() && !options.enable_partition_rebalancing
}

/// Resolve the final IVF model before choosing merge sources or reading overlays.
pub(in crate::index::vector) async fn prepare_ivf_model<
    S: IvfSubIndex + 'static,
    Q: Quantization + 'static,
>(
    options: &BuildOptions<S, Q>,
    input: &mut BuildInput<Q>,
    existing_sources: &[ExistingIndex],
) -> Result<()> {
    if let Some(params) = &options.ivf_params {
        params.validate()?;
    }
    if input.ivf.is_some() && input.update.is_some() {
        return Ok(());
    }
    let BuildInput {
        ivf,
        vectors,
        update,
        ..
    } = input;
    let progress = &options.progress;
    progress
        .stage_start(
            "train_ivf",
            options.ivf_params.as_ref().map(|p| p.max_iters as u64),
            "iterations",
        )
        .await?;
    if ivf.is_none() {
        *ivf = Some(train_ivf(options).boxed().await?);
    }
    let model = ivf
        .as_ref()
        .ok_or_else(|| Error::internal("IVF training produced no model"))?;
    if update.is_none() {
        let automatic = options
            .optimize_options
            .as_ref()
            .is_some_and(|options| !uses_fixed_partitions(options));
        if automatic {
            let target = effective_target_partition_size::<S, Q>(options.target_partition_size)?;
            ivf_update::validate_target_size(target)?;
            let dataset = options
                .dataset
                .as_ref()
                .ok_or_else(|| Error::invalid_input("dataset missing before IVF update"))?;
            ivf_update::validate_reference(dataset, &options.column, model).await?;
            let raw = prepare_replayable(options, vectors).await?;
            let (updated, result) = ivf_update::update_ivf(
                dataset,
                &options.column,
                options.distance_type,
                model,
                existing_sources,
                &raw,
                target,
                options.f32_l2(),
            )
            .boxed()
            .await?;
            if result.merges_all() {
                *vectors = VectorInput::Replayable(raw);
            }
            *ivf = Some(updated);
            *update = Some(result);
        } else {
            *update = Some(IvfUpdate::Unchanged);
        }
    }
    progress.stage_complete("train_ivf").await?;
    Ok(())
}

/// Resolve final centroids before quantization, then build every partition from
/// unchanged old records and one final shuffle.
pub(in crate::index::vector) async fn build_ivf_index<
    S: IvfSubIndex + 'static,
    Q: Quantization + 'static,
>(
    options: &BuildOptions<S, Q>,
    input: &mut BuildInput<Q>,
    existing_sources: Vec<ExistingIndex>,
) -> Result<VectorIndexBuildSummary> {
    prepare_ivf_model(options, input, &existing_sources).await?;
    let BuildInput {
        ivf,
        quantizer,
        vectors,
        update,
    } = input;
    let progress = &options.progress;
    let update = update
        .as_ref()
        .ok_or_else(|| Error::internal("IVF update result missing"))?;
    let ivf = ivf
        .as_ref()
        .ok_or_else(|| Error::internal("IVF model missing after update"))?;
    let reassign_ids = update.reassign_ids();
    let count =
        update.num_indices_to_merge(options.optimize_options.as_ref(), existing_sources.len());
    let existing_sources =
        existing_sources[existing_sources.len().saturating_sub(count)..].to_vec();
    progress.stage_start("train_quantizer", None, "").await?;
    let quantizer = match quantizer {
        Some(quantizer) => quantizer,
        None => quantizer.insert(train_quantizer(options, ivf).await?),
    };
    progress.stage_complete("train_quantizer").await?;
    let split_budget = match update {
        IvfUpdate::Split { reassign_ids, .. }
            if (!reassign_ids.is_empty()
                || !matches!(
                    vectors,
                    VectorInput::Empty | VectorInput::Replayable(RawVectorSource::Empty)
                ))
                && !matches!(
                    vectors,
                    VectorInput::Prepared(_)
                        | VectorInput::PreparedGroupedArtifact(_)
                        | VectorInput::Shuffled { .. }
                ) =>
        {
            SplitShuffleBudget::acquire().await?
        }
        _ => None,
    };
    let selected = prepare_shuffle_input(
        options,
        ivf,
        quantizer,
        vectors,
        update,
        split_budget.as_deref(),
    )
    .boxed()
    .await?;
    let reader = match selected {
        ShuffleInput::Prepared(reader) => reader,
        ShuffleInput::Vectors { data, source } => {
            let final_shuffler = if update.merges_all()
                || (options.shuffler.is_none() && options.optimize_options.is_some())
            {
                Some(create_owned_ivf_shuffler(
                    ivf.num_partitions(),
                    options.format_version,
                    None,
                )?)
            } else {
                None
            };
            let shuffler = final_shuffler
                .as_deref()
                .or(options.shuffler.as_deref())
                .ok_or_else(|| Error::invalid_input("shuffler not set before shuffle data"))?;
            let reader = shuffle_and_quantize(
                options,
                ivf,
                quantizer,
                data,
                shuffler,
                split_budget.clone(),
            )
            .boxed()
            .await?;
            // Cache the completed shuffle before a fallible progress callback.
            // A retry must keep its raw source and model update together.
            *vectors = match source {
                Some(source) => VectorInput::Shuffled {
                    source,
                    reader: reader.clone(),
                },
                None => VectorInput::Prepared(reader.clone()),
            };
            progress.stage_complete("shuffle").await?;
            PreparedShuffle::ordinary(reader)
        }
    };
    drop(split_budget);
    let num_vectors_shuffled = (0..ivf.num_partitions()).try_fold(0, |total, partition| {
        reader
            .reader
            .partition_size(partition)
            .map(|size| total + size)
    })?;
    progress
        .stage_start(
            "merge_partitions",
            Some(ivf.num_partitions() as u64),
            "partitions",
        )
        .await?;
    let indices_merged = existing_sources.len();
    let files = write_partitions(
        options,
        ivf,
        quantizer,
        reader,
        existing_sources,
        reassign_ids,
        &update.old_partition_ids(ivf.num_partitions()),
    )
    .await?;
    progress.stage_complete("merge_partitions").await?;
    Ok(VectorIndexBuildSummary {
        indices_merged,
        files,
        num_vectors_shuffled,
    })
}

/// Add current merged coverage to the authoritative append input after IVF planning.
pub(in crate::index::vector) async fn refresh_merge_input<
    S: IvfSubIndex + 'static,
    Q: Quantization + 'static,
>(
    options: &BuildOptions<S, Q>,
    input: &mut BuildInput<Q>,
    coverage: &RoaringBitmap,
) -> Result<()> {
    let dataset = options
        .dataset
        .as_ref()
        .ok_or_else(|| Error::internal("dataset missing before overlay refresh"))?;
    let appended = prepare_replayable(options, &mut input.vectors).await?;
    let fragments = coverage.iter().collect::<Vec<_>>();
    let current = scan_dataset_vectors(
        dataset,
        &options.column,
        Some(&fragments),
        options.address_domain,
    )
    .await?;
    input.vectors = VectorInput::Stream(appended.open().await?.chain(current).boxed());
    Ok(())
}

pub(super) async fn prepare_replayable<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
    input: &mut VectorInput,
) -> Result<RawVectorSource> {
    if matches!(input, VectorInput::Stream(_)) {
        let VectorInput::Stream(stream) = std::mem::replace(input, VectorInput::Consumed) else {
            return Err(Error::internal("IVF stream input changed before recording"));
        };
        let budget = constrained_vector_batch_bytes().unwrap_or(RAW_VECTOR_FETCH_BYTES);
        *input = VectorInput::Recording(Box::new(RecordingInput::new(coalesce_raw_input(
            bound_raw_input(stream, &options.column, budget),
            &options.column,
            budget,
        ))));
    }
    let source = match input {
        VectorInput::Dataset => RawVectorSource::Dataset {
            dataset: Arc::new(options.dataset.clone().ok_or_else(|| {
                Error::invalid_input("dataset missing before replaying IVF input")
            })?),
            column: options.column.clone(),
            fragments: options.fragment_filter.clone(),
            address_domain: options.address_domain,
            replay: Default::default(),
        },
        VectorInput::Empty => RawVectorSource::Empty,
        VectorInput::Recording(recording) => {
            let dataset = options.dataset.as_ref().ok_or_else(|| {
                Error::invalid_input("dataset missing before recording IVF input")
            })?;
            RawVectorSource::Replay(recording.finish(dataset.session().spill_store()).await?)
        }
        VectorInput::Replayable(source) | VectorInput::Shuffled { source, .. } => source.clone(),
        VectorInput::Consumed => {
            return Err(Error::invalid_input(
                "IVF input was consumed; supply a new input stream before retrying",
            ));
        }
        VectorInput::Prepared(_) | VectorInput::PreparedGroupedArtifact(_) => {
            return Err(Error::invalid_input(
                "automatic IVF updates require raw vectors, not a prepared shuffle",
            ));
        }
        VectorInput::Stream(_) => {
            return Err(Error::internal(
                "IVF input stream was not prepared for replay",
            ));
        }
    };
    if !matches!(input, VectorInput::Shuffled { .. }) {
        *input = VectorInput::Replayable(source.clone());
    }
    Ok(source)
}

enum ShuffleInput {
    Prepared(PreparedShuffle),
    Vectors {
        data: BatchStream,
        /// Preserve the original selection if a setter invalidates the shuffle.
        source: Option<RawVectorSource>,
    },
}

/// Select new and reassigned vectors, applying any capacity constraints before
/// the common quantization stage. Prepared data already belongs to this model.
async fn prepare_shuffle_input<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
    ivf: &IvfModel,
    quantizer: &Q,
    input: &mut VectorInput,
    update: &IvfUpdate,
    split_budget: Option<&SplitShuffleBudget>,
) -> Result<ShuffleInput> {
    // The update retains exclusions even when its completed shuffle is reused.
    match input {
        VectorInput::PreparedGroupedArtifact(reader) => {
            return Ok(ShuffleInput::Prepared(reader.clone()));
        }
        VectorInput::Prepared(reader) | VectorInput::Shuffled { reader, .. } => {
            return Ok(ShuffleInput::Prepared(PreparedShuffle::ordinary(
                reader.clone(),
            )));
        }
        _ => {}
    }
    let reassign_ids = update.reassign_ids();
    if reassign_ids.is_empty()
        && matches!(
            input,
            VectorInput::Empty | VectorInput::Replayable(RawVectorSource::Empty)
        )
    {
        let reader: Arc<dyn ShuffleReader> = Arc::new(EmptyReader);
        *input = VectorInput::Shuffled {
            source: RawVectorSource::Empty,
            reader: reader.clone(),
        };
        return Ok(ShuffleInput::Prepared(PreparedShuffle::ordinary(reader)));
    }
    if let Some(reader) = open_precomputed_partition_artifact(
        options,
        ivf,
        quantizer,
        matches!(input, VectorInput::Stream(_)),
    )
    .boxed()
    .await?
    {
        if !reassign_ids.is_empty() {
            return Err(Error::invalid_input(
                "precomputed partition artifacts cannot be combined with reassigned rows",
            ));
        }
        options
            .progress
            .stage_start("shuffle", Some(reader.num_rows() as u64), "rows")
            .await?;
        let reader = PreparedShuffle::artifact(reader);
        *input = reader.clone().into_input();
        options.progress.stage_complete("shuffle").await?;
        return Ok(ShuffleInput::Prepared(reader));
    }
    options
        .progress
        .stage_start("shuffle", num_rows_to_shuffle(options).await?, "rows")
        .await?;
    let (data, source) = match input {
        VectorInput::Replayable(source) => (source.open().await?, Some(source.clone())),
        VectorInput::Empty => (stream::empty().boxed(), None),
        VectorInput::Dataset => (
            dataset_shuffle_input(options).boxed().await?,
            Some(RawVectorSource::Dataset {
                dataset: Arc::new(
                    options
                        .dataset
                        .clone()
                        .ok_or_else(|| Error::internal("dataset missing before shuffle"))?,
                ),
                column: options.column.clone(),
                fragments: options.fragment_filter.clone(),
                address_domain: options.address_domain,
                replay: Default::default(),
            }),
        ),
        VectorInput::Stream(_) => {
            let VectorInput::Stream(data) = std::mem::replace(input, VectorInput::Consumed) else {
                return Err(Error::internal("IVF stream changed before shuffle"));
            };
            (data, None)
        }
        VectorInput::Consumed => {
            return Err(Error::invalid_input(
                "IVF input was consumed; supply a new input stream before retrying",
            ));
        }
        VectorInput::Recording(_) => {
            return Err(Error::invalid_input(
                "IVF input recording has not completed",
            ));
        }
        VectorInput::Prepared(_)
        | VectorInput::PreparedGroupedArtifact(_)
        | VectorInput::Shuffled { .. } => {
            return Err(Error::internal("prepared IVF input was not handled"));
        }
    };
    let data = if let Some(assignment) = update.join_assignment() {
        let VectorInput::Replayable(source) = input else {
            return Err(Error::internal("joined IVF input is not replayable"));
        };
        let reassigned = select_vectors(
            options.dataset.as_ref(),
            &options.column,
            source.open().await?,
            reassign_ids,
            None,
            options.address_domain,
        )?;
        assignment.assign(data, reassigned).await?
    } else {
        select_vectors(
            options.dataset.as_ref(),
            &options.column,
            data,
            reassign_ids,
            split_budget,
            options.address_domain,
        )?
    };
    Ok(ShuffleInput::Vectors { data, source })
}

/// Union the caller's selection with the stored identifiers to reread. Remove
/// ids from the pending reread set, not from the input stream: a multivector
/// row can span several input batches and every vector must survive.
///
/// `reassign_ids` are whatever the partitions store, so `address_domain` says
/// how to resolve them -- see [`super::take_vectors_stream`].
pub(super) fn select_vectors(
    dataset: Option<&Dataset>,
    column: &str,
    input: BatchStream,
    reassign_ids: RoaringTreemap,
    split_budget: Option<&SplitShuffleBudget>,
    address_domain: bool,
) -> Result<BatchStream> {
    if reassign_ids.is_empty() {
        return Ok(match split_budget {
            Some(budget) => bound_raw_input(input, column, budget.batch_bytes),
            None => input,
        });
    }
    let dataset = Arc::new(
        crate::index::frag_reuse::dataset_with_maintenance_metadata_cache(dataset.ok_or_else(
            || Error::invalid_input("dataset not set before reading reassigned rows"),
        )?),
    );
    let projection = Arc::new(dataset.schema().project(&[column])?);
    let (vector_type, _) = get_vector_type(dataset.schema(), column)?;
    let is_multivector = matches!(vector_type, DataType::List(_));
    let field = dataset
        .schema()
        .field(column)
        .ok_or_else(|| Error::invalid_input(format!("column {column} not found")))?;
    let field = Field::from(field);
    let dimension = utils::get_vector_dim(dataset.schema(), column)?;
    let batch_bytes = split_budget.map_or(RAW_VECTOR_FETCH_BYTES, |budget| budget.batch_bytes);
    let max_rows = if split_budget.is_some() && !is_multivector {
        let row_bytes = dimension * vector_field_element_width(&field) + size_of::<u64>();
        (batch_bytes / row_bytes).max(1)
    } else {
        u32::MAX as usize
    };
    let (chunk_size, _) = raw_vector_fetch_shape(is_multivector, dimension, &field, max_rows);
    let stream = stream::try_unfold(
        (input.fuse(), reassign_ids),
        move |(mut input, mut pending)| {
            let dataset = dataset.clone();
            let projection = projection.clone();
            async move {
                if let Some(batch) = input.try_next().await? {
                    let ids = batch
                        .column_by_name(ROW_ID)
                        .ok_or_else(|| Error::invalid_input("input stream is missing _rowid"))?
                        .as_primitive_opt::<UInt64Type>()
                        .ok_or_else(|| {
                            Error::invalid_input("input stream _rowid must be UInt64")
                        })?;
                    if ids.null_count() > 0 {
                        return Err(Error::invalid_input(
                            "input stream _rowid must not contain nulls",
                        ));
                    }
                    for id in ids.values() {
                        pending.remove(*id);
                    }
                    return Ok(Some((batch, (input, pending))));
                }
                while !pending.is_empty() {
                    let ids: Vec<u64> = pending.iter().take(chunk_size).collect();
                    for id in &ids {
                        pending.remove(*id);
                    }
                    let ids = if address_domain {
                        dataset.filter_deleted_addresses(&ids).await?
                    } else {
                        dataset.filter_deleted_ids(&ids).await?
                    };
                    if ids.is_empty() {
                        continue;
                    }
                    let request = ProjectionRequest::Schema(projection.clone());
                    let batch = if address_domain {
                        let plan = Arc::new(request.into_projection_plan(dataset.clone())?);
                        crate::dataset::TakeBuilder::try_new_from_addresses(
                            dataset.clone(),
                            ids.clone(),
                            plan,
                        )?
                        .execute()
                        .await?
                    } else {
                        dataset.take_rows(&ids, request).await?
                    };
                    if batch.num_rows() != ids.len() {
                        return Err(Error::internal(format!(
                            "reassigned row fetch returned {} rows for {} row ids",
                            batch.num_rows(),
                            ids.len()
                        )));
                    }
                    let batch = batch
                        .try_with_column(ROW_ID_FIELD.clone(), Arc::new(UInt64Array::from(ids)))?;
                    return Ok(Some((batch, (input, pending))));
                }
                Ok(None)
            }
        },
    );
    Ok(bound_raw_input(stream.boxed(), column, batch_bytes))
}

/// Read both sources, build each sub-index and write the resulting partitions.
/// The exclusion applies to old codes and graph nodes in every partition before
/// adding newly quantized records, including rows reassigned to the same centroid.
async fn write_partitions<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
    ivf: &IvfModel,
    quantizer: &Q,
    reader: PreparedShuffle,
    existing_sources: Vec<ExistingIndex>,
    reassign_ids: RoaringTreemap,
    old_partition_ids: &[Option<usize>],
) -> Result<Vec<IndexFile>> {
    if old_partition_ids.len() != ivf.num_partitions() {
        return Err(Error::internal(format!(
            "IVF source mapping has {} entries for {} output partitions",
            old_partition_ids.len(),
            ivf.num_partitions(),
        )));
    }
    let params = options.sub_index_params.clone().ok_or_else(|| {
        Error::invalid_input("sub index params not set before building partition")
    })?;
    let build_partition = build_partition_fn::<S, Q>(
        options.distance_type,
        quantizer.clone(),
        params,
        options.column.clone(),
        options.frag_reuse_index.clone(),
        if S::name() == HNSW::name() {
            ivf.centroids.clone()
        } else {
            None
        },
    );
    let pool = Arc::clone(&options.memory_pool);
    let limits = reader.fresh_build_limits(memory_pool::fresh_partition_build_limits_for_pool(
        pool.as_ref(),
        lance_core::memory::cgroup_memory_limit_bytes(),
        S::name() == HNSW::name(),
        get_num_compute_intensive_cpus(),
    ));
    let reader = reader.reader;
    let is_flat_subindex = S::name() == lance_index::vector::flat::index::FlatIndex::name();
    let is_hnsw_subindex = S::name() == HNSW::name();
    let identity_field = segment_identity_field::<S, Q>(options.writes_row_addr_identity())?;
    // `FlatQuantizer::field()` always declares Float32 even though FlatStorage
    // preserves the physical input element type (e.g. Float64 = 8 B/dim, 2x
    // wider). Resolve the physical vector field from the dataset schema so
    // admission weights and streaming row-byte estimates match live memory.
    let vector_field = if Q::quantization_type() == QuantizationType::Flat {
        options
            .dataset
            .as_ref()
            .and_then(|ds| {
                let (_, element_type) = get_vector_type(ds.schema(), &options.column).ok()?;
                let dim = utils::get_vector_dim(ds.schema(), &options.column).ok()?;
                Some(Field::new(
                    quantizer.column(),
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", element_type, true)),
                        dim as i32,
                    ),
                    true,
                ))
            })
            .unwrap_or_else(|| quantizer.field())
    } else {
        quantizer.field()
    };
    let mut storage_fields = vec![identity_field.clone(), vector_field];
    storage_fields.extend(quantizer.extra_fields());
    let storage_schema = Arc::new(arrow_schema::Schema::new(storage_fields));
    let flat_stream_config = is_flat_subindex.then(|| streaming::FreshFlatStreamConfig {
        identity_field,
        store: options.store.clone(),
        storage_path: options.index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME),
        format_version: options.format_version,
        transpose_codes: options.transpose_codes,
        column: options.column.clone(),
        quantizer: quantizer.clone(),
        storage_schema: Arc::clone(&storage_schema),
        frag_reuse_index: options.frag_reuse_index.clone(),
        memory_budget_bytes: limits.decoded_budget_bytes,
        spill_store: options
            .dataset
            .as_ref()
            .map(|dataset| dataset.session().shared_spill_store()),
    });

    let build_stream = if existing_sources.is_empty() {
        let stream_oversized_flat: Option<OversizedPartitionStreamWithBrokerFn> =
            flat_stream_config.map(|stream_config| -> OversizedPartitionStreamWithBrokerFn {
                Arc::new(move |reader, partition_id, broker| {
                    streaming::make_fresh_flat_stream_writer_with_broker(
                        reader,
                        partition_id,
                        stream_config.clone(),
                        broker,
                    )
                })
            });
        build_fresh_partitions_windowed_with_pool(
            reader.clone(),
            ivf.num_partitions(),
            build_partition,
            limits,
            stream_oversized_flat,
            Some(pool),
        )?
    } else {
        let sources = Arc::new(existing_sources);
        let reassign_ids = Arc::new(reassign_ids);
        let reader_for_merge = reader.clone();
        let reuse_graphs = is_hnsw_subindex
            && Q::quantization_type() != QuantizationType::Rabit
            && !options.optimize_options.as_ref().is_some_and(|o| o.retrain);
        let old_partition_ids = Arc::new(old_partition_ids.to_vec());
        let broker = MemoryPoolBroker::new(pool, "IvfPartitionBuild");
        let merge_concurrency = limits.partition_concurrency.max(1);
        let merge_max_entries = limits.max_entries.max(1);
        let estimated_row_bytes = estimate_schema_row_bytes(&storage_schema);
        // Quantized PQ/RQ merge stages transform/repack buffers (~2x); HNSW
        // builds also hold in-memory graph adjacency + node tables (~256 B/row)
        // plus loaded `OldPartitionGraph` batches (~192 B/old row) when reusing.
        const HNSW_BUILD_GRAPH_BYTES_PER_ROW: usize = 256;
        const HNSW_OLD_GRAPH_BYTES_PER_ROW: usize = 192;
        let per_row_merge_weight = match Q::quantization_type() {
            QuantizationType::Product | QuantizationType::Rabit => {
                estimated_row_bytes.saturating_mul(2)
            }
            _ => estimated_row_bytes,
        }
        .saturating_add(if is_hnsw_subindex {
            HNSW_BUILD_GRAPH_BYTES_PER_ROW
        } else {
            0
        });
        #[cfg(test)]
        let effective_decoded_budget_bytes = RQ_MERGE_WINDOW_BUDGET_OVERRIDE
            .try_with(|override_bytes| limits.decoded_budget_bytes.min((*override_bytes).max(1)))
            .unwrap_or(limits.decoded_budget_bytes);
        #[cfg(not(test))]
        let effective_decoded_budget_bytes = limits.decoded_budget_bytes;
        let compact_shared_outputs = memory_pool::should_compact_shared_outputs(
            broker.pool().as_ref(),
            lance_core::memory::cgroup_memory_limit_bytes(),
            effective_decoded_budget_bytes,
        );
        #[cfg(test)]
        let rq_exec_stats = RQ_MERGE_EXEC_STATS.try_with(Arc::clone).ok();

        let num_partitions = ivf.num_partitions();
        let mut part_rows = Vec::with_capacity(num_partitions);
        let mut part_weights = Vec::with_capacity(num_partitions);
        for partition in 0..num_partitions {
            let old_rows: usize = match old_partition_ids[partition] {
                Some(old_p) => sources
                    .iter()
                    .filter(|s| old_p < s.index.ivf_model().num_partitions())
                    .map(|s| s.index.partition_size(old_p))
                    .sum(),
                None => 0,
            };
            let new_rows = reader_for_merge.partition_size(partition)?;
            let total_rows = old_rows.saturating_add(new_rows);
            let base_weight = if total_rows == 0 {
                0
            } else {
                lance_index::vector::v3::shuffler::conservative_partition_admission_bytes(
                    total_rows,
                    per_row_merge_weight,
                )?
            };
            let old_graph_bytes = if reuse_graphs {
                old_rows.saturating_mul(HNSW_OLD_GRAPH_BYTES_PER_ROW)
            } else {
                0
            };
            part_rows.push(total_rows);
            part_weights.push(base_weight.saturating_add(old_graph_bytes));
        }

        // Legacy column-major (and mixed-layout) `IVF_RQ` sources benefit from
        // batched multi-partition `load_partitions` windows to eliminate
        // repeated per-partition S3 GETs across column-major pages, while still
        // running inside `#14604`'s unified `MemoryPoolBroker`-enforced
        // `BoundedPartitionStream` with `PoolFallback::SplitInto` ->
        // `PoolFallback::StreamExclusive`. Colocated `IVF_RQ` sources already
        // fetch each partition in 1 contiguous GET and run as ordinary
        // per-partition jobs.
        let source_is_colocated: Option<Arc<Vec<bool>>> = if is_flat_subindex
            && Q::quantization_type() == QuantizationType::Rabit
            && sources
                .iter()
                .all(|source| source.index.as_any().is::<IVFIndex<S, Q>>())
            && is_strictly_increasing_old_partitions(&old_partition_ids)
        {
            let flags: Vec<bool> = sources
                .iter()
                .map(|source| {
                    let ivf_idx = source
                        .index
                        .as_any()
                        .downcast_ref::<IVFIndex<S, Q>>()
                        .expect("checked IVFIndex<S, Q> downcast");
                    storage_has_colocated_partition_pages(ivf_idx.storage())
                })
                .collect();
            if !flags.is_empty() && !flags.iter().all(|&c| c) {
                Some(Arc::new(flags))
            } else {
                None
            }
        } else {
            None
        };

        let (
            ordered_windows,
            stream_concurrency,
            stream_max_entries,
            stream_memory_budget_bytes,
            job_list,
        ): (
            bool,
            usize,
            usize,
            usize,
            Vec<Result<WeightedJob<MergeJobOutput>>>,
        ) = if let Some(source_is_colocated) = source_is_colocated {
            // Bound legacy column-major `IVF_RQ` batched windows to <= 32 MiB
            // conservative admission weight (~12.8 MiB decoded Arrow rows) and
            // <= 25% of any finite `MemoryPool`. On constrained cgroups (e.g.
            // 512 MiB -> 128 MiB pool -> 32 MiB window, vs 4 MiB in
            // `limits.window_bytes`), `rq_window_concurrency == 1` keeps
            // multi-partition `load_partitions` batching active inside the
            // strict cgroup budget. On ample hosts, capping per-window weight
            // at 32 MiB avoids glibc multi-arena retention spikes while scaling
            // concurrent windows (`3` for 1-2 sources, `2` for >=3 sources) to
            // keep total in-flight source-read streams around 6-8 so both
            // 2-segment and 4-segment merges beat `base_auto` on latency, S3
            // GETs, and peak VmHWM.
            let pool_window_cap = broker
                .finite_limit()
                .map_or(RQ_MERGE_MAX_WINDOW_BYTES, |limit| {
                    (limit / 4).clamp(1, RQ_MERGE_MAX_WINDOW_BYTES)
                });
            #[cfg(test)]
            let rq_window_bytes = RQ_MERGE_WINDOW_BUDGET_OVERRIDE
                .try_with(|override_bytes| pool_window_cap.min((*override_bytes).max(1)))
                .unwrap_or(pool_window_cap);
            #[cfg(not(test))]
            let rq_window_bytes = pool_window_cap;

            let rq_window_concurrency = if limits.window_concurrency <= 1 {
                1
            } else {
                (6 / sources.len().max(1)).clamp(2, 3)
            };
            let source_read_concurrency = if rq_window_concurrency == 1 {
                1
            } else {
                sources.len().clamp(1, 4)
            };
            let merge_planner = Arc::new(RequestPlanner::try_new(RequestPlannerConfig::default())?);
            let cpu_permits = Arc::new(Semaphore::new(merge_concurrency));

            let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
            let mut batch_start: Option<usize> = None;
            let mut batch_rows = 0usize;
            let mut batch_len = 0usize;
            for p in 0..num_partitions {
                let p_weight = part_weights[p];
                let p_rows = part_rows[p];
                if p_weight > effective_decoded_budget_bytes || p_weight > rq_window_bytes {
                    if let Some(start) = batch_start.take() {
                        ranges.push(start..p);
                        batch_rows = 0;
                        batch_len = 0;
                    }
                    ranges.push(p..p + 1);
                    continue;
                }
                let next_rows = batch_rows.saturating_add(p_rows);
                let next_weight = if next_rows == 0 {
                    0
                } else {
                    lance_index::vector::v3::shuffler::conservative_partition_admission_bytes(
                        next_rows,
                        per_row_merge_weight,
                    )?
                };
                if let Some(start) = batch_start
                    && (next_weight > rq_window_bytes
                        || batch_len >= RQ_MERGE_WINDOW_MAX_PARTITIONS)
                {
                    ranges.push(start..p);
                    batch_start = Some(p);
                    batch_rows = p_rows;
                    batch_len = 1;
                } else {
                    if batch_start.is_none() {
                        batch_start = Some(p);
                    }
                    batch_rows = next_rows;
                    batch_len += 1;
                }
            }
            if let Some(start) = batch_start.take() {
                ranges.push(start..num_partitions);
            }

            let mut built_jobs = Vec::with_capacity(ranges.len());
            for range in ranges {
                let kept_non_empty = range
                    .clone()
                    .filter(|&p| {
                        old_partition_ids[p].is_some_and(|old_p| {
                            sources.iter().any(|s| {
                                old_p < s.index.ivf_model().num_partitions()
                                    && s.index.partition_size(old_p) > 0
                            })
                        })
                    })
                    .count();
                if range.len() < 2 || kept_non_empty < 2 {
                    for p in range {
                        built_jobs.push(Ok(make_single_merge_partition_job::<S, Q>(
                            p,
                            old_partition_ids[p],
                            part_weights[p],
                            effective_decoded_budget_bytes,
                            Arc::clone(&sources),
                            Arc::clone(&reassign_ids),
                            Arc::clone(&reader_for_merge),
                            Arc::clone(&build_partition),
                            Arc::clone(&broker),
                            flat_stream_config.clone(),
                            reuse_graphs,
                            compact_shared_outputs,
                            #[cfg(test)]
                            rq_exec_stats.clone(),
                        )));
                    }
                    continue;
                }

                let window_total_rows: usize = range.clone().map(|p| part_rows[p]).sum();
                let window_weight = if window_total_rows == 0 {
                    0
                } else {
                    lance_index::vector::v3::shuffler::conservative_partition_admission_bytes(
                        window_total_rows,
                        per_row_merge_weight,
                    )?
                };
                let range_for_start = range.clone();
                let sources_win = Arc::clone(&sources);
                let reassign_win = Arc::clone(&reassign_ids);
                let reader_win = Arc::clone(&reader_for_merge);
                let old_pids_win = Arc::clone(&old_partition_ids);
                let build_partition_win = Arc::clone(&build_partition);
                let broker_win = Arc::clone(&broker);
                let merge_planner_win = Arc::clone(&merge_planner);
                let source_is_colocated_win = Arc::clone(&source_is_colocated);
                let cpu_permits_win = Arc::clone(&cpu_permits);
                #[cfg(test)]
                let rq_exec_stats_win = rq_exec_stats.clone();
                let window_entry_limit = partition_window_entry_limit(
                    &range,
                    num_partitions,
                    merge_max_entries,
                    rq_window_concurrency,
                );

                let start = move |mut admission: crate::index::vector::bounded_partition_stream::AdmissionPermit| async move {
                    #[cfg(test)]
                    if let Some(stats) = rq_exec_stats_win.as_ref() {
                        stats
                            .batched_windows
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    let window_len = range_for_start.len();
                    let start_pid = range_for_start.start;

                    // Resolve filters once before loading decoded partitions so
                    // concurrent source tasks never retain decoded data while waiting.
                    for source in sources_win.iter() {
                        let num_parts = source.index.ivf_model().num_partitions();
                        let has_in_bounds = range_for_start.clone().any(|p| {
                            old_pids_win[p].is_some_and(|old_p| {
                                old_p < num_parts && source.index.partition_size(old_p) > 0
                            })
                        });
                        if has_in_bounds {
                            let _ = source.old_data_filter().await?;
                        }
                    }

                    type SourceWindowBatches = Vec<(usize, usize, Vec<RecordBatch>)>;
                    let source_chunks: Vec<SourceWindowBatches> = stream::iter(0..sources_win.len())
                        .map(|source_idx| {
                            let sources = Arc::clone(&sources_win);
                            let old_partition_ids = Arc::clone(&old_pids_win);
                            let merge_planner = Arc::clone(&merge_planner_win);
                            let source_is_colocated = Arc::clone(&source_is_colocated_win);
                            let range = range_for_start.clone();
                            async move {
                                let source = &sources[source_idx];
                                let ivf_idx = source
                                    .index
                                    .as_any()
                                    .downcast_ref::<IVFIndex<S, Q>>()
                                    .ok_or_else(|| {
                                        Error::invalid_input("existing index is not IVF index")
                                    })?;
                                let storage = ivf_idx.storage();
                                let num_parts = storage.num_partitions();
                                let mut local_and_old = Vec::new();
                                for p in range {
                                    if let Some(old_p) = old_partition_ids[p]
                                        && old_p < num_parts
                                        && storage.ivf().partition_size(old_p) > 0
                                    {
                                        local_and_old.push((p - start_pid, old_p));
                                    }
                                }
                                if local_and_old.is_empty() {
                                    return Ok(Vec::new());
                                }
                                let _ = source.old_data_filter().await?;
                                let part_ids: Vec<usize> =
                                    local_and_old.iter().map(|&(_, old_p)| old_p).collect();
                                let loaded = if source_is_colocated[source_idx] {
                                    let part_concurrency = if rq_window_concurrency == 1 {
                                        1
                                    } else {
                                        merge_concurrency.min(part_ids.len().max(1))
                                    };
                                    stream::iter(part_ids)
                                        .map(|old_p| async move {
                                            storage.load_partition(old_p, None).await
                                        })
                                        .buffered(part_concurrency)
                                        .try_collect::<Vec<_>>()
                                        .await?
                                } else {
                                    storage
                                        .load_partitions(&part_ids, merge_planner, None)
                                        .await?
                                };
                                // Defer CPU-bound `unpack_codes` + row filtering to each
                                // partition's `spawn_cpu` build task so unpacked buffers are
                                // allocated and freed on the same CPU worker thread rather
                                // than retaining multi-MiB chunks across Tokio I/O arenas.
                                let mut out = Vec::with_capacity(loaded.len());
                                for ((local_idx, _), part_storage) in
                                    local_and_old.into_iter().zip(loaded)
                                {
                                    let part_batches: Vec<RecordBatch> = part_storage
                                        .to_batches()?
                                        .filter(|b| b.num_rows() > 0)
                                        .collect();
                                    drop(part_storage);
                                    if !part_batches.is_empty() {
                                        out.push((local_idx, source_idx, part_batches));
                                    }
                                }
                                Ok::<_, Error>(out)
                            }
                        })
                        .buffered(source_read_concurrency)
                        .try_collect()
                        .await?;

                    type TaggedBatch = (Option<usize>, RecordBatch);
                    type PartitionWindowInput = (usize, Vec<TaggedBatch>, f64);
                    let mut per_partition_batches: Vec<Vec<TaggedBatch>> =
                        vec![Vec::new(); window_len];
                    for chunks in source_chunks {
                        for (local_idx, source_idx, batches) in chunks {
                            per_partition_batches[local_idx]
                                .extend(batches.into_iter().map(|b| (Some(source_idx), b)));
                        }
                    }

                    let mut per_partition_loss = vec![0.0f64; window_len];
                    for (local_idx, p) in range_for_start.clone().enumerate() {
                        if reader_win.partition_size(p)? > 0 {
                            let read_budget = BoundedReadBudget::PreReserved {
                                budget_bytes: admission.reserved_bytes(),
                            };
                            let mut partition_data = reader_win
                                .read_partition_bounded(p, read_budget)
                                .await?
                                .ok_or_else(|| {
                                    Error::invalid_input(format!("partition {} is empty", p))
                                })?;
                            while let Some(batch) = partition_data.try_next().await? {
                                per_partition_loss[local_idx] += batch
                                    .metadata()
                                    .get(LOSS_METADATA_KEY)
                                    .map(|s| s.parse::<f64>().unwrap_or(0.0))
                                    .unwrap_or(0.0);
                                per_partition_batches[local_idx]
                                    .push((None, batch.drop_column(PART_ID_COLUMN)?));
                            }
                        }
                    }

                    let actual_input_bytes = memory_pool::unique_owned_memory_bytes(
                        per_partition_batches.iter().flatten().map(|(_, b)| b),
                        None,
                    );
                    admission.reconcile(actual_input_bytes);
                    let input_guard = admission.take_broker_lease().map(|lease| {
                        Arc::new(memory_pool::WindowInputGuard::new(
                            lease,
                            per_partition_batches.iter().flatten().map(|(_, b)| b),
                        ))
                    });

                    let inputs: Vec<PartitionWindowInput> = range_for_start
                        .clone()
                        .zip(per_partition_batches)
                        .zip(per_partition_loss)
                        .map(|((p, batches), loss)| (p, batches, loss))
                        .collect();
                    let entry_permits = Arc::new(Semaphore::new(window_entry_limit));
                    let builds: MergeJobStream = admit_partition_inputs(inputs, entry_permits)
                        .map_ok(move |((partition, batches, loss), entry_permit)| {
                            let build_partition = Arc::clone(&build_partition_win);
                            let cpu_permits = Arc::clone(&cpu_permits_win);
                            let broker = Arc::clone(&broker_win);
                            let sources = Arc::clone(&sources_win);
                            let reassign_ids = Arc::clone(&reassign_win);
                            let input_guard = input_guard.clone();
                            async move {
                                let _cpu_permit =
                                    cpu_permits.acquire_owned().await.map_err(|_| {
                                        Error::internal("partition build CPU semaphore was closed")
                                    })?;
                                let (built, output_lease) = spawn_cpu(move || {
                                    let mut unpacked_batches = Vec::with_capacity(batches.len());
                                    for (source_idx, batch) in batches {
                                        if let Some(source_idx) = source_idx {
                                            let mut part_batches = vec![batch];
                                            unpack_and_filter_rq_batches(
                                                &mut part_batches,
                                                sources[source_idx].cached_old_data_filter(),
                                            )?;
                                            filter_reassign_ids_from_batches(
                                                &mut part_batches,
                                                &reassign_ids,
                                            )?;
                                            part_batches.retain(|b| b.num_rows() > 0);
                                            unpacked_batches.extend(part_batches);
                                        } else if batch.num_rows() > 0 {
                                            unpacked_batches.push(batch);
                                        }
                                    }
                                    let mut built = build_partition(
                                        partition,
                                        unpacked_batches,
                                        loss,
                                        Vec::new(),
                                    )?;
                                    let output_lease = if let Some(built_part) = built.as_mut() {
                                        let extra_bytes = if compact_shared_outputs {
                                            built_part.compact_shared_outputs()?;
                                            drop(input_guard);
                                            built_part.owned_memory_bytes(None)
                                        } else {
                                            let covered =
                                                input_guard.as_deref().map(|g| g.covered_memory());
                                            let extra = built_part.owned_memory_bytes(covered);
                                            built_part.attach_shared_input_guard(input_guard);
                                            extra
                                        };
                                        Some(if extra_bytes > 0 {
                                            broker.acquire_or_record_debt(extra_bytes)
                                        } else {
                                            broker.empty_lease()
                                        })
                                    } else {
                                        drop(input_guard);
                                        None
                                    };
                                    Ok::<_, Error>((built, output_lease))
                                })
                                .await?;
                                Ok::<_, Error>((
                                    PartitionBuildResult::built(partition, built),
                                    Some(entry_permit),
                                    output_lease,
                                ))
                            }
                        })
                        .try_buffered(merge_concurrency)
                        .boxed();
                    Ok::<_, Error>(((range_for_start, builds), admission))
                };

                let child_specs: Vec<(usize, Option<usize>, usize)> = range
                    .map(|p| (p, old_partition_ids[p], part_weights[p]))
                    .collect();
                let sources_fb = Arc::clone(&sources);
                let reassign_fb = Arc::clone(&reassign_ids);
                let reader_fb = Arc::clone(&reader_for_merge);
                let build_partition_fb = Arc::clone(&build_partition);
                let broker_fb = Arc::clone(&broker);
                let flat_stream_config_fb = flat_stream_config.clone();
                #[cfg(test)]
                let rq_exec_stats_fb = rq_exec_stats.clone();
                built_jobs.push(Ok(WeightedJob::with_pool_fallback(
                    window_weight,
                    start,
                    move || {
                        vector_memory_pool_spill_metrics()
                            .window_split_events
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let children = child_specs
                            .into_iter()
                            .map(|(p, old_p, p_weight)| {
                                make_single_merge_partition_job::<S, Q>(
                                    p,
                                    old_p,
                                    p_weight,
                                    effective_decoded_budget_bytes,
                                    Arc::clone(&sources_fb),
                                    Arc::clone(&reassign_fb),
                                    Arc::clone(&reader_fb),
                                    Arc::clone(&build_partition_fb),
                                    Arc::clone(&broker_fb),
                                    flat_stream_config_fb.clone(),
                                    reuse_graphs,
                                    compact_shared_outputs,
                                    #[cfg(test)]
                                    rq_exec_stats_fb.clone(),
                                )
                            })
                            .collect();
                        PoolFallback::SplitInto(children)
                    },
                )));
            }

            (
                true,
                rq_window_concurrency,
                rq_window_concurrency,
                effective_decoded_budget_bytes.max(rq_window_bytes),
                built_jobs,
            )
        } else {
            let built_jobs = (0..num_partitions)
                .map(|partition| {
                    Ok(make_single_merge_partition_job::<S, Q>(
                        partition,
                        old_partition_ids[partition],
                        part_weights[partition],
                        effective_decoded_budget_bytes,
                        Arc::clone(&sources),
                        Arc::clone(&reassign_ids),
                        Arc::clone(&reader_for_merge),
                        Arc::clone(&build_partition),
                        Arc::clone(&broker),
                        flat_stream_config.clone(),
                        reuse_graphs,
                        compact_shared_outputs,
                        #[cfg(test)]
                        rq_exec_stats.clone(),
                    ))
                })
                .collect();
            (
                false,
                merge_concurrency,
                merge_max_entries,
                effective_decoded_budget_bytes,
                built_jobs,
            )
        };

        let bounded_windows = BoundedPartitionStream::try_new_with_memory_pool(
            stream::iter(job_list),
            stream_concurrency,
            stream_memory_budget_bytes,
            stream_max_entries,
            broker,
        )?;
        if ordered_windows {
            order_merge_window_streams(bounded_windows)
                .map_ok(|window| {
                    let Budgeted {
                        value: builds,
                        permit,
                        entry_permit,
                        output_lease: _,
                    } = window;
                    debug_assert!(entry_permit.is_none());
                    builds.map_ok(move |(result, entry_permit, output_lease)| Budgeted {
                        value: result,
                        permit: permit.clone(),
                        entry_permit,
                        output_lease,
                    })
                })
                .try_flatten()
                .boxed()
        } else {
            bounded_windows
                .map_ok(|window| {
                    let Budgeted {
                        value: (_range, builds),
                        permit,
                        entry_permit,
                        output_lease: _,
                    } = window;
                    debug_assert!(entry_permit.is_none());
                    builds.map_ok(move |(result, entry_permit, output_lease)| Budgeted {
                        value: result,
                        permit: permit.clone(),
                        entry_permit,
                        output_lease,
                    })
                })
                .try_flatten_unordered(Some(stream_concurrency))
                .boxed()
        }
    };
    write_partition_stream(options, ivf, quantizer, reader.total_loss(), build_stream).await
}

pub(super) async fn write_partition_stream<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
    ivf: &IvfModel,
    quantizer: &Q,
    shuffle_loss: Option<f64>,
    build_stream: BuildStream,
) -> Result<Vec<IndexFile>> {
    let target = MergeTarget {
        store: &options.store,
        index_dir: &options.index_dir,
        format_version: options.format_version,
        distance_type: options.distance_type,
        transpose_codes: options.transpose_codes,
        progress: options.progress.clone(),
        shuffle_loss: Some(shuffle_loss),
        write_pipeline_depth: options.merge_write_pipeline_depth,
        non_colocated_writer_cache_bytes: None,
    };
    let layout = merge_layout::<S, Q>(
        quantizer,
        options.sub_index_params.as_ref(),
        options.transpose_codes,
        options.writes_row_addr_identity(),
    )?;
    merge_partitions(ivf, target, layout, build_stream).await
}

/// Pairwise f32 L2 for this build. The metric here is the user's metric,
/// before cosine training normalizes its vectors and switches to L2.
pub(super) fn build_l2<S: IvfSubIndex, Q: Quantization>(metric: DistanceType) -> F32L2Kernel {
    if S::name() == HNSW::name()
        && Q::quantization_type() == QuantizationType::Flat
        && metric == DistanceType::L2
    {
        F32L2Kernel::FourAccumulators
    } else {
        F32L2Kernel::Standard
    }
}

pub(super) async fn train_ivf<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
) -> Result<IvfModel> {
    let Some(dataset) = options.dataset.as_ref() else {
        return Err(Error::invalid_input(
            "dataset not set before loading or building IVF",
        ));
    };
    let dim = utils::get_vector_dim(dataset.schema(), &options.column)?;
    let ivf_params = options
        .ivf_params
        .as_ref()
        .ok_or(Error::invalid_input("IVF build params not set"))?;

    // For fresh V3 CPU IVF_PQ builds (where merge writes full shuffle loss),
    // automatically engage streaming IVF training when the nominal training
    // sample would exceed the process memory budget.
    let auto_ivf_params = if S::name() == lance_index::vector::flat::index::FlatIndex::name()
        && Q::quantization_type() == QuantizationType::Product
        && options.optimize_options.is_none()
    {
        let (vector_type, element_type) = get_vector_type(dataset.schema(), &options.column)?;
        let is_fsl = matches!(vector_type, DataType::FixedSizeList(_, _));
        let memory_limit = effective_memory_limit_bytes();
        if crate::index::vector::ivf::needs_auto_streaming_ivf_check(
            ivf_params,
            dim,
            &element_type,
            options.distance_type,
            is_fsl,
            memory_limit,
        ) {
            let dataset_rows = match options.fragment_filter.as_deref() {
                Some(fragment_ids) => dataset.count_rows_in_fragments(fragment_ids).await?,
                None => dataset.count_rows(None).await?,
            };
            let adjusted = crate::index::vector::ivf::auto_streaming_ivf_params(
                ivf_params,
                dataset_rows,
                dim,
                &element_type,
                options.distance_type,
                is_fsl,
                memory_limit,
            );
            if let Some(params) = &adjusted {
                info!(
                    "Auto-enabled streaming IVF training for fresh CPU IVF_PQ build: \
                     num_partitions={:?}, sample_rate={}, streaming_sample_rate={:?}, \
                     streaming_coreset_rate={:?}, memory_limit_bytes={:?}",
                    params.num_partitions,
                    params.sample_rate,
                    params.streaming_sample_rate,
                    params.streaming_coreset_rate,
                    memory_limit,
                );
            }
            adjusted
        } else {
            None
        }
    } else {
        None
    };
    let effective_ivf_params = auto_ivf_params.as_ref().unwrap_or(ivf_params);

    // The merge replaces the model's loss with the shuffle's.
    crate::index::vector::ivf::build_ivf_model_with_options(
        dataset,
        &options.column,
        dim,
        options.distance_type,
        effective_ivf_params,
        options.fragment_filter.as_deref(),
        options.progress.clone(),
        crate::index::vector::ivf::IvfTraining::IndexBuild(options.f32_l2()),
    )
    .await
}

/// Peak co-resident bytes per training row during PQ residual computation and
/// codebook training. Accounts for `Int8 -> Float32` (`1 + 4`) and
/// `Float16 -> Float32` (`2 + 4`) widening where both buffers are live at once.
fn peak_pq_training_row_bytes(dim: usize, element_type: &DataType) -> usize {
    let bytes_per_dim = match element_type {
        DataType::Int8 => 5,
        DataType::Float16 => 6,
        DataType::Float32 => 4,
        DataType::Float64 => 8,
        other => other.primitive_width().unwrap_or(4),
    };
    dim.saturating_mul(bytes_per_dim).max(1)
}

/// Minimum rows preserved when bounding an 8-bit PQ sample (`256 * 16`),
/// clamped to the caller's requested `sample_size_hint`.
const MIN_BOUNDED_PQ_SAMPLE_ROWS: usize = 256 * 16;

fn bounded_pq_sample_size_for_limit(
    sample_size_hint: usize,
    dim: usize,
    element_type: &DataType,
    memory_limit: Option<u64>,
) -> usize {
    let Some(limit) = memory_limit.filter(|&l| l > 0) else {
        return sample_size_hint;
    };
    let pq_sample_budget = (limit / 4) as u128;
    let peak_row_bytes = peak_pq_training_row_bytes(dim, element_type) as u128;
    if (sample_size_hint as u128).saturating_mul(peak_row_bytes) <= pq_sample_budget {
        return sample_size_hint;
    }
    let min_rows = MIN_BOUNDED_PQ_SAMPLE_ROWS.min(sample_size_hint);
    let budgeted_rows = usize::try_from(pq_sample_budget / peak_row_bytes).unwrap_or(usize::MAX);
    budgeted_rows.max(min_rows).min(sample_size_hint)
}

fn do_compute_residual_inplace<T>(
    centroids: &FixedSizeListArray,
    vectors: FixedSizeListArray,
    distance_type: DistanceType,
) -> Result<FixedSizeListArray>
where
    T: ArrowPrimitiveType,
    T::Native: std::ops::Sub<Output = T::Native> + Copy,
{
    let (part_ids, _) = lance_index::vector::kmeans::compute_partitions_arrow_array(
        centroids,
        &vectors,
        distance_type,
    )?;
    let dimension = centroids.value_length() as usize;
    let centroids_slice = centroids.values().as_primitive::<T>().values();
    let num_centroids = centroids_slice.len() / dimension;
    let (field, size, values_array, nulls) = vectors.into_parts();
    let values = values_array.to_data();
    // Drop the outer handle so the values buffer can be uniquely owned.
    drop(values_array);

    let len = values.len();
    let exact = values.buffers()[0].len() == len * size_of::<T::Native>();
    if nulls.is_none() && values.offset() == 0 && values.nulls().is_none() && exact {
        let buffer = values.buffers()[0].clone();
        drop(values);
        match buffer.into_mutable() {
            Ok(mut buffer) => {
                let data = &mut buffer.typed_data_mut::<T::Native>()[..len];
                for (idx, vector) in data.chunks_exact_mut(dimension).enumerate() {
                    let part_id = part_ids[idx].unwrap_or(0) as usize;
                    if part_id >= num_centroids {
                        return Err(Error::invalid_input(format!(
                            "Compute residual vector: partition id {part_id} is out of range for \
                             {num_centroids} centroids"
                        )));
                    }
                    let c = &centroids_slice[part_id * dimension..(part_id + 1) * dimension];
                    for (v, &cent) in vector.iter_mut().zip(c.iter()) {
                        *v = *v - cent;
                    }
                }
                let residual_arr = PrimitiveArray::<T>::new(
                    arrow_buffer::ScalarBuffer::new(buffer.into(), 0, len),
                    None,
                );
                return Ok(FixedSizeListArray::try_new(
                    field,
                    size,
                    Arc::new(residual_arr),
                    None,
                )?);
            }
            Err(buffer) => {
                let shared =
                    PrimitiveArray::<T>::new(arrow_buffer::ScalarBuffer::new(buffer, 0, len), None);
                let reconstructed =
                    FixedSizeListArray::try_new(field, size, Arc::new(shared), None)?;
                let ivf_transformer = lance_index::vector::ivf::new_ivf_transformer(
                    centroids.clone(),
                    distance_type,
                    vec![],
                );
                return ivf_transformer.compute_residual(&reconstructed);
            }
        }
    }

    let reconstructed =
        FixedSizeListArray::try_new(field, size, arrow_array::make_array(values), nulls)?;
    let ivf_transformer =
        lance_index::vector::ivf::new_ivf_transformer(centroids.clone(), distance_type, vec![]);
    ivf_transformer.compute_residual(&reconstructed)
}

/// Subtract nearest IVF centroids from an owned training sample, reusing its
/// `MutableBuffer` allocation in place whenever uniquely owned.
fn compute_residual_owned(
    centroids: &FixedSizeListArray,
    vectors: FixedSizeListArray,
    distance_type: DistanceType,
) -> Result<FixedSizeListArray> {
    if centroids.value_length() != vectors.value_length() {
        return Err(Error::index(format!(
            "Compute residual vector: centroid and vector length mismatch: centroid: {}, vector: {}",
            centroids.value_length(),
            vectors.value_length(),
        )));
    }
    match (centroids.value_type(), vectors.value_type()) {
        (DataType::Float16, DataType::Float16) => {
            do_compute_residual_inplace::<Float16Type>(centroids, vectors, distance_type)
        }
        (DataType::Float32, DataType::Float32) => {
            do_compute_residual_inplace::<Float32Type>(centroids, vectors, distance_type)
        }
        (DataType::Float64, DataType::Float64) => {
            do_compute_residual_inplace::<Float64Type>(centroids, vectors, distance_type)
        }
        (DataType::Float32, DataType::Int8) => {
            // Widen Int8 -> Float32 once (peak 1 + 4 = 5 B/dim), immediately
            // drop the Int8 buffer, then subtract centroids in place on the
            // uniquely owned Float32 buffer instead of allocating a third copy.
            let widened = vectors.convert_to_floating_point()?;
            drop(vectors);
            do_compute_residual_inplace::<Float32Type>(centroids, widened, distance_type)
        }
        _ => {
            let ivf_transformer = lance_index::vector::ivf::new_ivf_transformer(
                centroids.clone(),
                distance_type,
                vec![],
            );
            ivf_transformer.compute_residual(&vectors)
        }
    }
}

#[instrument(name = "load_or_build_quantizer", level = "debug", skip_all)]
pub(super) async fn train_quantizer<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
    ivf: &IvfModel,
) -> Result<Q> {
    let Some(dataset) = options.dataset.as_ref() else {
        return Err(Error::invalid_input(
            "dataset not set before loading or building quantizer",
        ));
    };

    // A zero-row sample gets the column's vector shape without reading any rows.
    // Apply the type changes from training before validating the supplied artifact.
    if let Some(quantizer_params) = options.quantizer_params.as_ref()
        && quantizer_params.is_precomputed()
    {
        info!("Precomputed quantizer provided, skipping training data sampling");
        let empty_sample = utils::maybe_sample_training_data(
            dataset,
            &options.column,
            0,
            options.fragment_filter.as_deref(),
        )
        .await?;
        // Mirrors the training path only: `normalize_fsl_owned` is float-only, so `Int8` +
        // Cosine is rejected here exactly as it is there. This is parity, not a restriction
        // of this fast path; if normalization learns `Int8`, this step follows.
        let empty_sample = if options.distance_type == DistanceType::Cosine {
            lance_linalg::kernels::normalize_fsl_owned(empty_sample)?
        } else {
            empty_sample
        };
        let empty_sample = if Q::use_residual(options.distance_type) {
            empty_sample.convert_to_floating_point()?
        } else {
            empty_sample
        };
        return Q::build_precomputed(&empty_sample, options.distance_type, quantizer_params);
    }

    let requested_sample_size = match &options.quantizer_params {
        Some(params) => params.try_sample_size()?,
        None => 256 * 256, // here it must be retrain, let's just set sample size to the default value
    };
    let sample_size_hint = if Q::quantization_type() == QuantizationType::Product {
        let (_, element_type) = get_vector_type(dataset.schema(), &options.column)?;
        let dim = utils::get_vector_dim(dataset.schema(), &options.column)?;
        bounded_pq_sample_size_for_limit(
            requested_sample_size,
            dim,
            &element_type,
            effective_memory_limit_bytes(),
        )
    } else {
        requested_sample_size
    };

    let start = std::time::Instant::now();
    info!(
        "loading training data for quantizer. sample size: {}",
        sample_size_hint
    );
    let training_data = utils::maybe_sample_training_data(
        dataset,
        &options.column,
        sample_size_hint,
        options.fragment_filter.as_deref(),
    )
    .await?;
    info!(
        "Finished loading training data in {:02} seconds",
        start.elapsed().as_secs_f32()
    );

    let quantizer_params = options
        .quantizer_params
        .clone()
        .ok_or(Error::invalid_input("quantizer build params not set"))?;
    // Admission can wait on a mutex and memory discovery reads cgroup files.
    // Complete that setup on a blocking worker, leaving only computation below.
    let preparation_span = tracing::Span::current();
    let dispatcher = tracing::dispatcher::get_default(Clone::clone);
    let build_quantizer = tokio::task::spawn_blocking(move || {
        tracing::dispatcher::with_default(&dispatcher, || {
            preparation_span.in_scope(|| Q::prepare_build(quantizer_params))
        })
    })
    .await??;
    let distance_type = options.distance_type;
    let centroids = ivf.centroids.clone();
    let residual_span = span!(Level::INFO, "compute residual for PQ training");
    let training_span = span!(Level::INFO, "train quantizer");
    spawn_cpu(move || {
        let training_data = utils::prepare_quantizer_training_data(training_data, distance_type)?;
        let training_data = if Q::use_residual(distance_type) {
            let centroids = centroids.as_ref().ok_or_else(|| {
                Error::invalid_input("missing IVF centroids for residual training")
            })?;
            residual_span
                .in_scope(|| compute_residual_owned(centroids, training_data, DistanceType::L2))?
        } else {
            training_data
        };

        training_span.in_scope(|| {
            info!("Start to train quantizer");
            let start = std::time::Instant::now();
            let quantizer = build_quantizer(&training_data, DistanceType::L2)?;
            info!(
                "Trained quantizer in {:02} seconds",
                start.elapsed().as_secs_f32()
            );
            Ok(quantizer)
        })
    })
    .await
}

pub(super) async fn open_precomputed_partition_artifact<
    S: IvfSubIndex + 'static,
    Q: Quantization + 'static,
>(
    options: &BuildOptions<S, Q>,
    ivf: &IvfModel,
    quantizer: &Q,
    has_input_stream: bool,
) -> Result<Option<PartitionArtifactShuffleReader>> {
    let Some(params) = &options.ivf_params else {
        return Ok(None);
    };
    let Some(uri) = params.precomputed_partition_artifact_uri.as_deref() else {
        return Ok(None);
    };
    let dataset = options.dataset.as_ref().ok_or_else(|| {
        Error::internal("dataset must be set before opening a partition artifact")
    })?;
    if has_input_stream {
        return Err(Error::invalid_input(
            "precomputed_partition_artifact_uri cannot be combined with an input stream",
        ));
    }
    // Use the quantizer's physical code width, including packed 4-bit codes.
    let code_field = quantizer.field();
    let code_width = match code_field.data_type() {
        DataType::FixedSizeList(_, width)
            if Q::quantization_type() == QuantizationType::Product && *width > 0 =>
        {
            *width
        }
        _ => {
            return Err(Error::invalid_input(
                "precomputed_partition_artifact_uri requires product quantization with a positive code width",
            ));
        }
    };
    let reader = PartitionArtifactShuffleReader::try_open(
        dataset.session().store_registry(),
        uri,
        params.storage_options.as_ref(),
        ivf.num_partitions(),
        code_width,
    )
    .await?;
    // A fixed-size list contributes at most one vector per live row. A
    // multivector list can contribute more, and either can omit invalid vectors.
    let (vector_type, _) = get_vector_type(dataset.schema(), &options.column)?;
    if matches!(vector_type, DataType::FixedSizeList(_, _)) {
        let live_rows = dataset.count_rows(None).await?;
        if reader.num_rows() > live_rows {
            return Err(Error::invalid_input(format!(
                "partition artifact has {} encoded vectors for column '{}', exceeding the {live_rows} live rows in dataset version {}",
                reader.num_rows(),
                options.column,
                dataset.version().version
            )));
        }
    }
    Ok(Some(reader))
}

pub(super) async fn num_rows_to_shuffle<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
) -> Result<Option<u64>> {
    let Some(dataset) = options.dataset.as_ref() else {
        return Ok(None);
    };
    match &options.fragment_filter {
        Some(fragment_ids) => Ok(Some(
            dataset
                .count_rows_in_existing_fragments(fragment_ids)
                .await? as u64,
        )),
        None => Ok(Some(dataset.count_rows(None).await? as u64)),
    }
}

pub(super) async fn dataset_shuffle_input<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
) -> Result<BatchStream> {
    let Some(dataset) = options.dataset.as_ref() else {
        return Err(Error::invalid_input("dataset not set before shuffling"));
    };

    let stream = match options
        .ivf_params
        .as_ref()
        .and_then(|p| p.precomputed_shuffle_buffers.as_ref())
    {
        Some((uri, _)) => {
            let uri = to_local_path(uri);
            // the uri points to data directory,
            // so need to trim the "data" suffix for reading the dataset
            let uri = uri.trim_end_matches("data");
            log::info!("shuffle with precomputed shuffle buffers from {}", uri);
            let ds = Dataset::open(uri).await?;
            ds.scan().try_into_stream().await?
        }
        _ => {
            return scan_dataset_vectors_with_memory_limit(
                dataset,
                &options.column,
                options.fragment_filter.as_deref(),
                options.address_domain,
                lance_core::memory::cgroup_memory_limit_bytes(),
                lance_index::vector::v3::shuffler::memory::finite_pool_limit_u64(
                    options.memory_pool.as_ref(),
                ),
            )
            .await;
        }
    };

    // A precomputed shuffle buffer names its identity `row_id`: it cannot use
    // the reserved `_rowid`. The scan branch above returns already renamed.
    Ok(rename_identity_column_to_row_id(stream).boxed())
}

/// Scan `dataset`'s vectors for a build to absorb.
///
/// `address_domain` is the domain the segment being written stores: a fresh
/// build is always in the row-address domain, while one extending a segment
/// built before the migration keeps taking row ids. Without stable row ids the
/// two columns hold the same numbers either way.
///
/// Either way the stream it returns names that identity `_rowid`, the one name
/// the build pipeline carries, so no caller has to know which column the scan
/// asked for.
pub(super) async fn scan_dataset_vectors(
    dataset: &Dataset,
    column: &str,
    fragment_filter: Option<&[u32]>,
    address_domain: bool,
) -> Result<BatchStream> {
    scan_dataset_vectors_with_memory_limit(
        dataset,
        column,
        fragment_filter,
        address_domain,
        lance_core::memory::cgroup_memory_limit_bytes(),
        None,
    )
    .await
}

pub(super) async fn scan_dataset_vectors_with_memory_limit(
    dataset: &Dataset,
    column: &str,
    fragment_filter: Option<&[u32]>,
    address_domain: bool,
    cgroup_memory_limit: Option<u64>,
    pool_memory_limit: Option<u64>,
) -> Result<BatchStream> {
    log::info!("shuffle column {} over dataset", column);
    let mut builder = dataset.scan();
    builder
        .batch_readahead(get_num_compute_intensive_cpus())
        .project(&[column])?;
    if address_domain {
        builder.with_row_address();
    } else {
        builder.with_row_id();
    }

    // Apply fragment filter for distributed indexing
    if let Some(fragment_ids) = fragment_filter {
        log::info!(
            "applying fragment filter for distributed indexing: {:?}",
            fragment_ids
        );
        builder.with_fragments(dataset.get_existing_fragment_metadata_from_ids(fragment_ids));
    }

    let (vector_type, _) = get_vector_type(dataset.schema(), column)?;
    let is_multivector = matches!(vector_type, datatypes::DataType::List(_));
    let cgroup_batch_bytes = constrained_vector_batch_bytes_for_limit(cgroup_memory_limit);
    let pool_batch_bytes = lance_core::memory::constrained_cgroup_limit_bytes(pool_memory_limit)
        .map(|limit| (limit / 8).clamp(1, RAW_VECTOR_FETCH_BYTES as u64) as usize);
    let constrained_bytes = match (cgroup_batch_bytes, pool_batch_bytes) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    if let Some(batch_bytes) = constrained_bytes {
        configure_constrained_vector_scan(&mut builder, dataset, column, batch_bytes)?;
    }
    if is_multivector {
        // A scan batch stays near the vector byte budget however many
        // vectors a row holds, and a row over that is sliced, so the
        // read-ahead and each transform are bounded in bytes.
        let field = dataset
            .schema()
            .field(column)
            .ok_or_else(|| Error::invalid_input(format!("column {} not found", column)))?;
        let vector_bytes = multivector_row_bytes(&field.data_type(), 1)?;
        let budget = constrained_bytes.unwrap_or(RAW_VECTOR_FETCH_BYTES);
        if constrained_bytes.is_none() {
            let num_rows = match fragment_filter {
                Some(ids) => dataset.count_rows_in_existing_fragments(ids).await?,
                None => dataset.count_rows(None).await?,
            };
            let vectors_per_row = Box::pin(estimate_multivector_vectors_per_row(
                dataset,
                column,
                num_rows,
                fragment_filter,
            ))
            .await?;
            let (batch_size, readahead) = multivector_scan_shape(
                vectors_per_row.saturating_mul(vector_bytes),
                get_num_compute_intensive_cpus(),
            );
            builder.batch_size(batch_size).batch_readahead(readahead);
        }
        let max_vectors = (budget / vector_bytes).max(1);
        let column = column.to_owned();
        let slices = rename_identity_column_to_row_id(builder.try_into_stream().await?)
            .map(move |batch| {
                split_multivector_rows(&batch?, &column, max_vectors)
                    .map(|slices| stream::iter(slices.into_iter().map(Ok)))
            })
            .try_flatten();
        return Ok(slices.boxed());
    }
    Ok(rename_identity_column_to_row_id(builder.try_into_stream().await?).boxed())
}

/// Quantize selected raw vectors under the final model and shuffle them once.
/// Preassigned partition ids are preserved, regardless of how they were chosen.
pub(super) async fn shuffle_and_quantize<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
    ivf: &IvfModel,
    quantizer: &Q,
    data: BatchStream,
    shuffler: &dyn Shuffler,
    split_budget: Option<Arc<SplitShuffleBudget>>,
) -> Result<Arc<dyn ShuffleReader>> {
    let code_column = quantizer.column();

    let centroids = ivf
        .centroids
        .clone()
        .ok_or_else(|| Error::invalid_input("IVF centroids not set before shuffling"))?;
    let f32_l2 = options.f32_l2();
    let transformer = Arc::new(if f32_l2 == F32L2Kernel::FourAccumulators {
        IvfTransformer::new_flat_with_l2(
            centroids,
            options.distance_type,
            &options.column,
            None,
            f32_l2,
        )
    } else {
        lance_index::vector::ivf::new_ivf_transformer_with_quantizer(
            centroids,
            options.distance_type,
            &options.column,
            quantizer.clone().into(),
            None,
        )?
    });

    let session = options.dataset.as_ref().map(Dataset::session);
    let shuffle_reader = shuffle_transformed(
        data,
        session.as_ref().map(|session| session.spill_store()),
        Some(Arc::clone(&options.memory_pool)),
        transformer,
        code_column,
        options.ivf_params.as_ref(),
        shuffler,
        split_budget,
    )
    .await?;
    Ok(match shuffle_reader {
        Some(reader) => reader.into(),
        None => {
            log::info!("no data to shuffle");
            Arc::new(IvfShufflerReader::new(
                Arc::new(options.store.clone()),
                options.index_dir.clone(),
                vec![0; ivf.num_partitions()],
                0.0,
            ))
        }
    })
}

pub(super) fn build_partition_fn<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    distance_type: DistanceType,
    quantizer: Q,
    sub_index_params: S::BuildParams,
    column: String,
    frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
    centroids: Option<FixedSizeListArray>,
) -> BuildPartitionFn {
    Arc::new(move |partition_id, batches, loss, old_graphs| {
        let num_rows = batches.iter().map(|b| b.num_rows()).sum::<usize>();
        if num_rows == 0 {
            return Ok(None);
        }
        let (storage, sub_index) = if old_graphs.is_empty() {
            build_index::<S, Q>(
                distance_type,
                quantizer.clone(),
                sub_index_params.clone(),
                batches,
                column.clone(),
                frag_reuse_index.clone(),
                centroids.as_ref().map(|c| c.value(partition_id)),
            )?
        } else {
            merge_partition_graphs::<S, Q>(
                distance_type,
                quantizer.clone(),
                sub_index_params.clone(),
                batches,
                column.clone(),
                frag_reuse_index.clone(),
                old_graphs,
            )?
        };
        BuiltPartition::new::<S, Q>(storage, sub_index, loss).map(Some)
    })
}

#[instrument(name = "build_index", level = "debug", skip_all)]
#[allow(clippy::too_many_arguments)]
pub(super) fn build_index<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    distance_type: DistanceType,
    quantizer: Q,
    sub_index_params: S::BuildParams,
    batches: Vec<RecordBatch>,
    column: String,
    frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
    centroid: Option<ArrayRef>,
) -> Result<(Q::Storage, S)> {
    let frag_reuse_index = frag_reuse_index
        .map(|index| Arc::new(CompactFragReuseIndexHandle(index)) as Arc<dyn RowIdRemapper>);
    let storage =
        StorageBuilder::new_with_remapper(column, distance_type, quantizer, frag_reuse_index)?
            .build(batches)?;
    let storage = storage.with_f32_l2(build_l2::<S, Q>(distance_type));
    // Only the graph build reads the rows a centroid stages.
    let sub_index = match centroid {
        Some(centroid) => S::index_vectors(
            &storage.clone().with_centroid(centroid.as_ref())?,
            sub_index_params,
        )?,
        None => S::index_vectors(&storage, sub_index_params)?,
    };

    Ok((storage.with_f32_l2(F32L2Kernel::Standard), sub_index))
}

/// The HNSW graph of partition `part_id` in each of `existing_indices` that
/// holds rows of it, with the row id of each graph node.
pub(super) async fn load_partition_graphs<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    part_id: usize,
    existing_indices: &[ExistingIndex],
    reassign_ids: &RoaringTreemap,
) -> Result<Vec<OldPartitionGraph>> {
    let mut graphs = Vec::new();
    for source in existing_indices {
        let existing_index = source
            .index
            .as_any()
            .downcast_ref::<IVFIndex<S, Q>>()
            .ok_or(Error::invalid_input("existing index is not IVF index"))?;
        if part_id >= existing_index.ivf_model().num_partitions()
            || existing_index.ivf_model().partition_size(part_id) == 0
        {
            continue;
        }
        // Resolved before the partition loads, as in `take_partition_batches`.
        let old_data_filter = source.old_data_filter().await?;
        let storage = existing_index.load_partition_storage(part_id, None).await?;
        let storage_row_ids = UInt64Array::from_iter_values(storage.row_ids().copied());
        let owned = old_data_filter.map(|filter| filter.filter_row_ids(&storage_row_ids));
        let node_positions = existing_index
            .dropped_row_positions(part_id, storage.len(), None)
            .await?;
        graphs.push(OldPartitionGraph {
            row_ids: old_graph_row_ids(
                &storage_row_ids,
                owned.as_ref(),
                node_positions.as_deref(),
                reassign_ids,
            ),
            graph: existing_index
                .read_sub_index_batch(part_id, None, None)
                .await?,
        });
    }
    Ok(graphs)
}

/// The row id each node of an old partition graph keeps, or `None` for a node
/// the merge must treat as deleted.
///
/// Node `i` addresses storage position `node_positions[i]`, or position `i`
/// when no rows were dropped: deferred compaction drops deleted rows while the
/// storage loads, but graph nodes keep addressing the stored rows by position.
/// A stable-row-id update keeps the row id but supersedes the vector, so a
/// position `owned` marks false must not claim the current copy's row.
/// Nor may a row in `reassign_ids`: a reindexed multivector row can bring a
/// different vector into this partition under the same row id.
fn old_graph_row_ids(
    storage_row_ids: &UInt64Array,
    owned: Option<&BooleanArray>,
    node_positions: Option<&[Option<u32>]>,
    reassign_ids: &RoaringTreemap,
) -> Vec<Option<u64>> {
    let row_id_at = |position: usize| {
        let row_id = storage_row_ids.value(position);
        (owned.is_none_or(|owned| owned.value(position)) && !reassign_ids.contains(row_id))
            .then_some(row_id)
    };
    match node_positions {
        Some(positions) => positions
            .iter()
            .map(|position| position.and_then(|position| row_id_at(position as usize)))
            .collect(),
        None => (0..storage_row_ids.len()).map(row_id_at).collect(),
    }
}

/// Build a partition holding the rows of `batches` from its `old_graphs`.
///
/// Old graph nodes whose rows are not in `batches`, because a split moved
/// them away or their segment may no longer contribute them, count as
/// deleted, and rows of `batches` in no old graph are indexed as one more
/// delta graph. [`choose_merge_strategy_for_rows`] then either rebuilds the partition
/// from scratch or repairs the deleted nodes out of the largest old graph and
/// batch inserts the live rows of the others into it.
///
/// Row ids of `batches` and `old_graphs` are translated through
/// `frag_reuse_index` first, as [`build_index`] does, so a row it
/// drops counts as deleted.
pub(super) fn merge_partition_graphs<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    distance_type: DistanceType,
    quantizer: Q,
    sub_index_params: S::BuildParams,
    batches: Vec<RecordBatch>,
    column: String,
    frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
    old_graphs: Vec<OldPartitionGraph>,
) -> Result<(Q::Storage, S)> {
    let rebuild = |batches| {
        build_index::<S, Q>(
            distance_type,
            quantizer.clone(),
            sub_index_params.clone(),
            batches,
            column.clone(),
            frag_reuse_index.clone(),
            None,
        )
    };
    let remapper = frag_reuse_index
        .clone()
        .map(|index| Arc::new(CompactFragReuseIndexHandle(index)) as Arc<dyn RowIdRemapper>);
    let mut rows = arrow::compute::concat_batches(batches[0].schema_ref(), &batches)?;
    if let Some(remapper) = &remapper {
        let row_id_idx = rows.schema().index_of(ROW_ID)?;
        rows = remapper.remap_row_ids_record_batch(rows, row_id_idx)?;
        if rows.num_rows() == 0 {
            return rebuild(batches);
        }
    }
    let storage_builder =
        StorageBuilder::new_with_remapper(column.clone(), distance_type, quantizer.clone(), None)?;
    let storage_of = |positions: &[u32]| {
        let positions = UInt32Array::from(positions.to_vec());
        storage_builder
            .build(vec![arrow::compute::take_record_batch(&rows, &positions)?])
            .map(|store| store.with_f32_l2(build_l2::<S, Q>(distance_type)))
    };

    let row_positions: HashMap<u64, u32> = rows[ROW_ID]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .enumerate()
        .map(|(position, row_id)| (*row_id, position as u32))
        .collect();
    if row_positions.len() != rows.num_rows() {
        log::warn!("Rebuilding a partition whose rows repeat a row id");
        return rebuild(batches);
    }

    let mut graphs = Vec::with_capacity(old_graphs.len() + 1);
    for old in &old_graphs {
        let graph = HNSW::load(old.graph.clone())?;
        if graph.len() != old.row_ids.len() {
            log::warn!(
                "Rebuilding a partition whose old graph has {} nodes for {} rows",
                graph.len(),
                old.row_ids.len()
            );
            return rebuild(batches);
        }
        if graph.top_level_node().is_none() {
            log::warn!("Rebuilding a partition whose old graph has misaligned levels");
            return rebuild(batches);
        }
        graphs.push(graph);
    }
    let old_row_ids: Vec<Vec<Option<u64>>> = old_graphs
        .iter()
        .map(|old| match &remapper {
            Some(remapper) => old
                .row_ids
                .iter()
                .map(|row_id| row_id.and_then(|id| remapper.remap_row_id(id)))
                .collect(),
            None => old.row_ids.clone(),
        })
        .collect();

    // Node `i` of graph `g` holds row `positions[g][i]` of `rows`; deleted
    // nodes keep a placeholder so node ids stay aligned.
    let mut claimed = vec![false; rows.num_rows()];
    let mut positions: Vec<Vec<u32>> = Vec::with_capacity(old_graphs.len() + 1);
    let mut deleted = Vec::with_capacity(old_graphs.len() + 1);
    for graph_positions in claim_old_nodes(&old_row_ids, &row_positions) {
        let mut graph_deleted = RoaringBitmap::new();
        let graph_positions = graph_positions
            .into_iter()
            .enumerate()
            .map(|(node, position)| match position {
                Some(position) => {
                    claimed[position as usize] = true;
                    position
                }
                None => {
                    graph_deleted.insert(node as u32);
                    u32::MAX
                }
            })
            .collect();
        positions.push(graph_positions);
        deleted.push(graph_deleted);
    }
    let new_positions: Vec<u32> = (0..rows.num_rows() as u32)
        .filter(|position| !claimed[*position as usize])
        .collect();

    // The old graph with the most live rows is the base.
    let live = |g: usize| graphs[g].len() - deleted[g].len() as usize;
    let base = (0..old_graphs.len())
        .max_by_key(|g| live(*g))
        .expect("old_graphs is not empty");
    // The strategy depends only on row counts, so a rebuild is chosen
    // before the new rows are indexed as a graph it would discard.
    let mut delta_rows = SegmentRows {
        rows: new_positions.len(),
        dead_rows: 0,
    };
    for g in (0..old_graphs.len()).filter(|g| *g != base) {
        delta_rows.rows += graphs[g].len();
        delta_rows.dead_rows += deleted[g].len() as usize;
    }
    let base_rows = SegmentRows {
        rows: graphs[base].len(),
        dead_rows: deleted[base].len() as usize,
    };
    let strategy = choose_merge_strategy_for_rows(base_rows, delta_rows, &mut rand::rng());
    if strategy == DeltaMergeStrategy::Rebuild {
        return rebuild(batches);
    }

    if !new_positions.is_empty() {
        let new_graph = S::index_vectors(&storage_of(&new_positions)?, sub_index_params)?;
        graphs.push(HNSW::load(new_graph.to_batch()?)?);
        positions.push(new_positions);
        deleted.push(RoaringBitmap::new());
    }
    graphs.swap(0, base);
    positions.swap(0, base);
    deleted.swap(0, base);

    let partition: Vec<PartitionGraph<'_>> = graphs
        .iter()
        .zip(&deleted)
        .map(|(graph, deleted)| PartitionGraph { graph, deleted })
        .collect();

    // A batched insert keeps the base's deleted nodes, but these rows are
    // gone from the partition, so they are repaired out first.
    let (repaired, base_positions) =
        if strategy == DeltaMergeStrategy::BatchedInsert && !deleted[0].is_empty() {
            let mut kept = Vec::with_capacity(positions[0].len());
            let new_ids: Vec<Option<u32>> = positions[0]
                .iter()
                .enumerate()
                .map(|(node, position)| {
                    (!deleted[0].contains(node as u32)).then(|| {
                        kept.push(*position);
                        (kept.len() - 1) as u32
                    })
                })
                .collect();
            let graph = remap_graph_repair(&old_graphs[base].graph, &new_ids, &storage_of(&kept)?)?;
            (Some(HNSW::load(graph)?), kept)
        } else {
            (None, std::mem::take(&mut positions[0]))
        };
    let no_deleted = RoaringBitmap::new();
    let base = match &repaired {
        Some(graph) => PartitionGraph {
            graph,
            deleted: &no_deleted,
        },
        None => partition[0],
    };
    positions[0] = base_positions;

    let merged = merge_deltas_with(strategy, &base, &partition[1..], |rows| {
        let rows: Vec<u32> = rows
            .iter()
            .map(|row| positions[row.graph][row.row as usize])
            .collect();
        storage_of(&rows)
    })?;
    Ok((
        merged.storage.with_f32_l2(F32L2Kernel::Standard),
        S::load(merged.graph.to_batch()?)?,
    ))
}

/// The identity field the auxiliary file of an `S`/`Q` segment is written
/// with. Every path that writes one -- ordinary, streamed and remapped
/// partitions alike -- takes its column name from here.
///
/// The name follows from the version the segment will be stamped with,
/// through the one rule a reader checks it against
/// (`identity_column_for_version`); nothing picks the name on its own.
pub(super) fn segment_identity_field<S: IvfSubIndex, Q: Quantization>(
    writes_row_addr_identity: bool,
) -> Result<arrow_schema::Field> {
    let index_type_name = index_type_string(S::name().try_into()?, Q::quantization_type());
    let index_version = if writes_row_addr_identity {
        VECTOR_ROW_ADDR_DOMAIN_VERSION
    } else {
        IndexType::try_from(index_type_name.as_str())?.row_id_domain_version() as u32
    };
    Ok(if identity_column_for_version(index_version) == ROW_ADDR {
        ROW_ADDR_FIELD.as_ref().clone()
    } else {
        ROW_ID_FIELD.as_ref().clone()
    })
}

pub(super) fn merge_layout<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    quantizer: &Q,
    sub_index_params: Option<&S::BuildParams>,
    transpose_codes: bool,
    writes_row_addr_identity: bool,
) -> Result<MergeLayout> {
    let quantization_type = Q::quantization_type();
    let index_type_name = index_type_string(S::name().try_into()?, quantization_type);
    let identity_field = segment_identity_field::<S, Q>(writes_row_addr_identity)?;
    let mut storage_fields = vec![identity_field.clone(), quantizer.field()];
    storage_fields.extend(quantizer.extra_fields());
    let transposed = match quantization_type {
        QuantizationType::Product | QuantizationType::Rabit => transpose_codes,
        _ => false,
    };
    // For now, each partition's metadata is just the quantizer,
    // it's all the same for now, so we just take the first one
    let mut metadata = quantizer.metadata(Some(QuantizationMetadata {
        codebook_position: Some(0),
        codebook: None,
        transposed,
    }));
    let extra_buffer = metadata.extra_metadata()?;
    Ok(MergeLayout {
        quantization_type,
        identity_field,
        storage_fields,
        index_schema: S::schema().as_ref().try_into()?,
        sub_index_metadata_key: S::metadata_key(),
        empty_partition_metadata: S::empty_partition_metadata(sub_index_params).unwrap_or_default(),
        index_type: index_type_name,
        quantizer_metadata: QuantizerMetadataWriter {
            extra_buffer,
            serialize: Box::new(move |buffer_index| {
                if let Some(idx) = buffer_index {
                    metadata.set_buffer_index(idx);
                }
                Ok(serde_json::to_string(&metadata)?)
            }),
        },
    })
}

#[cfg(test)]
pub(in crate::index::vector) mod tests {
    use super::*;
    use arrow_array::{Float32Array, ListArray, RecordBatchIterator};
    use arrow_buffer::OffsetBuffer;
    use lance_index::vector::flat::index::{FlatIndex, FlatQuantizer};
    use lance_index::vector::hnsw::builder::HnswBuildParams;
    use lance_index::vector::pq::ProductQuantizer;
    use lance_index::vector::sq::{
        ScalarQuantizer,
        builder::{SQBuildParams, SqInputSpace, SqModel},
        storage::ScalarQuantizationMetadata,
    };
    use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::Notify;
    use uuid::Uuid;

    fn vectors(values: Vec<f32>) -> ArrayRef {
        Arc::new(FixedSizeListArray::try_new_from_values(Float32Array::from(values), 1).unwrap())
    }

    #[test]
    fn grouped_artifact_build_limits_only_lower_live_window_count() {
        let standard = PreparedShuffle::ordinary(Arc::new(EmptyReader));
        let grouped = PreparedShuffle {
            reader: Arc::new(EmptyReader),
            grouped_artifact: true,
        };
        let defaults = fresh_partition_build_limits_for_limit(None, false, 8);
        let constrained = fresh_partition_build_limits_for_limit(Some(384 * 1024 * 1024), false, 8);
        assert_eq!(standard.fresh_build_limits(defaults), defaults);
        assert_eq!(
            grouped.fresh_build_limits(defaults),
            FreshPartitionBuildLimits {
                window_concurrency: 2,
                ..defaults
            }
        );
        assert_eq!(grouped.fresh_build_limits(constrained), constrained);
        assert!(matches!(
            grouped.into_input(),
            VectorInput::PreparedGroupedArtifact(_)
        ));
        assert!(matches!(standard.into_input(), VectorInput::Prepared(_)));
    }

    #[test]
    fn hnsw_build_l2_scope() {
        assert_eq!(
            build_l2::<HNSW, FlatQuantizer>(DistanceType::L2),
            F32L2Kernel::FourAccumulators
        );
        assert_eq!(
            build_l2::<HNSW, FlatQuantizer>(DistanceType::Cosine),
            F32L2Kernel::Standard
        );
        assert_eq!(
            build_l2::<FlatIndex, FlatQuantizer>(DistanceType::L2),
            F32L2Kernel::Standard
        );
        assert_eq!(
            build_l2::<HNSW, ProductQuantizer>(DistanceType::L2),
            F32L2Kernel::Standard
        );
        assert_eq!(
            build_l2::<HNSW, ScalarQuantizer>(DistanceType::L2),
            F32L2Kernel::Standard
        );
    }

    async fn dataset() -> Dataset {
        let batch =
            RecordBatch::try_from_iter([("vec", vectors(vec![0.0, 1.0, 9.0, 10.0]))]).unwrap();
        Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(crate::dataset::WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    fn options<S: IvfSubIndex>(
        dataset: &Dataset,
        id: Uuid,
        params: S::BuildParams,
    ) -> BuildOptions<S, FlatQuantizer> {
        BuildOptions::new(
            dataset.clone(),
            "vec".into(),
            dataset.indices_dir().join(id.to_string()),
            DistanceType::L2,
            Some(create_owned_ivf_shuffler(2, dataset_format_version(dataset), None).unwrap()),
            None,
            None,
            params,
            None,
            fresh_vector_build_address_domain(dataset, None),
        )
    }

    /// The dataset's rows with the identity a build of it carries: a fresh
    /// build is in the row-address domain, and the pipeline names that one
    /// identity `_rowid` whichever domain its values are in.
    pub(in crate::index::vector) async fn scan_build_identities(
        dataset: &Dataset,
    ) -> Result<RecordBatch> {
        let mut scan = dataset.scan();
        if dataset.manifest.uses_stable_row_ids() {
            scan.with_row_address();
        } else {
            scan.with_row_id();
        }
        lance_index::vector::storage::batch_with_row_id_identity(scan.try_into_batch().await?)
    }

    async fn open<S: IvfSubIndex + 'static>(
        dataset: &Dataset,
        id: Uuid,
    ) -> Arc<IVFIndex<S, FlatQuantizer>> {
        Arc::new(
            IVFIndex::try_new(
                dataset.table_state.storage.clone(),
                dataset.indices_dir(),
                id,
                None,
                dataset.table_state.metadata_cache.as_ref(),
                dataset.index_cache.for_index(&id, None),
                HashMap::new(),
                Default::default(),
            )
            .await
            .unwrap(),
        )
    }

    fn model() -> IvfModel {
        IvfModel::new(vectors(vec![0.0, 10.0]).as_fixed_size_list().clone(), None)
    }

    #[tokio::test]
    async fn hnsw_build_shuffles_a_stream_only_vector_column() -> Result<()> {
        let dataset = dataset().await;
        let id = Uuid::new_v4();
        let mut builder = IvfIndexBuilder::<HNSW, FlatQuantizer>::new(
            dataset.clone(),
            "embedding".into(),
            dataset.indices_dir().join(id.to_string()),
            DistanceType::L2,
            create_owned_ivf_shuffler(2, dataset_format_version(&dataset), None)?,
            None,
            None,
            HnswBuildParams::default(),
            None,
        )?;
        let batch = RecordBatch::try_from_iter([
            (ROW_ID, Arc::new(UInt64Array::from(vec![0])) as ArrayRef),
            ("embedding", vectors(vec![9.0])),
        ])?;
        builder
            .with_ivf(model())
            .with_quantizer(FlatQuantizer::new(1, DistanceType::L2))
            .shuffle_data(Some(stream::iter([Ok(batch)])))
            .await?;
        assert_eq!(builder.build().await?.num_vectors_shuffled, 1);
        let index = open::<HNSW>(&dataset, id).await;
        assert_eq!(index.partition_size(0), 0);
        assert_eq!(index.partition_size(1), 1);
        Ok(())
    }

    #[derive(Debug)]
    struct FailStageOnce {
        stage: &'static str,
        on_complete: bool,
        cancel: bool,
        entered: Notify,
        failed: AtomicBool,
    }

    impl FailStageOnce {
        async fn interrupt(&self) -> Result<()> {
            if self.cancel {
                self.entered.notify_one();
                std::future::pending::<()>().await;
            }
            Err(Error::invalid_input("injected progress failure"))
        }
    }

    #[lance_derive::async_trait]
    impl IndexBuildProgress for FailStageOnce {
        async fn stage_start(&self, stage: &str, _: Option<u64>, _: &str) -> Result<()> {
            if !self.on_complete && stage == self.stage && !self.failed.swap(true, Ordering::SeqCst)
            {
                return self.interrupt().await;
            }
            Ok(())
        }
        async fn stage_progress(&self, _: &str, _: u64) -> Result<()> {
            Ok(())
        }
        async fn stage_complete(&self, stage: &str) -> Result<()> {
            if self.on_complete && stage == self.stage && !self.failed.swap(true, Ordering::SeqCst)
            {
                return self.interrupt().await;
            }
            Ok(())
        }
    }

    #[rstest::rstest]
    #[case::before_training("train_ivf", false)]
    #[case::before_shuffle("shuffle", false)]
    #[case::after_shuffle("shuffle", true)]
    #[case::before_writing("merge_partitions", false)]
    #[case::after_writing("merge_partitions", true)]
    #[tokio::test]
    async fn retry_preserves_models_and_supplied_vectors(
        #[case] stage: &'static str,
        #[case] on_complete: bool,
        #[values(false, true)] cancel: bool,
    ) -> Result<()> {
        let dataset = dataset().await;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let supplied = rows
            .slice(0, 1)
            .replace_column_by_name("vec", vectors(vec![10.0]))?;
        let id = Uuid::new_v4();
        let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
            dataset.clone(),
            "vec".into(),
            dataset.indices_dir().join(id.to_string()),
            DistanceType::L2,
            create_owned_ivf_shuffler(2, dataset_format_version(&dataset), None)?,
            Some(IvfBuildParams::try_with_centroids(
                2,
                Arc::new(model().centroids.unwrap()),
            )?),
            Some(()),
            (),
            None,
        )?;
        let progress = Arc::new(FailStageOnce {
            stage,
            on_complete,
            cancel,
            entered: Notify::new(),
            failed: AtomicBool::new(false),
        });
        builder
            .with_progress(progress.clone())
            .shuffle_data_input(Some(RecordBatchStreamAdapter::new(
                supplied.schema(),
                stream::iter([Ok(supplied)]),
            )));
        if cancel {
            let mut build = Box::pin(builder.build());
            tokio::select! {
                _ = progress.entered.notified() => {}
                result = &mut build => panic!("expected suspended build, got error {:?}", result.err()),
            }
            drop(build);
        } else {
            let Err(error) = builder.build().await else {
                panic!("expected injected failure");
            };
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("injected progress failure"));
        }
        let summary = builder.build().await?;
        assert_eq!(summary.num_vectors_shuffled, 1);
        let index = open::<FlatIndex>(&dataset, id).await;
        assert_eq!(index.ivf_model().centroids, model().centroids);
        assert_eq!(index.partition_size(0), 0);
        let storage = index.load_partition_storage(1, None).await?;
        assert_eq!(
            storage.row_ids().copied().collect::<Vec<_>>(),
            vec![rows[ROW_ID].as_primitive::<UInt64Type>().value(0)]
        );
        assert_eq!(
            storage.vector(0).as_primitive::<Float32Type>().value(0),
            10.0
        );
        Ok(())
    }

    #[rstest::rstest]
    #[case::unset(None, 0)]
    #[case::append(Some(OptimizeOptions::append()), 0)]
    #[case::last_segment(Some(OptimizeOptions::merge(1)), 1)]
    #[case::all_segments(Some(OptimizeOptions::merge(20)), 2)]
    #[case::retrain_append(Some(OptimizeOptions::retrain().num_indices_to_merge(Some(0))), 2)]
    #[case::retrain_suffix(Some(OptimizeOptions::retrain().num_indices_to_merge(Some(1))), 2)]
    #[tokio::test]
    async fn fixed_build_selects_only_requested_sources(
        #[case] optimize: Option<OptimizeOptions>,
        #[case] expected: usize,
    ) -> Result<()> {
        let dataset = dataset().await;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let mut sources = Vec::new();
        for range in [0..2, 2..4] {
            let id = Uuid::new_v4();
            build_ivf_index(
                &options::<FlatIndex>(&dataset, id, ()),
                &mut BuildInput {
                    update: None,
                    ivf: Some(model()),
                    quantizer: Some(FlatQuantizer::new(1, DistanceType::L2)),
                    vectors: VectorInput::Stream(
                        stream::iter([Ok(rows.slice(range.start, range.len()))]).boxed(),
                    ),
                },
                Vec::new(),
            )
            .await?;
            sources.push(ExistingIndex::unfiltered(
                open::<FlatIndex>(&dataset, id).await,
                true,
            ));
        }
        let id = Uuid::new_v4();
        let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
            dataset.clone(),
            "vec".into(),
            dataset.indices_dir().join(id.to_string()),
            DistanceType::L2,
            create_owned_ivf_shuffler(2, dataset_format_version(&dataset), None)?,
            None,
            None,
            (),
            None,
        )?;
        builder.optimize_options = optimize;
        let summary = builder
            .with_ivf(model())
            .with_quantizer(FlatQuantizer::new(1, DistanceType::L2))
            .with_existing_index_sources(sources)
            .shuffle_data_input(None::<crate::dataset::scanner::DatasetRecordBatchStream>)
            .build()
            .await?;
        assert_eq!(summary.indices_merged, expected);
        assert_eq!(summary.num_vectors_shuffled, 0);
        let index = open::<FlatIndex>(&dataset, id).await;
        assert_eq!(index.ivf_model().centroids, model().centroids);
        let mut actual = Vec::new();
        for partition in 0..2 {
            let storage = index.load_partition_storage(partition, None).await?;
            actual.extend(storage.row_ids().copied());
        }
        actual.sort_unstable();
        let expected_ids = rows[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .skip(4 - 2 * expected)
            .collect::<Vec<_>>();
        assert_eq!(actual, expected_ids);
        Ok(())
    }

    /// Storage rows 7, 9, 11 and 13: the old index no longer owns row 11 and
    /// the split reindexes row 9, so their nodes keep no row. In `dropped_rows`,
    /// node 1 also addresses a row deferred compaction dropped.
    #[rstest::rstest]
    #[case::stored_positions(None, vec![Some(7), None, None, Some(13)])]
    #[case::dropped_rows(
        Some(vec![Some(3), None, Some(0), Some(1), Some(2)]),
        vec![Some(13), None, Some(7), None, None],
    )]
    fn test_old_graph_row_ids_drop_unowned_reindexed_and_dropped_rows(
        #[case] node_positions: Option<Vec<Option<u32>>>,
        #[case] expected: Vec<Option<u64>>,
    ) {
        let storage_row_ids = UInt64Array::from(vec![7, 9, 11, 13]);
        let owned = BooleanArray::from(vec![true, true, false, true]);
        let reassign_ids: RoaringTreemap = [9].into_iter().collect();
        assert_eq!(
            old_graph_row_ids(
                &storage_row_ids,
                Some(&owned),
                node_positions.as_deref(),
                &reassign_ids,
            ),
            expected
        );
        assert_eq!(
            old_graph_row_ids(&storage_row_ids, None, None, &RoaringTreemap::new()),
            vec![Some(7), Some(9), Some(11), Some(13)]
        );
    }

    #[rstest::rstest]
    #[case::flat(false)]
    #[case::hnsw(true)]
    #[tokio::test]
    async fn reassigned_rows_replace_old_codes_and_graph_nodes(#[case] hnsw: bool) -> Result<()> {
        if hnsw {
            check_reassigned_rows::<HNSW>(
                HnswBuildParams::default().num_edges(4).ef_construction(8),
            )
            .await
        } else {
            check_reassigned_rows::<FlatIndex>(()).await
        }
    }

    async fn check_reassigned_rows<S: IvfSubIndex + 'static>(params: S::BuildParams) -> Result<()> {
        let dataset = dataset().await;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let ids = rows[ROW_ID].as_primitive::<UInt64Type>();
        let first = Uuid::new_v4();
        let quantizer = FlatQuantizer::new(1, DistanceType::L2);
        build_ivf_index(
            &options::<S>(&dataset, first, params.clone()),
            &mut BuildInput {
                update: None,
                ivf: Some(model()),
                quantizer: Some(quantizer.clone()),
                vectors: VectorInput::Dataset,
            },
            Vec::new(),
        )
        .await?;
        let source = ExistingIndex::unfiltered(open::<S>(&dataset, first).await, true);
        let supplied = RecordBatch::try_from_iter([
            (
                ROW_ID,
                Arc::new(UInt64Array::from(vec![
                    ids.value(0),
                    ids.value(1),
                    ids.value(3),
                ])) as ArrayRef,
            ),
            ("vec", vectors(vec![10.0, 2.0, 0.0])),
        ])?;
        let reassign = RoaringTreemap::from_iter([ids.value(0), ids.value(1), ids.value(3)]);
        if S::name() == HNSW::name() {
            let mut retained = Vec::new();
            for partition in 0..2 {
                let graphs = load_partition_graphs::<S, FlatQuantizer>(
                    partition,
                    std::slice::from_ref(&source),
                    &reassign,
                )
                .await?;
                for graph in graphs {
                    retained.extend(graph.row_ids.into_iter().flatten());
                }
            }
            // A changed vector must not inherit its old node even when its row
            // id and centroid are unchanged, independently of the merge strategy.
            assert_eq!(retained, vec![ids.value(2)]);
        }
        let id = Uuid::new_v4();
        let options = options::<S>(&dataset, id, params);
        let selected = select_vectors(
            Some(&dataset),
            "vec",
            stream::iter([Ok(supplied)]).boxed(),
            reassign.clone(),
            None,
            true,
        )?;
        let reader = shuffle_and_quantize(
            &options,
            &model(),
            &quantizer,
            selected,
            options.shuffler.as_deref().unwrap(),
            None,
        )
        .await?;
        assert_eq!(reader.partition_size(0)? + reader.partition_size(1)?, 3);
        write_partitions(
            &options,
            &model(),
            &quantizer,
            PreparedShuffle::ordinary(reader),
            vec![source],
            reassign,
            &[Some(0), Some(1)],
        )
        .await?;
        let index = open::<S>(&dataset, id).await;
        let expected = [
            vec![(ids.value(1), 2.0), (ids.value(3), 0.0)],
            vec![(ids.value(0), 10.0), (ids.value(2), 9.0)],
        ];
        for (partition, expected) in expected.into_iter().enumerate() {
            let storage = index.load_partition_storage(partition, None).await?;
            let mut actual: Vec<_> = storage
                .row_ids()
                .enumerate()
                .map(|(position, id)| {
                    (
                        *id,
                        storage
                            .vector(position as u32)
                            .as_primitive::<Float32Type>()
                            .value(0),
                    )
                })
                .collect();
            actual.sort_by_key(|(id, _)| *id);
            assert_eq!(actual, expected);
            // Both sub-index types must retain exact self-recall for these unique vectors.
            for (id, value) in &actual {
                let query = lance_index::vector::Query {
                    column: "vec".into(),
                    key: Arc::new(Float32Array::from(vec![*value])),
                    k: 1,
                    lower_bound: None,
                    upper_bound: None,
                    minimum_nprobes: 2,
                    maximum_nprobes: None,
                    search_effort: 0.5,
                    ef: Some(8),
                    refine_factor: None,
                    metric_type: Some(DistanceType::L2),
                    use_index: true,
                    query_parallelism: 1,
                    dist_q_c: 0.0,
                    approx_mode: Default::default(),
                    segment_ef: Default::default(),
                    rq_graph_scoring: Default::default(),
                };
                let results = index
                    .search_in_partition(
                        partition,
                        &query,
                        Arc::new(lance_index::prefilter::NoFilter),
                        &NoOpMetricsCollector,
                    )
                    .await?;
                assert_eq!(results[ROW_ID].as_primitive::<UInt64Type>().value(0), *id);
            }
        }
        Ok(())
    }

    /// A row reassigned within its partition must be inserted as a new node:
    /// keeping its old node would keep the edges chosen for its old vector.
    #[tokio::test]
    async fn reassigned_row_is_reinserted_into_the_graph() -> Result<()> {
        let values: Vec<f32> = (0..10).map(|i| i as f32 / 10.0).chain([10.0]).collect();
        let batch = RecordBatch::try_from_iter([("vec", vectors(values))])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await?;
        let moved_row = dataset.scan().with_row_id().try_into_batch().await?[ROW_ID]
            .as_primitive::<UInt64Type>()
            .value(0);
        let params = HnswBuildParams::default().num_edges(4).ef_construction(16);
        let quantizer = FlatQuantizer::new(1, DistanceType::L2);
        let first = Uuid::new_v4();
        build_ivf_index(
            &options::<HNSW>(&dataset, first, params.clone()),
            &mut BuildInput {
                update: None,
                ivf: Some(model()),
                quantizer: Some(quantizer.clone()),
                vectors: VectorInput::Dataset,
            },
            Vec::new(),
        )
        .await?;
        let source = ExistingIndex::unfiltered(open::<HNSW>(&dataset, first).await, true);

        let reassign = RoaringTreemap::from_iter([moved_row]);
        let supplied = RecordBatch::try_from_iter([
            (
                ROW_ID,
                Arc::new(UInt64Array::from(vec![moved_row])) as ArrayRef,
            ),
            ("vec", vectors(vec![0.95])),
        ])?;
        let id = Uuid::new_v4();
        let options = options::<HNSW>(&dataset, id, params);
        let selected = select_vectors(
            Some(&dataset),
            "vec",
            stream::iter([Ok(supplied)]).boxed(),
            reassign.clone(),
            None,
            true,
        )?;
        let reader = shuffle_and_quantize(
            &options,
            &model(),
            &quantizer,
            selected,
            options.shuffler.as_deref().unwrap(),
            None,
        )
        .await?;
        write_partitions(
            &options,
            &model(),
            &quantizer,
            PreparedShuffle::ordinary(reader),
            vec![source],
            reassign,
            &[Some(0), Some(1)],
        )
        .await?;

        let partition = open::<HNSW>(&dataset, id)
            .await
            .load_partition(0, false, &NoOpMetricsCollector)
            .await?;
        // Both merge strategies store the rows they insert after the rows they
        // keep, so the moved row is stored last unless its old node was kept.
        let row_ids: Vec<u64> = partition.storage.row_ids().copied().collect();
        assert_eq!(row_ids.len(), 10);
        assert_eq!(row_ids.last(), Some(&moved_row), "{row_ids:?}");
        Ok(())
    }

    #[rstest::rstest]
    #[case::deferred(false)]
    #[case::eager(true)]
    #[tokio::test]
    async fn automatic_split_preserves_authoritative_input(#[case] eager: bool) -> Result<()> {
        let batch = RecordBatch::try_from_iter([(
            "vec",
            vectors(vec![90.0, 91.0, 92.0, 93.0, 94.0, 95.0]),
        )])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(crate::dataset::WriteParams {
                max_rows_per_file: 3,
                ..Default::default()
            }),
        )
        .await?;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let supplied = rows
            .replace_column_by_name("vec", vectors(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]))?
            .try_with_column(
                PART_ID_FIELD.clone(),
                Arc::new(UInt32Array::from(vec![1; 6])),
            )?
            .try_with_column(
                Field::new(
                    lance_index::vector::flat::storage::FLAT_COLUMN,
                    vectors(vec![0.0]).data_type().clone(),
                    true,
                ),
                vectors(vec![999.0; 6]),
            )?;
        let id = Uuid::new_v4();
        let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_incremental(
            dataset.clone(),
            "vec".into(),
            dataset.indices_dir().join(id.to_string()),
            DistanceType::L2,
            create_owned_ivf_shuffler(2, dataset_format_version(&dataset), None)?,
            (),
            None,
            OptimizeOptions::default(),
        )?;
        builder
            .with_ivf(IvfModel::new(
                vectors(vec![0.0, 100.0]).as_fixed_size_list().clone(),
                None,
            ))
            .with_quantizer(FlatQuantizer::new(1, DistanceType::L2))
            .with_target_partition_size(Some(1));
        let input = stream::iter([Ok(supplied.slice(0, 3)), Ok(supplied.slice(3, 3))]);
        if eager {
            builder.shuffle_data(Some(input)).await?;
        } else {
            builder.shuffle_data_input(Some(RecordBatchStreamAdapter::new(
                supplied.schema(),
                input,
            )));
        }
        let summary = builder.build().await?;
        assert_eq!(summary.indices_merged, 0);
        assert_eq!(summary.num_vectors_shuffled, 6);
        assert!(matches!(builder.ivf_update, Some(IvfUpdate::Split { .. })));
        assert_eq!(builder.ivf.as_ref().unwrap().num_partitions(), 7);
        let index = open::<FlatIndex>(&dataset, id).await;
        assert_split_rows(&index, &supplied).await?;
        // A new threshold replans against the reference model and original
        // values, even after an eager shuffle or a completed split build.
        builder.with_target_partition_size(Some(2));
        let summary = builder.build().await?;
        assert_eq!(summary.num_vectors_shuffled, 6);
        assert_eq!(builder.ivf.as_ref().unwrap().num_partitions(), 2);
        assert!(matches!(builder.ivf_update, Some(IvfUpdate::Unchanged)));
        Ok(())
    }

    #[rstest::rstest]
    #[case::deferred(false)]
    #[case::eager(true)]
    #[tokio::test]
    async fn join_preserves_supplied_values_and_final_loss(
        #[case] eager: bool,
        #[values(false, true)] retrain: bool,
    ) -> Result<()> {
        let dataset = dataset().await;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let supplied = rows.replace_column_by_name("vec", vectors(vec![0., 10., 11., 20.]))?;
        let id = Uuid::new_v4();
        let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_incremental(
            dataset.clone(),
            "vec".into(),
            dataset.indices_dir().join(id.to_string()),
            DistanceType::L2,
            create_owned_ivf_shuffler(3, dataset_format_version(&dataset), None)?,
            (),
            None,
            if retrain {
                OptimizeOptions::retrain()
            } else {
                OptimizeOptions::default()
            },
        )?;
        builder
            .with_ivf(IvfModel::new(
                vectors(vec![0., 10., 20.]).as_fixed_size_list().clone(),
                None,
            ))
            .with_quantizer(FlatQuantizer::new(1, DistanceType::L2))
            .with_target_partition_size(Some(8));
        let batches = stream::iter([Ok(supplied.slice(0, 2)), Ok(supplied.slice(2, 2))]);
        if eager {
            builder.shuffle_data(Some(batches)).await?;
        } else {
            builder.shuffle_data_input(Some(RecordBatchStreamAdapter::new(
                supplied.schema(),
                batches,
            )));
        }
        for _ in 0..2 {
            let result = builder.build().await?;
            assert_eq!(result.num_vectors_shuffled, 4);
            assert_eq!(result.indices_merged, 0);
            assert_eq!(builder.ivf.as_ref().unwrap().num_partitions(), 1);
        }
        let index = open::<FlatIndex>(&dataset, id).await;
        assert_split_rows(index.as_ref(), &supplied).await?;
        assert_eq!(
            index
                .ivf_model()
                .centroid(0)
                .unwrap()
                .as_primitive::<Float32Type>()
                .values()
                .as_ref(),
            &[10.]
        );
        assert_eq!(index.ivf_model().loss, Some(201.));
        // Changing the target returns to the reference model and the original
        // supplied input, including after an eager shuffle and repeated builds.
        builder.with_target_partition_size(Some(4));
        builder.build().await?;
        assert_eq!(builder.ivf.as_ref().unwrap().num_partitions(), 3);
        assert!(matches!(builder.ivf_update, Some(IvfUpdate::Unchanged)));
        Ok(())
    }

    #[rstest::rstest]
    #[case::new_only(false)]
    #[case::authoritative_replacement(true)]
    #[tokio::test]
    async fn join_drops_vectors_without_a_finite_partition(#[case] old_source: bool) -> Result<()> {
        let dataset = dataset().await;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let mut sources = Vec::new();
        if old_source {
            let base = Uuid::new_v4();
            build_ivf_index(
                &options::<FlatIndex>(&dataset, base, ()),
                &mut BuildInput {
                    ivf: Some(model()),
                    quantizer: Some(FlatQuantizer::new(1, DistanceType::L2)),
                    vectors: VectorInput::Dataset,
                    update: None,
                },
                Vec::new(),
            )
            .await?;
            sources.push(ExistingIndex::unfiltered(
                open::<FlatIndex>(&dataset, base).await,
                true,
            ));
        }
        let supplied = if old_source {
            rows.slice(0, 1)
                .replace_column_by_name("vec", vectors(vec![f32::MAX]))?
        } else {
            rows.slice(0, 2)
                .replace_column_by_name("vec", vectors(vec![0., f32::MAX]))?
        };
        let id = Uuid::new_v4();
        let mut options = options::<FlatIndex>(&dataset, id, ());
        options.optimize_options = Some(OptimizeOptions::default());
        options.target_partition_size = Some(if old_source { 12 } else { 4 });
        let summary = build_ivf_index(
            &options,
            &mut BuildInput {
                ivf: Some(model()),
                quantizer: Some(FlatQuantizer::new(1, DistanceType::L2)),
                vectors: VectorInput::Stream(stream::iter([Ok(supplied)]).boxed()),
                update: None,
            },
            sources,
        )
        .await?;
        assert_eq!(summary.num_vectors_shuffled, 1);
        let index = open::<FlatIndex>(&dataset, id).await;
        assert_eq!(index.ivf_model().num_partitions(), 1);
        assert_eq!(
            index.ivf_model().loss,
            Some(if old_source { 81. } else { 0. })
        );
        let expected = if old_source {
            rows.slice(1, 3)
        } else {
            rows.slice(0, 1)
        };
        assert_split_rows(&index, &expected).await?;
        Ok(())
    }

    #[rstest::rstest]
    #[case::repeated_slices("slices")]
    #[case::null_replacement("null")]
    #[case::empty_replacement("empty")]
    #[tokio::test]
    async fn join_preserves_authoritative_multivector_occurrences(
        #[case] replacement: &str,
        #[values(false, true)] stable_ids: bool,
    ) -> Result<()> {
        let items = vectors(vec![0., 100., 100., 101., 10., 110., 102., 103., 104.]);
        let lists = ListArray::new(
            Arc::new(Field::new("item", items.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 3, 4, 6, 9].into()),
            items,
            None,
        );
        let batch =
            RecordBatch::try_from_iter_with_nullable([("vec", Arc::new(lists) as ArrayRef, true)])?;
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(crate::dataset::WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids: stable_ids,
                ..Default::default()
            }),
        )
        .await?;
        dataset
            .update_config([(
                crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
                "true",
            )])
            .await?;
        // The base segment below is built from a dataset scan, so it stores
        // whatever domain such a build is in. The supplied replacement rows
        // have to name the same identities or the merge would mix the two.
        let rows = scan_build_identities(&dataset).await?;
        let ids = rows[ROW_ID].as_primitive::<UInt64Type>();
        let reference = IvfModel::new(
            vectors(vec![0., 10., 100.]).as_fixed_size_list().clone(),
            None,
        );
        let base = Uuid::new_v4();
        let mut base_options = options::<FlatIndex>(&dataset, base, ());
        base_options.shuffler = Some(Arc::from(create_owned_ivf_shuffler(
            3,
            dataset_format_version(&dataset),
            None,
        )?));
        build_ivf_index(
            &base_options,
            &mut BuildInput {
                ivf: Some(reference.clone()),
                quantizer: Some(FlatQuantizer::new(1, DistanceType::L2)),
                vectors: VectorInput::Dataset,
                update: None,
            },
            Vec::new(),
        )
        .await?;
        let values = if replacement == "slices" {
            vec![11., 111., 111.]
        } else {
            Vec::new()
        };
        let items = vectors(values.clone());
        let lists = ListArray::new(
            Arc::new(Field::new("item", items.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, values.len() as i32].into()),
            items,
            (replacement == "null").then(|| arrow_buffer::NullBuffer::new_null(1)),
        );
        let supplied = rows
            .slice(0, 1)
            .replace_column_by_name("vec", Arc::new(lists))?;
        let batches = if replacement == "slices" {
            split_multivector_rows(&supplied, "vec", 1)?
        } else {
            vec![supplied]
        };
        let id = Uuid::new_v4();
        let mut options = options::<FlatIndex>(&dataset, id, ());
        options.optimize_options = Some(OptimizeOptions::default());
        options.target_partition_size = Some(12);
        let summary = build_ivf_index(
            &options,
            &mut BuildInput {
                ivf: Some(reference),
                quantizer: Some(FlatQuantizer::new(1, DistanceType::L2)),
                vectors: VectorInput::Stream(stream::iter(batches.into_iter().map(Ok)).boxed()),
                update: None,
            },
            vec![ExistingIndex::unfiltered(
                open::<FlatIndex>(&dataset, base).await,
                true,
            )],
        )
        .await?;
        assert_eq!(summary.indices_merged, 1);
        assert_eq!(summary.num_vectors_shuffled, 2 + values.len());
        let index = open::<FlatIndex>(&dataset, id).await;
        assert_eq!(index.ivf_model().num_partitions(), 1);
        let storage = index.load_partition_storage(0, None).await?;
        let mut actual: Vec<_> = storage
            .row_ids()
            .enumerate()
            .map(|(position, id)| {
                (
                    *id,
                    storage
                        .vector(position as u32)
                        .as_primitive::<Float32Type>()
                        .value(0),
                )
            })
            .collect();
        let mut expected = vec![
            (ids.value(1), 101.),
            (ids.value(2), 10.),
            (ids.value(2), 110.),
            (ids.value(3), 102.),
            (ids.value(3), 103.),
            (ids.value(3), 104.),
        ];
        expected.extend(values.into_iter().map(|value| (ids.value(0), value)));
        let order = |a: &(u64, f32), b: &(u64, f32)| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1));
        actual.sort_by(order);
        expected.sort_by(order);
        assert_eq!(actual, expected);
        assert_eq!(
            index.ivf_model().loss,
            Some(if replacement == "slices" {
                16363.
            } else {
                8200.
            })
        );
        Ok(())
    }

    #[rstest::rstest]
    #[case::pq4(4)]
    #[case::pq8(8)]
    #[tokio::test]
    async fn repartition_reencodes_pq_residuals_with_the_retained_codebook(
        #[case] bits: u32,
        #[values(false, true)] transpose_codes: bool,
        #[values(false, true)] join: bool,
    ) -> Result<()> {
        let values = vec![0., 1., 2., 3., 4., 5., 100.];
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from(
                values
                    .iter()
                    .flat_map(|value| [*value; 2])
                    .collect::<Vec<_>>(),
            ),
            2,
        )?;
        let batch = RecordBatch::try_from_iter([("vec", Arc::new(vectors) as ArrayRef)])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(crate::dataset::WriteParams {
                max_rows_per_file: 3,
                ..Default::default()
            }),
        )
        .await?;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let expected_ids = rows[ROW_ID].as_primitive::<UInt64Type>().values().to_vec();
        let codebook = FixedSizeListArray::try_new_from_values(
            Float32Array::from(
                (0..2)
                    .flat_map(|_| (0..1usize << bits).map(|code| code as f32 - 8.))
                    .collect::<Vec<_>>(),
            ),
            2,
        )?;
        let quantizer = ProductQuantizer::new(2, bits, 2, codebook.clone(), DistanceType::L2);
        let reference = IvfModel::new(
            FixedSizeListArray::try_new_from_values(
                Float32Array::from(vec![0., 0., 100., 100.]),
                2,
            )?,
            None,
        );
        let make_options = |id: Uuid| {
            let mut options = BuildOptions::<FlatIndex, ProductQuantizer>::new(
                dataset.clone(),
                "vec".into(),
                dataset.indices_dir().join(id.to_string()),
                DistanceType::L2,
                Some(create_owned_ivf_shuffler(2, dataset_format_version(&dataset), None).unwrap()),
                None,
                None,
                (),
                None,
                false,
            );
            options.transpose_codes = transpose_codes;
            options
        };
        let base = Uuid::new_v4();
        build_ivf_index(
            &make_options(base),
            &mut BuildInput {
                ivf: Some(reference.clone()),
                quantizer: Some(quantizer.clone()),
                vectors: VectorInput::Dataset,
                update: None,
            },
            Vec::new(),
        )
        .await?;
        let open = |id| {
            IVFIndex::<FlatIndex, ProductQuantizer>::try_new(
                dataset.table_state.storage.clone(),
                dataset.indices_dir(),
                id,
                None,
                dataset.table_state.metadata_cache.as_ref(),
                dataset.index_cache.for_index(&id, None),
                HashMap::new(),
                Default::default(),
            )
        };
        let source = ExistingIndex::unfiltered(Arc::new(open(base).await?), true);
        let id = Uuid::new_v4();
        let mut options = make_options(id);
        options.optimize_options = Some(OptimizeOptions::default());
        options.target_partition_size = Some(if join { 8 } else { 1 });
        let summary = build_ivf_index(
            &options,
            &mut BuildInput {
                ivf: Some(reference),
                quantizer: Some(quantizer),
                vectors: VectorInput::Empty,
                update: None,
            },
            vec![source],
        )
        .await?;
        assert_eq!(summary.num_vectors_shuffled, if join { 1 } else { 7 });
        let index = open(id).await?;
        let partitions = if join { 1 } else { 7 };
        assert_eq!(index.ivf_model().num_partitions(), partitions);
        let mut actual_ids = Vec::new();
        for partition in 0..partitions {
            let storage = index.load_partition_storage(partition, None).await?;
            assert_eq!(storage.codebook(), &codebook);
            assert_eq!(storage.len(), if join { 7 } else { 1 });
            actual_ids.extend(storage.row_ids().copied());
            let codes = storage.batch()[lance_index::vector::PQ_CODE_COLUMN].as_fixed_size_list();
            let bytes_per_code = codes.value_length() as usize;
            // Loaded PQ storage is transposed regardless of its on-disk layout.
            let codes = transpose(
                codes.values().as_primitive::<UInt8Type>(),
                bytes_per_code,
                storage.len(),
            );
            for (position, id) in storage.row_ids().enumerate() {
                // Survivors keep their codes; a joined vector uses the final
                // centroid's residual, whereas split centroids equal their rows.
                let residual = if join {
                    values[expected_ids
                        .iter()
                        .position(|expected| expected == id)
                        .unwrap()]
                } else {
                    0.
                };
                let code = (residual + 8.).min(((1u32 << bits) - 1) as f32) as u8;
                let expected = if bits == 4 {
                    vec![code | (code << 4)]
                } else {
                    vec![code, code]
                };
                assert_eq!(
                    &codes.values()[position * bytes_per_code..(position + 1) * bytes_per_code],
                    expected.as_slice()
                );
            }
        }
        actual_ids.sort_unstable();
        assert_eq!(actual_ids, expected_ids);
        for (row, value) in values.into_iter().enumerate() {
            let query = lance_index::vector::Query {
                column: "vec".into(),
                key: Arc::new(Float32Array::from(vec![value; 2])),
                k: 1,
                lower_bound: None,
                upper_bound: None,
                minimum_nprobes: partitions,
                maximum_nprobes: Some(partitions),
                search_effort: 0.5,
                ef: None,
                refine_factor: None,
                metric_type: Some(DistanceType::L2),
                use_index: true,
                query_parallelism: 1,
                dist_q_c: 0.0,
                approx_mode: Default::default(),
                segment_ef: Default::default(),
                rq_graph_scoring: Default::default(),
            };
            let (partitions, _) = index.find_partitions(&query)?;
            let result = index
                .search_in_partition(
                    partitions.value(0) as usize,
                    &query,
                    Arc::new(lance_index::prefilter::NoFilter),
                    &NoOpMetricsCollector,
                )
                .await?;
            assert_eq!(
                result[ROW_ID].as_primitive::<UInt64Type>().value(0),
                expected_ids[row]
            );
        }
        Ok(())
    }

    #[rstest::rstest]
    #[case::sq(false)]
    #[case::hnsw_rq(true)]
    #[tokio::test]
    async fn join_preserves_quantized_storage_fields(#[case] rq: bool) -> Result<()> {
        if rq {
            Box::pin(check_join_storage::<HNSW, _>(
                lance_index::vector::bq::builder::RabitQuantizer::new_with_rotation::<Float32Type>(
                    3,
                    8,
                    lance_index::vector::bq::RQRotationType::Fast,
                ),
                HnswBuildParams::default().num_edges(4).ef_construction(8),
            ))
            .await
        } else {
            Box::pin(check_join_storage::<FlatIndex, _>(
                lance_index::vector::sq::ScalarQuantizer::with_bounds(8, 8, 0.0..25.0),
                (),
            ))
            .await
        }
    }

    async fn check_join_storage<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
        quantizer: Q,
        params: S::BuildParams,
    ) -> Result<()> {
        let values = [1., 11., 12., 21., 22., 23.];
        let vectors = |values: &[f32]| {
            FixedSizeListArray::try_new_from_values(
                Float32Array::from(values.iter().flat_map(|v| [*v; 8]).collect::<Vec<_>>()),
                8,
            )
            .unwrap()
        };
        let batch = RecordBatch::try_from_iter([("vec", Arc::new(vectors(&values)) as ArrayRef)])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(crate::dataset::WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await?;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let reference = IvfModel::new(vectors(&[0., 10., 20.]), None);
        let final_model = IvfModel::new(vectors(&[10., 20.]), None);
        let make_options = |id: Uuid, count| {
            BuildOptions::<S, Q>::new(
                dataset.clone(),
                "vec".into(),
                dataset.indices_dir().join(id.to_string()),
                DistanceType::L2,
                Some(
                    create_owned_ivf_shuffler(count, dataset_format_version(&dataset), None)
                        .unwrap(),
                ),
                None,
                None,
                params.clone(),
                None,
                false,
            )
        };
        let open = |id| {
            IVFIndex::<S, Q>::try_new(
                dataset.table_state.storage.clone(),
                dataset.indices_dir(),
                id,
                None,
                dataset.table_state.metadata_cache.as_ref(),
                dataset.index_cache.for_index(&id, None),
                HashMap::new(),
                Default::default(),
            )
        };
        let base = Uuid::new_v4();
        build_ivf_index(
            &make_options(base, 3),
            &mut BuildInput {
                ivf: Some(reference.clone()),
                quantizer: Some(quantizer.clone()),
                vectors: VectorInput::Dataset,
                update: None,
            },
            Vec::new(),
        )
        .await?;
        let joined = Uuid::new_v4();
        let mut options = make_options(joined, 3);
        options.optimize_options = Some(OptimizeOptions::default());
        options.target_partition_size = Some(8);
        let summary = build_ivf_index(
            &options,
            &mut BuildInput {
                ivf: Some(reference),
                quantizer: Some(quantizer.clone()),
                vectors: VectorInput::Empty,
                update: None,
            },
            vec![ExistingIndex::unfiltered(Arc::new(open(base).await?), true)],
        )
        .await?;
        assert_eq!(summary.indices_merged, 1);
        assert_eq!(summary.num_vectors_shuffled, 1);
        let expected = Uuid::new_v4();
        build_ivf_index(
            &make_options(expected, 2),
            &mut BuildInput {
                ivf: Some(final_model),
                quantizer: Some(quantizer),
                vectors: VectorInput::Dataset,
                update: None,
            },
            Vec::new(),
        )
        .await?;
        let index = open(joined).await?;
        let expected = open(expected).await?;
        assert_eq!(index.ivf_model().num_partitions(), 2);
        assert_eq!(index.ivf_model().loss, Some(648.));
        for partition in 0..2 {
            let actual = index.load_partition_storage(partition, None).await?;
            let expected = expected.load_partition_storage(partition, None).await?;
            let sorted = |storage: &Q::Storage| -> Result<RecordBatch> {
                let batches = storage.to_batches()?.collect::<Vec<_>>();
                let batch = arrow::compute::concat_batches(batches[0].schema_ref(), &batches)?;
                let positions = sort_to_indices(&batch[ROW_ID], None, None)?;
                Ok(arrow::compute::take_record_batch(&batch, &positions)?)
            };
            let actual = sorted(&actual)?;
            let expected = sorted(&expected)?;
            assert_eq!(actual.columns(), expected.columns());
        }
        let mut hits = 0;
        for (row, value) in values.iter().enumerate() {
            let mut query = lance_index::vector::Query {
                column: "vec".into(),
                key: Arc::new(Float32Array::from(vec![*value; 8])),
                k: 1,
                lower_bound: None,
                upper_bound: None,
                minimum_nprobes: 2,
                maximum_nprobes: Some(2),
                search_effort: 0.5,
                ef: Some(16),
                refine_factor: None,
                metric_type: Some(DistanceType::L2),
                use_index: true,
                query_parallelism: 1,
                dist_q_c: 0.0,
                approx_mode: Default::default(),
                segment_ef: Default::default(),
                rq_graph_scoring: Default::default(),
            };
            let (partitions, distances) = index.find_partitions(&query)?;
            query.dist_q_c = distances.value(0);
            let found = index
                .search_in_partition(
                    partitions.value(0) as usize,
                    &query,
                    Arc::new(lance_index::prefilter::NoFilter),
                    &NoOpMetricsCollector,
                )
                .await?;
            hits += usize::from(
                found[ROW_ID].as_primitive::<UInt64Type>().value(0)
                    == rows[ROW_ID].as_primitive::<UInt64Type>().value(row),
            );
        }
        assert!(hits as f64 / values.len() as f64 >= 0.5);
        Ok(())
    }

    #[rstest::rstest]
    #[case::model("train_ivf", true)]
    #[case::shuffle("shuffle", true)]
    #[case::writer("merge_partitions", false)]
    #[tokio::test]
    async fn repartition_retry_preserves_exclusions_and_merge_sources(
        #[case] stage: &'static str,
        #[case] on_complete: bool,
        #[values(false, true)] cancel: bool,
        #[values(false, true)] join: bool,
    ) -> Result<()> {
        let batch = RecordBatch::try_from_iter([(
            "vec",
            vectors(if join {
                vec![0.0, 100.0, 101.0, 102.0, 103.0, 104.0]
            } else {
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
            }),
        )])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(crate::dataset::WriteParams {
                max_rows_per_file: 3,
                ..Default::default()
            }),
        )
        .await?;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let model = IvfModel::new(vectors(vec![0.0, 100.0]).as_fixed_size_list().clone(), None);
        let quantizer = FlatQuantizer::new(1, DistanceType::L2);
        let base = Uuid::new_v4();
        build_ivf_index(
            &options::<FlatIndex>(&dataset, base, ()),
            &mut BuildInput {
                ivf: Some(model.clone()),
                quantizer: Some(quantizer.clone()),
                vectors: VectorInput::Dataset,
                update: None,
            },
            Vec::new(),
        )
        .await?;
        let source = ExistingIndex::unfiltered(open::<FlatIndex>(&dataset, base).await, true);
        let id = Uuid::new_v4();
        let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_incremental(
            dataset.clone(),
            "vec".into(),
            dataset.indices_dir().join(id.to_string()),
            DistanceType::L2,
            create_owned_ivf_shuffler(2, dataset_format_version(&dataset), None)?,
            (),
            None,
            OptimizeOptions::append().with_partition_rebalancing(),
        )?;
        let progress = Arc::new(FailStageOnce {
            stage,
            on_complete,
            cancel,
            entered: Notify::new(),
            failed: AtomicBool::new(false),
        });
        builder
            .with_ivf(model)
            .with_quantizer(quantizer)
            .with_existing_index_sources(vec![source])
            .with_target_partition_size(Some(if join { 8 } else { 1 }))
            .with_progress(progress.clone())
            .shuffle_data_input(None::<crate::dataset::scanner::DatasetRecordBatchStream>);
        if cancel {
            let mut build = Box::pin(builder.build());
            tokio::select! {
                _ = progress.entered.notified() => {}
                result = &mut build => panic!("expected suspended repartition: {:?}", result.err()),
            }
            drop(build);
        } else {
            let error = builder.build().await.err().unwrap();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("injected progress failure"));
        }
        // Reset only the lazy coverage filter after planning. A fully
        // reassigned source must not be opened again by the writer.
        let source = ExistingIndex::with_coverage(
            builder.existing_indices[0].index.clone(),
            dataset.clone(),
            dataset
                .get_fragments()
                .iter()
                .map(|fragment| fragment.id() as u32)
                .collect(),
            RoaringBitmap::new(),
            true,
        );
        builder.existing_indices = vec![source.clone()];
        for _ in 0..2 {
            let summary = builder.build().await?;
            assert_eq!(summary.indices_merged, 1);
            assert_eq!(summary.num_vectors_shuffled, if join { 1 } else { 6 });
            assert_eq!(
                builder.ivf.as_ref().unwrap().num_partitions(),
                if join { 1 } else { 7 }
            );
            assert_eq!(source.filter_is_built(), join);
        }
        assert_split_rows(open::<FlatIndex>(&dataset, id).await.as_ref(), &rows).await?;
        // Source changes invalidate both the model update and its exclusions.
        // The explicit empty input must not turn into a dataset scan.
        builder.with_existing_indices(Vec::new(), true);
        let summary = builder.build().await?;
        assert_eq!(summary.indices_merged, 0);
        assert_eq!(summary.num_vectors_shuffled, 0);
        assert_eq!(
            builder.ivf.as_ref().unwrap().num_partitions(),
            if join { 1 } else { 2 }
        );
        Ok(())
    }

    #[rstest::rstest]
    #[case::fresh(None)]
    #[case::fixed(Some(OptimizeOptions::append()))]
    #[case::direct_retrain(Some(OptimizeOptions::retrain()))]
    #[tokio::test]
    async fn eager_input_survives_source_and_target_setters(
        #[case] optimize: Option<OptimizeOptions>,
    ) -> Result<()> {
        let dataset = dataset().await;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let supplied = rows
            .slice(0, 1)
            .replace_column_by_name("vec", vectors(vec![3.0]))?;
        let id = Uuid::new_v4();
        let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
            dataset.clone(),
            "vec".into(),
            dataset.indices_dir().join(id.to_string()),
            DistanceType::L2,
            create_owned_ivf_shuffler(2, dataset_format_version(&dataset), None)?,
            None,
            None,
            (),
            None,
        )?;
        builder.optimize_options = optimize;
        builder
            .with_ivf(model())
            .with_quantizer(FlatQuantizer::new(1, DistanceType::L2));
        builder
            .shuffle_data(Some(stream::iter([Ok(supplied.clone())])))
            .await?;
        let summary = builder
            .with_existing_indices(Vec::new(), true)
            .with_target_partition_size(None)
            .with_fragment_filter(Vec::new())
            .build()
            .await?;
        assert_eq!(summary.num_vectors_shuffled, 1);
        assert_split_rows(open::<FlatIndex>(&dataset, id).await.as_ref(), &supplied).await?;
        Ok(())
    }

    #[tokio::test]
    async fn recorded_dataset_input_respects_changed_fragment_filters() -> Result<()> {
        let dataset = dataset().await;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_incremental(
            dataset.clone(),
            "vec".into(),
            dataset.indices_dir().join(Uuid::new_v4().to_string()),
            DistanceType::L2,
            create_owned_ivf_shuffler(2, dataset_format_version(&dataset), None)?,
            (),
            None,
            OptimizeOptions::default(),
        )?;
        builder
            .with_ivf(model())
            .with_quantizer(FlatQuantizer::new(1, DistanceType::L2))
            .with_target_partition_size(Some(4));
        for fragment in 0..2 {
            // Keep each output's cache separate while exercising input reuse
            // and invalidation on the same builder.
            let id = Uuid::new_v4();
            builder.index_dir = dataset.indices_dir().join(id.to_string());
            let result = builder.with_fragment_filter(vec![fragment]).build().await?;
            assert_eq!(result.num_vectors_shuffled, 2);
            let index = open::<FlatIndex>(&dataset, id).await;
            assert_eq!(index.ivf_model().num_partitions(), 1);
            assert_split_rows(&index, &rows.slice(fragment as usize * 2, 2)).await?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn cancelled_one_shot_shuffle_requires_replacement_input() -> Result<()> {
        let dataset = dataset().await;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let entered = Arc::new(Notify::new());
        let waiting = entered.clone();
        let input = stream::iter([Ok(rows.slice(0, 1))])
            .chain(stream::once(async move {
                waiting.notify_one();
                futures::future::pending::<Result<RecordBatch>>().await
            }))
            .boxed();
        let id = Uuid::new_v4();
        let options = options::<FlatIndex>(&dataset, id, ());
        let mut input = BuildInput {
            ivf: Some(model()),
            quantizer: Some(FlatQuantizer::new(1, DistanceType::L2)),
            vectors: VectorInput::Stream(input),
            update: None,
        };
        {
            let build = build_ivf_index(&options, &mut input, Vec::new());
            tokio::pin!(build);
            tokio::select! {
                _ = entered.notified() => {}
                result = &mut build => panic!("shuffle should suspend: {:?}", result.err()),
            }
        }
        let error = build_ivf_index(&options, &mut input, Vec::new())
            .await
            .err()
            .unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("IVF input was consumed"));
        input.vectors = VectorInput::Stream(stream::iter([Ok(rows.clone())]).boxed());
        let summary = build_ivf_index(&options, &mut input, Vec::new()).await?;
        assert_eq!(summary.num_vectors_shuffled, 4);
        assert_split_rows(open::<FlatIndex>(&dataset, id).await.as_ref(), &rows).await?;
        Ok(())
    }

    #[rstest::rstest]
    #[case::missing(IvfModel::empty(), "centroids missing")]
    #[case::empty(IvfModel::new(vectors(Vec::new()).as_fixed_size_list().clone(), None), "centroid count 0")]
    #[case::dimension(IvfModel::new(FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0., 0.]), 2).unwrap(), None), "centroid dimension")]
    #[case::element_type(IvfModel::new(FixedSizeListArray::try_new_from_values(arrow_array::Float64Array::from(vec![0.]), 1).unwrap(), None), "centroid type")]
    #[case::non_finite(IvfModel::new(vectors(vec![f32::NAN]).as_fixed_size_list().clone(), None), "finite, non-null")]
    #[tokio::test]
    async fn invalid_reference_does_not_consume_input(
        #[case] model: IvfModel,
        #[case] message: &str,
        #[values(false, true)] eager: bool,
    ) -> Result<()> {
        let dataset = dataset().await;
        let polled = Arc::new(AtomicBool::new(false));
        let observed = polled.clone();
        let mut input = BuildInput {
            ivf: Some(model),
            quantizer: Some(FlatQuantizer::new(1, DistanceType::L2)),
            vectors: VectorInput::Stream(
                stream::once(async move {
                    observed.store(true, Ordering::SeqCst);
                    Err(Error::invalid_input("input must not be polled"))
                })
                .boxed(),
            ),
            update: None,
        };
        let mut options = options::<FlatIndex>(&dataset, Uuid::new_v4(), ());
        options.optimize_options = Some(OptimizeOptions::default());
        let error = if eager {
            let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_incremental(
                dataset.clone(),
                "vec".into(),
                options.index_dir.clone(),
                DistanceType::L2,
                create_owned_ivf_shuffler(2, dataset_format_version(&dataset), None)?,
                (),
                None,
                OptimizeOptions::default(),
            )?;
            builder
                .with_ivf(input.ivf.take().unwrap())
                .with_quantizer(input.quantizer.take().unwrap());
            let VectorInput::Stream(stream) = input.vectors else {
                panic!("expected a one-shot input")
            };
            builder.shuffle_data(Some(stream)).await.err().unwrap()
        } else {
            build_ivf_index(&options, &mut input, Vec::new())
                .await
                .err()
                .unwrap()
        };
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(message), "{error}");
        assert!(!polled.load(Ordering::SeqCst));
        Ok(())
    }

    #[tokio::test]
    async fn automatic_split_rereads_nested_vectors() -> Result<()> {
        let values = vectors(vec![0., 1., 2., 3., 4., 5., 6.]);
        let nested = arrow_array::StructArray::new(
            vec![Field::new("vec", values.data_type().clone(), false)].into(),
            vec![values],
            Some(arrow_buffer::NullBuffer::from(vec![
                true, true, true, true, true, true, false,
            ])),
        );
        let batch = RecordBatch::try_from_iter([("data", Arc::new(nested) as ArrayRef)])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(crate::dataset::WriteParams {
                max_rows_per_file: 3,
                ..Default::default()
            }),
        )
        .await?;
        let rows = dataset
            .scan()
            .project(&["data.vec"])?
            .with_row_id()
            .try_into_batch()
            .await?;
        let model = IvfModel::new(vectors(vec![0., 100.]).as_fixed_size_list().clone(), None);
        let base = Uuid::new_v4();
        let mut base_options = options::<FlatIndex>(&dataset, base, ());
        base_options.column = "data.vec".into();
        build_ivf_index(
            &base_options,
            &mut BuildInput {
                ivf: Some(model.clone()),
                quantizer: Some(FlatQuantizer::new(1, DistanceType::L2)),
                vectors: VectorInput::Dataset,
                update: None,
            },
            Vec::new(),
        )
        .await?;
        let id = Uuid::new_v4();
        let mut options = options::<FlatIndex>(&dataset, id, ());
        options.column = "data.vec".into();
        options.shuffler = None;
        options.optimize_options = Some(OptimizeOptions::default());
        options.target_partition_size = Some(1);
        let mut input = BuildInput {
            ivf: Some(model),
            quantizer: Some(FlatQuantizer::new(1, DistanceType::L2)),
            vectors: VectorInput::Empty,
            update: None,
        };
        let summary = build_ivf_index(
            &options,
            &mut input,
            vec![ExistingIndex::unfiltered(
                open::<FlatIndex>(&dataset, base).await,
                true,
            )],
        )
        .await?;
        assert_eq!(summary.num_vectors_shuffled, 6);
        assert_eq!(input.ivf.as_ref().unwrap().num_partitions(), 7);
        let index = open::<FlatIndex>(&dataset, id).await;
        let expected = rows
            .slice(0, 6)
            .rename_column(rows.schema().index_of("data.vec")?, "vec")?;
        assert_split_rows(&index, &expected).await?;
        Ok(())
    }

    async fn assert_split_rows(
        index: &IVFIndex<FlatIndex, FlatQuantizer>,
        expected: &RecordBatch,
    ) -> Result<()> {
        let mut actual = Vec::new();
        let mut hits = 0;
        for partition in 0..index.ivf_model().num_partitions() {
            let storage = index.load_partition_storage(partition, None).await?;
            for (position, id) in storage.row_ids().enumerate() {
                let value = storage
                    .vector(position as u32)
                    .as_primitive::<Float32Type>()
                    .value(0);
                actual.push((*id, value));
                let query = lance_index::vector::Query {
                    column: "vec".into(),
                    key: Arc::new(Float32Array::from(vec![value])),
                    k: 1,
                    lower_bound: None,
                    upper_bound: None,
                    minimum_nprobes: 1,
                    maximum_nprobes: None,
                    search_effort: 0.5,
                    ef: None,
                    refine_factor: None,
                    metric_type: Some(DistanceType::L2),
                    use_index: true,
                    query_parallelism: 1,
                    dist_q_c: 0.0,
                    approx_mode: Default::default(),
                    segment_ef: Default::default(),
                    rq_graph_scoring: Default::default(),
                };
                let found = index
                    .search_in_partition(
                        partition,
                        &query,
                        Arc::new(lance_index::prefilter::NoFilter),
                        &NoOpMetricsCollector,
                    )
                    .await?;
                hits += usize::from(found[ROW_ID].as_primitive::<UInt64Type>().value(0) == *id);
            }
        }
        actual.sort_by_key(|(id, _)| *id);
        let expected = expected[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .zip(
                expected["vec"]
                    .as_fixed_size_list()
                    .values()
                    .as_primitive::<Float32Type>()
                    .values()
                    .iter()
                    .copied(),
            )
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        assert_eq!(hits, expected.len(), "self-recall must be 1.0");
        Ok(())
    }

    #[tokio::test]
    async fn row_selection_keeps_repeated_input_rows_and_reads_only_missing_ids() -> Result<()> {
        let items = vectors(vec![0.0, 1.0, 9.0, 10.0]);
        let lists = ListArray::new(
            Arc::new(Field::new("item", items.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 2, 4].into()),
            items,
            None,
        );
        let batch = RecordBatch::try_from_iter([("vec", Arc::new(lists) as ArrayRef)])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await?;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let ids = rows[ROW_ID].as_primitive::<UInt64Type>();
        // Two batches for one logical row must survive, as when a multivector
        // scan slices a large row before quantization.
        let slices = split_multivector_rows(&rows.slice(0, 1), "vec", 1)?;
        assert_eq!(slices.len(), 2);
        let input = stream::unfold(slices.into_iter(), |mut slices| async move {
            slices.next().map(|batch| (Ok(batch), slices))
        })
        .boxed();
        let selected = select_vectors(
            Some(&dataset),
            "vec",
            input,
            RoaringTreemap::from_iter([ids.value(0), ids.value(1)]),
            None,
            true,
        )?
        .try_collect::<Vec<_>>()
        .await?;
        assert_eq!(selected.len(), 3);
        let actual: Vec<_> = selected
            .iter()
            .flat_map(|b| b[ROW_ID].as_primitive::<UInt64Type>().values().to_vec())
            .collect();
        assert_eq!(actual, vec![ids.value(0), ids.value(0), ids.value(1)]);
        let values: Vec<_> = selected
            .iter()
            .flat_map(|batch| {
                batch["vec"]
                    .as_list::<i32>()
                    .values()
                    .as_fixed_size_list()
                    .values()
                    .as_primitive::<Float32Type>()
                    .values()
                    .to_vec()
            })
            .collect();
        assert_eq!(values, vec![0.0, 1.0, 9.0, 10.0]);
        Ok(())
    }

    struct MissingPartition;

    #[lance_derive::async_trait]
    impl ShuffleReader for MissingPartition {
        async fn read_partition(
            &self,
            _: usize,
        ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
            Ok(None)
        }
        fn partition_size(&self, _: usize) -> Result<usize> {
            Ok(1)
        }
        fn total_loss(&self) -> Option<f64> {
            None
        }
    }

    #[tokio::test]
    async fn writer_rejects_missing_nonempty_partition() -> Result<()> {
        let dataset = dataset().await;
        let error = write_partitions(
            &options::<FlatIndex>(&dataset, Uuid::new_v4(), ()),
            &model(),
            &FlatQuantizer::new(1, DistanceType::L2),
            PreparedShuffle::ordinary(Arc::new(MissingPartition)),
            Vec::new(),
            RoaringTreemap::new(),
            &[Some(0), Some(1)],
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains("partition 0 is empty"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn constrained_vector_budget_sizing_and_threshold() {
        assert_eq!(
            constrained_vector_batch_bytes_for_limit(Some(256 * 1024 * 1024)),
            Some(4 * 1024 * 1024)
        );
        assert_eq!(
            constrained_split_sample_bytes_for_limit(Some(256 * 1024 * 1024)),
            Some(16 * 1024 * 1024)
        );
        assert_eq!(
            constrained_vector_batch_bytes_for_limit(Some(2 * 1024 * 1024 * 1024)),
            None
        );
        assert_eq!(constrained_vector_batch_bytes_for_limit(None), None);
        assert_eq!(constrained_split_sample_bytes_for_limit(None), None);
    }

    #[tokio::test]
    async fn split_shuffle_budget_releases_permit_after_detached_read_cancellation() -> Result<()> {
        let dataset = dataset().await;
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let budget = SplitShuffleBudget::acquire_for_limit(Some(256 * 1024 * 1024))
            .await?
            .expect("256 MiB limit should acquire constrained budget");

        // Block inside the stream read while holding the budget permit, then drop
        // the shuffle future mid-read and confirm the permit stays held until the
        // detached read completes, after which a retry acquires it cleanly.
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let entered_clone = entered.clone();
        let release_clone = release.clone();
        let gated_rows = rows.clone();
        let gated_stream = stream::once(async move {
            entered_clone.notify_one();
            release_clone.notified().await;
            Ok(gated_rows)
        })
        .boxed();

        let ivf = model();
        let quantizer = FlatQuantizer::new(1, DistanceType::L2);
        let quantizer_col = quantizer.column();
        let transformer = Arc::new(
            lance_index::vector::ivf::new_ivf_transformer_with_quantizer(
                ivf.centroids.clone().unwrap(),
                DistanceType::L2,
                "vec",
                quantizer.into(),
                None,
            )?,
        );
        let shuffler = create_owned_ivf_shuffler(
            ivf.num_partitions(),
            dataset_format_version(&dataset),
            None,
        )?;
        {
            let shuffle_fut = shuffle_transformed(
                gated_stream,
                None,
                None,
                transformer.clone(),
                quantizer_col,
                None,
                shuffler.as_ref(),
                Some(budget),
            );
            tokio::pin!(shuffle_fut);
            tokio::select! {
                _ = &mut shuffle_fut => panic!("gated shuffle unexpectedly completed early"),
                _ = entered.notified() => {}
            }
            // Dropping the inner scope drops the pinned shuffle future while
            // the detached read task is still blocked.
        }
        assert!(
            CONSTRAINED_SPLIT_SHUFFLE.try_acquire().is_err(),
            "permit must remain held while detached read task is still running"
        );

        // Unblock the detached read; the permit must be released promptly.
        release.notify_one();
        let retry_budget = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            SplitShuffleBudget::acquire_for_limit(Some(256 * 1024 * 1024)),
        )
        .await
        .expect("permit should be released once detached task finishes")?
        .expect("256 MiB retry should acquire budget");

        // Verify empty reassign_ids with active budget still slices oversized batches.
        let bounded = select_vectors(
            Some(&dataset),
            "vec",
            stream::iter([Ok(rows.clone())]).boxed(),
            RoaringTreemap::new(),
            Some(&retry_budget),
            true,
        )?
        .try_collect::<Vec<_>>()
        .await?;
        let total_rows: usize = bounded.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, rows.num_rows());
        drop(retry_budget);
        Ok(())
    }

    #[tokio::test]
    async fn multivector_constrained_scan_and_optimize_preserves_all_vectors() -> Result<()> {
        use crate::index::DatasetIndexExt;
        use crate::index::loading::DatasetIndexInternalExt;
        use crate::index::vector::VectorIndexParams;
        use lance_index::IndexType;
        use lance_index::optimize::OptimizeOptions;
        use lance_index::vector::ivf::IvfBuildParams;

        let tmp = tempfile::tempdir()?;
        let uri = tmp.path().to_str().unwrap();
        let item = Arc::new(Field::new("item", DataType::Float32, true));
        let vec_field = Arc::new(Field::new("item", DataType::FixedSizeList(item, 4), true));
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "vec",
            DataType::List(vec_field),
            false,
        )]));

        let make_batch = |row_lengths: &[usize], base: f32| -> RecordBatch {
            let mut offsets = vec![0_i32];
            let mut flat_vals = Vec::new();
            for (row_idx, &len) in row_lengths.iter().enumerate() {
                offsets.push(*offsets.last().unwrap() + len as i32);
                for v in 0..len {
                    let val = base + (row_idx as f32) * 0.01 + (v as f32) * 0.001;
                    flat_vals.extend_from_slice(&[val, val + 1.0, val + 2.0, val + 3.0]);
                }
            }
            let fsl =
                FixedSizeListArray::try_new_from_values(Float32Array::from(flat_vals), 4).unwrap();
            let list = arrow_array::ListArray::new(
                Arc::new(Field::new("item", fsl.data_type().clone(), true)),
                arrow_buffer::OffsetBuffer::new(offsets.into()),
                Arc::new(fsl),
                None,
            );
            RecordBatch::try_new(schema.clone(), vec![Arc::new(list)]).unwrap()
        };

        // Mixed short (1 vector) and long (16 vectors) rows across multiple fragments.
        let base_lengths: Vec<usize> = (0..20).map(|i| if i % 5 == 0 { 16 } else { 1 }).collect();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(&base_lengths, 1.0))], schema.clone()),
            uri,
            None,
        )
        .await?;
        let mut ivf = IvfBuildParams::new(2);
        ivf.target_partition_size = Some(16);
        let params = VectorIndexParams::with_ivf_flat_params(DistanceType::Cosine, ivf);
        ds.create_index(
            &["vec"],
            IndexType::Vector,
            Some("mv_idx".into()),
            &params,
            true,
        )
        .await?;

        let append_lengths: Vec<usize> = (0..30).map(|i| if i % 4 == 0 { 12 } else { 2 }).collect();
        ds.append(
            RecordBatchIterator::new(vec![Ok(make_batch(&append_lengths, 100.0))], schema.clone()),
            None,
        )
        .await?;

        // Verify constrained scan configuration sets single-row batches for multivectors.
        let mut constrained_scan = ds.scan();
        constrained_scan.project(&["vec"])?.with_row_id();
        configure_constrained_vector_scan(&mut constrained_scan, &ds, "vec", 128)?;
        let scanned = constrained_scan
            .try_into_stream()
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        assert!(
            scanned.iter().all(|b| b.num_rows() <= 1),
            "constrained multivector scan must decode at most 1 row per batch"
        );
        let expected_vectors: usize =
            base_lengths.iter().sum::<usize>() + append_lengths.iter().sum::<usize>();
        let scanned_vectors: usize = scanned
            .iter()
            .map(|b| b["vec"].as_list::<i32>().values().len())
            .sum();
        assert_eq!(scanned_vectors, expected_vectors);

        // Optimize and verify all vectors across both fragments are indexed.
        ds.optimize_indices(&OptimizeOptions::default()).await?;
        let indices = ds.load_indices().await?;
        assert_eq!(indices.len(), 1);
        let idx = ds
            .open_vector_index("vec", &indices[0].uuid, &NoOpMetricsCollector)
            .await?;
        let indexed_vectors: usize = (0..idx.ivf_model().num_partitions())
            .map(|p| idx.partition_size(p))
            .sum();
        assert_eq!(indexed_vectors, expected_vectors);
        Ok(())
    }

    #[test]
    fn test_bounded_pq_sample_size_for_limit_widening_budget() {
        let limit_384m = Some(384 * 1024 * 1024);
        let default_pq_rows = 256 * 256;

        // Int8 x 1536 accounts for 1 B Int8 + 4 B widened Float32 = 5 B/dim:
        // floor(96 MiB / (1536 * 5)) = 13,107 rows.
        assert_eq!(
            bounded_pq_sample_size_for_limit(default_pq_rows, 1536, &DataType::Int8, limit_384m),
            13_107
        );
        // Float16 x 1536 accounts for 2 B Float16 + 4 B widened Float32 = 6 B/dim:
        // floor(96 MiB / (1536 * 6)) = 10,922 rows.
        assert_eq!(
            bounded_pq_sample_size_for_limit(default_pq_rows, 1536, &DataType::Float16, limit_384m),
            10_922
        );
        // Float32 x 256 keeps all 65,536 requested rows inside 384 MiB (64 MiB <= 96 MiB).
        assert_eq!(
            bounded_pq_sample_size_for_limit(default_pq_rows, 256, &DataType::Float32, limit_384m),
            default_pq_rows
        );
        // Uncapped / large hosts preserve the full sample size.
        assert_eq!(
            bounded_pq_sample_size_for_limit(
                default_pq_rows,
                1536,
                &DataType::Int8,
                Some(64 * 1024 * 1024 * 1024),
            ),
            default_pq_rows
        );
        assert_eq!(
            bounded_pq_sample_size_for_limit(default_pq_rows, 1536, &DataType::Int8, None),
            default_pq_rows
        );
    }

    #[tokio::test]
    async fn test_train_quantizer_int8_1536_with_precomputed_centroids() -> Result<()> {
        use arrow_array::{Int8Array, RecordBatchIterator};
        use lance_index::vector::flat::index::FlatIndex;
        use lance_index::vector::pq::{PQBuildParams, ProductQuantizer};

        let dim = 1536i32;
        let rows = 512usize;
        let item_field = Arc::new(Field::new("item", DataType::Int8, false));
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(item_field.clone(), dim),
            false,
        )]));
        let values: Vec<i8> = (0..rows * dim as usize)
            .map(|i| ((i % 127) as i8).wrapping_sub(63))
            .collect();
        let fsl =
            FixedSizeListArray::try_new(item_field, dim, Arc::new(Int8Array::from(values)), None)?;
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)])?;
        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://train_quantizer_int8_1536",
            None,
        )
        .await?;

        // Pre-supplied Float32 IVF centroids (2 partitions x 1536d) as required for Int8 L2.
        let centroids = FixedSizeListArray::try_new_from_values(
            arrow_array::Float32Array::from(vec![0.0f32; 2 * dim as usize]),
            dim,
        )?;
        let ivf = IvfModel::new(centroids, None);
        let pq_params = PQBuildParams {
            num_sub_vectors: 16,
            num_bits: 4,
            max_iters: 2,
            sample_rate: 16,
            ..Default::default()
        };
        let options = BuildOptions::<FlatIndex, ProductQuantizer>::new(
            ds,
            "vec".to_string(),
            Path::from("idx"),
            DistanceType::L2,
            None,
            None,
            Some(pq_params),
            (),
            None,
            false,
        );
        let pq = train_quantizer(&options, &ivf).await?;
        assert_eq!(pq.dimension, dim as usize);
        assert_eq!(pq.num_sub_vectors, 16);
        assert_eq!(pq.num_bits, 4);
        Ok(())
    }

    #[rstest::rstest]
    #[case::normalized(SqInputSpace::L2Normalized, true)]
    #[case::raw(SqInputSpace::Raw, false)]
    #[tokio::test]
    async fn test_supplied_sq_model_uses_index_input_space(
        #[case] input_space: SqInputSpace,
        #[case] compatible: bool,
    ) -> Result<()> {
        let metadata = ScalarQuantizationMetadata {
            dim: 1,
            num_bits: 8,
            bounds: 0.25..1.0,
        };
        let params = SQBuildParams {
            sample_rate: usize::MAX,
            model: Some(SqModel::try_new(metadata.clone(), input_space)?),
            ..Default::default()
        };
        let options = BuildOptions::<FlatIndex, ScalarQuantizer>::new(
            dataset().await,
            "vec".into(),
            Path::from("idx"),
            DistanceType::Cosine,
            None,
            None,
            Some(params),
            (),
            None,
            false,
        );
        let result = train_quantizer(&options, &model()).await;
        if compatible {
            assert_eq!(result?.metadata(None), metadata);
        } else {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("cannot encode vectors")
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_compute_residual_owned_reuses_sampler_buffer_in_place() -> Result<()> {
        use arrow_array::{Float32Array, RecordBatchIterator};

        let dim = 4i32;
        let rows = 32usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, false));
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(item_field.clone(), dim),
            false,
        )]));
        let values: Vec<f32> = (0..rows * dim as usize).map(|i| (i as f32) + 1.0).collect();
        let fsl = FixedSizeListArray::try_new(
            item_field,
            dim,
            Arc::new(Float32Array::from(values)),
            None,
        )?;
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)])?;
        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://compute_residual_owned_inplace",
            None,
        )
        .await?;

        // Real sampler output uses Arrow's MutableBuffer allocation.
        let sample = utils::maybe_sample_training_data(&ds, "vec", 16, None).await?;
        assert_eq!(sample.len(), 16);
        let original_vals: Vec<f32> = sample
            .values()
            .as_primitive::<Float32Type>()
            .values()
            .to_vec();
        let in_ptr = sample.values().to_data().buffers()[0].as_ptr();

        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0f32, 2.0, 3.0, 4.0]),
            dim,
        )?;
        let residual = compute_residual_owned(&centroids, sample, DistanceType::L2)?;
        let out_ptr = residual.values().to_data().buffers()[0].as_ptr();
        assert_eq!(
            out_ptr, in_ptr,
            "uniquely owned sampler buffer must be mutated in place via Buffer::into_mutable"
        );
        let res_vals = residual.values().as_primitive::<Float32Type>().values();
        for (idx, (&orig, &res)) in original_vals.iter().zip(res_vals.iter()).enumerate() {
            let expected = orig - [1.0f32, 2.0, 3.0, 4.0][idx % 4];
            assert!((res - expected).abs() < 1e-6);
        }

        // Shared buffer must fall back cleanly without mutating the other clone.
        let shared = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![10.0f32, 20.0, 30.0, 40.0]),
            dim,
        )?;
        let keep_ref = shared.clone();
        let shared_res = compute_residual_owned(&centroids, shared, DistanceType::L2)?;
        assert_eq!(
            keep_ref.values().as_primitive::<Float32Type>().values(),
            &[10.0, 20.0, 30.0, 40.0]
        );
        assert_eq!(
            shared_res.values().as_primitive::<Float32Type>().values(),
            &[9.0, 18.0, 27.0, 36.0]
        );

        // Int8 vectors widened once to Float32 and mutated in place without a 3rd copy.
        let int8_vecs = FixedSizeListArray::try_new_from_values(
            arrow_array::Int8Array::from(vec![10i8, 20, 30, 40]),
            dim,
        )?;
        let int8_res = compute_residual_owned(&centroids, int8_vecs, DistanceType::L2)?;
        assert_eq!(int8_res.value_type(), DataType::Float32);
        assert_eq!(
            int8_res.values().as_primitive::<Float32Type>().values(),
            &[9.0, 18.0, 27.0, 36.0]
        );
        Ok(())
    }

    #[tokio::test]
    async fn order_merge_window_streams_reorders_windows_and_defers_later_builds() -> Result<()> {
        use std::sync::atomic::{AtomicBool, Ordering};

        let later_window_polled = Arc::new(AtomicBool::new(false));
        let later_window_polled_for_w2 = Arc::clone(&later_window_polled);
        let later_window_polled_for_w0 = Arc::clone(&later_window_polled);

        // Window 3..6 finishes first, followed by split singletons 1..2, 0..1, 2..3.
        let make_window = |range: std::ops::Range<usize>, on_poll: Option<Box<dyn Fn() + Send>>| {
            let mut on_poll = on_poll;
            let builds: MergeJobStream =
                stream::iter(range.clone())
                    .then(move |pid| {
                        if let Some(cb) = on_poll.take() {
                            cb();
                        }
                        async move {
                            Ok::<_, Error>((PartitionBuildResult::built(pid, None), None, None))
                        }
                    })
                    .boxed();
            Ok::<_, Error>(Budgeted::untracked((range, builds)))
        };

        let out_of_order = stream::iter(vec![
            make_window(
                3..6,
                Some(Box::new(move || {
                    later_window_polled_for_w2.store(true, Ordering::SeqCst);
                })),
            ),
            make_window(1..2, None),
            make_window(
                0..1,
                Some(Box::new(move || {
                    assert!(
                        !later_window_polled_for_w0.load(Ordering::SeqCst),
                        "later window builds must not start before earlier windows finish"
                    );
                })),
            ),
            make_window(2..3, None),
        ]);

        let yielded_pids: Vec<usize> = order_merge_window_streams(out_of_order)
            .map_ok(|window| window.value)
            .try_flatten()
            .map_ok(|(res, _, _)| res.partition_id)
            .try_collect()
            .await?;

        assert_eq!(yielded_pids, vec![0, 1, 2, 3, 4, 5]);
        assert!(later_window_polled.load(Ordering::SeqCst));
        Ok(())
    }
}
