// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::input::{
    DEFAULT_OPERATION_SPILL_BUDGET_BYTES, OperationSpillScope, RawVectorSource, RecordingInput,
    bound_raw_input, coalesce_raw_input,
};
use super::ivf_update::IvfUpdate;
use super::*;
use lance_index::vector::CENTROID_DIST_FIELD;
use lance_index::vector::shared::partition_writer::estimate_schema_row_bytes;
use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
use lance_linalg::distance::l2::F32L2Kernel;
use roaring::RoaringTreemap;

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
    /// Single backing-bound spill scope shared across planning, shuffle, PQ
    /// transposition, and retries of this operation.
    pub spill_scope: Option<OperationSpillScope>,
}

fn ensure_spill_scope<S: IvfSubIndex, Q: Quantization>(
    options: &BuildOptions<S, Q>,
    input: &mut BuildInput<Q>,
) -> Result<Option<OperationSpillScope>> {
    if let Some(scope) = &input.spill_scope {
        return Ok(Some(scope.clone()));
    }
    let Some(dataset) = options.dataset.as_ref() else {
        return Ok(None);
    };
    let scope =
        OperationSpillScope::try_default_for_session(&dataset.session().shared_spill_store())?;
    input.spill_scope = scope.clone();
    Ok(scope)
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
    let op_scope = ensure_spill_scope(options, input)?;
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
            let update_permit = acquire_constrained_optimize_update_permit().await?;
            let raw = prepare_replayable(options, vectors, op_scope.as_ref()).await?;
            let (updated, result) = ivf_update::update_ivf(
                dataset,
                &options.column,
                options.distance_type,
                model,
                existing_sources,
                &raw,
                target,
                options.f32_l2(),
                options.address_domain,
                update_permit.clone(),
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
/// unchanged old records and bounded windowed shuffles.
pub(in crate::index::vector) async fn build_ivf_index<
    S: IvfSubIndex + 'static,
    Q: Quantization + 'static,
>(
    options: &BuildOptions<S, Q>,
    input: &mut BuildInput<Q>,
    existing_sources: Vec<ExistingIndex>,
) -> Result<VectorIndexBuildSummary> {
    Box::pin(prepare_ivf_model(options, input, &existing_sources)).await?;
    maybe_trim_constrained_heap();
    let op_scope = ensure_spill_scope(options, input)?;
    let BuildInput {
        ivf,
        quantizer,
        vectors,
        update,
        ..
    } = input;
    let progress = &options.progress;
    let update = update
        .as_mut()
        .ok_or_else(|| Error::internal("IVF update result missing"))?;
    let ivf = ivf
        .as_ref()
        .ok_or_else(|| Error::internal("IVF model missing after update"))?;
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
    maybe_trim_constrained_heap();

    let is_prepared = matches!(
        vectors,
        VectorInput::Prepared(_)
            | VectorInput::PreparedGroupedArtifact(_)
            | VectorInput::Shuffled { .. }
    );
    let uses_custom_caller_shuffler = options.shuffler.is_some() && !update.merges_all();

    // Pre-prepared inputs, precomputed partition artifacts, or explicit custom
    // caller shufflers use the single-reader path directly.
    if is_prepared || uses_custom_caller_shuffler {
        let reassign_ids = update.effective_reassign_ids();
        let staying_loss = update.staying_neighbor_loss();
        let split_budget = match &*update {
            IvfUpdate::Split {
                reassign_ids,
                delta_neighbors,
                ..
            } if (!reassign_ids.is_empty()
                || !delta_neighbors.is_empty()
                || !matches!(
                    vectors,
                    VectorInput::Empty | VectorInput::Replayable(RawVectorSource::Empty)
                ))
                && !is_prepared =>
            {
                SplitShuffleBudget::acquire().await?
            }
            _ => None,
        };
        // Non-windowed single-reader shufflers (explicit caller shufflers and
        // `create_index`) cannot adaptively subdivide on `DiskCapExceeded`, so
        // keep their shuffle input/output on the caller's session `SpillStore`
        // rather than imposing the 1200 MiB windowed-optimize child cap.
        let single_reader_shuffle_scope = if is_prepared { op_scope.as_ref() } else { None };
        let selected = prepare_shuffle_input(
            options,
            ivf,
            quantizer,
            vectors,
            update,
            split_budget.as_deref(),
            single_reader_shuffle_scope,
        )
        .boxed()
        .await?;
        let reader = match selected {
            ShuffleInput::Prepared(reader) => reader,
            ShuffleInput::Vectors { data, source } => {
                let shuffler = options
                    .shuffler
                    .as_deref()
                    .ok_or_else(|| Error::invalid_input("shuffler not set before shuffle data"))?;
                let reader = shuffle_and_quantize(
                    options,
                    ivf,
                    quantizer,
                    data,
                    shuffler,
                    split_budget.clone(),
                    single_reader_shuffle_scope,
                )
                .boxed()
                .await?;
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
        let skip_graph_reuse_partitions = update.delta_neighbors().cloned().unwrap_or_default();
        return finish_single_reader_merge(
            options,
            ivf,
            quantizer,
            reader,
            existing_sources,
            reassign_ids,
            &update.old_partition_ids(ivf.num_partitions()),
            op_scope.as_ref(),
            staying_loss,
            &skip_graph_reuse_partitions,
        )
        .await;
    }

    // Check for precomputed partition artifact before windowed shuffle.
    if let Some(artifact_reader) = open_precomputed_partition_artifact(
        options,
        ivf,
        quantizer,
        matches!(vectors, VectorInput::Stream(_)),
    )
    .boxed()
    .await?
    {
        if !update.reassign_ids().is_empty() || update.delta_neighbors().is_some() {
            return Err(Error::invalid_input(
                "precomputed partition artifacts cannot be combined with reassigned rows",
            ));
        }
        progress
            .stage_start("shuffle", Some(artifact_reader.num_rows() as u64), "rows")
            .await?;
        let reader = PreparedShuffle::artifact(artifact_reader);
        *vectors = reader.clone().into_input();
        progress.stage_complete("shuffle").await?;
        return finish_single_reader_merge(
            options,
            ivf,
            quantizer,
            reader,
            existing_sources,
            RoaringTreemap::new(),
            &update.old_partition_ids(ivf.num_partitions()),
            op_scope.as_ref(),
            0.0,
            &RoaringBitmap::new(),
        )
        .await;
    }

    // Check for empty input + empty reassignments fast path.
    if update.reassign_ids().is_empty()
        && update.delta_neighbors().is_none()
        && matches!(
            vectors,
            VectorInput::Empty | VectorInput::Replayable(RawVectorSource::Empty)
        )
    {
        let reader: Arc<dyn ShuffleReader> = Arc::new(EmptyReader);
        *vectors = VectorInput::Shuffled {
            source: RawVectorSource::Empty,
            reader: reader.clone(),
        };
        return finish_single_reader_merge(
            options,
            ivf,
            quantizer,
            PreparedShuffle::ordinary(reader),
            existing_sources,
            RoaringTreemap::new(),
            &update.old_partition_ids(ivf.num_partitions()),
            op_scope.as_ref(),
            0.0,
            &RoaringBitmap::new(),
        )
        .await;
    }

    // Owned-shuffler bounded windowed execution (M2 + M3).
    build_ivf_index_windowed(
        options,
        ivf,
        quantizer,
        vectors,
        update,
        existing_sources,
        op_scope,
    )
    .boxed()
    .await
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
    let op_scope = ensure_spill_scope(options, input)?;
    let appended = prepare_replayable(options, &mut input.vectors, op_scope.as_ref()).await?;
    match appended {
        RawVectorSource::Empty => {
            let fragments = coverage.iter().collect::<Vec<_>>();
            input.vectors = VectorInput::Replayable(RawVectorSource::dataset(
                Arc::new(dataset.clone()),
                options.column.clone(),
                Some(fragments),
                options.address_domain,
                false,
                op_scope.clone(),
            ));
        }
        RawVectorSource::Dataset {
            fragments,
            filter_nulls,
            ..
        } => {
            let union_fragments = fragments.map(|appended_frags| {
                let mut union = coverage.clone();
                union.extend(appended_frags);
                union.iter().collect::<Vec<_>>()
            });
            input.vectors = VectorInput::Replayable(RawVectorSource::dataset(
                Arc::new(dataset.clone()),
                options.column.clone(),
                union_fragments,
                options.address_domain,
                filter_nulls,
                op_scope.clone(),
            ));
        }
        RawVectorSource::Replay(_) => {
            let fragments = coverage.iter().collect::<Vec<_>>();
            let current = scan_dataset_vectors(
                dataset,
                &options.column,
                Some(&fragments),
                options.address_domain,
            )
            .await?;
            input.vectors = VectorInput::Stream(appended.open().await?.chain(current).boxed());
        }
    }
    Ok(())
}

pub(super) async fn prepare_replayable<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
    input: &mut VectorInput,
    op_scope: Option<&OperationSpillScope>,
) -> Result<RawVectorSource> {
    if matches!(input, VectorInput::Stream(_)) {
        let VectorInput::Stream(stream) = std::mem::replace(input, VectorInput::Consumed) else {
            return Err(Error::internal("IVF stream input changed before recording"));
        };
        let budget = bounded_vector_scan_batch_bytes().unwrap_or(RAW_VECTOR_FETCH_BYTES);
        *input = VectorInput::Recording(Box::new(RecordingInput::new(coalesce_raw_input(
            bound_raw_input(stream, &options.column, budget),
            &options.column,
            budget,
        ))));
    }
    let source = match input {
        VectorInput::Dataset => RawVectorSource::dataset(
            Arc::new(options.dataset.clone().ok_or_else(|| {
                Error::invalid_input("dataset missing before replaying IVF input")
            })?),
            options.column.clone(),
            options.fragment_filter.clone(),
            options.address_domain,
            false,
            op_scope.cloned(),
        ),
        VectorInput::Empty => RawVectorSource::Empty,
        VectorInput::Recording(recording) => {
            // Authoritative opaque caller streams stay on the parent session
            // spill store to preserve uncapped `Session::default()` semantics
            // while sharing any parent `DiskQuota` with `op_scope`.
            let dataset = options.dataset.as_ref().ok_or_else(|| {
                Error::invalid_input("dataset missing before recording IVF input")
            })?;
            RawVectorSource::Replay(recording.finish(dataset.session().spill_store()).await?)
        }
        VectorInput::Replayable(source) | VectorInput::Shuffled { source, .. } => match op_scope {
            Some(scope) => source.clone().with_spill_scope(scope.clone()),
            None => source.clone(),
        },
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
    op_scope: Option<&OperationSpillScope>,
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
            Some(RawVectorSource::dataset(
                Arc::new(
                    options
                        .dataset
                        .clone()
                        .ok_or_else(|| Error::internal("dataset missing before shuffle"))?,
                ),
                options.column.clone(),
                options.fragment_filter.clone(),
                options.address_domain,
                false,
                op_scope.cloned(),
            )),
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
        if source.is_dataset_or_empty()
            && let Some(dataset) = options.dataset.as_ref()
        {
            assignment.assign_from_dataset(dataset, data).await?
        } else {
            let reassigned = select_vectors(
                options.dataset.as_ref(),
                &options.column,
                source.open().await?,
                reassign_ids,
                None,
                options.address_domain,
            )?;
            assignment.assign(data, reassigned).await?
        }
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
        dataset
            .ok_or_else(|| Error::invalid_input("dataset not set before reading reassigned rows"))?
            .clone(),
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

/// Combined row count for output `partition`: newly shuffled rows plus all
/// existing source postings mapped from `old_partition`.
fn combined_partition_rows(
    reader: &dyn ShuffleReader,
    partition: usize,
    old_partition: Option<usize>,
    existing_sources: &[ExistingIndex],
) -> Result<usize> {
    let mut combined = reader.partition_size(partition)?;
    if let Some(old_part) = old_partition {
        for source in existing_sources {
            if old_part < source.index.ivf_model().num_partitions() {
                combined = combined.saturating_add(source.index.partition_size(old_part));
            }
        }
    }
    Ok(combined)
}

#[cfg(test)]
tokio::task_local! {
    static FORCE_STREAMED_FLAT_MERGE: std::sync::Arc<std::sync::atomic::AtomicUsize>;
}

#[cfg(test)]
pub(in crate::index) async fn with_forced_streamed_flat_merge<F: std::future::Future>(
    fut: F,
) -> (F::Output, usize) {
    let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let out = FORCE_STREAMED_FLAT_MERGE.scope(counter.clone(), fut).await;
    (out, counter.load(std::sync::atomic::Ordering::SeqCst))
}

/// Conservative per-row memory overhead (bytes) for loading an existing HNSW
/// partition graph (`OldPartitionGraph` neighbors + distances + `row_ids`)
/// and reconstructing the merged HNSW graph + node/id mappings simultaneously.
///
/// Level-0 holds up to `2 * m` neighbors (`u32` id + `f32` dist = 8 bytes each)
/// plus per-node mapping/vec headers (~48 bytes), doubled for simultaneous old
/// and reconstructed graphs.
pub(in crate::index) fn hnsw_merge_per_row_overhead_bytes(m: usize) -> usize {
    let max_connections = m.max(1).saturating_mul(2);
    let single_graph_per_node = max_connections.saturating_mul(8).saturating_add(48);
    single_graph_per_node.saturating_mul(2)
}

/// Validate execution-worker decoded peak memory and compute safe partition
/// concurrency for v2 non-streamable (`HNSW`) vector merges routed through
/// [`write_partitions`] before decoding any partition.
///
/// Note: legacy v1 IVF-PQ writes route through `ivf/io.rs` instead of
/// `write_partitions`, and consolidation already rejects legacy direct merges.
pub(in crate::index) fn non_streamed_merge_concurrency(
    max_partition_rows: usize,
    row_bytes: usize,
    extra_per_row_bytes: usize,
    memory_limit: Option<u64>,
    cpus: usize,
) -> Result<usize> {
    let cpus = cpus.max(1);
    // `merge_partition_graphs` retains source `batches`, concatenated `rows`,
    // and gathered `storage_of` simultaneously (`3×` vector storage bytes)
    // alongside old and reconstructed graph structures.
    let per_row_peak = (row_bytes.max(1) as u64)
        .saturating_mul(3)
        .saturating_add(extra_per_row_bytes as u64);
    let per_partition_peak = (max_partition_rows as u64).saturating_mul(per_row_peak);
    match memory_limit {
        Some(limit) => {
            let safe_budget = limit / 4;
            if per_partition_peak > safe_budget {
                return Err(Error::not_supported(format!(
                    "vector index merge partition requires ~{per_partition_peak} bytes decoded peak \
                     (exceeds execution worker safe budget {safe_budget} bytes under {limit}-byte memory limit)"
                )));
            }
            if constrained_vector_batch_bytes_for_limit(Some(limit)).is_some()
                || per_partition_peak == 0
            {
                Ok(1)
            } else {
                Ok((safe_budget / per_partition_peak).clamp(1, cpus as u64) as usize)
            }
        }
        None => {
            if per_partition_peak > 256 * 1024 * 1024 {
                Ok(1)
            } else {
                Ok(cpus)
            }
        }
    }
}

#[cfg(test)]
tokio::task_local! {
    static TEST_MERGE_MEMORY_LIMIT_BYTES: Option<u64>;
}

fn non_streamed_merge_memory_limit_bytes() -> Option<u64> {
    #[cfg(test)]
    if let Ok(limit) = TEST_MERGE_MEMORY_LIMIT_BYTES.try_with(|limit| *limit) {
        return limit;
    }
    lance_core::memory::cgroup_memory_limit_bytes()
}

fn compute_hnsw_merge_per_row_overhead<S: IvfSubIndex>(params: &S::BuildParams) -> usize {
    if S::name() == HNSW::name() {
        let m = S::empty_partition_metadata(Some(params))
            .and_then(|json| {
                serde_json::from_str::<lance_index::vector::hnsw::HnswMetadata>(&json).ok()
            })
            .map(|meta| meta.params.m)
            .unwrap_or_else(|| lance_index::vector::hnsw::builder::HnswBuildParams::default().m);
        hnsw_merge_per_row_overhead_bytes(m)
    } else {
        0
    }
}

fn existing_merge_storage_row_bytes<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    storage_schema: &arrow_schema::Schema,
    existing_sources: &[ExistingIndex],
) -> usize {
    let mut storage_row_bytes = estimate_schema_row_bytes(storage_schema);
    for source in existing_sources {
        if let Some(ivf_index) = source
            .index
            .as_any()
            .downcast_ref::<super::super::v2::IVFIndex<S, Q>>()
        {
            storage_row_bytes =
                storage_row_bytes.max(estimate_schema_row_bytes(&ivf_index.storage().schema()));
        }
    }
    storage_row_bytes
}

fn existing_partition_rows(
    old_partition: Option<usize>,
    existing_sources: &[ExistingIndex],
) -> usize {
    old_partition
        .map(|old_p| {
            existing_sources
                .iter()
                .filter(|s| old_p < s.index.ivf_model().num_partitions())
                .map(|s| s.index.partition_size(old_p))
                .sum()
        })
        .unwrap_or(0)
}

/// Shared `#14602` decoded-peak guard and safe partition concurrency calculator
/// enforced uniformly across `write_partitions`, windowed multi-partition merge
/// (`build_merge_partition_stream`), and windowed singleton merge
/// (`build_singleton_partition`).
#[derive(Clone, Copy)]
struct NonStreamedMergeGuard {
    all_v2_flat_sources: bool,
    storage_row_bytes: usize,
    hnsw_per_row_overhead: usize,
    memory_limit: Option<u64>,
    cpus: usize,
}

impl NonStreamedMergeGuard {
    fn new<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
        params: &S::BuildParams,
        storage_schema: &arrow_schema::Schema,
        existing_sources: &[ExistingIndex],
        memory_limit: Option<u64>,
        cpus: usize,
    ) -> Self {
        let is_flat = S::name() == lance_index::vector::flat::index::FlatIndex::name();
        let all_v2_flat_sources = is_flat
            && existing_sources.iter().all(|source| {
                source
                    .index
                    .as_any()
                    .is::<super::super::v2::IVFIndex<S, Q>>()
            });
        let storage_row_bytes =
            existing_merge_storage_row_bytes::<S, Q>(storage_schema, existing_sources);
        let hnsw_per_row_overhead = compute_hnsw_merge_per_row_overhead::<S>(params);
        Self {
            all_v2_flat_sources,
            storage_row_bytes,
            hnsw_per_row_overhead,
            memory_limit,
            cpus,
        }
    }

    fn concurrency_for_rows(&self, max_partition_rows: usize) -> Result<Option<usize>> {
        if self.all_v2_flat_sources {
            return Ok(None);
        }
        Ok(Some(non_streamed_merge_concurrency(
            max_partition_rows,
            self.storage_row_bytes,
            self.hnsw_per_row_overhead,
            self.memory_limit,
            self.cpus,
        )?))
    }

    fn concurrency_for_window(
        &self,
        window: Range<usize>,
        old_partition_ids: &[Option<usize>],
        existing_sources: &[ExistingIndex],
        reader: &dyn ShuffleReader,
    ) -> Result<Option<usize>> {
        if self.all_v2_flat_sources || existing_sources.is_empty() {
            return Ok(None);
        }
        let w_start = window.start;
        let mut max_partition_rows = 0usize;
        for partition in window {
            let old_part_opt = old_partition_ids.get(partition).copied().flatten();
            let combined = combined_partition_rows(
                reader,
                partition - w_start,
                old_part_opt,
                existing_sources,
            )?;
            max_partition_rows = max_partition_rows.max(combined);
        }
        self.concurrency_for_rows(max_partition_rows)
    }

    fn validate_existing_sources(
        &self,
        num_partitions: usize,
        old_partition_ids: &[Option<usize>],
        existing_sources: &[ExistingIndex],
    ) -> Result<()> {
        if self.all_v2_flat_sources || existing_sources.is_empty() {
            return Ok(());
        }
        let mut max_existing_rows = 0usize;
        for old_part_opt in old_partition_ids.iter().take(num_partitions) {
            max_existing_rows =
                max_existing_rows.max(existing_partition_rows(*old_part_opt, existing_sources));
        }
        let _ = self.concurrency_for_rows(max_existing_rows)?;
        Ok(())
    }
}

const WINDOW_RAW_VECTOR_COL: &str = "__ivf_window_raw_vector";

/// Build the single immutable quantization transformer for `build_ivf_index`.
fn build_quantize_transformer<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
    ivf: &IvfModel,
    quantizer: &Q,
) -> Result<Arc<IvfTransformer>> {
    let centroids = ivf
        .centroids
        .clone()
        .ok_or_else(|| Error::invalid_input("IVF centroids not set before shuffling"))?;
    let f32_l2 = options.f32_l2();
    Ok(Arc::new(if f32_l2 == F32L2Kernel::FourAccumulators {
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
    }))
}

/// Compute distance from row `row` in `vectors` to centroid `part_id` in
/// `centroids` without per-row Arrow slice allocations on the hot `Float32`
/// L2/Dot/Cosine path.
#[inline]
fn compute_row_centroid_dist(
    loss_metric: DistanceType,
    vectors: &FixedSizeListArray,
    centroids: &FixedSizeListArray,
    row: usize,
    part_id: usize,
) -> Result<f32> {
    if let (Some(vec_f32), Some(cent_f32)) = (
        vectors
            .values()
            .as_primitive_opt::<datatypes::Float32Type>(),
        centroids
            .values()
            .as_primitive_opt::<datatypes::Float32Type>(),
    ) {
        let dim = vectors.value_length() as usize;
        if centroids.value_length() as usize == dim {
            let v_start = (vectors.offset() + row) * dim;
            let c_start = (centroids.offset() + part_id) * dim;
            let v = &vec_f32.values()[v_start..v_start + dim];
            let c = &cent_f32.values()[c_start..c_start + dim];
            match loss_metric {
                DistanceType::L2 => return Ok(lance_linalg::distance::l2::l2(v, c)),
                DistanceType::Dot => return Ok(lance_linalg::distance::dot::dot_distance(v, c)),
                _ => {}
            }
        }
    }
    Ok(loss_metric
        .batch(&vectors.value(row), &centroids.slice(part_id, 1))?
        .value(0))
}

/// Filter a batch carrying preassigned global `PART_ID_COLUMN` to `[w_start..w_end)`
/// and recompute exact `LOSS_METADATA_KEY` over only the kept rows.
fn filter_preassigned_batch_to_window(
    batch: RecordBatch,
    column: &str,
    centroids: &FixedSizeListArray,
    distance_type: DistanceType,
    window: Range<u32>,
) -> Result<RecordBatch> {
    if batch.num_rows() == 0 {
        return Ok(batch);
    }
    let parts = batch
        .column_by_name(PART_ID_COLUMN)
        .ok_or_else(|| Error::internal("preassigned batch missing PART_ID_COLUMN"))?
        .as_primitive::<datatypes::UInt32Type>();
    let mut keep_count = 0usize;
    let keep = BooleanArray::from_iter(parts.iter().map(|part| {
        let kept = part.is_some_and(|p| window.contains(&p));
        if kept {
            keep_count += 1;
        }
        Some(kept)
    }));
    if keep_count == 0 {
        return Ok(RecordBatch::new_empty(batch.schema()));
    }
    if keep_count == batch.num_rows() && batch.schema().metadata().contains_key(LOSS_METADATA_KEY) {
        return Ok(batch);
    }
    let filtered = arrow::compute::filter_record_batch(&batch, &keep)?;
    let raw_vectors = filtered
        .column_by_name(column)
        .ok_or_else(|| Error::internal(format!("batch missing vector column {column}")))?
        .as_fixed_size_list();
    let (loss_metric, norm_vectors) = if distance_type == DistanceType::Cosine {
        (DistanceType::L2, normalize_fsl(raw_vectors)?)
    } else {
        (distance_type, raw_vectors.clone())
    };
    let kept_parts = filtered
        .column_by_name(PART_ID_COLUMN)
        .ok_or_else(|| Error::internal("filtered batch missing PART_ID_COLUMN"))?
        .as_primitive::<datatypes::UInt32Type>();
    let mut loss = 0.0f64;
    for (row, &part) in kept_parts.values().iter().enumerate() {
        loss +=
            compute_row_centroid_dist(loss_metric, &norm_vectors, centroids, row, part as usize)?
                as f64;
    }
    Ok(filtered.add_metadata(LOSS_METADATA_KEY.to_owned(), loss.to_string())?)
}

/// Lookup mapping an existing delta-neighbor row ID to its original partition `q`.
/// Uses zero-allocation `Single(q)` when scanning a single oversized delta-neighbor
/// partition and a RAM-bounded `Map` when packing multiple small neighbor partitions.
enum DeltaSourceLookup {
    Single(u32),
    Map(HashMap<u64, u32>),
}

impl DeltaSourceLookup {
    #[inline]
    fn get(&self, row_id: u64) -> Option<u32> {
        match self {
            Self::Single(q) => Some(*q),
            Self::Map(map) => map.get(&row_id).copied(),
        }
    }
}

/// Estimate per-row decoded memory footprint during partition merge.
///
/// For `FlatIndex` (`!is_hnsw`), PQ/RQ merge stages reserve 2x storage row
/// bytes for decode/repack headroom (falling back cleanly to
/// `PoolFallback::StreamExclusive` under tight pools). For HNSW (`is_hnsw`),
/// input admission matches the upstream fresh-build contract (decoded storage
/// row bytes, with actual built graph bytes charged post-build via
/// `MemoryPoolBroker::acquire_or_record_debt`) so valid single-partition builds
/// (e.g. 1M PQ(128) rows under 1.5/2.0 GiB default brokers) are not rejected
/// before graph construction.
fn estimate_per_row_merge_weight_from_row_bytes(
    storage_row_bytes: usize,
    quantization_type: QuantizationType,
    is_hnsw: bool,
) -> usize {
    if is_hnsw {
        return storage_row_bytes;
    }
    match quantization_type {
        QuantizationType::Product | QuantizationType::Rabit => storage_row_bytes.saturating_mul(2),
        _ => storage_row_bytes,
    }
}

#[cfg(test)]
fn estimate_per_row_merge_weight(
    storage_schema: &arrow_schema::Schema,
    quantization_type: QuantizationType,
    is_hnsw: bool,
) -> usize {
    estimate_per_row_merge_weight_from_row_bytes(
        estimate_schema_row_bytes(storage_schema),
        quantization_type,
        is_hnsw,
    )
}

/// Maximum entries allowed in one `DeltaSourceLookup::Map` during M2 delta-neighbor
/// routing (`<= 1/64` of effective memory limit, clamped to `[2 MiB, 64 MiB]` at
/// ~32 B/entry: 786k entries at 1.5 GiB, 1M at 2 GiB, 2M at 64 GiB).
fn max_delta_source_map_entries_for_limit(memory_limit: Option<u64>) -> usize {
    const BYTES_PER_ENTRY: usize = 32;
    let budget_bytes = memory_limit
        .map(|limit| ((limit / 64) as usize).clamp(2 * 1024 * 1024, 64 * 1024 * 1024))
        .unwrap_or(64 * 1024 * 1024);
    (budget_bytes / BYTES_PER_ENTRY).max(1)
}

fn max_delta_source_map_entries() -> usize {
    max_delta_source_map_entries_for_limit(effective_memory_limit_bytes())
}

/// Pack contiguous delta-neighbor partitions into RAM-bounded scan groups so
/// `DeltaSourceLookup::Map` never exceeds `max_entries`. Any single partition
/// exceeding `max_entries` forms a singleton group scanned with `DeltaSourceLookup::Single(q)`.
fn plan_delta_neighbor_groups(
    delta_rows: &[(usize, RoaringTreemap)],
    max_entries: usize,
) -> Vec<Range<usize>> {
    let mut groups = Vec::new();
    let mut start = 0usize;
    while start < delta_rows.len() {
        let mut end = start + 1;
        let mut count = delta_rows[start].1.len() as usize;
        if count <= max_entries {
            while end < delta_rows.len() {
                let next = delta_rows[end].1.len() as usize;
                if count.saturating_add(next) > max_entries {
                    break;
                }
                count = count.saturating_add(next);
                end += 1;
            }
        }
        groups.push(start..end);
        start = end;
    }
    groups
}

/// Specification for one RAM-bounded existing-row routing pass.
enum ExistingScanPass {
    /// Scan only `split_reassign_ids` (minus `seen_new_ids`) with no delta-neighbor lookup.
    SplitOnly,
    /// Scan `delta_neighbor_rows[group]` (and optionally `split_reassign_ids` when
    /// `include_split` is true and `group` fits in `DeltaSourceLookup::Map`).
    DeltaGroup {
        group: Range<usize>,
        include_split: bool,
    },
}

fn plan_existing_scan_passes(
    has_split_ids: bool,
    delta_rows: &[(usize, RoaringTreemap)],
    max_entries: usize,
) -> Vec<ExistingScanPass> {
    let groups = plan_delta_neighbor_groups(delta_rows, max_entries);
    if groups.is_empty() {
        return if has_split_ids {
            vec![ExistingScanPass::SplitOnly]
        } else {
            Vec::new()
        };
    }
    let first_group_rows: usize = delta_rows[groups[0].clone()]
        .iter()
        .map(|(_, ids)| ids.len() as usize)
        .sum();
    let first_fits_map = first_group_rows <= max_entries;
    let mut passes =
        Vec::with_capacity(groups.len() + usize::from(has_split_ids && !first_fits_map));
    if has_split_ids && !first_fits_map {
        passes.push(ExistingScanPass::SplitOnly);
    }
    for (idx, group) in groups.into_iter().enumerate() {
        passes.push(ExistingScanPass::DeltaGroup {
            group,
            include_split: idx == 0 && has_split_ids && first_fits_map,
        });
    }
    passes
}

/// Resolve one [`ExistingScanPass`] into `(scan_ids, source_lookup, superseded_delta_ids)`,
/// sharing identical split/delta selection, superseded new-row exclusion, and
/// `DeltaSourceLookup` construction across both `score_routing_prepass` and
/// `run_window_0_multi`.
fn resolve_existing_scan_pass(
    pass: ExistingScanPass,
    delta_rows: &[(usize, RoaringTreemap)],
    split_ids: &RoaringTreemap,
    seen_new_ids: &RoaringTreemap,
) -> (
    RoaringTreemap,
    Option<Arc<DeltaSourceLookup>>,
    RoaringTreemap,
) {
    match pass {
        ExistingScanPass::SplitOnly => {
            let mut ids = split_ids.clone();
            ids -= seen_new_ids;
            (ids, None, RoaringTreemap::new())
        }
        ExistingScanPass::DeltaGroup {
            group,
            include_split,
        } => {
            if !include_split && group.len() == 1 {
                let (q, ids_map) = &delta_rows[group.start];
                let mut clean = ids_map.clone();
                let superseded = if !seen_new_ids.is_empty() {
                    let s = &clean & seen_new_ids;
                    clean -= seen_new_ids;
                    s
                } else {
                    RoaringTreemap::new()
                };
                if !split_ids.is_empty() {
                    clean -= split_ids;
                }
                (
                    clean,
                    Some(Arc::new(DeltaSourceLookup::Single(*q as u32))),
                    superseded,
                )
            } else {
                let group_rows: usize = delta_rows[group.clone()]
                    .iter()
                    .map(|(_, ids)| ids.len() as usize)
                    .sum();
                let mut row_to_source_q = HashMap::with_capacity(group_rows);
                let mut ids = RoaringTreemap::new();
                let mut superseded = RoaringTreemap::new();
                for (q, ids_map) in &delta_rows[group] {
                    let q_u32 = *q as u32;
                    for id in ids_map.iter() {
                        if seen_new_ids.contains(id) {
                            superseded.insert(id);
                        } else if !split_ids.contains(id) {
                            row_to_source_q.insert(id, q_u32);
                            ids.insert(id);
                        }
                    }
                }
                if include_split {
                    ids |= split_ids;
                    ids -= seen_new_ids;
                }
                let lookup = if row_to_source_q.is_empty() {
                    None
                } else {
                    Some(Arc::new(DeltaSourceLookup::Map(row_to_source_q)))
                };
                (ids, lookup, superseded)
            }
        }
    }
}

type ScoredRawBatch = (RecordBatch, f64, Vec<u64>, Vec<(u32, u64)>);

/// Score a raw batch using the shared immutable `partition_scorer`, optionally
/// applying M2 delta-only neighbor filtering (`source_partition_by_row = Some(lookup)`
/// for rows present in `lookup`, while rows absent from `lookup` are treated as split/new
/// rows), keeping only rows in `window`, recording migrating/deferred rows, and
/// restoring original un-normalized raw vectors with exact kept-row loss (and
/// `CENTROID_DIST_COLUMN` when `keep_distance` is true, e.g. for `IVF_RQ`).
#[allow(clippy::too_many_arguments)]
fn score_and_filter_raw_batch(
    batch: &RecordBatch,
    column: &str,
    partition_scorer: &IvfTransformer,
    centroids: &FixedSizeListArray,
    distance_type: DistanceType,
    window: Range<u32>,
    source_partition_by_row: Option<&DeltaSourceLookup>,
    exclude_ids: Option<&RoaringTreemap>,
    record_deferred: bool,
    keep_distance: bool,
    deferred_counts: Option<&[AtomicUsize]>,
) -> Result<ScoredRawBatch> {
    if batch.num_rows() == 0 {
        return Ok((batch.clone(), 0.0, Vec::new(), Vec::new()));
    }
    let flat = Flatten::new(column).transform(batch)?;
    if flat.num_rows() == 0 {
        return Ok((flat, 0.0, Vec::new(), Vec::new()));
    }
    // Bound peak `[rows x K]` distance-matrix allocation inside `partition_scorer`
    // when both batch rows and centroid count are large (e.g., 6,144 x 2,966 = 73 MiB).
    const MAX_SCORING_SLICE_ROWS: usize = 1024;
    if flat.num_rows() > MAX_SCORING_SLICE_ROWS && centroids.len() > 256 {
        let mut kept_batches = Vec::new();
        let mut total_kept_loss = 0.0f64;
        let mut total_staying_loss = 0.0f64;
        let mut all_migrated = Vec::new();
        let mut all_deferred = Vec::new();
        let mut empty_schema: Option<arrow_schema::SchemaRef> = None;
        let mut offset = 0usize;
        while offset < flat.num_rows() {
            let len = MAX_SCORING_SLICE_ROWS.min(flat.num_rows() - offset);
            let sub = flat.slice(offset, len);
            let (kept, stay, mig, def) = score_and_filter_raw_batch(
                &sub,
                column,
                partition_scorer,
                centroids,
                distance_type,
                window.clone(),
                source_partition_by_row,
                exclude_ids,
                record_deferred,
                keep_distance,
                deferred_counts,
            )?;
            total_staying_loss += stay;
            all_migrated.extend(mig);
            all_deferred.extend(def);
            if kept.num_rows() > 0 {
                total_kept_loss += kept
                    .metadata()
                    .get(LOSS_METADATA_KEY)
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
                kept_batches.push(kept);
            } else if empty_schema.is_none() {
                empty_schema = Some(kept.schema());
            }
            offset += len;
        }
        let combined = if kept_batches.is_empty() {
            let schema = empty_schema.unwrap_or_else(|| flat.schema());
            RecordBatch::new_empty(schema)
                .add_metadata(LOSS_METADATA_KEY.to_owned(), "0".to_string())?
        } else if kept_batches.len() == 1 {
            kept_batches.pop().unwrap()
        } else {
            arrow::compute::concat_batches(kept_batches[0].schema_ref(), &kept_batches)?
                .add_metadata(LOSS_METADATA_KEY.to_owned(), total_kept_loss.to_string())?
        };
        return Ok((combined, total_staying_loss, all_migrated, all_deferred));
    }
    let preserve_raw = distance_type == DistanceType::Cosine;
    let assigned = if preserve_raw {
        let raw_col = flat
            .column_by_name(column)
            .ok_or_else(|| Error::invalid_input(format!("batch missing vector column {column}")))?
            .clone();
        let with_raw = flat.try_with_column(
            Field::new(WINDOW_RAW_VECTOR_COL, raw_col.data_type().clone(), true),
            raw_col,
        )?;
        partition_scorer.transform(&with_raw)?
    } else {
        partition_scorer.transform(&flat)?
    };
    if assigned.num_rows() == 0 {
        return Ok((
            RecordBatch::new_empty(flat.schema()),
            0.0,
            Vec::new(),
            Vec::new(),
        ));
    }
    let parts = assigned
        .column_by_name(PART_ID_COLUMN)
        .ok_or_else(|| Error::internal("scored batch missing PART_ID_COLUMN"))?
        .as_primitive::<datatypes::UInt32Type>();
    // Full-window M == 1 pure-append fast path: every row with a valid
    // `part_id` falls inside `0..K`, and `partition_scorer` already attached
    // the exact `LOSS_METADATA_KEY` from its SIMD/GEMM assignment pass.
    // Skip scalar per-row distance recomputation and full-batch filter copy.
    if source_partition_by_row.is_none()
        && window.start == 0
        && (window.end as usize) >= centroids.len()
        && !keep_distance
        && !record_deferred
        && deferred_counts.is_none()
        && parts.null_count() == 0
        && let Some(loss_meta) = assigned.metadata().get(LOSS_METADATA_KEY).cloned()
    {
        let restored = if preserve_raw {
            let raw = assigned
                .column_by_name(WINDOW_RAW_VECTOR_COL)
                .ok_or_else(|| Error::internal("scored batch lost raw vector column"))?
                .clone();
            assigned
                .replace_column_by_name(column, raw)?
                .drop_column(WINDOW_RAW_VECTOR_COL)?
                .add_metadata(LOSS_METADATA_KEY.to_owned(), loss_meta)?
        } else {
            assigned
        };
        return Ok((restored, 0.0, Vec::new(), Vec::new()));
    }
    let ids = assigned
        .column_by_name(ROW_ID)
        .ok_or_else(|| Error::internal("scored batch missing _rowid"))?
        .as_primitive::<UInt64Type>();
    let norm_vectors = assigned
        .column_by_name(column)
        .ok_or_else(|| Error::internal(format!("scored batch missing {column}")))?
        .as_fixed_size_list();
    let loss_metric = if distance_type == DistanceType::Cosine {
        DistanceType::L2
    } else {
        distance_type
    };

    let mut keep_flags = Vec::with_capacity(assigned.num_rows());
    let mut kept_dists = if keep_distance {
        Vec::with_capacity(assigned.num_rows())
    } else {
        Vec::new()
    };
    let mut kept_loss = 0.0f64;
    let mut staying_loss = 0.0f64;
    let mut migrated = Vec::new();
    let mut deferred = Vec::new();

    for row in 0..assigned.num_rows() {
        let Some(part_id) = parts.is_valid(row).then(|| parts.value(row)) else {
            keep_flags.push(false);
            continue;
        };
        let row_id = ids.value(row);
        if let Some(q) = source_partition_by_row.and_then(|m| m.get(row_id)) {
            if exclude_ids.is_some_and(|seen| seen.contains(row_id)) {
                // Superseded by an incoming `new` row: drop stale copy from old
                // partition `q` without re-emitting or adding staying loss.
                migrated.push(row_id);
                keep_flags.push(false);
                continue;
            }
            let dist = compute_row_centroid_dist(
                loss_metric,
                norm_vectors,
                centroids,
                row,
                part_id as usize,
            )?;
            if part_id == q {
                staying_loss += dist as f64;
                keep_flags.push(false);
            } else {
                migrated.push(row_id);
                if window.contains(&part_id) {
                    kept_loss += dist as f64;
                    if keep_distance {
                        kept_dists.push(Some(dist));
                    }
                    keep_flags.push(true);
                } else {
                    if record_deferred {
                        deferred.push((part_id, row_id));
                    }
                    keep_flags.push(false);
                }
            }
        } else if window.contains(&part_id) {
            let dist = compute_row_centroid_dist(
                loss_metric,
                norm_vectors,
                centroids,
                row,
                part_id as usize,
            )?;
            kept_loss += dist as f64;
            if keep_distance {
                kept_dists.push(Some(dist));
            }
            keep_flags.push(true);
        } else {
            if record_deferred {
                deferred.push((part_id, row_id));
            }
            if let Some(counts) = deferred_counts
                && let Some(slot) = counts.get(part_id as usize)
            {
                slot.fetch_add(1, Ordering::Relaxed);
            }
            keep_flags.push(false);
        }
    }

    let keep = BooleanArray::from(keep_flags);
    if keep.true_count() == 0 {
        let mut empty = if preserve_raw {
            assigned.drop_column(WINDOW_RAW_VECTOR_COL)?.slice(0, 0)
        } else {
            assigned.slice(0, 0)
        };
        if keep_distance {
            empty = empty.try_with_column(
                CENTROID_DIST_FIELD.clone(),
                Arc::new(arrow_array::Float32Array::from(Vec::<Option<f32>>::new())),
            )?;
        }
        return Ok((
            empty.add_metadata(LOSS_METADATA_KEY.to_owned(), "0".to_string())?,
            staying_loss,
            migrated,
            deferred,
        ));
    }
    let filtered = if keep.true_count() == assigned.num_rows() {
        assigned
    } else {
        arrow::compute::filter_record_batch(&assigned, &keep)?
    };
    let mut restored = if preserve_raw {
        let raw = filtered
            .column_by_name(WINDOW_RAW_VECTOR_COL)
            .ok_or_else(|| Error::internal("scored batch lost raw vector column"))?
            .clone();
        filtered
            .replace_column_by_name(column, raw)?
            .drop_column(WINDOW_RAW_VECTOR_COL)?
    } else {
        filtered
    };
    if keep_distance {
        restored = restored.try_with_column(
            CENTROID_DIST_FIELD.clone(),
            Arc::new(arrow_array::Float32Array::from(kept_dists)),
        )?;
    }
    let restored = restored.add_metadata(LOSS_METADATA_KEY.to_owned(), kept_loss.to_string())?;
    Ok((restored, staying_loss, migrated, deferred))
}

/// Attach each row's known global `part_id` (from `row_to_part`) and exact
/// `LOSS_METADATA_KEY` to a raw batch fetched across `window_deferred`,
/// reusing `partition_scorer` (upstream `Flatten` -> `NormalizeTransformer` ->
/// `KeepFiniteVectors` -> no-op `PartitionTransformer` when `PART_ID_COLUMN` is
/// already attached) so float finiteness and integer child-null filtering match
/// upstream bit-for-bit.
fn attach_known_partition_and_loss(
    batch: &RecordBatch,
    column: &str,
    partition_scorer: &IvfTransformer,
    row_to_part: &DeltaSourceLookup,
    centroids: &FixedSizeListArray,
    distance_type: DistanceType,
    keep_distance: bool,
) -> Result<RecordBatch> {
    if batch.num_rows() == 0 {
        return Ok(batch.clone());
    }
    let flat = Flatten::new(column).transform(batch)?;
    if flat.num_rows() == 0 {
        return Ok(flat);
    }
    let ids = flat
        .column_by_name(ROW_ID)
        .ok_or_else(|| Error::internal("deferred batch missing _rowid"))?
        .as_primitive::<UInt64Type>();
    let mut part_ids = Vec::with_capacity(flat.num_rows());
    for row in 0..flat.num_rows() {
        let row_id = ids.value(row);
        let part_id = row_to_part.get(row_id).ok_or_else(|| {
            Error::internal(format!("deferred batch row {row_id} missing partition"))
        })?;
        part_ids.push(part_id);
    }
    let preserve_raw = distance_type == DistanceType::Cosine;
    let with_part = if preserve_raw {
        let raw_col = flat
            .column_by_name(column)
            .ok_or_else(|| Error::internal(format!("deferred batch missing {column}")))?
            .clone();
        flat.try_with_column(
            Field::new(WINDOW_RAW_VECTOR_COL, raw_col.data_type().clone(), true),
            raw_col,
        )?
        .try_with_column(PART_ID_FIELD.clone(), Arc::new(UInt32Array::from(part_ids)))?
    } else {
        flat.try_with_column(PART_ID_FIELD.clone(), Arc::new(UInt32Array::from(part_ids)))?
    };
    let finite = partition_scorer.transform(&with_part)?;
    if finite.num_rows() == 0 {
        return Ok(if preserve_raw {
            finite.drop_column(WINDOW_RAW_VECTOR_COL)?
        } else {
            finite
        });
    }
    let loss_metric = if distance_type == DistanceType::Cosine {
        DistanceType::L2
    } else {
        distance_type
    };
    let parts = finite
        .column_by_name(PART_ID_COLUMN)
        .ok_or_else(|| Error::internal("finite deferred batch missing PART_ID_COLUMN"))?
        .as_primitive::<datatypes::UInt32Type>();
    let vectors = finite
        .column_by_name(column)
        .ok_or_else(|| Error::internal(format!("finite batch missing {column}")))?
        .as_fixed_size_list();
    let mut dists = if keep_distance {
        Vec::with_capacity(finite.num_rows())
    } else {
        Vec::new()
    };
    let mut loss = 0.0f64;
    for row in 0..finite.num_rows() {
        let part_id = parts.value(row);
        let dist =
            compute_row_centroid_dist(loss_metric, vectors, centroids, row, part_id as usize)?;
        loss += dist as f64;
        if keep_distance {
            dists.push(Some(dist));
        }
    }
    let mut out = if preserve_raw {
        let raw = finite
            .column_by_name(WINDOW_RAW_VECTOR_COL)
            .ok_or_else(|| Error::internal("deferred batch lost raw vector column"))?
            .clone();
        finite
            .replace_column_by_name(column, raw)?
            .drop_column(WINDOW_RAW_VECTOR_COL)?
    } else {
        finite
    };
    if keep_distance {
        out = out.try_with_column(
            CENTROID_DIST_FIELD.clone(),
            Arc::new(arrow_array::Float32Array::from(dists)),
        )?;
    }
    Ok(out.add_metadata(LOSS_METADATA_KEY.to_owned(), loss.to_string())?)
}

/// Shift global `PART_ID_COLUMN` (`w_start..w_end`) to local `0..(w_end - w_start)`
/// strictly AFTER residual quantization so `ResidualTransform` always indexes
/// global centroids `0..K`.
fn shift_partition_ids_post_quantize(batch: RecordBatch, w_start: u32) -> Result<RecordBatch> {
    if w_start == 0 || batch.num_rows() == 0 {
        return Ok(batch);
    }
    let parts = batch
        .column_by_name(PART_ID_COLUMN)
        .ok_or_else(|| Error::internal("quantized batch missing PART_ID_COLUMN"))?
        .as_primitive::<datatypes::UInt32Type>();
    let shifted: UInt32Array = parts
        .iter()
        .map(|part| {
            part.map(|p| {
                p.checked_sub(w_start).ok_or_else(|| {
                    Error::internal(format!("partition id {p} precedes window start {w_start}"))
                })
            })
            .transpose()
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .collect();
    Ok(batch.replace_column_by_name(PART_ID_COLUMN, Arc::new(shifted))?)
}

/// Plan initial contiguous partition windows packed under `window_target_bytes`.
fn plan_partition_windows(
    est_part_bytes: &[u64],
    window_target_bytes: u64,
) -> VecDeque<Range<usize>> {
    let k = est_part_bytes.len();
    let mut windows = VecDeque::new();
    if k == 0 {
        return windows;
    }
    let target = window_target_bytes.max(1);
    let mut start = 0usize;
    while start < k {
        if est_part_bytes[start] > target {
            windows.push_back(start..start + 1);
            start += 1;
            continue;
        }
        let mut sum = est_part_bytes[start];
        let mut end = start + 1;
        while end < k && sum.saturating_add(est_part_bytes[end]) <= target {
            sum = sum.saturating_add(est_part_bytes[end]);
            end += 1;
        }
        windows.push_back(start..end);
        start = end;
    }
    windows
}

/// Quantize a raw stream using the shared `quantize_transformer`, shifting
/// `PART_ID_COLUMN` by `- w_start` strictly post-quantization when `w_start > 0`.
fn quantize_stream_for_window(
    data: BatchStream,
    quantize_transformer: Arc<IvfTransformer>,
    code_column: &'static str,
    w_start: u32,
    split_budget: Option<Arc<SplitShuffleBudget>>,
) -> BatchStream {
    let inline_transform = split_budget.is_some() || bounded_vector_scan_batch_bytes().is_some();
    let concurrency = if inline_transform {
        1
    } else {
        get_num_compute_intensive_cpus()
    };
    let trim_heap = is_constrained_heap_limit();
    let bytes_since_trim = Arc::new(AtomicUsize::new(0));
    if inline_transform {
        return data
            .map(move |batch| {
                let _split_budget = split_budget.as_ref();
                let batch = batch?;
                if batch.num_rows() == 0 {
                    return Ok(batch);
                }
                let batch_bytes = if trim_heap {
                    batch.get_array_memory_size()
                } else {
                    0
                };
                let quantized = match batch.schema().column_with_name(code_column) {
                    Some(_) => batch,
                    None => quantize_transformer.transform(&batch)?,
                };
                let shifted = shift_partition_ids_post_quantize(quantized, w_start)?;
                if trim_heap
                    && bytes_since_trim
                        .fetch_add(batch_bytes, Ordering::Relaxed)
                        .saturating_add(batch_bytes)
                        >= CONSTRAINED_HEAP_TRIM_INTERVAL_BYTES
                {
                    bytes_since_trim.store(0, Ordering::Relaxed);
                    lance_core::memory::trim_glibc_heap();
                }
                Ok(shifted)
            })
            .try_filter(|batch| futures::future::ready(batch.num_rows() > 0))
            .boxed();
    }
    data.map(move |batch| {
        let transformer = quantize_transformer.clone();
        let split_budget = split_budget.clone();
        let bytes_since_trim = Arc::clone(&bytes_since_trim);
        lance_core::utils::tokio::spawn(async move {
            let _split_budget = split_budget;
            let batch = batch?;
            if batch.num_rows() == 0 {
                return Ok(batch);
            }
            let batch_bytes = if trim_heap {
                batch.get_array_memory_size()
            } else {
                0
            };
            let quantized = match batch.schema().column_with_name(code_column) {
                Some(_) => batch,
                None => transformer.transform(&batch)?,
            };
            let shifted = shift_partition_ids_post_quantize(quantized, w_start)?;
            if trim_heap
                && bytes_since_trim
                    .fetch_add(batch_bytes, Ordering::Relaxed)
                    .saturating_add(batch_bytes)
                    >= CONSTRAINED_HEAP_TRIM_INTERVAL_BYTES
            {
                bytes_since_trim.store(0, Ordering::Relaxed);
                lance_core::memory::trim_glibc_heap();
            }
            Ok(shifted)
        })
    })
    .buffered(concurrency)
    .map(|res| res.map_err(|e| Error::internal(format!("window quantize task failed: {e}")))?)
    .try_filter(|batch| futures::future::ready(batch.num_rows() > 0))
    .boxed()
}

/// Wrapper around a build's shared `MemoryPool` that caps a single shuffler's
/// batch/flush working set under tight (`<= 2 GiB`) memory limits while
/// forwarding every reservation directly to the underlying pool.
#[derive(Debug)]
struct CappedShuffleMemoryPool {
    inner: Arc<dyn datafusion::execution::memory_pool::MemoryPool>,
    cap: usize,
}

impl std::fmt::Display for CappedShuffleMemoryPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "CappedShuffleMemoryPool(cap={}, inner={})",
            self.cap, self.inner
        )
    }
}

impl datafusion::execution::memory_pool::MemoryPool for CappedShuffleMemoryPool {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn register(&self, consumer: &datafusion::execution::memory_pool::MemoryConsumer) {
        self.inner.register(consumer);
    }

    fn unregister(&self, consumer: &datafusion::execution::memory_pool::MemoryConsumer) {
        self.inner.unregister(consumer);
    }

    fn grow(
        &self,
        reservation: &datafusion::execution::memory_pool::MemoryReservation,
        additional: usize,
    ) {
        self.inner.grow(reservation, additional);
    }

    fn shrink(
        &self,
        reservation: &datafusion::execution::memory_pool::MemoryReservation,
        shrink: usize,
    ) {
        self.inner.shrink(reservation, shrink);
    }

    fn try_grow(
        &self,
        reservation: &datafusion::execution::memory_pool::MemoryReservation,
        additional: usize,
    ) -> datafusion::error::Result<()> {
        let next = reservation.size().saturating_add(additional);
        if next > self.cap {
            return Err(datafusion::error::DataFusionError::ResourcesExhausted(
                format!(
                    "constrained shuffle stage '{}': requested_bytes={additional}, cap_bytes={}, used_bytes={}",
                    reservation.consumer().name(),
                    self.cap,
                    reservation.size()
                ),
            ));
        }
        self.inner.try_grow(reservation, additional)
    }

    fn reserved(&self) -> usize {
        self.inner.reserved()
    }

    fn memory_limit(&self) -> datafusion::execution::memory_pool::MemoryLimit {
        match self.inner.memory_limit() {
            datafusion::execution::memory_pool::MemoryLimit::Finite(limit) => {
                datafusion::execution::memory_pool::MemoryLimit::Finite(limit.min(self.cap))
            }
            datafusion::execution::memory_pool::MemoryLimit::Infinite
            | datafusion::execution::memory_pool::MemoryLimit::Unknown => {
                datafusion::execution::memory_pool::MemoryLimit::Finite(self.cap)
            }
        }
    }
}

/// Run `TwoFileShuffler` for multi-partition window `[w_start..w_end)` backed
/// directly by `op_scope.store()` (zero `TempDir` sidecars) and bounded by the
/// build's shared `MemoryPool`.
async fn shuffle_window_stream(
    quantized_stream: BatchStream,
    window_len: usize,
    format_version: ConcreteFileVersion,
    op_scope: Option<&OperationSpillScope>,
    fallback_spill_store: Option<Arc<dyn lance_io::spill::SpillStore>>,
    memory_pool: Arc<dyn datafusion::execution::memory_pool::MemoryPool>,
) -> Result<Arc<dyn ShuffleReader>> {
    let mut peekable = quantized_stream.peekable();
    let schema = match std::pin::Pin::new(&mut peekable).peek_mut().await {
        Some(Ok(batch)) => batch.schema(),
        Some(Err(err)) => return Err(std::mem::replace(err, Error::Stop)),
        None => return Ok(Arc::new(EmptyReader)),
    };
    let adapted = Box::new(RecordBatchStreamAdapter::new(schema, peekable));
    let shuffler = create_owned_ivf_shuffler(window_len, format_version, None)?;
    let spill_store = op_scope
        .map(|scope| scope.store().as_ref())
        .or(fallback_spill_store.as_deref());
    let effective_pool: Arc<dyn datafusion::execution::memory_pool::MemoryPool> =
        if let Some(batch_cap) = super::constrained_shuffle_batch_bytes() {
            // `pool_shuffle_batch_bytes` sets batch target = limit / 2, so a
            // `2 * batch_cap` pool cap gives `batch_cap` flush batches and caps
            // peak flush+sort memory without replacing the caller's pool.
            Arc::new(CappedShuffleMemoryPool {
                inner: memory_pool,
                cap: batch_cap.saturating_mul(2),
            })
        } else {
            memory_pool
        };
    let reader = shuffler
        .shuffle_with_spill_store_and_memory_pool(adapted, spill_store, Some(effective_pool))
        .await?;
    Ok(reader.into())
}

/// Scan live row IDs for each M2 delta-neighbor partition once.
async fn scan_delta_neighbor_row_ids(
    dataset: &Dataset,
    sources: &[ExistingIndex],
    delta_neighbors: &RoaringBitmap,
) -> Result<Vec<(usize, RoaringTreemap)>> {
    let partitions: Vec<usize> = delta_neighbors.iter().map(|p| p as usize).collect();
    let mut rows: Vec<(usize, RoaringTreemap)> = partitions
        .iter()
        .copied()
        .map(|p| (p, RoaringTreemap::new()))
        .collect();
    let concurrency = if bounded_vector_scan_batch_bytes().is_some()
        || sources
            .iter()
            .any(|s| !s.index.supports_row_id_only_partition_reader())
    {
        1
    } else {
        dataset.table_state.storage.io_parallelism().max(1)
    };
    ivf_update::for_each_partition_row_ids(sources, &partitions, concurrency, |idx, _, ids| {
        rows[idx].1 |= ids;
    })
    .await?;
    Ok(rows)
}

fn scoring_concurrency_and_inline(split_budget: Option<&Arc<SplitShuffleBudget>>) -> (usize, bool) {
    let inline = split_budget.is_some()
        || is_constrained_heap_limit()
        || bounded_vector_scan_batch_bytes().is_some();
    let concurrency = if inline {
        1
    } else {
        get_num_compute_intensive_cpus().min(8)
    };
    (concurrency, inline)
}

async fn run_cpu_with_split_budget<T, F>(
    inline: bool,
    split_budget: Option<Arc<SplitShuffleBudget>>,
    f: F,
) -> Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T> + Send + 'static,
{
    super::run_cpu_bounded(inline, move || {
        // Keep `split_budget` alive until after `f()` releases its owned batch,
        // scorer, and routing-map allocations (Rust drops locals in reverse).
        let _split_budget = split_budget;
        f()
    })
    .await
}

/// Fetch raw vectors for a set of `(partition_id, RoaringTreemap)` pairs in
/// one sorted, coalesced `take_vectors_stream` pass and attach each row's known
/// global `part_id` + exact loss.
#[allow(clippy::too_many_arguments)]
fn stream_deferred_rows_for_window(
    dataset: Arc<Dataset>,
    column: String,
    partition_scorer: Arc<IvfTransformer>,
    centroids: Arc<FixedSizeListArray>,
    distance_type: DistanceType,
    address_domain: bool,
    keep_distance: bool,
    window_deferred: Vec<(u32, RoaringTreemap)>,
    split_budget: Option<Arc<SplitShuffleBudget>>,
) -> Result<BatchStream> {
    if window_deferred.iter().all(|(_, ids)| ids.is_empty()) {
        return Ok(stream::empty().boxed());
    }
    let field = dataset
        .schema()
        .field(&column)
        .ok_or_else(|| Error::invalid_input(format!("column {column} not found")))?;
    let arrow_field = Field::from(field);
    let is_multivector = matches!(field.data_type(), DataType::List(_));
    let dimension = utils::get_vector_dim(dataset.schema(), &column)?;
    let constrained_bytes = bounded_vector_scan_batch_bytes();
    let batch_bytes = constrained_bytes.unwrap_or(RAW_VECTOR_FETCH_BYTES);
    let max_rows = if constrained_bytes.is_some() && !is_multivector {
        let row_bytes = dimension
            .saturating_mul(vector_field_element_width(&arrow_field))
            .saturating_add(size_of::<u64>());
        (batch_bytes / row_bytes.max(1)).clamp(1, 1024)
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

    let non_empty: Vec<(usize, RoaringTreemap)> = window_deferred
        .into_iter()
        .filter(|(_, ids)| !ids.is_empty())
        .map(|(p, ids)| (p as usize, ids))
        .collect();
    if non_empty.is_empty() {
        return Ok(stream::empty().boxed());
    }
    let groups = plan_delta_neighbor_groups(&non_empty, max_delta_source_map_entries());
    let non_empty = Arc::new(non_empty);
    let (scoring_concurrency, inline_scoring) =
        scoring_concurrency_and_inline(split_budget.as_ref());

    Ok(stream::iter(groups)
        .then(move |group| {
            let dataset = Arc::clone(&dataset);
            let column = column.clone();
            let partition_scorer = Arc::clone(&partition_scorer);
            let centroids = Arc::clone(&centroids);
            let non_empty = Arc::clone(&non_empty);
            let split_budget = split_budget.clone();
            async move {
                let (union_ids, row_to_part): (RoaringTreemap, Arc<DeltaSourceLookup>) =
                    if group.len() == 1 {
                        let (part_id, ids_map) = &non_empty[group.start];
                        (
                            ids_map.clone(),
                            Arc::new(DeltaSourceLookup::Single(*part_id as u32)),
                        )
                    } else {
                        let group_rows: usize = non_empty[group.clone()]
                            .iter()
                            .map(|(_, ids)| ids.len() as usize)
                            .sum();
                        let mut map = HashMap::with_capacity(group_rows);
                        let mut union_ids = RoaringTreemap::new();
                        for (part_id, ids_map) in &non_empty[group] {
                            let part_u32 = *part_id as u32;
                            for id in ids_map.iter() {
                                map.insert(id, part_u32);
                            }
                            union_ids |= ids_map;
                        }
                        (union_ids, Arc::new(DeltaSourceLookup::Map(map)))
                    };
                if union_ids.is_empty() {
                    return Ok::<BatchStream, Error>(stream::empty().boxed());
                }
                let raw = fetch_selected_vectors_stream(
                    &dataset,
                    &column,
                    &union_ids,
                    rows_per_fetch,
                    prefetch,
                    address_domain,
                )
                .await?;
                let bounded = bound_raw_input(raw.boxed(), &column, batch_bytes);
                let out = bounded
                    .map(move |batch_res| {
                        let column = column.clone();
                        let partition_scorer = Arc::clone(&partition_scorer);
                        let centroids = Arc::clone(&centroids);
                        let row_to_part = Arc::clone(&row_to_part);
                        let split_budget = split_budget.clone();
                        async move {
                            let batch = batch_res?;
                            run_cpu_with_split_budget(inline_scoring, split_budget, move || {
                                attach_known_partition_and_loss(
                                    &batch,
                                    &column,
                                    &partition_scorer,
                                    &row_to_part,
                                    &centroids,
                                    distance_type,
                                    keep_distance,
                                )
                            })
                            .await
                        }
                    })
                    .buffered(scoring_concurrency)
                    .try_filter(|b| futures::future::ready(b.num_rows() > 0))
                    .boxed();
                Ok(out)
            }
        })
        .try_flatten()
        .boxed())
}

// Loaded `OldPartitionGraph` batches hold ~192 B/old row when reusing graphs.
const HNSW_OLD_GRAPH_BYTES_PER_ROW: usize = 192;

/// Shared state for M2/M3 windowed build across `0..K`.
#[derive(Clone)]
struct WindowedBuildContext<S: IvfSubIndex, Q: Quantization> {
    dataset: Option<Arc<Dataset>>,
    column: String,
    distance_type: DistanceType,
    address_domain: bool,
    is_multivector: bool,
    format_version: ConcreteFileVersion,
    num_partitions: usize,
    centroids: Arc<FixedSizeListArray>,
    f32_l2: F32L2Kernel,
    partition_scorer: Arc<std::sync::OnceLock<Arc<IvfTransformer>>>,
    quantize_transformer: Arc<IvfTransformer>,
    code_column: &'static str,
    source: RawVectorSource,
    join_assignment: Option<Arc<ivf_update::JoinAssignment>>,
    split_reassign_ids: Arc<RoaringTreemap>,
    delta_neighbor_rows: Arc<Vec<(usize, RoaringTreemap)>>,
    delta_neighbor_all_ids: Arc<RoaringTreemap>,
    delta_neighbor_partitions: Arc<RoaringBitmap>,
    existing_sources: Arc<Vec<ExistingIndex>>,
    old_partition_ids: Arc<Vec<Option<usize>>>,
    preserve_rq_error_factors: bool,
    reuse_graphs: bool,
    build_partition: BuildPartitionFn,
    merge_guard: NonStreamedMergeGuard,
    per_row_merge_weight: usize,
    limits: FreshPartitionBuildLimits,
    compact_shared_outputs: bool,
    memory_pool: Arc<dyn datafusion::execution::memory_pool::MemoryPool>,
    broker: Arc<MemoryPoolBroker>,
    est_new_rows: Option<usize>,
    flat_stream_config: Option<streaming::FreshFlatStreamConfig<Q>>,
    op_scope: Option<OperationSpillScope>,
    split_budget: Option<Arc<SplitShuffleBudget>>,
    in_memory_shuffle_budget: usize,
    _sub_index: std::marker::PhantomData<S>,
}

/// Collected routing outputs from Window 0 (or zero-spill delta-neighbor pre-pass).
#[derive(Default)]
struct Window0RoutingState {
    migrated_ids: RoaringTreemap,
    staying_neighbor_loss: f64,
    /// Existing split + migrating delta-neighbor rows deferred to tail windows.
    deferred_by_part: Vec<RoaringTreemap>,
    deferred_valid: bool,
    /// Compact, memory-pool-accounted routing table for ALL tail `new` rows.
    /// When `Some`, every tail window fetches its exact `new` + existing rows
    /// via `stream_deferred_rows_for_window` without rescanning `self.source`
    /// or re-running `K`-centroid scoring.
    deferred_new_routing: Option<deferred_routing::DeferredNewRouting>,
    deferred_new_counts: Vec<usize>,
}

/// Build the per-window `(global_part_id, row_ids)` vector for `window`
/// (`w_start..w_end`), merging compact deferred `new` rows (when valid) with
/// any existing split/delta-neighbor bitmaps without cloning all `K`
/// partitions.
async fn build_window_deferred(
    existing_deferred: Option<&[RoaringTreemap]>,
    new_routing: Option<&deferred_routing::DeferredNewRouting>,
    window: Range<usize>,
) -> Result<Option<Vec<(u32, RoaringTreemap)>>> {
    if existing_deferred.is_none() && new_routing.is_none() {
        return Ok(None);
    }
    let mut maps = vec![RoaringTreemap::new(); window.len()];
    if let Some(routing) = new_routing {
        for (p, ids) in routing.extract_window(window.clone()).await? {
            let off = (p as usize).saturating_sub(window.start);
            if let Some(slot) = maps.get_mut(off) {
                *slot |= ids;
            }
        }
    }
    if let Some(existing) = existing_deferred {
        for (off, p) in window.clone().enumerate() {
            if let Some(ids) = existing.get(p)
                && !ids.is_empty()
            {
                maps[off] |= ids;
            }
        }
    }
    Ok(Some(
        maps.into_iter()
            .enumerate()
            .filter(|(_, m)| !m.is_empty())
            .map(|(off, m)| ((window.start + off) as u32, m))
            .collect(),
    ))
}

/// Wrap a quantized-new stream so `shuffled_counter` is published exactly once
/// when a pass reaches clean EOF (`None`). Aborted passes (for example a
/// mid-ingestion `DiskCapExceeded` followed by zero-spill stripe replay)
/// discard their partial pass count so the first complete replay publishes the
/// exact total.
fn count_stream_rows_on_eof(
    stream: BatchStream,
    shuffled_counter: Arc<AtomicUsize>,
    counted: Arc<std::sync::atomic::AtomicBool>,
) -> BatchStream {
    stream::try_unfold(
        (stream, 0usize, shuffled_counter, counted),
        |(mut inner, mut pass_rows, counter, counted)| async move {
            match inner.try_next().await? {
                Some(batch) => {
                    pass_rows = pass_rows.saturating_add(batch.num_rows());
                    Ok(Some((batch, (inner, pass_rows, counter, counted))))
                }
                None => {
                    if !counted.swap(true, Ordering::SeqCst) && pass_rows > 0 {
                        counter.fetch_add(pass_rows, Ordering::Relaxed);
                    }
                    Ok(None)
                }
            }
        },
    )
    .boxed()
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> WindowedBuildContext<S, Q> {
    fn can_defer_new_rows(&self) -> bool {
        !self.is_multivector
            && self.join_assignment.is_none()
            && self.source.is_dataset_or_empty()
            && self.dataset.is_some()
    }

    fn window_in_memory_budget(&self, est_window_bytes: u64) -> usize {
        let input_cap =
            in_memory_shuffle::in_memory_shuffle_input_cap_bytes(self.in_memory_shuffle_budget);
        if input_cap > 0 && est_window_bytes <= input_cap as u64 {
            self.in_memory_shuffle_budget
        } else {
            0
        }
    }

    fn partition_scorer(&self) -> Arc<IvfTransformer> {
        Arc::clone(self.partition_scorer.get_or_init(|| {
            Arc::new(IvfTransformer::new_partition_transformer_with_l2(
                self.centroids.as_ref().clone(),
                self.distance_type,
                &self.column,
                self.f32_l2,
            ))
        }))
    }

    /// Build a raw stream of rows targeting `window` (`w_start..w_end`) for a
    /// non-Window-0 window (or singleton Window 0 after pre-pass).
    async fn open_scored_raw_stream_for_window(
        &self,
        window: Range<usize>,
        window_deferred: Option<Vec<(u32, RoaringTreemap)>>,
        deferred_new_valid: bool,
    ) -> Result<BatchStream> {
        let win_u32 = (window.start as u32)..(window.end as u32);
        let centroids = Arc::clone(&self.centroids);
        let column = self.column.clone();
        let distance_type = self.distance_type;

        if let Some(assignment) = &self.join_assignment {
            let joined = if self.source.is_dataset_or_empty()
                && let Some(dataset) = &self.dataset
            {
                let open_src = Box::pin(self.source.open()).await?;
                Box::pin(assignment.assign_from_dataset(dataset, open_src)).await?
            } else {
                let open_src_a = Box::pin(self.source.open()).await?;
                let reassigned = select_vectors(
                    self.dataset.as_deref(),
                    &self.column,
                    open_src_a,
                    self.split_reassign_ids.as_ref().clone(),
                    None,
                    self.address_domain,
                )?;
                let open_src_b = Box::pin(self.source.open()).await?;
                Box::pin(assignment.assign(open_src_b, reassigned)).await?
            };
            let is_full = window.start == 0 && window.end == self.num_partitions;
            if is_full {
                return Ok(joined);
            }
            let (_, inline_filter) = scoring_concurrency_and_inline(self.split_budget.as_ref());
            let split_budget = self.split_budget.clone();
            return Ok(joined
                .and_then(move |batch| {
                    let column = column.clone();
                    let centroids = Arc::clone(&centroids);
                    let win_u32 = win_u32.clone();
                    let split_budget = split_budget.clone();
                    async move {
                        run_cpu_with_split_budget(inline_filter, split_budget, move || {
                            filter_preassigned_batch_to_window(
                                batch,
                                &column,
                                &centroids,
                                distance_type,
                                win_u32,
                            )
                        })
                        .await
                    }
                })
                .try_filter(|b| futures::future::ready(b.num_rows() > 0))
                .boxed());
        }

        let keep_distance = Q::quantization_type() == QuantizationType::Rabit;

        // Pass-0 compact routing fast path: ALL surviving rows (`new` + split +
        // migrating delta-neighbor) targeting `window` are already recorded in
        // `window_deferred` with their exact global `part_id`. Selectively
        // fetch only those rows and skip both full-source scans and full
        // `K`-centroid rescoring!
        if deferred_new_valid
            && let (Some(deferred_entries), Some(dataset)) = (&window_deferred, &self.dataset)
        {
            if deferred_entries.is_empty() {
                return Ok(stream::empty().boxed());
            }
            return stream_deferred_rows_for_window(
                Arc::clone(dataset),
                self.column.clone(),
                self.partition_scorer(),
                Arc::clone(&self.centroids),
                self.distance_type,
                self.address_domain,
                keep_distance,
                deferred_entries.clone(),
                self.split_budget.clone(),
            );
        }

        // Standard (Unchanged or Split) non-Window-0 replay when new-row
        // deferral is unavailable (multivector, non-dataset replay stream, or
        // bitmap cap overflow):
        // 1. Score `new` rows from `self.source` and filter to `window`.
        let new_raw = Box::pin(self.source.open()).await?;
        let raw_input = if !self.is_multivector && window_deferred.is_some() {
            // Existing split + migrating delta-neighbor rows landing in `window`
            // are fetched directly from `window_deferred` below!
            new_raw
        } else {
            // Multivector (or no deferred table): replay `select_vectors` with `reassign_ids`.
            select_vectors(
                self.dataset.as_deref(),
                &self.column,
                new_raw,
                self.split_reassign_ids.as_ref().clone(),
                self.split_budget.as_deref(),
                self.address_domain,
            )?
        };

        let scorer = self.partition_scorer();
        let win_u32_for_new = win_u32.clone();
        let trim_heap = is_constrained_heap_limit();
        let (scoring_concurrency, inline_scoring) =
            scoring_concurrency_and_inline(self.split_budget.as_ref());
        let split_budget_for_new = self.split_budget.clone();
        let bytes_since_trim = Arc::new(AtomicUsize::new(0));
        let scored_new = raw_input
            .map(move |batch_res| {
                let scorer = Arc::clone(&scorer);
                let centroids = Arc::clone(&centroids);
                let column = column.clone();
                let win_u32 = win_u32_for_new.clone();
                let bytes_since_trim = Arc::clone(&bytes_since_trim);
                let split_budget = split_budget_for_new.clone();
                async move {
                    let batch = batch_res?;
                    run_cpu_with_split_budget(inline_scoring, split_budget, move || {
                        let batch_mem = if trim_heap {
                            batch.get_array_memory_size()
                        } else {
                            0
                        };
                        let (kept, _, _, _) = score_and_filter_raw_batch(
                            &batch,
                            &column,
                            &scorer,
                            &centroids,
                            distance_type,
                            win_u32,
                            None,
                            None,
                            false,
                            keep_distance,
                            None,
                        )?;
                        if trim_heap
                            && bytes_since_trim
                                .fetch_add(batch_mem, Ordering::Relaxed)
                                .saturating_add(batch_mem)
                                >= CONSTRAINED_HEAP_TRIM_INTERVAL_BYTES
                        {
                            bytes_since_trim.store(0, Ordering::Relaxed);
                            lance_core::memory::trim_glibc_heap();
                        }
                        Ok::<_, Error>(kept)
                    })
                    .await
                }
            })
            .buffered(scoring_concurrency)
            .try_filter(|b| futures::future::ready(b.num_rows() > 0))
            .boxed();

        if let (Some(window_deferred), Some(dataset)) = (window_deferred, &self.dataset)
            && !window_deferred.is_empty()
        {
            let deferred_stream = stream_deferred_rows_for_window(
                Arc::clone(dataset),
                self.column.clone(),
                self.partition_scorer(),
                Arc::clone(&self.centroids),
                self.distance_type,
                self.address_domain,
                keep_distance,
                window_deferred,
                self.split_budget.clone(),
            )?;
            return Ok(scored_new.chain(deferred_stream).boxed());
        }
        Ok(scored_new)
    }

    /// Run a zero-spill scoring pass over `new` rows (when dataset-backed
    /// single-vector deferral applies), delta-neighbor partitions, and
    /// `!is_multivector` split rows when `M > 1` starts with a singleton Window 0,
    /// populating `migrated_ids`, `staying_neighbor_loss`, `deferred_by_part`,
    /// and compact `deferred_new_routing`.
    async fn score_routing_prepass(&self) -> Result<Window0RoutingState> {
        let mut migrated_ids = RoaringTreemap::new();
        let mut staying_neighbor_loss = 0.0f64;
        let mut deferred_by_part = vec![RoaringTreemap::new(); self.num_partitions];
        let mut seen_new_ids = RoaringTreemap::new();
        let defer_new = self.can_defer_new_rows();
        let mut deferred_new_routing = defer_new.then(|| {
            let ram_budget = deferred_routing::default_routing_ram_budget_bytes(&self.broker);
            deferred_routing::DeferredNewRouting::new(
                self.num_partitions,
                &self.broker,
                self.op_scope.clone(),
                ram_budget,
            )
        });
        let track_overlap =
            !self.delta_neighbor_all_ids.is_empty() || !self.split_reassign_ids.is_empty();
        let trim_heap = is_constrained_heap_limit();
        let (scoring_concurrency, inline_scoring) =
            scoring_concurrency_and_inline(self.split_budget.as_ref());

        // Single pass over `new` rows: collect overlap with split/delta-neighbor
        // IDs and, when eligible, score each new vector once into
        // `deferred_new_routing` so no window rescans or rescores `source`.
        if defer_new {
            let new_stream = self.source.open().await?;
            let mut scored_new = new_stream
                .map(|batch_res| {
                    let scorer = self.partition_scorer();
                    let centroids = Arc::clone(&self.centroids);
                    let column = self.column.clone();
                    let distance_type = self.distance_type;
                    let delta_all = Arc::clone(&self.delta_neighbor_all_ids);
                    let split_ids = Arc::clone(&self.split_reassign_ids);
                    let split_budget = self.split_budget.clone();
                    async move {
                        let batch = batch_res?;
                        let batch_mem = if trim_heap {
                            batch.get_array_memory_size()
                        } else {
                            0
                        };
                        run_cpu_with_split_budget(inline_scoring, split_budget, move || {
                            let mut overlap = Vec::new();
                            if track_overlap {
                                let ids = batch
                                    .column_by_name(ROW_ID)
                                    .ok_or_else(|| {
                                        Error::invalid_input("input stream is missing _rowid")
                                    })?
                                    .as_primitive::<UInt64Type>();
                                for &id in ids.values() {
                                    if delta_all.contains(id) || split_ids.contains(id) {
                                        overlap.push(id);
                                    }
                                }
                            }
                            let (_, _, _, def) = score_and_filter_raw_batch(
                                &batch,
                                &column,
                                &scorer,
                                &centroids,
                                distance_type,
                                0..0,
                                None,
                                None,
                                true,
                                false,
                                None,
                            )?;
                            Ok::<_, Error>((overlap, def, batch_mem))
                        })
                        .await
                    }
                })
                .buffered(scoring_concurrency);
            let mut processed_bytes = 0usize;
            while let Some((overlap, def, batch_mem)) = scored_new.try_next().await? {
                for id in overlap {
                    seen_new_ids.insert(id);
                }
                if let Some(routing) = deferred_new_routing.as_mut()
                    && routing.is_valid()
                {
                    routing.record_batch(&def).await?;
                }
                if trim_heap {
                    processed_bytes = processed_bytes.saturating_add(batch_mem);
                    if processed_bytes >= CONSTRAINED_HEAP_TRIM_INTERVAL_BYTES {
                        processed_bytes = 0;
                        lance_core::memory::trim_glibc_heap();
                    }
                }
            }
        } else if track_overlap {
            let mut new_stream = self.source.open().await?;
            while let Some(batch) = new_stream.try_next().await? {
                let ids = batch
                    .column_by_name(ROW_ID)
                    .ok_or_else(|| Error::invalid_input("input stream is missing _rowid"))?
                    .as_primitive::<UInt64Type>();
                for &id in ids.values() {
                    if self.delta_neighbor_all_ids.contains(id)
                        || self.split_reassign_ids.contains(id)
                    {
                        seen_new_ids.insert(id);
                    }
                }
            }
        }

        let Some(dataset) = &self.dataset else {
            return Ok(Window0RoutingState {
                migrated_ids,
                staying_neighbor_loss,
                deferred_by_part,
                deferred_valid: false,
                deferred_new_routing: None,
                ..Default::default()
            });
        };
        let field = dataset
            .schema()
            .field(&self.column)
            .ok_or_else(|| Error::invalid_input(format!("column {} not found", self.column)))?;
        let arrow_field = Field::from(field);
        let dimension = utils::get_vector_dim(dataset.schema(), &self.column)?;
        let constrained_bytes = bounded_vector_scan_batch_bytes();
        let trim_heap = is_constrained_heap_limit();
        let batch_bytes = constrained_bytes.unwrap_or(RAW_VECTOR_FETCH_BYTES);
        let max_rows = if constrained_bytes.is_some() && !self.is_multivector {
            let row_bytes = dimension
                .saturating_mul(vector_field_element_width(&arrow_field))
                .saturating_add(size_of::<u64>());
            (batch_bytes / row_bytes.max(1)).clamp(1, 1024)
        } else {
            u32::MAX as usize
        };
        let (rows_per_fetch, default_prefetch) =
            raw_vector_fetch_shape(self.is_multivector, dimension, &arrow_field, max_rows);
        let prefetch = if constrained_bytes.is_some() {
            1
        } else {
            default_prefetch
        };
        let (scoring_concurrency, inline_scoring) =
            scoring_concurrency_and_inline(self.split_budget.as_ref());

        // Score delta-neighbor partitions and `!is_multivector` split rows using
        // RAM-bounded `DeltaSourceLookup` passes (combining Group 0 with split rows
        // into ONE coalesced scan whenever Group 0 fits in `max_delta_source_map_entries()`,
        // and using zero-allocation `DeltaSourceLookup::Single(q)` for oversized partitions).
        let need_split = !self.is_multivector && !self.split_reassign_ids.is_empty();
        let max_entries = max_delta_source_map_entries();
        let passes = plan_existing_scan_passes(need_split, &self.delta_neighbor_rows, max_entries);

        for pass in passes {
            let (scan_ids, source_lookup, superseded) = resolve_existing_scan_pass(
                pass,
                &self.delta_neighbor_rows,
                self.split_reassign_ids.as_ref(),
                &seen_new_ids,
            );
            migrated_ids |= superseded;
            if scan_ids.is_empty() {
                continue;
            }
            let raw = Box::pin(fetch_selected_vectors_stream(
                dataset,
                &self.column,
                &scan_ids,
                rows_per_fetch,
                prefetch,
                self.address_domain,
            ))
            .await?;
            let bounded = bound_raw_input(raw.boxed(), &self.column, batch_bytes);
            let mut scored = bounded
                .map(|batch_res| {
                    let scorer = self.partition_scorer();
                    let centroids = Arc::clone(&self.centroids);
                    let column = self.column.clone();
                    let distance_type = self.distance_type;
                    let source_lookup = source_lookup.clone();
                    let split_budget = self.split_budget.clone();
                    async move {
                        let batch = batch_res?;
                        let batch_mem = if trim_heap {
                            batch.get_array_memory_size()
                        } else {
                            0
                        };
                        let res =
                            run_cpu_with_split_budget(inline_scoring, split_budget, move || {
                                score_and_filter_raw_batch(
                                    &batch,
                                    &column,
                                    &scorer,
                                    &centroids,
                                    distance_type,
                                    0..0,
                                    source_lookup.as_deref(),
                                    None,
                                    true,
                                    false,
                                    None,
                                )
                            })
                            .await?;
                        Ok::<_, Error>((res, batch_mem))
                    }
                })
                .buffered(scoring_concurrency);
            let mut processed_bytes = 0usize;
            while let Some(((_, stay, mig, def), batch_mem)) = scored.try_next().await? {
                staying_neighbor_loss += stay;
                migrated_ids.extend(mig);
                for (p, id) in def {
                    deferred_by_part[p as usize].insert(id);
                }
                if trim_heap {
                    processed_bytes = processed_bytes.saturating_add(batch_mem);
                    if processed_bytes >= CONSTRAINED_HEAP_TRIM_INTERVAL_BYTES {
                        processed_bytes = 0;
                        lance_core::memory::trim_glibc_heap();
                    }
                }
            }
        }
        maybe_trim_constrained_heap();

        let valid_new_routing = deferred_new_routing.filter(|r| r.is_valid());
        Ok(Window0RoutingState {
            migrated_ids,
            staying_neighbor_loss,
            deferred_by_part,
            deferred_valid: !self.is_multivector || valid_new_routing.is_some(),
            deferred_new_routing: valid_new_routing,
            ..Default::default()
        })
    }

    /// Execute multi-partition Window 0 (`0..w_end`, `w_end > 1`), returning
    /// `(reader, routing_state)` on success or `Error::DiskCapExceeded` so the
    /// caller can cleanly discard partial state and restart with a halved window.
    async fn run_window_0_multi(
        &self,
        w_end: usize,
        est_window_bytes: u64,
    ) -> Result<(Arc<dyn ShuffleReader>, Window0RoutingState)> {
        let is_single_full_window = w_end == self.num_partitions;
        let has_delta_neighbors = !self.delta_neighbor_rows.is_empty();
        let in_memory_budget = self.window_in_memory_budget(est_window_bytes);

        // Fast path: M = 1, no Join, no M2 delta neighbors -> identical 1-pass
        // transform + in-memory/TwoFileShuffler on `op_scope.store()` (0% overhead!).
        if is_single_full_window && self.join_assignment.is_none() && !has_delta_neighbors {
            let raw = select_vectors(
                self.dataset.as_deref(),
                &self.column,
                self.source.open().await?,
                self.split_reassign_ids.as_ref().clone(),
                self.split_budget.as_deref(),
                self.address_domain,
            )?;
            let quantized = quantize_stream_for_window(
                raw,
                Arc::clone(&self.quantize_transformer),
                self.code_column,
                0,
                self.split_budget.clone(),
            );
            let reader = in_memory_shuffle::shuffle_window_in_memory_or_spill(
                quantized,
                w_end,
                self.format_version,
                self.op_scope.as_ref(),
                self.dataset
                    .as_deref()
                    .map(|ds| ds.session().shared_spill_store()),
                Arc::clone(&self.memory_pool),
                in_memory_budget,
            )
            .await?;
            return Ok((
                reader,
                Window0RoutingState {
                    migrated_ids: RoaringTreemap::new(),
                    staying_neighbor_loss: 0.0,
                    deferred_by_part: Vec::new(),
                    deferred_valid: false,
                    deferred_new_routing: None,
                    ..Default::default()
                },
            ));
        }

        // JoinAssignment Window 0: stream ordered join (0 B SortExec for Dataset/Empty),
        // filter to [0..w_end), quantize, shuffle.
        if self.join_assignment.is_some() {
            let scored = self
                .open_scored_raw_stream_for_window(0..w_end, None, false)
                .await?;
            let quantized = quantize_stream_for_window(
                scored,
                Arc::clone(&self.quantize_transformer),
                self.code_column,
                0,
                self.split_budget.clone(),
            );
            let reader = in_memory_shuffle::shuffle_window_in_memory_or_spill(
                quantized,
                w_end,
                self.format_version,
                self.op_scope.as_ref(),
                self.dataset
                    .as_deref()
                    .map(|ds| ds.session().shared_spill_store()),
                Arc::clone(&self.memory_pool),
                in_memory_budget,
            )
            .await?;
            return Ok((
                reader,
                Window0RoutingState {
                    migrated_ids: RoaringTreemap::new(),
                    staying_neighbor_loss: 0.0,
                    deferred_by_part: Vec::new(),
                    deferred_valid: false,
                    deferred_new_routing: None,
                    ..Default::default()
                },
            ));
        }

        // General Window 0 (M > 1 and/or M2 delta neighbors):
        // Track `seen_new_ids`, `migrated_ids`, `staying_neighbor_loss`, and
        // `deferred_by_part` in local state so any `DiskCapExceeded` discards
        // everything cleanly on restart.
        let win_u32 = 0..(w_end as u32);
        let record_deferred = !is_single_full_window && !self.is_multivector;
        let defer_new = record_deferred && self.can_defer_new_rows();
        let seen_new_ids = Arc::new(Mutex::new(RoaringTreemap::new()));
        let migrated_ids = Arc::new(Mutex::new(RoaringTreemap::new()));
        let staying_loss = Arc::new(Mutex::new(0.0f64));
        let deferred_by_part = Arc::new(Mutex::new(if record_deferred {
            vec![RoaringTreemap::new(); self.num_partitions]
        } else {
            Vec::new()
        }));
        let deferred_new_routing = defer_new.then(|| {
            let ram_budget = deferred_routing::default_routing_ram_budget_bytes(&self.broker);
            Arc::new(tokio::sync::Mutex::new(
                deferred_routing::DeferredNewRouting::new(
                    self.num_partitions,
                    &self.broker,
                    self.op_scope.clone(),
                    ram_budget,
                ),
            ))
        });
        let deferred_new_valid_flag = Arc::new(std::sync::atomic::AtomicBool::new(
            deferred_new_routing.is_some(),
        ));
        let deferred_new_counts: Option<Arc<Vec<AtomicUsize>>> = record_deferred.then(|| {
            Arc::new(
                (0..self.num_partitions)
                    .map(|_| AtomicUsize::new(0))
                    .collect(),
            )
        });

        // 1. Stream `new` rows first, recording overlap with split/delta-neighbor IDs
        //    and retaining compact `(part_id, row_id)` routing for tail windows.
        //    All CPU work runs lock-free inside `run_cpu_with_split_budget`;
        //    routing updates execute sequentially in stream order after `.buffered()`.
        let new_stream = self.source.open().await?;
        let seen_for_new = Arc::clone(&seen_new_ids);
        let split_ids_for_new = Arc::clone(&self.split_reassign_ids);
        let delta_all_for_new = Arc::clone(&self.delta_neighbor_all_ids);
        let deferred_routing_for_new = deferred_new_routing.clone();
        let deferred_valid_for_cpu = Arc::clone(&deferred_new_valid_flag);
        let deferred_valid_for_agg = Arc::clone(&deferred_new_valid_flag);
        let deferred_counts_for_new = deferred_new_counts.clone();
        let scorer_for_new = self.partition_scorer();
        let centroids_for_new = Arc::clone(&self.centroids);
        let col_for_new = self.column.clone();
        let dist_for_new = self.distance_type;
        let win_for_new = win_u32.clone();
        let track_overlap = !self.split_reassign_ids.is_empty() || has_delta_neighbors;
        let trim_heap = is_constrained_heap_limit();
        let keep_distance = Q::quantization_type() == QuantizationType::Rabit;
        let (scoring_concurrency, inline_scoring) =
            scoring_concurrency_and_inline(self.split_budget.as_ref());
        let split_budget_for_new = self.split_budget.clone();
        let new_bytes_since_trim = Arc::new(AtomicUsize::new(0));

        let scored_new = new_stream
            .map(move |batch_res| {
                let split_ids = Arc::clone(&split_ids_for_new);
                let delta_all = Arc::clone(&delta_all_for_new);
                let deferred_valid_for_cpu = Arc::clone(&deferred_valid_for_cpu);
                let deferred_counts_for_new = deferred_counts_for_new.clone();
                let scorer = Arc::clone(&scorer_for_new);
                let centroids = Arc::clone(&centroids_for_new);
                let col = col_for_new.clone();
                let win = win_for_new.clone();
                let split_budget = split_budget_for_new.clone();
                async move {
                    let batch = batch_res?;
                    run_cpu_with_split_budget(inline_scoring, split_budget, move || {
                        let batch_mem = if trim_heap {
                            batch.get_array_memory_size()
                        } else {
                            0
                        };
                        let mut overlap = Vec::new();
                        if track_overlap {
                            let ids = batch
                                .column_by_name(ROW_ID)
                                .ok_or_else(|| Error::invalid_input("input missing _rowid"))?
                                .as_primitive::<UInt64Type>();
                            for &id in ids.values() {
                                if split_ids.contains(id) || delta_all.contains(id) {
                                    overlap.push(id);
                                }
                            }
                        }
                        let capture_new_deferred =
                            defer_new && deferred_valid_for_cpu.load(Ordering::Relaxed);
                        let (kept, _, _, def) = score_and_filter_raw_batch(
                            &batch,
                            &col,
                            &scorer,
                            &centroids,
                            dist_for_new,
                            win,
                            None,
                            None,
                            capture_new_deferred,
                            keep_distance,
                            deferred_counts_for_new.as_deref().map(Vec::as_slice),
                        )?;
                        Ok::<_, Error>((kept, overlap, def, batch_mem))
                    })
                    .await
                }
            })
            .buffered(scoring_concurrency)
            .then(move |item_res| {
                let seen_for_new = Arc::clone(&seen_for_new);
                let deferred_routing_for_new = deferred_routing_for_new.clone();
                let deferred_valid_for_agg = Arc::clone(&deferred_valid_for_agg);
                let new_bytes_since_trim = Arc::clone(&new_bytes_since_trim);
                async move {
                    let (kept, overlap, def, batch_mem) = item_res?;
                    if !overlap.is_empty() {
                        let mut seen = seen_for_new
                            .lock()
                            .map_err(|_| Error::internal("seen_new_ids lock poisoned"))?;
                        seen.extend(overlap);
                    }
                    if !def.is_empty()
                        && let Some(routing_arc) = deferred_routing_for_new.as_ref()
                    {
                        let mut routing = routing_arc.lock().await;
                        if routing.is_valid() {
                            routing.record_batch(&def).await?;
                            if !routing.is_valid() {
                                deferred_valid_for_agg.store(false, Ordering::Relaxed);
                            }
                        }
                    }
                    if trim_heap
                        && new_bytes_since_trim
                            .fetch_add(batch_mem, Ordering::Relaxed)
                            .saturating_add(batch_mem)
                            >= CONSTRAINED_HEAP_TRIM_INTERVAL_BYTES
                    {
                        new_bytes_since_trim.store(0, Ordering::Relaxed);
                        lance_core::memory::trim_glibc_heap();
                    }
                    Ok::<_, Error>(kept)
                }
            })
            .try_filter(|b| futures::future::ready(b.num_rows() > 0))
            .boxed();

        // 2. Stream existing `split_reassign_ids` AND M2 `delta_neighbor_rows`
        //    (minus `seen_new_ids`) using RAM-bounded `DeltaSourceLookup` passes
        //    (combining Group 0 with split rows in ONE coalesced scan whenever
        //    Group 0 fits in `max_delta_source_map_entries()`, and executing
        //    passes sequentially so at most ONE lookup map is live at once).
        let existing_stream: BatchStream = if (!self.split_reassign_ids.is_empty()
            || has_delta_neighbors)
            && let Some(dataset) = &self.dataset
        {
            let dataset = Arc::clone(dataset);
            let column = self.column.clone();
            let split_ids = Arc::clone(&self.split_reassign_ids);
            let delta_rows = Arc::clone(&self.delta_neighbor_rows);
            let seen = Arc::clone(&seen_new_ids);
            let migrated = Arc::clone(&migrated_ids);
            let stay_loss = Arc::clone(&staying_loss);
            let deferred = Arc::clone(&deferred_by_part);
            let scorer = self.partition_scorer();
            let centroids = Arc::clone(&self.centroids);
            let distance_type = self.distance_type;
            let address_domain = self.address_domain;
            let is_multivector = self.is_multivector;
            let split_budget_for_existing = self.split_budget.clone();
            let win = win_u32.clone();

            stream::once(async move {
                let seen_snapshot = Arc::new(
                    seen.lock()
                        .map_err(|_| Error::internal("seen_new_ids lock poisoned"))?
                        .clone(),
                );
                let field = dataset
                    .schema()
                    .field(&column)
                    .ok_or_else(|| Error::invalid_input(format!("column {column} not found")))?;
                let arrow_field = Field::from(field);
                let dim = utils::get_vector_dim(dataset.schema(), &column)?;
                let constrained_bytes = bounded_vector_scan_batch_bytes();
                let batch_bytes = constrained_bytes.unwrap_or(RAW_VECTOR_FETCH_BYTES);
                let max_rows = if constrained_bytes.is_some() && !is_multivector {
                    let row_bytes = dim
                        .saturating_mul(vector_field_element_width(&arrow_field))
                        .saturating_add(size_of::<u64>());
                    (batch_bytes / row_bytes.max(1)).clamp(1, 1024)
                } else {
                    u32::MAX as usize
                };
                let (rows_per_fetch, default_prefetch) =
                    raw_vector_fetch_shape(is_multivector, dim, &arrow_field, max_rows);
                let prefetch = if constrained_bytes.is_some() {
                    1
                } else {
                    default_prefetch
                };

                let passes = plan_existing_scan_passes(
                    !split_ids.is_empty(),
                    &delta_rows,
                    max_delta_source_map_entries(),
                );
                let per_pass = stream::iter(passes)
                    .then(move |pass| {
                        let dataset = Arc::clone(&dataset);
                        let column = column.clone();
                        let split_ids = Arc::clone(&split_ids);
                        let delta_rows = Arc::clone(&delta_rows);
                        let seen_snapshot = Arc::clone(&seen_snapshot);
                        let migrated = Arc::clone(&migrated);
                        let stay_loss = Arc::clone(&stay_loss);
                        let deferred = Arc::clone(&deferred);
                        let scorer = Arc::clone(&scorer);
                        let centroids = Arc::clone(&centroids);
                        let split_budget = split_budget_for_existing.clone();
                        let win = win.clone();
                        async move {
                            let (scan_ids, source_lookup, superseded) = resolve_existing_scan_pass(
                                pass,
                                &delta_rows,
                                split_ids.as_ref(),
                                seen_snapshot.as_ref(),
                            );
                            if !superseded.is_empty() {
                                *migrated.lock().map_err(|_| {
                                    Error::internal("migrated_ids lock poisoned")
                                })? |= superseded;
                            }
                            if scan_ids.is_empty() {
                                return Ok::<BatchStream, Error>(stream::empty().boxed());
                            }
                            let raw = Box::pin(fetch_selected_vectors_stream(
                                &dataset,
                                &column,
                                &scan_ids,
                                rows_per_fetch,
                                prefetch,
                                address_domain,
                            ))
                            .await?;
                            let bounded = bound_raw_input(raw.boxed(), &column, batch_bytes);
                            let existing_bytes_since_trim = Arc::new(AtomicUsize::new(0));
                            let scored = bounded
                                .map(move |batch_res| {
                                    let scorer = Arc::clone(&scorer);
                                    let centroids = Arc::clone(&centroids);
                                    let column = column.clone();
                                    let source_lookup = source_lookup.clone();
                                    let win = win.clone();
                                    let split_budget = split_budget.clone();
                                    async move {
                                        let batch = batch_res?;
                                        run_cpu_with_split_budget(
                                            inline_scoring,
                                            split_budget,
                                            move || {
                                                let batch_mem = if trim_heap {
                                                    batch.get_array_memory_size()
                                                } else {
                                                    0
                                                };
                                                let (kept, stay, mig, def) =
                                                    score_and_filter_raw_batch(
                                                        &batch,
                                                        &column,
                                                        &scorer,
                                                        &centroids,
                                                        distance_type,
                                                        win,
                                                        source_lookup.as_deref(),
                                                        None,
                                                        record_deferred,
                                                        keep_distance,
                                                        None,
                                                    )?;
                                                Ok::<_, Error>((kept, stay, mig, def, batch_mem))
                                            },
                                        )
                                        .await
                                    }
                                })
                                .buffered(scoring_concurrency)
                                .map(move |item_res| {
                                    let (kept, stay, mig, def, batch_mem) = item_res?;
                                    if stay != 0.0 {
                                        *stay_loss.lock().map_err(|_| {
                                            Error::internal("staying_loss lock poisoned")
                                        })? += stay;
                                    }
                                    if !mig.is_empty() {
                                        migrated
                                            .lock()
                                            .map_err(|_| {
                                                Error::internal("migrated_ids lock poisoned")
                                            })?
                                            .extend(mig);
                                    }
                                    if !def.is_empty() {
                                        let mut guard = deferred.lock().map_err(|_| {
                                            Error::internal("deferred lock poisoned")
                                        })?;
                                        for (p, id) in def {
                                            guard[p as usize].insert(id);
                                        }
                                    }
                                    if trim_heap
                                        && existing_bytes_since_trim
                                            .fetch_add(batch_mem, Ordering::Relaxed)
                                            .saturating_add(batch_mem)
                                            >= CONSTRAINED_HEAP_TRIM_INTERVAL_BYTES
                                    {
                                        existing_bytes_since_trim.store(0, Ordering::Relaxed);
                                        lance_core::memory::trim_glibc_heap();
                                    }
                                    Ok::<_, Error>(kept)
                                })
                                .try_filter(|b| futures::future::ready(b.num_rows() > 0))
                                .boxed();
                            Ok(scored)
                        }
                    })
                    .try_flatten()
                    .boxed();
                Ok::<BatchStream, Error>(per_pass)
            })
            .try_flatten()
            .boxed()
        } else {
            stream::empty().boxed()
        };

        let combined = scored_new.chain(existing_stream).boxed();
        let quantized = quantize_stream_for_window(
            combined,
            Arc::clone(&self.quantize_transformer),
            self.code_column,
            0,
            self.split_budget.clone(),
        );
        let reader = in_memory_shuffle::shuffle_window_in_memory_or_spill(
            quantized,
            w_end,
            self.format_version,
            self.op_scope.as_ref(),
            self.dataset
                .as_deref()
                .map(|ds| ds.session().shared_spill_store()),
            Arc::clone(&self.memory_pool),
            in_memory_budget,
        )
        .await?;

        let final_migrated = std::mem::take(
            &mut *migrated_ids
                .lock()
                .map_err(|_| Error::internal("migrated_ids lock poisoned"))?,
        );
        let final_staying_loss = *staying_loss
            .lock()
            .map_err(|_| Error::internal("staying_loss lock poisoned"))?;
        let final_deferred = std::mem::take(
            &mut *deferred_by_part
                .lock()
                .map_err(|_| Error::internal("deferred lock poisoned"))?,
        );
        let final_deferred_new_routing = match deferred_new_routing {
            Some(arc) => {
                let routing = match Arc::try_unwrap(arc) {
                    Ok(mutex) => mutex.into_inner(),
                    Err(arc) => {
                        // Stream is already drained; take inner routing without cloning.
                        let mut guard = arc.lock().await;
                        std::mem::replace(
                            &mut *guard,
                            deferred_routing::DeferredNewRouting::new(0, &self.broker, None, 0),
                        )
                    }
                };
                routing.is_valid().then_some(routing)
            }
            None => None,
        };

        let final_deferred_new_counts: Vec<usize> = deferred_new_counts
            .map(|counts| counts.iter().map(|c| c.load(Ordering::Relaxed)).collect())
            .unwrap_or_default();

        Ok((
            reader,
            Window0RoutingState {
                migrated_ids: final_migrated,
                staying_neighbor_loss: final_staying_loss,
                deferred_by_part: final_deferred,
                deferred_valid: record_deferred,
                deferred_new_routing: final_deferred_new_routing,
                deferred_new_counts: final_deferred_new_counts,
            },
        ))
    }

    /// Build a zero-shuffle singleton partition `[partition_id..partition_id+1)`:
    /// - `FlatIndex`: emits `PartitionBuildPayload::Streamed` (0 B shuffle disk,
    ///   bounded/zero-spill PQ transpose).
    /// - `HNSW`: consumes zero-shuffle stream into memory and builds/repairs
    ///   HNSW graph into `PartitionBuildPayload::Built` (NEVER `Streamed`!).
    async fn build_singleton_partition(
        self: &Arc<Self>,
        partition_id: usize,
        effective_reassign_ids: Arc<RoaringTreemap>,
        deferred_partition: Option<RoaringTreemap>,
        deferred_new_valid: bool,
        shuffled_counter: Arc<AtomicUsize>,
    ) -> Result<Budgeted<PartitionBuildResult>> {
        let ctx = Arc::clone(self);
        let old_partition = self.old_partition_ids[partition_id];
        let is_flat = S::name() == lance_index::vector::flat::index::FlatIndex::name();
        let deferred_partition = deferred_partition.map(Arc::new);

        if is_flat && let Some(stream_config) = self.flat_stream_config.clone() {
            let old_rows = existing_partition_rows(old_partition, &self.existing_sources);
            let estimated_rows: Option<usize> =
                if deferred_new_valid && let Some(deferred) = deferred_partition.as_deref() {
                    Some(old_rows.saturating_add(deferred.len() as usize))
                } else if self.num_partitions == 1 {
                    self.est_new_rows
                        .map(|new_rows| old_rows.saturating_add(new_rows))
                } else {
                    None
                };
            #[cfg(test)]
            if estimated_rows.is_none_or(|n| n > 0) {
                let _ = FORCE_STREAMED_FLAT_MERGE.try_with(|counter| {
                    counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                });
            }
            if let Some(total_rows) = estimated_rows.filter(|&n| n > 0) {
                let weight_bytes =
                    lance_index::vector::v3::shuffler::conservative_partition_admission_bytes(
                        total_rows,
                        self.per_row_merge_weight,
                    )?;
                if weight_bytes > self.limits.decoded_budget_bytes {
                    vector_memory_pool_spill_metrics()
                        .static_oversized_stream_routes
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            let counted = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let open_stream: streaming::PartitionBatchStreamFactory = Arc::new(move || {
                let ctx = Arc::clone(&ctx);
                let effective_reassign_ids = Arc::clone(&effective_reassign_ids);
                let deferred_partition = deferred_partition.clone();
                let shuffled_counter = Arc::clone(&shuffled_counter);
                let counted = Arc::clone(&counted);
                Box::pin(async move {
                    let existing = if let Some(old_p) = old_partition {
                        streaming::existing_sources_logical_stream::<S, Q>(
                            Arc::clone(&ctx.existing_sources),
                            old_p,
                            effective_reassign_ids,
                            None,
                            Some(Arc::clone(&ctx.broker)),
                        )
                        .await?
                    } else {
                        stream::empty().boxed()
                    };
                    let raw_new = if ctx.num_partitions == 1
                        && ctx.join_assignment.is_none()
                        && ctx.delta_neighbor_rows.is_empty()
                        && deferred_partition.is_none()
                    {
                        select_vectors(
                            ctx.dataset.as_deref(),
                            &ctx.column,
                            ctx.source.open().await?,
                            ctx.split_reassign_ids.as_ref().clone(),
                            ctx.split_budget.as_deref(),
                            ctx.address_domain,
                        )?
                    } else {
                        let window_deferred = deferred_partition.as_deref().map(|ids| {
                            if ids.is_empty() {
                                Vec::new()
                            } else {
                                vec![(partition_id as u32, ids.clone())]
                            }
                        });
                        ctx.open_scored_raw_stream_for_window(
                            partition_id..partition_id + 1,
                            window_deferred,
                            deferred_new_valid,
                        )
                        .await?
                    };
                    let quantized_new = count_stream_rows_on_eof(
                        quantize_stream_for_window(
                            raw_new,
                            Arc::clone(&ctx.quantize_transformer),
                            ctx.code_column,
                            0,
                            ctx.split_budget.clone(),
                        ),
                        shuffled_counter,
                        counted,
                    );
                    Ok(existing.chain(quantized_new).boxed())
                })
            });
            return Ok(Budgeted::untracked(PartitionBuildResult::streamed(
                partition_id,
                streaming::make_flat_stream_writer_from_factory(
                    open_stream,
                    estimated_rows,
                    stream_config,
                    Some(Arc::clone(&self.broker)),
                ),
            )));
        }

        // HNSW (or non-Flat) singleton: NEVER enter `PartitionBuildPayload::Streamed`!
        // Enforce both `#14602` decoded-peak guard (`NonStreamedMergeGuard`) and
        // shared `MemoryPoolBroker` admission (including graph weights and
        // output leases) identically to `build_merge_partition_stream`.
        let old_rows = existing_partition_rows(old_partition, &self.existing_sources);
        // Only reserve upfront for exact post-filter row counts (`old_rows` and
        // already-filtered `deferred_by_part`). Unfiltered fragment row counts
        // (`self.est_new_rows`) can overestimate by orders of magnitude when
        // nullable vector columns contain mostly NULLs; let `quantized_new`
        // grow `lease` incrementally for surviving rows while keeping
        // `est_old_graph_bytes` accounted throughout.
        let upfront_rows: usize = if let Some(deferred) = deferred_partition.as_deref() {
            old_rows.saturating_add(deferred.len() as usize)
        } else {
            old_rows
        };
        if !self.existing_sources.is_empty() {
            let _ = self.merge_guard.concurrency_for_rows(upfront_rows)?;
        }
        let reuse_partition_graph = should_reuse_partition_graph(
            self.reuse_graphs,
            old_partition,
            &self.delta_neighbor_partitions,
        );
        let est_old_graph_bytes = if reuse_partition_graph {
            old_rows.saturating_mul(HNSW_OLD_GRAPH_BYTES_PER_ROW)
        } else {
            0
        };
        let mut lease = if upfront_rows > 0 || est_old_graph_bytes > 0 {
            let upfront_weight = if upfront_rows > 0 {
                lance_index::vector::v3::shuffler::conservative_partition_admission_bytes(
                    upfront_rows,
                    self.per_row_merge_weight,
                )?
            } else {
                0
            }
            .saturating_add(est_old_graph_bytes);
            self.broker.try_acquire(upfront_weight)?
        } else {
            self.broker.empty_lease()
        };

        let mut batches = Vec::new();
        let mut actual_input_bytes = 0usize;
        if let Some(old_p) = old_partition {
            // `lease` already covers all `old_rows` upfront above; pass `None`
            // here so the existing-source read does not double-charge against
            // the same partition reservation.
            let mut existing = streaming::existing_sources_logical_stream::<S, Q>(
                Arc::clone(&self.existing_sources),
                old_p,
                Arc::clone(&effective_reassign_ids),
                None,
                None,
            )
            .await?;
            while let Some(batch) = existing.try_next().await? {
                if batch.num_rows() > 0 {
                    actual_input_bytes =
                        actual_input_bytes.saturating_add(batch.get_array_memory_size());
                    let required = actual_input_bytes.saturating_add(est_old_graph_bytes);
                    if required > lease.total_bytes() {
                        lease.try_grow(required - lease.total_bytes())?;
                    }
                    batches.push(batch);
                }
            }
        }
        let raw_new = if self.num_partitions == 1
            && self.join_assignment.is_none()
            && self.delta_neighbor_rows.is_empty()
            && deferred_partition.is_none()
        {
            select_vectors(
                self.dataset.as_deref(),
                &self.column,
                self.source.open().await?,
                self.split_reassign_ids.as_ref().clone(),
                self.split_budget.as_deref(),
                self.address_domain,
            )?
        } else {
            let window_deferred = deferred_partition.as_deref().map(|ids| {
                if ids.is_empty() {
                    Vec::new()
                } else {
                    vec![(partition_id as u32, ids.clone())]
                }
            });
            self.open_scored_raw_stream_for_window(
                partition_id..partition_id + 1,
                window_deferred,
                deferred_new_valid,
            )
            .await?
        };
        let mut quantized_new = quantize_stream_for_window(
            raw_new,
            Arc::clone(&self.quantize_transformer),
            self.code_column,
            0,
            self.split_budget.clone(),
        );
        let mut loss = 0.0f64;
        let mut streamed_new_rows = 0usize;
        while let Some(batch) = quantized_new.try_next().await? {
            shuffled_counter.fetch_add(batch.num_rows(), Ordering::Relaxed);
            loss += batch
                .metadata()
                .get(LOSS_METADATA_KEY)
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(0.0);
            let batch = batch.drop_column(PART_ID_COLUMN)?;
            if batch.num_rows() > 0 {
                streamed_new_rows = streamed_new_rows.saturating_add(batch.num_rows());
                if !self.existing_sources.is_empty() {
                    let _ = self
                        .merge_guard
                        .concurrency_for_rows(old_rows.saturating_add(streamed_new_rows))?;
                }
                actual_input_bytes =
                    actual_input_bytes.saturating_add(batch.get_array_memory_size());
                let required = actual_input_bytes.saturating_add(est_old_graph_bytes);
                if required > lease.total_bytes() {
                    lease.try_grow(required - lease.total_bytes())?;
                }
                batches.push(batch);
            }
        }
        if !self.preserve_rq_error_factors {
            for batch in &mut batches {
                if batch
                    .column_by_name(lance_index::vector::bq::transform::ERROR_FACTORS_COLUMN)
                    .is_some()
                {
                    *batch = batch
                        .drop_column(lance_index::vector::bq::transform::ERROR_FACTORS_COLUMN)?;
                }
            }
        }
        let graphs = if let Some(old_p) = old_partition.filter(|_| reuse_partition_graph) {
            load_partition_graphs::<S, Q>(old_p, &self.existing_sources, &effective_reassign_ids)
                .await?
        } else {
            Vec::new()
        };
        let actual_graph_bytes = prebuilt_graphs_memory_bytes(&graphs);
        let required_with_graphs = actual_input_bytes.saturating_add(actual_graph_bytes);
        if required_with_graphs > lease.total_bytes() {
            lease.try_grow(required_with_graphs - lease.total_bytes())?;
        }
        lease.reconcile(required_with_graphs);
        let input_guard = Some(Arc::new(memory_pool::WindowInputGuard::new(
            lease,
            batches.iter(),
        )));
        let (built, output_lease) = execute_built_partition_with_broker(
            self.build_partition.clone(),
            partition_id,
            batches,
            loss,
            graphs,
            input_guard,
            Arc::clone(&self.broker),
            self.compact_shared_outputs,
        )
        .await?;
        Ok(Budgeted {
            value: PartitionBuildResult::built(partition_id, built),
            permit: None,
            entry_permit: None,
            output_lease,
        })
    }
}

fn prebuilt_graphs_memory_bytes(graphs: &[OldPartitionGraph]) -> usize {
    graphs
        .iter()
        .map(|g| {
            g.graph.get_array_memory_size().saturating_add(
                g.row_ids
                    .capacity()
                    .saturating_mul(std::mem::size_of::<Option<u64>>()),
            )
        })
        .sum()
}

/// Execute `build_partition` on the CPU pool with shared memory-pool ownership
/// across both singleton and multi-partition merge paths: compacts shared
/// outputs (or attaches `input_guard`) and accounts extra owned output bytes
/// against `broker`.
#[allow(clippy::too_many_arguments)]
async fn execute_built_partition_with_broker(
    build_partition: BuildPartitionFn,
    partition_id: usize,
    batches: Vec<RecordBatch>,
    loss: f64,
    graphs: Vec<OldPartitionGraph>,
    input_guard: Option<Arc<memory_pool::WindowInputGuard>>,
    broker: Arc<MemoryPoolBroker>,
    compact_shared_outputs: bool,
) -> Result<(Option<BuiltPartition>, Option<MemoryPoolLease>)> {
    let inline_build = bounded_vector_scan_batch_bytes().is_some();
    super::run_cpu_bounded(inline_build, move || {
        let mut built = build_partition(partition_id, batches, loss, graphs)?;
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
    .await
}

/// Shared `merge_partitions` execution and summary builder for single-reader
/// paths (prepared/ordinary shuffle, precomputed artifact, empty input, and
/// M == 1 full-window shuffle).
#[allow(clippy::too_many_arguments)]
async fn finish_single_reader_merge<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
    ivf: &IvfModel,
    quantizer: &Q,
    reader: PreparedShuffle,
    existing_sources: Vec<ExistingIndex>,
    reassign_ids: RoaringTreemap,
    old_partition_ids: &[Option<usize>],
    op_scope: Option<&OperationSpillScope>,
    staying_loss: f64,
    skip_graph_reuse_partitions: &RoaringBitmap,
) -> Result<VectorIndexBuildSummary> {
    let num_partitions = ivf.num_partitions();
    let num_vectors_shuffled = (0..num_partitions).try_fold(0, |total, partition| {
        reader
            .reader
            .partition_size(partition)
            .map(|size| total + size)
    })?;
    let progress = &options.progress;
    progress
        .stage_start(
            "merge_partitions",
            Some(num_partitions as u64),
            "partitions",
        )
        .await?;
    let indices_merged = existing_sources.len();
    let files = Box::pin(write_partitions(
        options,
        ivf,
        quantizer,
        reader,
        existing_sources,
        reassign_ids,
        old_partition_ids,
        op_scope,
        staying_loss,
        skip_graph_reuse_partitions,
    ))
    .await?;
    progress.stage_complete("merge_partitions").await?;
    Ok(VectorIndexBuildSummary {
        indices_merged,
        files,
        num_vectors_shuffled,
    })
}

/// Owned-shuffler M2/M3 bounded windowed build.
#[allow(clippy::too_many_arguments)]
async fn build_ivf_index_windowed<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
    ivf: &IvfModel,
    quantizer: &Q,
    vectors: &mut VectorInput,
    update: &mut IvfUpdate,
    existing_sources: Vec<ExistingIndex>,
    op_scope: Option<OperationSpillScope>,
) -> Result<VectorIndexBuildSummary> {
    let progress = &options.progress;
    let num_partitions = ivf.num_partitions();
    let indices_merged = existing_sources.len();

    let split_budget = match &*update {
        IvfUpdate::Split {
            reassign_ids,
            delta_neighbors,
            ..
        } if !reassign_ids.is_empty()
            || !delta_neighbors.is_empty()
            || !matches!(
                vectors,
                VectorInput::Empty | VectorInput::Replayable(RawVectorSource::Empty)
            ) =>
        {
            SplitShuffleBudget::acquire().await?
        }
        _ => None,
    };

    // Prepare replayable source so adaptive windowing (`M > 1`) works cleanly.
    let source = if matches!(vectors, VectorInput::Dataset)
        && options
            .ivf_params
            .as_ref()
            .and_then(|p| p.precomputed_shuffle_buffers.as_ref())
            .is_some()
    {
        // Precomputed shuffle buffers are a one-shot external scan; record via stream.
        let precomputed = dataset_shuffle_input(options).boxed().await?;
        *vectors = VectorInput::Stream(precomputed);
        Box::pin(prepare_replayable(options, vectors, op_scope.as_ref())).await?
    } else {
        Box::pin(prepare_replayable(options, vectors, op_scope.as_ref())).await?
    };

    let rows_to_shuffle = num_rows_to_shuffle(options).await?;
    progress
        .stage_start("shuffle", rows_to_shuffle, "rows")
        .await?;

    let centroids =
        Arc::new(ivf.centroids.clone().ok_or_else(|| {
            Error::invalid_input("IVF centroids missing before windowed shuffle")
        })?);
    let f32_l2 = options.f32_l2();
    let partition_scorer = Arc::new(std::sync::OnceLock::new());
    let quantize_transformer = build_quantize_transformer(options, ivf, quantizer)?;

    let is_multivector = options
        .dataset
        .as_ref()
        .map(|ds| is_multivector_column(ds.schema(), &options.column))
        .transpose()?
        .unwrap_or(false);

    // Scan delta-neighbor partition row IDs once (compact RoaringTreemaps).
    let delta_neighbor_rows = if let (Some(delta), Some(dataset)) =
        (update.delta_neighbors(), options.dataset.as_ref())
    {
        Box::pin(scan_delta_neighbor_row_ids(
            dataset,
            &existing_sources,
            delta,
        ))
        .await?
    } else {
        Vec::new()
    };
    let mut delta_neighbor_all_ids = RoaringTreemap::new();
    for (_, ids) in &delta_neighbor_rows {
        delta_neighbor_all_ids |= ids;
    }

    // Estimate per-partition shuffled bytes to pack initial windows under
    // `min(op_scope.cap_bytes / 2, learned_store_cap / 2)`.
    let mut shuffle_fields = vec![
        ROW_ID_FIELD.as_ref().clone(),
        PART_ID_FIELD.as_ref().clone(),
        quantizer.field(),
    ];
    shuffle_fields.extend(quantizer.extra_fields());
    let shuffle_schema = arrow_schema::Schema::new(shuffle_fields);
    let encoded_row_bytes =
        ((estimate_schema_row_bytes(&shuffle_schema) as u64).saturating_mul(23) / 20).max(16);
    let est_new_rows_opt: Option<usize> = match &source {
        RawVectorSource::Empty => Some(0),
        RawVectorSource::Dataset {
            dataset, fragments, ..
        } => {
            if let Some(n) = rows_to_shuffle
                && options.fragment_filter.as_deref() == fragments.as_deref()
            {
                Some(n as usize)
            } else {
                Some(match fragments.as_deref() {
                    Some(ids) => dataset.count_rows_in_existing_fragments(ids).await?,
                    None => dataset.count_rows(None).await?,
                })
            }
        }
        RawVectorSource::Replay(_) => None,
    };
    let est_new_rows: u64 = est_new_rows_opt.unwrap_or(0) as u64;
    let split_reassign_ids = update.reassign_ids();
    let est_total_shuffled_rows = est_new_rows.saturating_add(split_reassign_ids.len());
    let avg_part_rows = est_total_shuffled_rows.div_ceil(num_partitions.max(1) as u64);
    let est_part_bytes = vec![avg_part_rows.saturating_mul(encoded_row_bytes); num_partitions];

    let pool = Arc::clone(&options.memory_pool);
    let params = options.sub_index_params.clone().ok_or_else(|| {
        Error::invalid_input("sub index params not set before building partition")
    })?;
    let is_flat = S::name() == lance_index::vector::flat::index::FlatIndex::name();
    let is_hnsw = S::name() == HNSW::name();
    let limits = memory_pool::fresh_partition_build_limits_for_pool(
        pool.as_ref(),
        effective_memory_limit_bytes(),
        is_hnsw,
        get_num_compute_intensive_cpus(),
    );
    let decoded_budget_bytes = limits.decoded_budget_bytes;
    let in_memory_shuffle_budget = in_memory_shuffle::in_memory_shuffle_budget_bytes(
        pool.as_ref(),
        effective_memory_limit_bytes(),
        decoded_budget_bytes,
    );
    let in_memory_single_cap =
        in_memory_shuffle::in_memory_shuffle_input_cap_bytes(in_memory_shuffle_budget) as u64;

    let op_cap = op_scope.as_ref().map_or(
        DEFAULT_OPERATION_SPILL_BUDGET_BYTES,
        OperationSpillScope::cap_bytes,
    );
    // Pure append/merge (`IvfUpdate::Unchanged`: no splits, joins, or unknown
    // M2 delta-neighbor migrations) knows its exact total shuffled row count
    // upfront and has zero cross-window skew risk when packed into `M == 1`.
    // Keep `op_cap / 2` whenever splits/joins/delta-neighbors or `M > 1` apply,
    // while allowing ample-RAM windows that fit inside `in_memory_single_cap`
    // to shuffle directly in memory with zero scratch disk I/O.
    let exact_row_bytes =
        ((estimate_schema_row_bytes(&shuffle_schema) as u64).saturating_mul(21) / 20).max(16);
    let can_fit_single_window = delta_neighbor_rows.is_empty()
        && split_reassign_ids.is_empty()
        && update.join_assignment().is_none()
        && est_total_shuffled_rows.saturating_mul(exact_row_bytes)
            <= op_cap.max(in_memory_single_cap);
    let mut window_target_bytes = if can_fit_single_window {
        op_cap.max(in_memory_single_cap).max(1)
    } else {
        (op_cap / 2).max(in_memory_single_cap).max(1)
    };
    let mut pending_windows = if can_fit_single_window && num_partitions > 0 {
        let mut windows = VecDeque::with_capacity(1);
        windows.push_back(0..num_partitions);
        windows
    } else {
        plan_partition_windows(&est_part_bytes, window_target_bytes)
    };
    let can_defer_new = !is_multivector
        && update.join_assignment().is_none()
        && source.is_dataset_or_empty()
        && options.dataset.is_some();

    let identity_field = segment_identity_field::<S, Q>(options.writes_row_addr_identity())?;
    let preserve_rq_error_factors = indices_preserve_rq_error_factors::<S, Q>(
        existing_sources.iter().map(|source| &source.index),
    );
    let storage_schema = resolve_storage_schema(
        options,
        &identity_field,
        quantizer,
        preserve_rq_error_factors,
    );
    let merge_guard = NonStreamedMergeGuard::new::<S, Q>(
        &params,
        &storage_schema,
        &existing_sources,
        non_streamed_merge_memory_limit_bytes(),
        get_num_compute_intensive_cpus(),
    );
    let build_partition = build_partition_fn::<S, Q>(
        options.distance_type,
        quantizer.clone(),
        params,
        options.column.clone(),
        options.frag_reuse_index.clone(),
        if is_hnsw { ivf.centroids.clone() } else { None },
    );
    let per_row_merge_weight = estimate_per_row_merge_weight_from_row_bytes(
        merge_guard.storage_row_bytes,
        Q::quantization_type(),
        is_hnsw,
    );
    let broker = MemoryPoolBroker::new(Arc::clone(&pool), "IvfPartitionBuild");
    let routing_ram_budget = deferred_routing::default_routing_ram_budget_bytes(&broker);
    if num_partitions == 1
        || can_fit_single_window
        || (can_defer_new
            && est_new_rows_opt.is_some_and(|n| {
                deferred_routing::estimated_rows_fit_routing_budget(
                    n,
                    num_partitions,
                    routing_ram_budget,
                    op_scope.as_ref(),
                )
            }))
    {
        // Single-pass builds and dataset-backed deferred-routing builds scan
        // `source` once; avoid recording a local replay spill file that tail
        // windows will never re-open and that would consume `op_scope` quota.
        source.disable_replay();
    }
    let compact_shared_outputs = memory_pool::should_compact_shared_outputs(
        broker.pool().as_ref(),
        lance_core::memory::cgroup_memory_limit_bytes(),
        decoded_budget_bytes,
    );
    let flat_stream_config =
        if is_flat && (existing_sources.is_empty() || merge_guard.all_v2_flat_sources) {
            Some(streaming::FreshFlatStreamConfig {
                identity_field,
                store: options.store.clone(),
                storage_path: options.index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME),
                format_version: options.format_version,
                transpose_codes: options.transpose_codes,
                column: options.column.clone(),
                quantizer: quantizer.clone(),
                storage_schema,
                frag_reuse_index: options.frag_reuse_index.clone(),
                memory_budget_bytes: decoded_budget_bytes,
                spill_scope: op_scope.clone(),
                spill_store: op_scope
                    .as_ref()
                    .map(|scope| scope.store().clone())
                    .or_else(|| {
                        options
                            .dataset
                            .as_ref()
                            .map(|dataset| dataset.session().shared_spill_store())
                    }),
            })
        } else {
            None
        };

    let reuse_graphs = is_hnsw
        && Q::quantization_type() != QuantizationType::Rabit
        && !options.optimize_options.as_ref().is_some_and(|o| o.retrain);

    let ctx = Arc::new(WindowedBuildContext::<S, Q> {
        dataset: options.dataset.clone().map(Arc::new),
        column: options.column.clone(),
        distance_type: options.distance_type,
        address_domain: options.address_domain,
        is_multivector,
        format_version: options.format_version,
        num_partitions,
        centroids,
        f32_l2,
        partition_scorer,
        quantize_transformer,
        code_column: quantizer.column(),
        source: source.clone(),
        join_assignment: update.join_assignment().cloned(),
        split_reassign_ids: Arc::new(split_reassign_ids),
        delta_neighbor_rows: Arc::new(delta_neighbor_rows),
        delta_neighbor_all_ids: Arc::new(delta_neighbor_all_ids),
        delta_neighbor_partitions: Arc::new(update.delta_neighbors().cloned().unwrap_or_default()),
        existing_sources: Arc::new(existing_sources),
        old_partition_ids: Arc::new(update.old_partition_ids(num_partitions)),
        preserve_rq_error_factors,
        reuse_graphs,
        build_partition,
        merge_guard,
        per_row_merge_weight,
        limits,
        compact_shared_outputs,
        memory_pool: pool,
        broker,
        est_new_rows: est_new_rows_opt,
        flat_stream_config,
        op_scope: op_scope.clone(),
        split_budget: split_budget.clone(),
        in_memory_shuffle_budget,
        _sub_index: std::marker::PhantomData,
    });

    // Enforce `#14602` decoded-peak guard on existing non-streamed sources
    // before spending shuffle/scan I/O on partitions that cannot safely merge
    // under the active execution-worker memory limit.
    ctx.merge_guard.validate_existing_sources(
        num_partitions,
        &ctx.old_partition_ids,
        &ctx.existing_sources,
    )?;

    // Execute Window 0 with adaptive DiskCapExceeded halving + full Window-0 restart.
    let mut first_window = pending_windows.pop_front().unwrap_or(0..0);
    let mut hit_disk_cap_in_window0 = false;
    let (window0_reader, routing_state): (Option<Arc<dyn ShuffleReader>>, Window0RoutingState) = loop {
        if first_window.len() <= 1 {
            // Singleton Window 0 (0 B shuffle disk): run zero-spill routing
            // pre-pass whenever delta neighbors, split rows, or multi-window
            // dataset-backed new-row deferral apply.
            let state = if !ctx.delta_neighbor_rows.is_empty()
                || (first_window.end < num_partitions
                    && ((!ctx.is_multivector && !ctx.split_reassign_ids.is_empty())
                        || ctx.can_defer_new_rows()))
            {
                Box::pin(ctx.score_routing_prepass()).await?
            } else {
                Window0RoutingState {
                    migrated_ids: RoaringTreemap::new(),
                    staying_neighbor_loss: 0.0,
                    deferred_by_part: Vec::new(),
                    deferred_valid: false,
                    deferred_new_routing: None,
                    ..Default::default()
                }
            };
            break (None, state);
        }
        let est_window0_bytes: u64 = est_part_bytes[0..first_window.end]
            .iter()
            .copied()
            .fold(0, u64::saturating_add);
        match Box::pin(ctx.run_window_0_multi(first_window.end, est_window0_bytes)).await {
            Ok((reader, state)) => break (Some(reader), state),
            Err(Error::DiskCapExceeded { cap_bytes, .. }) => {
                hit_disk_cap_in_window0 = true;
                if let Some(scope) = &ctx.op_scope {
                    scope.record_disk_cap(cap_bytes);
                }
                window_target_bytes = (window_target_bytes / 2).min((cap_bytes / 2).max(1)).max(1);
                let mid = (first_window.end / 2).max(1);
                log::info!(
                    "IVF shuffle Window 0 [0..{}) hit DiskCapExceeded (cap={cap_bytes}); \
                         halving to [0..{mid}) and restarting Window 0",
                    first_window.end
                );
                pending_windows.push_front(mid..first_window.end);
                first_window = 0..mid;
            }
            Err(err) => return Err(err),
        }
    };

    // Apply completed M2 migration results before `write_partitions`!
    update.set_migrated_ids(routing_state.migrated_ids);
    update.set_staying_neighbor_loss(routing_state.staying_neighbor_loss);
    let effective_reassign_ids = update.effective_reassign_ids();
    let staying_neighbor_loss = update.staying_neighbor_loss();

    // Fast path: M == 1 multi-partition window `[0..K)` succeeded!
    // Cache `VectorInput::Shuffled` + `migrated_ids` atomically BEFORE
    // `stage_complete("shuffle")` so callback-error retry reuses both under
    // the exact same `OperationSpillScope`!
    if first_window.start == 0
        && first_window.end == num_partitions
        && let Some(reader) = window0_reader
    {
        *vectors = VectorInput::Shuffled {
            source,
            reader: reader.clone(),
        };
        progress.stage_complete("shuffle").await?;
        drop(split_budget);
        let existing_sources = ctx.existing_sources.as_ref().clone();
        let old_partition_ids = ctx.old_partition_ids.as_ref().clone();
        let skip_graph_reuse_partitions = Arc::clone(&ctx.delta_neighbor_partitions);
        drop(ctx);
        return finish_single_reader_merge(
            options,
            ivf,
            quantizer,
            PreparedShuffle::ordinary(reader),
            existing_sources,
            effective_reassign_ids,
            &old_partition_ids,
            op_scope.as_ref(),
            staying_neighbor_loss,
            skip_graph_reuse_partitions.as_ref(),
        )
        .await;
    }

    // M > 1 or singleton K == 1: NEVER cache a partial reader in `VectorInput::Shuffled`.
    *vectors = VectorInput::Replayable(source);
    progress.stage_complete("shuffle").await?;

    progress
        .stage_start(
            "merge_partitions",
            Some(num_partitions as u64),
            "partitions",
        )
        .await?;

    // Stream windows 0..M sequentially into `merge_partitions` so each window's
    // `TwoFileShufflerReader` drops and releases its `DiskQuota` BEFORE the next
    // window starts shuffling!
    let shuffled_counter = Arc::new(AtomicUsize::new(0));
    let effective_reassign_ids = Arc::new(effective_reassign_ids);
    let deferred_new_routing = routing_state.deferred_new_routing;
    let deferred_new_valid = deferred_new_routing.is_some();
    let deferred_opt = routing_state
        .deferred_valid
        .then_some(routing_state.deferred_by_part);
    let merge_ctx = Arc::clone(&ctx);
    let merge_shuffled_counter = Arc::clone(&shuffled_counter);

    // Re-pack remaining windows using the learned `window_target_bytes` and
    // exact per-partition counts observed during Window 0 (when available), so
    // skewed split children pack tightly without DiskCapExceeded restarts and
    // zero-row cold partitions coalesce without extra source re-scans!
    let mut all_windows: VecDeque<Range<usize>> = VecDeque::new();
    let mut part_bytes: Vec<u64> = est_part_bytes;
    let routing_spilled_bytes = deferred_new_routing
        .as_ref()
        .map_or(0, deferred_routing::DeferredNewRouting::spilled_bytes);
    let learned_op_cap = ctx
        .op_scope
        .as_ref()
        .map_or(
            DEFAULT_OPERATION_SPILL_BUDGET_BYTES,
            OperationSpillScope::cap_bytes,
        )
        .saturating_sub(routing_spilled_bytes)
        .max(1);
    // Keep tail-window packing within 50% of the remaining operation spill
    // budget (after subtracting any spilled routing chunks) so peak temp disk
    // and tight-RAM merge working sets stay bounded near op_cap / 2 while still
    // letting ample-RAM windows that fit in `in_memory_single_cap` stay in RAM.
    if !hit_disk_cap_in_window0 {
        window_target_bytes = window_target_bytes
            .min((learned_op_cap / 2).max(in_memory_single_cap).max(1))
            .max(1);
    } else if routing_spilled_bytes > 0 {
        window_target_bytes = window_target_bytes.min((learned_op_cap / 2).max(1)).max(1);
    }

    let repack_from = if window0_reader.is_none()
        && first_window.start == 0
        && deferred_new_valid
        && num_partitions > 1
    {
        0
    } else {
        if first_window.end > first_window.start {
            all_windows.push_back(first_window.clone());
        }
        first_window.end
    };

    if repack_from < num_partitions {
        if let Some(routing) = deferred_new_routing.as_ref() {
            for (p, slot) in part_bytes
                .iter_mut()
                .enumerate()
                .skip(repack_from)
                .take(num_partitions - repack_from)
            {
                let new_rows = routing.partition_count(p);
                let existing_rows = deferred_opt
                    .as_ref()
                    .and_then(|d| d.get(p))
                    .map_or(0, RoaringTreemap::len);
                *slot = new_rows
                    .saturating_add(existing_rows)
                    .saturating_mul(encoded_row_bytes);
            }
        } else if routing_state.deferred_new_counts.len() == num_partitions {
            for (p, slot) in part_bytes
                .iter_mut()
                .enumerate()
                .skip(repack_from)
                .take(num_partitions - repack_from)
            {
                let new_rows = routing_state.deferred_new_counts[p] as u64;
                let existing_rows = deferred_opt
                    .as_ref()
                    .and_then(|d| d.get(p))
                    .map_or(0, RoaringTreemap::len);
                *slot = new_rows
                    .saturating_add(existing_rows)
                    .saturating_mul(encoded_row_bytes);
            }
        }
        let mut tail = plan_partition_windows(&part_bytes[repack_from..], window_target_bytes);
        for range in tail.drain(..) {
            all_windows.push_back((range.start + repack_from)..(range.end + repack_from));
        }
    }

    type PrecomputedWindow0 = (Range<usize>, Option<Arc<dyn ShuffleReader>>);

    struct WindowDriverState<S: IvfSubIndex, Q: Quantization> {
        ctx: Arc<WindowedBuildContext<S, Q>>,
        windows: VecDeque<Range<usize>>,
        part_bytes: Vec<u64>,
        window_target_bytes: u64,
        precomputed_window0: Option<PrecomputedWindow0>,
        effective_reassign_ids: Arc<RoaringTreemap>,
        deferred_by_part: Option<Vec<RoaringTreemap>>,
        deferred_new_routing: Option<deferred_routing::DeferredNewRouting>,
        shuffled_counter: Arc<AtomicUsize>,
        pending_staying_loss: f64,
    }

    let driver_state = WindowDriverState {
        ctx: merge_ctx,
        windows: all_windows,
        part_bytes,
        window_target_bytes,
        precomputed_window0: (repack_from > 0).then_some((first_window, window0_reader)),
        effective_reassign_ids,
        deferred_by_part: deferred_opt,
        deferred_new_routing,
        shuffled_counter: merge_shuffled_counter,
        pending_staying_loss: staying_neighbor_loss,
    };

    let build_stream: BuildStream = stream::try_unfold(driver_state, |mut st| async move {
        maybe_trim_constrained_heap();
        let Some(mut window) = st.windows.pop_front() else {
            return Ok(None);
        };
        let extra_staying_loss = std::mem::take(&mut st.pending_staying_loss);

        // Obtain the window's ShuffleReader (or None for zero-shuffle singleton).
        let (window, reader_opt): (Range<usize>, Option<Arc<dyn ShuffleReader>>) = if let Some((
            pre_range,
            pre_reader,
        )) =
            st.precomputed_window0.take()
            && pre_range == window
        {
            (pre_range, pre_reader)
        } else {
            loop {
                if window.len() <= 1 {
                    break (window, None);
                }
                let deferred_new_valid = st.deferred_new_routing.is_some();
                let window_deferred = build_window_deferred(
                    st.deferred_by_part.as_deref(),
                    st.deferred_new_routing.as_ref(),
                    window.clone(),
                )
                .await?;
                let scored = Box::pin(st.ctx.open_scored_raw_stream_for_window(
                    window.clone(),
                    window_deferred,
                    deferred_new_valid,
                ))
                .await?;
                let quantized = quantize_stream_for_window(
                    scored,
                    Arc::clone(&st.ctx.quantize_transformer),
                    st.ctx.code_column,
                    window.start as u32,
                    st.ctx.split_budget.clone(),
                );
                let est_window_bytes: u64 = st.part_bytes[window.clone()]
                    .iter()
                    .copied()
                    .fold(0, u64::saturating_add);
                match Box::pin(in_memory_shuffle::shuffle_window_in_memory_or_spill(
                    quantized,
                    window.len(),
                    st.ctx.format_version,
                    st.ctx.op_scope.as_ref(),
                    st.ctx
                        .dataset
                        .as_deref()
                        .map(|ds| ds.session().shared_spill_store()),
                    Arc::clone(&st.ctx.memory_pool),
                    st.ctx.window_in_memory_budget(est_window_bytes),
                ))
                .await
                {
                    Ok(reader) => {
                        // Release completed window routing bitmaps immediately.
                        if let Some(deferred) = st.deferred_by_part.as_mut() {
                            for p in window.clone() {
                                if let Some(slot) = deferred.get_mut(p) {
                                    slot.clear();
                                }
                            }
                        }
                        break (window, Some(reader));
                    }
                    Err(Error::DiskCapExceeded { cap_bytes, .. }) => {
                        if let Some(scope) = &st.ctx.op_scope {
                            scope.record_disk_cap(cap_bytes);
                        }
                        st.window_target_bytes = (st.window_target_bytes / 2)
                            .min((cap_bytes / 2).max(1))
                            .max(1);
                        // Re-pack the failing window plus all contiguous remaining
                        // windows against the tighter `window_target_bytes` so
                        // subsequent windows do not repeat avoidable DiskCapExceeded
                        // retries, while guaranteeing strict progress on `window`.
                        let mut tail_end = window.end;
                        while let Some(next) = st.windows.front() {
                            if next.start == tail_end {
                                tail_end = next.end;
                                st.windows.pop_front();
                            } else {
                                break;
                            }
                        }
                        let mut repacked = plan_partition_windows(
                            &st.part_bytes[window.start..tail_end],
                            st.window_target_bytes,
                        );
                        let next_first = repacked
                            .pop_front()
                            .map(|r| (r.start + window.start)..(r.end + window.start));
                        let (next_window, rest): (Range<usize>, Vec<Range<usize>>) =
                            match next_first {
                                Some(first) if first.end < window.end => {
                                    let tail = repacked
                                        .into_iter()
                                        .map(|r| (r.start + window.start)..(r.end + window.start))
                                        .collect();
                                    (first, tail)
                                }
                                _ => {
                                    let mid = window.start + (window.len() / 2).max(1);
                                    let tail = if mid < tail_end {
                                        plan_partition_windows(
                                            &st.part_bytes[mid..tail_end],
                                            st.window_target_bytes,
                                        )
                                        .into_iter()
                                        .map(|r| (r.start + mid)..(r.end + mid))
                                        .collect()
                                    } else {
                                        Vec::new()
                                    };
                                    (window.start..mid, tail)
                                }
                            };
                        log::info!(
                            "IVF shuffle window [{}..{}) hit DiskCapExceeded (cap={cap_bytes}); \
                                 re-packing to [{}..{}) (+{} tail windows, target={} B)",
                            window.start,
                            window.end,
                            next_window.start,
                            next_window.end,
                            rest.len(),
                            st.window_target_bytes,
                        );
                        for range in rest.into_iter().rev() {
                            st.windows.push_front(range);
                        }
                        window = next_window;
                    }
                    Err(err) => return Err(err),
                }
            }
        };

        if let Some(reader) = reader_opt {
            // Multi-partition window [window.start..window.end): yield all partitions
            // in this window, then drop `reader` before the next window begins!
            let window_loss = reader.total_loss().unwrap_or(0.0);
            for local_p in 0..window.len() {
                st.shuffled_counter
                    .fetch_add(reader.partition_size(local_p)?, Ordering::Relaxed);
            }
            let non_streamed_concurrency_cap = st.ctx.merge_guard.concurrency_for_window(
                window.clone(),
                &st.ctx.old_partition_ids,
                &st.ctx.existing_sources,
                reader.as_ref(),
            )?;
            let part_stream = build_merge_partition_stream::<S, Q>(
                window,
                Arc::clone(&st.ctx.existing_sources),
                Arc::clone(&st.ctx.old_partition_ids),
                reader,
                Arc::clone(&st.effective_reassign_ids),
                st.ctx.reuse_graphs,
                Arc::clone(&st.ctx.delta_neighbor_partitions),
                st.ctx.preserve_rq_error_factors,
                non_streamed_concurrency_cap,
                st.ctx.build_partition.clone(),
                st.ctx.per_row_merge_weight,
                st.ctx.limits,
                st.ctx.compact_shared_outputs,
                Arc::clone(&st.ctx.broker),
                st.ctx.flat_stream_config.clone(),
                window_loss + extra_staying_loss,
            )?;
            Ok(Some((part_stream, st)))
        } else {
            // Singleton zero-shuffle window `[p..p+1)`!
            let p = window.start;
            let ctx = Arc::clone(&st.ctx);
            let reassign = Arc::clone(&st.effective_reassign_ids);
            let deferred_new_valid = st.deferred_new_routing.is_some();
            let mut deferred_partition = st
                .deferred_by_part
                .as_mut()
                .and_then(|v| v.get_mut(p))
                .map(std::mem::take);
            if let Some(routing) = st.deferred_new_routing.as_ref() {
                let new_entries = routing.extract_window(p..p + 1).await?;
                let mut combined = deferred_partition.take().unwrap_or_default();
                for (_, ids) in new_entries {
                    combined |= ids;
                }
                deferred_partition = Some(combined);
            }
            let counter = Arc::clone(&st.shuffled_counter);
            let part_stream: BuildStream = stream::once(async move {
                let mut res = Box::pin(ctx.build_singleton_partition(
                    p,
                    reassign,
                    deferred_partition,
                    deferred_new_valid,
                    counter,
                ))
                .await?;
                if extra_staying_loss != 0.0 {
                    res.value = res.value.with_extra_loss(extra_staying_loss);
                }
                Ok::<_, Error>(res)
            })
            .boxed();
            Ok(Some((part_stream, st)))
        }
    })
    .try_flatten()
    .boxed();

    let files = Box::pin(write_partition_stream(
        options,
        ivf,
        quantizer,
        Some(0.0),
        preserve_rq_error_factors,
        build_stream,
    ))
    .await?;
    drop(split_budget);
    progress.stage_complete("merge_partitions").await?;
    Ok(VectorIndexBuildSummary {
        indices_merged,
        files,
        num_vectors_shuffled: shuffled_counter.load(Ordering::Relaxed),
    })
}

/// Decide whether an output partition should reuse its pre-existing HNSW graph.
///
/// Delta-neighbor partitions of an IVF split (`IvfUpdate::Split::delta_neighbors`)
/// skip old-graph reuse and rebuild cleanly from their merged rows, preserving
/// baseline `origin/main` HNSW graph quality (where every delta-neighbor row was
/// excluded from `old_graph_row_ids` via `reassign_ids`) while keeping staying
/// neighbor rows out of temp-disk shuffle and avoiding wasted old-graph S3/RAM reads.
pub(super) fn should_reuse_partition_graph(
    reuse_graphs: bool,
    old_partition: Option<usize>,
    skip_graph_reuse_partitions: &RoaringBitmap,
) -> bool {
    reuse_graphs
        && old_partition.is_some_and(|old_p| {
            u32::try_from(old_p)
                .map(|p| !skip_graph_reuse_partitions.contains(p))
                .unwrap_or(true)
        })
}

/// Shared broker-admitted merge partition stream used by both
/// `build_ivf_index_windowed` (per multi-partition window `[w_start..w_end)`)
/// and `write_partitions` (`0..K`).
///
/// Enforces `#14604` `BoundedPartitionStream::try_new_with_memory_pool`
/// admission (including HNSW graph weights, `WindowInputGuard`, and
/// `output_lease`) and routes oversized or pool-contended `FlatIndex`
/// partitions through `make_merge_flat_stream_writer`.
#[allow(clippy::too_many_arguments)]
fn build_merge_partition_stream<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    window: Range<usize>,
    sources: Arc<Vec<ExistingIndex>>,
    old_partition_ids: Arc<Vec<Option<usize>>>,
    reader_for_merge: Arc<dyn ShuffleReader>,
    reassign_ids: Arc<RoaringTreemap>,
    reuse_graphs: bool,
    skip_graph_reuse_partitions: Arc<RoaringBitmap>,
    preserve_rq_error_factors: bool,
    non_streamed_concurrency_cap: Option<usize>,
    build_partition: BuildPartitionFn,
    per_row_merge_weight: usize,
    limits: FreshPartitionBuildLimits,
    compact_shared_outputs: bool,
    broker: Arc<MemoryPoolBroker>,
    flat_stream_config: Option<streaming::FreshFlatStreamConfig<Q>>,
    window_extra_loss: f64,
) -> Result<BuildStream> {
    let w_start = window.start;
    let merge_concurrency = match non_streamed_concurrency_cap {
        Some(cap) => limits.partition_concurrency.max(1).min(cap.max(1)),
        None => limits.partition_concurrency.max(1),
    };
    let merge_max_entries = limits.max_entries.max(1);
    let trim_heap = is_constrained_heap_limit();
    let built_bytes_since_trim = Arc::new(AtomicUsize::new(0));
    let broker_for_jobs = Arc::clone(&broker);
    let jobs = stream::iter(window.map(move |partition| {
        let local_p = partition - w_start;
        let extra_loss = if partition == w_start {
            window_extra_loss
        } else {
            0.0
        };
        let sources = Arc::clone(&sources);
        let old_partition = old_partition_ids[partition];
        let reader = Arc::clone(&reader_for_merge);
        let reassign_ids = Arc::clone(&reassign_ids);
        let build_partition = Arc::clone(&build_partition);
        let broker = Arc::clone(&broker_for_jobs);
        let flat_stream_config = flat_stream_config.clone();
        let built_bytes_since_trim = Arc::clone(&built_bytes_since_trim);

        let old_rows: usize = match old_partition {
            Some(old_p) => sources
                .iter()
                .filter(|s| old_p < s.index.ivf_model().num_partitions())
                .map(|s| s.index.partition_size(old_p))
                .sum(),
            None => 0,
        };
        let new_rows = reader.partition_size(local_p).unwrap_or(0);
        let total_rows = old_rows.saturating_add(new_rows);
        let base_weight = if total_rows == 0 {
            0
        } else {
            lance_index::vector::v3::shuffler::conservative_partition_admission_bytes(
                total_rows,
                per_row_merge_weight,
            )?
        };
        let reuse_partition_graph = should_reuse_partition_graph(
            reuse_graphs,
            old_partition,
            &skip_graph_reuse_partitions,
        );
        let old_graph_bytes = if reuse_partition_graph {
            old_rows.saturating_mul(HNSW_OLD_GRAPH_BYTES_PER_ROW)
        } else {
            0
        };
        let weight_bytes = base_weight.saturating_add(old_graph_bytes);

        #[cfg(test)]
        let forced_stream = FORCE_STREAMED_FLAT_MERGE
            .try_with(|_| total_rows > 0)
            .unwrap_or(false);
        #[cfg(not(test))]
        let forced_stream = false;

        // Oversized Flat merge partition: bypass in-memory materialization
        // and route directly into exclusive streaming merge.
        if (forced_stream || weight_bytes > limits.decoded_budget_bytes)
            && let Some(stream_config) = flat_stream_config.clone()
        {
            #[cfg(test)]
            if forced_stream {
                let _ = FORCE_STREAMED_FLAT_MERGE.try_with(|counter| {
                    counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                });
            }
            vector_memory_pool_spill_metrics()
                .static_oversized_stream_routes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(WeightedJob::exclusive_streaming(Box::new(
                move |admission| {
                    Box::pin(async move {
                        let writer_fn = streaming::make_merge_flat_stream_writer::<S, Q>(
                            local_p,
                            old_partition,
                            sources,
                            reassign_ids,
                            reader,
                            stream_config,
                            broker,
                        );
                        let mut result = PartitionBuildResult::streamed(partition, writer_fn);
                        if extra_loss != 0.0 {
                            result = result.with_extra_loss(extra_loss);
                        }
                        Ok::<_, Error>(((result, None), admission))
                    })
                },
            )));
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
                if !reassign_start.is_empty() {
                    for batch in &mut batches {
                        let ids = batch
                            .column_by_name(ROW_ID)
                            .ok_or_else(|| {
                                Error::invalid_input("old partition is missing _rowid")
                            })?
                            .as_primitive::<UInt64Type>();
                        let has_nulls = ids.null_count() > 0;
                        let keep = BooleanArray::from_iter((0..ids.len()).map(|i| {
                            if has_nulls && ids.is_null(i) {
                                Some(false)
                            } else {
                                Some(!reassign_start.contains(ids.value(i)))
                            }
                        }));
                        *batch = arrow::compute::filter_record_batch(batch, &keep)?;
                    }
                }
                let mut loss = 0.0;
                if reader_start.partition_size(local_p)? > 0 {
                    let read_budget = BoundedReadBudget::PreReserved {
                        budget_bytes: admission.reserved_bytes(),
                    };
                    let mut partition_data = reader_start
                        .read_partition_bounded(local_p, read_budget)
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
                if !preserve_rq_error_factors {
                    for batch in &mut batches {
                        if batch
                            .column_by_name(
                                lance_index::vector::bq::transform::ERROR_FACTORS_COLUMN,
                            )
                            .is_some()
                        {
                            *batch = batch.drop_column(
                                lance_index::vector::bq::transform::ERROR_FACTORS_COLUMN,
                            )?;
                        }
                    }
                }
                let graphs =
                    if let Some(old_partition) = old_partition.filter(|_| reuse_partition_graph) {
                        load_partition_graphs::<S, Q>(old_partition, &sources_start, &reassign_start)
                            .await?
                    } else {
                        Vec::new()
                    };
                let actual_input_bytes: usize = batches
                    .iter()
                    .map(RecordBatch::get_array_memory_size)
                    .sum();
                let actual_graph_bytes = prebuilt_graphs_memory_bytes(&graphs);
                let actual_total = actual_input_bytes.saturating_add(actual_graph_bytes);
                admission.reconcile(actual_total);
                let input_guard = admission
                    .take_broker_lease()
                    .map(|lease| Arc::new(memory_pool::WindowInputGuard::new(lease, batches.iter())));
                let (built, output_lease) = execute_built_partition_with_broker(
                    build_partition,
                    partition,
                    batches,
                    loss,
                    graphs,
                    input_guard,
                    broker_start,
                    compact_shared_outputs,
                )
                .await?;
                if trim_heap
                    && built_bytes_since_trim
                        .fetch_add(actual_total, Ordering::Relaxed)
                        .saturating_add(actual_total)
                        >= CONSTRAINED_HEAP_TRIM_INTERVAL_BYTES
                {
                    built_bytes_since_trim.store(0, Ordering::Relaxed);
                    lance_core::memory::trim_glibc_heap();
                }
                let mut result = PartitionBuildResult::built(partition, built);
                if extra_loss != 0.0 {
                    result = result.with_extra_loss(extra_loss);
                }
                Ok::<_, Error>(((result, output_lease), admission))
            };

        if let Some(stream_config) = flat_stream_config {
            Ok(WeightedJob::with_pool_fallback(weight_bytes, start, move || {
                vector_memory_pool_spill_metrics()
                    .merge_stream_fallbacks
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                PoolFallback::StreamExclusive(Box::new(move |admission| {
                    Box::pin(async move {
                        let writer_fn = streaming::make_merge_flat_stream_writer::<S, Q>(
                            local_p,
                            old_partition,
                            sources,
                            reassign_ids,
                            reader,
                            stream_config,
                            broker,
                        );
                        let mut result = PartitionBuildResult::streamed(partition, writer_fn);
                        if extra_loss != 0.0 {
                            result = result.with_extra_loss(extra_loss);
                        }
                        Ok::<_, Error>(((result, None), admission))
                    })
                }))
            }))
        } else {
            Ok(WeightedJob::with_permit(weight_bytes, start))
        }
    }));
    Ok(BoundedPartitionStream::try_new_with_memory_pool(
        jobs,
        merge_concurrency,
        limits.decoded_budget_bytes,
        merge_max_entries,
        broker,
    )?
    .map_ok(|budgeted| {
        let Budgeted {
            value: (result, output_lease),
            permit,
            entry_permit,
            output_lease: _,
        } = budgeted;
        Budgeted {
            value: result,
            permit,
            entry_permit,
            output_lease,
        }
    })
    .boxed())
}

/// Resolve the physical storage Arrow schema for a partition, preserving the
/// physical input element type (e.g. `Float64` = 8 B/dim, 2x wider than
/// `FlatQuantizer::field()`'s placeholder `Float32`) so admission weights and
/// streaming row-byte estimates match live memory.
fn resolve_storage_schema<S: IvfSubIndex, Q: Quantization>(
    options: &BuildOptions<S, Q>,
    identity_field: &Field,
    quantizer: &Q,
    preserve_rq_error_factors: bool,
) -> Arc<arrow_schema::Schema> {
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
    storage_fields.extend(output_storage_extra_fields(
        quantizer,
        preserve_rq_error_factors,
    ));
    Arc::new(arrow_schema::Schema::new(storage_fields))
}

/// Read both sources, build each sub-index and write the resulting partitions.
/// The exclusion applies to old codes and graph nodes in every partition before
/// adding newly quantized records, including rows reassigned to the same centroid.
#[allow(clippy::too_many_arguments)]
async fn write_partitions<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
    ivf: &IvfModel,
    quantizer: &Q,
    reader: PreparedShuffle,
    existing_sources: Vec<ExistingIndex>,
    reassign_ids: RoaringTreemap,
    old_partition_ids: &[Option<usize>],
    op_scope: Option<&OperationSpillScope>,
    staying_neighbor_loss: f64,
    skip_graph_reuse_partitions: &RoaringBitmap,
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
    let is_flat_subindex = S::name() == lance_index::vector::flat::index::FlatIndex::name();
    let is_hnsw_subindex = S::name() == HNSW::name();
    let identity_field = segment_identity_field::<S, Q>(options.writes_row_addr_identity())?;
    let preserve_rq_error_factors = indices_preserve_rq_error_factors::<S, Q>(
        existing_sources.iter().map(|source| &source.index),
    );
    let storage_schema = resolve_storage_schema(
        options,
        &identity_field,
        quantizer,
        preserve_rq_error_factors,
    );
    let merge_guard = NonStreamedMergeGuard::new::<S, Q>(
        &params,
        &storage_schema,
        &existing_sources,
        non_streamed_merge_memory_limit_bytes(),
        get_num_compute_intensive_cpus(),
    );
    let build_partition = build_partition_fn::<S, Q>(
        options.distance_type,
        quantizer.clone(),
        params,
        options.column.clone(),
        options.frag_reuse_index.clone(),
        if is_hnsw_subindex {
            ivf.centroids.clone()
        } else {
            None
        },
    );
    let pool = Arc::clone(&options.memory_pool);
    let limits = reader.fresh_build_limits(memory_pool::fresh_partition_build_limits_for_pool(
        pool.as_ref(),
        lance_core::memory::cgroup_memory_limit_bytes(),
        is_hnsw_subindex,
        get_num_compute_intensive_cpus(),
    ));
    let reader = reader.reader;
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
        spill_scope: op_scope.cloned(),
        spill_store: op_scope.map(|scope| scope.store().clone()).or_else(|| {
            options
                .dataset
                .as_ref()
                .map(|dataset| dataset.session().shared_spill_store())
        }),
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
        let non_streamed_concurrency_cap = merge_guard.concurrency_for_window(
            0..ivf.num_partitions(),
            old_partition_ids,
            &existing_sources,
            reader.as_ref(),
        )?;
        let flat_stream_config = flat_stream_config.filter(|_| merge_guard.all_v2_flat_sources);
        let sources = Arc::new(existing_sources);
        let reassign_ids = Arc::new(reassign_ids);
        let reuse_graphs = is_hnsw_subindex
            && Q::quantization_type() != QuantizationType::Rabit
            && !options.optimize_options.as_ref().is_some_and(|o| o.retrain);
        let old_partition_ids = Arc::new(old_partition_ids.to_vec());
        let broker = MemoryPoolBroker::new(pool, "IvfPartitionBuild");
        let per_row_merge_weight = estimate_per_row_merge_weight_from_row_bytes(
            merge_guard.storage_row_bytes,
            Q::quantization_type(),
            is_hnsw_subindex,
        );
        let compact_shared_outputs = memory_pool::should_compact_shared_outputs(
            broker.pool().as_ref(),
            lance_core::memory::cgroup_memory_limit_bytes(),
            limits.decoded_budget_bytes,
        );
        build_merge_partition_stream::<S, Q>(
            0..ivf.num_partitions(),
            sources,
            old_partition_ids,
            reader.clone(),
            reassign_ids,
            reuse_graphs,
            Arc::new(skip_graph_reuse_partitions.clone()),
            preserve_rq_error_factors,
            non_streamed_concurrency_cap,
            build_partition,
            per_row_merge_weight,
            limits,
            compact_shared_outputs,
            broker,
            flat_stream_config,
            0.0,
        )?
    };
    let total_shuffle_loss = match (reader.total_loss(), staying_neighbor_loss != 0.0) {
        (Some(loss), _) => Some(loss + staying_neighbor_loss),
        (None, true) => Some(staying_neighbor_loss),
        (None, false) => None,
    };
    write_partition_stream(
        options,
        ivf,
        quantizer,
        total_shuffle_loss,
        preserve_rq_error_factors,
        build_stream,
    )
    .await
}

pub(super) async fn write_partition_stream<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<S, Q>,
    ivf: &IvfModel,
    quantizer: &Q,
    shuffle_loss: Option<f64>,
    preserve_rq_error_factors: bool,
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
    let layout = merge_layout_with_rq_error_factors::<S, Q>(
        quantizer,
        options.sub_index_params.as_ref(),
        options.transpose_codes,
        options.writes_row_addr_identity(),
        preserve_rq_error_factors,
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
    lance_core::utils::tokio::spawn_cpu(move || {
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

pub(super) async fn scan_dataset_vectors_with_options(
    dataset: &Dataset,
    column: &str,
    fragment_filter: Option<&[u32]>,
    address_domain: bool,
    filter_nulls: bool,
    multivector_tuning: Option<&tokio::sync::OnceCell<(usize, usize)>>,
) -> Result<BatchStream> {
    scan_dataset_vectors_with_options_and_memory_limit(
        dataset,
        column,
        fragment_filter,
        address_domain,
        filter_nulls,
        multivector_tuning,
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
    scan_dataset_vectors_with_options_and_memory_limit(
        dataset,
        column,
        fragment_filter,
        address_domain,
        false,
        None,
        cgroup_memory_limit,
        pool_memory_limit,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn scan_dataset_vectors_with_options_and_memory_limit(
    dataset: &Dataset,
    column: &str,
    fragment_filter: Option<&[u32]>,
    address_domain: bool,
    filter_nulls: bool,
    multivector_tuning: Option<&tokio::sync::OnceCell<(usize, usize)>>,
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
    if filter_nulls {
        let column_expr = lance_datafusion::logical_expr::field_path_to_expr(column)?;
        builder.filter_expr(column_expr.is_not_null());
    }

    // Apply fragment filter for distributed indexing
    if let Some(fragment_ids) = fragment_filter {
        log::info!(
            "applying fragment filter for distributed indexing: {:?}",
            fragment_ids
        );
        builder.with_fragments(dataset.get_existing_fragment_metadata_from_ids(fragment_ids));
    }

    Ok(open_bounded_vector_scan_stream_with_tuning(
        &mut builder,
        dataset,
        column,
        BoundedVectorScanTuning {
            fragment_filter,
            cgroup_memory_limit,
            pool_memory_limit,
            include_exact_2gib_cgroup: true,
            multivector_tuning,
        },
    )
    .await?
    .boxed())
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
    op_scope: Option<&OperationSpillScope>,
) -> Result<Arc<dyn ShuffleReader>> {
    let code_column = quantizer.column();
    let transformer = build_quantize_transformer(options, ivf, quantizer)?;

    let session = options.dataset.as_ref().map(Dataset::session);
    let spill_store = op_scope
        .map(|scope| scope.store().as_ref())
        .or_else(|| session.as_ref().map(|session| session.spill_store()));
    let shuffle_reader = shuffle_transformed(
        data,
        spill_store,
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
            .build(vec![rows.take(&positions)?])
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

/// Returns whether an output segment built from `indices` should include
/// RaBitQ `__error_factors`.
///
/// Fresh builds (`indices` empty) and merges where every reused source segment
/// carries `__error_factors` preserve it; legacy or mixed-source merges omit
/// it segment-wide so in-memory and streamed writers share one exact auxiliary
/// file schema without fabricating error bounds.
pub(super) fn indices_preserve_rq_error_factors<
    'a,
    S: IvfSubIndex + 'static,
    Q: Quantization + 'static,
>(
    indices: impl IntoIterator<Item = &'a Arc<dyn VectorIndex>>,
) -> bool {
    if Q::quantization_type() != QuantizationType::Rabit {
        return true;
    }
    indices.into_iter().all(|index| {
        index
            .as_any()
            .downcast_ref::<super::super::v2::IVFIndex<S, Q>>()
            .is_some_and(|ivf_index| {
                ivf_index
                    .storage()
                    .schema()
                    .column_with_name(lance_index::vector::bq::transform::ERROR_FACTORS_COLUMN)
                    .is_some()
            })
    })
}

/// Extra auxiliary storage fields for an output segment, omitting RaBitQ
/// `__error_factors` when `preserve_rq_error_factors` is `false`.
pub(super) fn output_storage_extra_fields<Q: Quantization>(
    quantizer: &Q,
    preserve_rq_error_factors: bool,
) -> Vec<arrow_schema::Field> {
    let mut fields = quantizer.extra_fields();
    if Q::quantization_type() == QuantizationType::Rabit && !preserve_rq_error_factors {
        fields.retain(|field| {
            field.name() != lance_index::vector::bq::transform::ERROR_FACTORS_COLUMN
        });
    }
    fields
}

#[cfg(test)]
pub(super) fn merge_layout<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    quantizer: &Q,
    sub_index_params: Option<&S::BuildParams>,
    transpose_codes: bool,
    writes_row_addr_identity: bool,
) -> Result<MergeLayout> {
    merge_layout_with_rq_error_factors::<S, Q>(
        quantizer,
        sub_index_params,
        transpose_codes,
        writes_row_addr_identity,
        true,
    )
}

pub(super) fn merge_layout_with_rq_error_factors<
    S: IvfSubIndex + 'static,
    Q: Quantization + 'static,
>(
    quantizer: &Q,
    sub_index_params: Option<&S::BuildParams>,
    transpose_codes: bool,
    writes_row_addr_identity: bool,
    preserve_rq_error_factors: bool,
) -> Result<MergeLayout> {
    let quantization_type = Q::quantization_type();
    let index_type_name = index_type_string(S::name().try_into()?, quantization_type);
    let identity_field = segment_identity_field::<S, Q>(writes_row_addr_identity)?;
    let mut storage_fields = vec![identity_field.clone(), quantizer.field()];
    storage_fields.extend(output_storage_extra_fields(
        quantizer,
        preserve_rq_error_factors,
    ));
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
    use lance_index::vector::sq::ScalarQuantizer;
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

    pub(super) async fn dataset() -> Dataset {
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

    pub(super) async fn open<S: IvfSubIndex + 'static>(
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

    pub(super) fn model() -> IvfModel {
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
                    spill_scope: None,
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
                spill_scope: None,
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
            None,
            0.0,
            &RoaringBitmap::new(),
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
                spill_scope: None,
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
            None,
            0.0,
            &RoaringBitmap::new(),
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
                    spill_scope: None,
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
                spill_scope: None,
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
                spill_scope: None,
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
                spill_scope: None,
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
                spill_scope: None,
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
                spill_scope: None,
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
                spill_scope: None,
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
                spill_scope: None,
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
                spill_scope: None,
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
                spill_scope: None,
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
            spill_scope: None,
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
            spill_scope: None,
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
                spill_scope: None,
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
            spill_scope: None,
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
            None,
            0.0,
            &RoaringBitmap::new(),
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
}

mod deferred_routing;
mod in_memory_shuffle;

#[cfg(test)]
mod windowed_tests;
