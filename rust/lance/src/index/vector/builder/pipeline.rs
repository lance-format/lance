// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::input::{RawVectorSource, RecordingInput, bound_raw_input};
use super::ivf_update::IvfUpdate;
use super::*;
use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
use roaring::RoaringTreemap;

/// Immutable configuration shared by the stages. Models and prepared data are
/// separate inputs, so an append can reuse a model without merging its source.
pub(in crate::index::vector) struct BuildOptions<'a, S: IvfSubIndex, Q: Quantization> {
    pub dataset: Option<Dataset>,
    pub column: String,
    pub store: ObjectStore,
    pub index_dir: Path,
    pub distance_type: DistanceType,
    /// Automatic updates may omit this until the final partition count is known.
    pub shuffler: Option<Arc<dyn Shuffler>>,
    pub ivf_params: Option<IvfBuildParams>,
    pub quantizer_params: Option<&'a Q::BuildParams>,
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
}

impl<'a, S: IvfSubIndex, Q: Quantization> BuildOptions<'a, S, Q> {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::index::vector) fn new(
        dataset: Dataset,
        column: String,
        index_dir: Path,
        distance_type: DistanceType,
        shuffler: Option<Box<dyn Shuffler>>,
        ivf_params: Option<IvfBuildParams>,
        quantizer_params: Option<&'a Q::BuildParams>,
        sub_index_params: S::BuildParams,
        frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
    ) -> Self {
        Self {
            store: dataset.table_state.object_store.as_ref().clone(),
            format_version: dataset_format_version(&dataset),
            dataset: Some(dataset),
            column,
            index_dir,
            distance_type,
            shuffler: shuffler.map(Arc::from),
            ivf_params,
            quantizer_params,
            sub_index_params: Some(sub_index_params),
            frag_reuse_index,
            fragment_filter: None,
            transpose_codes: true,
            progress: Arc::new(NoopIndexBuildProgress),
            merge_write_pipeline_depth: 0,
            optimize_options: None,
            target_partition_size: None,
        }
    }
}

/// The rows selected by the caller, or their already shuffled representation.
/// A stream carries the authoritative vector values, including repeated batches
/// for slices of one multivector row. It is never replaced by a dataset scan.
pub(in crate::index::vector) enum VectorInput {
    Dataset,
    Stream(BatchStream),
    /// No new rows. Reassigned old rows can still be read during a split.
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
    options.num_indices_to_merge.is_some()
        && !options.enable_partition_rebalancing
        && !options.retrain
}

/// Resolve final centroids before quantization. The retained join implementation
/// is selected only when the model stage could not perform any split.
pub(in crate::index::vector) async fn build_ivf_index<
    S: IvfSubIndex + 'static,
    Q: Quantization + 'static,
>(
    options: &BuildOptions<'_, S, Q>,
    input: &mut BuildInput<Q>,
    existing_sources: Vec<ExistingIndex>,
) -> Result<VectorIndexBuildSummary> {
    // Keep completed stages in the caller-owned input, including on cancellation.
    let BuildInput {
        ivf,
        quantizer,
        vectors,
        update,
    } = input;
    if let Some(params) = &options.ivf_params {
        params.validate()?;
    }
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
                &existing_sources,
                &raw,
                target,
            )
            .boxed()
            .await?;
            if matches!(result, IvfUpdate::Split { .. }) {
                *vectors = VectorInput::Replayable(raw);
            }
            *ivf = Some(updated);
            *update = Some(result);
        } else {
            *update = Some(IvfUpdate::Unchanged);
        }
    }
    let model_slot = ivf;
    let update = update
        .as_ref()
        .ok_or_else(|| Error::internal("IVF update result missing"))?;
    let ivf = match update {
        IvfUpdate::JoinRequired { reference, .. } => reference,
        _ => model_slot
            .as_ref()
            .ok_or_else(|| Error::internal("IVF model missing after update"))?,
    };
    let reassign_ids = update.reassign_ids();
    let count = if update.merges_all() {
        existing_sources.len()
    } else {
        options
            .optimize_options
            .as_ref()
            .map_or(existing_sources.len(), |options| {
                options.num_indices_to_merge.unwrap_or(0)
            })
    };
    let existing_sources =
        existing_sources[existing_sources.len().saturating_sub(count)..].to_vec();
    progress.stage_complete("train_ivf").await?;
    progress.stage_start("train_quantizer", None, "").await?;
    let quantizer = match quantizer {
        Some(quantizer) => quantizer,
        None => quantizer.insert(train_quantizer(options, ivf).await?),
    };
    progress.stage_complete("train_quantizer").await?;
    // A cached reader and update are one completed stage. In particular, the
    // writer must retain the exclusions when retrying a completed split shuffle.
    let reader =
        if let VectorInput::Prepared(reader) | VectorInput::Shuffled { reader, .. } = vectors {
            reader.clone()
        } else {
            let final_shuffler = if matches!(update, IvfUpdate::Split { .. }) {
                Some(create_owned_ivf_shuffler(
                    ivf.num_partitions(),
                    options.format_version,
                    None,
                )?)
            } else {
                None
            };
            shuffle_and_quantize(
                options,
                ivf,
                quantizer,
                vectors,
                reassign_ids.clone(),
                final_shuffler.as_deref(),
            )
            .boxed()
            .await?
        };
    let num_vectors_shuffled = (0..ivf.num_partitions()).try_fold(0, |total, partition| {
        reader.partition_size(partition).map(|size| total + size)
    })?;
    progress
        .stage_start(
            "merge_partitions",
            Some(match update {
                IvfUpdate::JoinRequired { partitions, .. } => {
                    ivf.num_partitions() - partitions.len()
                }
                _ => ivf.num_partitions(),
            } as u64),
            "partitions",
        )
        .await?;
    let indices_merged = existing_sources.len();
    let files = match update {
        IvfUpdate::JoinRequired {
            partitions, sizes, ..
        } => {
            let (joined, files) = write_join_partitions(
                options,
                ivf,
                quantizer,
                reader.clone(),
                existing_sources,
                partitions,
                sizes,
            )
            .boxed()
            .await?;
            *model_slot = Some(joined);
            files
        }
        _ => {
            write_partitions(
                options,
                ivf,
                quantizer,
                reader.clone(),
                existing_sources,
                reassign_ids,
            )
            .await?
        }
    };
    progress.stage_complete("merge_partitions").await?;
    Ok(VectorIndexBuildSummary {
        indices_merged,
        files,
        num_vectors_shuffled,
    })
}

pub(super) async fn prepare_replayable<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<'_, S, Q>,
    input: &mut VectorInput,
) -> Result<RawVectorSource> {
    if matches!(input, VectorInput::Stream(_)) {
        let VectorInput::Stream(stream) = std::mem::replace(input, VectorInput::Consumed) else {
            return Err(Error::internal("IVF stream input changed before recording"));
        };
        *input = VectorInput::Recording(Box::new(RecordingInput::new(bound_raw_input(
            stream,
            &options.column,
        ))));
    }
    let source = match input {
        VectorInput::Dataset => RawVectorSource::Dataset {
            dataset: Arc::new(options.dataset.clone().ok_or_else(|| {
                Error::invalid_input("dataset missing before replaying IVF input")
            })?),
            column: options.column.clone(),
            fragments: options.fragment_filter.clone(),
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
        VectorInput::Prepared(_) => {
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

pub(super) async fn shuffle_and_quantize<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<'_, S, Q>,
    ivf: &IvfModel,
    quantizer: &Q,
    input: &mut VectorInput,
    reassign_ids: RoaringTreemap,
    shuffler: Option<&dyn Shuffler>,
) -> Result<Arc<dyn ShuffleReader>> {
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
        return Ok(reader);
    }
    if let VectorInput::Prepared(reader) | VectorInput::Shuffled { reader, .. } = input {
        if !reassign_ids.is_empty() {
            return Err(Error::invalid_input(
                "prepared shuffle data cannot be combined with reassigned rows",
            ));
        }
        return Ok(reader.clone());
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
        let reader: Arc<dyn ShuffleReader> = Arc::new(reader);
        *input = VectorInput::Prepared(reader.clone());
        options.progress.stage_complete("shuffle").await?;
        return Ok(reader);
    }
    options
        .progress
        .stage_start("shuffle", num_rows_to_shuffle(options).await?, "rows")
        .await?;
    let data = match input {
        VectorInput::Replayable(source) => source.open().await?,
        VectorInput::Empty => stream::empty().boxed(),
        VectorInput::Dataset => dataset_shuffle_input(options).boxed().await?,
        VectorInput::Stream(_) => {
            let VectorInput::Stream(data) = std::mem::replace(input, VectorInput::Consumed) else {
                return Err(Error::internal("IVF stream changed before shuffle"));
            };
            data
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
        VectorInput::Prepared(_) | VectorInput::Shuffled { .. } => {
            return Err(Error::internal("prepared IVF input was not handled"));
        }
    };
    let data = select_vectors(
        options.dataset.as_ref(),
        &options.column,
        data,
        reassign_ids,
    )?;
    let reader = quantize_stream(options, ivf, quantizer, data, shuffler).await?;
    *input = match input {
        VectorInput::Replayable(source) => VectorInput::Shuffled {
            source: source.clone(),
            reader: reader.clone(),
        },
        VectorInput::Dataset => VectorInput::Shuffled {
            source: RawVectorSource::Dataset {
                dataset: Arc::new(
                    options
                        .dataset
                        .clone()
                        .ok_or_else(|| Error::internal("dataset disappeared after shuffle"))?,
                ),
                column: options.column.clone(),
                fragments: options.fragment_filter.clone(),
            },
            reader: reader.clone(),
        },
        _ => VectorInput::Prepared(reader.clone()),
    };
    options.progress.stage_complete("shuffle").await?;
    Ok(reader)
}

/// Union the caller's selection with logical row ids to reread. Remove ids from
/// the pending reread set, not from the input stream: a multivector row can span
/// several input batches and every vector must survive.
fn select_vectors(
    dataset: Option<&Dataset>,
    column: &str,
    input: BatchStream,
    reassign_ids: RoaringTreemap,
) -> Result<BatchStream> {
    if reassign_ids.is_empty() {
        return Ok(input);
    }
    let dataset = dataset
        .ok_or_else(|| Error::invalid_input("dataset not set before reading reassigned rows"))?
        .clone();
    let projection = Arc::new(dataset.schema().project(&[column])?);
    let (vector_type, _) = get_vector_type(dataset.schema(), column)?;
    let is_multivector = matches!(vector_type, DataType::List(_));
    let field = dataset
        .schema()
        .field(column)
        .ok_or_else(|| Error::invalid_input(format!("column {column} not found")))?;
    let (chunk_size, _) = raw_vector_fetch_shape(
        is_multivector,
        utils::get_vector_dim(dataset.schema(), column)?,
        &Field::from(field),
        u32::MAX as usize,
    );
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
                    let ids = dataset.filter_deleted_ids(&ids).await?;
                    if ids.is_empty() {
                        continue;
                    }
                    let batch = dataset
                        .take_rows(&ids, ProjectionRequest::Schema(projection.clone()))
                        .await?;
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
    Ok(bound_raw_input(stream.boxed(), column))
}

/// Read both sources, build each sub-index and write the resulting partitions.
/// The exclusion applies to old codes and graph nodes in every partition before
/// adding newly quantized records, including rows reassigned to the same centroid.
async fn write_partitions<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<'_, S, Q>,
    ivf: &IvfModel,
    quantizer: &Q,
    reader: Arc<dyn ShuffleReader>,
    existing_sources: Vec<ExistingIndex>,
    reassign_ids: RoaringTreemap,
) -> Result<Vec<IndexFile>> {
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
    let build_stream = if existing_sources.is_empty() {
        build_fresh_partitions_windowed(
            reader.clone(),
            ivf.num_partitions(),
            build_partition,
            FreshPartitionBuildLimits::default(),
        )?
    } else {
        let sources = Arc::new(existing_sources);
        let reassign_ids = Arc::new(reassign_ids);
        let reader = reader.clone();
        let reuse_graphs =
            S::name() == HNSW::name() && Q::quantization_type() != QuantizationType::Rabit;
        stream::iter(0..ivf.num_partitions())
            .map(move |partition| {
                let sources = sources.clone();
                let reader = reader.clone();
                let reassign_ids = reassign_ids.clone();
                let build_partition = build_partition.clone();
                async move {
                    let (mut batches, _) =
                        take_partition_batches(partition, &sources, None).await?;
                    if !reassign_ids.is_empty() {
                        for batch in &mut batches {
                            let ids = batch
                                .column_by_name(ROW_ID)
                                .ok_or_else(|| {
                                    Error::invalid_input("old partition is missing _rowid")
                                })?
                                .as_primitive::<UInt64Type>();
                            let keep = BooleanArray::from_iter(
                                ids.values()
                                    .iter()
                                    .map(|id| Some(!reassign_ids.contains(*id))),
                            );
                            *batch = arrow::compute::filter_record_batch(batch, &keep)?;
                        }
                    }
                    let (new_batches, loss) =
                        take_partition_batches(partition, &[], Some(reader.as_ref())).await?;
                    batches.extend(new_batches);
                    let graphs = if reuse_graphs {
                        load_partition_graphs::<S, Q>(partition, &sources, &reassign_ids).await?
                    } else {
                        Vec::new()
                    };
                    spawn_cpu(move || {
                        Ok(Budgeted::untracked(PartitionBuildResult {
                            partition_id: partition,
                            built: build_partition(partition, batches, loss, graphs)?,
                        }))
                    })
                    .await
                }
            })
            .buffered(get_num_compute_intensive_cpus())
            .boxed()
    };
    write_partition_stream(options, ivf, quantizer, reader.total_loss(), build_stream).await
}

pub(super) async fn write_partition_stream<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<'_, S, Q>,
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
    };
    let layout = merge_layout::<S, Q>(
        quantizer,
        options.sub_index_params.as_ref(),
        options.transpose_codes,
    )?;
    merge_partitions(ivf, target, layout, build_stream).await
}

pub(super) async fn train_ivf<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<'_, S, Q>,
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
    // The merge replaces the model's loss with the shuffle's.
    crate::index::vector::ivf::build_ivf_model_with_sample_loss(
        dataset,
        &options.column,
        dim,
        options.distance_type,
        ivf_params,
        options.fragment_filter.as_deref(),
        options.progress.clone(),
        crate::index::vector::ivf::SampleLoss::Skip,
    )
    .await
}

#[instrument(name = "load_or_build_quantizer", level = "debug", skip_all)]
pub(super) async fn train_quantizer<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<'_, S, Q>,
    ivf: &IvfModel,
) -> Result<Q> {
    let Some(dataset) = options.dataset.as_ref() else {
        return Err(Error::invalid_input(
            "dataset not set before loading or building quantizer",
        ));
    };
    let sample_size_hint = match &options.quantizer_params {
        Some(params) => params.try_sample_size()?,
        None => 256 * 256, // here it must be retrain, let's just set sample size to the default value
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

    // If metric type is cosine, normalize the training data, and after this point,
    // treat the metric type as L2.
    let training_data = if options.distance_type == DistanceType::Cosine {
        lance_linalg::kernels::normalize_fsl_owned(training_data)?
    } else {
        training_data
    };

    // we filtered out nulls when sampling, but we still need to filter out NaNs and INFs here
    let training_data = utils::filter_finite_training_data(training_data)?;

    let training_data = if Q::use_residual(options.distance_type) {
        let ivf_transformer = lance_index::vector::ivf::new_ivf_transformer(
            ivf.centroids.clone().ok_or_else(|| {
                Error::invalid_input("missing IVF centroids for residual training")
            })?,
            DistanceType::L2,
            vec![],
        );
        span!(Level::INFO, "compute residual for PQ training")
            .in_scope(|| ivf_transformer.compute_residual(&training_data))?
    } else {
        training_data
    };

    info!("Start to train quantizer");
    let start = std::time::Instant::now();
    let quantizer_params = options
        .quantizer_params
        .as_ref()
        .ok_or(Error::invalid_input("quantizer build params not set"))?;
    let quantizer = Q::build(&training_data, DistanceType::L2, quantizer_params)?;
    info!(
        "Trained quantizer in {:02} seconds",
        start.elapsed().as_secs_f32()
    );
    Ok(quantizer)
}

pub(super) async fn open_precomputed_partition_artifact<
    S: IvfSubIndex + 'static,
    Q: Quantization + 'static,
>(
    options: &BuildOptions<'_, S, Q>,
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
    options: &BuildOptions<'_, S, Q>,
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
    options: &BuildOptions<'_, S, Q>,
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
            return scan_dataset_vectors(
                dataset,
                &options.column,
                options.fragment_filter.as_deref(),
            )
            .await;
        }
    };

    if let Some((row_id_idx, _)) = stream.schema().column_with_name("row_id") {
        // When using precomputed shuffle buffers we can't use the column name _rowid
        // since it is reserved.  So we tolerate `row_id` as well here (and rename it
        // to _rowid to match the non-precomputed path)
        Ok(rename_row_id(stream, row_id_idx).boxed())
    } else {
        Ok(stream.boxed())
    }
}

pub(super) async fn scan_dataset_vectors(
    dataset: &Dataset,
    column: &str,
    fragment_filter: Option<&[u32]>,
) -> Result<BatchStream> {
    log::info!("shuffle column {} over dataset", column);
    let mut builder = dataset.scan();
    builder
        .batch_readahead(get_num_compute_intensive_cpus())
        .project(&[column])?
        .with_row_id();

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
    if is_multivector {
        // A scan batch stays near RAW_VECTOR_FETCH_BYTES however many
        // vectors a row holds, and a row over that is sliced, so the
        // read-ahead and each transform are bounded in bytes.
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
        let field = dataset
            .schema()
            .field(column)
            .ok_or_else(|| Error::invalid_input(format!("column {} not found", column)))?;
        let vector_bytes = multivector_row_bytes(&field.data_type(), 1)?;
        let (batch_size, readahead) = multivector_scan_shape(
            vectors_per_row.saturating_mul(vector_bytes),
            get_num_compute_intensive_cpus(),
        );
        builder.batch_size(batch_size).batch_readahead(readahead);
        let max_vectors = (RAW_VECTOR_FETCH_BYTES / vector_bytes).max(1);
        let column = column.to_owned();
        let slices = builder
            .try_into_stream()
            .await?
            .map(move |batch| {
                split_multivector_rows(&batch?, &column, max_vectors)
                    .map(|slices| stream::iter(slices.into_iter().map(Ok)))
            })
            .try_flatten();
        return Ok(slices.boxed());
    }
    Ok(builder.try_into_stream().await?.boxed())
}

pub(super) async fn quantize_stream<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    options: &BuildOptions<'_, S, Q>,
    ivf: &IvfModel,
    quantizer: &Q,
    data: BatchStream,
    shuffler: Option<&dyn Shuffler>,
) -> Result<Arc<dyn ShuffleReader>> {
    let owned_shuffler;
    let shuffler = if let Some(shuffler) = shuffler.or(options.shuffler.as_deref()) {
        shuffler
    } else if options.optimize_options.is_some() {
        owned_shuffler =
            create_owned_ivf_shuffler(ivf.num_partitions(), options.format_version, None)?;
        owned_shuffler.as_ref()
    } else {
        return Err(Error::invalid_input("shuffler not set before shuffle data"));
    };

    let code_column = quantizer.column();

    let transformer = Arc::new(
        lance_index::vector::ivf::new_ivf_transformer_with_quantizer(
            ivf.centroids
                .clone()
                .ok_or_else(|| Error::invalid_input("IVF centroids not set before shuffling"))?,
            options.distance_type,
            &options.column,
            quantizer.clone().into(),
            None,
        )?,
    );

    let shuffle_reader = shuffle_transformed(
        data,
        transformer,
        code_column,
        options.ivf_params.as_ref(),
        shuffler,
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
    // Only the graph build reads the rows a centroid stages.
    let sub_index = match centroid {
        Some(centroid) => S::index_vectors(
            &storage.clone().with_centroid(centroid.as_ref())?,
            sub_index_params,
        )?,
        None => S::index_vectors(&storage, sub_index_params)?,
    };

    Ok((storage, sub_index))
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
        // A stable-row-id update keeps the row id but supersedes the vector,
        // so the filter's rows must not claim the current copy's position.
        let owned = old_data_filter.map(|filter| filter.filter_row_ids(&storage_row_ids));
        let row_id_at = |position: usize| {
            let row_id = storage_row_ids.value(position);
            (owned.as_ref().is_none_or(|owned| owned.value(position))
                && !reassign_ids.contains(row_id))
            .then_some(row_id)
        };
        // Deferred compaction drops deleted rows while the storage loads,
        // but graph nodes keep addressing the stored rows by position.
        let row_ids = match existing_index
            .dropped_row_positions(part_id, storage.len(), None)
            .await?
        {
            Some(positions) => positions
                .iter()
                .map(|position| position.and_then(|position| row_id_at(position as usize)))
                .collect(),
            None => (0..storage_row_ids.len()).map(row_id_at).collect(),
        };
        graphs.push(OldPartitionGraph {
            row_ids,
            graph: existing_index
                .read_sub_index_batch(part_id, None, None)
                .await?,
        });
    }
    Ok(graphs)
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
        storage_builder.build(vec![arrow::compute::take_record_batch(&rows, &positions)?])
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
    Ok((merged.storage, S::load(merged.graph.to_batch()?)?))
}

pub(super) fn merge_layout<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    quantizer: &Q,
    sub_index_params: Option<&S::BuildParams>,
    transpose_codes: bool,
) -> Result<MergeLayout> {
    let quantization_type = Q::quantization_type();
    let mut storage_fields = vec![ROW_ID_FIELD.clone(), quantizer.field()];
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
        storage_fields,
        index_schema: S::schema().as_ref().try_into()?,
        sub_index_metadata_key: S::metadata_key(),
        empty_partition_metadata: S::empty_partition_metadata(sub_index_params).unwrap_or_default(),
        index_type: index_type_string(S::name().try_into()?, quantization_type),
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
mod tests {
    use super::*;
    use arrow_array::{Float32Array, ListArray, RecordBatchIterator};
    use arrow_buffer::OffsetBuffer;
    use lance_index::vector::flat::index::{FlatIndex, FlatQuantizer};
    use lance_index::vector::hnsw::builder::HnswBuildParams;
    use lance_index::vector::pq::ProductQuantizer;
    use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::Notify;
    use uuid::Uuid;

    fn vectors(values: Vec<f32>) -> ArrayRef {
        Arc::new(FixedSizeListArray::try_new_from_values(Float32Array::from(values), 1).unwrap())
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
    ) -> BuildOptions<'_, S, FlatQuantizer> {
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
        )
    }

    async fn open<S: IvfSubIndex + 'static>(
        dataset: &Dataset,
        id: Uuid,
    ) -> Arc<IVFIndex<S, FlatQuantizer>> {
        Arc::new(
            IVFIndex::try_new(
                dataset.table_state.object_store.clone(),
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

    #[async_trait::async_trait]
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
        let source = ExistingIndex::unfiltered(open::<S>(&dataset, first).await);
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
        let reader = shuffle_and_quantize(
            &options,
            &model(),
            &quantizer,
            &mut VectorInput::Stream(stream::iter([Ok(supplied)]).boxed()),
            reassign.clone(),
            None,
        )
        .await?;
        assert_eq!(reader.partition_size(0)? + reader.partition_size(1)?, 3);
        write_partitions(
            &options,
            &model(),
            &quantizer,
            reader,
            vec![source],
            reassign,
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
    #[case::pq4(4)]
    #[case::pq8(8)]
    #[tokio::test]
    async fn split_reencodes_pq_residuals_with_the_retained_codebook(
        #[case] bits: u32,
        #[values(false, true)] transpose_codes: bool,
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
                dataset.table_state.object_store.clone(),
                dataset.indices_dir(),
                id,
                None,
                dataset.table_state.metadata_cache.as_ref(),
                dataset.index_cache.for_index(&id, None),
                HashMap::new(),
                Default::default(),
            )
        };
        let source = ExistingIndex::unfiltered(Arc::new(open(base).await?));
        let id = Uuid::new_v4();
        let mut options = make_options(id);
        options.optimize_options = Some(OptimizeOptions::default());
        options.target_partition_size = Some(1);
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
        assert_eq!(summary.num_vectors_shuffled, 7);
        let index = open(id).await?;
        assert_eq!(index.ivf_model().num_partitions(), 7);
        let mut actual_ids = Vec::new();
        for partition in 0..7 {
            let storage = index.load_partition_storage(partition, None).await?;
            assert_eq!(storage.codebook(), &codebook);
            assert_eq!(storage.len(), 1);
            actual_ids.extend(storage.row_ids().copied());
            // Each final centroid is its only row: the residual is zero in
            // both subvectors, encoded as 8 with this unchanged codebook.
            let codes = storage.batch()[lance_index::vector::PQ_CODE_COLUMN]
                .as_fixed_size_list()
                .values()
                .as_primitive::<UInt8Type>();
            let expected = if bits == 4 { vec![0x88] } else { vec![8, 8] };
            assert_eq!(codes.values().as_ref(), expected.as_slice());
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
                minimum_nprobes: 7,
                maximum_nprobes: Some(7),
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
    #[case::model("train_ivf", true)]
    #[case::shuffle("shuffle", true)]
    #[case::writer("merge_partitions", false)]
    #[tokio::test]
    async fn split_retry_preserves_exclusions_and_merge_sources(
        #[case] stage: &'static str,
        #[case] on_complete: bool,
        #[values(false, true)] cancel: bool,
    ) -> Result<()> {
        let batch =
            RecordBatch::try_from_iter([("vec", vectors(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]))])?;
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
        let source = ExistingIndex::unfiltered(open::<FlatIndex>(&dataset, base).await);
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
            .with_target_partition_size(Some(1))
            .with_progress(progress.clone())
            .shuffle_data_input(None::<crate::dataset::scanner::DatasetRecordBatchStream>);
        if cancel {
            let mut build = Box::pin(builder.build());
            tokio::select! {
                _ = progress.entered.notified() => {}
                result = &mut build => panic!("expected suspended split: {:?}", result.err()),
            }
            drop(build);
        } else {
            let error = builder.build().await.err().unwrap();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("injected progress failure"));
        }
        for _ in 0..2 {
            let summary = builder.build().await?;
            assert_eq!(summary.indices_merged, 1);
            assert_eq!(summary.num_vectors_shuffled, 6);
            assert_eq!(builder.ivf.as_ref().unwrap().num_partitions(), 7);
        }
        assert_split_rows(open::<FlatIndex>(&dataset, id).await.as_ref(), &rows).await?;
        // Source changes invalidate both the model update and its exclusions.
        // The explicit empty input must not turn into a dataset scan.
        builder.with_existing_indices(Vec::new());
        let summary = builder.build().await?;
        assert_eq!(summary.indices_merged, 0);
        assert_eq!(summary.num_vectors_shuffled, 0);
        assert_eq!(builder.ivf.as_ref().unwrap().num_partitions(), 2);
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
            .with_existing_indices(Vec::new())
            .with_target_partition_size(None)
            .with_fragment_filter(Vec::new())
            .build()
            .await?;
        assert_eq!(summary.num_vectors_shuffled, 1);
        assert_split_rows(open::<FlatIndex>(&dataset, id).await.as_ref(), &supplied).await?;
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

    #[async_trait::async_trait]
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
            Arc::new(MissingPartition),
            Vec::new(),
            RoaringTreemap::new(),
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
}
