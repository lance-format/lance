// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cmp::Ordering;
use std::fmt::Display;
use std::str::FromStr;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_array::{ArrayRef, Float32Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use arrow_select::concat::concat;
use async_trait::async_trait;
use bytes::Bytes;
use futures::{FutureExt, StreamExt, TryStreamExt, stream};
use lance::dataset::retrieval::apply_auto_probe_policy;
use lance::index::plugin::ivf_rq;
use lance::index::vector::ivf::train_ivf_model_from_sample;
use lance_core::ROW_ID;
use lance_core::cache::LanceCache;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::pb::vector_index_details::{Compression, RabitQuantization};
use lance_index::pb::{Ivf, VectorIndexDetails, VectorMetricType};
use lance_index::prefilter::PreFilter;
use lance_index::progress::noop_progress;
use lance_index::vector::bq::RQRotationType;
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::bq::storage::RabitQuantizationMetadata;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::ivf::storage::IvfModel;
use lance_index::vector::quantizer::{Quantization, Quantizer};
use lance_index::vector::{ApproxMode, DIST_COL, Query, VectorIndex};
use lance_index_api::{
    BatchStream, BuildIndex, BuildJob, ColumnSegment, Error, Finished, FormatSupport, Hints,
    IndexDescriptor, IndexPlugin, IndexSegment, IndexStorage, InputSpec, OpenContext, Order,
    QueryIndex, ROW, RankPlan, RankQuery, RankRequest, Result, Rows, SCORE, Score, SegmentMeta,
    SegmentReader, SegmentWriter, Split, Stage, Task, TaskInput, VALUE, Writes, function, hint,
};
use lance_linalg::distance::DistanceType;
use lance_linalg::kernels::normalize_arrow;
use prost::Message;
use prost_types::Any;
use serde::{Deserialize, Serialize};

use crate::lent::{Scratch, open_store, storage, with_names};
use crate::plugin_error;
use crate::rows::{MaskFilter, from_row_mask};

const CENTROIDS: &str = "centroids";
const ROTATION: &str = "rotation";
const ENCODE: &str = "encode";

/// Lance's IVF_RQ index as a plugin: rows ranked by approximate distance.
///
/// It builds in three stages. `centroids` clusters a sample, `rotation` draws
/// the random rotation, and `encode` writes a segment for each share of the rows.
#[derive(Debug, Default)]
pub struct IvfRqPlugin;

/// The parameters of a build.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Params {
    metric: String,
    num_partitions: usize,
    #[serde(default = "Params::default_num_bits")]
    num_bits: u8,
    /// Vectors to sample for each partition.
    #[serde(default = "Params::default_sample_rate")]
    sample_rate: usize,
}

impl Params {
    fn default_num_bits() -> u8 {
        1
    }

    fn default_sample_rate() -> usize {
        IvfBuildParams::default().sample_rate
    }

    fn try_new(job: &BuildJob) -> Result<Self> {
        let params: Self =
            serde_json::from_str(&job.params).map_err(|error| Error::Invalid(error.to_string()))?;
        params.metric()?;
        if params.num_partitions == 0 || params.sample_rate == 0 {
            return Err(Error::Invalid(format!(
                "num_partitions and sample_rate must be positive, got {params:?}"
            )));
        }
        dimension(&job.field)?;
        Ok(params)
    }

    fn metric(&self) -> Result<DistanceType> {
        distance_type(&self.metric)
            .ok_or_else(|| Error::Invalid(format!("unknown metric '{}'", self.metric)))
    }

    fn sample(&self) -> Result<usize> {
        self.num_partitions
            .checked_mul(self.sample_rate)
            .ok_or_else(|| Error::Invalid(format!("the sample size overflows: {self:?}")))
    }
}

fn distance_type(name: &str) -> Option<DistanceType> {
    match name {
        function::L2 => Some(DistanceType::L2),
        function::COSINE => Some(DistanceType::Cosine),
        function::DOT => Some(DistanceType::Dot),
        _ => None,
    }
}

fn dimension(field: &Field) -> Result<i32> {
    match field.data_type() {
        DataType::FixedSizeList(item, dim)
            if item.data_type() == &DataType::Float32 && *dim > 0 && dim % 8 == 0 =>
        {
            Ok(*dim)
        }
        other => Err(Error::Invalid(format!(
            "IVF_RQ needs float32 vectors whose dimension is a multiple of 8, but '{}' is {other}",
            field.name()
        ))),
    }
}

/// The metric of an IVF_RQ segment, or `None` for the other kinds of vector
/// index, which all share one type URL.
fn metric(segment: &SegmentMeta) -> Result<Option<DistanceType>> {
    let details = VectorIndexDetails::decode(segment.details.clone()).map_err(plugin_error)?;
    if !matches!(details.compression, Some(Compression::Rq(_)))
        || details.hnsw_index_config.is_some()
    {
        return Ok(None);
    }
    VectorMetricType::try_from(details.metric_type)
        .map(|metric| Some(metric.into()))
        .map_err(plugin_error)
}

/// This plugin's private encoding of a planned search.
#[derive(Debug, Serialize, Deserialize)]
struct Search {
    vector: Vec<f32>,
    min_partitions: usize,
    max_partitions: Option<usize>,
    effort: f64,
    approx_mode: String,
}

fn approx_mode(name: &str) -> Result<ApproxMode> {
    match name {
        "fast" => Ok(ApproxMode::Fast),
        "normal" => Ok(ApproxMode::Normal),
        "accurate" => Ok(ApproxMode::Accurate),
        _ => Err(Error::Invalid(format!(
            "hint '{}': '{name}' is not 'fast', 'normal' or 'accurate'",
            hint::APPROX_MODE
        ))),
    }
}

fn parse_hint<T: FromStr<Err: Display>>(hints: &Hints, name: &str) -> Result<Option<T>> {
    hints
        .get(name)
        .map(|value| value.parse())
        .transpose()
        .map_err(|error| Error::Invalid(format!("hint '{name}': {error}")))
}

impl IndexStorage for IvfRqPlugin {
    fn descriptor(&self) -> IndexDescriptor {
        let details = Any::from_msg(&VectorIndexDetails::default()).unwrap_or_default();
        // Later versions identify rows by address.
        let version = IndexType::IvfRq.row_id_domain_version() as u32;
        IndexDescriptor {
            name: "IVF_RQ".to_string(),
            plugin_version: env!("CARGO_PKG_VERSION").to_string(),
            formats: vec![FormatSupport {
                type_url: details.type_url,
                read_versions: 0..=version,
                write_version: version,
            }],
        }
    }
}

impl IndexPlugin for IvfRqPlugin {
    fn as_query(&self) -> Option<&dyn QueryIndex> {
        Some(self)
    }

    fn as_build(&self) -> Option<&dyn BuildIndex> {
        Some(self)
    }
}

#[async_trait]
impl QueryIndex for IvfRqPlugin {
    fn functions(&self, segment: &SegmentMeta) -> Result<Vec<String>> {
        let function = match metric(segment)? {
            Some(DistanceType::L2) => function::L2,
            Some(DistanceType::Cosine) => function::COSINE,
            Some(DistanceType::Dot) => function::DOT,
            _ => return Ok(Vec::new()),
        };
        Ok(vec![function.to_string()])
    }

    fn plan_rank(
        &self,
        segments: &[ColumnSegment],
        query: &RankQuery,
        hints: &Hints,
    ) -> Result<Option<RankPlan>> {
        // Lance merges the results of separate segments.
        let ([ColumnSegment { segment, .. }], Score::Call(call)) = (segments, &query.score) else {
            return Ok(None);
        };
        // An index built for one distance ranks badly by another.
        if query.highest_first
            || query.filter.is_some()
            || distance_type(&call.function) != metric(segment)?
        {
            return Ok(None);
        }
        let Some((_, args)) = call.column_first() else {
            return Ok(None);
        };
        let [vector] = args.as_slice() else {
            return Ok(None);
        };
        let Some(vector) = vector.value.as_primitive_opt::<Float32Type>() else {
            return Ok(None);
        };
        let mode = hints
            .get(hint::APPROX_MODE)
            .map_or("normal", String::as_str);
        approx_mode(mode)?;
        let search = Search {
            vector: vector.values().to_vec(),
            min_partitions: parse_hint(hints, hint::MIN_PARTITIONS)?.unwrap_or(1),
            max_partitions: parse_hint(hints, hint::MAX_PARTITIONS)?,
            effort: parse_hint(hints, hint::SEARCH_EFFORT)?.unwrap_or(0.5),
            approx_mode: mode.to_string(),
        };
        Ok(Some(RankPlan {
            needs_state: false,
            query: serde_json::to_vec(&search)?.into(),
        }))
    }

    async fn open(
        &self,
        _segment: &SegmentMeta,
        context: OpenContext,
    ) -> Result<Arc<dyn IndexSegment>> {
        let files = Arc::new(storage(context.files.clone()));
        let (_, cache) = open_store(context);
        let index = ivf_rq::open(files, &cache).await.map_err(plugin_error)?;
        Ok(Arc::new(IvfRqSegment {
            index,
            _cache: cache,
        }))
    }
}

struct IvfRqSegment {
    index: Arc<dyn VectorIndex>,
    /// The index only holds a weak handle.
    _cache: LanceCache,
}

#[async_trait]
impl IndexSegment for IvfRqSegment {
    async fn rank(&self, request: RankRequest) -> Result<BatchStream> {
        let search: Search = serde_json::from_slice(&request.query)?;
        let k = request
            .k
            .ok_or_else(|| Error::NotSupported("a vector search needs a limit".to_string()))?;
        let metric = self.index.metric_type();
        let mut key: ArrayRef = Arc::new(Float32Array::from(search.vector));
        if metric == DistanceType::Cosine {
            key = normalize_arrow(key.as_ref()).map_err(plugin_error)?.0;
        }
        let mut query = Query {
            column: VALUE.to_string(),
            key,
            k,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: search.min_partitions,
            maximum_nprobes: search.max_partitions,
            search_effort: search.effort,
            ef: None,
            refine_factor: None,
            metric_type: Some(metric),
            use_index: true,
            query_parallelism: 0,
            dist_q_c: 0.0,
            approx_mode: approx_mode(&search.approx_mode)?,
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
        };
        let (partitions, distances) = self.index.find_partitions(&query).map_err(plugin_error)?;
        let [mask] = request.masks.as_slice() else {
            return Err(Error::Invalid(format!(
                "{} masks for one segment",
                request.masks.len()
            )));
        };
        let filter: Arc<dyn PreFilter> = Arc::new(MaskFilter(Arc::new(from_row_mask(mask))));

        // How many partitions to start with depends on how far apart their
        // centroids are and on how many rows the mask leaves.
        apply_auto_probe_policy(
            &mut query,
            self.index.as_ref(),
            filter.as_ref(),
            filter.as_ref(),
            distances.values(),
        )
        .await
        .map_err(plugin_error)?;

        // Look in the nearest partitions, then in more until there are k rows.
        let mut hits = Vec::new();
        let mut searched = 0;
        while searched < partitions.len() && (searched == 0 || hits.len() < k) {
            let step = searched.max(query.minimum_nprobes).max(1);
            let end = searched.saturating_add(step).min(partitions.len());
            let mut searches = Vec::with_capacity(end - searched);
            for i in searched..end {
                let query = Query {
                    dist_q_c: distances.value(i),
                    ..query.clone()
                };
                let (index, filter) = (&self.index, filter.clone());
                let partition = partitions.value(i) as usize;
                let search = async move {
                    let batch = index
                        .search_in_partition(partition, &query, filter, &NoOpMetricsCollector)
                        .await
                        .map_err(plugin_error)?;
                    rows_and_distances(&batch)
                };
                searches.push(search.boxed());
            }
            let found: Vec<Vec<(f32, u64)>> = stream::iter(searches)
                .buffer_unordered(get_num_compute_intensive_cpus())
                .try_collect()
                .await?;
            hits.extend(found.into_iter().flatten());
            searched = end;
        }
        hits.sort_unstable_by(|(a, a_row), (b, b_row)| match a.total_cmp(b) {
            Ordering::Equal => a_row.cmp(b_row),
            order => order,
        });
        hits.truncate(k);

        // For cosine, the index computes the squared L2 distance between unit
        // vectors, which is twice the function Lance asked for.
        let scale = if metric == DistanceType::Cosine {
            0.5
        } else {
            1.0
        };
        let rows = UInt64Array::from_iter_values(hits.iter().map(|(_, row)| *row));
        let scores = Float32Array::from_iter_values(hits.iter().map(|(score, _)| score * scale));
        let schema = Schema::new(vec![
            Field::new(ROW, DataType::UInt64, false),
            Field::new(SCORE, DataType::Float32, false),
        ]);
        let batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::new(rows), Arc::new(scores)])?;
        Ok(stream::once(async move { Ok(batch) }).boxed())
    }
}

fn rows_and_distances(batch: &RecordBatch) -> Result<Vec<(f32, u64)>> {
    let missing = |name| Error::Internal(format!("a partition search returned no '{name}'"));
    let rows = batch
        .column_by_name(ROW_ID)
        .and_then(|rows| rows.as_primitive_opt::<UInt64Type>())
        .ok_or_else(|| missing(ROW_ID))?;
    let distances = batch
        .column_by_name(DIST_COL)
        .and_then(|distances| distances.as_primitive_opt::<Float32Type>())
        .ok_or_else(|| missing(DIST_COL))?;
    Ok(distances
        .values()
        .iter()
        .copied()
        .zip(rows.values().iter().copied())
        .collect())
}

#[async_trait]
impl BuildIndex for IvfRqPlugin {
    fn next_stage(&self, job: &BuildJob, done: &[Finished]) -> Result<Option<Stage>> {
        // Reject bad parameters before any work starts.
        let params = Params::try_new(job)?;
        let is_done = |name: &str| done.iter().any(|stage| stage.stage == name);
        let shared = |name: &str, rows| Stage {
            name: name.to_string(),
            split: Split::Once,
            rows,
            writes: Writes::Shared,
        };
        Ok(if !is_done(CENTROIDS) {
            Some(shared(
                CENTROIDS,
                Some(InputSpec {
                    order: Order::Any,
                    rows: Rows::Sample(params.sample()?),
                }),
            ))
        } else if !is_done(ROTATION) {
            Some(shared(ROTATION, None))
        } else if !is_done(ENCODE) {
            Some(Stage {
                name: ENCODE.to_string(),
                split: Split::ByRows,
                rows: Some(InputSpec {
                    order: Order::Any,
                    rows: Rows::All,
                }),
                writes: Writes::Segment,
            })
        } else {
            None
        })
    }

    async fn run_task(
        &self,
        task: &Task,
        input: TaskInput,
        output: Arc<dyn SegmentWriter>,
    ) -> Result<Option<SegmentMeta>> {
        let params = Params::try_new(&task.job)?;
        match task.stage.name.as_str() {
            CENTROIDS => {
                let ivf = train(&params, input).await?;
                let model = Ivf::try_from(&ivf).map_err(plugin_error)?;
                write(output.as_ref(), CENTROIDS, model.encode_to_vec().into()).await?;
                Ok(None)
            }
            ROTATION => {
                let quantizer = RabitQuantizer::new_with_rotation::<Float32Type>(
                    params.num_bits,
                    dimension(&task.job.field)?,
                    RQRotationType::Fast,
                );
                let rotation = serde_json::to_vec(quantizer.metadata_ref())?;
                write(output.as_ref(), ROTATION, rotation.into()).await?;
                Ok(None)
            }
            ENCODE => encode(&params, input, output.as_ref()).await.map(Some),
            other => Err(Error::Invalid(format!(
                "IVF_RQ has no build stage '{other}'"
            ))),
        }
    }
}

async fn train(params: &Params, input: TaskInput) -> Result<IvfModel> {
    let sample: Vec<_> = rows(input.rows)?.try_collect().await?;
    let vectors = sample
        .iter()
        .map(|batch| batch.column(0).as_ref())
        .collect::<Vec<_>>();
    let vectors = concat(&vectors)?;
    let ivf_params = IvfBuildParams {
        num_partitions: Some(params.num_partitions),
        sample_rate: params.sample_rate,
        ..Default::default()
    };
    train_ivf_model_from_sample(
        vectors.as_fixed_size_list().clone(),
        params.metric()?,
        &ivf_params,
        noop_progress(),
    )
    .await
    .map_err(plugin_error)
}

async fn encode(
    params: &Params,
    input: TaskInput,
    output: &dyn SegmentWriter,
) -> Result<SegmentMeta> {
    let metric = params.metric()?;
    let centroids = read(input.files.as_ref(), CENTROIDS).await?;
    let ivf = Ivf::decode(centroids).map_err(plugin_error)?;
    let ivf = IvfModel::try_from(ivf).map_err(plugin_error)?;
    let rotation = read(input.files.as_ref(), ROTATION).await?;
    let rotation: RabitQuantizationMetadata = serde_json::from_slice(&rotation)?;
    let quantizer = RabitQuantizer::from_metadata(&rotation, metric).map_err(plugin_error)?;
    let Quantizer::Rabit(quantizer) = quantizer else {
        return Err(Error::Internal(
            "RQ metadata made another quantizer".to_string(),
        ));
    };
    let num_bits = quantizer.num_bits();

    let rows = with_names(rows(input.rows)?, [VALUE, ROW_ID]).await?;
    let scratch = Scratch::new();
    let files = ivf_rq::write(
        scratch.storage(),
        VALUE,
        metric,
        ivf,
        quantizer,
        rows.schema,
        rows.batches
            .map_err(|error| lance_core::Error::external(Box::new(error))),
    )
    .await
    .map_err(plugin_error)?;
    scratch
        .publish(files.into_iter().map(|file| file.path), output)
        .await?;

    let details = VectorIndexDetails {
        metric_type: VectorMetricType::from(metric).into(),
        compression: Some(Compression::Rq(RabitQuantization {
            num_bits: num_bits.into(),
            rotation_type: 0,
        })),
        ..Default::default()
    };
    let details = Any::from_msg(&details).map_err(plugin_error)?;
    Ok(SegmentMeta {
        type_url: details.type_url,
        details: details.value.into(),
        version: IndexType::IvfRq.row_id_domain_version() as u32,
    })
}

fn rows(rows: Option<BatchStream>) -> Result<BatchStream> {
    rows.ok_or_else(|| Error::Invalid("this stage needs rows".to_string()))
}

/// Read the one file of a stage that runs as one task.
async fn read(files: &dyn SegmentReader, stage: &str) -> Result<Bytes> {
    let file = format!("{stage}/0/{stage}");
    let size = files.size(&file).await?;
    let mut bytes = files.read(&file, std::slice::from_ref(&(0..size))).await?;
    bytes
        .pop()
        .ok_or_else(|| Error::Internal(format!("reading '{file}' returned nothing")))
}

async fn write(output: &dyn SegmentWriter, file: &str, bytes: Bytes) -> Result<()> {
    let mut writer = output.create(file).await?;
    writer.append(bytes).await?;
    writer.finish().await
}
